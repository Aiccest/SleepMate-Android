package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.Image
import com.google.android.gms.tasks.Tasks
import com.google.android.gms.tasks.Task
import com.google.android.gms.tasks.TaskCompletionSource
import java.util.concurrent.ExecutorService
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import java.io.Closeable
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min

private const val MLKIT_MIN_VISIBLE_FACE_AREA_RATIO = 0.45f
/**
 * Verifies that a CameraX-normalized bitmap and MediaImage rotation describe
 * the same upright coordinate space before ML Kit boxes are consumed.
 */
internal fun normalizeCameraRotationDegrees(rotationDegrees: Int): Int =
    ((rotationDegrees % 360) + 360) % 360

internal fun orientedFrameDimensions(
    sourceWidth: Int,
    sourceHeight: Int,
    rotationDegrees: Int
): Pair<Int, Int>? {
    if (sourceWidth <= 0 || sourceHeight <= 0) return null
    return when (rotationDegrees) {
        0, 180 -> sourceWidth to sourceHeight
        90, 270 -> sourceHeight to sourceWidth
        else -> null
    }
}

/** CameraX frame normalization shared by the experiment and formal monitoring. */
internal fun normalizeCameraFrame(source: Bitmap, rotationDegrees: Int): Bitmap {
    val normalized = ((rotationDegrees % 360) + 360) % 360
    if (normalized == 0) return source
    val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
    return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
}

private fun faceVisibleAreaRatio(face: MlKitFaceBox, frameWidth: Int, frameHeight: Int): Float {
    val boxWidth = face.right - face.left
    val boxHeight = face.bottom - face.top
    if (!boxWidth.isFinite() || !boxHeight.isFinite() || boxWidth <= 0f || boxHeight <= 0f ||
        frameWidth <= 0 || frameHeight <= 0
    ) return 0f
    val visibleWidth = (min(frameWidth.toFloat(), face.right) - max(0f, face.left)).coerceAtLeast(0f)
    val visibleHeight = (min(frameHeight.toFloat(), face.bottom) - max(0f, face.top)).coerceAtLeast(0f)
    return ((visibleWidth * visibleHeight) / (boxWidth * boxHeight)).coerceIn(0f, 1f)
}

internal data class MlKitFacePoint(val x: Float, val y: Float)

/** Returns the eye-line roll normalized to the upright/sideways range [-90, 90]. */
internal fun eyeLineAngleDegrees(
    leftEye: MlKitFacePoint,
    rightEye: MlKitFacePoint
): Float? {
    if (!leftEye.x.isFinite() || !leftEye.y.isFinite() ||
        !rightEye.x.isFinite() || !rightEye.y.isFinite()
    ) return null
    val dx = rightEye.x - leftEye.x
    val dy = rightEye.y - leftEye.y
    if (dx == 0f && dy == 0f) return null
    var angle = Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat()
    if (angle > 90f) angle -= 180f
    if (angle < -90f) angle += 180f
    return angle
}

/**
 * Maps ML Kit coordinates produced with an additional clockwise quarter-turn
 * back into the CameraX-normalized preview coordinate space.
 *
 * The supplied dimensions describe the unrotated CameraX-normalized frame.
 */
internal fun mapRecoveredPointToCameraX(
    point: MlKitFacePoint,
    baseWidth: Int,
    baseHeight: Int,
    recoveryRotationDegrees: Int
): MlKitFacePoint? {
    if (baseWidth <= 0 || baseHeight <= 0 ||
        !point.x.isFinite() || !point.y.isFinite()
    ) return null
    return when (normalizeCameraRotationDegrees(recoveryRotationDegrees)) {
        0 -> point
        90 -> MlKitFacePoint(point.y, baseHeight.toFloat() - point.x)
        180 -> MlKitFacePoint(baseWidth.toFloat() - point.x, baseHeight.toFloat() - point.y)
        270 -> MlKitFacePoint(baseWidth.toFloat() - point.y, point.x)
        else -> null
    }
}

internal fun mapRecoveredFaceBoxToCameraX(
    face: MlKitFaceBox,
    baseWidth: Int,
    baseHeight: Int,
    recoveryRotationDegrees: Int
): MlKitFaceBox? {
    val corners = listOf(
        MlKitFacePoint(face.left, face.top),
        MlKitFacePoint(face.right, face.top),
        MlKitFacePoint(face.left, face.bottom),
        MlKitFacePoint(face.right, face.bottom)
    ).map {
        mapRecoveredPointToCameraX(it, baseWidth, baseHeight, recoveryRotationDegrees)
            ?: return null
    }
    // Missing ML Kit landmarks are represented by non-finite sentinel points.
    // Preserve those sentinels: an unavailable optional eye landmark must not
    // invalidate an otherwise mappable face box and its remaining geometry.
    val mappedKeys = face.keypoints.map { point ->
        if (!point.x.isFinite() || !point.y.isFinite()) {
            point
        } else {
            mapRecoveredPointToCameraX(point, baseWidth, baseHeight, recoveryRotationDegrees)
                ?: return null
        }
    }
    return face.copy(
        left = corners.minOf { it.x },
        top = corners.minOf { it.y },
        right = corners.maxOf { it.x },
        bottom = corners.maxOf { it.y },
        keypoints = mappedKeys
    )
}

/**
 * Maps the pose geometry accompanying a recovered face back to CameraX space.
 * Euler angles remain ML Kit head-pose values; only image-space points and the
 * derived eye-line angle are transformed. Facial order is recalculated in the
 * destination coordinate space rather than copied from the rotated frame.
 */
internal fun mapRecoveredFacePoseToCameraX(
    pose: MlKitFacePose,
    mappedFace: MlKitFaceBox,
    baseWidth: Int,
    baseHeight: Int,
    recoveryRotationDegrees: Int
): MlKitFacePose? {
    fun mapPoints(points: List<MlKitFacePoint>): List<MlKitFacePoint>? =
        points.map { mapRecoveredPointToCameraX(it, baseWidth, baseHeight, recoveryRotationDegrees) ?: return null }

    val leftContour = mapPoints(pose.leftEyeContour) ?: return null
    val rightContour = mapPoints(pose.rightEyeContour) ?: return null
    val nose = pose.noseCenter?.let {
        mapRecoveredPointToCameraX(it, baseWidth, baseHeight, recoveryRotationDegrees) ?: return null
    }
    val mouth = pose.mouthCenter?.let {
        mapRecoveredPointToCameraX(it, baseWidth, baseHeight, recoveryRotationDegrees) ?: return null
    }
    val leftEye = mappedFace.keypoints.getOrNull(1)
    val rightEye = mappedFace.keypoints.getOrNull(0)
    val eyeCenter = if (leftEye != null && rightEye != null) {
        MlKitFacePoint((leftEye.x + rightEye.x) / 2f, (leftEye.y + rightEye.y) / 2f)
    } else null
    val eyeAngle = if (leftEye != null && rightEye != null) {
        eyeLineAngleDegrees(leftEye, rightEye)
    } else null
    val faceHeight = mappedFace.bottom - mappedFace.top
    val upright = eyeCenter != null && nose != null && mouth != null &&
        faceHeight > 0f &&
        (nose.y - eyeCenter.y) / faceHeight >= 0.025f &&
        (mouth.y - nose.y) / faceHeight >= 0.015f &&
        eyeAngle != null && eyeAngle.isFinite()
    val reason = when {
        eyeCenter == null -> "缺少双眼中心"
        nose == null -> "缺少鼻部关键点"
        mouth == null -> "缺少嘴部关键点"
        faceHeight <= 0f -> "人脸框高度无效"
        (nose.y - eyeCenter.y) / faceHeight < 0.025f -> "鼻部未位于双眼下方"
        (mouth.y - nose.y) / faceHeight < 0.015f -> "嘴部未位于鼻部下方"
        eyeAngle == null || !eyeAngle.isFinite() -> "双眼连线角度无效"
        else -> "五官顺序正常（倾角另行校正）"
    }
    return pose.copy(
        leftEyeContour = leftContour,
        rightEyeContour = rightContour,
        noseCenter = nose,
        mouthCenter = mouth,
        eyeLineAngleDegrees = eyeAngle,
        uprightOrderValid = upright,
        uprightOrderReason = reason
    )
}

internal data class MlKitFaceBox(
    val score: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val keypoints: List<MlKitFacePoint>,
    val leftEyeOpenProbability: Float? = null,
    val rightEyeOpenProbability: Float? = null
)

/**
 * Per-face ML Kit pose and optional contour data, in upright input-frame
 * coordinates. Eye centers and roll remain available from Landmarks when
 * contour extraction is disabled.
 */
internal data class MlKitFacePose(
    val eulerXDegrees: Float,
    val eulerYDegrees: Float,
    val eulerZDegrees: Float,
    val leftEyeContour: List<MlKitFacePoint>,
    val rightEyeContour: List<MlKitFacePoint>,
    val leftEyeCenterFromContour: Boolean,
    val rightEyeCenterFromContour: Boolean,
    val noseCenter: MlKitFacePoint? = null,
    val mouthCenter: MlKitFacePoint? = null,
    val eyeLineAngleDegrees: Float? = null,
    val uprightOrderValid: Boolean = false,
    val uprightOrderReason: String = "缺少鼻部或嘴部关键点"
)

internal data class MlKitFaceDetectionResult(
    val faceCount: Int,
    val eligibleFaceCount: Int,
    val elapsedNanos: Long,
    val faces: List<MlKitFaceBox>,
    val poseData: List<MlKitFacePose>,
    val errorMessage: String? = null,
    val recoveryRotationDegrees: Int = 0,
    /** Rotation key for the coordinate space used by validation/tracking. */
    val trackingOrientationDegrees: Int = 0,
    val recoveryAttempts: Int = 0,
)

/**
 * Maps a complete recovered detection back to the CameraX-normalized base frame.
 * Face boxes, landmarks, and pose geometry must share this one destination space.
 */
internal fun mapRecoveryDetection(
    detection: MlKitFaceDetectionResult,
    baseWidth: Int,
    baseHeight: Int,
    recoveryRotation: Int
): MlKitFaceDetectionResult? {
    if (baseWidth <= 0 || baseHeight <= 0 ||
        normalizeCameraRotationDegrees(recoveryRotation) !in setOf(0, 90, 180, 270)
    ) return null
    if (detection.poseData.size != detection.faces.size) return null
    val mappedFaces = detection.faces.map {
        mapRecoveredFaceBoxToCameraX(it, baseWidth, baseHeight, recoveryRotation) ?: return null
    }
    val mappedPoses = detection.poseData.mapIndexed { index, pose ->
        val mappedFace = mappedFaces.getOrNull(index) ?: return null
        mapRecoveredFacePoseToCameraX(pose, mappedFace, baseWidth, baseHeight, recoveryRotation)
            ?: return null
    }
    val eligible = mappedFaces.indices.count { index ->
        val face = mappedFaces[index]
        (face.right - face.left) / baseWidth.toFloat() >= 0.05f &&
            faceVisibleAreaRatio(face, baseWidth, baseHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO
    }
    return detection.copy(
        faces = mappedFaces,
        poseData = mappedPoses,
        eligibleFaceCount = eligible,
        recoveryRotationDegrees = recoveryRotation
    )
}

/**
 * ML Kit results in CameraX-normalized coordinates. Formal inference never
 * materializes or rotates a Bitmap; the nullable field remains for compatibility.
 */
internal data class MlKitOrientedFrame(
    val bitmap: Bitmap?,
    val detection: MlKitFaceDetectionResult,
    val frameWidth: Int = bitmap?.width ?: 0,
    val frameHeight: Int = bitmap?.height ?: 0
)

/**
 * ML Kit face-detection adapter shared by formal monitoring and the recognition
 * experiment. It returns face boxes, eye probabilities, pose and contour data in
 * upright-frame coordinates. The formal MediaImage path avoids a full-frame Bitmap
 * and uses rotation metadata for side-lying recovery. Stable target tracking
 * and identity protection are applied downstream by FaceValidationEngine.
 */
internal class MlKitFaceDetector(context: Context) : Closeable {
    private val detector: FaceDetector
    private val recoveryExecutor: ExecutorService = object : ThreadPoolExecutor(
        1, 1, 0L, TimeUnit.MILLISECONDS, LinkedBlockingQueue()
    ) {
        override fun terminated() {
            try {
                super.terminated()
            } finally {
                onRecoveryExecutorTerminated()
            }
        }
    }
    private val lastRecoveryNanos = AtomicLong(0L)
    private val lockedUprightRotationDegrees = AtomicInteger(0)
    // A recovery correction is relative to the CameraX-normalized frame. It
    // must not survive a change in CameraX's base rotation.
    private val lockedCameraRotationDegrees = AtomicInteger(-1)
    private val lockedMissingFaceFrames = AtomicInteger(0)
    // ML Kit Tasks cannot be cancelled by Tasks.await timeout. Bitmap-backed tasks
    // own an isolated copy; MediaImage-backed tasks retain the caller's ImageProxy
    // until the underlying Google Task itself reaches a terminal state.
    private val inferenceLifecycleLock = Any()
    private var pendingInferenceTasks = 0
    private val maxPendingInferenceTasks = 3
    private var recoveryExecutorTerminated = false
    private var closeRequested = false
    private var detectorClosed = false

    init {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            // ML Kit exposes eye landmarks as part of LANDMARK_MODE_ALL; it
            // has no eye-only landmark switch. Keep contours disabled: the eye
            // centers are sufficient for overlays and roll estimation, while
            // classification remains the independent source of eye-open probability.
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            // Contour extraction is intentionally disabled in the shared formal
            // pipeline: it adds work to every frame, while sleep decisions use the
            // independent eye-open classification probabilities below. The monitor
            // must not enable a heavier detector profile or run a second contour pass.
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            // Match the downstream 5% face-width gate instead of ML Kit's
            // larger default minimum, allowing smaller distant faces to be
            // proposed without weakening contour or eye-probability validation.
            .setMinFaceSize(0.05f)
            .build()
        detector = FaceDetection.getClient(options)
    }

    /**
     * Formal path: MediaImage-only inference. Sideways recovery changes ML Kit's
     * rotation metadata, then maps all image-space outputs back to CameraX space.
     * No full-frame Bitmap is materialized or rotated.
     */
    fun detectUprightAsync(
        mediaImage: Image,
        rotationDegrees: Int,
        sourceWidth: Int,
        sourceHeight: Int
    ): Task<MlKitOrientedFrame> {
        val completion = TaskCompletionSource<MlKitOrientedFrame>()
        try {
            recoveryExecutor.execute {
                try {
                    completion.setResult(detectUpright(mediaImage, rotationDegrees, sourceWidth, sourceHeight))
                } catch (error: Exception) {
                    completion.trySetException(error)
                } catch (error: Throwable) {
                    completion.trySetException(
                        error as? Exception ?: RuntimeException("Unexpected ML Kit MediaImage recovery failure", error)
                    )
                    if (error is Error) throw error
                }
            }
        } catch (error: Exception) {
            completion.trySetException(error)
        } catch (error: Throwable) {
            completion.trySetException(
                error as? Exception ?: RuntimeException("Unexpected ML Kit MediaImage submission failure", error)
            )
            if (error is Error) throw error
        }
        return completion.task
    }

    private fun detectUpright(
        mediaImage: Image,
        rotationDegrees: Int,
        sourceWidth: Int,
        sourceHeight: Int
    ): MlKitOrientedFrame {
        val normalizedRotation = normalizeCameraRotationDegrees(rotationDegrees)
        val dimensions = orientedFrameDimensions(sourceWidth, sourceHeight, normalizedRotation)
        if (dimensions == null || mediaImage.width != sourceWidth || mediaImage.height != sourceHeight) {
            val started = System.nanoTime()
            return MlKitOrientedFrame(
                null,
                MlKitFaceDetectionResult(
                    0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                    "Invalid CameraX MediaImage dimensions or rotation metadata"
                ),
                0, 0
            )
        }
        return detectUprightFrame(
            normalizedRotation,
            dimensions.first,
            dimensions.second,
            "Unable to map recovered ML Kit coordinates to CameraX space"
        ) { rotation, frameWidth, frameHeight ->
            detectOnce(mediaImage, rotation, frameWidth, frameHeight)
        }
    }

    /**
     * Queue posture-state reset behind all previously submitted detector work.
     * Submission shares the lifecycle lock with close(), so shutdown cannot race
     * between the closed check and Executor.execute().
     */
    fun resetOrientationRecoveryAsync(): Task<Void> {
        val completion = TaskCompletionSource<Void>()
        val accepted = synchronized(inferenceLifecycleLock) {
            if (closeRequested || detectorClosed || recoveryExecutor.isShutdown) {
                false
            } else {
                try {
                    recoveryExecutor.execute {
                        try {
                            lockedUprightRotationDegrees.set(0)
                            lockedCameraRotationDegrees.set(-1)
                            lockedMissingFaceFrames.set(0)
                            lastRecoveryNanos.set(0L)
                            completion.trySetResult(null)
                        } catch (error: Throwable) {
                            completion.trySetException(
                                error as? Exception ?: RuntimeException("Unexpected ML Kit posture reset failure", error)
                            )
                            if (error is Error) throw error
                        }
                    }
                    true
                } catch (error: Throwable) {
                    completion.trySetException(
                        error as? Exception ?: RuntimeException("Unexpected ML Kit posture reset submission failure", error)
                    )
                    if (error is Error) throw error
                    false
                }
            }
        }
        if (!accepted && !completion.task.isComplete) {
            completion.trySetException(
                IllegalStateException("ML Kit detector is closing; posture reset was not accepted")
            )
        }
        return completion.task
    }

    /** Release a stale posture lock and its consecutive-miss history together. */
    private fun releaseLockedRotation(expectedRotation: Int) {
        lockedUprightRotationDegrees.compareAndSet(expectedRotation, 0)
        lockedCameraRotationDegrees.set(-1)
        lockedMissingFaceFrames.set(0)
        // A released posture lock means the camera may now face a new direction.
        // Do not let the cooldown from the old lock's discovery delay reacquisition.
        lastRecoveryNanos.set(0L)
    }

    private fun eligibleFaceCount(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Int = result.faces.indices.count { index ->
        val face = result.faces[index]
        (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
            faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO
    }

    private fun sideLyingRecoveryCorrection(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Int? {
        val eligibleIndexes = result.faces.indices.filter { index ->
            val face = result.faces[index]
            (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
                faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO
        }
        // The formal monitor tracks one subject. Any second eligible face makes
        // the frame ambiguous, even if that face has incomplete eye contours.
        if (eligibleIndexes.size != 1) return null
        val targetIndex = eligibleIndexes.single()
        // A half-turn requires explicit reversed eye/nose/mouth order. If that
        // evidence is absent, retain the lighter eye-line/Euler quarter-turn path.
        val pose = result.poseData.getOrNull(targetIndex) ?: return null
        val face = result.faces[targetIndex]
        val leftEye = face.keypoints.getOrNull(1)
        val rightEye = face.keypoints.getOrNull(0)
        if (leftEye != null && rightEye != null) {
            val eyeCenterY = (leftEye.y + rightEye.y) / 2f
            FaceOrientationRecoveryPolicy.halfTurnForUpsideDown(
                eyeCenterY = eyeCenterY,
                noseY = pose.noseCenter?.y,
                mouthY = pose.mouthCenter?.y,
                faceHeight = face.bottom - face.top,
                eyeLineAngleDegrees = pose.eyeLineAngleDegrees
            )?.let { return it }
        }
        val roll = pose.eyeLineAngleDegrees?.takeIf { it.isFinite() }
            ?: pose.eulerZDegrees.takeIf { it.isFinite() }
            ?: return null
        return FaceOrientationRecoveryPolicy.quarterTurnForSideLying(roll)
    }

    private fun detectOnce(image: Image, rotation: Int, width: Int, height: Int): MlKitFaceDetectionResult =
        detectOnce(width, height, true) { InputImage.fromMediaImage(image, rotation) to null }

    /**
     * Low-light path: ML Kit consumes a tightly packed NV21 buffer. The buffer
     * remains strongly reachable until the underlying ML Kit task is terminal;
     * timeout handling therefore waits for task completion before returning.
     */
    fun detectUprightAsync(
        nv21Buffer: java.nio.ByteBuffer,
        width: Int,
        height: Int,
        rotationDegrees: Int
    ): Task<MlKitOrientedFrame> {
        val completion = TaskCompletionSource<MlKitOrientedFrame>()
        try {
            recoveryExecutor.execute {
                try {
                    completion.setResult(detectUprightNv21(nv21Buffer, width, height, rotationDegrees))
                } catch (error: Exception) {
                    completion.trySetException(error)
                } catch (error: OutOfMemoryError) {
                    completion.trySetException(RuntimeException("NV21 ML Kit detection ran out of memory", error))
                } catch (error: Throwable) {
                    completion.trySetException(
                        error as? Exception ?: RuntimeException("Unexpected NV21 detection failure", error)
                    )
                    if (error is Error) throw error
                }
            }
        } catch (error: Throwable) {
            completion.trySetException(
                error as? Exception ?: RuntimeException("Unable to submit NV21 detection", error)
            )
            if (error is Error) throw error
        }
        return completion.task
    }

    private fun detectUprightNv21(
        nv21Buffer: java.nio.ByteBuffer,
        width: Int,
        height: Int,
        rotationDegrees: Int
    ): MlKitOrientedFrame {
        val started = System.nanoTime()
        val rotation = normalizeCameraRotationDegrees(rotationDegrees)
        val dimensions = orientedFrameDimensions(width, height, rotation)
            ?: return MlKitOrientedFrame(
                null,
                MlKitFaceDetectionResult(
                    0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                    "Invalid NV21 frame dimensions or rotation"
                ),
                0, 0
            )
        return detectUprightFrame(
            rotation,
            dimensions.first,
            dimensions.second,
            "Unable to map recovered NV21 coordinates to CameraX space"
        ) { combinedRotation, frameWidth, frameHeight ->
            // InputImage keeps the source buffer dimensions; ML Kit reports face
            // geometry in the rotation-adjusted coordinate space. Keep those
            // dimensions separate when evaluating visibility/eligible faces.
            detectOnce(
                nv21Buffer,
                width,
                height,
                frameWidth,
                frameHeight,
                combinedRotation
            )
        }
    }

    /**
     * Shared orientation-recovery state machine for MediaImage and NV21 inputs.
     * Each caller supplies only its format-specific ML Kit inference operation.
     */
    private fun detectUprightFrame(
        normalizedRotation: Int,
        baseWidth: Int,
        baseHeight: Int,
        mappingFailureMessage: String,
        detect: (rotation: Int, width: Int, height: Int) -> MlKitFaceDetectionResult
    ): MlKitOrientedFrame {
        val started = System.nanoTime()
        var lockedRotation = lockedUprightRotationDegrees.get()
        if (lockedRotation != 0 && FaceOrientationRecoveryPolicy.shouldResetLockedRotation(
                lockedCameraRotationDegrees.get(), normalizedRotation
            )
        ) {
            // CameraX has already changed the base image orientation. A
            // correction learned in the previous base space is no longer valid.
            releaseLockedRotation(lockedRotation)
            lockedRotation = 0
        }
        if (lockedRotation != 0) {
            val combinedRotation = normalizeCameraRotationDegrees(normalizedRotation + lockedRotation)
            val (rotatedWidth, rotatedHeight) = requireNotNull(
                orientedFrameDimensions(baseWidth, baseHeight, lockedRotation)
            )
            val detection = detect(combinedRotation, rotatedWidth, rotatedHeight)
            if (detection.errorMessage != null) {
                // A detector failure is not evidence that the subject changed
                // posture. Keep the lock so a transient ML Kit error cannot
                // force the next frame back into a different coordinate space.
                return MlKitOrientedFrame(
                    null,
                    detection.copy(elapsedNanos = System.nanoTime() - started),
                    baseWidth,
                    baseHeight
                )
            }
            val hasSingleEligibleFace =
                eligibleFaceCount(detection, rotatedWidth, rotatedHeight) == 1
            val missingFrames = FaceOrientationRecoveryPolicy.nextMissingFaceFrameCount(
                lockedMissingFaceFrames.get(),
                faceDetected = hasSingleEligibleFace
            )
            lockedMissingFaceFrames.set(missingFrames)
            if (FaceOrientationRecoveryPolicy.shouldReleaseLockedRotation(missingFrames)) {
                releaseLockedRotation(lockedRotation)
            }
            val mapped = mapRecoveryDetection(detection, baseWidth, baseHeight, lockedRotation)
                ?: run {
                    releaseLockedRotation(lockedRotation)
                    return MlKitOrientedFrame(
                        null,
                        detection.copy(
                            elapsedNanos = System.nanoTime() - started,
                            errorMessage = mappingFailureMessage
                        ),
                        baseWidth,
                        baseHeight
                    )
                }
            return MlKitOrientedFrame(
                null,
                mapped.copy(elapsedNanos = System.nanoTime() - started, recoveryAttempts = 1),
                baseWidth,
                baseHeight
            )
        }

        val first = detect(normalizedRotation, baseWidth, baseHeight)
        if (first.errorMessage != null) {
            return MlKitOrientedFrame(
                null,
                first.copy(elapsedNanos = System.nanoTime() - started),
                baseWidth,
                baseHeight
            )
        }
        val now = System.nanoTime()
        if (now - lastRecoveryNanos.get() < 700_000_000L) {
            return MlKitOrientedFrame(
                null,
                first.copy(elapsedNanos = System.nanoTime() - started),
                baseWidth,
                baseHeight
            )
        }
        val firstEligibleFaceCount = eligibleFaceCount(first, baseWidth, baseHeight)
        val recoveryRotations = FaceOrientationRecoveryPolicy.recoveryRotations(
            firstEligibleFaceCount = firstEligibleFaceCount,
            postureCorrection = if (firstEligibleFaceCount == 1) {
                sideLyingRecoveryCorrection(first, baseWidth, baseHeight)
            } else {
                null
            }
        )
        if (recoveryRotations.isEmpty()) {
            return MlKitOrientedFrame(
                null,
                first.copy(elapsedNanos = System.nanoTime() - started),
                baseWidth,
                baseHeight
            )
        }
        val successfulRotations = mutableListOf<Int>()
        val recoveredByRotation = linkedMapOf<Int, MlKitFaceDetectionResult>()
        var recoveryHadTechnicalError = false
        var recoveryHadAmbiguousResult = false
        var recoveryTechnicalErrorMessage: String? = null
        for (recoveryRotation in recoveryRotations) {
            val combinedRotation = normalizeCameraRotationDegrees(normalizedRotation + recoveryRotation)
            val (recoveryWidth, recoveryHeight) = requireNotNull(
                orientedFrameDimensions(baseWidth, baseHeight, recoveryRotation)
            )
            val candidate = detect(combinedRotation, recoveryWidth, recoveryHeight)
            if (candidate.errorMessage != null) {
                // An inference failure is UNKNOWN evidence, not a failed direction.
                // Never lock the other direction while this comparison is incomplete.
                recoveryHadTechnicalError = true
                recoveryTechnicalErrorMessage = candidate.errorMessage
                continue
            }
            val candidateFaceCount = eligibleFaceCount(candidate, recoveryWidth, recoveryHeight)
            if (candidateFaceCount > 1) {
                // Multiple eligible faces do not identify one unambiguous subject.
                recoveryHadAmbiguousResult = true
            } else if (candidateFaceCount == 1) {
                val mapped = mapRecoveryDetection(candidate, baseWidth, baseHeight, recoveryRotation)
                if (mapped == null) {
                    // A geometrically valid detection that cannot be mapped is
                    // incomplete evidence, not a clean NO_FACE result.
                    recoveryHadTechnicalError = true
                    recoveryTechnicalErrorMessage = mappingFailureMessage
                } else {
                    successfulRotations += recoveryRotation
                    recoveredByRotation[recoveryRotation] = mapped
                }
            }
        }
        // Start the cooldown after the complete recovery pass, not before it.
        // A slow bidirectional probe must not immediately trigger another full
        // recovery pass on the very next frame.
        lastRecoveryNanos.set(System.nanoTime())
        val uniqueRotation = FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(
            successfulRotations,
            hasTechnicalError = recoveryHadTechnicalError,
            hasAmbiguousResult = recoveryHadAmbiguousResult
        )
        if (uniqueRotation != null) {
            lockedCameraRotationDegrees.set(normalizedRotation)
            lockedUprightRotationDegrees.set(uniqueRotation)
            lockedMissingFaceFrames.set(0)
            return MlKitOrientedFrame(
                null,
                requireNotNull(recoveredByRotation[uniqueRotation]).copy(
                    elapsedNanos = System.nanoTime() - started,
                    recoveryAttempts = recoveryRotations.size
                ),
                baseWidth,
                baseHeight
            )
        }
        return MlKitOrientedFrame(
            null,
            first.copy(
                elapsedNanos = System.nanoTime() - started,
                errorMessage = recoveryTechnicalErrorMessage,
                recoveryAttempts = recoveryRotations.size
            ),
            baseWidth,
            baseHeight
        )
    }

    private fun detectOnce(
        nv21Buffer: java.nio.ByteBuffer,
        sourceWidth: Int,
        sourceHeight: Int,
        frameWidth: Int,
        frameHeight: Int,
        rotationDegrees: Int
    ): MlKitFaceDetectionResult =
        detectOnce(frameWidth, frameHeight, true) {
            val buffer = nv21Buffer.duplicate().apply { position(0) }
            InputImage.fromByteBuffer(
                buffer,
                sourceWidth,
                sourceHeight,
                rotationDegrees,
                InputImage.IMAGE_FORMAT_NV21
            ) to null
        }

    private fun detectOnce(
        frameWidth: Int,
        frameHeight: Int,
        waitForTaskAfterTimeout: Boolean,
        inputFactory: () -> Pair<InputImage, (() -> Unit)?>
    ): MlKitFaceDetectionResult {
        val started = System.nanoTime()
        return try {
            // Bound retained copies when ML Kit Tasks time out but keep running.
            // Reserve capacity before allocating so concurrent callers cannot exceed
            // the limit. A saturated detector is a technical failure, never NO_FACE.
            val reserved = synchronized(inferenceLifecycleLock) {
                if (closeRequested || detectorClosed ||
                    pendingInferenceTasks >= maxPendingInferenceTasks
                ) false else {
                    pendingInferenceTasks++
                    true
                }
            }
            if (!reserved) {
                val pendingCount = synchronized(inferenceLifecycleLock) {
                    pendingInferenceTasks
                }
                throw IllegalStateException(
                    "ML Kit inference capacity unavailable (pending=$pendingCount)"
                )
            }
            val inputAndRelease = try {
                inputFactory()
            } catch (error: Throwable) {
                finishInferenceTask()
                throw error
            }
            val released = try { AtomicBoolean(false) } catch (error: Throwable) {
                try { inputAndRelease.second?.invoke() } finally { finishInferenceTask() }
                throw error
            }
            val releaseInferenceOwnership: () -> Unit = try {
                {
                    if (released.compareAndSet(false, true)) {
                        try { inputAndRelease.second?.invoke() } finally { finishInferenceTask() }
                    }
                }
            } catch (error: Throwable) {
                try { inputAndRelease.second?.invoke() } finally { finishInferenceTask() }
                throw error
            }
            val inferenceTask = try {
                detector.process(inputAndRelease.first)
            } catch (error: Throwable) {
                releaseInferenceOwnership()
                throw error
            }
            // This listener follows the underlying Google Task, not the 3-second
            // synchronous wait, so a timed-out inference retains its input until
            // ML Kit itself reaches a terminal state. The guard releases once.
            try {
                // Use a direct completion executor: releasing the inference input
                // must not depend on a UI/default executor remaining available.
                inferenceTask.addOnCompleteListener(
                    java.util.concurrent.Executor { command -> command.run() }
                ) {
                    releaseInferenceOwnership()
                }
            } catch (error: Throwable) {
                // Registration failure does not mean ML Kit stopped reading the
                // input. Wait for the underlying task itself before releasing
                // its input ownership and returning the reserved capacity.
                var interruptedWhileWaiting = false
                try {
                    // Interruption is not task completion. Keep waiting until the
                    // underlying ML Kit Task reports completion before recycling
                    // its input bitmap; restore the worker's interrupt status only
                    // after ownership can safely be released.
                    while (!inferenceTask.isComplete) {
                        try {
                            Tasks.await(inferenceTask)
                        } catch (_: InterruptedException) {
                            interruptedWhileWaiting = true
                        } catch (_: java.util.concurrent.ExecutionException) {
                            // The task failed, but it has completed and no longer
                            // owns the input bitmap.
                        } catch (_: java.util.concurrent.CancellationException) {
                            // Cancellation is also a terminal Task state.
                        } catch (_: Throwable) {
                            // An unexpected wait failure still cannot prove that
                            // ML Kit released the bitmap. Fall back to a bounded-
                            // interval completion poll instead of releasing early.
                            while (!inferenceTask.isComplete) {
                                try {
                                    Thread.sleep(10L)
                                } catch (_: InterruptedException) {
                                    interruptedWhileWaiting = true
                                }
                            }
                        }
                    }
                } finally {
                    if (interruptedWhileWaiting) Thread.currentThread().interrupt()
                    releaseInferenceOwnership()
                }
                throw error
            }
            val detected = try {
                Tasks.await(inferenceTask, 3, TimeUnit.SECONDS)
            } catch (timeout: java.util.concurrent.TimeoutException) {
                if (waitForTaskAfterTimeout) awaitInferenceTaskTerminal(inferenceTask)
                throw timeout
            } catch (interrupted: InterruptedException) {
                if (waitForTaskAfterTimeout) awaitInferenceTaskTerminal(inferenceTask)
                throw interrupted
            }
            val mapped = detected.mapNotNull { face ->
                val bounds = face.boundingBox
                if (bounds.width() <= 0 || bounds.height() <= 0) return@mapNotNull null

                val leftContour = face.getContour(FaceContour.LEFT_EYE)?.points.orEmpty()
                    .map { MlKitFacePoint(it.x, it.y) }
                val rightContour = face.getContour(FaceContour.RIGHT_EYE)?.points.orEmpty()
                    .map { MlKitFacePoint(it.x, it.y) }
                val noseBridgeContour = face.getContour(FaceContour.NOSE_BRIDGE)?.points.orEmpty()
                    .map { MlKitFacePoint(it.x, it.y) }
                val noseBottomContour = face.getContour(FaceContour.NOSE_BOTTOM)?.points.orEmpty()
                    .map { MlKitFacePoint(it.x, it.y) }
                val mouthContours = (
                    face.getContour(FaceContour.UPPER_LIP_TOP)?.points.orEmpty() +
                    face.getContour(FaceContour.UPPER_LIP_BOTTOM)?.points.orEmpty() +
                    face.getContour(FaceContour.LOWER_LIP_TOP)?.points.orEmpty() +
                    face.getContour(FaceContour.LOWER_LIP_BOTTOM)?.points.orEmpty()
                ).map { MlKitFacePoint(it.x, it.y) }

                fun center(points: List<MlKitFacePoint>): MlKitFacePoint? {
                    if (points.size < 4 || points.any { !it.x.isFinite() || !it.y.isFinite() }) return null
                    return MlKitFacePoint(
                        points.sumOf { it.x.toDouble() }.toFloat() / points.size,
                        points.sumOf { it.y.toDouble() }.toFloat() / points.size
                    )
                }

                val leftContourCenter = center(leftContour)
                val rightContourCenter = center(rightContour)
                val leftLandmark = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
                val rightLandmark = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position
                val leftCenter = leftContourCenter ?: leftLandmark?.let {
                    MlKitFacePoint(it.x, it.y)
                } ?: MlKitFacePoint(Float.NaN, Float.NaN)
                val rightCenter = rightContourCenter ?: rightLandmark?.let {
                    MlKitFacePoint(it.x, it.y)
                } ?: MlKitFacePoint(Float.NaN, Float.NaN)

                val box = MlKitFaceBox(
                    score = 1f,
                    left = bounds.left.toFloat(),
                    top = bounds.top.toFloat(),
                    right = bounds.right.toFloat(),
                    bottom = bounds.bottom.toFloat(),
                    // Preserve the shared keypoint convention: right eye at index 0, left eye at index 1.
                    keypoints = listOf(rightCenter, leftCenter),
                    leftEyeOpenProbability = face.leftEyeOpenProbability,
                    rightEyeOpenProbability = face.rightEyeOpenProbability
                )
                fun contourCenter(points: List<MlKitFacePoint>): MlKitFacePoint? =
                    center(points)

                val noseLandmark = face.getLandmark(FaceLandmark.NOSE_BASE)?.position
                val mouthLeft = face.getLandmark(FaceLandmark.MOUTH_LEFT)?.position
                val mouthRight = face.getLandmark(FaceLandmark.MOUTH_RIGHT)?.position
                val mouthBottom = face.getLandmark(FaceLandmark.MOUTH_BOTTOM)?.position
                val noseCenter = contourCenter(noseBottomContour)
                    ?: contourCenter(noseBridgeContour)
                    ?: noseLandmark?.let { MlKitFacePoint(it.x, it.y) }
                val mouthCenter = contourCenter(mouthContours)
                    ?: if (mouthLeft != null && mouthRight != null) {
                        MlKitFacePoint((mouthLeft.x + mouthRight.x) / 2f, (mouthLeft.y + mouthRight.y) / 2f)
                    } else mouthBottom?.let { MlKitFacePoint(it.x, it.y) }
                // Prefer contour centers when present, otherwise use the lighter
                // landmark eye centers. The formal profile disables contours, so
                // its side-lying roll estimate is derived from the two landmarks.
                val eyeLineAngle = eyeLineAngleDegrees(leftCenter, rightCenter)
                val eyeCenter = if (
                    leftCenter.x.isFinite() && leftCenter.y.isFinite() &&
                    rightCenter.x.isFinite() && rightCenter.y.isFinite()
                ) {
                    MlKitFacePoint(
                        (leftCenter.x + rightCenter.x) / 2f,
                        (leftCenter.y + rightCenter.y) / 2f
                    )
                } else null
                val faceHeight = (bounds.bottom - bounds.top).toFloat()
                // Facial order distinguishes upright from upside-down. Large in-plane
                // roll is handled by the recovery search, not rejected here.
                val uprightOrderValid = eyeCenter != null && noseCenter != null && mouthCenter != null &&
                    faceHeight > 0f &&
                    (noseCenter.y - eyeCenter.y) / faceHeight >= 0.025f &&
                    (mouthCenter.y - noseCenter.y) / faceHeight >= 0.015f &&
                    eyeLineAngle != null && eyeLineAngle.isFinite()
                val orderReason = when {
                    eyeCenter == null -> "缺少双眼中心"
                    noseCenter == null -> "缺少鼻部关键点"
                    mouthCenter == null -> "缺少嘴部关键点"
                    (noseCenter.y - eyeCenter.y) / faceHeight < 0.025f -> "鼻部未位于双眼下方"
                    (mouthCenter.y - noseCenter.y) / faceHeight < 0.015f -> "嘴部未位于鼻部下方"
                    eyeLineAngle == null || !eyeLineAngle.isFinite() -> "双眼连线角度无效"
                    else -> "五官顺序正常（倾角另行校正）"
                }
                val pose = MlKitFacePose(
                    eulerXDegrees = face.headEulerAngleX,
                    eulerYDegrees = face.headEulerAngleY,
                    eulerZDegrees = face.headEulerAngleZ,
                    leftEyeContour = leftContour,
                    rightEyeContour = rightContour,
                    leftEyeCenterFromContour = leftContourCenter != null,
                    rightEyeCenterFromContour = rightContourCenter != null,
                    noseCenter = noseCenter,
                    mouthCenter = mouthCenter,
                    eyeLineAngleDegrees = eyeLineAngle,
                    uprightOrderValid = uprightOrderValid,
                    uprightOrderReason = orderReason
                )
                Triple(face, box, pose)
            }

            val faces = mapped.map { it.second }
            val poseData = mapped.map { it.third }
            MlKitFaceDetectionResult(
                faceCount = faces.size,
                eligibleFaceCount = faces.count {
                    (it.right - it.left) / frameWidth.toFloat() >= 0.05f &&
                        faceVisibleAreaRatio(it, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO
                },
                elapsedNanos = System.nanoTime() - started,
                faces = faces,
                poseData = poseData,
            )
        } catch (error: InterruptedException) {
            // Tasks.await clears the interrupt when it throws. Preserve the
            // worker's cancellation signal while reporting a technical failure,
            // never a no-face result. The completion listener retains bitmap
            // ownership, while the caller retains any external MediaImage frame.
            Thread.currentThread().interrupt()
            MlKitFaceDetectionResult(
                0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                "Interrupted while waiting for ML Kit detection"
            )
        } catch (error: Exception) {
            MlKitFaceDetectionResult(
                0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                error.javaClass.simpleName + ": " + (error.message ?: "ML Kit detection failed")
            )
        } catch (error: OutOfMemoryError) {
            MlKitFaceDetectionResult(
                0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                "OutOfMemoryError: " + (error.message ?: "ML Kit detection ran out of memory")
            )
        }
    }

    private fun awaitInferenceTaskTerminal(task: Task<*>) {
        var interrupted = false
        try {
            while (!task.isComplete) {
                try {
                    Tasks.await(task)
                } catch (_: InterruptedException) {
                    interrupted = true
                } catch (_: java.util.concurrent.ExecutionException) {
                    // Failure is terminal; the media buffer is no longer in use.
                } catch (_: java.util.concurrent.CancellationException) {
                    // Cancellation is also terminal.
                } catch (_: Throwable) {
                    while (!task.isComplete) {
                        try { Thread.sleep(10L) } catch (_: InterruptedException) { interrupted = true }
                    }
                }
            }
        } finally {
            if (interrupted) Thread.currentThread().interrupt()
        }
    }

    private fun finishInferenceTask() {
        val shouldClose = synchronized(inferenceLifecycleLock) {
            if (pendingInferenceTasks > 0) pendingInferenceTasks--
            if (closeRequested && recoveryExecutorTerminated &&
                pendingInferenceTasks == 0 && !detectorClosed
            ) {
                detectorClosed = true
                true
            } else false
        }
        if (shouldClose) detector.close()
    }

    private fun onRecoveryExecutorTerminated() {
        val shouldClose = synchronized(inferenceLifecycleLock) {
            recoveryExecutorTerminated = true
            if (closeRequested && pendingInferenceTasks == 0 && !detectorClosed) {
                detectorClosed = true
                true
            } else false
        }
        if (shouldClose) detector.close()
    }

    override fun close() {
        synchronized(inferenceLifecycleLock) {
            if (closeRequested) return
            closeRequested = true
            // Serialize shutdown with reset submission. Already accepted work is
            // drained; no reset can be admitted after closeRequested is published.
            recoveryExecutor.shutdown()
        }
        // ThreadPoolExecutor.terminated() performs the close handoff. This avoids
        // creating a separate waiter thread and still drains queued recovery work.
    }
}
