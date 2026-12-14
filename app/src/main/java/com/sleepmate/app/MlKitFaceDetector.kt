package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.RectF
import android.media.Image
import com.google.android.gms.tasks.Tasks
import com.google.android.gms.tasks.Task
import com.google.android.gms.tasks.TaskCompletionSource
import com.google.mlkit.vision.face.Face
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
private const val ROLL_RECOVERY_THRESHOLD_DEGREES = 25f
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
    val mappedKeys = face.keypoints.map {
        mapRecoveredPointToCameraX(it, baseWidth, baseHeight, recoveryRotationDegrees)
            ?: return null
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
    val recoveryAttempts: Int = 0,
    val rawFaces: List<Face> = emptyList()
)

/**
 * ML Kit results in upright-frame coordinates. Bitmap materialization is optional
 * on the formal path and occurs only for a side-lying recovery probe; any returned
 * bitmap is owned by the caller and must be recycled after use.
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
 * except for an evidence-gated side-lying recovery probe. Stable target tracking
 * and identity protection are applied downstream by FaceValidationEngine.
 */
internal class MlKitFaceDetector(context: Context, profile: MlKitDetectionProfile) : Closeable {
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
     * Formal path: infer directly from CameraX MediaImage. A full-frame Bitmap is
     * created only when strong side-lying evidence authorizes the one retry.
     */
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

    private fun mapRecoveryDetection(
        detection: MlKitFaceDetectionResult,
        baseWidth: Int,
        baseHeight: Int,
        recoveryRotation: Int
    ): MlKitFaceDetectionResult? {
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

    private fun detectUpright(
        mediaImage: Image,
        rotationDegrees: Int,
        sourceWidth: Int,
        sourceHeight: Int
    ): MlKitOrientedFrame {
        val started = System.nanoTime()
        val normalizedRotation = normalizeCameraRotationDegrees(rotationDegrees)
        val dimensions = orientedFrameDimensions(sourceWidth, sourceHeight, normalizedRotation)
        if (dimensions == null || mediaImage.width != sourceWidth || mediaImage.height != sourceHeight) {
            return MlKitOrientedFrame(
                null,
                MlKitFaceDetectionResult(
                    0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                    "Invalid CameraX MediaImage dimensions or rotation metadata"
                ),
                0, 0
            )
        }
        val (baseWidth, baseHeight) = dimensions
        val lockedRotation = lockedUprightRotationDegrees.get()
        if (lockedRotation != 0) {
            val combinedRotation = normalizeCameraRotationDegrees(normalizedRotation + lockedRotation)
            val (rotatedWidth, rotatedHeight) = requireNotNull(
                orientedFrameDimensions(sourceWidth, sourceHeight, combinedRotation)
            )
            val detection = detectOnce(mediaImage, combinedRotation, rotatedWidth, rotatedHeight)
            if (detection.errorMessage != null) {
                lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                lockedMissingFaceFrames.set(0)
                return MlKitOrientedFrame(null, detection.copy(elapsedNanos = System.nanoTime() - started), baseWidth, baseHeight)
            }
            if (detection.faces.isEmpty()) {
                if (lockedMissingFaceFrames.incrementAndGet() >= 3) {
                    lockedMissingFaceFrames.set(0)
                    lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                }
            } else {
                lockedMissingFaceFrames.set(0)
                if (eligibleFaceCount(detection, rotatedWidth, rotatedHeight) != 1) {
                    lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                }
            }
            val mapped = mapRecoveryDetection(detection, baseWidth, baseHeight, lockedRotation)
                ?: return MlKitOrientedFrame(
                    null,
                    detection.copy(
                        elapsedNanos = System.nanoTime() - started,
                        errorMessage = "Unable to map recovered ML Kit coordinates to CameraX space"
                    ),
                    baseWidth, baseHeight
                )
            return MlKitOrientedFrame(
                null,
                mapped.copy(elapsedNanos = System.nanoTime() - started, recoveryAttempts = 1),
                baseWidth, baseHeight
            )
        }

        val first = detectOnce(mediaImage, normalizedRotation, baseWidth, baseHeight)
        if (first.errorMessage != null) {
            return MlKitOrientedFrame(null, first.copy(elapsedNanos = System.nanoTime() - started), baseWidth, baseHeight)
        }
        val correction = sideLyingRecoveryCorrection(first, baseWidth, baseHeight)
            ?: return MlKitOrientedFrame(null, first.copy(elapsedNanos = System.nanoTime() - started), baseWidth, baseHeight)
        val now = System.nanoTime()
        if (now - lastRecoveryNanos.get() < 700_000_000L) {
            return MlKitOrientedFrame(null, first.copy(elapsedNanos = System.nanoTime() - started), baseWidth, baseHeight)
        }
        lastRecoveryNanos.set(now)

        val recoveryRotation = normalizeCameraRotationDegrees(correction)
        val combinedRotation = normalizeCameraRotationDegrees(normalizedRotation + recoveryRotation)
        val (recoveryWidth, recoveryHeight) = requireNotNull(
            orientedFrameDimensions(sourceWidth, sourceHeight, combinedRotation)
        )
        val candidate = detectOnce(mediaImage, combinedRotation, recoveryWidth, recoveryHeight)
        if (candidate.errorMessage == null && eligibleFaceCount(candidate, recoveryWidth, recoveryHeight) == 1) {
            val mapped = mapRecoveryDetection(candidate, baseWidth, baseHeight, recoveryRotation)
            if (mapped != null) {
                lockedUprightRotationDegrees.set(recoveryRotation)
                lockedMissingFaceFrames.set(0)
                return MlKitOrientedFrame(
                    null,
                    mapped.copy(
                        elapsedNanos = System.nanoTime() - started,
                        recoveryAttempts = 1
                    ),
                    baseWidth, baseHeight
                )
            }
        }
        return MlKitOrientedFrame(
            null,
            first.copy(elapsedNanos = System.nanoTime() - started, recoveryAttempts = 1),
            baseWidth, baseHeight
        )
    }

    fun detectUprightAsync(bitmap: Bitmap): Task<MlKitOrientedFrame> {
        val completion = TaskCompletionSource<MlKitOrientedFrame>()
        try {
            recoveryExecutor.execute {
                try {
                    completion.setResult(detectUpright(bitmap))
                } catch (error: Exception) {
                    completion.setException(error)
                } catch (error: OutOfMemoryError) {
                    completion.trySetException(RuntimeException("ML Kit orientation recovery ran out of memory", error))
                } catch (error: Throwable) {
                    // A fatal/unexpected throwable must not leave the returned Task
                    // permanently pending: shared-core in-flight accounting is tied
                    // to this Task's terminal state. TaskCompletionSource accepts Exception.
                    completion.trySetException(error as? Exception ?: RuntimeException("Unexpected ML Kit orientation recovery failure", error))
                    if (error is Error) throw error
                }
            }
        } catch (error: Exception) {
            completion.trySetException(error)
        } catch (error: Throwable) {
            completion.trySetException(error as? Exception ?: RuntimeException("Unexpected ML Kit orientation submission failure", error))
            if (error is Error) throw error
        }
        return completion.task
    }

    fun detectUpright(bitmap: Bitmap): MlKitOrientedFrame {
        val started = System.nanoTime()

        // Once a face orientation has been resolved, apply that same single
        // rotation to each new camera frame. Do not search additional angles
        // or send a later stage a differently oriented image.
        val lockedRotation = lockedUprightRotationDegrees.get()
        if (lockedRotation != 0) {
            var lockedBitmap: Bitmap? = null
            try {
                val rotatedFrame = rotateFrame(bitmap, lockedRotation)
                lockedBitmap = rotatedFrame
                val lockedDetection = detectOnce(rotatedFrame)
                val frameResult = MlKitOrientedFrame(
                    rotatedFrame,
                    lockedDetection.copy(
                        elapsedNanos = System.nanoTime() - started,
                        recoveryRotationDegrees = lockedRotation,
                        recoveryAttempts = 1
                    )
                )

                if (lockedDetection.errorMessage != null) {
                    lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                    lockedMissingFaceFrames.set(0)
                    return frameResult
                }

                if (lockedDetection.faces.isEmpty()) {
                    val missingFrames = lockedMissingFaceFrames.incrementAndGet()
                    if (missingFrames >= 3) {
                        // Clear the stale lock for the next frame. This frame has
                        // already used its one inference; never launch another scan.
                        lockedMissingFaceFrames.set(0)
                        lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                    }
                    return frameResult
                }

                lockedMissingFaceFrames.set(0)
                // A detected, eligible face keeps the orientation lock. Missing
                // contours/landmarks are not identity loss and must not trigger a
                // second search path or make an otherwise usable eye-probability frame UNKNOWN.
                val lockedFaceCount = eligibleFaceCount(
                    lockedDetection, rotatedFrame.width, rotatedFrame.height
                )
                if (lockedFaceCount == 1) {
                    return frameResult
                }

                // Ambiguous/missing face: release the stale lock and let the next
                // frame perform at most one evidence-based quarter-turn retry.
                lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                return frameResult
            } catch (error: Exception) {
                lockedBitmap?.takeIf { !it.isRecycled }?.recycle()
                lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                return MlKitOrientedFrame(
                    bitmap,
                    MlKitFaceDetectionResult(
                        0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                        "Locked orientation recovery failed: " +
                            error.javaClass.simpleName + ": " + (error.message ?: "no message")
                    )
                )
            } catch (_: OutOfMemoryError) {
                lockedBitmap?.takeIf { !it.isRecycled }?.recycle()
                lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                return MlKitOrientedFrame(
                    bitmap,
                    MlKitFaceDetectionResult(
                        0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                        "OutOfMemoryError while applying the locked upright rotation"
                    )
                )
            } catch (error: Throwable) {
                lockedBitmap?.takeIf { !it.isRecycled }?.recycle()
                lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                throw error
            }
        }

        val first = detectOnce(bitmap)
        // A detector/resource failure is not evidence that the frame contains no face.
        // Return it as a technical failure instead of launching orientation probes.
        if (first.errorMessage != null) {
            return MlKitOrientedFrame(
                bitmap,
                first.copy(elapsedNanos = System.nanoTime() - started)
            )
        }
        val sidewaysCorrection = sideLyingRecoveryCorrection(first, bitmap.width, bitmap.height)
        if (sidewaysCorrection == null) {
            // No face, incomplete eye evidence, or no strong side-lying angle:
            // keep this frame to the single normal inference. In particular,
            // NO_FACE is never used as a reason to launch blind rotation scans.
            return MlKitOrientedFrame(
                bitmap,
                first.copy(elapsedNanos = System.nanoTime() - started)
            )
        }

        val now = System.nanoTime()
        val previous = lastRecoveryNanos.get()
        if (now - previous < 700_000_000L) {
            return MlKitOrientedFrame(
                bitmap,
                first.copy(elapsedNanos = System.nanoTime() - started)
            )
        }
        lastRecoveryNanos.set(now)

        // Strong image-space evidence of a sideways face permits exactly one
        // quarter-turn retry. No diagonal, 180-degree, or blind no-face sweep.
        var candidateBitmap: Bitmap? = null
        try {
            val rotated = rotateFrame(bitmap, sidewaysCorrection)
            candidateBitmap = rotated
            val candidate = detectOnce(rotated)
            // The retry only discovers and locks the upright face box. Eye
            // contour completeness and facial landmark order are not discovery gates;
            // eye probabilities are evaluated by the shared core independently.
            val reliableUprightCandidate = candidate.errorMessage == null &&
                eligibleFaceCount(candidate, rotated.width, rotated.height) == 1

            if (reliableUprightCandidate) {
                lockedUprightRotationDegrees.set(sidewaysCorrection)
                lockedMissingFaceFrames.set(0)
                val result = MlKitOrientedFrame(
                    rotated,
                    candidate.copy(
                        elapsedNanos = System.nanoTime() - started,
                        recoveryRotationDegrees = sidewaysCorrection,
                        recoveryAttempts = 1
                    )
                )
                // Transfer the candidate bitmap to the caller.
                candidateBitmap = null
                return result
            }

            // The first inference remains valid evidence even if the optional
            // orientation retry fails or cannot prove an upright face.
            return MlKitOrientedFrame(
                bitmap,
                first.copy(
                    elapsedNanos = System.nanoTime() - started,
                    recoveryAttempts = 1
                )
            )
        } catch (_: Exception) {
            return MlKitOrientedFrame(
                bitmap,
                first.copy(
                    elapsedNanos = System.nanoTime() - started,
                    recoveryAttempts = 1
                )
            )
        } catch (_: OutOfMemoryError) {
            // A failed optional retry must not discard the successful first pass.
            return MlKitOrientedFrame(
                bitmap,
                first.copy(
                    elapsedNanos = System.nanoTime() - started,
                    recoveryAttempts = 1
                )
            )
        } finally {
            candidateBitmap?.takeIf { it !== bitmap && !it.isRecycled }?.recycle()
        }
    }

    /** Queue posture-state reset behind all previously submitted detector work. */
    fun resetOrientationRecoveryAsync(): Task<Void> {
        val completion = TaskCompletionSource<Void>()
        try {
            recoveryExecutor.execute {
                try {
                    lockedUprightRotationDegrees.set(0)
                    lockedMissingFaceFrames.set(0)
                    lastRecoveryNanos.set(0L)
                    completion.trySetResult(null)
                } catch (error: Throwable) {
                    completion.trySetException(error as? Exception ?: RuntimeException("Unexpected ML Kit posture reset failure", error))
                    if (error is Error) throw error
                }
            }
        } catch (error: Throwable) {
            completion.trySetException(error as? Exception ?: RuntimeException("Unexpected ML Kit posture reset submission failure", error))
            if (error is Error) throw error
        }
        return completion.task
    }

    /** Retained for callers that only use a newly-created, idle detector. */
    fun resetOrientationRecovery() {
        lockedUprightRotationDegrees.set(0)
        lockedMissingFaceFrames.set(0)
        lastRecoveryNanos.set(0L)
    }

    private fun rotateFrame(source: Bitmap, degrees: Int): Bitmap {
        val normalized = ((degrees % 360) + 360) % 360
        if (normalized == 0) return source
        val matrix = Matrix().apply { setRotate(degrees.toFloat()) }
        val bounds = RectF(0f, 0f, source.width.toFloat(), source.height.toFloat())
        matrix.mapRect(bounds)
        matrix.postTranslate(-bounds.left, -bounds.top)
        return Bitmap.createBitmap(
            source, 0, 0, source.width, source.height, matrix, true
        )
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
        // Discovery is box-first: do not require complete eye contours, nose/mouth
        // order, or bilateral geometry before allowing a sideways face to be recovered.
        // Euler Z is available from ML Kit even when contour output is incomplete.
        val pose = result.poseData.getOrNull(targetIndex) ?: return null
        val roll = pose.eyeLineAngleDegrees?.takeIf { it.isFinite() }
            ?: pose.eulerZDegrees.takeIf { it.isFinite() }
            ?: return null
        return FaceOrientationRecoveryPolicy.quarterTurnForSideLying(roll)
    }

    private fun detectOnce(bitmap: Bitmap): MlKitFaceDetectionResult =
        detectOnce(bitmap.width, bitmap.height, false) {
            val copy = bitmap.copy(Bitmap.Config.ARGB_8888, false)
                ?: throw IllegalStateException("Unable to create ML Kit inference bitmap")
            try {
                InputImage.fromBitmap(copy, 0) to { if (!copy.isRecycled) copy.recycle() }
            } catch (error: Throwable) {
                try { if (!copy.isRecycled) copy.recycle() } catch (_: Throwable) {}
                throw error
            }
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
                MlKitFaceDetectionResult(0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                    "Invalid NV21 frame dimensions or rotation"),
                0, 0
            )
        val (baseWidth, baseHeight) = dimensions
        val lockedRotation = lockedUprightRotationDegrees.get()
        if (lockedRotation != 0) {
            val combined = normalizeCameraRotationDegrees(rotation + lockedRotation)
            val (rotatedWidth, rotatedHeight) = requireNotNull(orientedFrameDimensions(width, height, combined))
            val detection = detectOnce(nv21Buffer, width, height, combined)
            if (detection.errorMessage != null) {
                lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                lockedMissingFaceFrames.set(0)
                return MlKitOrientedFrame(null, detection.copy(elapsedNanos = System.nanoTime() - started), baseWidth, baseHeight)
            }
            if (detection.faces.isEmpty()) {
                if (lockedMissingFaceFrames.incrementAndGet() >= 3) {
                    lockedMissingFaceFrames.set(0)
                    lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                }
            } else {
                lockedMissingFaceFrames.set(0)
                if (eligibleFaceCount(detection, rotatedWidth, rotatedHeight) != 1) {
                    lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                }
            }
            val mapped = mapRecoveryDetection(detection, baseWidth, baseHeight, lockedRotation)
                ?: return MlKitOrientedFrame(null, detection.copy(
                    elapsedNanos = System.nanoTime() - started,
                    errorMessage = "Unable to map recovered NV21 coordinates to CameraX space"
                ), baseWidth, baseHeight)
            return MlKitOrientedFrame(null, mapped.copy(
                elapsedNanos = System.nanoTime() - started,
                recoveryAttempts = 1
            ), baseWidth, baseHeight)
        }

        val first = detectOnce(nv21Buffer, width, height, rotation)
        if (first.errorMessage != null) {
            return MlKitOrientedFrame(null, first.copy(elapsedNanos = System.nanoTime() - started), baseWidth, baseHeight)
        }
        val correction = sideLyingRecoveryCorrection(first, baseWidth, baseHeight)
            ?: return MlKitOrientedFrame(null, first.copy(elapsedNanos = System.nanoTime() - started), baseWidth, baseHeight)
        val now = System.nanoTime()
        if (now - lastRecoveryNanos.get() < 700_000_000L) {
            return MlKitOrientedFrame(null, first.copy(elapsedNanos = System.nanoTime() - started), baseWidth, baseHeight)
        }
        lastRecoveryNanos.set(now)
        val recoveryRotation = normalizeCameraRotationDegrees(correction)
        val combined = normalizeCameraRotationDegrees(rotation + recoveryRotation)
        val (recoveryWidth, recoveryHeight) = requireNotNull(orientedFrameDimensions(width, height, combined))
        val candidate = detectOnce(nv21Buffer, width, height, combined)
        if (candidate.errorMessage == null && eligibleFaceCount(candidate, recoveryWidth, recoveryHeight) == 1) {
            val mapped = mapRecoveryDetection(candidate, baseWidth, baseHeight, recoveryRotation)
            if (mapped != null) {
                lockedUprightRotationDegrees.set(recoveryRotation)
                lockedMissingFaceFrames.set(0)
                return MlKitOrientedFrame(null, mapped.copy(
                    elapsedNanos = System.nanoTime() - started,
                    recoveryAttempts = 1
                ), baseWidth, baseHeight)
            }
        }
        return MlKitOrientedFrame(null, first.copy(
            elapsedNanos = System.nanoTime() - started,
            recoveryAttempts = 1
        ), baseWidth, baseHeight)
    }

    private fun detectOnce(
        nv21Buffer: java.nio.ByteBuffer,
        width: Int,
        height: Int,
        rotationDegrees: Int
    ): MlKitFaceDetectionResult =
        detectOnce(width, height, true) {
            val buffer = nv21Buffer.duplicate().apply { position(0) }
            InputImage.fromByteBuffer(
                buffer,
                width,
                height,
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

            val rawFaces = mapped.map { it.first }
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
                rawFaces = rawFaces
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
            closeRequested = true
        }
        // ThreadPoolExecutor.terminated() performs the close handoff. This avoids
        // creating a separate waiter thread and still drains queued recovery work.
        recoveryExecutor.shutdown()
    }
}
