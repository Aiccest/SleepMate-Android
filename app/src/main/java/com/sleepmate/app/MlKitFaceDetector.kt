package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.RectF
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
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min

private const val MLKIT_MIN_VISIBLE_FACE_AREA_RATIO = 0.45f
private const val MIN_COMPLETE_EYE_CONTOUR_POINTS = 6
private const val ROLL_RECOVERY_THRESHOLD_DEGREES = 25f
private const val LOCKED_MISSING_ORDER_GRACE_FRAMES = 3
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
 * Per-face ML Kit pose and complete eye-contour data, in the exact input bitmap
 * coordinates. Contour centroids are retained for overlays and face alignment.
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
 * The selected upright bitmap and the ML Kit result measured in that bitmap's
 * own coordinates. The caller owns the returned bitmap and must recycle it.
 */
internal data class MlKitOrientedFrame(
    val bitmap: Bitmap,
    val detection: MlKitFaceDetectionResult
)

/**
 * ML Kit face-detection adapter shared by formal monitoring and the recognition
 * experiment. It returns ML Kit face boxes, eye probabilities, pose and contour
 * data in the selected bitmap's coordinate space. Stable target tracking and
 * identity protection are applied downstream by FaceValidationEngine.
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
    private val lockedMissingOrderFrames = AtomicInteger(0)
    private val lockedMissingFaceFrames = AtomicInteger(0)
    // ML Kit Tasks cannot be cancelled by Tasks.await timeout. Each Task therefore
    // receives an isolated input bitmap whose lifetime is tied to the real Task.
    private val inferenceLifecycleLock = Any()
    private var pendingInferenceTasks = 0
    private val maxPendingInferenceTasks = 3
    private var recoveryExecutorTerminated = false
    private var closeRequested = false
    private var detectorClosed = false

    init {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            // Match the downstream 5% face-width gate instead of ML Kit's
            // larger default minimum, allowing smaller distant faces to be
            // proposed without weakening contour or eye-probability validation.
            .setMinFaceSize(0.05f)
            .build()
        detector = FaceDetection.getClient(options)
    }

    /**
     * Resolve the face's in-frame roll once, then return the selected upright
     * bitmap together with the detection already performed on that exact bitmap.
     *
     * Rotation candidates are discovery probes only. Once one orientation wins,
     * downstream validation, contours, eye crops, preview and saved samples all
     * use that same bitmap. Detection coordinates remain in its coordinates;
     * they are not mapped back and then re-rotated by later stages.
     */
    fun detectUprightAsync(bitmap: Bitmap, forceRecovery: Boolean = false): Task<MlKitOrientedFrame> {
        val completion = TaskCompletionSource<MlKitOrientedFrame>()
        try {
            recoveryExecutor.execute {
                try {
                    completion.setResult(detectUpright(bitmap, forceRecovery))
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

    fun detectUpright(bitmap: Bitmap, forceRecovery: Boolean = false): MlKitOrientedFrame {
        val started = System.nanoTime()

        // Once a face orientation has been resolved, apply that same single
        // rotation to each new camera frame. Do not re-run the multi-angle
        // search or send a later stage a differently oriented image.
        val lockedRotation = lockedUprightRotationDegrees.get()
        if (lockedRotation != 0) {
            var lockedBitmap: Bitmap? = null
            try {
                val rotatedFrame = rotateFrame(bitmap, lockedRotation)
                lockedBitmap = rotatedFrame
                val lockedDetection = detectOnce(rotatedFrame)
                if (lockedDetection.errorMessage != null) {
                    lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                    return MlKitOrientedFrame(rotatedFrame, lockedDetection.copy(
                        elapsedNanos = System.nanoTime() - started,
                        recoveryRotationDegrees = lockedRotation,
                        recoveryAttempts = 1
                    ))
                }
                if (lockedDetection.faces.isEmpty()) {
                    val missingFrames = lockedMissingFaceFrames.incrementAndGet()
                    if (missingFrames < 3) {
                        return MlKitOrientedFrame(
                            rotatedFrame,
                            lockedDetection.copy(
                                elapsedNanos = System.nanoTime() - started,
                                recoveryRotationDegrees = lockedRotation,
                                recoveryAttempts = 1
                            )
                        )
                    }
                    // Three consecutive no-face frames invalidate a stale posture lock.
                    // The current frame immediately falls through to a fresh blind search.
                    lockedMissingFaceFrames.set(-1)
                    lockedMissingOrderFrames.set(0)
                    lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                    rotatedFrame.recycle()
                    lockedBitmap = null
                } else {
                    lockedMissingFaceFrames.set(0)
                }
                if (lockedDetection.faces.isNotEmpty()) {
                val lockedHasCompletePair = hasEligibleCompleteBilateralContours(
                    lockedDetection, rotatedFrame.width, rotatedFrame.height
                )
                val lockedRoll = minimumEligibleCompleteContourRoll(
                    lockedDetection, rotatedFrame.width, rotatedFrame.height
                )
                val lockedHasUprightOrder = hasEligibleUprightFacialOrder(
                    lockedDetection, rotatedFrame.width, rotatedFrame.height
                )
                val hasExplicitlyReversedOrder = hasEligibleCompletePairWithReversedOrder(
                    lockedDetection, rotatedFrame.width, rotatedFrame.height
                )
                // Keep an established orientation briefly when ML Kit returns a
                // complete bilateral eye pair and low residual roll but temporarily
                // cannot prove facial order. Only an explicitly reversed order
                // invalidates the lock immediately; the grace remains bounded.
                val tolerateUnconfirmedOrder = lockedHasCompletePair && !lockedHasUprightOrder &&
                    !hasExplicitlyReversedOrder &&
                    lockedRoll < ROLL_RECOVERY_THRESHOLD_DEGREES &&
                    lockedMissingOrderFrames.incrementAndGet() <= LOCKED_MISSING_ORDER_GRACE_FRAMES
                if (lockedHasUprightOrder) lockedMissingOrderFrames.set(0)
                // Once upright orientation has been confirmed, tolerate a few
                // consecutive uncertain-order frames. A measured reversed facial
                // order is never tolerated.
                if (lockedHasCompletePair && (lockedHasUprightOrder || tolerateUnconfirmedOrder) &&
                    !hasExplicitlyReversedOrder && lockedRoll < ROLL_RECOVERY_THRESHOLD_DEGREES) {
                    return MlKitOrientedFrame(
                        rotatedFrame,
                        lockedDetection.copy(
                            elapsedNanos = System.nanoTime() - started,
                            recoveryRotationDegrees = lockedRotation,
                            recoveryAttempts = 1
                        )
                    )
                }

                lockedMissingOrderFrames.set(0)
                // Missing faces, incomplete bilateral contours, or renewed
                // roll invalidate the lock. Strong sideways-eye evidence bypasses
                // the throttle below so a new sideways pose is not delayed.
                val now = System.nanoTime()
                val previous = lastRecoveryNanos.get()
                // Explicitly reversed facial order is not granted the temporary
                // missing-order grace period. A new search still follows the
                // normal 700 ms recovery throttle to avoid repeated multi-face probes.
                if (!forceRecovery && !(lockedHasCompletePair && lockedRoll >= ROLL_RECOVERY_THRESHOLD_DEGREES) &&
                    (now - previous < 700_000_000L ||
                    !lastRecoveryNanos.compareAndSet(previous, now))
                ) {
                    return MlKitOrientedFrame(
                        rotatedFrame,
                        lockedDetection.copy(
                            elapsedNanos = System.nanoTime() - started,
                            recoveryRotationDegrees = lockedRotation,
                            recoveryAttempts = 1
                        )
                    )
                }
                if (forceRecovery) lastRecoveryNanos.set(now)

                rotatedFrame.recycle()
                lockedBitmap = null
                lockedUprightRotationDegrees.compareAndSet(lockedRotation, 0)
                }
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
                // Fatal/unexpected failures must not strand the temporary locked
                // rotation bitmap. The async boundary completes its Task then
                // rethrows Error to preserve fatal failure semantics.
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
        if (!forceRecovery && now - previous < 700_000_000L) {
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
            val reliableUprightCandidate = candidate.errorMessage == null &&
                eligibleCompleteFaceCount(candidate, rotated.width, rotated.height) == 1 &&
                hasEligibleUprightFacialOrder(candidate, rotated.width, rotated.height) &&
                minimumEligibleCompleteContourRoll(candidate, rotated.width, rotated.height) <
                    ROLL_RECOVERY_THRESHOLD_DEGREES

            if (reliableUprightCandidate) {
                lockedUprightRotationDegrees.set(sidewaysCorrection)
                lockedMissingOrderFrames.set(0)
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
                    lockedMissingOrderFrames.set(0)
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
        lockedMissingOrderFrames.set(0)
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

    private fun hasEligibleCompleteBilateralContours(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Boolean = result.faces.indices.any { index ->
        val face = result.faces[index]
        val pose = result.poseData.getOrNull(index) ?: return@any false
        val widthRatio = (face.right - face.left) / frameWidth.toFloat()
        widthRatio >= 0.05f &&
            faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
            pose.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            pose.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
    }

    private fun eligibleCompleteFaceCount(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Int = result.faces.indices.count { index ->
        val face = result.faces[index]
        val pose = result.poseData.getOrNull(index)
        (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
            faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
            pose != null &&
            pose.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            pose.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
    }

    private fun sideLyingRecoveryCorrection(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Int? {
        val eligibleIndexes = result.faces.indices.filter { index ->
            val face = result.faces[index]
            val pose = result.poseData.getOrNull(index)
            (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
                faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
                pose != null &&
                pose.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
                pose.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
        }
        // The formal monitor tracks one subject. Multiple eligible faces are
        // ambiguous and must not drive a posture correction for the whole frame.
        if (eligibleIndexes.size != 1) return null
        val largestEligibleIndex = eligibleIndexes.single()

        val eyeLineAngle = result.poseData.getOrNull(largestEligibleIndex)
            ?.eyeLineAngleDegrees
        return FaceOrientationRecoveryPolicy.quarterTurnForSideLying(eyeLineAngle)
    }

    /**
     * A complete eye pair and Euler Z≈0 do not prove that the face is upright:
     * an upside-down face can satisfy both. Require the image-space facial
     * sequence eyes -> nose -> mouth to descend, and the eye axis to be near
     * horizontal. Distances are normalized by the detected face height.
     */
    private fun hasEligibleUprightFacialOrder(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Boolean = result.faces.indices.any { index ->
        val face = result.faces[index]
        val pose = result.poseData.getOrNull(index) ?: return@any false
        val faceHeight = face.bottom - face.top
        val nose = pose.noseCenter
        val mouth = pose.mouthCenter
        (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
            faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
            pose.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            pose.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            pose.uprightOrderValid &&
            faceHeight > 0f &&
            nose != null && mouth != null &&
            (nose.y - eyeCenterY(pose)) / faceHeight >= 0.025f &&
            (mouth.y - nose.y) / faceHeight >= 0.015f &&
            // Initial roll is measured separately; it must not invalidate facial order.
            pose.eyeLineAngleDegrees?.isFinite() == true
    }

    private fun hasEligibleCompletePairWithMissingOrderData(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Boolean = result.faces.indices.any { index ->
        val face = result.faces[index]
        val pose = result.poseData.getOrNull(index) ?: return@any false
        val eligible = (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
            faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
            pose.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            pose.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            pose.eyeLineAngleDegrees?.isFinite() == true
        eligible && (pose.noseCenter == null || pose.mouthCenter == null)
    }

    private fun hasEligibleCompletePairWithReversedOrder(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Boolean = result.faces.indices.any { index ->
        val face = result.faces[index]
        val pose = result.poseData.getOrNull(index) ?: return@any false
        val faceHeight = face.bottom - face.top
        val nose = pose.noseCenter
        val mouth = pose.mouthCenter
        val eligible = (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
            faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
            pose.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            pose.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
        eligible && faceHeight > 0f && nose != null && mouth != null &&
            ((nose.y - eyeCenterY(pose)) / faceHeight < 0.025f ||
                (mouth.y - nose.y) / faceHeight < 0.015f)
    }

    private fun eyeCenterY(pose: MlKitFacePose): Float =
        ((pose.leftEyeContour.sumOf { it.y.toDouble() } / pose.leftEyeContour.size) +
            (pose.rightEyeContour.sumOf { it.y.toDouble() } / pose.rightEyeContour.size)).toFloat() / 2f

    private fun minimumEligibleCompleteContourRoll(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Float = result.faces.indices.asSequence()
        .filter { index ->
            val face = result.faces[index]
            val pose = result.poseData.getOrNull(index)
            (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
                faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
                pose != null &&
                pose.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
                pose.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
        }
        .map { index ->
            val pose = result.poseData[index]
            // Use the measured eye-contour axis for residual in-frame roll;
            // Euler Z is only a fallback when contour geometry is unavailable.
            val roll = pose.eyeLineAngleDegrees?.takeIf { it.isFinite() }
                ?: pose.eulerZDegrees
            if (roll.isFinite()) abs(roll) else 180f
        }
        .minOrNull() ?: 180f

    private fun detectOnce(bitmap: Bitmap): MlKitFaceDetectionResult {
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
            // Do not lend caller-owned/candidate bitmaps to ML Kit: a timed-out
            // Task may continue reading its input after this method has returned.
            val inferenceBitmap = try {
                bitmap.copy(Bitmap.Config.ARGB_8888, false)
                    ?: throw IllegalStateException("Unable to create ML Kit inference bitmap")
            } catch (error: Throwable) {
                finishInferenceTask()
                throw error
            }
            // Allocate the completion guard and cleanup closure before submitting
            // work to ML Kit. If either allocation fails, no Task is left running
            // without an owner capable of releasing its input bitmap and capacity.
            val inferenceOwnershipReleased = try {
                AtomicBoolean(false)
            } catch (error: Throwable) {
                try {
                    inferenceBitmap.takeIf { !it.isRecycled }?.recycle()
                } finally {
                    finishInferenceTask()
                }
                throw error
            }
            val releaseInferenceOwnership: () -> Unit = try {
                {
                    if (inferenceOwnershipReleased.compareAndSet(false, true)) {
                        try {
                            if (!inferenceBitmap.isRecycled) inferenceBitmap.recycle()
                        } finally {
                            finishInferenceTask()
                        }
                    }
                }
            } catch (error: Throwable) {
                try {
                    inferenceBitmap.takeIf { !it.isRecycled }?.recycle()
                } finally {
                    finishInferenceTask()
                }
                throw error
            }
            val inferenceTask = try {
                detector.process(InputImage.fromBitmap(inferenceBitmap, 0))
            } catch (error: Throwable) {
                try {
                    inferenceBitmap.takeIf { !it.isRecycled }?.recycle()
                } finally {
                    finishInferenceTask()
                }
                throw error
            }
            // This listener follows the underlying Google Task, not the 3-second
            // synchronous wait, so a timed-out inference retains its input until
            // ML Kit itself reaches a terminal state. The guard releases once.
            try {
                // Use a direct completion executor: releasing the inference copy
                // must not depend on a UI/default executor remaining available.
                inferenceTask.addOnCompleteListener(
                    java.util.concurrent.Executor { command -> command.run() }
                ) {
                    releaseInferenceOwnership()
                }
            } catch (error: Throwable) {
                // Registration failure does not mean ML Kit stopped reading the
                // bitmap. Wait for the underlying task itself before releasing
                // its input and returning the reserved inference capacity.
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
            val detected = Tasks.await(inferenceTask, 3, TimeUnit.SECONDS)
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
                val eyeLineAngle = if (leftContourCenter != null && rightContourCenter != null) {
                    var angle = Math.toDegrees(atan2(
                        (rightContourCenter.y - leftContourCenter.y).toDouble(),
                        (rightContourCenter.x - leftContourCenter.x).toDouble()
                    )).toFloat()
                    if (angle > 90f) angle -= 180f
                    if (angle < -90f) angle += 180f
                    angle
                } else null
                val eyeCenter = if (leftContourCenter != null && rightContourCenter != null) {
                    MlKitFacePoint(
                        (leftContourCenter.x + rightContourCenter.x) / 2f,
                        (leftContourCenter.y + rightContourCenter.y) / 2f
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
                    (it.right - it.left) / bitmap.width.toFloat() >= 0.05f &&
                        faceVisibleAreaRatio(it, bitmap.width, bitmap.height) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO
                },
                elapsedNanos = System.nanoTime() - started,
                faces = faces,
                poseData = poseData,
                rawFaces = rawFaces
            )
        } catch (error: InterruptedException) {
            // Tasks.await clears the interrupt when it throws. Preserve the
            // worker's cancellation signal while reporting a technical failure,
            // never a no-face result; the Task's completion listener still owns
            // and releases its isolated input bitmap.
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
