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
import kotlin.math.roundToInt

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
        val hasEligibleCompletePair = hasEligibleCompleteBilateralContours(
            first, bitmap.width, bitmap.height
        )
        val firstHasUprightOrder = hasEligibleUprightFacialOrder(first, bitmap.width, bitmap.height)
        val firstNeedsRollRecovery = hasEligibleCompletePair &&
            minimumEligibleCompleteContourRoll(first, bitmap.width, bitmap.height) >=
                ROLL_RECOVERY_THRESHOLD_DEGREES
        // A face can be perfectly horizontal in image space while upside down.
        // In that case roll alone is near zero, but the facial order is reversed;
        // it must trigger orientation recovery just like a large-roll face.
        val firstNeedsOrientationRecovery = hasEligibleCompletePair &&
            (!firstHasUprightOrder || firstNeedsRollRecovery)
        if (hasEligibleCompletePair && firstHasUprightOrder && !firstNeedsRollRecovery) {
            lockedUprightRotationDegrees.set(0)
            return MlKitOrientedFrame(
                bitmap,
                first.copy(elapsedNanos = System.nanoTime() - started)
            )
        }

        val now = System.nanoTime()
        val previous = lastRecoveryNanos.get()
        val lockWasClearedAfterMissingFaces = lockedMissingFaceFrames.compareAndSet(-1, 0)
        val recoveryThrottleNanos = if (first.faces.isEmpty()) 500_000_000L else 700_000_000L
        // A face that needs posture recovery, or a lock just invalidated by
        // three no-face frames, bypasses the generic throttle. Blind searches
        // without any face evidence are limited to one every 500 ms.
        if (!forceRecovery && !lockWasClearedAfterMissingFaces &&
            !firstNeedsOrientationRecovery && now - previous < recoveryThrottleNanos
        ) {
            return MlKitOrientedFrame(
                bitmap,
                first.copy(elapsedNanos = System.nanoTime() - started)
            )
        }
        lastRecoveryNanos.set(now)

        var bestBitmap = bitmap
        var best = first
        var bestRotation = 0
        var bestScore = detectionQuality(first, bitmap.width, bitmap.height)
        var attempts = 0
        var probeFailure: MlKitFaceDetectionResult? = null
        // The winning candidate remains locally owned until the final frame is
        // returned. Any unexpected Throwable during scoring or fallback search
        // must release it rather than leak a rotated bitmap.
        var ownershipTransferred = false
        try {
        fun bestIsReliableUpright(): Boolean =
            bestRotation != 0 &&
                hasEligibleCompleteBilateralContours(best, bestBitmap.width, bestBitmap.height) &&
                hasEligibleUprightFacialOrder(best, bestBitmap.width, bestBitmap.height) &&
                minimumEligibleCompleteContourRoll(best, bestBitmap.width, bestBitmap.height) <
                    ROLL_RECOVERY_THRESHOLD_DEGREES

        fun probeCandidates(angles: List<Int>, stopAfterReliableUpright: Boolean) {
            for (degrees in angles) {
                var candidateBitmap: Bitmap? = null
                var keepCandidate = false
                try {
                    // Evaluate both signed quarter-turns without using device or
                    // bitmap aspect ratio as a proxy for the face's own direction.
                    val matrix = Matrix().apply { setRotate(degrees.toFloat()) }
                    val bounds = RectF(0f, 0f, bitmap.width.toFloat(), bitmap.height.toFloat())
                    matrix.mapRect(bounds)
                    matrix.postTranslate(-bounds.left, -bounds.top)
                    val rotatedCandidate = Bitmap.createBitmap(
                        bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true
                    )
                    candidateBitmap = rotatedCandidate
                    attempts++
                    val candidate = detectOnce(rotatedCandidate)
                    if (candidate.errorMessage != null) {
                        probeFailure = candidate
                        return
                    }
                    val score = detectionQuality(
                        candidate, rotatedCandidate.width, rotatedCandidate.height
                    )
                    if (score > bestScore) {
                        if (bestBitmap !== bitmap && bestBitmap !== rotatedCandidate &&
                            !bestBitmap.isRecycled
                        ) bestBitmap.recycle()
                        bestBitmap = rotatedCandidate
                        best = candidate
                        bestRotation = degrees
                        bestScore = score
                        keepCandidate = true
                    }
                    val reliable = bestRotation != 0 &&
                        hasEligibleCompleteBilateralContours(best, bestBitmap.width, bestBitmap.height) &&
                        hasEligibleUprightFacialOrder(best, bestBitmap.width, bestBitmap.height) &&
                        minimumEligibleCompleteContourRoll(best, bestBitmap.width, bestBitmap.height) <
                            ROLL_RECOVERY_THRESHOLD_DEGREES
                    if (stopAfterReliableUpright && reliable) return
                } catch (error: Exception) {
                    probeFailure = MlKitFaceDetectionResult(
                        0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                        "Orientation candidate $degrees failed: " +
                            error.javaClass.simpleName + ": " + (error.message ?: "no message")
                    )
                    return
                } catch (_: OutOfMemoryError) {
                    probeFailure = MlKitFaceDetectionResult(
                        0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                        "OutOfMemoryError while creating or evaluating orientation candidate $degrees"
                    )
                    return
                } finally {
                    candidateBitmap?.takeIf {
                        !keepCandidate && it !== bitmap && !it.isRecycled
                    }?.recycle()
                }
            }
        }

        // Tier 1: test both quarter-turns. Stop once a candidate has a validated
        // face, complete bilateral eye contours and sufficiently upright roll.
        probeCandidates(listOf(-90, 90), stopAfterReliableUpright = true)
        probeFailure?.let { failure ->
            if (!bestIsReliableUpright()) {
                if (bestBitmap !== bitmap && !bestBitmap.isRecycled) bestBitmap.recycle()
                return MlKitOrientedFrame(
                    bitmap,
                    failure.copy(
                        elapsedNanos = System.nanoTime() - started,
                        recoveryAttempts = attempts
                    )
                )
            }
            // A fully validated upright candidate already exists. A later
            // optional fallback failure must not discard that reliable result.
            probeFailure = null
        }
        val quarterTurnIsReliable = bestRotation != 0 &&
            hasEligibleCompleteBilateralContours(best, bestBitmap.width, bestBitmap.height) &&
            hasEligibleUprightFacialOrder(best, bestBitmap.width, bestBitmap.height) &&
            minimumEligibleCompleteContourRoll(best, bestBitmap.width, bestBitmap.height) <
                ROLL_RECOVERY_THRESHOLD_DEGREES

        // Tier 2: only when neither quarter-turn is reliable, try diagonal and
        // 180-degree fallbacks plus measured-roll corrections.
        if (!quarterTurnIsReliable) {
            val secondaryAngles = if (first.faces.isEmpty() && best.faces.isEmpty()) {
                // A stale orientation lock may hide a face whose roll is diagonal.
                // After the fast cardinal probes, retain a bounded blind fallback
                // across the remaining diagonal orientations instead of stopping at 180°.
                listOf(180, -45, 45, 135, -135)
            } else {
                adaptiveRecoveryRotationCandidates(first, bitmap.width, bitmap.height)
                    .filterNot { it == -90 || it == 90 }
            }
            probeCandidates(secondaryAngles, stopAfterReliableUpright = false)
            probeFailure?.let { failure ->
                if (!bestIsReliableUpright()) {
                    if (bestBitmap !== bitmap && !bestBitmap.isRecycled) bestBitmap.recycle()
                    return MlKitOrientedFrame(
                        bitmap,
                        failure.copy(
                            elapsedNanos = System.nanoTime() - started,
                            recoveryAttempts = attempts
                        )
                    )
                }
                // Keep the already validated upright candidate.
                probeFailure = null
            }
        }

        if (bestRotation != 0 &&
            hasEligibleCompleteBilateralContours(best, bestBitmap.width, bestBitmap.height) &&
            hasEligibleUprightFacialOrder(best, bestBitmap.width, bestBitmap.height) &&
            minimumEligibleCompleteContourRoll(best, bestBitmap.width, bestBitmap.height) <
                ROLL_RECOVERY_THRESHOLD_DEGREES
        ) {
            lockedUprightRotationDegrees.set(bestRotation)
            lockedMissingOrderFrames.set(0)
            lockedMissingFaceFrames.set(0)
        } else {
            lockedUprightRotationDegrees.set(0)
            lockedMissingOrderFrames.set(0)
            lockedMissingFaceFrames.set(0)
        }
        val result = MlKitOrientedFrame(
            bestBitmap,
            best.copy(
                elapsedNanos = System.nanoTime() - started,
                recoveryRotationDegrees = bestRotation,
                recoveryAttempts = attempts
            )
        )
        ownershipTransferred = true
        return result
        } finally {
            if (!ownershipTransferred && bestBitmap !== bitmap && !bestBitmap.isRecycled) {
                bestBitmap.recycle()
            }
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

    private fun hasEligibleUprightFace(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Boolean = result.faces.indices.any { index ->
        val face = result.faces[index]
        val pose = result.poseData.getOrNull(index) ?: return@any false
        (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
            faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
            pose.eulerZDegrees.isFinite() &&
            abs(pose.eulerZDegrees) < ROLL_RECOVERY_THRESHOLD_DEGREES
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

    /**
     * Build a bounded recovery search from ML Kit's face roll. A 10-degree
     * quantized estimate plus nearby offsets handles oblique side-lying poses
     * without exhaustively rotating every frame. The established cardinal
     * retries remain as fallback when the face is missing or its pose is invalid.
     */
    private fun adaptiveRecoveryRotationCandidates(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): List<Int> {
        // Horizontal-in-frame faces must be discovered before relying on
        // Euler Z: when ML Kit misses a sideways face, there is no pose angle
        // to read. Rotate the whole frame by +/-90 degrees first so a
        // landscape-oriented face is presented upright to ML Kit.
        val angles = linkedSetOf<Int>()
        angles += -90
        angles += 90

        val largestEligibleIndex = result.faces.indices
            .filter { index ->
                val face = result.faces[index]
                (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
                    faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
                    result.poseData.getOrNull(index)?.eulerZDegrees?.isFinite() == true
            }
            .maxByOrNull { index ->
                val face = result.faces[index]
                (face.right - face.left) * (face.bottom - face.top)
            }

        if (largestEligibleIndex != null) {
            val pose = result.poseData[largestEligibleIndex]
            // Eye-contour geometry is the direct image-space roll measurement;
            // use Euler Z only when the eye axis cannot provide a useful estimate.
            val measuredRoll = pose.eyeLineAngleDegrees
                ?.takeIf { it.isFinite() && abs(it) >= ROLL_RECOVERY_THRESHOLD_DEGREES }
                ?: pose.eulerZDegrees
            if (measuredRoll.isFinite() && abs(measuredRoll) >= ROLL_RECOVERY_THRESHOLD_DEGREES) {
                // Probe around the measured correction in 5-degree increments.
                // A candidate is accepted only after re-detection confirms the
                // facial order and a residual eye-line angle within the configured 25-degree threshold.
                val correction = -measuredRoll
                val quantized = (correction / 5f).roundToInt() * 5
                for (offset in intArrayOf(0, -5, 5, -10, 10)) {
                    val normalized = ((quantized + offset) % 360 + 360) % 360
                    if (normalized != 0 && normalized != 90 &&
                        normalized != 180 && normalized != 270
                    ) {
                        angles += if (normalized > 180) normalized - 360 else normalized
                    }
                }
            }
        }

        // If a face is diagonal rather than exactly sideways, test the
        // quarter-turn midpoints as a bounded second discovery tier. 180
        // remains the final cardinal fallback. The winning candidate bitmap
        // and its native detection coordinates are retained together.
        angles += listOf(-45, 45, 135, -135, 180)
        return angles.toList()
    }

    private fun detectionQuality(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Long {
        if (result.errorMessage != null) return -1_000_000L
        val completePairs = result.poseData.count {
            it.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
                it.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
        }
        val eligibleCompletePairs = result.faces.indices.count { index ->
            val face = result.faces[index]
            val pose = result.poseData.getOrNull(index)
            (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
                faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
                pose != null &&
                pose.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
                pose.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
                pose.uprightOrderValid &&
                pose.eyeLineAngleDegrees?.let { abs(it) <= ROLL_RECOVERY_THRESHOLD_DEGREES } == true
        }
        val contourPoints = result.poseData.sumOf {
            it.leftEyeContour.size + it.rightEyeContour.size
        }
        val roll = minimumEligibleCompleteContourRoll(result, frameWidth, frameHeight)
        // A complete eye pair without correct eyes -> nose -> mouth order is
        // diagnostic evidence only; it must never win an orientation candidate.
        if (eligibleCompletePairs == 0) {
            // Preserve the unrotated source for diagnosis; never let a candidate
            // with inverted/unknown facial order replace it just by having more
            // detected faces or contour points.
            return -1_000_000_000L
        }
        val uprightScore = ((180f - roll.coerceIn(0f, 180f)) * 100f).toInt()
        // Priority: eligible complete bilateral pairs first; then residual roll;
        // then contour evidence; face visibility/count are only tie-breakers.
        return eligibleCompletePairs.toLong() * 1_000_000_000L +
            uprightScore.toLong() * 10_000L +
            contourPoints.toLong() * 100L +
            result.eligibleFaceCount.toLong() * 10L +
            result.faces.size.toLong()
    }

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
