package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.media.Image
import androidx.camera.core.ImageProxy
import com.google.android.gms.tasks.Task
import com.google.android.gms.tasks.TaskCompletionSource
import com.google.mlkit.vision.face.Face
import java.io.Closeable
import java.util.concurrent.Executor
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Shared ML Kit recognition pipeline used by formal monitoring and the
 * recognition experiment.
 *
 * The detector owns image-space orientation recovery and ML Kit inference.
 * This class then applies the same visible-area/face-box validation and
 * single-target bounding-box tracking for every caller. Eye probabilities
 * are evaluated independently and missing probabilities remain UNKNOWN.
 *
 * Each camera session owns one instance so tracking state is isolated between
 * sessions, while both screens execute identical recognition logic.
 */
internal data class PreparedMlKitCameraFrame(
    val bitmap: Bitmap,
    val enhancementDiagnostic: String?,
    val rawSnapshotBitmap: Bitmap? = null,
    val preparationNanos: Long = 0L,
    val normalizationNanos: Long = 0L,
    val samplingNanos: Long = 0L,
    val enhancementNanos: Long = 0L,
    val bitmapNanos: Long = 0L
)

internal data class MlKitFrameQuality(
    val faceCount: Int,
    val acceptedFaceCount: Int,
    val rejectedFaceCount: Int,
    val targetIndex: Int?,
    val leftEyeProbability: Float?,
    val rightEyeProbability: Float?,
    val probabilitiesValid: Boolean,
    val bothEyesOpen: Boolean,
    val unknownCause: String?
) {
    val frameState: String
        get() = when {
            !probabilitiesValid -> "UNKNOWN"
            bothEyesOpen -> "OPEN"
            else -> "NOT_BOTH_OPEN"
        }
}

internal data class MlKitRecognizedFrame(
    val orientedFrame: MlKitOrientedFrame,
    val validation: FaceFrameValidation,
    val targetIndex: Int?,
    val targetFace: Face?,
    val validationErrorMessage: String? = null,
    val targetSelectionDiagnostic: String = "未提供目标跟踪诊断"
) {
    val bitmap: Bitmap
        get() = requireNotNull(orientedFrame.bitmap) {
            "This formal MediaImage frame has no materialized Bitmap"
        }

    val optionalBitmap: Bitmap?
        get() = orientedFrame.bitmap

    val frameWidth: Int
        get() = orientedFrame.frameWidth

    val frameHeight: Int
        get() = orientedFrame.frameHeight

    val detection: MlKitFaceDetectionResult
        get() = orientedFrame.detection

    /** Identical per-frame recognition-quality classification for every caller. */
    val quality: MlKitFrameQuality
        get() {
            val faces = detection.rawFaces
            val acceptedCount = validation.acceptedIndexes.size
            val left = targetFace?.leftEyeOpenProbability
            val right = targetFace?.rightEyeOpenProbability
            val probabilitiesValid = left != null && right != null &&
                left.isFinite() && right.isFinite() &&
                left in 0f..1f && right in 0f..1f
            val bothOpen = probabilitiesValid &&
                left!! >= SharedMlKitDetectionCore.LEFT_EYE_OPEN_THRESHOLD &&
                right!! >= SharedMlKitDetectionCore.RIGHT_EYE_OPEN_THRESHOLD
            val unknownCause = if (probabilitiesValid) null else when {
                validationErrorMessage != null -> "VALIDATION_ERROR"
                faces.isEmpty() -> "NO_FACE"
                acceptedCount == 0 -> "FACE_REJECTED"
                targetFace == null -> "TRACKING_NO_TARGET"
                else -> "EYE_PROBABILITY_INVALID"
            }
            return MlKitFrameQuality(
                faceCount = faces.size,
                acceptedFaceCount = acceptedCount,
                rejectedFaceCount = (validation.candidates.size - acceptedCount).coerceAtLeast(0),
                targetIndex = targetIndex,
                leftEyeProbability = left,
                rightEyeProbability = right,
                probabilitiesValid = probabilitiesValid,
                bothEyesOpen = bothOpen,
                unknownCause = unknownCause
            )
        }
}

internal enum class MlKitDetectionProfile {
    /** Lightweight production detection: face boxes and eye probabilities only. */
    FORMAL_MONITORING,
    /** Full landmark and contour output for the recognition experiment. */
    EXPERIMENT
}

internal class SharedMlKitDetectionCore(
    context: Context,
    minimumVisibleAreaRatio: Float = DEFAULT_MINIMUM_VISIBLE_AREA_RATIO,
    private val detectionProfile: MlKitDetectionProfile = MlKitDetectionProfile.FORMAL_MONITORING
) : Closeable {
    private val detector = MlKitFaceDetector(context.applicationContext, detectionProfile)
    private val validationEngine = FaceValidationEngine(
        minimumVisibleAreaRatio = minimumVisibleAreaRatio
    )
    private val validationExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val closed = AtomicBoolean(false)
    private val lifecycleLock = Any()
    private var inFlightTasks = 0
    private var detectorCloseStarted = false
    // Tracking boxes are expressed in the oriented-frame coordinate space.
    private var lastTrackingRotationDegrees: Int? = null

    private fun finishInFlightTask() {
        val shouldCloseDetector = synchronized(lifecycleLock) {
            inFlightTasks = (inFlightTasks - 1).coerceAtLeast(0)
            if (closed.get() && inFlightTasks == 0 && !detectorCloseStarted) {
                detectorCloseStarted = true
                true
            } else false
        }
        if (shouldCloseDetector) {
            // These are independent owned resources. A detector close failure
            // must not prevent the validation executor from rejecting new work
            // and draining its already-queued tasks.
            try {
                detector.close()
            } finally {
                validationExecutor.shutdown()
            }
        }
    }

    /**
     * Runs orientation recovery, ML Kit inference, face validation and stable
     * target selection as one ordered asynchronous operation.
     *
     * Bitmap callers retain ownership of their input; any returned oriented
     * bitmap is owned by the caller and must be recycled after UI/diagnostic use.
     * MediaImage callers receive frame dimensions and usually no Bitmap at all.
     */
    fun detectAndValidateAsync(bitmap: Bitmap): Task<MlKitRecognizedFrame> =
        detectAndValidateAsync(bitmap) { detector.detectUprightAsync(bitmap) }

    /** Formal path: no Bitmap is created unless side-lying evidence requests recovery. */
    fun detectAndValidateAsync(
        mediaImage: Image,
        rotationDegrees: Int,
        sourceWidth: Int,
        sourceHeight: Int,
        bitmapForSidewaysRecovery: () -> Bitmap
    ): Task<MlKitRecognizedFrame> = detectAndValidateAsync(null) {
        detector.detectUprightAsync(
            mediaImage, rotationDegrees, sourceWidth, sourceHeight, bitmapForSidewaysRecovery
        )
    }

    private fun detectAndValidateAsync(
        callerBitmap: Bitmap?,
        detectUpright: () -> Task<MlKitOrientedFrame>
    ): Task<MlKitRecognizedFrame> {
        val completion = TaskCompletionSource<MlKitRecognizedFrame>()
        val accepted = synchronized(lifecycleLock) {
            if (closed.get()) false else {
                inFlightTasks++
                true
            }
        }
        if (!accepted) {
            completion.setException(IllegalStateException("Shared ML Kit detection core is closed"))
            return completion.task
        }
        // Keep the ML Kit detector alive until both inference and the serialized
        // validation callback have completed, even if the owning screen/service closes.
        try {
            completion.task.addOnCompleteListener(Executor { command -> command.run() }) {
                finishInFlightTask()
            }
        } catch (error: Throwable) {
            // Listener registration itself can fail (for example under memory
            // pressure). Undo the reservation before returning or propagating.
            try { finishInFlightTask() } catch (_: Throwable) {}
            completion.trySetException(
                error as? Exception ?: RuntimeException("Unable to register detection completion accounting", error)
            )
            if (error is Error) throw error
            return completion.task
        }

        try {
            detectUpright()
                .addOnSuccessListener(validationExecutor) { orientedFrame ->
                    try {
                        val detection = orientedFrame.detection
                        // A detector capacity/timeout/resource error is not a
                        // successful empty-face frame. Propagate it through the
                        // Task failure path so callers mark this frame technically invalid.
                        detection.errorMessage?.let { message ->
                            throw IllegalStateException("ML Kit detection failed: $message")
                        }
                        // Track boxes belong to the oriented bitmap's coordinate space.
                        // When posture recovery changes that space, old IoU tracks and
                        // the selected face index are no longer comparable. Only a
                        // successful detection may advance this coordinate-space state.
                        val currentRotationDegrees = detection.recoveryRotationDegrees
                        if (lastTrackingRotationDegrees != currentRotationDegrees) {
                            validationEngine.resetTracking()
                            lastTrackingRotationDegrees = currentRotationDegrees
                        }
                        // Validation is part of the technical recognition pipeline.
                        // Never turn a validation exception into a successful UNKNOWN frame:
                        // callers must route it through their technical-failure handling.
                        val validation = validationEngine.validateMlKitFrameDetailed(
                            detection.faces,
                            orientedFrame.frameWidth,
                            orientedFrame.frameHeight
                        )
                        // A validated face box is sufficient for identity tracking.
                        // Eye probabilities are evaluated independently below; missing
                        // contours/landmarks must not suppress an otherwise valid face.
                        val targetIndex = validationEngine.targetMlKitIndexForFrame(
                            detection.faces,
                            validation.acceptedIndexes,
                            detection.poseData,
                            requireCompleteContours = false
                        )
                        val targetFace = targetIndex?.let { detection.rawFaces.getOrNull(it) }
                        completion.setResult(
                            MlKitRecognizedFrame(
                                orientedFrame = orientedFrame,
                                validation = validation,
                                targetIndex = targetIndex,
                                targetFace = targetFace,
                                targetSelectionDiagnostic = validationEngine.trackingDiagnostic()
                            )
                        )
                    } catch (error: Exception) {
                        // A rotated frame is allocated and owned by the detector
                        // until this callback succeeds. If validation/post-processing
                        // fails, ownership never reaches the caller. Cleanup is best
                        // effort: even a recycle failure must not strand the Task or
                        // its in-flight lifecycle reference.
                        try {
                            orientedFrame.bitmap?.let { owned ->
                                if (owned !== callerBitmap && !owned.isRecycled) owned.recycle()
                            }
                        } catch (_: Throwable) {
                            // Preserve the original validation failure.
                        } finally {
                            completion.trySetException(error)
                        }
                    } catch (error: OutOfMemoryError) {
                        try {
                            orientedFrame.bitmap?.let { owned ->
                                if (owned !== callerBitmap && !owned.isRecycled) owned.recycle()
                            }
                        } catch (_: Throwable) {
                            // Preserve the original allocation failure.
                        } finally {
                            completion.trySetException(
                                RuntimeException("Shared ML Kit validation ran out of memory", error)
                            )
                        }
                    } catch (error: Throwable) {
                        // Do not strand the shared-core in-flight reference or an
                        // oriented bitmap if post-processing fails outside Exception.
                        try {
                            orientedFrame.bitmap?.let { owned ->
                                if (owned !== callerBitmap && !owned.isRecycled) owned.recycle()
                            }
                        } catch (_: Throwable) {
                            // Preserve the original unexpected failure.
                        } finally {
                            completion.trySetException(error as? Exception ?: RuntimeException("Unexpected ML Kit validation failure", error))
                        }
                        if (error is Error) throw error
                    }
                }
                .addOnFailureListener(validationExecutor) { error ->
                    completion.trySetException(error)
                }
        } catch (error: Exception) {
            completion.trySetException(error)
        } catch (error: OutOfMemoryError) {
            completion.trySetException(
                RuntimeException("Shared ML Kit detection submission ran out of memory", error)
            )
        } catch (error: Throwable) {
            completion.trySetException(error as? Exception ?: RuntimeException("Unexpected ML Kit detection submission failure", error))
            if (error is Error) throw error
        }
        return completion.task
    }

    /**
     * Establish a clean session boundary without racing in-flight inference.
     * Detector reset is queued behind earlier ML Kit work; validation reset is
     * then queued on the single validation executor before later detector
     * completions can enqueue their validation callbacks.
     */
    fun resetSessionAsync(): Task<Void> {
        val completion = TaskCompletionSource<Void>()
        val accepted = synchronized(lifecycleLock) {
            if (closed.get()) false else {
                // A reset uses both executors and the detector just like a frame
                // task. Keep the core alive until the serialized reset completes.
                inFlightTasks++
                true
            }
        }
        if (!accepted) {
            completion.setException(IllegalStateException("Shared ML Kit detection core is closed"))
            return completion.task
        }
        // Register completion accounting before submitting work so every
        // accepted reset releases its in-flight reference on success or failure.
        try {
            completion.task.addOnCompleteListener(Executor { command -> command.run() }) {
                finishInFlightTask()
            }
        } catch (error: Throwable) {
            // Reset requests hold the same lifecycle reservation as frame work.
            try { finishInFlightTask() } catch (_: Throwable) {}
            completion.trySetException(
                error as? Exception ?: RuntimeException("Unable to register reset completion accounting", error)
            )
            if (error is Error) throw error
            return completion.task
        }
        try {
            detector.resetOrientationRecoveryAsync()
                // Run inline on the detector's serial executor. This enqueues the
                // validation reset before that executor can start any later frame.
                .addOnSuccessListener(Executor { command -> command.run() }) {
                    try {
                        validationExecutor.execute {
                            try {
                                validationEngine.resetTracking()
                                lastTrackingRotationDegrees = null
                                completion.trySetResult(null)
                            } catch (error: Exception) {
                                completion.trySetException(error)
                            } catch (error: OutOfMemoryError) {
                                completion.trySetException(
                                    RuntimeException("ML Kit tracking reset ran out of memory", error)
                                )
                            } catch (error: Throwable) {
                                completion.trySetException(error as? Exception ?: RuntimeException("Unexpected ML Kit tracking reset failure", error))
                                if (error is Error) throw error
                            }
                        }
                    } catch (error: Exception) {
                        completion.trySetException(error)
                    } catch (error: Throwable) {
                        completion.trySetException(error as? Exception ?: RuntimeException("Unexpected ML Kit reset dispatch failure", error))
                        if (error is Error) throw error
                    }
                }
                .addOnFailureListener { completion.trySetException(it) }
        } catch (error: Exception) {
            completion.trySetException(error)
        } catch (error: OutOfMemoryError) {
            completion.trySetException(
                RuntimeException("ML Kit session reset submission ran out of memory", error)
            )
        } catch (error: Throwable) {
            completion.trySetException(error as? Exception ?: RuntimeException("Unexpected ML Kit session reset submission failure", error))
            if (error is Error) throw error
        }
        return completion.task
    }

    /**
     * Compatibility entry point for callers that previously reset only the
     * tracker. Route it through the full serialized session boundary so no
     * caller can mutate validation state concurrently with frame processing.
     */
    fun resetTracking(): Task<Void> = resetSessionAsync()

    /** Start an isolated A/B run from clean detector and tracking state. */
    fun resetForIndependentComparison(): Task<Void> = resetSessionAsync()

    fun diagnosticSnapshot(faces: List<Face>, frameWidth: Int, frameHeight: Int): String =
        validationEngine.diagnosticSnapshot(faces, frameWidth, frameHeight)

    override fun close() {
        val shouldCloseDetector = synchronized(lifecycleLock) {
            if (!closed.compareAndSet(false, true)) return
            if (inFlightTasks == 0 && !detectorCloseStarted) {
                detectorCloseStarted = true
                true
            } else false
        }
        if (shouldCloseDetector) {
            // These are independent owned resources. A detector close failure
            // must not prevent the validation executor from rejecting new work
            // and draining its already-queued tasks.
            try {
                detector.close()
            } finally {
                validationExecutor.shutdown()
            }
        }
    }

    companion object {
        const val DEFAULT_MINIMUM_VISIBLE_AREA_RATIO = 0.45f
        const val LEFT_EYE_OPEN_THRESHOLD = 0.25f
        const val RIGHT_EYE_OPEN_THRESHOLD = 0.25f

        /**
         * Shared camera-frame preparation for formal monitoring and the experiment.
         * The default path preserves the original camera pixels and only normalizes
         * CameraX rotation. Adaptive Gamma + CLAHE is opt-in for experiment or a
         * separately bounded low-light fallback; it is never a per-frame default.
         *
         * The returned bitmap belongs to the caller; temporary storage is recycled
         * here. Callers must sample raw ImageProxy exposure/luma before preparation.
         */
        fun prepareCameraFrame(
            proxy: ImageProxy,
            includeRawSnapshot: Boolean = false,
            enableEnhancement: Boolean = false
        ): PreparedMlKitCameraFrame {
            val preparationStarted = System.nanoTime()
            // Formal monitoring uses the unmodified camera frame by default.
            // Enhancement remains explicitly available to the experiment and
            // can later be invoked by a bounded low-light fallback.
            val enhancement = if (enableEnhancement) {
                AdaptiveFrameEnhancer.enhance(proxy)
            } else null
            val source = enhancement?.bitmap ?: proxy.toBitmap()
            var normalized: Bitmap? = null
            var rawSnapshot: Bitmap? = null
            var rawWorking: Bitmap? = null
            var rawSource: Bitmap? = null
            return try {
                val normalizationStarted = System.nanoTime()
                normalized = normalizeCameraFrame(source, proxy.imageInfo.rotationDegrees)
                val normalizationNanos = System.nanoTime() - normalizationStarted
                if (normalized !== source && !source.isRecycled) source.recycle()

                // Only allocate the raw comparison image after an explicit user request.
                // Match the enhanced image's orientation and dimensions for a fair A/B view.
                if (includeRawSnapshot && enhancement != null) {
                    rawSource = proxy.toBitmap()
                    rawWorking = normalizeCameraFrame(rawSource!!, proxy.imageInfo.rotationDegrees)
                    if (rawWorking !== rawSource && !rawSource!!.isRecycled) rawSource!!.recycle()
                    rawSource = null
                    rawSnapshot = if (rawWorking!!.width == normalized!!.width &&
                        rawWorking!!.height == normalized!!.height
                    ) {
                        rawWorking
                    } else {
                        Bitmap.createScaledBitmap(
                            rawWorking!!, normalized!!.width, normalized!!.height, true
                        ).also {
                            if (it !== rawWorking && !rawWorking!!.isRecycled) rawWorking!!.recycle()
                        }
                    }
                    rawWorking = null
                }
                PreparedMlKitCameraFrame(
                    bitmap = normalized!!,
                    enhancementDiagnostic = enhancement?.diagnostic(),
                    rawSnapshotBitmap = rawSnapshot,
                    preparationNanos = System.nanoTime() - preparationStarted,
                    normalizationNanos = normalizationNanos,
                    samplingNanos = enhancement?.samplingNanos ?: 0L,
                    enhancementNanos = enhancement?.enhancementNanos ?: 0L,
                    bitmapNanos = enhancement?.bitmapNanos ?: 0L
                ).also { rawSnapshot = null; normalized = null }
            } catch (error: Throwable) {
                // A failed conversion can occur after any subset of the temporary
                // bitmaps has been allocated. Release each independently and keep
                // the original failure even if one recycle operation also fails.
                fun recycleSafely(bitmap: Bitmap?) {
                    try {
                        bitmap?.takeIf { !it.isRecycled }?.recycle()
                    } catch (_: Throwable) {
                        // Continue releasing every other owned bitmap.
                    }
                }
                recycleSafely(source)
                if (normalized !== source) recycleSafely(normalized)
                recycleSafely(rawSource)
                recycleSafely(rawWorking)
                recycleSafely(rawSnapshot)
                throw error
            }
        }
    }
}
