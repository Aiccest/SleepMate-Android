package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.media.Image
import androidx.camera.core.ImageProxy
import androidx.camera.core.ExperimentalGetImage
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
    val nv21Buffer: java.nio.ByteBuffer,
    val enhancementDiagnostic: String?,
    val preparationNanos: Long = 0L,
    val normalizationNanos: Long = 0L,
    val samplingNanos: Long = 0L,
    val enhancementNanos: Long = 0L,
    val bitmapNanos: Long = 0L
)

internal data class FormalFrameSubmission(
    val task: Task<MlKitRecognizedFrame>,
    val preparedFrame: PreparedMlKitCameraFrame? = null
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
    /** Present for experiment/bitmap fallback frames; null on normal formal MediaImage frames. */
    val bitmap: Bitmap?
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
    /** Shared production configuration: face boxes, landmarks, and eye probabilities. */
    FORMAL_MONITORING,
    /** The experiment displays the same detector output; it does not enable contours or extra inference. */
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

    /**
     * The single formal camera-frame entry point used by both ProtectionService and
     * the recognition monitor. Normal frames are inferred directly from CameraX's
     * MediaImage. A Bitmap is materialized only for the bounded low-light fallback
     * or lazily when the detector requests side-lying recovery.
     *
     * The caller retains ownership of proxy until task completion and owns any
     * prepared fallback Bitmap returned in preparedFrame.
     */
    @androidx.annotation.OptIn(markerClass = [ExperimentalGetImage::class])
    @OptIn(ExperimentalGetImage::class)
    fun detectFormalFrame(
        proxy: ImageProxy,
        enableLowLightEnhancement: Boolean = false
    ): FormalFrameSubmission {
        val mediaImage = requireNotNull(proxy.image) {
            "CameraX ImageProxy has no MediaImage"
        }
        val prepared = if (enableLowLightEnhancement) {
            require(proxy.format == ImageFormat.YUV_420_888 && proxy.planes.size == 3) {
                "Low-light NV21 preparation requires CameraX YUV_420_888 with three planes"
            }
            val planes = proxy.planes
            val converted = requireNotNull(
                Nv21LowLightFrame.build(
                    width = proxy.width,
                    height = proxy.height,
                    yBuffer = planes[0].buffer,
                    yRowStride = planes[0].rowStride,
                    yPixelStride = planes[0].pixelStride,
                    uBuffer = planes[1].buffer,
                    uRowStride = planes[1].rowStride,
                    uPixelStride = planes[1].pixelStride,
                    vBuffer = planes[2].buffer,
                    vRowStride = planes[2].rowStride,
                    vPixelStride = planes[2].pixelStride,
                    frameId = System.nanoTime(),
                    enableEnhancement = true
                )
            ) { "Unable to pack CameraX YUV planes into NV21" }
            PreparedMlKitCameraFrame(
                nv21Buffer = converted.buffer,
                enhancementDiagnostic = converted.diagnostic,
                preparationNanos = converted.conversionNanos + converted.enhancementNanos,
                samplingNanos = converted.conversionNanos,
                enhancementNanos = converted.enhancementNanos
            )
        } else null
        val task = if (prepared != null) {
            detectAndValidateAsync(
                prepared.nv21Buffer,
                proxy.width,
                proxy.height,
                proxy.imageInfo.rotationDegrees
            )
        } else {
            detectAndValidateAsync(
                mediaImage,
                proxy.imageInfo.rotationDegrees,
                mediaImage.width,
                mediaImage.height
            ) {
                val rawBitmap = proxy.toBitmap()
                try {
                    normalizeCameraFrame(rawBitmap, proxy.imageInfo.rotationDegrees).also { normalized ->
                        if (normalized !== rawBitmap && !rawBitmap.isRecycled) rawBitmap.recycle()
                    }
                } catch (error: Throwable) {
                    if (!rawBitmap.isRecycled) rawBitmap.recycle()
                    throw error
                }
            }
        }
        return FormalFrameSubmission(task, prepared)
    }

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

    /**
     * Low-light inference using an owned NV21 buffer. No Bitmap is created and
     * the detector keeps the buffer alive until ML Kit finishes consuming it.
     */
    fun detectAndValidateAsync(
        nv21Buffer: java.nio.ByteBuffer,
        width: Int,
        height: Int,
        rotationDegrees: Int
    ): Task<MlKitRecognizedFrame> = detectAndValidateAsync(null) {
        detector.detectUprightAsync(nv21Buffer, width, height, rotationDegrees)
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
         * This preparation path is reserved for the formal low-light fallback.
         * Ordinary formal frames are submitted as CameraX MediaImage through
         * detectFormalFrame(), avoiding a per-frame Bitmap conversion.
         *
         * The returned bitmap belongs to the caller; temporary storage is recycled
         * here. Callers must sample raw ImageProxy exposure/luma before preparation.
         */
        fun prepareCameraFrame(
            proxy: ImageProxy,
            enableEnhancement: Boolean = false
        ): PreparedMlKitCameraFrame {
            val preparationStarted = System.nanoTime()
            val enhancement = if (enableEnhancement) {
                AdaptiveFrameEnhancer.enhance(proxy)
            } else null
            val source = enhancement?.bitmap ?: proxy.toBitmap()
            var normalized: Bitmap? = null
            return try {
                val normalizationStarted = System.nanoTime()
                normalized = normalizeCameraFrame(source, proxy.imageInfo.rotationDegrees)
                val normalizationNanos = System.nanoTime() - normalizationStarted
                if (normalized !== source && !source.isRecycled) source.recycle()
                PreparedMlKitCameraFrame(
                    bitmap = normalized!!,
                    enhancementDiagnostic = enhancement?.diagnostic(),
                    preparationNanos = System.nanoTime() - preparationStarted,
                    normalizationNanos = normalizationNanos,
                    samplingNanos = enhancement?.samplingNanos ?: 0L,
                    enhancementNanos = enhancement?.enhancementNanos ?: 0L,
                    bitmapNanos = enhancement?.bitmapNanos ?: 0L
                ).also { normalized = null }
            } catch (error: Throwable) {
                try { source.takeIf { !it.isRecycled }?.recycle() } catch (_: Throwable) {}
                try { normalized?.takeIf { it !== source && !it.isRecycled }?.recycle() } catch (_: Throwable) {}
                throw error
            }
        }
    }
}
