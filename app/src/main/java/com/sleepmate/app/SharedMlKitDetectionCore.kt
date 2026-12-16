package com.sleepmate.app


import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.media.Image
import androidx.camera.core.ImageProxy
import androidx.camera.core.ExperimentalGetImage
import com.google.android.gms.tasks.Task
import com.google.android.gms.tasks.TaskCompletionSource
import java.io.Closeable
import java.util.concurrent.Executor
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

internal const val LOW_LIGHT_ENHANCEMENT_AFTER_NO_FACE_FRAMES = 3

/**
 * Listener-registration failure is not proof that an asynchronous ML Kit task
 * has stopped using its input or session. Wait for its terminal state before
 * allowing the owner to release those resources.
 */
internal fun awaitMlKitTaskTerminal(task: Task<*>) {
    var interrupted = false
    try {
        while (!task.isComplete) {
            try {
                Thread.sleep(10L)
            } catch (_: InterruptedException) {
                interrupted = true
            }
        }
    } finally {
        if (interrupted) Thread.currentThread().interrupt()
    }
}

/**
 * Register one terminal listener. If registration throws, wait for the task
 * itself to finish before delivering the terminal result through the same
 * completion path. The caller owns exactly-once handling when a listener may
 * have run before registration surfaced an exception.
 */
internal fun <T> registerTerminalListenerOrAwait(
    task: Task<T>,
    registerListener: ((Task<T>) -> Unit) -> Unit,
    onComplete: (Task<T>) -> Unit
): Throwable? {
    val completionHandled = AtomicBoolean(false)
    val handleCompletionOnce: (Task<T>) -> Unit = { completedTask ->
        if (completionHandled.compareAndSet(false, true)) {
            onComplete(completedTask)
        }
    }
    return try {
        registerListener(handleCompletionOnce)
        null
    } catch (error: Throwable) {
        awaitMlKitTaskTerminal(task)
        handleCompletionOnce(task)
        error
    }
}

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
    val packingNanos: Long = 0L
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
    val targetFace: MlKitFaceBox?,
    val validationErrorMessage: String? = null,
    val targetSelectionDiagnostic: String = "未提供目标跟踪诊断",
    val targetTrackingGeneration: Long = 0L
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
            val faces = detection.faces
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

internal class SharedMlKitDetectionCore(
    context: Context,
    minimumVisibleAreaRatio: Float = DEFAULT_MINIMUM_VISIBLE_AREA_RATIO
) : Closeable {
    private val detector = MlKitFaceDetector(context.applicationContext)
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

    private fun interruptPendingTargetOnValidationExecutor() {
        try {
            validationExecutor.execute { validationEngine.onTechnicalFailure() }
        } catch (_: Throwable) {
            // The core may already be shutting down; no later frame can use this tracker.
        }
    }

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
     * The single formal camera-frame entry point used by both ProtectionService
     * and the recognition monitor. Normal frames use MediaImage directly;
     * low-light enhancement uses the independently owned NV21 buffer.
     */
    @androidx.annotation.OptIn(markerClass = [ExperimentalGetImage::class])
    @OptIn(ExperimentalGetImage::class)
    fun detectFormalFrame(
        proxy: ImageProxy,
        enableLowLightEnhancement: Boolean = false,
        onTaskSubmitted: ((Task<MlKitRecognizedFrame>) -> Unit)? = null
    ): FormalFrameSubmission {
        val prepared = try {
            if (enableLowLightEnhancement) {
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
                        enableEnhancement = true
                    )
                ) { "Unable to pack CameraX YUV planes into NV21" }
                PreparedMlKitCameraFrame(
                    nv21Buffer = converted.buffer,
                    enhancementDiagnostic = converted.diagnostic,
                    preparationNanos = converted.conversionNanos + converted.enhancementNanos +
                        converted.packingNanos,
                    samplingNanos = converted.conversionNanos,
                    enhancementNanos = converted.enhancementNanos,
                    packingNanos = converted.packingNanos
                )
            } else null
        } catch (error: Throwable) {
            interruptPendingTargetOnValidationExecutor()
            throw error
        }
        // CameraX owns camera-to-analysis orientation. Device posture must not
        // be added again: doing so can double-rotate frames when display rotation
        // and physical handset orientation differ.
        val task = try {
            val inputRotationDegrees = normalizeCameraRotationDegrees(proxy.imageInfo.rotationDegrees)
            if (prepared != null) {
                detectAndValidateAsync(
                    prepared.nv21Buffer,
                    proxy.width,
                    proxy.height,
                    inputRotationDegrees
                )
            } else {
                val mediaImage = requireNotNull(proxy.image) {
                    "CameraX ImageProxy has no MediaImage"
                }
                detectAndValidateAsync(
                    mediaImage,
                    inputRotationDegrees,
                    mediaImage.width,
                    mediaImage.height
                )
            }
        } catch (error: Throwable) {
            interruptPendingTargetOnValidationExecutor()
            throw error
        }
        // Publish task ownership before allocating the wrapper returned to callers.
        // If that allocation fails (for example under OOM), the caller can still
        // defer ImageProxy release until this already-submitted task is terminal.
        onTaskSubmitted?.invoke(task)
        return FormalFrameSubmission(task, prepared)
    }

    /** Formal MediaImage inference; no Bitmap callback exists on this path. */
    fun detectAndValidateAsync(
        mediaImage: Image,
        rotationDegrees: Int,
        sourceWidth: Int,
        sourceHeight: Int
    ): Task<MlKitRecognizedFrame> = detectAndValidateAsync(rotationDegrees) {
        detector.detectUprightAsync(mediaImage, rotationDegrees, sourceWidth, sourceHeight)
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
    ): Task<MlKitRecognizedFrame> = detectAndValidateAsync(rotationDegrees) {
        detector.detectUprightAsync(nv21Buffer, width, height, rotationDegrees)
    }

    private fun detectAndValidateAsync(
        trackingOrientationDegrees: Int,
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
        val inFlightCompletionHandled = AtomicBoolean(false)
        val finishInFlightOnce = {
            if (inFlightCompletionHandled.compareAndSet(false, true)) {
                finishInFlightTask()
            }
        }
        try {
            completion.task.addOnCompleteListener(Executor { command -> command.run() }) {
                finishInFlightOnce()
            }
        } catch (error: Throwable) {
            // Listener registration itself can fail (for example under memory
            // pressure). This frame never reaches validation, so break any
            // unconfirmed consecutive-hit sequence on the validation executor.
            interruptPendingTargetOnValidationExecutor()
            completion.trySetException(
                error as? Exception ?: RuntimeException("Unable to register detection completion accounting", error)
            )
            // A partially installed listener may still fire. Wait for terminal
            // completion and share its exactly-once gate before releasing the lease.
            awaitMlKitTaskTerminal(completion.task)
            finishInFlightOnce()
            if (error is Error) throw error
            return completion.task
        }

        var submittedDetectorTask: Task<MlKitOrientedFrame>? = null
        try {
            val detectorTask = detectUpright()
            submittedDetectorTask = detectorTask
            detectorTask
                .addOnSuccessListener(validationExecutor) { orientedFrame ->
                    try {
                        val detection = orientedFrame.detection.copy(
                            trackingOrientationDegrees = normalizeCameraRotationDegrees(
                                trackingOrientationDegrees
                            )
                        )
                        // A detector capacity/timeout/resource error is not a
                        // successful empty-face frame. Propagate it through the
                        // Task failure path so callers mark this frame technically invalid.
                        detection.errorMessage?.let { message ->
                            throw IllegalStateException("ML Kit detection failed: $message")
                        }
                        // Recovery detections are mapped back into the CameraX-normalized
                        // base frame by mapRecoveryDetection(). Their recovery angle may
                        // change without changing the coordinate space of the returned boxes.
                        // Reset IoU tracking only when CameraX's base orientation changes.
                        val currentRotationDegrees = detection.trackingOrientationDegrees
                        if (lastTrackingRotationDegrees != currentRotationDegrees) {
                            validationEngine.resetTracking()
                            lastTrackingRotationDegrees = currentRotationDegrees
                        }
                        // Validation is part of the technical recognition pipeline.
                        // Never turn a validation exception into a successful UNKNOWN frame:
                        // callers must route it through their technical-failure handling.
                        // Target-lock behavior is identical for formal monitoring and the
                        // experiment mirror. After the old track is lost, only one accepted
                        // face may begin reacquisition, and it must pass the same three-frame
                        // stability gate as initial acquisition. Multiple accepted faces remain
                        // ambiguous; technical failures never enter this successful-frame path.
                        val validation = validationEngine.validateMlKitFrameDetailed(
                            detection.faces,
                            orientedFrame.frameWidth,
                            orientedFrame.frameHeight
                        )
                        // A validated face box is sufficient for identity tracking.
                        // Eye probabilities are evaluated independently below; missing
                        // contours/landmarks must not suppress an otherwise valid face.
                        val reacquisitionAmbiguousIndexes = validationEngine.reacquisitionAmbiguousIndexes(
                            detection.faces,
                            validation,
                            orientedFrame.frameWidth,
                            orientedFrame.frameHeight
                        )
                        val targetIndex = validationEngine.targetMlKitIndexForFrame(
                            detection.faces,
                            validation.acceptedIndexes,
                            detection.poseData,
                            requireCompleteContours = false,
                            reacquisitionAmbiguousIndexes = reacquisitionAmbiguousIndexes
                        )
                        val targetFace = targetIndex?.let { detection.faces.getOrNull(it) }
                        completion.setResult(
                            MlKitRecognizedFrame(
                                orientedFrame = orientedFrame,
                                validation = validation,
                                targetIndex = targetIndex,
                                targetFace = targetFace,
                                targetSelectionDiagnostic = validationEngine.trackingDiagnostic(),
                                targetTrackingGeneration = validationEngine.trackingGeneration()
                            )
                        )
                    } catch (error: Exception) {
                        validationEngine.onTechnicalFailure()
                        completion.trySetException(error)
                    } catch (error: OutOfMemoryError) {
                        validationEngine.onTechnicalFailure()
                        completion.trySetException(
                            RuntimeException("Shared ML Kit validation ran out of memory", error)
                        )
                    } catch (error: Throwable) {
                        validationEngine.onTechnicalFailure()
                        completion.trySetException(error as? Exception ?: RuntimeException("Unexpected ML Kit validation failure", error))
                        if (error is Error) throw error
                    }
                }
                .addOnFailureListener(validationExecutor) { error ->
                    // This callback runs on the same serial executor as successful
                    // validation, so a technical frame failure safely breaks only
                    // an unconfirmed consecutive-hit sequence.
                    validationEngine.onTechnicalFailure()
                    completion.trySetException(error)
                }
        } catch (error: Exception) {
            // Listener registration can fail after detectUpright() has already
            // submitted work. Do not complete the outer Task (and release the
            // CameraX ImageProxy/NV21 input) until that detector Task is terminal.
            val detectorTask = submittedDetectorTask
            if (detectorTask != null) {
                awaitMlKitTaskTerminal(detectorTask)
            }
            interruptPendingTargetOnValidationExecutor()
            completion.trySetException(error)
        } catch (error: OutOfMemoryError) {
            val detectorTask = submittedDetectorTask
            if (detectorTask != null) {
                awaitMlKitTaskTerminal(detectorTask)
            }
            interruptPendingTargetOnValidationExecutor()
            completion.trySetException(
                RuntimeException("Shared ML Kit detection submission/listener registration ran out of memory", error)
            )
        } catch (error: Throwable) {
            val detectorTask = submittedDetectorTask
            if (detectorTask != null) {
                awaitMlKitTaskTerminal(detectorTask)
            }
            interruptPendingTargetOnValidationExecutor()
            completion.trySetException(error as? Exception ?: RuntimeException("Unexpected ML Kit detection submission/listener registration failure", error))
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
        val inFlightCompletionHandled = AtomicBoolean(false)
        val finishInFlightOnce = {
            if (inFlightCompletionHandled.compareAndSet(false, true)) {
                finishInFlightTask()
            }
        }
        try {
            completion.task.addOnCompleteListener(Executor { command -> command.run() }) {
                finishInFlightOnce()
            }
        } catch (error: Throwable) {
            // If listener registration partially succeeded, the listener and this
            // fallback may both observe completion. Keep the reservation until the
            // outer task is terminal, then release it exactly once.
            completion.trySetException(
                error as? Exception ?: RuntimeException("Unable to register reset completion accounting", error)
            )
            awaitMlKitTaskTerminal(completion.task)
            finishInFlightOnce()
            if (error is Error) throw error
            return completion.task
        }
        var submittedResetTask: Task<Void>? = null
        val finishReset: (Task<Void>) -> Unit = { completedTask ->
                if (!completedTask.isSuccessful) {
                    completion.trySetException(
                        completedTask.exception
                            ?: IllegalStateException("ML Kit detector reset was canceled")
                    )
                } else {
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
        }
        try {
            val resetTask = detector.resetOrientationRecoveryAsync()
            submittedResetTask = resetTask
            // A single terminal listener avoids partially registering success
            // and failure callbacks. The direct executor preserves detector
            // ordering before any later frame can enqueue validation work.
            val listenerRegistrationError = registerTerminalListenerOrAwait(
                task = resetTask,
                registerListener = { listener ->
                    resetTask.addOnCompleteListener(
                        Executor { command -> command.run() }
                    ) { completedTask ->
                        listener(completedTask)
                    }
                },
                onComplete = finishReset
            )
            if (listenerRegistrationError != null && !resetTask.isSuccessful) {
                completion.trySetException(
                    listenerRegistrationError as? Exception
                        ?: RuntimeException("Unable to register ML Kit reset completion listener", listenerRegistrationError)
                )
            }
            if (listenerRegistrationError is Error) throw listenerRegistrationError
        } catch (error: Throwable) {
            if (submittedResetTask == null) {
                completion.trySetException(
                    if (error is OutOfMemoryError) {
                        RuntimeException("ML Kit session reset submission ran out of memory", error)
                    } else {
                        error as? Exception ?: RuntimeException("Unexpected ML Kit session reset submission failure", error)
                    }
                )
            }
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

    fun diagnosticSnapshot(faces: List<MlKitFaceBox>, frameWidth: Int, frameHeight: Int): String =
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


    }
}
