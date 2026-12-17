package com.sleepmate.app


import android.content.Context
import android.graphics.ImageFormat
import android.media.Image
import androidx.camera.core.ImageProxy
import androidx.camera.core.ExperimentalGetImage
import com.google.android.gms.tasks.Task
import com.google.android.gms.tasks.TaskCompletionSource
import com.google.android.gms.tasks.Tasks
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
                Tasks.await(task)
            } catch (_: InterruptedException) {
                interrupted = true
            } catch (_: java.util.concurrent.ExecutionException) {
                // A failed task is terminal; its input is no longer in use.
            } catch (_: java.util.concurrent.CancellationException) {
                // Cancellation is also terminal.
            } catch (_: Exception) {
                // If the Task API cannot wait in this context, retain the resource
                // until its explicit terminal flag is observable.
                while (!task.isComplete) {
                    try {
                        Thread.sleep(10L)
                    } catch (_: InterruptedException) {
                        interrupted = true
                    }
                }
            }
        }
    } finally {
        if (interrupted) Thread.currentThread().interrupt()
    }
}

/**
 * Observe an ML Kit task's terminal state without blocking the caller's executor.
 * If no waiter can be started, the owner must retain its in-flight resource lease.
 */
internal fun dispatchMlKitTaskTerminalWait(
    task: Task<*>,
    dispatchWaiter: (() -> Unit) -> Boolean = { wait ->
        try {
            Thread({ wait() }, "SleepMate-MlKit-Terminal-Wait").apply {
                isDaemon = true
                start()
            }
            true
        } catch (_: Exception) {
            false
        }
    },
    onTerminal: () -> Unit
): Boolean = dispatchWaiter {
    awaitMlKitTaskTerminal(task)
    onTerminal()
}

/** Ensure a completion callback is delivered at most once. */
internal fun onceCallback(callback: () -> Unit): () -> Unit {
    val handled = AtomicBoolean(false)
    return {
        if (handled.compareAndSet(false, true)) callback()
    }
}

internal fun <T> onceCallback(callback: (T) -> Unit): (T) -> Unit {
    val handled = AtomicBoolean(false)
    return { value ->
        if (handled.compareAndSet(false, true)) callback(value)
    }
}

/**
 * Register one terminal listener. If registration fails, observe terminal state
 * on a daemon waiter instead of blocking the caller (which may be Main). If even
 * the waiter cannot be started, the caller retains its in-flight lease.
 */
internal fun <T> registerTerminalListenerOrDispatchWaiter(
    task: Task<T>,
    registerListener: ((Task<T>) -> Unit) -> Unit,
    onComplete: (Task<T>) -> Unit,
    dispatchWaiter: (() -> Unit) -> Boolean = { wait ->
        try {
            Thread({ wait() }, "SleepMate-MlKit-Terminal-Wait").apply {
                isDaemon = true
                start()
            }
            true
        } catch (_: Exception) {
            false
        }
    }
): Throwable? {
    val handleCompletionOnce = onceCallback(onComplete)
    return try {
        registerListener(handleCompletionOnce)
        null
    } catch (error: Throwable) {
        // The once-guard also covers a listener that was attached before the
        // registration call surfaced its exception.
        dispatchMlKitTaskTerminalWait(
            task = task,
            onTerminal = { handleCompletionOnce(task) },
            dispatchWaiter = dispatchWaiter
        )
        error
    }
}

/**
 * Shared ML Kit recognition pipeline used by formal monitoring and the
 * recognition experiment.
 *
 * The detector owns image-space orientation recovery and ML Kit inference.
 * This class then applies the same visible-area/face-box validation and
 * per-frame unique-face selection for every caller. Eye probabilities
 * are evaluated independently and missing probabilities remain UNKNOWN.
 *
 * Each camera session owns one instance so evidence state is isolated between
 * sessions, while both screens execute identical recognition logic.
 */
internal data class PreparedMlKitCameraFrame(
    val nv21Buffer: java.nio.ByteBuffer,
    val enhancementDiagnostic: String?,
    val preparationNanos: Long = 0L,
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
    val bothEyesClosed: Boolean
        get() = probabilitiesValid &&
            leftEyeProbability?.let { it < SharedMlKitDetectionCore.LEFT_EYE_OPEN_THRESHOLD } == true &&
            rightEyeProbability?.let { it < SharedMlKitDetectionCore.RIGHT_EYE_OPEN_THRESHOLD } == true

    val frameState: String
        get() = when {
            !probabilitiesValid -> "UNKNOWN"
            bothEyesOpen -> "OPEN"
            bothEyesClosed -> "CLOSED"
            else -> "NOT_BOTH_OPEN"
        }
}

internal data class MlKitRecognizedFrame(
    val orientedFrame: MlKitOrientedFrame,
    val validation: FaceFrameValidation,
    val targetIndex: Int?,
    val targetFace: MlKitFaceBox?,
    val targetSelectionDiagnostic: String = "未提供目标选择诊断",
    val targetEvidenceGeneration: Long = 0L
) {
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
                faces.isEmpty() -> "NO_FACE"
                acceptedCount == 0 -> "FACE_REJECTED"
                targetFace == null -> "NO_UNIQUE_TARGET"
                else -> "EYE_PROBABILITY_INVALID"
            }
            return MlKitFrameQuality(
                faceCount = faces.size,
                acceptedFaceCount = acceptedCount,
                rejectedFaceCount = validation.candidates.size - acceptedCount,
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
    private var closed = false
    private val lifecycleLock = Any()
    private var inFlightTasks = 0
    // Evidence continuity is scoped to the oriented-frame coordinate space.
    private var lastEvidenceRotationDegrees: Int? = null

    private fun interruptPendingTargetOnValidationExecutor() {
        try {
            validationExecutor.execute { validationEngine.onTechnicalFailure() }
        } catch (_: Exception) {
            // The core may already be shutting down; no later frame can use this selector.
        }
    }

    private fun finishInFlightTask() {
        val shouldCloseDetector = synchronized(lifecycleLock) {
            // Every accepted frame/reset increments once and releases through
            // an AtomicBoolean-guarded terminal callback; underflow is impossible.
            inFlightTasks--
            closed && inFlightTasks == 0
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

    /** Low-light inference using the owned NV21 buffer prepared from this frame. */
    fun detectAndValidateAsync(
        nv21Buffer: java.nio.ByteBuffer,
        width: Int,
        height: Int,
        rotationDegrees: Int
    ): Task<MlKitRecognizedFrame> = detectAndValidateAsync(rotationDegrees) {
        detector.detectUprightAsync(nv21Buffer, width, height, rotationDegrees)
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

    private fun detectAndValidateAsync(
        evidenceOrientationDegrees: Int,
        detectUpright: () -> Task<MlKitOrientedFrame>
    ): Task<MlKitRecognizedFrame> {
        val completion = TaskCompletionSource<MlKitRecognizedFrame>()
        val accepted = synchronized(lifecycleLock) {
            if (closed) false else {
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
        // If allocating the once-guard itself fails, release the reservation directly;
        // no detector Task has been submitted yet.
        val finishInFlightOnce = try {
            onceCallback { finishInFlightTask() }
        } catch (error: Throwable) {
            try {
                finishInFlightTask()
            } catch (_: Throwable) {
                // Preserve the original allocation failure.
            }
            throw error
        }
        try {
            completion.task.addOnCompleteListener(Executor { command -> command.run() }) {
                finishInFlightOnce()
            }
        } catch (error: Throwable) {
            // Listener registration itself can fail (for example under memory
            // pressure). This frame never reaches validation, so break any
            // current target evidence epoch on the validation executor.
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
        val handleDetectorCompletion: (Task<MlKitOrientedFrame>) -> Unit = try {
            onceCallback { completedTask ->
                if (completedTask.isSuccessful) {
                    try {
                        val orientedFrame = completedTask.result
                            ?: throw IllegalStateException("ML Kit detector completed without a frame result")
                        val detection = orientedFrame.detection.copy(
                            evidenceOrientationDegrees = normalizeCameraRotationDegrees(
                                evidenceOrientationDegrees
                            )
                        )
                        // A detector capacity/timeout/resource error is not a
                        // successful empty-face frame. Propagate it through the Task failure path.
                        detection.errorMessage?.let { message ->
                            throw IllegalStateException("ML Kit detection failed: $message")
                        }
                        // Recovery detections are mapped back into the CameraX-normalized
                        // base frame. Reset the current evidence epoch only when CameraX's base orientation changes.
                        val currentRotationDegrees = detection.evidenceOrientationDegrees
                        if (lastEvidenceRotationDegrees != null &&
                            lastEvidenceRotationDegrees != currentRotationDegrees
                        ) {
                            validationEngine.resetEvidenceState()
                            lastEvidenceRotationDegrees = currentRotationDegrees
                        }
                        val validation = validationEngine.validateMlKitFrameDetailed(
                            detection.faces,
                            orientedFrame.frameWidth,
                            orientedFrame.frameHeight
                        )
                        val targetIndex = validationEngine.targetMlKitIndexForFrame(
                            detection.faces,
                            validation.acceptedIndexes
                        )
                        val targetFace = targetIndex?.let { detection.faces.getOrNull(it) }
                        completion.setResult(
                            MlKitRecognizedFrame(
                                orientedFrame = orientedFrame,
                                validation = validation,
                                targetIndex = targetIndex,
                                targetFace = targetFace,
                                targetSelectionDiagnostic = validationEngine.selectionDiagnostic(),
                                targetEvidenceGeneration = validationEngine.evidenceGeneration()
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
                        completion.trySetException(
                            error as? Exception ?: RuntimeException("Unexpected ML Kit validation failure", error)
                        )
                        if (error is Error) throw error
                    }
                } else {
                    // A technical frame failure breaks only an unconfirmed
                    // current target evidence epoch on the serialized validation executor.
                    validationEngine.onTechnicalFailure()
                    completion.trySetException(
                        completedTask.exception
                            ?: IllegalStateException("ML Kit detector task was canceled")
                    )
                }
            }
        } catch (error: Throwable) {
            // Callback construction precedes detector submission. If allocation
            // fails here, no ML Kit task owns the frame and the lease can be released.
            try {
                finishInFlightOnce()
            } catch (_: Throwable) {
                // Preserve the original allocation failure.
            }
            throw error
        }
        try {
            val detectorTask = detectUpright()
            submittedDetectorTask = detectorTask
            detectorTask.addOnCompleteListener(validationExecutor) { completedTask ->
                handleDetectorCompletion(completedTask)
            }
        } catch (error: Throwable) {
            val detectorTask = submittedDetectorTask
            if (detectorTask == null) {
                interruptPendingTargetOnValidationExecutor()
                completion.trySetException(
                    when (error) {
                        is OutOfMemoryError -> RuntimeException(
                            "Shared ML Kit detection submission ran out of memory", error
                        )
                        is Exception -> error
                        else -> RuntimeException(
                            "Unexpected ML Kit detection submission failure", error
                        )
                    }
                )
            } else {
                // A single completion listener may have been partially registered
                // before throwing. Wait for the detector task, then enqueue the same
                // exactly-once result handler on the serial validation executor.
                awaitMlKitTaskTerminal(detectorTask)
                try {
                    validationExecutor.execute {
                        handleDetectorCompletion(detectorTask)
                    }
                } catch (dispatchError: Throwable) {
                    interruptPendingTargetOnValidationExecutor()
                    completion.trySetException(
                        dispatchError as? Exception
                            ?: RuntimeException("Unable to dispatch ML Kit completion handling", dispatchError)
                    )
                    if (dispatchError is Error) throw dispatchError
                }
            }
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
            if (closed) false else {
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
        val finishInFlightOnce = try {
            onceCallback { finishInFlightTask() }
        } catch (error: Throwable) {
            try {
                finishInFlightTask()
            } catch (_: Throwable) {
                // Preserve the original allocation failure.
            }
            throw error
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
        val finishReset: (Task<Void>) -> Unit = try {
            { completedTask ->
                if (!completedTask.isSuccessful) {
                    completion.trySetException(
                        completedTask.exception
                            ?: IllegalStateException("ML Kit detector reset was canceled")
                    )
                } else {
                    try {
                        validationExecutor.execute {
                            try {
                                validationEngine.resetEvidenceState()
                                lastEvidenceRotationDegrees = null
                                completion.trySetResult(null)
                            } catch (error: Exception) {
                                completion.trySetException(error)
                            } catch (error: OutOfMemoryError) {
                                completion.trySetException(
                                    RuntimeException("ML Kit evidence-state reset ran out of memory", error)
                                )
                            } catch (error: Throwable) {
                                completion.trySetException(
                                    error as? Exception ?: RuntimeException("Unexpected ML Kit evidence-state reset failure", error)
                                )
                                if (error is Error) throw error
                            }
                        }
                    } catch (error: Exception) {
                        completion.trySetException(error)
                    } catch (error: Throwable) {
                        completion.trySetException(
                            error as? Exception ?: RuntimeException("Unexpected ML Kit reset dispatch failure", error)
                        )
                        if (error is Error) throw error
                    }
                }
            }
        } catch (error: Throwable) {
            // The completion listener is installed, but no reset has been submitted.
            // Release the lease directly if the reset callback cannot be allocated.
            try {
                finishInFlightOnce()
            } catch (_: Throwable) {
                // Preserve the original allocation failure.
            }
            throw error
        }
        try {
            val resetTask = detector.resetOrientationRecoveryAsync()
            submittedResetTask = resetTask
            // A single terminal listener avoids partially registering success
            // and failure callbacks. The direct executor preserves detector
            // ordering before any later frame can enqueue validation work.
            val listenerRegistrationError = registerTerminalListenerOrDispatchWaiter(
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
            // The helper either dispatches a terminal waiter or retains the lease
            // when dispatch is impossible. Do not complete early on registration error.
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

    fun diagnosticSnapshot(faces: List<MlKitFaceBox>, frameWidth: Int, frameHeight: Int): String =
        validationEngine.diagnosticSnapshot(faces, frameWidth, frameHeight)

    override fun close() {
        val shouldCloseDetector = synchronized(lifecycleLock) {
            if (closed) return
            closed = true
            inFlightTasks == 0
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
        const val DEFAULT_MINIMUM_VISIBLE_AREA_RATIO = FaceValidationEngine.PRODUCTION_MINIMUM_VISIBLE_AREA_RATIO
        const val LEFT_EYE_OPEN_THRESHOLD = 0.25f
        const val RIGHT_EYE_OPEN_THRESHOLD = 0.25f


    }
}
