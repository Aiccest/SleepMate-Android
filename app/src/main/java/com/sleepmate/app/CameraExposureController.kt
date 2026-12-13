package com.sleepmate.app

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.os.SystemClock
import android.util.Range
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.core.Camera
import androidx.camera.core.ImageProxy
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min

/**
 * Fully automatic front-camera exposure adaptation.
 *
 * CameraX AE/EV is preferred. If the device supports MANUAL_SENSOR and EV
 * compensation has reached its hardware limit without sufficient image
 * brightness, the controller may automatically switch to bounded manual
 * exposure-time/ISO control. No user-facing controls are exposed.
 */
@androidx.annotation.OptIn(markerClass = [ExperimentalCamera2Interop::class])
internal class CameraExposureController(
    private val camera: Camera,
    private val callbackExecutor: Executor,
    private val diagnostic: (String) -> Unit
) {
    private val closed = AtomicBoolean(false)
    private val requestLifecycleLock = Any()
    private var pendingControlRequests = 0
    private var captureOptionsClearStarted = false
    private val completionExecutor = Executor { command -> command.run() }
    private val exposureState = camera.cameraInfo.exposureState
    private val camera2Info = runCatching { Camera2CameraInfo.from(camera.cameraInfo) }.getOrNull()
    private val camera2Control = runCatching { Camera2CameraControl.from(camera.cameraControl) }.getOrNull()

    private val compensationRange = exposureState.exposureCompensationRange
    private val compensationStepEv = runCatching {
        exposureState.exposureCompensationStep.toDouble()
    }.getOrDefault(0.0)
    private val compensationSupported = exposureState.isExposureCompensationSupported &&
        compensationStepEv > 0.0 && compensationRange.lower != compensationRange.upper

    private val capabilities = characteristic(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
    private val aeModes = characteristic(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES)
    private val antibandingModes = characteristic(CameraCharacteristics.CONTROL_AE_AVAILABLE_ANTIBANDING_MODES)
    private val aeLockAvailable = characteristic(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) == true
    private val exposureTimeRange: Range<Long>? = characteristic(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
    private val sensitivityRange: Range<Int>? = characteristic(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
    private val maxFrameDurationNs: Long? = characteristic(CameraCharacteristics.SENSOR_INFO_MAX_FRAME_DURATION)
    private val manualSensorSupported = capabilities?.contains(
        CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR
    ) == true && aeModes?.contains(CaptureRequest.CONTROL_AE_MODE_OFF) == true &&
        exposureTimeRange != null && sensitivityRange != null && camera2Control != null
    private val autoAntibandingSupported = antibandingModes?.contains(
        CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO
    ) == true

    @Volatile private var latestExposureTimeNs: Long? = null
    @Volatile private var latestSensitivityIso: Int? = null
    @Volatile private var latestAeState: Int? = null
    @Volatile private var latestFrameDurationNs: Long? = null
    @Volatile private var lastLumaMean: Double? = null
    @Volatile private var lastLumaSampleAtElapsedMs = 0L
    @Volatile private var lastLumaMin: Int? = null
    @Volatile private var lastLumaMax: Int? = null
    private val exposureDecisionCore = SharedExposureFeedbackCore()

    /** True only when a recent raw Y-plane sample is below the shared dark threshold. */
    val isLowLightForRecognitionFallback: Boolean
        get() {
            val sampledAt = lastLumaSampleAtElapsedMs
            val sampleAgeMs = SystemClock.elapsedRealtime() - sampledAt
            return sampledAt > 0L && sampleAgeMs in 0L..MAX_LOW_LIGHT_SAMPLE_AGE_MS &&
                lastLumaMean?.let { it < SharedExposureFeedbackCore.DARK_LUMA_THRESHOLD } == true
        }
    @Volatile private var evAdjustmentCount = 0
    @Volatile private var manualAdjustmentCount = 0
    @Volatile private var interopOptionsApplied = false
    @Volatile private var manualExposureTimeNs: Long? = null
    @Volatile private var manualIso: Int? = null
    @Volatile private var lastControlError: String? = null

    init {
        emitDiagnostic(
            "EXPOSURE_CAPABILITIES cameraId=${camera2Info?.cameraId ?: "unavailable"} " +
                "aeModes=${aeModes?.contentToString() ?: "unavailable"} " +
                "evSupported=$compensationSupported evIndexRange=$compensationRange " +
                "evStep=${compensationStepEv}EV evRange=${if (compensationSupported) {
                    "${compensationRange.lower * compensationStepEv}..${compensationRange.upper * compensationStepEv}EV"
                } else "unavailable"} " +
                "manualSensor=$manualSensorSupported exposureTimeRangeNs=$exposureTimeRange " +
                "isoRange=$sensitivityRange maxFrameDurationNs=$maxFrameDurationNs " +
                "aeLock=$aeLockAvailable antibanding=${antibandingModes?.contentToString() ?: "unavailable"} " +
                "autoAntibanding=$autoAntibandingSupported"
        )
        applyAutomaticAntibandingHint()
    }

    private fun <T> characteristic(key: CameraCharacteristics.Key<T>): T? =
        runCatching { camera2Info?.getCameraCharacteristic(key) }.getOrNull()

    /** Reserve the request before dispatch so close cannot overtake submission. */
    private fun beginControlRequest(): Boolean = synchronized(requestLifecycleLock) {
        if (closed.get()) return@synchronized false
        pendingControlRequests++
        true
    }

    /**
     * A request already handed to CameraX/Camera2 cannot be cancelled reliably.
     * Defer clearing interop options until every accepted request has completed.
     */
    private fun finishControlRequest() {
        val shouldClear = synchronized(requestLifecycleLock) {
            if (pendingControlRequests > 0) pendingControlRequests--
            if (closed.get() && pendingControlRequests == 0 &&
                !captureOptionsClearStarted &&
                (interopOptionsApplied || exposureDecisionCore.manualModeActive ||
                    exposureDecisionCore.aeLockActive)
            ) {
                captureOptionsClearStarted = true
                true
            } else false
        }
        if (shouldClear) clearCaptureOptionsSafely()
    }

    private fun clearCaptureOptionsSafely() {
        runCatching { camera2Control?.clearCaptureRequestOptions() }
    }

    private fun finishRequestAfterSynchronousFailure() {
        finishControlRequest()
    }

    /**
     * Register a completion callback without allowing listener-registration failure
     * to strand a reserved hardware-request count. If registration fails, wait for
     * the underlying CameraX request to reach a terminal state before releasing it.
     */
    private fun observeControlRequestCompletion(
        future: com.google.common.util.concurrent.ListenableFuture<*>,
        onComplete: () -> Unit
    ) {
        val delivered = AtomicBoolean(false)
        val callback = Runnable {
            if (delivered.compareAndSet(false, true)) onComplete()
        }
        try {
            future.addListener(callback, completionExecutor)
        } catch (registrationError: Throwable) {
            // Do not block the caller (often the main thread during controller
            // construction) while draining a request whose listener could not be
            // registered. The camera executor owns this fallback wait instead.
            val waitForCompletion = Runnable {
                var interrupted = false
                try {
                    while (!future.isDone) {
                        try {
                            future.get()
                        } catch (_: InterruptedException) {
                            interrupted = true
                        } catch (_: java.util.concurrent.ExecutionException) {
                            // The failed request is still terminal; its completion callback
                            // must release the reserved request count and reconcile state.
                        } catch (_: java.util.concurrent.CancellationException) {
                            // Cancellation is also a terminal request state.
                        } catch (_: Throwable) {
                            // An unexpected wait failure does not prove that CameraX has
                            // stopped applying the request. Retain ownership until isDone.
                            while (!future.isDone) {
                                try {
                                    Thread.sleep(10L)
                                } catch (_: InterruptedException) {
                                    interrupted = true
                                }
                            }
                        }
                    }
                } finally {
                    try {
                        // Let the completion handler read the now-terminal future before
                        // restoring interruption to the worker that drained the request.
                        callback.run()
                    } finally {
                        if (interrupted) Thread.currentThread().interrupt()
                    }
                }
            }
            // The camera executor can already be shut down during service teardown.
            // Never fall back to waiting on the caller (often Main): use a small
            // daemon waiter so the hardware request remains accounted for without
            // blocking lifecycle teardown.
            ExposureCompletionFallback.dispatch(callbackExecutor, waitForCompletion)
            if (registrationError is Error) throw registrationError
            emitDiagnostic(
                "EXPOSURE_COMPLETION_LISTENER_REGISTRATION_FAILED error=" +
                    "${registrationError.javaClass.simpleName}: ${registrationError.message}"
            )
        }
    }

    // Logging is observational only; it must not abort camera/exposure callbacks
    // or strand a pending control request when a diagnostic sink fails.
    private fun emitDiagnostic(message: String) {
        try {
            diagnostic(message)
        } catch (_: Throwable) {
            // Preserve camera control and resource-drain behavior.
        }
    }

    fun onCaptureResult(result: CaptureResult) {
        if (closed.get()) return
        latestExposureTimeNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME)
        latestSensitivityIso = result.get(CaptureResult.SENSOR_SENSITIVITY)
        latestAeState = result.get(CaptureResult.CONTROL_AE_STATE)
        latestFrameDurationNs = result.get(CaptureResult.SENSOR_FRAME_DURATION)
        exposureDecisionCore.onCaptureFeedback(
            aeLockEnabled = result.get(CaptureResult.CONTROL_AE_LOCK),
            manualExposureEnabled = result.get(CaptureResult.CONTROL_AE_MODE)
                ?.let { it == CaptureRequest.CONTROL_AE_MODE_OFF }
        )
    }

    /** Called on the camera analyzer executor; samples at the shared core's 500 ms cadence. */
    fun onImageFrame(proxy: ImageProxy) {
        if (closed.get()) return
        val now = SystemClock.elapsedRealtime()
        if (!exposureDecisionCore.shouldSample(now)) return
        val sample = sampleLuma(proxy) ?: return
        exposureDecisionCore.recordLumaSample(now)
        lastLumaMean = sample.mean
        lastLumaSampleAtElapsedMs = now
        lastLumaMin = sample.minimum
        lastLumaMax = sample.maximum
        emitDiagnostic(
            "EXPOSURE_LUMA mean=${"%.1f".format(java.util.Locale.US, sample.mean)} " +
                "min=${sample.minimum} max=${sample.maximum} " +
                "aeState=${aeStateName(latestAeState)} " +
                "exposureNs=$latestExposureTimeNs iso=$latestSensitivityIso " +
                "evIndex=${exposureState.exposureCompensationIndex}"
        )
        adaptToBrightness(sample.mean, now)
    }

    private data class LumaSample(val mean: Double, val minimum: Int, val maximum: Int)
    private companion object {
        const val MAX_LOW_LIGHT_SAMPLE_AGE_MS = 1_500L
    }


    private fun sampleLuma(proxy: ImageProxy): LumaSample? {
        if (proxy.format != android.graphics.ImageFormat.YUV_420_888) return null
        val plane = proxy.planes.firstOrNull() ?: return null
        val width = proxy.width
        val height = proxy.height
        if (width <= 0 || height <= 0 || plane.rowStride <= 0 || plane.pixelStride <= 0) return null
        val buffer = plane.buffer.duplicate()
        val xStep = max(1, width / 16)
        val yStep = max(1, height / 12)
        val expectedColumns = (width - 1) / xStep + 1
        val expectedRows = (height - 1) / yStep + 1
        val expectedSamples = expectedColumns.toLong() * expectedRows.toLong()
        var minimum = 255
        var maximum = 0
        var sum = 0L
        var count = 0L
        for (y in 0 until height step yStep) {
            for (x in 0 until width step xStep) {
                // Use Long for stride arithmetic and reject the whole sample if
                // any requested point is outside the plane. Partial luma grids
                // can bias exposure feedback toward whichever rows remain.
                val offset = y.toLong() * plane.rowStride.toLong() +
                    x.toLong() * plane.pixelStride.toLong()
                if (offset < 0L || offset >= buffer.limit().toLong()) return null
                val value = buffer.get(offset.toInt()).toInt() and 0xFF
                minimum = min(minimum, value)
                maximum = max(maximum, value)
                sum += value.toLong()
                count++
            }
        }
        if (count != expectedSamples || count == 0L) return null
        return LumaSample(sum.toDouble() / count.toDouble(), minimum, maximum)
    }

    private fun adaptToBrightness(mean: Double, now: Long) {
        if (closed.get() || exposureDecisionCore.isHardwareRequestPending) return
        when (val decision = exposureDecisionCore.evaluate(
            mean = mean,
            nowElapsedMs = now,
            currentEvIndex = exposureState.exposureCompensationIndex,
            compensationSupported = compensationSupported,
            compensationLower = compensationRange.lower,
            compensationUpper = compensationRange.upper,
            compensationStepEv = compensationStepEv,
            aeLockAvailable = aeLockAvailable,
            aeLockActive = exposureDecisionCore.aeLockActive,
            manualModeActive = exposureDecisionCore.manualModeActive,
            manualSensorSupported = manualSensorSupported
        )) {
            SharedExposureFeedbackCore.Decision.None -> Unit
            is SharedExposureFeedbackCore.Decision.SetAeLock -> setAeLock(decision.enabled)
            is SharedExposureFeedbackCore.Decision.SetEvIndex -> requestEvIndex(decision.targetIndex)
            SharedExposureFeedbackCore.Decision.AdjustManualExposure -> adjustManualExposure(mean)
        }
    }

    private fun applyAutomaticAntibandingHint() {
        if (!autoAntibandingSupported) return
        val control = camera2Control ?: return
        if (!beginControlRequest()) return
        // Include option construction in the guarded submission. Once the request
        // is reserved, even a synchronous builder failure must release its count so
        // close() cannot wait forever before clearing the Camera2 options.
        val future = runCatching {
            val options = CaptureRequestOptions.Builder()
                .setCaptureRequestOption(
                    CaptureRequest.CONTROL_AE_ANTIBANDING_MODE,
                    CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO
                )
                .build()
            control.setCaptureRequestOptions(options)
        }.getOrElse {
            try {
                if (!closed.get()) {
                    lastControlError = "antibanding request: ${it.javaClass.simpleName}: ${it.message}"
                    runCatching {
                        emitDiagnostic("EXPOSURE_ANTIBANDING_REQUEST_FAILED error=$lastControlError")
                    }
                }
            } finally {
                finishRequestAfterSynchronousFailure()
            }
            return
        }
        interopOptionsApplied = true
        observeControlRequestCompletion(future) {
            try {
                if (!closed.get()) {
                    runCatching { future.get() }
                        .onSuccess { if (!closed.get()) emitDiagnostic("EXPOSURE_ANTIBANDING_APPLIED mode=AUTO") }
                        .onFailure {
                            if (!closed.get()) {
                                lastControlError = "antibanding result: ${it.javaClass.simpleName}: ${it.message}"
                                emitDiagnostic("EXPOSURE_ANTIBANDING_APPLY_FAILED error=$lastControlError")
                            }
                        }
                }
            } finally {
                finishControlRequest()
            }
        }
    }

    private fun setAeLock(enabled: Boolean) {
        val control = camera2Control ?: return
        if (!aeLockAvailable || exposureDecisionCore.isHardwareRequestPending) return
        // Configure the builder before reserving either lifecycle counter. The
        // final build and CameraX submission remain inside runCatching below, so
        // a synchronous build failure releases both reserved request states.
        val builder = CaptureRequestOptions.Builder()
            .setCaptureRequestOption(CaptureRequest.CONTROL_AE_LOCK, enabled)
        if (autoAntibandingSupported) {
            builder.setCaptureRequestOption(
                CaptureRequest.CONTROL_AE_ANTIBANDING_MODE,
                CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO
            )
        }
        if (!exposureDecisionCore.tryBeginHardwareRequest()) return
        exposureDecisionCore.expectAeLockFeedback(enabled)
        if (!beginControlRequest()) {
            exposureDecisionCore.cancelExpectedCaptureFeedback()
            exposureDecisionCore.finishHardwareRequest()
            return
        }
        val future = runCatching { control.setCaptureRequestOptions(builder.build()) }.getOrElse {
            try {
                exposureDecisionCore.cancelExpectedCaptureFeedback()
                exposureDecisionCore.finishHardwareRequest()
                if (!closed.get()) {
                    lastControlError = "AE lock request: ${it.javaClass.simpleName}: ${it.message}"
                    runCatching {
                        emitDiagnostic("EXPOSURE_AE_LOCK_REQUEST_FAILED enabled=$enabled error=$lastControlError")
                    }
                }
            } finally {
                finishRequestAfterSynchronousFailure()
            }
            return
        }
        interopOptionsApplied = true
        observeControlRequestCompletion(future) {
            try {
                if (!closed.get()) {
                    try {
                        future.get()
                        if (!closed.get()) {
                            exposureDecisionCore.markAdjustmentRequested(SystemClock.elapsedRealtime())
                            exposureDecisionCore.onAeLockRequestApplied(enabled)
                            emitDiagnostic("EXPOSURE_AE_LOCK_APPLIED enabled=$enabled")
                        }
                    } catch (error: Exception) {
                        if (!closed.get()) {
                            exposureDecisionCore.cancelExpectedCaptureFeedback()
                            lastControlError = "AE lock result: ${error.javaClass.simpleName}: ${error.message}"
                            emitDiagnostic("EXPOSURE_AE_LOCK_APPLY_FAILED enabled=$enabled error=$lastControlError")
                        }
                    }
                }
            } finally {
                exposureDecisionCore.finishHardwareRequest()
                finishControlRequest()
            }
        }
    }

    private fun requestEvIndex(targetIndex: Int) {
        if (!exposureDecisionCore.tryBeginHardwareRequest()) return
        if (!beginControlRequest()) {
            exposureDecisionCore.finishHardwareRequest()
            return
        }
        val future = runCatching { camera.cameraControl.setExposureCompensationIndex(targetIndex) }
            .getOrElse {
                try {
                    exposureDecisionCore.finishHardwareRequest()
                    if (!closed.get()) {
                        lastControlError = "EV request: ${it.javaClass.simpleName}: ${it.message}"
                        runCatching {
                            emitDiagnostic("EXPOSURE_EV_REQUEST_FAILED targetIndex=$targetIndex error=$lastControlError")
                        }
                    }
                } finally {
                    finishRequestAfterSynchronousFailure()
                }
                return
            }
        observeControlRequestCompletion(future) {
            try {
                if (!closed.get()) {
                    try {
                        val applied = future.get()
                        if (!closed.get()) {
                            exposureDecisionCore.markAdjustmentRequested(SystemClock.elapsedRealtime())
                            evAdjustmentCount++
                            emitDiagnostic(
                                "EXPOSURE_EV_APPLIED requestedIndex=$targetIndex appliedIndex=$applied " +
                                    "ev=${"%.2f".format(java.util.Locale.US, applied * compensationStepEv)}"
                            )
                        }
                    } catch (error: Exception) {
                        if (!closed.get()) {
                            lastControlError = "EV result: ${error.javaClass.simpleName}: ${error.message}"
                            emitDiagnostic("EXPOSURE_EV_APPLY_FAILED targetIndex=$targetIndex error=$lastControlError")
                        }
                    }
                }
            } finally {
                exposureDecisionCore.finishHardwareRequest()
                finishControlRequest()
            }
        }
    }

    private fun adjustManualExposure(mean: Double) {
        if (!manualSensorSupported || exposureDecisionCore.isHardwareRequestPending) return
        val timeRange = exposureTimeRange ?: return
        val isoRange = sensitivityRange ?: return
        val currentTime = (latestExposureTimeNs ?: manualExposureTimeNs)?.coerceIn(timeRange.lower, timeRange.upper)
            ?: return
        val currentIso = (latestSensitivityIso ?: manualIso)?.coerceIn(isoRange.lower, isoRange.upper)
            ?: return

        val target = exposureDecisionCore.calculateManualExposureTarget(
            mean = mean,
            currentExposureNs = currentTime,
            currentIso = currentIso,
            exposureLowerNs = timeRange.lower,
            exposureUpperNs = timeRange.upper,
            isoLower = isoRange.lower,
            isoUpper = isoRange.upper,
            maxFrameDurationNs = maxFrameDurationNs
        ) ?: return

        if (target.exposureTimeNs == currentTime && target.iso == currentIso) {
            emitDiagnostic(
                "EXPOSURE_MANUAL_LIMIT reached exposureNs=$currentTime iso=$currentIso " +
                    "exposureRange=$timeRange isoRange=$isoRange"
            )
            return
        }

        applyManualRequest(target.exposureTimeNs, target.iso)
    }

    private fun applyManualRequest(exposureNs: Long, iso: Int) {
        val control = camera2Control ?: return
        if (!exposureDecisionCore.tryBeginHardwareRequest()) return
        if (!beginControlRequest()) {
            exposureDecisionCore.cancelExpectedCaptureFeedback()
            exposureDecisionCore.finishHardwareRequest()
            return
        }
        exposureDecisionCore.expectManualExposureFeedback()
        val future = runCatching {
            val options = CaptureRequestOptions.Builder()
                .setCaptureRequestOption(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                .setCaptureRequestOption(CaptureRequest.SENSOR_EXPOSURE_TIME, exposureNs)
                .setCaptureRequestOption(CaptureRequest.SENSOR_SENSITIVITY, iso)
                .setCaptureRequestOption(
                    CaptureRequest.SENSOR_FRAME_DURATION,
                    max(exposureNs, (latestFrameDurationNs ?: exposureNs).coerceAtMost(maxFrameDurationNs ?: Long.MAX_VALUE))
                )
                .build()
            control.setCaptureRequestOptions(options)
        }.getOrElse {
            try {
                exposureDecisionCore.cancelExpectedCaptureFeedback()
                exposureDecisionCore.finishHardwareRequest()
                if (!closed.get()) {
                    lastControlError = "manual request: ${it.javaClass.simpleName}: ${it.message}"
                    runCatching { emitDiagnostic("EXPOSURE_MANUAL_REQUEST_FAILED error=$lastControlError") }
                }
            } finally {
                finishRequestAfterSynchronousFailure()
            }
            return
        }
        interopOptionsApplied = true
        observeControlRequestCompletion(future) {
            try {
                if (!closed.get()) {
                    try {
                        future.get()
                        if (!closed.get()) {
                            exposureDecisionCore.markAdjustmentRequested(SystemClock.elapsedRealtime())
                            exposureDecisionCore.onManualExposureRequestApplied()
                            manualExposureTimeNs = exposureNs
                            manualIso = iso
                            manualAdjustmentCount++
                            emitDiagnostic(
                                "EXPOSURE_MANUAL_APPLIED ae=OFF exposureNs=$exposureNs iso=$iso " +
                                    "requestCount=$manualAdjustmentCount"
                            )
                        }
                    } catch (error: Exception) {
                        if (!closed.get()) {
                            exposureDecisionCore.cancelExpectedCaptureFeedback()
                            lastControlError = "manual result: ${error.javaClass.simpleName}: ${error.message}"
                            emitDiagnostic("EXPOSURE_MANUAL_APPLY_FAILED error=$lastControlError")
                        }
                    }
                }
            } finally {
                exposureDecisionCore.finishHardwareRequest()
                finishControlRequest()
            }
        }
    }

    fun summary(): String =
        "evSupported=$compensationSupported evRange=$compensationRange evStep=$compensationStepEv " +
            "evCurrentIndex=${exposureState.exposureCompensationIndex} evAdjustments=$evAdjustmentCount " +
            "manualSensorSupported=$manualSensorSupported manualMode=${exposureDecisionCore.manualModeActive} aeLockAvailable=$aeLockAvailable aeLockActive=${exposureDecisionCore.aeLockActive} " +
            "manualExposureNs=$manualExposureTimeNs manualIso=$manualIso manualAdjustments=$manualAdjustmentCount " +
            "lastLumaMean=$lastLumaMean lumaMin=$lastLumaMin lumaMax=$lastLumaMax " +
            "captureExposureNs=$latestExposureTimeNs captureIso=$latestSensitivityIso " +
            "aeState=${aeStateName(latestAeState)} frameDurationNs=$latestFrameDurationNs " +
            "lastControlError=$lastControlError"

    fun close() {
        val shouldClear = synchronized(requestLifecycleLock) {
            if (!closed.compareAndSet(false, true)) return
            if (pendingControlRequests == 0 && !captureOptionsClearStarted &&
                (interopOptionsApplied || exposureDecisionCore.manualModeActive ||
                    exposureDecisionCore.aeLockActive)
            ) {
                captureOptionsClearStarted = true
                true
            } else false
        }
        if (shouldClear) clearCaptureOptionsSafely()
    }

    private fun aeStateName(value: Int?): String = when (value) {
        CaptureResult.CONTROL_AE_STATE_INACTIVE -> "INACTIVE"
        CaptureResult.CONTROL_AE_STATE_SEARCHING -> "SEARCHING"
        CaptureResult.CONTROL_AE_STATE_CONVERGED -> "CONVERGED"
        CaptureResult.CONTROL_AE_STATE_LOCKED -> "LOCKED"
        CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED -> "FLASH_REQUIRED"
        CaptureResult.CONTROL_AE_STATE_PRECAPTURE -> "PRECAPTURE"
        null -> "UNAVAILABLE"
        else -> "UNKNOWN($value)"
    }

    companion object {
    }
}
