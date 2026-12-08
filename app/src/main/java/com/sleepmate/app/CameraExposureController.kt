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
import kotlin.math.roundToInt

/**
 * Fully automatic front-camera exposure adaptation.
 *
 * CameraX AE/EV is preferred. If the device supports MANUAL_SENSOR and EV
 * compensation has reached its hardware limit without sufficient image
 * brightness, the controller may automatically switch to bounded manual
 * exposure-time/ISO control. No user-facing controls are exposed.
 */
@OptIn(ExperimentalCamera2Interop::class)
internal class CameraExposureController(
    private val camera: Camera,
    private val callbackExecutor: Executor,
    private val diagnostic: (String) -> Unit
) {
    private val closed = AtomicBoolean(false)
    private val requestPending = AtomicBoolean(false)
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
    @Volatile private var lastLumaMin: Int? = null
    @Volatile private var lastLumaMax: Int? = null
    @Volatile private var lastLumaAtElapsedMs = 0L
    @Volatile private var lastAdjustmentAtElapsedMs = 0L
    @Volatile private var lowBrightnessSamples = 0
    @Volatile private var highBrightnessSamples = 0
    @Volatile private var evAdjustmentCount = 0
    @Volatile private var manualAdjustmentCount = 0
    @Volatile private var manualModeActive = false
    @Volatile private var aeLockActive = false
    @Volatile private var stableBrightnessSamples = 0
    @Volatile private var interopOptionsApplied = false
    @Volatile private var manualExposureTimeNs: Long? = null
    @Volatile private var manualIso: Int? = null
    @Volatile private var lastControlError: String? = null

    init {
        diagnostic(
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

    fun onCaptureResult(result: CaptureResult) {
        latestExposureTimeNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME)
        latestSensitivityIso = result.get(CaptureResult.SENSOR_SENSITIVITY)
        latestAeState = result.get(CaptureResult.CONTROL_AE_STATE)
        latestFrameDurationNs = result.get(CaptureResult.SENSOR_FRAME_DURATION)
    }

    /** Called on the camera analyzer executor; samples at most once per second. */
    fun onImageFrame(proxy: ImageProxy) {
        if (closed.get()) return
        val now = SystemClock.elapsedRealtime()
        if (now - lastLumaAtElapsedMs < LUMA_SAMPLE_INTERVAL_MS) return
        val sample = sampleLuma(proxy) ?: return
        lastLumaAtElapsedMs = now
        lastLumaMean = sample.mean
        lastLumaMin = sample.minimum
        lastLumaMax = sample.maximum
        diagnostic(
            "EXPOSURE_LUMA mean=${"%.1f".format(java.util.Locale.US, sample.mean)} " +
                "min=${sample.minimum} max=${sample.maximum} " +
                "aeState=${aeStateName(latestAeState)} " +
                "exposureNs=$latestExposureTimeNs iso=$latestSensitivityIso " +
                "evIndex=${exposureState.exposureCompensationIndex}"
        )
        adaptToBrightness(sample.mean, now)
    }

    private data class LumaSample(val mean: Double, val minimum: Int, val maximum: Int)

    private fun sampleLuma(proxy: ImageProxy): LumaSample? {
        if (proxy.format != android.graphics.ImageFormat.YUV_420_888) return null
        val plane = proxy.planes.firstOrNull() ?: return null
        val buffer = plane.buffer.duplicate()
        val xStep = max(1, proxy.width / 16)
        val yStep = max(1, proxy.height / 12)
        var minimum = 255
        var maximum = 0
        var sum = 0L
        var count = 0
        for (y in 0 until proxy.height step yStep) {
            for (x in 0 until proxy.width step xStep) {
                val offset = y * plane.rowStride + x * plane.pixelStride
                if (offset >= 0 && offset < buffer.limit()) {
                    val value = buffer.get(offset).toInt() and 0xFF
                    minimum = min(minimum, value)
                    maximum = max(maximum, value)
                    sum += value.toLong()
                    count++
                }
            }
        }
        if (count == 0) return null
        return LumaSample(sum.toDouble() / count, minimum, maximum)
    }

    private fun adaptToBrightness(mean: Double, now: Long) {
        if (closed.get() || now - lastAdjustmentAtElapsedMs < ADJUSTMENT_INTERVAL_MS) return
        // Lock AE only after brightness has actually converged near TARGET_LUMA.
        // A broad "acceptable" range can freeze a visibly dim frame before the
        // exposure controller has corrected it.
        if (mean in DARK_LUMA_THRESHOLD..BRIGHT_LUMA_THRESHOLD) {
            lowBrightnessSamples = 0
            highBrightnessSamples = 0
            stableBrightnessSamples++
            if (stableBrightnessSamples >= REQUIRED_STABLE_SAMPLES && aeLockAvailable &&
                !aeLockActive && !manualModeActive
            ) {
                setAeLock(true, now)
            }
            return
        }

        stableBrightnessSamples = 0
        if (aeLockActive) {
            setAeLock(false, now)
            return
        }

        if (mean < DARK_LUMA_THRESHOLD) {
            lowBrightnessSamples++
            highBrightnessSamples = 0
        } else if (mean > BRIGHT_LUMA_THRESHOLD) {
            highBrightnessSamples++
            lowBrightnessSamples = 0
        } else {
            lowBrightnessSamples = 0
            highBrightnessSamples = 0
            return
        }

        if (manualModeActive) {
            if (lowBrightnessSamples >= REQUIRED_DARK_SAMPLES ||
                highBrightnessSamples >= REQUIRED_BRIGHT_SAMPLES
            ) {
                adjustManualExposure(mean, now)
            }
            return
        }

        if (compensationSupported) {
            val current = exposureState.exposureCompensationIndex
            val target = calculateTargetEvIndex(mean, current)
            if (target != current) {
                requestEvIndex(target, now)
                return
            }
        }

        // Do not wait for a slow one-step EV walk. Once the requested EV is at
        // the real device limit, two consecutive dark samples are enough to
        // hand control to bounded MANUAL_SENSOR compensation.
        val evAtLimit = !compensationSupported ||
            (mean < DARK_LUMA_THRESHOLD && exposureState.exposureCompensationIndex >= compensationRange.upper) ||
            (mean > BRIGHT_LUMA_THRESHOLD && exposureState.exposureCompensationIndex <= compensationRange.lower)
        if (evAtLimit && lowBrightnessSamples >= REQUIRED_DARK_SAMPLES && manualSensorSupported) {
            adjustManualExposure(mean, now)
        }
    }

    /**
     * Convert the measured brightness deficit/excess into an EV correction.
     * One request may cross several hardware EV indices; the requested index
     * is always clamped to the actual range reported by CameraX.
     */
    private fun calculateTargetEvIndex(mean: Double, currentIndex: Int): Int {
        if (!compensationSupported) return currentIndex
        val safeMean = mean.coerceAtLeast(1.0)
        val correctionStops = kotlin.math.ln(TARGET_LUMA / safeMean) / kotlin.math.ln(2.0)
        val correctionIndices = (correctionStops / compensationStepEv).roundToInt()
        return (currentIndex + correctionIndices).coerceIn(
            compensationRange.lower,
            compensationRange.upper
        )
    }

    private fun applyAutomaticAntibandingHint() {
        if (!autoAntibandingSupported) return
        val control = camera2Control ?: return
        val options = CaptureRequestOptions.Builder()
            .setCaptureRequestOption(
                CaptureRequest.CONTROL_AE_ANTIBANDING_MODE,
                CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO
            )
            .build()
        val future = runCatching { control.setCaptureRequestOptions(options) }.getOrElse {
            lastControlError = "antibanding request: ${it.javaClass.simpleName}: ${it.message}"
            diagnostic("EXPOSURE_ANTIBANDING_REQUEST_FAILED error=$lastControlError")
            return
        }
        interopOptionsApplied = true
        future.addListener({
            runCatching { future.get() }
                .onSuccess { diagnostic("EXPOSURE_ANTIBANDING_APPLIED mode=AUTO") }
                .onFailure {
                    lastControlError = "antibanding result: ${it.javaClass.simpleName}: ${it.message}"
                    diagnostic("EXPOSURE_ANTIBANDING_APPLY_FAILED error=$lastControlError")
                }
        }, callbackExecutor)
    }

    private fun setAeLock(enabled: Boolean, now: Long) {
        val control = camera2Control ?: return
        if (!aeLockAvailable || requestPending.get()) return
        if (!requestPending.compareAndSet(false, true)) return
        lastAdjustmentAtElapsedMs = now
        val builder = CaptureRequestOptions.Builder()
            .setCaptureRequestOption(CaptureRequest.CONTROL_AE_LOCK, enabled)
        if (autoAntibandingSupported) {
            builder.setCaptureRequestOption(
                CaptureRequest.CONTROL_AE_ANTIBANDING_MODE,
                CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO
            )
        }
        val future = runCatching { control.setCaptureRequestOptions(builder.build()) }.getOrElse {
            requestPending.set(false)
            lastControlError = "AE lock request: ${it.javaClass.simpleName}: ${it.message}"
            diagnostic("EXPOSURE_AE_LOCK_REQUEST_FAILED enabled=$enabled error=$lastControlError")
            return
        }
        interopOptionsApplied = true
        future.addListener({
            try {
                future.get()
                aeLockActive = enabled
                diagnostic("EXPOSURE_AE_LOCK_APPLIED enabled=$enabled")
            } catch (error: Exception) {
                lastControlError = "AE lock result: ${error.javaClass.simpleName}: ${error.message}"
                diagnostic("EXPOSURE_AE_LOCK_APPLY_FAILED enabled=$enabled error=$lastControlError")
            } finally {
                requestPending.set(false)
            }
        }, callbackExecutor)
    }

    private fun requestEvIndex(targetIndex: Int, now: Long) {
        if (!requestPending.compareAndSet(false, true)) return
        lastAdjustmentAtElapsedMs = now
        val future = runCatching { camera.cameraControl.setExposureCompensationIndex(targetIndex) }
            .getOrElse {
                requestPending.set(false)
                lastControlError = "EV request: ${it.javaClass.simpleName}: ${it.message}"
                diagnostic("EXPOSURE_EV_REQUEST_FAILED targetIndex=$targetIndex error=$lastControlError")
                return
            }
        future.addListener({
            try {
                val applied = future.get()
                evAdjustmentCount++
                diagnostic(
                    "EXPOSURE_EV_APPLIED requestedIndex=$targetIndex appliedIndex=$applied " +
                        "ev=${"%.2f".format(java.util.Locale.US, applied * compensationStepEv)}"
                )
            } catch (error: Exception) {
                lastControlError = "EV result: ${error.javaClass.simpleName}: ${error.message}"
                diagnostic("EXPOSURE_EV_APPLY_FAILED targetIndex=$targetIndex error=$lastControlError")
            } finally {
                requestPending.set(false)
            }
        }, callbackExecutor)
    }

    private fun adjustManualExposure(mean: Double, now: Long) {
        if (!manualSensorSupported || requestPending.get()) return
        val timeRange = exposureTimeRange ?: return
        val isoRange = sensitivityRange ?: return
        val currentTime = (manualExposureTimeNs ?: latestExposureTimeNs)?.coerceIn(timeRange.lower, timeRange.upper)
            ?: return
        val currentIso = (manualIso ?: latestSensitivityIso)?.coerceIn(isoRange.lower, isoRange.upper)
            ?: return

        val targetRatio = (TARGET_LUMA / mean.coerceAtLeast(1.0)).coerceIn(0.5, 2.0)
        if (targetRatio in 0.90..1.10) return

        val frameLimit = maxFrameDurationNs ?: timeRange.upper
        val blurAwareLimit = min(timeRange.upper, min(frameLimit, MAX_MANUAL_EXPOSURE_NS))
        // Never shorten an already-long AE exposure merely to meet our blur guard.
        val effectiveMaxExposure = max(currentTime, blurAwareLimit).coerceAtMost(timeRange.upper)
        val desiredTime = (currentTime.toDouble() * targetRatio).toLong()
            .coerceIn(timeRange.lower, effectiveMaxExposure)
        val timeFactor = desiredTime.toDouble() / currentTime.toDouble().coerceAtLeast(1.0)
        val desiredIso = (currentIso.toDouble() * targetRatio / timeFactor)
            .roundToInt()
            .coerceIn(isoRange.lower, isoRange.upper)

        if (desiredTime == currentTime && desiredIso == currentIso) {
            diagnostic(
                "EXPOSURE_MANUAL_LIMIT reached exposureNs=$currentTime iso=$currentIso " +
                    "exposureRange=$timeRange isoRange=$isoRange"
            )
            return
        }

        applyManualRequest(desiredTime, desiredIso, now)
    }

    private fun applyManualRequest(exposureNs: Long, iso: Int, now: Long) {
        val control = camera2Control ?: return
        if (!requestPending.compareAndSet(false, true)) return
        lastAdjustmentAtElapsedMs = now
        val options = CaptureRequestOptions.Builder()
            .setCaptureRequestOption(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            .setCaptureRequestOption(CaptureRequest.SENSOR_EXPOSURE_TIME, exposureNs)
            .setCaptureRequestOption(CaptureRequest.SENSOR_SENSITIVITY, iso)
            .setCaptureRequestOption(
                CaptureRequest.SENSOR_FRAME_DURATION,
                max(exposureNs, (latestFrameDurationNs ?: exposureNs).coerceAtMost(maxFrameDurationNs ?: Long.MAX_VALUE))
            )
            .build()
        val future = runCatching { control.setCaptureRequestOptions(options) }
            .getOrElse {
                requestPending.set(false)
                lastControlError = "manual request: ${it.javaClass.simpleName}: ${it.message}"
                diagnostic("EXPOSURE_MANUAL_REQUEST_FAILED error=$lastControlError")
                return
            }
        future.addListener({
            try {
                future.get()
                manualModeActive = true
                aeLockActive = false
                manualExposureTimeNs = exposureNs
                manualIso = iso
                manualAdjustmentCount++
                diagnostic(
                    "EXPOSURE_MANUAL_APPLIED ae=OFF exposureNs=$exposureNs iso=$iso " +
                        "requestCount=$manualAdjustmentCount"
                )
            } catch (error: Exception) {
                lastControlError = "manual result: ${error.javaClass.simpleName}: ${error.message}"
                diagnostic("EXPOSURE_MANUAL_APPLY_FAILED error=$lastControlError")
            } finally {
                requestPending.set(false)
            }
        }, callbackExecutor)
    }

    fun summary(): String =
        "evSupported=$compensationSupported evRange=$compensationRange evStep=$compensationStepEv " +
            "evCurrentIndex=${exposureState.exposureCompensationIndex} evAdjustments=$evAdjustmentCount " +
            "manualSensorSupported=$manualSensorSupported manualMode=$manualModeActive aeLockAvailable=$aeLockAvailable aeLockActive=$aeLockActive " +
            "manualExposureNs=$manualExposureTimeNs manualIso=$manualIso manualAdjustments=$manualAdjustmentCount " +
            "lastLumaMean=$lastLumaMean lumaMin=$lastLumaMin lumaMax=$lastLumaMax " +
            "captureExposureNs=$latestExposureTimeNs captureIso=$latestSensitivityIso " +
            "aeState=${aeStateName(latestAeState)} frameDurationNs=$latestFrameDurationNs " +
            "lastControlError=$lastControlError"

    fun close() {
        if (!closed.compareAndSet(false, true)) return
        if (interopOptionsApplied || manualModeActive || aeLockActive) {
            runCatching { camera2Control?.clearCaptureRequestOptions() }
        }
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
        private const val LUMA_SAMPLE_INTERVAL_MS = 500L
        private const val ADJUSTMENT_INTERVAL_MS = 350L
        private const val REQUIRED_DARK_SAMPLES = 2
        private const val REQUIRED_BRIGHT_SAMPLES = 2
        private const val REQUIRED_STABLE_SAMPLES = 2
        private const val TARGET_LUMA = 96.0
        private const val TARGET_STABLE_TOLERANCE = 8.0
        private const val DARK_LUMA_THRESHOLD = TARGET_LUMA - TARGET_STABLE_TOLERANCE
        private const val BRIGHT_LUMA_THRESHOLD = TARGET_LUMA + TARGET_STABLE_TOLERANCE
        private const val MAX_MANUAL_EXPOSURE_NS = 33_333_333L // 1/30 s blur guard
    }
}
