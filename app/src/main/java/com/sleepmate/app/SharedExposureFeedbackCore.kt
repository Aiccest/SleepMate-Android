package com.sleepmate.app

import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Camera-independent exposure feedback decisions shared by every camera adapter.
 *
 * Owns raw-luma sampling cadence, brightness hysteresis, AE-lock/EV/manual-mode
 * decisions, and numeric exposure target calculation. No Android camera APIs.
 */
internal class SharedExposureFeedbackCore {
    sealed class Decision {
        object None : Decision()
        data class SetAeLock(val enabled: Boolean) : Decision()
        data class SetEvIndex(val targetIndex: Int) : Decision()
        object AdjustManualExposure : Decision()
    }

    data class ManualExposureTarget(val exposureTimeNs: Long, val iso: Int)

    private var lastLumaAtElapsedMs = 0L
    private var lastAdjustmentAtElapsedMs = 0L
    private var lowBrightnessSamples = 0
    private var highBrightnessSamples = 0
    private var stableBrightnessSamples = 0
    private var aeLockActiveState = false
    private var manualModeActiveState = false
    private var hardwareRequestPendingState = false
    private var expectedAeLockFeedback: Boolean? = null
    private var expectedManualFeedback: Boolean? = null
    // Keep the last confirmed mode as a guard after the first matching result.
    // In-flight frames from the previous repeating request can still arrive later.
    private var confirmedAeLockFeedback: Boolean? = null
    private var confirmedManualFeedback: Boolean? = null

    @get:Synchronized
    val isHardwareRequestPending: Boolean get() = hardwareRequestPendingState

    @Synchronized
    fun tryBeginHardwareRequest(): Boolean {
        if (hardwareRequestPendingState) return false
        hardwareRequestPendingState = true
        return true
    }

    @Synchronized
    fun finishHardwareRequest() {
        hardwareRequestPendingState = false
    }

    @get:Synchronized
    val aeLockActive: Boolean get() = aeLockActiveState

    @get:Synchronized
    val manualModeActive: Boolean get() = manualModeActiveState

    /** Ignore stale mode feedback until the camera reports the newly requested mode. */
    @Synchronized
    fun expectAeLockFeedback(enabled: Boolean) {
        expectedAeLockFeedback = enabled
        expectedManualFeedback = null
    }

    @Synchronized
    fun expectManualExposureFeedback() {
        expectedAeLockFeedback = null
        expectedManualFeedback = true
    }

    @Synchronized
    fun cancelExpectedCaptureFeedback() {
        expectedAeLockFeedback = null
        expectedManualFeedback = null
    }

    /** Request completion updates the provisional state; matching CaptureResult confirms it. */
    @Synchronized
    fun onAeLockRequestApplied(enabled: Boolean) {
        aeLockActiveState = enabled
    }

    @Synchronized
    fun onManualExposureRequestApplied() {
        manualModeActiveState = true
        aeLockActiveState = false
    }

    /** Reject exposure baselines from stale AE frames during/after manual-mode handoff. */
    @Synchronized
    fun shouldAcceptExposureMetadata(manualExposureEnabled: Boolean?): Boolean =
        if (expectedManualFeedback == true || manualModeActiveState) {
            manualExposureEnabled == true
        } else {
            true
        }

    /** Synchronize the state machine with the camera's actual reported capture state. */
    @Synchronized
    fun onCaptureFeedback(aeLockEnabled: Boolean?, manualExposureEnabled: Boolean?) {
        val expectedAe = expectedAeLockFeedback
        val expectedManual = expectedManualFeedback
        val guardedAe = expectedAe ?: confirmedAeLockFeedback
        val guardedManual = expectedManual ?: confirmedManualFeedback
        // Missing metadata is not contradictory feedback. Keep waiting for the
        // field that confirms the requested mode, while still accepting any
        // independently available, non-conflicting state. The last confirmed
        // value remains a guard after confirmation so late frames cannot revert it.
        val aeConflicts = guardedAe != null && aeLockEnabled != null && aeLockEnabled != guardedAe
        val manualConflicts = guardedManual != null && manualExposureEnabled != null &&
            manualExposureEnabled != guardedManual
        val aeConfirmed = expectedAe != null && aeLockEnabled == expectedAe
        val manualConfirmed = expectedManual != null && manualExposureEnabled == expectedManual
        if (aeConfirmed) {
            confirmedAeLockFeedback = expectedAe
            expectedAeLockFeedback = null
        }
        if (manualConfirmed) {
            confirmedManualFeedback = expectedManual
            // Manual sensor mode necessarily disables AE lock.
            confirmedAeLockFeedback = false
            expectedManualFeedback = null
            expectedAeLockFeedback = null
        }

        // Filter each field independently: a stale mode value must not suppress
        // unrelated, valid feedback from the same capture result.
        if (aeLockEnabled != null && !aeConflicts) aeLockActiveState = aeLockEnabled
        if (manualExposureEnabled != null && !manualConflicts) {
            manualModeActiveState = manualExposureEnabled
            if (manualExposureEnabled) aeLockActiveState = false
        }
    }

    @Synchronized
    fun shouldSample(nowElapsedMs: Long): Boolean =
        nowElapsedMs - lastLumaAtElapsedMs >= LUMA_SAMPLE_INTERVAL_MS

    @Synchronized
    fun recordLumaSample(nowElapsedMs: Long) {
        lastLumaAtElapsedMs = nowElapsedMs
    }

    /** Call only after a hardware request has been accepted for dispatch. */
    @Synchronized
    fun markAdjustmentRequested(nowElapsedMs: Long) {
        lastAdjustmentAtElapsedMs = nowElapsedMs
    }

    @Synchronized
    fun evaluate(
        mean: Double,
        nowElapsedMs: Long,
        currentEvIndex: Int,
        compensationSupported: Boolean,
        compensationLower: Int,
        compensationUpper: Int,
        compensationStepEv: Double,
        aeLockAvailable: Boolean,
        aeLockActive: Boolean,
        manualModeActive: Boolean,
        manualSensorSupported: Boolean
    ): Decision {
        if (nowElapsedMs - lastAdjustmentAtElapsedMs < ADJUSTMENT_INTERVAL_MS) return Decision.None

        if (mean in DARK_LUMA_THRESHOLD..BRIGHT_LUMA_THRESHOLD) {
            lowBrightnessSamples = 0
            highBrightnessSamples = 0
            stableBrightnessSamples++
            return if (stableBrightnessSamples >= REQUIRED_STABLE_SAMPLES &&
                aeLockAvailable && !aeLockActive && !manualModeActive
            ) Decision.SetAeLock(true) else Decision.None
        }

        stableBrightnessSamples = 0
        if (aeLockActive) return Decision.SetAeLock(false)

        if (mean < DARK_LUMA_THRESHOLD) {
            lowBrightnessSamples++
            highBrightnessSamples = 0
        } else if (mean > BRIGHT_LUMA_THRESHOLD) {
            highBrightnessSamples++
            lowBrightnessSamples = 0
        } else {
            lowBrightnessSamples = 0
            highBrightnessSamples = 0
            return Decision.None
        }

        if (manualModeActive) {
            return if (lowBrightnessSamples >= REQUIRED_DARK_SAMPLES ||
                highBrightnessSamples >= REQUIRED_BRIGHT_SAMPLES
            ) Decision.AdjustManualExposure else Decision.None
        }

        if (compensationSupported) {
            val safeMean = mean.coerceAtLeast(1.0)
            val correctionStops = ln(TARGET_LUMA / safeMean) / ln(2.0)
            val correctionIndices = (correctionStops / compensationStepEv).roundToInt()
            val target = (currentEvIndex + correctionIndices).coerceIn(
                compensationLower,
                compensationUpper
            )
            if (target != currentEvIndex) return Decision.SetEvIndex(target)
        }

        // Hand off only after the EV range is exhausted in the direction
        // required by the current brightness condition. Dark and bright scenes
        // must use their own consecutive-sample counters; otherwise overexposure
        // can never reach manual control after EV hits its lower bound.
        val evAtLimit = !compensationSupported ||
            (mean < DARK_LUMA_THRESHOLD && currentEvIndex >= compensationUpper) ||
            (mean > BRIGHT_LUMA_THRESHOLD && currentEvIndex <= compensationLower)
        val handoffSamplesReady = when {
            mean < DARK_LUMA_THRESHOLD -> lowBrightnessSamples >= REQUIRED_DARK_SAMPLES
            mean > BRIGHT_LUMA_THRESHOLD -> highBrightnessSamples >= REQUIRED_BRIGHT_SAMPLES
            else -> false
        }
        return if (evAtLimit && handoffSamplesReady && manualSensorSupported) {
            Decision.AdjustManualExposure
        } else {
            Decision.None
        }
    }

    /** Calculates bounded exposure-time/ISO targets without accessing camera hardware. */
    fun calculateManualExposureTarget(
        mean: Double,
        currentExposureNs: Long,
        currentIso: Int,
        exposureLowerNs: Long,
        exposureUpperNs: Long,
        isoLower: Int,
        isoUpper: Int,
        maxFrameDurationNs: Long?
    ): ManualExposureTarget? {
        val targetRatio = (TARGET_LUMA / mean.coerceAtLeast(1.0)).coerceIn(0.5, 2.0)
        if (targetRatio in 0.90..1.10) return null

        val frameLimit = maxFrameDurationNs ?: exposureUpperNs
        val blurAwareLimit = min(exposureUpperNs, min(frameLimit, MAX_MANUAL_EXPOSURE_NS))
        // Never shorten an already-long AE exposure merely to meet the blur guard.
        val effectiveMaxExposure = max(currentExposureNs, blurAwareLimit).coerceAtMost(exposureUpperNs)
        val desiredTime = (currentExposureNs.toDouble() * targetRatio).toLong()
            .coerceIn(exposureLowerNs, effectiveMaxExposure)
        val timeFactor = desiredTime.toDouble() / currentExposureNs.toDouble().coerceAtLeast(1.0)
        val desiredIso = (currentIso.toDouble() * targetRatio / timeFactor)
            .roundToInt()
            .coerceIn(isoLower, isoUpper)
        return ManualExposureTarget(desiredTime, desiredIso)
    }

    companion object {
        private const val LUMA_SAMPLE_INTERVAL_MS = 500L
        private const val ADJUSTMENT_INTERVAL_MS = 350L
        private const val REQUIRED_DARK_SAMPLES = 2
        private const val REQUIRED_BRIGHT_SAMPLES = 2
        private const val REQUIRED_STABLE_SAMPLES = 2
        internal const val DARK_LUMA_THRESHOLD = 88.0
        private const val BRIGHT_LUMA_THRESHOLD = 138.0
        private const val TARGET_LUMA = 96.0
        private const val MAX_MANUAL_EXPOSURE_NS = 33_333_333L // 1/30 s blur guard
    }
}
