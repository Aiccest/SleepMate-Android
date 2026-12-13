package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Test

class SharedExposureFeedbackCoreTest {

    private fun evaluate(
        core: SharedExposureFeedbackCore,
        mean: Double,
        nowMs: Long,
        currentEvIndex: Int
    ): SharedExposureFeedbackCore.Decision = core.evaluate(
        mean = mean,
        nowElapsedMs = nowMs,
        currentEvIndex = currentEvIndex,
        compensationSupported = true,
        compensationLower = -2,
        compensationUpper = 2,
        compensationStepEv = 1.0,
        aeLockAvailable = false,
        aeLockActive = false,
        manualModeActive = false,
        manualSensorSupported = true
    )

    @Test
    fun sustainedOverexposureAtLowerEvLimitHandsOffToManualExposure() {
        val core = SharedExposureFeedbackCore()

        assertEquals(
            SharedExposureFeedbackCore.Decision.None,
            evaluate(core, mean = 200.0, nowMs = 400L, currentEvIndex = -2)
        )
        assertEquals(
            SharedExposureFeedbackCore.Decision.AdjustManualExposure,
            evaluate(core, mean = 200.0, nowMs = 800L, currentEvIndex = -2)
        )
    }

    @Test
    fun sustainedUnderexposureAtUpperEvLimitHandsOffToManualExposure() {
        val core = SharedExposureFeedbackCore()

        assertEquals(
            SharedExposureFeedbackCore.Decision.None,
            evaluate(core, mean = 40.0, nowMs = 400L, currentEvIndex = 2)
        )
        assertEquals(
            SharedExposureFeedbackCore.Decision.AdjustManualExposure,
            evaluate(core, mean = 40.0, nowMs = 800L, currentEvIndex = 2)
        )
    }

    @Test
    fun brightHandoffUsesBrightSamplesRatherThanDarkSamples() {
        val core = SharedExposureFeedbackCore()

        assertEquals(
            SharedExposureFeedbackCore.Decision.None,
            evaluate(core, mean = 40.0, nowMs = 400L, currentEvIndex = 2)
        )
        assertEquals(
            SharedExposureFeedbackCore.Decision.None,
            evaluate(core, mean = 200.0, nowMs = 800L, currentEvIndex = -2)
        )
        assertEquals(
            SharedExposureFeedbackCore.Decision.AdjustManualExposure,
            evaluate(core, mean = 200.0, nowMs = 1_200L, currentEvIndex = -2)
        )
    }

    @Test
    fun manualHandoffDoesNotOccurBeforeEvCompensationReachesLimit() {
        val core = SharedExposureFeedbackCore()

        assertEquals(
            SharedExposureFeedbackCore.Decision.SetEvIndex(-1),
            evaluate(core, mean = 200.0, nowMs = 400L, currentEvIndex = 0)
        )
    }
}
