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

    @Test
    fun lumaSamplingUsesTheSharedHalfSecondCadence() {
        val core = SharedExposureFeedbackCore()

        org.junit.Assert.assertFalse(core.shouldSample(499L))
        org.junit.Assert.assertTrue(core.shouldSample(500L))
        core.recordLumaSample(500L)
        org.junit.Assert.assertFalse(core.shouldSample(999L))
        org.junit.Assert.assertTrue(core.shouldSample(1_000L))
    }

    @Test
    fun hardwareRequestsRemainSingleFlightUntilCompletion() {
        val core = SharedExposureFeedbackCore()

        org.junit.Assert.assertTrue(core.tryBeginHardwareRequest())
        org.junit.Assert.assertFalse(core.tryBeginHardwareRequest())
        core.finishHardwareRequest()
        org.junit.Assert.assertFalse(core.isHardwareRequestPending)
        org.junit.Assert.assertTrue(core.tryBeginHardwareRequest())
    }

    @Test
    fun captureFeedbackMustMatchTheExpectedModeBeforeUpdatingState() {
        val core = SharedExposureFeedbackCore()

        core.expectAeLockFeedback(true)
        core.onCaptureFeedback(aeLockEnabled = false, manualExposureEnabled = false)
        org.junit.Assert.assertEquals(false, core.aeLockActive)
        org.junit.Assert.assertEquals(false, core.manualModeActive)

        core.onCaptureFeedback(aeLockEnabled = true, manualExposureEnabled = false)
        org.junit.Assert.assertEquals(true, core.aeLockActive)

        core.expectManualExposureFeedback()
        core.onCaptureFeedback(aeLockEnabled = true, manualExposureEnabled = false)
        org.junit.Assert.assertEquals(false, core.manualModeActive)
        core.onCaptureFeedback(aeLockEnabled = false, manualExposureEnabled = true)
        org.junit.Assert.assertEquals(true, core.manualModeActive)
        org.junit.Assert.assertEquals(false, core.aeLockActive)
    }

    @Test
    fun confirmedModeRejectsLateFramesFromThePreviousModeUntilNextRequest() {
        val core = SharedExposureFeedbackCore()

        core.expectAeLockFeedback(true)
        core.onCaptureFeedback(aeLockEnabled = true, manualExposureEnabled = false)
        assertEquals(true, core.aeLockActive)

        // A delayed result from before the lock was enabled cannot undo confirmation.
        core.onCaptureFeedback(aeLockEnabled = false, manualExposureEnabled = false)
        assertEquals(true, core.aeLockActive)

        // A new explicit request changes the guard, allowing the intended transition.
        core.expectAeLockFeedback(false)
        core.onCaptureFeedback(aeLockEnabled = true, manualExposureEnabled = false)
        assertEquals(true, core.aeLockActive)
        core.onCaptureFeedback(aeLockEnabled = false, manualExposureEnabled = false)
        assertEquals(false, core.aeLockActive)
        core.onCaptureFeedback(aeLockEnabled = true, manualExposureEnabled = false)
        assertEquals(false, core.aeLockActive)
    }

    @Test
    fun confirmedManualModeRejectsLateAeFramesAndTheirExposureBaseline() {
        val core = SharedExposureFeedbackCore()

        core.expectManualExposureFeedback()
        core.onCaptureFeedback(aeLockEnabled = false, manualExposureEnabled = true)
        assertEquals(true, core.manualModeActive)
        assertEquals(false, core.shouldAcceptExposureMetadata(false))

        // Even after the expectation is consumed, an old AE frame cannot revert mode.
        core.onCaptureFeedback(aeLockEnabled = true, manualExposureEnabled = false)
        assertEquals(true, core.manualModeActive)
        assertEquals(false, core.aeLockActive)
        assertEquals(false, core.shouldAcceptExposureMetadata(false))
    }

    @Test
    fun staleAeExposureMetadataIsRejectedWhileManualModeIsExpectedOrActive() {
        val core = SharedExposureFeedbackCore()

        // Auto-exposure frames may still complete after the manual request is sent.
        core.expectManualExposureFeedback()
        org.junit.Assert.assertFalse(core.shouldAcceptExposureMetadata(false))
        org.junit.Assert.assertFalse(core.shouldAcceptExposureMetadata(null))
        org.junit.Assert.assertTrue(core.shouldAcceptExposureMetadata(true))

        // Once a matching result confirms manual mode, stale AE frames remain rejected.
        core.onCaptureFeedback(aeLockEnabled = false, manualExposureEnabled = true)
        org.junit.Assert.assertTrue(core.manualModeActive)
        org.junit.Assert.assertFalse(core.shouldAcceptExposureMetadata(false))
        org.junit.Assert.assertTrue(core.shouldAcceptExposureMetadata(true))
    }

    @Test
    fun missingCaptureMetadataDoesNotBlockIndependentFeedbackOrClearExpectation() {
        val core = SharedExposureFeedbackCore()

        core.expectManualExposureFeedback()
        core.onCaptureFeedback(aeLockEnabled = false, manualExposureEnabled = null)
        assertEquals(false, core.aeLockActive)
        assertEquals(false, core.manualModeActive)

        core.onCaptureFeedback(aeLockEnabled = false, manualExposureEnabled = true)
        assertEquals(true, core.manualModeActive)
        assertEquals(false, core.aeLockActive)

        val secondCore = SharedExposureFeedbackCore()
        secondCore.expectManualExposureFeedback()
        secondCore.onCaptureFeedback(aeLockEnabled = true, manualExposureEnabled = false)
        // The stale manual-mode value is ignored, but independent AE feedback
        // remains useful and must not be discarded with it.
        assertEquals(true, secondCore.aeLockActive)
        assertEquals(false, secondCore.manualModeActive)
    }

    @Test
    fun conflictingCaptureMetadataDoesNotOverwriteExpectedMode() {
        val core = SharedExposureFeedbackCore()

        core.expectAeLockFeedback(true)
        core.onCaptureFeedback(aeLockEnabled = false, manualExposureEnabled = false)
        assertEquals(false, core.aeLockActive)
        core.onCaptureFeedback(aeLockEnabled = true, manualExposureEnabled = false)
        assertEquals(true, core.aeLockActive)
    }

    @Test
    fun manualExposureTargetRespectsFrameAndCameraLimitsWithoutShorteningExistingLongExposure() {
        val core = SharedExposureFeedbackCore()

        val target = core.calculateManualExposureTarget(
            mean = 40.0,
            currentExposureNs = 40_000_000L,
            currentIso = 200,
            exposureLowerNs = 5_000_000L,
            exposureUpperNs = 50_000_000L,
            isoLower = 100,
            isoUpper = 800,
            maxFrameDurationNs = 20_000_000L
        )

        assertEquals(
            SharedExposureFeedbackCore.ManualExposureTarget(40_000_000L, 400),
            target
        )
    }

    @Test
    fun diagnosticLogClassesRemainChronologicalWithinTheSameSecond() {
        val criticalLater = "2026-12-13 19:00:00.900  critical" to true
        val verboseEarlier = "2026-12-13 19:00:00.100  verbose" to false

        val sorted = SleepMateLog.sortDiagnosticLogEntries(
            listOf(criticalLater, verboseEarlier)
        )

        assertEquals(
            listOf(verboseEarlier.first, criticalLater.first),
            sorted.map { it.first }
        )
    }

    @Test
    fun diagnosticLogSortingKeepsLegacyTimestampsAndSharedCapacity() {
        val legacy = "2026-12-13 19:00:00  legacy" to false
        val modern = "2026-12-13 19:00:00.100  modern" to true
        val sorted = SleepMateLog.sortDiagnosticLogEntries(listOf(modern, legacy))

        assertEquals(listOf(legacy.first, modern.first), sorted.map { it.first })

        val entries = (0 until 301).map { index ->
            ("2026-12-13 19:00:00." + index.toString().padStart(3, '0') + "  " + index) to (index % 2 == 0)
        }
        val retained = SleepMateLog.sortDiagnosticLogEntries(entries)
        assertEquals(300, retained.size)
        assertEquals(entries.last().first, retained.last().first)
    }

    @Test
    fun detectionIntervalNormalizationDoesNotOverflowForExtremeStoredValues() {
        assertEquals(5, DetectionIntervalPreferences.normalizeMinutes(Int.MIN_VALUE))
        assertEquals(30, DetectionIntervalPreferences.normalizeMinutes(Int.MAX_VALUE))
        assertEquals(15, DetectionIntervalPreferences.normalizeMinutes(16))
    }

    @Test(expected = IllegalArgumentException::class)
    fun grayFrameRejectsDimensionsWhoseIntProductWouldOverflow() {
        GrayFrame(frameId = 1L, width = 65_536, height = 65_536, pixels = ByteArray(0))
    }

}
