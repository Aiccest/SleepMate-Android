package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MotionSampleContinuityPolicyTest {
    @Test
    fun doesNotResetWhenSamplesRemainWithinStaleTimeout() {
        assertFalse(
            shouldResetStillnessForStaleSample(
                previousSampleAtElapsedMs = 10_000L,
                currentSampleAtElapsedMs = 15_000L,
                staleTimeoutMs = 5_000L
            )
        )
    }

    @Test
    fun resetsWhenSampleGapExceedsStaleTimeout() {
        assertTrue(
            shouldResetStillnessForStaleSample(
                previousSampleAtElapsedMs = 10_000L,
                currentSampleAtElapsedMs = 15_001L,
                staleTimeoutMs = 5_000L
            )
        )
    }

    @Test
    fun doesNotTreatMissingPreviousSampleAsAnInterruptedInterval() {
        assertFalse(
            shouldResetStillnessForStaleSample(
                previousSampleAtElapsedMs = 0L,
                currentSampleAtElapsedMs = 15_001L,
                staleTimeoutMs = 5_000L
            )
        )
    }
}
