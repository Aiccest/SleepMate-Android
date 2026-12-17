package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MotionSampleContinuityPolicyTest {

    @Test
    fun acceptsOnlyRecentSamplesProducedAfterCurrentRegistration() {
        assertTrue(
            isFreshMotionSensorSample(
                sampleAtElapsedMs = 12_000L,
                nowElapsedMs = 13_000L,
                registrationAtElapsedMs = 10_000L,
                staleTimeoutMs = 5_000L
            )
        )
        assertFalse(
            isFreshMotionSensorSample(
                sampleAtElapsedMs = 9_999L,
                nowElapsedMs = 13_000L,
                registrationAtElapsedMs = 10_000L,
                staleTimeoutMs = 5_000L
            )
        )
        assertFalse(
            isFreshMotionSensorSample(
                sampleAtElapsedMs = 7_000L,
                nowElapsedMs = 13_000L,
                registrationAtElapsedMs = 1_000L,
                staleTimeoutMs = 5_000L
            )
        )
        assertFalse(
            isFreshMotionSensorSample(
                sampleAtElapsedMs = 14_000L,
                nowElapsedMs = 13_000L,
                registrationAtElapsedMs = 10_000L,
                staleTimeoutMs = 5_000L
            )
        )
    }

    @Test
    fun freshInOrderInvalidSampleBreaksStillnessContinuity() {
        assertTrue(
            shouldResetStillnessForInvalidSample(
                sampleAtElapsedMs = 12_000L,
                nowElapsedMs = 12_100L,
                registrationAtElapsedMs = 10_000L,
                previousSampleAtElapsedMs = 11_700L,
                staleTimeoutMs = 5_000L
            )
        )
        assertFalse(
            shouldResetStillnessForInvalidSample(
                sampleAtElapsedMs = 11_600L,
                nowElapsedMs = 12_100L,
                registrationAtElapsedMs = 10_000L,
                previousSampleAtElapsedMs = 11_700L,
                staleTimeoutMs = 5_000L
            )
        )
        assertFalse(
            shouldResetStillnessForInvalidSample(
                sampleAtElapsedMs = 7_000L,
                nowElapsedMs = 12_100L,
                registrationAtElapsedMs = 10_000L,
                previousSampleAtElapsedMs = 0L,
                staleTimeoutMs = 5_000L
            )
        )
    }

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
