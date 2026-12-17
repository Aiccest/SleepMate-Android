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
    @Test
    fun failedUnregisterCannotMasqueradeAsAValidSensorRegistration() {
        assertFalse(isMotionSensorRegistrationUsable(false, 0L))
        assertFalse(isMotionSensorRegistrationUsable(true, 0L))
        assertFalse(isMotionSensorRegistrationUsable(false, 10_000L))
        assertTrue(isMotionSensorRegistrationUsable(true, 10_000L))
    }

}
