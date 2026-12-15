package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AwakeConfirmationPolicyTest {
    @Test
    fun relaxedAwakeRuleAcceptsModerateOpenEvidenceWithSomeUnknownFrames() {
        assertTrue(
            AwakeConfirmationPolicy.isAwakeConfirmed(
                bothEyesOpenFrames = 2,
                reliableEyeFrames = 5,
                unknownEyeFrames = 7,
                observationDurationMs = 1_000L
            )
        )
    }

    @Test
    fun awakeRuleStillRequiresMinimumReliableEvidenceAndObservationTime() {
        assertFalse(
            AwakeConfirmationPolicy.isAwakeConfirmed(
                bothEyesOpenFrames = 2,
                reliableEyeFrames = 4,
                unknownEyeFrames = 0,
                observationDurationMs = 1_000L
            )
        )
        assertFalse(
            AwakeConfirmationPolicy.isAwakeConfirmed(
                bothEyesOpenFrames = 2,
                reliableEyeFrames = 5,
                unknownEyeFrames = 0,
                observationDurationMs = 999L
            )
        )
    }

    @Test
    fun awakeRuleRejectsInsufficientOpenEvidenceOrExcessiveUnknownFrames() {
        assertFalse(
            AwakeConfirmationPolicy.isAwakeConfirmed(
                bothEyesOpenFrames = 1,
                reliableEyeFrames = 5,
                unknownEyeFrames = 0,
                observationDurationMs = 1_000L
            )
        )
        assertFalse(
            AwakeConfirmationPolicy.isAwakeConfirmed(
                bothEyesOpenFrames = 2,
                reliableEyeFrames = 5,
                unknownEyeFrames = 8,
                observationDurationMs = 1_000L
            )
        )
    }
}
