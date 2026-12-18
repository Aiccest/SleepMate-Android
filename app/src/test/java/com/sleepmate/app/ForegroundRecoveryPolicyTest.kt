package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ForegroundRecoveryPolicyTest {
    @Test
    fun staleNonTargetHistoryWaitsForFreshForegroundEvidence() {
        assertTrue(
            shouldDeferRecoveredNonTargetForeground(
                isServiceRecovery = true,
                selectedAppResumed = false,
                latestResumedEventTimestamp = 10_000L,
                serviceCreatedAtWallTimeMs = 10_001L
            )
        )
    }

    @Test
    fun selectedAppCanBeRecoveredFromHistoryWhenAlreadyResumed() {
        assertFalse(
            shouldDeferRecoveredNonTargetForeground(
                isServiceRecovery = true,
                selectedAppResumed = true,
                latestResumedEventTimestamp = 10_000L,
                serviceCreatedAtWallTimeMs = 10_001L
            )
        )
    }

    @Test
    fun nonTargetResumeAtOrAfterServiceCreationIsFreshEvidence() {
        assertFalse(
            shouldDeferRecoveredNonTargetForeground(
                isServiceRecovery = true,
                selectedAppResumed = false,
                latestResumedEventTimestamp = 10_001L,
                serviceCreatedAtWallTimeMs = 10_001L
            )
        )
    }

    @Test
    fun ordinaryServiceStartDoesNotUseRecoveryDeferral() {
        assertFalse(
            shouldDeferRecoveredNonTargetForeground(
                isServiceRecovery = false,
                selectedAppResumed = false,
                latestResumedEventTimestamp = 10_000L,
                serviceCreatedAtWallTimeMs = 10_001L
            )
        )
    }
}
