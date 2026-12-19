package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ForegroundRecoveryPolicyTest {
    @Test
    fun oldNonTargetHistoryWaitsForFreshForegroundEvidence() {
        assertTrue(
            shouldDeferRecoveredNonTargetForeground(
                isServiceRecovery = true,
                selectedAppResumed = false,
                latestResumedEventTimestamp = 8_999L,
                recoveryStartedAtWallTimeMs = 10_000L
            )
        )
    }

    @Test
    fun immediatelyPrecedingNonTargetResumeIsAcceptedAsCurrentEvidence() {
        assertFalse(
            shouldDeferRecoveredNonTargetForeground(
                isServiceRecovery = true,
                selectedAppResumed = false,
                latestResumedEventTimestamp = 9_933L,
                recoveryStartedAtWallTimeMs = 10_000L
            )
        )
    }

    @Test
    fun preRecoveryResumeAtGraceBoundaryIsAccepted() {
        assertFalse(
            shouldDeferRecoveredNonTargetForeground(
                isServiceRecovery = true,
                selectedAppResumed = false,
                latestResumedEventTimestamp =
                    10_000L - RECOVERED_FOREGROUND_PRE_RECOVERY_GRACE_MS,
                recoveryStartedAtWallTimeMs = 10_000L
            )
        )
    }

    @Test
    fun preRecoveryResumeOlderThanGraceBoundaryIsDeferred() {
        assertTrue(
            shouldDeferRecoveredNonTargetForeground(
                isServiceRecovery = true,
                selectedAppResumed = false,
                latestResumedEventTimestamp =
                    10_000L - RECOVERED_FOREGROUND_PRE_RECOVERY_GRACE_MS - 1L,
                recoveryStartedAtWallTimeMs = 10_000L
            )
        )
    }

    @Test
    fun selectedAppCanBeRecoveredFromHistoryWhenAlreadyResumed() {
        assertFalse(
            shouldDeferRecoveredNonTargetForeground(
                isServiceRecovery = true,
                selectedAppResumed = true,
                latestResumedEventTimestamp = 8_000L,
                recoveryStartedAtWallTimeMs = 10_000L
            )
        )
    }

    @Test
    fun nonTargetResumeAtOrAfterRecoveryStartIsFreshEvidence() {
        assertFalse(
            shouldDeferRecoveredNonTargetForeground(
                isServiceRecovery = true,
                selectedAppResumed = false,
                latestResumedEventTimestamp = 10_000L,
                recoveryStartedAtWallTimeMs = 10_000L
            )
        )
    }

    @Test
    fun eventAfterOldServiceCreationButBeforeThisRecoveryIsNotFresh() {
        // A bind-created service may exist long before formal protection starts.
        // Events from that interval must not count as post-recovery evidence.
        assertTrue(
            shouldDeferRecoveredNonTargetForeground(
                isServiceRecovery = true,
                selectedAppResumed = false,
                latestResumedEventTimestamp = 30_000L,
                recoveryStartedAtWallTimeMs = 50_000L
            )
        )
    }

    @Test
    fun delayedOldResumeDoesNotReleaseUnresolvedRecoveryWait() {
        assertFalse(isForegroundResumeEventFresh(9_999L, 10_000L))
    }

    @Test
    fun resumeAtWaitBoundaryIsFresh() {
        assertTrue(isForegroundResumeEventFresh(10_000L, 10_000L))
    }

    @Test
    fun resumeAfterWaitIsFresh() {
        assertTrue(isForegroundResumeEventFresh(10_001L, 10_000L))
    }

    @Test
    fun missingWaitTimestampNeverTreatsAnEventAsFresh() {
        assertFalse(isForegroundResumeEventFresh(10_001L, 0L))
    }

    @Test
    fun transientResumeThatIsAlreadyPausedDoesNotResolveRecoveryWait() {
        assertFalse(shouldResolveForegroundRecoveryWait(true, false))
    }

    @Test
    fun freshResumeWithAnActiveActivityResolvesRecoveryWait() {
        assertTrue(shouldResolveForegroundRecoveryWait(true, true))
    }

    @Test
    fun noFreshResumeDoesNotResolveRecoveryWaitEvenIfOldActivityRemains() {
        assertFalse(shouldResolveForegroundRecoveryWait(false, true))
    }

    @Test
    fun ordinaryServiceStartDoesNotUseRecoveryDeferral() {
        assertFalse(
            shouldDeferRecoveredNonTargetForeground(
                isServiceRecovery = false,
                selectedAppResumed = false,
                latestResumedEventTimestamp = 8_000L,
                recoveryStartedAtWallTimeMs = 10_000L
            )
        )
    }
}
