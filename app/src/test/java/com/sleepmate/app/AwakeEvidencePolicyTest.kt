package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Test

class AwakeEvidencePolicyTest {

    @Test
    fun originalThresholdRuleHasPriorityOverFallback() {
        assertEquals(
            "original_thresholds",
            evaluateAwakeConfirmationReason(
                hasMinimumEvidence = true,
                awakeRatio = 0.40f,
                unknownRatio = 0.20f,
                openFrames = 4,
                unknownFrames = 2,
                minimumAwakeRatio = 0.30f,
                maximumUnknownRatio = 0.50f
            )
        )
    }

    @Test
    fun openVersusUnknownComparisonIsOnlyUsedAsFallback() {
        assertEquals(
            "open_frames_gte_unknown_frames",
            evaluateAwakeConfirmationReason(
                hasMinimumEvidence = true,
                awakeRatio = 0.25f,
                unknownRatio = 0.20f,
                openFrames = 2,
                unknownFrames = 1,
                minimumAwakeRatio = 0.30f,
                maximumUnknownRatio = 0.50f
            )
        )
    }

    @Test
    fun fallbackDoesNotConfirmWhenUnknownEvidenceDominates() {
        assertEquals(
            null,
            evaluateAwakeConfirmationReason(
                hasMinimumEvidence = true,
                // These ratios use different denominators: 6/10 OPEN = 0.60,
                // while 12/(10+12) UNKNOWN ~= 0.55. The old ratio comparison
                // passed even though UNKNOWN frames outnumber OPEN frames.
                awakeRatio = 0.60f,
                unknownRatio = 0.55f,
                openFrames = 6,
                unknownFrames = 12,
                minimumAwakeRatio = 0.30f,
                maximumUnknownRatio = 0.50f
            )
        )
    }

    @Test
    fun fallbackCannotConfirmAwakeWhenThereAreNoOpenOrUnknownFrames() {
        assertEquals(
            null,
            evaluateAwakeConfirmationReason(
                hasMinimumEvidence = true,
                awakeRatio = 0f,
                unknownRatio = 0f,
                openFrames = 0,
                unknownFrames = 0,
                minimumAwakeRatio = 0.30f,
                maximumUnknownRatio = 0.50f
            )
        )
    }

    @Test
    fun neitherRuleCanConfirmBeforeMinimumEvidenceIsAvailable() {
        assertEquals(
            null,
            evaluateAwakeConfirmationReason(
                hasMinimumEvidence = false,
                awakeRatio = 1f,
                unknownRatio = 0f,
                openFrames = 0,
                unknownFrames = 0,
                minimumAwakeRatio = 0.30f,
                maximumUnknownRatio = 0.50f
            )
        )
    }

    @Test
    fun sleepCandidateRequiresRepeatedBilateralClosedEvidence() {
        assertEquals(
            "reliable_bilateral_closed_eye_evidence",
            evaluateSleepCandidateReason(
                reliableEyeFrames = 5,
                closedEyeFrames = 4,
                observationDurationMs = 1000L,
                unknownRatio = 0.20f,
                minimumReliableFrames = 5,
                minimumObservationDurationMs = 1000L,
                minimumClosedRatio = 0.80f,
                maximumUnknownRatio = 0.50f
            )
        )
    }

    @Test
    fun sleepCandidateRejectsInsufficientClosedRatio() {
        assertEquals(
            null,
            evaluateSleepCandidateReason(
                reliableEyeFrames = 5,
                closedEyeFrames = 3,
                observationDurationMs = 1200L,
                unknownRatio = 0.10f,
                minimumReliableFrames = 5,
                minimumObservationDurationMs = 1000L,
                minimumClosedRatio = 0.80f,
                maximumUnknownRatio = 0.50f
            )
        )
    }

    @Test
    fun sleepCandidateNeverTreatsUnknownAsClosed() {
        assertEquals(
            null,
            evaluateSleepCandidateReason(
                reliableEyeFrames = 5,
                closedEyeFrames = 5,
                observationDurationMs = 1200L,
                unknownRatio = 0.60f,
                minimumReliableFrames = 5,
                minimumObservationDurationMs = 1000L,
                minimumClosedRatio = 0.80f,
                maximumUnknownRatio = 0.50f
            )
        )
    }

    @Test
    fun sleepCandidateRequiresMinimumReliableFramesAndDuration() {
        assertEquals(
            null,
            evaluateSleepCandidateReason(
                reliableEyeFrames = 4,
                closedEyeFrames = 4,
                observationDurationMs = 999L,
                unknownRatio = 0f,
                minimumReliableFrames = 5,
                minimumObservationDurationMs = 1000L,
                minimumClosedRatio = 0.80f,
                maximumUnknownRatio = 0.50f
            )
        )
    }

    @Test
    fun strongSleepEvidenceTakesPriorityOverAwakeFallback() {
        assertEquals(
            "reliable_bilateral_closed_eye_evidence",
            resolveEyeEvidenceDecisionReason(
                awakeConfirmationReason = "open_frames_gte_unknown_frames",
                sleepCandidateReason = "reliable_bilateral_closed_eye_evidence"
            )
        )
    }

    @Test
    fun primaryAwakeRuleCannotBeOverriddenBySleepCandidate() {
        assertEquals(
            "original_thresholds",
            resolveEyeEvidenceDecisionReason(
                awakeConfirmationReason = "original_thresholds",
                sleepCandidateReason = "reliable_bilateral_closed_eye_evidence"
            )
        )
    }

    @Test
    fun awakeFallbackRemainsAvailableWhenSleepEvidenceIsInsufficient() {
        assertEquals(
            "open_frames_gte_unknown_frames",
            resolveEyeEvidenceDecisionReason(
                awakeConfirmationReason = "open_frames_gte_unknown_frames",
                sleepCandidateReason = null
            )
        )
    }
}
