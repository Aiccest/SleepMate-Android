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
                minimumAwakeRatio = 0.30f,
                maximumUnknownRatio = 0.50f
            )
        )
    }

    @Test
    fun openVersusUnknownComparisonIsOnlyUsedAsFallback() {
        assertEquals(
            "open_ratio_gte_unknown_ratio",
            evaluateAwakeConfirmationReason(
                hasMinimumEvidence = true,
                awakeRatio = 0.25f,
                unknownRatio = 0.20f,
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
                awakeRatio = 0.30f,
                unknownRatio = 0.70f,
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
                minimumClosedFrames = 4,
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
                minimumClosedFrames = 4,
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
                minimumClosedFrames = 4,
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
                minimumClosedFrames = 4,
                minimumObservationDurationMs = 1000L,
                minimumClosedRatio = 0.80f,
                maximumUnknownRatio = 0.50f
            )
        )
    }

    @Test
    fun sleepCandidateRejectsInvalidClosedFrameCounts() {
        assertEquals(
            null,
            evaluateSleepCandidateReason(
                reliableEyeFrames = 5,
                closedEyeFrames = 6,
                observationDurationMs = 1200L,
                unknownRatio = 0f,
                minimumReliableFrames = 5,
                minimumClosedFrames = 4,
                minimumObservationDurationMs = 1000L,
                minimumClosedRatio = 0.80f,
                maximumUnknownRatio = 0.50f
            )
        )
    }

    @Test
    fun primaryAwakeRuleHasPriorityOverSleepCandidate() {
        assertEquals(
            "original_thresholds",
            resolveEyeEvidenceDecisionReason(
                awakeConfirmationReason = "original_thresholds",
                sleepCandidateReason = "reliable_bilateral_closed_eye_evidence"
            )
        )
    }

    @Test
    fun strongSleepEvidenceTakesPriorityOverAwakeFallback() {
        assertEquals(
            "reliable_bilateral_closed_eye_evidence",
            resolveEyeEvidenceDecisionReason(
                awakeConfirmationReason = "open_ratio_gte_unknown_ratio",
                sleepCandidateReason = "reliable_bilateral_closed_eye_evidence"
            )
        )
    }

    @Test
    fun awakeFallbackRemainsAvailableWhenSleepEvidenceIsInsufficient() {
        assertEquals(
            "open_ratio_gte_unknown_ratio",
            resolveEyeEvidenceDecisionReason(
                awakeConfirmationReason = "open_ratio_gte_unknown_ratio",
                sleepCandidateReason = null
            )
        )
    }
}
