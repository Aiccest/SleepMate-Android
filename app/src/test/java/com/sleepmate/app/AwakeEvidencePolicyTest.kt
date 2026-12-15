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
                awakeRatio = 0.35f,
                unknownRatio = 0.65f,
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
}
