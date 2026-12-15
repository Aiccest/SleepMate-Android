package com.sleepmate.app

/**
 * Evaluates awake evidence in priority order.
 *
 * The original awake/UNKNOWN thresholds remain the primary rule. Comparing
 * OPEN evidence against UNKNOWN evidence is only a fallback when the original
 * rule does not pass.
 */
internal fun evaluateAwakeConfirmationReason(
    hasMinimumEvidence: Boolean,
    awakeRatio: Float,
    unknownRatio: Float,
    minimumAwakeRatio: Float,
    maximumUnknownRatio: Float
): String? {
    if (!hasMinimumEvidence) return null

    return when {
        awakeRatio >= minimumAwakeRatio && unknownRatio <= maximumUnknownRatio ->
            "original_thresholds"
        awakeRatio >= unknownRatio ->
            "open_ratio_gte_unknown_ratio"
        else -> null
    }
}
