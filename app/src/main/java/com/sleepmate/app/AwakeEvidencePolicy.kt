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
    openFrames: Int,
    unknownFrames: Int,
    minimumAwakeRatio: Float,
    maximumUnknownRatio: Float
): String? {
    if (!hasMinimumEvidence) return null

    return when {
        awakeRatio >= minimumAwakeRatio && unknownRatio <= maximumUnknownRatio ->
            "original_thresholds"
        openFrames > 0 && openFrames >= unknownFrames ->
            "open_frames_gte_unknown_frames"
        else -> null
    }
}

/**
 * A sleep candidate requires repeated bilateral CLOSED observations.
 * NOT_BOTH_OPEN is deliberately insufficient: one closed eye is not proof
 * that both eyes are closed, and UNKNOWN frames never enter the closed ratio.
 */
internal fun evaluateSleepCandidateReason(
    reliableEyeFrames: Int,
    closedEyeFrames: Int,
    observationDurationMs: Long,
    unknownRatio: Float,
    minimumReliableFrames: Int,
    minimumObservationDurationMs: Long,
    minimumClosedRatio: Float,
    maximumUnknownRatio: Float
): String? {
    if (reliableEyeFrames < minimumReliableFrames ||
        observationDurationMs < minimumObservationDurationMs
    ) return null

    val closedRatio = closedEyeFrames.toFloat() / reliableEyeFrames
    return if (
        closedRatio >= minimumClosedRatio &&
        unknownRatio <= maximumUnknownRatio
    ) {
        "reliable_bilateral_closed_eye_evidence"
    } else null
}

/**
 * The caller evaluates sleep evidence only when the original awake thresholds
 * did not pass. Strong bilateral CLOSED evidence therefore overrides only the
 * OPEN-vs-UNKNOWN fallback, never the primary awake rule.
 */
internal fun resolveEyeEvidenceDecisionReason(
    awakeConfirmationReason: String?,
    sleepCandidateReason: String?
): String? {
    // The primary awake rule always wins. Sleep evidence may replace only the
    // OPEN-vs-UNKNOWN fallback, never a primary-threshold confirmation.
    if (awakeConfirmationReason == "original_thresholds") {
        return awakeConfirmationReason
    }
    return sleepCandidateReason ?: awakeConfirmationReason
}
