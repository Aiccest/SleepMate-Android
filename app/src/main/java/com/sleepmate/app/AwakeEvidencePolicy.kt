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
    minimumClosedFrames: Int,
    minimumObservationDurationMs: Long,
    minimumClosedRatio: Float,
    maximumUnknownRatio: Float
): String? {
    if (reliableEyeFrames < minimumReliableFrames ||
        closedEyeFrames !in 0..reliableEyeFrames ||
        closedEyeFrames < minimumClosedFrames ||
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
 * The original awake rule has first priority. Strong bilateral CLOSED evidence
 * then takes priority over the OPEN-vs-UNKNOWN fallback, which must remain a
 * fallback rather than overriding a clearer sleep signal.
 */
internal fun resolveEyeEvidenceDecisionReason(
    awakeConfirmationReason: String?,
    sleepCandidateReason: String?
): String? = when {
    awakeConfirmationReason == "original_thresholds" -> awakeConfirmationReason
    sleepCandidateReason != null -> sleepCandidateReason
    else -> awakeConfirmationReason
}
