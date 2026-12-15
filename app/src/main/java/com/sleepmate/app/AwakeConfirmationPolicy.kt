package com.sleepmate.app

/**
 * Window-level awake confirmation. This is intentionally more tolerant than
 * the closed-eye sleep-entry decision: a modest amount of reliable open-eye
 * evidence can confirm awake, while technical failures remain outside the
 * eye-state sample counts.
 */
internal object AwakeConfirmationPolicy {
    fun isAwakeConfirmed(
        bothEyesOpenFrames: Int,
        reliableEyeFrames: Int,
        unknownEyeFrames: Int,
        observationDurationMs: Long,
        minimumReliableFrames: Int = 5,
        minimumObservationDurationMs: Long = 1_000L,
        minimumOpenRatio: Float = 0.25f,
        maximumUnknownRatio: Float = 0.60f
    ): Boolean {
        if (reliableEyeFrames < minimumReliableFrames ||
            observationDurationMs < minimumObservationDurationMs ||
            reliableEyeFrames <= 0
        ) return false

        val eyeStateFrames = reliableEyeFrames + unknownEyeFrames
        val openRatio = bothEyesOpenFrames.toFloat() / reliableEyeFrames
        val unknownRatio = if (eyeStateFrames > 0) {
            unknownEyeFrames.toFloat() / eyeStateFrames
        } else 1f
        return openRatio >= minimumOpenRatio && unknownRatio <= maximumUnknownRatio
    }
}
