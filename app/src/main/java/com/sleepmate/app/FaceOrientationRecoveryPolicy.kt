package com.sleepmate.app

import kotlin.math.abs

/**
 * Converts strong image-space eye-line evidence into one bounded side-lying
 * correction. Missing or weak evidence never triggers a blind rotation scan.
 */
internal object FaceOrientationRecoveryPolicy {
    private const val MIN_SIDEWAYS_ROLL_DEGREES = 60f

    fun quarterTurnForSideLying(eyeLineAngleDegrees: Float?): Int? {
        val angle = eyeLineAngleDegrees?.takeIf { it.isFinite() } ?: return null
        val magnitude = abs(angle)
        if (magnitude < MIN_SIDEWAYS_ROLL_DEGREES || magnitude > 90f) return null
        return if (angle > 0f) -90 else 90
    }
}
