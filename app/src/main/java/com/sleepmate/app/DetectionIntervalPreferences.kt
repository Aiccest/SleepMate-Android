package com.sleepmate.app

import android.content.Context

/**
 * Stores the user's fixed interval for the initial wait and every normal recheck.
 */
object DetectionIntervalPreferences {
    private const val PREFS_NAME = "sleepmate_detection_preferences"
    private const val KEY_INTERVAL_MINUTES = "interval_minutes"
    const val DEFAULT_INTERVAL_MINUTES = 15

    fun getMinutes(context: Context): Int {
        val stored = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .getInt(KEY_INTERVAL_MINUTES, DEFAULT_INTERVAL_MINUTES)
        return ALLOWED_INTERVALS.minByOrNull { kotlin.math.abs(it - stored) }
            ?: DEFAULT_INTERVAL_MINUTES
    }

    fun saveMinutes(context: Context, minutes: Int) {
        val normalized = ALLOWED_INTERVALS.minByOrNull { kotlin.math.abs(it - minutes) }
            ?: DEFAULT_INTERVAL_MINUTES
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putInt(KEY_INTERVAL_MINUTES, normalized)
            .apply()
    }

    fun getIntervalMs(context: Context): Long = getMinutes(context) * 60_000L

    private val ALLOWED_INTERVALS = listOf(5, 10, 15, 20, 25, 30)
}
