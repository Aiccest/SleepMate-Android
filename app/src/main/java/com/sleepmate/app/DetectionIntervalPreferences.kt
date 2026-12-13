package com.sleepmate.app

import android.content.Context
import android.util.Log
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Stores the user's fixed interval for the initial wait and every normal recheck.
 */
object DetectionIntervalPreferences {
    private const val PREFS_NAME = "sleepmate_detection_preferences"
    private const val KEY_INTERVAL_MINUTES = "interval_minutes"
    const val DEFAULT_INTERVAL_MINUTES = 15

    private val readFailureLogged = AtomicBoolean(false)

    fun getMinutes(context: Context): Int {
        return try {
            val stored = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .getInt(KEY_INTERVAL_MINUTES, DEFAULT_INTERVAL_MINUTES)
            readFailureLogged.set(false)
            ALLOWED_INTERVALS.minByOrNull { kotlin.math.abs(it - stored) }
                ?: DEFAULT_INTERVAL_MINUTES
        } catch (error: Exception) {
            if (readFailureLogged.compareAndSet(false, true)) {
                Log.e("SleepMate", "Unable to read detection interval; using the documented default of $DEFAULT_INTERVAL_MINUTES minutes", error)
            }
            DEFAULT_INTERVAL_MINUTES
        }
    }

    fun saveMinutes(context: Context, minutes: Int): Boolean {
        return try {
            val normalized = ALLOWED_INTERVALS.minByOrNull { kotlin.math.abs(it - minutes) }
                ?: DEFAULT_INTERVAL_MINUTES
            context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putInt(KEY_INTERVAL_MINUTES, normalized)
                .apply()
            true
        } catch (error: Exception) {
            Log.e("SleepMate", "Unable to save detection interval preference", error)
            false
        }
    }

    fun getIntervalMs(context: Context): Long = getMinutes(context) * 60_000L

    private val ALLOWED_INTERVALS = listOf(5, 10, 15, 20, 25, 30)
}
