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
            normalizeMinutes(stored)
        } catch (error: Exception) {
            if (readFailureLogged.compareAndSet(false, true)) {
                Log.e("SleepMate", "Unable to read detection interval; using the documented default of $DEFAULT_INTERVAL_MINUTES minutes", error)
            }
            DEFAULT_INTERVAL_MINUTES
        }
    }

    fun saveMinutes(context: Context, minutes: Int): Boolean {
        val preferences = try {
            context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        } catch (error: Exception) {
            Log.e("SleepMate", "Unable to open detection interval preferences", error)
            return false
        }
        val hadStoredValue = try {
            preferences.contains(KEY_INTERVAL_MINUTES)
        } catch (error: Exception) {
            Log.e("SleepMate", "Unable to inspect detection interval preference", error)
            return false
        }
        val previousValue = try {
            preferences.getInt(KEY_INTERVAL_MINUTES, DEFAULT_INTERVAL_MINUTES)
        } catch (error: Exception) {
            // A corrupt/wrong-typed stored value should not prevent the user
            // from replacing it with a valid interval.
            Log.w("SleepMate", "Previous detection interval is invalid; rollback baseline uses the default", error)
            DEFAULT_INTERVAL_MINUTES
        }

        fun restorePreviousValue() {
            try {
                val rollback = preferences.edit()
                if (hadStoredValue) rollback.putInt(KEY_INTERVAL_MINUTES, previousValue)
                else rollback.remove(KEY_INTERVAL_MINUTES)
                rollback.apply()
            } catch (_: Exception) {
                // Preserve the original persistence failure.
            }
        }

        return try {
            val normalized = normalizeMinutes(minutes)
            val committed = preferences.edit()
                .putInt(KEY_INTERVAL_MINUTES, normalized)
                .commit()
            if (committed) true else {
                restorePreviousValue()
                Log.e("SleepMate", "Unable to commit detection interval preference")
                false
            }
        } catch (error: Exception) {
            restorePreviousValue()
            Log.e("SleepMate", "Unable to save detection interval preference", error)
            false
        }
    }

    fun getIntervalMs(context: Context): Long = getMinutes(context) * 60_000L

    /** Normalize even corrupted/extreme stored integers without Int subtraction overflow. */
    internal fun normalizeMinutes(minutes: Int): Int =
        ALLOWED_INTERVALS.minByOrNull {
            kotlin.math.abs(it.toLong() - minutes.toLong())
        } ?: DEFAULT_INTERVAL_MINUTES

    private val ALLOWED_INTERVALS = listOf(5, 10, 15, 20, 25, 30)
}
