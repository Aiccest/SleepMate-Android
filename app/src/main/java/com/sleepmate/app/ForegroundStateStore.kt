package com.sleepmate.app

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject

/**
 * Persists the last known UsageEvents-derived foreground state.
 *
 * This is runtime recovery data, deliberately separate from the user's
 * monitor-app selection preferences.
 */
internal data class ForegroundStateSnapshot(
    val lastProcessedEventTimestamp: Long,
    val lastConfirmedForegroundPackage: String?,
    val resumedActivities: Map<String, Long>,
    val latestResumedActivityKey: String?,
    val processedEventKeys: Set<String>,
    val savedAtEpochMs: Long
)

internal object ForegroundStateStore {
    private const val PREFS_NAME = "sleepmate_foreground_state"
    private const val KEY_VERSION = "version"
    private const val KEY_LAST_EVENT_TIMESTAMP = "last_processed_event_timestamp"
    private const val KEY_FOREGROUND_PACKAGE = "last_confirmed_foreground_package"
    private const val KEY_RESUMED_ACTIVITIES = "resumed_activities"
    private const val KEY_LATEST_RESUMED_ACTIVITY = "latest_resumed_activity"
    private const val KEY_PROCESSED_EVENT_KEYS = "processed_event_keys"
    private const val KEY_SAVED_AT = "saved_at_epoch_ms"
    private const val VERSION = 1

    fun load(context: Context): ForegroundStateSnapshot? = runCatching {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        if (prefs.getInt(KEY_VERSION, 0) != VERSION) return null

        val lastEventTimestamp = prefs.getLong(KEY_LAST_EVENT_TIMESTAMP, 0L)
        val savedAt = prefs.getLong(KEY_SAVED_AT, 0L)
        if (lastEventTimestamp <= 0L || savedAt <= 0L) return null

        val activities = LinkedHashMap<String, Long>()
        val activityArray = JSONArray(prefs.getString(KEY_RESUMED_ACTIVITIES, "[]") ?: "[]")
        for (index in 0 until activityArray.length()) {
            val item = activityArray.getJSONObject(index)
            val key = item.getString("key")
            val timestamp = item.getLong("timestamp")
            activities[key] = timestamp
        }

        ForegroundStateSnapshot(
            lastProcessedEventTimestamp = lastEventTimestamp,
            lastConfirmedForegroundPackage = prefs.getString(KEY_FOREGROUND_PACKAGE, null),
            resumedActivities = activities,
            latestResumedActivityKey = prefs.getString(KEY_LATEST_RESUMED_ACTIVITY, null),
            processedEventKeys = prefs.getStringSet(KEY_PROCESSED_EVENT_KEYS, emptySet())?.toSet().orEmpty(),
            savedAtEpochMs = savedAt
        )
    }.getOrNull()

    fun save(context: Context, snapshot: ForegroundStateSnapshot): Boolean = runCatching {
        val activityArray = JSONArray()
        snapshot.resumedActivities.forEach { (key, timestamp) ->
            activityArray.put(
                JSONObject()
                    .put("key", key)
                    .put("timestamp", timestamp)
            )
        }

        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putInt(KEY_VERSION, VERSION)
            .putLong(KEY_LAST_EVENT_TIMESTAMP, snapshot.lastProcessedEventTimestamp)
            .putString(KEY_FOREGROUND_PACKAGE, snapshot.lastConfirmedForegroundPackage)
            .putString(KEY_RESUMED_ACTIVITIES, activityArray.toString())
            .putString(KEY_LATEST_RESUMED_ACTIVITY, snapshot.latestResumedActivityKey)
            .putStringSet(KEY_PROCESSED_EVENT_KEYS, snapshot.processedEventKeys.toSet())
            .putLong(KEY_SAVED_AT, snapshot.savedAtEpochMs)
            .commit()
    }.getOrDefault(false)
}
