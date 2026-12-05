package com.sleepmate.app

/**
 * Reduces per-Activity UsageEvents into the best available foreground candidate.
 *
 * LinkedHashMap order is resume order. Removing the latest Activity falls back
 * to the most recently resumed Activity that is still present in the set.
 * Device and screen state are handled by the service's authoritative lifecycle
 * flow, not inferred from unrelated historical UsageEvents.
 */
internal object ForegroundActivityReducer {
    const val ACTIVITY_RESUMED = 1
    const val ACTIVITY_PAUSED = 2
    const val ACTIVITY_STOPPED = 23
    const val ACTIVITY_DESTROYED = 24

    fun apply(
        activities: LinkedHashMap<String, Long>,
        currentKey: String?,
        eventType: Int,
        activityKey: String,
        timestamp: Long
    ): String? {
        return when (eventType) {
            ACTIVITY_RESUMED -> {
                activities.remove(activityKey)
                activities[activityKey] = timestamp
                activities.keys.lastOrNull()
            }
            ACTIVITY_PAUSED, ACTIVITY_STOPPED, ACTIVITY_DESTROYED -> {
                activities.remove(activityKey)
                if (currentKey == activityKey) activities.keys.lastOrNull() else currentKey
            }
            else -> currentKey
        }
    }
}
