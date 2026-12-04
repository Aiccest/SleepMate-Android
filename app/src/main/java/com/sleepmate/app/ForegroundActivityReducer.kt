package com.sleepmate.app

/**
 * Pure reducer for UsageEvents Activity lifecycle observations.
 *
 * The LinkedHashMap order is the resume order: the last entry is the best
 * available foreground candidate. A pause/stop removes only that Activity,
 * allowing a still-resumed Activity underneath it to become current again.
 */
internal object ForegroundActivityReducer {
    const val ACTIVITY_RESUMED = 1
    const val ACTIVITY_PAUSED = 2
    // Android UsageEvents.Event: DEVICE_SHUTDOWN=26, DEVICE_STARTUP=27.
    const val DEVICE_SHUTDOWN = 26
    const val DEVICE_STARTUP = 27
    const val SCREEN_NON_INTERACTIVE = 16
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
            DEVICE_SHUTDOWN, DEVICE_STARTUP, SCREEN_NON_INTERACTIVE -> {
                activities.clear()
                null
            }
            else -> currentKey
        }
    }
}
