package com.sleepmate.app

/**
 * Reduces per-Activity UsageEvents into the best available foreground candidates.
 *
 * The LinkedHashMap order is the order in which Activities most recently entered
 * RESUMED. PAUSED, STOPPED and DESTROYED remove only the matching Activity. If
 * the current candidate leaves RESUMED, the most recently resumed Activity still
 * present in the set becomes the candidate.
 *
 * Device and screen events are deliberately not handled here: device events are
 * not proof that a live Activity stopped, and screen state is authoritative only
 * through ProtectionService's live SCREEN_OFF/SCREEN_ON receiver.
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
                currentKey?.takeIf { it in activities } ?: activities.keys.lastOrNull()
            }
            else -> currentKey?.takeIf { it in activities } ?: activities.keys.lastOrNull()
        }
    }

    /**
     * In multi-resume/multi-window, more than one app may legitimately remain
     * RESUMED. A selected app is active while any of its Activities remains so.
     */
    fun hasAnyResumedPackage(
        activities: Map<String, Long>,
        packages: Set<String>
    ): Boolean = activities.keys.any { it.substringBefore('\u0000') in packages }
}
