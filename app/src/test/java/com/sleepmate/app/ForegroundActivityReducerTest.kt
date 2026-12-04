package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ForegroundActivityReducerTest {
    @Test
    fun pausingLatestActivityFallsBackToStillResumedActivity() {
        val activities = linkedMapOf<String, Long>()
        var current: String? = null
        current = ForegroundActivityReducer.apply(activities, current, 1, "browser\\u0000Browser", 100)
        current = ForegroundActivityReducer.apply(activities, current, 1, "launcher\\u0000Home", 200)
        current = ForegroundActivityReducer.apply(activities, current, 2, "launcher\\u0000Home", 300)
        assertEquals("browser\\u0000Browser", current)
        assertEquals(listOf("browser\\u0000Browser"), activities.keys.toList())
    }

    @Test
    fun pausingOlderActivityDoesNotChangeLatest() {
        val activities = linkedMapOf("browser\\u0000Browser" to 100L, "launcher\\u0000Home" to 200L)
        val current = ForegroundActivityReducer.apply(
            activities, "launcher\\u0000Home", 2, "browser\\u0000Browser", 300
        )
        assertEquals("launcher\\u0000Home", current)
        assertEquals(listOf("launcher\\u0000Home"), activities.keys.toList())
    }

    @Test
    fun stoppedAndDestroyedActivitiesAreRemoved() {
        val activities = linkedMapOf("browser\\u0000Browser" to 100L, "launcher\\u0000Home" to 200L)
        val current = ForegroundActivityReducer.apply(
            activities, "launcher\\u0000Home", ForegroundActivityReducer.ACTIVITY_STOPPED,
            "launcher\\u0000Home", 300
        )
        assertEquals("browser\\u0000Browser", current)
        ForegroundActivityReducer.apply(
            activities, current, ForegroundActivityReducer.ACTIVITY_DESTROYED,
            "browser\\u0000Browser", 400
        )
        assertEquals(0, activities.size)
    }

    @Test
    fun eventTypes12And13DoNotClearResumedActivities() {
        listOf(12, 13).forEach { eventType ->
            val activities = linkedMapOf("browser\\u0000Browser" to 100L)
            val current = ForegroundActivityReducer.apply(
                activities, "browser\\u0000Browser", eventType, "", 200
            )
            assertEquals("browser\\u0000Browser", current)
            assertEquals(listOf("browser\\u0000Browser"), activities.keys.toList())
        }
    }

    @Test
    fun shutdownStartupAndScreenOffInvalidateAllActivities() {
        listOf(
            ForegroundActivityReducer.DEVICE_SHUTDOWN,
            ForegroundActivityReducer.DEVICE_STARTUP,
            ForegroundActivityReducer.SCREEN_NON_INTERACTIVE
        ).forEach { eventType ->
            val activities = linkedMapOf("browser\\u0000Browser" to 100L)
            val current = ForegroundActivityReducer.apply(
                activities, "browser\\u0000Browser", eventType, "", 200
            )
            assertNull(current)
            assertEquals(0, activities.size)
        }
    }
}
