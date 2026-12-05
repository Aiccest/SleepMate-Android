package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Test

class ForegroundActivityReducerTest {
    @Test
    fun pausingLatestActivityFallsBackToStillResumedActivity() {
        val activityA = "browser\u0000Browser"
        val activityB = "browser\u0000Detail"
        val activities = linkedMapOf<String, Long>()
        var current: String? = null

        current = ForegroundActivityReducer.apply(
            activities, current, ForegroundActivityReducer.ACTIVITY_RESUMED, activityA, 100
        )
        current = ForegroundActivityReducer.apply(
            activities, current, ForegroundActivityReducer.ACTIVITY_RESUMED, activityB, 200
        )
        current = ForegroundActivityReducer.apply(
            activities, current, ForegroundActivityReducer.ACTIVITY_PAUSED, activityB, 300
        )

        assertEquals(activityA, current)
        assertEquals(listOf(activityA), activities.keys.toList())
    }

    @Test
    fun pausingOlderActivityDoesNotChangeLatestCandidate() {
        val activityA = "browser\u0000Browser"
        val activityB = "browser\u0000Detail"
        val activities = linkedMapOf(activityA to 100L, activityB to 200L)

        val current = ForegroundActivityReducer.apply(
            activities, activityB, ForegroundActivityReducer.ACTIVITY_PAUSED, activityA, 300
        )

        assertEquals(activityB, current)
        assertEquals(listOf(activityB), activities.keys.toList())
    }

    @Test
    fun stoppedLatestActivityFallsBackToStillResumedActivity() {
        val activityA = "browser\u0000Browser"
        val activityB = "browser\u0000Detail"
        val activities = linkedMapOf(activityA to 100L, activityB to 200L)

        val current = ForegroundActivityReducer.apply(
            activities, activityB, ForegroundActivityReducer.ACTIVITY_STOPPED, activityB, 300
        )

        assertEquals(activityA, current)
        assertEquals(listOf(activityA), activities.keys.toList())
    }

    @Test
    fun destroyedLatestActivityFallsBackToStillResumedActivity() {
        val activityA = "browser\u0000Browser"
        val activityB = "browser\u0000Detail"
        val activities = linkedMapOf(activityA to 100L, activityB to 200L)

        val current = ForegroundActivityReducer.apply(
            activities, activityB, ForegroundActivityReducer.ACTIVITY_DESTROYED, activityB, 300
        )

        assertEquals(activityA, current)
        assertEquals(listOf(activityA), activities.keys.toList())
    }

    @Test
    fun duplicatePauseAndStopEventsAreIdempotent() {
        val activityA = "browser\u0000Browser"
        val activities = linkedMapOf(activityA to 100L)
        var current: String? = activityA

        current = ForegroundActivityReducer.apply(
            activities, current, ForegroundActivityReducer.ACTIVITY_PAUSED, activityA, 200
        )
        current = ForegroundActivityReducer.apply(
            activities, current, ForegroundActivityReducer.ACTIVITY_STOPPED, activityA, 300
        )
        current = ForegroundActivityReducer.apply(
            activities, current, ForegroundActivityReducer.ACTIVITY_DESTROYED, activityA, 400
        )

        assertEquals(null, current)
        assertEquals(0, activities.size)
    }

    @Test
    fun selectedAppRemainsActiveWhenAnotherWindowIsAlsoResumed() {
        val selectedActivity = "browser\u0000Browser"
        val otherWindowActivity = "maps\u0000Map"
        val activities = linkedMapOf(
            selectedActivity to 100L,
            otherWindowActivity to 200L
        )

        assertEquals(
            true,
            ForegroundActivityReducer.hasAnyResumedPackage(activities, setOf("browser"))
        )
        assertEquals(
            false,
            ForegroundActivityReducer.hasAnyResumedPackage(activities, setOf("mail"))
        )
    }

    @Test
    fun staleCurrentKeyIsReconciledToLastActivityStillInSet() {
        val activityA = "browser\u0000Browser"
        val activityB = "browser\u0000Detail"
        val activities = linkedMapOf(activityA to 100L, activityB to 200L)

        val current = ForegroundActivityReducer.apply(
            activities, "browser\u0000Missing", 999, "", 300
        )

        assertEquals(activityB, current)
    }

    @Test
    fun deviceEventsDoNotPretendToBeActivityLifecycleEvents() {
        listOf(12, 13, 16, 26, 27).forEach { eventType ->
            val activityA = "browser\u0000Browser"
            val activities = linkedMapOf(activityA to 100L)

            val current = ForegroundActivityReducer.apply(
                activities, activityA, eventType, "", 200
            )

            assertEquals(activityA, current)
            assertEquals(listOf(activityA), activities.keys.toList())
        }
    }
}
