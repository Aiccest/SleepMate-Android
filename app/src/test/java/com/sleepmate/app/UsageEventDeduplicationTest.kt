package com.sleepmate.app

import android.app.usage.UsageEvents
import android.os.Build

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class UsageEventDeduplicationTest {
    @Test
    fun identicalTimestampEventsKeepTheirMultiplicity() {
        val base = "12345:RESUMED:com.example:MainActivity"
        assertEquals(
            listOf("$base:0", "$base:1", "$base:2"),
            buildUsageEventDeduplicationKeys(listOf(base, base, base))
        )
    }

    @Test
    fun repeatedOverlappingBatchProducesStableKeys() {
        val first = "12345:RESUMED:com.example:MainActivity"
        val second = "12345:PAUSED:com.example:MainActivity"
        val later = "12346:RESUMED:com.example:DetailActivity"
        val initialBatch = listOf(first, first, second)
        val overlappingBatch = initialBatch + later

        assertEquals(
            buildUsageEventDeduplicationKeys(initialBatch),
            buildUsageEventDeduplicationKeys(overlappingBatch).take(initialBatch.size)
        )
    }

    @Test
    fun distinctEventMetadataRemainsDistinct() {
        val first = "12345:RESUMED:com.example:MainActivity"
        val second = "12345:RESUMED:com.example:DetailActivity"
        assertEquals(
            listOf("$first:0", "$second:0"),
            buildUsageEventDeduplicationKeys(listOf(first, second))
        )
    }

    @Test
    fun denseOverlapWindowRetainsAllEventsBeyondFormerCap() {
        val base = "12345:RESUMED:com.example:MainActivity"
        val keys = buildUsageEventDeduplicationKeys(List(256) { base })
        val retained = LinkedHashSet(keys)

        pruneUsageEventDeduplicationKeys(retained, 12345L)

        assertEquals(256, retained.size)
    }

    @Test
    fun pruningRemovesOnlyEventsOlderThanOverlapBoundary() {
        val retained = linkedSetOf(
            "999:RESUMED:com.example:MainActivity:0",
            "1000:RESUMED:com.example:MainActivity:0",
            "1001:PAUSED:com.example:MainActivity:0"
        )

        pruneUsageEventDeduplicationKeys(retained, 1000L)

        assertEquals(
            linkedSetOf(
                "1000:RESUMED:com.example:MainActivity:0",
                "1001:PAUSED:com.example:MainActivity:0"
            ),
            retained
        )
    }

    @Test
    fun legacyLifecycleEventsAreUsedBeforeAndroid10() {
        assertTrue(
            isUsageActivityResumedEvent(
                UsageEvents.Event.MOVE_TO_FOREGROUND,
                Build.VERSION_CODES.P
            )
        )
        assertTrue(
            isUsageActivityPausedEvent(
                UsageEvents.Event.MOVE_TO_BACKGROUND,
                Build.VERSION_CODES.P
            )
        )
        assertFalse(isUsageActivityResumedEvent(-1, Build.VERSION_CODES.P))
    }

    @Test
    fun modernLifecycleEventsAreUsedOnAndroid10AndLater() {
        assertTrue(
            isUsageActivityResumedEvent(
                UsageEvents.Event.ACTIVITY_RESUMED,
                Build.VERSION_CODES.Q
            )
        )
        assertTrue(
            isUsageActivityPausedEvent(
                UsageEvents.Event.ACTIVITY_PAUSED,
                Build.VERSION_CODES.Q
            )
        )
        assertFalse(isUsageActivityResumedEvent(-1, Build.VERSION_CODES.Q))
    }

    @Test
    fun activityStateFallsBackToEarlierStillResumedActivity() {
        val state = UsageActivityState()
        reduceUsageActivityState(state, UsageEvents.Event.ACTIVITY_RESUMED, "pkg.a", "A", Build.VERSION_CODES.Q)
        reduceUsageActivityState(state, UsageEvents.Event.ACTIVITY_RESUMED, "pkg.b", "B", Build.VERSION_CODES.Q)
        reduceUsageActivityState(state, UsageEvents.Event.ACTIVITY_PAUSED, "pkg.b", "B", Build.VERSION_CODES.Q)
        assertEquals("pkg.a\u0000A", state.latestActivityKey)
        assertEquals(1, state.resumedCounts["pkg.a\u0000A"])
        assertFalse(state.resumedCounts.containsKey("pkg.b\u0000B"))
    }

    @Test
    fun sameActivityClassPreservesOverlappingInstanceCount() {
        val state = UsageActivityState()
        repeat(2) { reduceUsageActivityState(state, UsageEvents.Event.ACTIVITY_RESUMED, "pkg", "Main", Build.VERSION_CODES.Q) }
        reduceUsageActivityState(state, UsageEvents.Event.ACTIVITY_PAUSED, "pkg", "Main", Build.VERSION_CODES.Q)
        assertEquals(1, state.resumedCounts["pkg\u0000Main"])
        reduceUsageActivityState(state, UsageEvents.Event.ACTIVITY_PAUSED, "pkg", "Main", Build.VERSION_CODES.Q)
        assertTrue(state.resumedCounts.isEmpty())
        assertEquals(null, state.latestActivityKey)
    }

    @Test
    fun deviceRestartClearsReconstructedActivities() {
        val state = UsageActivityState()
        reduceUsageActivityState(state, UsageEvents.Event.ACTIVITY_RESUMED, "pkg", "Main", Build.VERSION_CODES.Q)
        reduceUsageActivityState(state, UsageEvents.Event.DEVICE_SHUTDOWN, "android", null, Build.VERSION_CODES.Q)
        assertTrue(state.resumedCounts.isEmpty())
        assertEquals(null, state.latestActivityKey)
    }

    @Test
    fun replayingWholeBatchMatchesHistoryThenIncrementalBatch() {
        val events = listOf(
            Triple(UsageEvents.Event.ACTIVITY_RESUMED, "pkg.a", "A"),
            Triple(UsageEvents.Event.ACTIVITY_RESUMED, "pkg.b", "B"),
            Triple(UsageEvents.Event.ACTIVITY_PAUSED, "pkg.b", "B"),
            Triple(UsageEvents.Event.ACTIVITY_RESUMED, "pkg.a", "A")
        )
        fun replay(items: List<Triple<Int, String, String?>>): UsageActivityState {
            val state = UsageActivityState()
            items.forEach { event ->
                reduceUsageActivityState(state, event.first, event.second, event.third, Build.VERSION_CODES.Q)
            }
            return state
        }
        val whole = replay(events)
        val split = replay(events.take(2)).also { history ->
            events.drop(2).forEach { event ->
                reduceUsageActivityState(history, event.first, event.second, event.third, Build.VERSION_CODES.Q)
            }
        }
        assertEquals(whole.latestActivityKey, split.latestActivityKey)
        assertEquals(whole.resumedCounts, split.resumedCounts)
        assertEquals(listOf("pkg.a\u0000A"), whole.resumedCounts.keys.toList())
    }

    @Test
    fun usageEventQueryDetectsOnlyRollbacksThatInvalidateOverlapWindow() {
        assertFalse(hasUsageEventQueryClockRollback(0L, 100L, 5L))
        assertFalse(hasUsageEventQueryClockRollback(100L, 95L, 5L))
        assertFalse(hasUsageEventQueryClockRollback(100L, 96L, 5L))
        assertTrue(hasUsageEventQueryClockRollback(100L, 94L, 5L))
        assertFalse(hasUsageEventQueryClockRollback(100L, 101L, 5L))
    }
    @Test
    fun smallWallClockRollbackDoesNotMoveIncrementalQueryAnchorBackwards() {
        assertEquals(100L, advanceUsageEventQueryAnchor(100L, 96L))
        assertEquals(101L, advanceUsageEventQueryAnchor(100L, 101L))
        assertEquals(100L, advanceUsageEventQueryAnchor(0L, 100L))
    }

}
