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
        val batch = listOf(first, first, second)
        assertEquals(
            buildUsageEventDeduplicationKeys(batch),
            buildUsageEventDeduplicationKeys(batch)
        )
    }

    @Test
    fun differentActivityInstancesRemainDistinctInDeduplication() {
        val sharedMetadata = "12345:RESUMED:com.example:MainActivity"
        val firstInstance = "$sharedMetadata:41"
        val secondInstance = "$sharedMetadata:42"

        assertEquals(
            listOf("$firstInstance:0", "$secondInstance:0"),
            buildUsageEventDeduplicationKeys(listOf(firstInstance, secondInstance))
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
}
