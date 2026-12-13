package com.sleepmate.app

import org.junit.Assert.assertEquals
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
    fun distinctEventMetadataRemainsDistinct() {
        val first = "12345:RESUMED:com.example:MainActivity"
        val second = "12345:RESUMED:com.example:DetailActivity"
        assertEquals(
            listOf("$first:0", "$second:0"),
            buildUsageEventDeduplicationKeys(listOf(first, second))
        )
    }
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
