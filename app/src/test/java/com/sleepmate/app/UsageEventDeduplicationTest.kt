package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Test

class UsageEventDeduplicationTest {
    @Test
    fun identicalTimestampEventsKeepTheirMultiplicity() {
        val base = "12345:RESUMED:com.example:MainActivity:7"
        assertEquals(
            listOf("$base:0", "$base:1", "$base:2"),
            buildUsageEventDeduplicationKeys(listOf(base, base, base))
        )
    }

    @Test
    fun repeatedOverlappingBatchProducesStableKeys() {
        val first = "12345:RESUMED:com.example:MainActivity:7"
        val second = "12345:PAUSED:com.example:MainActivity:7"
        val batch = listOf(first, first, second)
        assertEquals(
            buildUsageEventDeduplicationKeys(batch),
            buildUsageEventDeduplicationKeys(batch)
        )
    }

    @Test
    fun distinctActivityInstanceIdsRemainDistinct() {
        val first = "12345:RESUMED:com.example:MainActivity:7"
        val second = "12345:RESUMED:com.example:MainActivity:8"
        assertEquals(
            listOf("$first:0", "$second:0"),
            buildUsageEventDeduplicationKeys(listOf(first, second))
        )
    }
}
