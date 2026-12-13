package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Test

class SleepMateLogMergeTest {
    @Test
    fun preservesIdenticalEntriesAlreadyPersisted() {
        val repeated = "2026-12-13 19:00:00.123  same event" to false
        assertEquals(
            listOf(repeated, repeated),
            SleepMateLog.mergeDiagnosticEntriesForRetry(
                persisted = listOf(repeated, repeated),
                additions = listOf(repeated)
            )
        )
    }

    @Test
    fun appendsNewRepeatedEntriesWithoutCollapsingThem() {
        val repeated = "2026-12-13 19:00:00.123  same event" to false
        assertEquals(
            listOf(repeated, repeated),
            SleepMateLog.mergeDiagnosticEntriesForRetry(
                persisted = emptyList(),
                additions = listOf(repeated, repeated)
            )
        )
    }

    @Test
    fun retryDoesNotAppendEntriesAlreadyVisibleAfterFailedCommit() {
        val first = "2026-12-13 19:00:00.123  first" to false
        val second = "2026-12-13 19:00:00.124  second" to true
        assertEquals(
            listOf(first, second),
            SleepMateLog.mergeDiagnosticEntriesForRetry(
                persisted = listOf(first, second),
                additions = listOf(first, second)
            )
        )
    }

    @Test
    fun preservesPersistedDuplicatesAndAddsOnlyUncommittedOccurrences() {
        val repeated = "2026-12-13 19:00:00.123  same event" to false
        val newEntry = "2026-12-13 19:00:00.124  new event" to false
        assertEquals(
            listOf(repeated, repeated, newEntry),
            SleepMateLog.mergeDiagnosticEntriesForRetry(
                persisted = listOf(repeated),
                additions = listOf(repeated, repeated, newEntry)
            )
        )
    }
}
