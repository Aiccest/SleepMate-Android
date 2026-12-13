package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Test

class SleepMateLogMergeTest {
    private fun entry(message: String, id: String, critical: Boolean = false) =
        ("2026-12-13 19:00:00.123  $message\u001Fsm-log-id:$id") to critical

    @Test
    fun identicalEventsWithDifferentIdsAreBothPreserved() {
        val first = entry("same event", "process-a-1")
        val second = entry("same event", "process-a-2")
        assertEquals(listOf(first, second), SleepMateLog.mergeDiagnosticEntriesForRetry(listOf(first), listOf(second)))
    }

    @Test
    fun retryOfAnAlreadyPersistedIdDoesNotDuplicateIt() {
        val persisted = entry("same event", "stable-id")
        assertEquals(listOf(persisted), SleepMateLog.mergeDiagnosticEntriesForRetry(listOf(persisted), listOf(persisted)))
    }

    @Test
    fun legacyDuplicateLinesWithoutIdsRemainDistinct() {
        val legacy = "2026-12-13 19:00:00.123  same event" to false
        assertEquals(listOf(legacy, legacy), SleepMateLog.mergeDiagnosticEntriesForRetry(listOf(legacy), listOf(legacy)))
    }


    @Test
    fun verboseAndCriticalEntriesShareOneChronologicalThreeHundredEntryWindow() {
        val mixedEntries = (0 until 305).map { index ->
            val seconds = index
            val timestamp = String.format(
                java.util.Locale.ROOT,
                "2026-12-13 19:%02d:%02d.000",
                seconds / 60,
                seconds % 60
            )
            ("$timestamp  event-$index" to (index % 2 == 0))
        }

        val retained = SleepMateLog.sortDiagnosticLogEntries(mixedEntries)

        assertEquals(300, retained.size)
        assertEquals("event-5", SleepMateLog.displayDiagnosticEntry(retained.first().first).substringAfter("  "))
        assertEquals("event-304", SleepMateLog.displayDiagnosticEntry(retained.last().first).substringAfter("  "))
        assertEquals((5 until 305).map { it % 2 == 0 }, retained.map { it.second })
    }


    @Test
    fun legacyEntriesWithoutMillisecondsKeepTheirOriginalOrderWithinTheSameSecond() {
        val first = "2026-12-13 19:00:00  z-first legacy event" to false
        val second = "2026-12-13 19:00:00  a-second legacy event" to true
        val laterMillisecond = "2026-12-13 19:00:00.250  newer event" to false

        assertEquals(
            listOf(first, second, laterMillisecond),
            SleepMateLog.sortDiagnosticLogEntries(listOf(first, second, laterMillisecond))
        )
    }

    @Test
    fun persistedIdentityIsRemovedFromVisibleLogText() {
        val persisted = entry("same event", "stable-id")
        assertEquals("2026-12-13 19:00:00.123  same event", SleepMateLog.displayDiagnosticEntry(persisted.first))
    }

    @Test
    fun verboseAndCriticalIdenticalMessagesRemainSeparate() {
        val verbose = entry("same event", "verbose-id", false)
        val critical = entry("same event", "critical-id", true)
        assertEquals(listOf(verbose, critical), SleepMateLog.mergeDiagnosticEntriesForRetry(listOf(verbose), listOf(critical)))
    }
}
