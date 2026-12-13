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
