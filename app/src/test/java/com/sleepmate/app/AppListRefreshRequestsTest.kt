package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AppListRefreshRequestsTest {
    @Test
    fun oneRefreshIsQueuedWhenRefreshArrivesDuringLoading() {
        val requests = AppListRefreshRequests()

        requests.markPending()

        assertTrue(requests.consumePending())
        assertFalse(requests.consumePending())
    }

    @Test
    fun repeatedRefreshesDuringOneLoadCoalesceIntoOneFollowUp() {
        val requests = AppListRefreshRequests()

        repeat(5) { requests.markPending() }

        assertTrue(requests.consumePending())
        assertFalse(requests.consumePending())
    }

    @Test
    fun clearingPendingRefreshPreventsFollowUpAfterTeardown() {
        val requests = AppListRefreshRequests()
        requests.markPending()

        requests.clear()

        assertFalse(requests.consumePending())
    }
}
