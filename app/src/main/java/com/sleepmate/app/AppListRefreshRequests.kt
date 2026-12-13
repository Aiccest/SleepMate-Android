package com.sleepmate.app

/**
 * Coalesces refresh requests received while an app-list query is already running.
 *
 * The caller owns the running state; this class only remembers that at least one
 * additional refresh was requested. Multiple requests during one query collapse
 * into a single follow-up query.
 */
internal class AppListRefreshRequests {
    private var pending = false

    fun markPending() {
        pending = true
    }

    fun consumePending(): Boolean {
        val requested = pending
        pending = false
        return requested
    }

    fun clear() {
        pending = false
    }
}
