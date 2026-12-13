package com.sleepmate.app

import java.util.concurrent.atomic.AtomicReference

/**
 * Deduplicates service start requests until Android delivers the queued request
 * and the service has either accepted or rejected it.
 *
 * The delivered action is tracked so an older stop/recovery callback cannot
 * clear the pending marker belonging to a newer, different request.
 */
internal class ProtectionStartRequestGate {
    private val pendingAction = AtomicReference<String?>(null)

    fun tryMarkPending(action: String): Boolean =
        pendingAction.compareAndSet(null, action)

    fun clearDelivered(action: String?) {
        if (action == null) pendingAction.set(null)
        else pendingAction.compareAndSet(action, null)
    }

    fun clear() {
        pendingAction.set(null)
    }

    fun isPending(): Boolean = pendingAction.get() != null
}
