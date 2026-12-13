package com.sleepmate.app

import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Deduplicates service start requests until Android delivers the queued request
 * and the service has either accepted or rejected it.
 *
 * A delivery token prevents an older callback from clearing a newer request,
 * even when both requests use the same action.
 */
internal class ProtectionStartRequestGate {
    private data class PendingRequest(val id: Long, val action: String)

    private val nextId = AtomicLong(0L)
    private val pending = AtomicReference<PendingRequest?>(null)

    fun tryMarkPending(action: String): Long? {
        val request = PendingRequest(nextId.incrementAndGet(), action)
        return if (pending.compareAndSet(null, request)) request.id else null
    }

    fun clearDelivered(requestId: Long?) {
        if (requestId == null) return
        val current = pending.get()
        if (current?.id == requestId) pending.compareAndSet(current, null)
    }

    fun clear() {
        pending.set(null)
    }

    fun isPending(): Boolean = pending.get() != null
}
