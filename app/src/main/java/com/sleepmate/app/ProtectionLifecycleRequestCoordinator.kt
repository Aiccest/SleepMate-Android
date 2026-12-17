package com.sleepmate.app

import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Process-wide coordination for protection-service start/stop requests.
 *
 * The service and JVM tests share this exact implementation so request ordering,
 * deduplication, and recovery suppression are not tested through a detached model.
 */
internal class ProtectionLifecycleRequestCoordinator {
    private val requestLock = Any()
    private data class PendingStartRequest(val id: Long)

    private val nextStartRequestId = AtomicLong(0L)
    private val pendingStartRequest = AtomicReference<PendingStartRequest?>(null)
    private val stopPending = AtomicBoolean(false)

    fun <T> withLock(block: () -> T): T = synchronized(requestLock, block)

    fun tryMarkPending(): Long? {
        val request = PendingStartRequest(nextStartRequestId.incrementAndGet())
        return if (pendingStartRequest.compareAndSet(null, request)) request.id else null
    }

    fun clearDelivered(requestId: Long?) {
        if (requestId == null) return
        val current = pendingStartRequest.get()
        if (current?.id == requestId) pendingStartRequest.compareAndSet(current, null)
    }

    fun clear() {
        pendingStartRequest.set(null)
    }

    fun isPending(): Boolean = pendingStartRequest.get() != null

    fun isStopPending(): Boolean = stopPending.get()

    fun markStopPending() {
        stopPending.set(true)
    }

    fun clearStopPending() {
        stopPending.set(false)
    }

    /** Called only for a fresh, explicit user start—not for recovery or stale delivery. */
    fun beginExplicitStart() {
        clearStopPending()
    }

    fun shouldRestore(desiredEnabled: Boolean): Boolean =
        !stopPending.get() && desiredEnabled

    /**
     * Applies the same serialized decision used when Android delivers a queued
     * start: reject stale deliveries after an explicit stop, or accept the
     * current desired state and clear stop-pending only around foreground startup.
     */
    fun acceptStartDelivery(
        requestId: Long?,
        desiredEnabled: () -> Boolean,
        startForeground: () -> Unit
    ): Boolean = withLock {
        if (isStopPending() || !desiredEnabled()) {
            clearDelivered(requestId)
            false
        } else {
            try {
                startForeground()
                true
            } finally {
                clearDelivered(requestId)
            }
        }
    }

    fun shouldSkipStart(
        isReconcile: Boolean,
        running: Boolean,
        explicitRestartAfterStop: Boolean = false
    ): Boolean {
        if (explicitRestartAfterStop) return false
        return if (isReconcile) !running else running && !stopPending.get()
    }
}
