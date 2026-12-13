package com.sleepmate.app

import java.util.concurrent.atomic.AtomicBoolean

/**
 * Process-wide coordination for protection-service start/stop requests.
 *
 * The service and JVM tests share this exact implementation so request ordering,
 * deduplication, and recovery suppression are not tested through a detached model.
 */
internal class ProtectionLifecycleRequestCoordinator {
    private val requestLock = Any()
    private val startGate = ProtectionStartRequestGate()
    private val stopPending = AtomicBoolean(false)

    fun <T> withLock(block: () -> T): T = synchronized(requestLock, block)

    fun tryMarkPending(action: String): Long? = startGate.tryMarkPending(action)

    fun clearDelivered(requestId: Long?) = startGate.clearDelivered(requestId)

    fun clear() = startGate.clear()

    fun isPending(): Boolean = startGate.isPending()

    fun isStopPending(): Boolean = stopPending.get()

    fun markStopPending() {
        stopPending.set(true)
    }

    fun clearStopPending() {
        stopPending.set(false)
    }

    fun shouldRestore(desiredEnabled: Boolean): Boolean =
        !stopPending.get() && desiredEnabled

    fun shouldSkipStart(isReconcile: Boolean, running: Boolean): Boolean =
        if (isReconcile) !running else running && !stopPending.get()
}
