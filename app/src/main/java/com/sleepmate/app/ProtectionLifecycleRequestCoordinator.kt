package com.sleepmate.app


/**
 * Process-wide coordination for protection-service start/stop requests.
 *
 * The service and JVM tests share this exact implementation so request ordering,
 * deduplication, and recovery suppression are not tested through a detached model.
 */
internal class ProtectionLifecycleRequestCoordinator {
    private val requestLock = Any()
    private var nextStartRequestId = 0L
    private var pendingStartRequest: Long? = null
    private var stopPending = false
    fun <T> withLock(block: () -> T): T = synchronized(requestLock, block)

    fun tryMarkPending(): Long? = synchronized(requestLock) {
        if (pendingStartRequest != null) return@synchronized null
        nextStartRequestId++
        pendingStartRequest = nextStartRequestId
        nextStartRequestId
    }

    fun clearDelivered(requestId: Long?) = synchronized(requestLock) {
        if (requestId != null && pendingStartRequest == requestId) {
            pendingStartRequest = null
        }
    }

    fun clear() = synchronized(requestLock) {
        pendingStartRequest = null
    }

    fun isPending(): Boolean = synchronized(requestLock) {
        pendingStartRequest != null
    }

    fun isStopPending(): Boolean = synchronized(requestLock) { stopPending }

    /** The explicit stop gate wins over a stale enabled preference after a failed write. */
    fun canRunExperimentCamera(
        formalRunning: () -> Boolean,
        desiredEnabled: () -> Boolean
    ): Boolean = synchronized(requestLock) {
        !formalRunning() && (stopPending || !desiredEnabled())
    }

    fun markStopPending() = synchronized(requestLock) {
        stopPending = true
    }

    fun clearStopPending() = synchronized(requestLock) {
        stopPending = false
    }

    /** Called only for a fresh, explicit user start—not for recovery or stale delivery. */
    fun beginExplicitStart() = clearStopPending()

    fun shouldRestore(desiredEnabled: Boolean): Boolean = synchronized(requestLock) {
        !stopPending && desiredEnabled
    }

    /** Applies the serialized decision used when Android delivers a queued protection start. */
    fun acceptStartDelivery(
        requestId: Long?,
        desiredEnabled: () -> Boolean,
        startForeground: () -> Unit
    ): Boolean = withLock {
        if (stopPending || !desiredEnabled()) {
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
        return if (isReconcile) !running else running && !stopPending
    }
}
