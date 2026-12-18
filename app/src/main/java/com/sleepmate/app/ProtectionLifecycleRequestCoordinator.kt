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
    // Experiment holders keep the service alive without changing the persisted
    // protection intent. Tokens make acquire/release idempotent across recomposition.
    private val experimentHolders = LinkedHashSet<String>()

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

    fun acquireExperimentHolder(token: String): Boolean = synchronized(requestLock) {
        require(token.isNotBlank()) { "Experiment holder token must not be blank" }
        experimentHolders.add(token)
    }

    fun releaseExperimentHolder(token: String): Boolean = synchronized(requestLock) {
        experimentHolders.remove(token)
    }

    fun hasExperimentHolders(): Boolean = synchronized(requestLock) {
        experimentHolders.isNotEmpty()
    }

    fun experimentHolderCount(): Int = synchronized(requestLock) {
        experimentHolders.size
    }

    fun shouldKeepService(protectionDesired: Boolean): Boolean = synchronized(requestLock) {
        protectionDesired || experimentHolders.isNotEmpty()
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

    /**
     * Applies the same serialized decision used when Android delivers a queued
     * start: reject stale deliveries after an explicit stop, or accept the
     * current desired state and clear stop-pending only around foreground startup.
     */
    fun acceptStartDelivery(
        requestId: Long?,
        desiredEnabled: () -> Boolean,
        allowWhenStopPending: Boolean = false,
        startForeground: () -> Unit
    ): Boolean = withLock {
        if ((stopPending && !allowWhenStopPending) || !desiredEnabled()) {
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
