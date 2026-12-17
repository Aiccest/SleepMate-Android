package com.sleepmate.app

import java.util.concurrent.atomic.AtomicBoolean

/**
 * Owns detector instances across camera-session boundaries.
 *
 * A lease pins exactly one detector instance until the corresponding frame or
 * reset Task reaches its terminal state. Retired instances are closed only
 * after their final lease is released. The bounded session count prevents a
 * permanently hung ML Kit Task from causing unbounded detector allocation.
 */
internal class DetectorSessionPool<T : AutoCloseable>(
    private val maxSessions: Int = 2,
    private val closeResource: (T) -> Unit = { it.close() }
) {
    init {
        require(maxSessions >= 1)
    }

    private class Session<T>(
        val resource: T,
        var leases: Int = 0,
        var closing: Boolean = false
    )

    internal class Lease<T> internal constructor(
        val resource: T,
        private val releaseAction: () -> Unit
    ) : AutoCloseable {
        private val released = AtomicBoolean(false)

        override fun close() {
            if (released.compareAndSet(false, true)) releaseAction()
        }
    }

    private val lock = Any()
    private val sessions = LinkedHashSet<Session<T>>()
    private var active: Session<T>? = null
    private var closed = false

    /** Returns a lease for the active session, creating one if capacity permits. */
    fun acquireOrCreate(factory: () -> T): Lease<T>? = synchronized(lock) {
        if (closed) return@synchronized null
        var session = active
        if (session == null) {
            if (sessions.size >= maxSessions) return@synchronized null
            val resource = factory()
            session = Session(resource)
            sessions += session
            active = session
        }
        // Allocate the release token before incrementing the lease count.
        // If allocation fails under memory pressure, the pool must not retain
        // a phantom lease that can prevent this session from ever closing.
        val lease = leaseFor(session)
        session.leases++
        lease
    }

    /** Retires the active session. Existing leases remain valid until released. */
    fun retireActive() {
        val toClose = synchronized(lock) {
            val session = active ?: return
            active = null
            markForClose(session)
        }
        closeSession(toClose)
    }

    /** Retires every session and prevents any further acquisition. */
    fun closeAll() {
        val toClose = synchronized(lock) {
            closed = true
            active = null
            sessions.mapNotNull(::markForClose)
        }
        toClose.forEach(::closeSession)
    }

    /** Number of active, retired, or currently-closing sessions still consuming pool capacity. */
    internal fun trackedSessionCount(): Int = synchronized(lock) { sessions.size }

    /** Acquires the current session without creating a replacement. */
    fun acquireActive(): Lease<T>? = synchronized(lock) {
        if (closed) return@synchronized null
        val session = active ?: return@synchronized null
        // Allocate the release token before incrementing the lease count.
        // If allocation fails under memory pressure, the pool must not retain
        // a phantom lease that can prevent this session from ever closing.
        val lease = leaseFor(session)
        session.leases++
        lease
    }

    /** Number of outstanding frame/reset leases on the current active session. */
    internal fun activeLeaseCount(): Int = synchronized(lock) { active?.leases ?: 0 }

    private fun leaseFor(session: Session<T>): Lease<T> =
        Lease(session.resource) { release(session) }

    private fun release(session: Session<T>) {
        val toClose = synchronized(lock) {
            // Lease.close() is idempotent, and every lease increments this count
            // exactly once when it is created; underflow is not a valid release path.
            session.leases--
            markForClose(session)
        }
        closeSession(toClose)
    }

    /** Keep closing resources counted against capacity until closeResource returns. */
    private fun markForClose(session: Session<T>): Session<T>? {
        if (active === session || session.leases != 0 || session.closing) return null
        session.closing = true
        return session
    }

    private fun closeSession(session: Session<T>?) {
        if (session == null) return
        try {
            closeResource(session.resource)
        } catch (_: Exception) {
            // A close failure must not corrupt pool accounting or block other releases.
            // Fatal Errors still propagate after the session is removed below.
        } finally {
            synchronized(lock) { sessions.remove(session) }
        }
    }
}
