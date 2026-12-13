package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicInteger

class ProtectionLifecycleRequestCoordinatorTest {
    @Test
    fun restoreIsBlockedWhileStopIsPendingEvenIfStoredChoiceStillReadsEnabled() {
        val coordinator = ProtectionLifecycleRequestCoordinator()

        coordinator.markStopPending()

        assertFalse(coordinator.shouldRestore(desiredEnabled = true))
        assertFalse(coordinator.shouldRestore(desiredEnabled = false))

        coordinator.clearStopPending()

        assertTrue(coordinator.shouldRestore(desiredEnabled = true))
        assertFalse(coordinator.shouldRestore(desiredEnabled = false))
    }

    @Test
    fun explicitStartCanBeQueuedWhileStopIsPendingAndAcceptedStartClearsStopGate() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        coordinator.markStopPending()

        // A regular duplicate start is suppressed while running, except when a
        // stop is pending: the explicit start must be allowed to supersede it.
        assertFalse(coordinator.shouldSkipStart(isReconcile = false, running = true))
        assertTrue(coordinator.shouldSkipStart(isReconcile = false, running = true).not().not())
        assertFalse(coordinator.isStopPending().not())

        val requestId = coordinator.tryMarkPending("START")
        assertNotNull(requestId)
        assertTrue(coordinator.isPending())

        // This is the same transition performed by onStartCommand after it has
        // re-read the persisted desired state and accepted the foreground start.
        coordinator.withLock {
            coordinator.clearStopPending()
            coordinator.clearDelivered(requestId)
        }

        assertFalse(coordinator.isStopPending())
        assertFalse(coordinator.isPending())
        assertTrue(coordinator.shouldSkipStart(isReconcile = false, running = true))
    }

    @Test
    fun reconcileOnlyRunsForAnAlreadyRunningService() {
        val coordinator = ProtectionLifecycleRequestCoordinator()

        assertTrue(coordinator.shouldSkipStart(isReconcile = true, running = false))
        assertFalse(coordinator.shouldSkipStart(isReconcile = true, running = true))
        assertFalse(coordinator.shouldSkipStart(isReconcile = false, running = false))
    }

    @Test
    fun staleDeliveryCannotClearNewRequestAfterStopClearsPendingGate() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        val oldRequest = coordinator.tryMarkPending("START")
        assertNotNull(oldRequest)

        coordinator.clear()
        val newRequest = coordinator.tryMarkPending("START")
        assertNotNull(newRequest)
        assertTrue(oldRequest != newRequest)

        coordinator.clearDelivered(oldRequest)

        assertTrue(coordinator.isPending())
        assertNull(coordinator.tryMarkPending("RECOVER"))

        coordinator.clearDelivered(newRequest)
        assertFalse(coordinator.isPending())
    }

    @Test
    fun serializedLifecycleOperationsNeverOverlap() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        val ready = CountDownLatch(24)
        val start = CountDownLatch(1)
        val active = AtomicInteger(0)
        val maxActive = AtomicInteger(0)
        val workers = List(24) {
            Thread {
                ready.countDown()
                start.await()
                coordinator.withLock {
                    val now = active.incrementAndGet()
                    maxActive.updateAndGet { previous -> maxOf(previous, now) }
                    Thread.yield()
                    active.decrementAndGet()
                }
            }.apply { start() }
        }

        ready.await()
        start.countDown()
        workers.forEach { it.join() }

        assertTrue(maxActive.get() == 1)
    }
}
