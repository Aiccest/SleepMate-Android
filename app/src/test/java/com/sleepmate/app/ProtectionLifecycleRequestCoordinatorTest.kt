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
    fun recoveryNoticeIsBlockedWhileStopIsPendingEvenIfStoredChoiceStillReadsEnabled() {
        val coordinator = ProtectionLifecycleRequestCoordinator()

        coordinator.markStopPending()

        assertFalse(coordinator.shouldRestore(desiredEnabled = true))
        assertFalse(coordinator.shouldRestore(desiredEnabled = false))

        coordinator.clearStopPending()

        assertTrue(coordinator.shouldRestore(desiredEnabled = true))
    }

    @Test
    fun explicitNewStartClearsStopGateBeforeItsDelivery() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        coordinator.markStopPending()
        coordinator.beginExplicitStart()
        val requestId = coordinator.tryMarkPending()
        assertNotNull(requestId)
        var foregroundStarted = false

        val accepted = coordinator.acceptStartDelivery(requestId, desiredEnabled = { true }) {
            foregroundStarted = true
        }

        assertTrue(accepted)
        assertTrue(foregroundStarted)
        assertFalse(coordinator.isStopPending())
        assertFalse(coordinator.isPending())
        assertTrue(coordinator.shouldSkipStart(isReconcile = false, running = true))
    }

    @Test
    fun staleStartDeliveryIsRejectedAndDoesNotReleaseStopGate() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        coordinator.markStopPending()
        val requestId = coordinator.tryMarkPending()
        assertNotNull(requestId)
        var foregroundStarted = false

        val accepted = coordinator.acceptStartDelivery(requestId, desiredEnabled = { false }) {
            foregroundStarted = true
        }

        assertFalse(accepted)
        assertFalse(foregroundStarted)
        assertTrue(coordinator.isStopPending())
        assertFalse(coordinator.isPending())
    }

    @Test
    fun heldExperimentStartMayRunDuringStopGateWithoutClearingIt() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        coordinator.acquireExperimentHolder("experiment-page")
        coordinator.markStopPending()
        val requestId = coordinator.tryMarkPending()
        assertNotNull(requestId)
        var foregroundStarted = false

        val accepted = coordinator.acceptStartDelivery(
            requestId,
            desiredEnabled = { coordinator.hasExperimentHolders() },
            allowWhenStopPending = true
        ) {
            foregroundStarted = true
        }

        assertTrue(accepted)
        assertTrue(foregroundStarted)
        assertTrue(coordinator.isStopPending())
        assertTrue(coordinator.hasExperimentHolders())
    }

    @Test
    fun experimentStartIsRejectedDuringStopGateAfterLastHolderWasReleased() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        coordinator.acquireExperimentHolder("experiment-page")
        coordinator.markStopPending()
        val requestId = coordinator.tryMarkPending()
        assertNotNull(requestId)
        coordinator.releaseExperimentHolder("experiment-page")
        var foregroundStarted = false

        val accepted = coordinator.acceptStartDelivery(
            requestId,
            desiredEnabled = { coordinator.hasExperimentHolders() },
            allowWhenStopPending = true
        ) {
            foregroundStarted = true
        }

        assertFalse(accepted)
        assertFalse(foregroundStarted)
        assertFalse(coordinator.hasExperimentHolders())
        assertTrue(coordinator.isStopPending())
    }

    @Test
    fun formalStartRemainsBlockedDuringStopGateEvenWhenExperimentHolderExists() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        coordinator.acquireExperimentHolder("experiment-page")
        coordinator.markStopPending()
        val requestId = coordinator.tryMarkPending()
        assertNotNull(requestId)
        var foregroundStarted = false

        val accepted = coordinator.acceptStartDelivery(
            requestId,
            desiredEnabled = { true }
        ) {
            foregroundStarted = true
        }

        assertFalse(accepted)
        assertFalse(foregroundStarted)
        assertTrue(coordinator.isStopPending())
    }

    @Test
    fun staleQueuedStartCannotUndoStopWhenDesiredStateWriteFailed() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        coordinator.markStopPending()
        val oldRequestId = coordinator.tryMarkPending()
        assertNotNull(oldRequestId)
        coordinator.clear()

        var foregroundStarted = false
        val accepted = coordinator.acceptStartDelivery(
            oldRequestId,
            desiredEnabled = { true } // failed stop persistence left the old value enabled
        ) {
            foregroundStarted = true
        }

        assertFalse(accepted)
        assertFalse(foregroundStarted)
        assertTrue(coordinator.isStopPending())
        assertFalse(coordinator.isPending())
        assertFalse(coordinator.shouldRestore(desiredEnabled = true))
    }

    @Test
    fun recoveryDeliveryCannotClearStopGateAfterPersistenceFailure() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        coordinator.markStopPending()
        val recoveryRequest = coordinator.tryMarkPending()
        assertNotNull(recoveryRequest)

        val accepted = coordinator.acceptStartDelivery(
            recoveryRequest,
            desiredEnabled = { true }
        ) {
            throw AssertionError("A recovery delivery must not start after explicit stop")
        }

        assertFalse(accepted)
        assertTrue(coordinator.isStopPending())
        assertFalse(coordinator.shouldRestore(desiredEnabled = true))
    }

    @Test
    fun failedForegroundTransitionPropagatesAndStillClearsDeliveredToken() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        coordinator.markStopPending()
        coordinator.beginExplicitStart()
        val requestId = coordinator.tryMarkPending()
        assertNotNull(requestId)

        try {
            coordinator.acceptStartDelivery(requestId, desiredEnabled = { true }) {
                throw IllegalStateException("foreground rejected")
            }
            throw AssertionError("Expected foreground startup failure")
        } catch (expected: IllegalStateException) {
            assertTrue(expected.message == "foreground rejected")
        }

        assertFalse(coordinator.isStopPending())
        assertFalse(coordinator.isPending())
    }

    @Test
    fun reconcileOnlyRunsForAnAlreadyRunningService() {
        val coordinator = ProtectionLifecycleRequestCoordinator()

        assertTrue(coordinator.shouldSkipStart(isReconcile = true, running = false))
        assertFalse(coordinator.shouldSkipStart(isReconcile = true, running = true))
        assertFalse(coordinator.shouldSkipStart(isReconcile = false, running = false))
    }

    @Test
    fun explicitRestartAfterStopIsNotSkippedWhileOldServiceStillReportsRunning() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        coordinator.markStopPending()

        // Capture this before beginExplicitStart clears the stop gate.
        val restartingAfterStop = coordinator.isStopPending()
        coordinator.beginExplicitStart()

        assertTrue(restartingAfterStop)
        assertFalse(
            coordinator.shouldSkipStart(
                isReconcile = false,
                running = true,
                explicitRestartAfterStop = restartingAfterStop
            )
        )
        assertFalse(coordinator.isStopPending())
    }

    @Test
    fun staleDeliveryCannotClearNewRequestAfterStopClearsPendingGate() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        val oldRequest = coordinator.tryMarkPending()
        assertNotNull(oldRequest)

        coordinator.clear()
        val newRequest = coordinator.tryMarkPending()
        assertNotNull(newRequest)
        assertTrue(oldRequest != newRequest)

        coordinator.clearDelivered(oldRequest)

        assertTrue(coordinator.isPending())
        assertNull(coordinator.tryMarkPending())

        coordinator.clearDelivered(newRequest)
        assertFalse(coordinator.isPending())
    }

    @Test
    fun concurrentStartRequestsAdmitOnlyOnePendingRequest() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        val ready = CountDownLatch(32)
        val start = CountDownLatch(1)
        val admitted = AtomicInteger(0)
        val workers = List(32) {
            Thread {
                ready.countDown()
                start.await()
                if (coordinator.tryMarkPending() != null) admitted.incrementAndGet()
            }.apply { start() }
        }

        ready.await()
        start.countDown()
        workers.forEach { it.join() }

        assertTrue(admitted.get() == 1)
        assertTrue(coordinator.isPending())
    }

    @Test
    fun experimentHolderKeepsServiceAliveWithoutChangingProtectionIntent() {
        val coordinator = ProtectionLifecycleRequestCoordinator()

        assertFalse(coordinator.shouldKeepService(protectionDesired = false))
        assertTrue(coordinator.acquireExperimentHolder("screen-1"))
        assertTrue(coordinator.shouldKeepService(protectionDesired = false))
        assertTrue(coordinator.hasExperimentHolders())
        assertTrue(coordinator.shouldKeepService(protectionDesired = true))

        assertTrue(coordinator.releaseExperimentHolder("screen-1"))
        assertFalse(coordinator.hasExperimentHolders())
        assertFalse(coordinator.shouldKeepService(protectionDesired = false))
        assertTrue(coordinator.shouldKeepService(protectionDesired = true))
    }

    @Test
    fun experimentHolderAcquireAndReleaseAreIdempotent() {
        val coordinator = ProtectionLifecycleRequestCoordinator()

        assertTrue(coordinator.acquireExperimentHolder("stable-token"))
        assertFalse(coordinator.acquireExperimentHolder("stable-token"))
        assertTrue(coordinator.experimentHolderCount() == 1)

        assertTrue(coordinator.releaseExperimentHolder("stable-token"))
        assertFalse(coordinator.releaseExperimentHolder("stable-token"))
        assertTrue(coordinator.experimentHolderCount() == 0)
    }

    @Test
    fun releasingOneExperimentDoesNotReleaseAnotherOrFormalProtection() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        coordinator.acquireExperimentHolder("page-a")
        coordinator.acquireExperimentHolder("page-b")

        assertTrue(coordinator.releaseExperimentHolder("page-a"))
        assertTrue(coordinator.shouldKeepService(protectionDesired = false))
        assertTrue(coordinator.experimentHolderCount() == 1)

        assertTrue(coordinator.releaseExperimentHolder("page-b"))
        assertFalse(coordinator.shouldKeepService(protectionDesired = false))
        assertTrue(coordinator.shouldKeepService(protectionDesired = true))
    }

    @Test
    fun delayedExperimentStartIsRejectedAfterItsLastHolderIsReleased() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        coordinator.acquireExperimentHolder("experiment-page")
        val requestId = coordinator.tryMarkPending()
        assertNotNull(requestId)
        coordinator.releaseExperimentHolder("experiment-page")

        var foregroundStarted = false
        val accepted = coordinator.acceptStartDelivery(
            requestId,
            desiredEnabled = { coordinator.hasExperimentHolders() }
        ) {
            foregroundStarted = true
        }

        assertFalse(accepted)
        assertFalse(foregroundStarted)
        assertFalse(coordinator.hasExperimentHolders())
        assertFalse(coordinator.isPending())
    }

    @Test
    fun concurrentExperimentAcquiresKeepDistinctHolders() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        val ready = CountDownLatch(32)
        val start = CountDownLatch(1)
        val workers = List(32) { index ->
            Thread {
                ready.countDown()
                start.await()
                coordinator.acquireExperimentHolder("holder-$index")
            }.apply { start() }
        }

        ready.await()
        start.countDown()
        workers.forEach { it.join() }

        assertTrue(coordinator.experimentHolderCount() == 32)
        assertTrue(coordinator.shouldKeepService(protectionDesired = false))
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
    @Test
    fun reacquiringExperimentHolderDuringPendingStopAllowsReplacementServiceStart() {
        val coordinator = ProtectionLifecycleRequestCoordinator()
        coordinator.acquireExperimentHolder("old-binding")
        coordinator.releaseExperimentHolder("old-binding")
        coordinator.markStopPending()

        // Binding death releases the old page session, then Android requires
        // a fresh bind. The replacement holder must revive the service even
        // while stopService() for the old instance is still being processed.
        assertTrue(coordinator.acquireExperimentHolder("replacement-binding"))
        val requestId = coordinator.tryMarkPending()
        assertNotNull(requestId)
        var foregroundStarted = false

        val accepted = coordinator.acceptStartDelivery(
            requestId,
            desiredEnabled = { coordinator.hasExperimentHolders() },
            allowWhenStopPending = true
        ) {
            foregroundStarted = true
        }

        assertTrue(accepted)
        assertTrue(foregroundStarted)
        assertTrue(coordinator.hasExperimentHolders())
        assertTrue(coordinator.isStopPending())
    }

}
