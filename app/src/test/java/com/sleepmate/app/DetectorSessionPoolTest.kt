package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import com.google.android.gms.tasks.TaskCompletionSource
import java.util.concurrent.Executor

class DetectorSessionPoolTest {
    private class FakeDetector : AutoCloseable {
        var closeCount = 0
        override fun close() { closeCount++ }
    }

    @Test
    fun retiredSessionStaysAliveUntilItsLastLeaseIsReleased() {
        val pool = DetectorSessionPool<FakeDetector>(maxSessions = 2)
        val old = FakeDetector()
        val oldLease = pool.acquireOrCreate { old }!!
        pool.retireActive()

        assertEquals(0, old.closeCount)
        assertEquals(1, pool.trackedSessionCount())

        val new = FakeDetector()
        val newLease = pool.acquireOrCreate { new }!!
        assertSame(new, newLease.resource)
        assertEquals(2, pool.trackedSessionCount())

        oldLease.close()
        oldLease.close()
        assertEquals(1, old.closeCount)
        assertEquals(1, pool.trackedSessionCount())

        newLease.close()
        pool.closeAll()
        assertEquals(1, new.closeCount)
        assertEquals(0, pool.trackedSessionCount())
    }

    @Test
    fun oldCompletionReleasesOnlyItsOwnSession() {
        val pool = DetectorSessionPool<FakeDetector>(maxSessions = 2)
        val old = FakeDetector()
        val oldLease = pool.acquireOrCreate { old }!!
        pool.retireActive()
        val current = FakeDetector()
        val currentLease = pool.acquireOrCreate { current }!!

        oldLease.close()
        assertEquals(1, old.closeCount)
        assertEquals(0, current.closeCount)
        assertSame(current, currentLease.resource)
        currentLease.close()
    }

    @Test
    fun lateRetiredResetCompletionCannotCloseReplacementSession() {
        val pool = DetectorSessionPool<FakeDetector>(maxSessions = 2)
        val old = FakeDetector()
        val oldFrameLease = pool.acquireOrCreate { old }!!
        val oldResetLease = pool.acquireActive()!!
        val oldResetTask = TaskCompletionSource<Void>()
        oldResetTask.task.addOnCompleteListener(Executor { it.run() }) {
            oldResetLease.close()
        }

        // Simulate the camera-window reset timeout: retire the old core while
        // both its frame and reset task still own leases.
        pool.retireActive()
        val replacement = FakeDetector()
        val replacementLease = pool.acquireOrCreate { replacement }!!

        oldResetTask.setResult(null)

        // The late reset completion releases only its own lease. The old frame
        // still pins the retired detector, and the replacement remains active.
        assertEquals(0, old.closeCount)
        assertEquals(0, replacement.closeCount)
        assertSame(replacement, replacementLease.resource)

        oldFrameLease.close()
        assertEquals(1, old.closeCount)
        assertEquals(0, replacement.closeCount)

        replacementLease.close()
        pool.closeAll()
        assertEquals(1, replacement.closeCount)
    }

    @Test
    fun serviceCloseDefersEverySessionUntilItsOwnTasksBecomeTerminal() {
        val pool = DetectorSessionPool<FakeDetector>(maxSessions = 2)
        val old = FakeDetector()
        val oldLease = pool.acquireOrCreate { old }!!
        val oldTask = TaskCompletionSource<Void>()
        oldTask.task.addOnCompleteListener(Executor { it.run() }) { oldLease.close() }
        pool.retireActive()

        val current = FakeDetector()
        val currentLease = pool.acquireOrCreate { current }!!
        val currentTask = TaskCompletionSource<Void>()
        currentTask.task.addOnCompleteListener(Executor { it.run() }) { currentLease.close() }

        // Service teardown forbids further acquisition but cannot close either
        // detector while its corresponding ML Kit task is still outstanding.
        pool.closeAll()
        assertNull(pool.acquireOrCreate { FakeDetector() })
        assertEquals(0, old.closeCount)
        assertEquals(0, current.closeCount)

        oldTask.setResult(null)
        assertEquals(1, old.closeCount)
        assertEquals(0, current.closeCount)

        currentTask.setException(IllegalStateException("simulated ML Kit failure"))
        assertEquals(1, current.closeCount)
        assertEquals(0, pool.trackedSessionCount())
    }

    @Test
    fun capacityPreventsUnboundedReplacementWhenRetiredTaskHangs() {
        val pool = DetectorSessionPool<FakeDetector>(maxSessions = 2)
        val oldLease = pool.acquireOrCreate { FakeDetector() }!!
        pool.retireActive()

        val currentLease = pool.acquireOrCreate { FakeDetector() }!!
        pool.retireActive()

        assertNull(pool.acquireOrCreate { FakeDetector() })
        assertEquals(2, pool.trackedSessionCount())

        oldLease.close()
        val replacement = pool.acquireOrCreate { FakeDetector() }
        assertNotNull(replacement)
        replacement!!.close()
        currentLease.close()
        pool.closeAll()
    }

    @Test
    fun closingResourceContinuesToConsumeCapacityUntilCloseReturns() {
        val closeStarted = java.util.concurrent.CountDownLatch(1)
        val allowCloseToFinish = java.util.concurrent.CountDownLatch(1)
        val pool = DetectorSessionPool<AutoCloseable>(maxSessions = 1) {
            closeStarted.countDown()
            allowCloseToFinish.await()
        }
        val lease = pool.acquireOrCreate { AutoCloseable {} }!!
        lease.close()

        val retireThread = Thread { pool.retireActive() }
        retireThread.start()
        assertTrue(closeStarted.await(2, java.util.concurrent.TimeUnit.SECONDS))

        assertNull(pool.acquireOrCreate { AutoCloseable {} })
        assertEquals(1, pool.trackedSessionCount())

        allowCloseToFinish.countDown()
        retireThread.join(2000)
        assertTrue(!retireThread.isAlive)

        val replacement = pool.acquireOrCreate { AutoCloseable {} }
        assertNotNull(replacement)
        replacement!!.close()
        pool.closeAll()
    }

    @Test
    fun fatalCloseFailureIsNotSwallowedAndStillReleasesPoolCapacity() {
        val pool = DetectorSessionPool<AutoCloseable>(maxSessions = 1) {
            throw AssertionError("fatal close failure")
        }
        val lease = pool.acquireOrCreate { AutoCloseable {} }!!

        try {
            pool.retireActive()
            lease.close()
            throw AssertionError("Expected fatal close failure")
        } catch (expected: AssertionError) {
            assertEquals("fatal close failure", expected.message)
        }

        assertEquals(0, pool.trackedSessionCount())
    }

    @Test
    fun closeAllPreventsNewSessionsButDefersClosingLeasedResources() {
        val pool = DetectorSessionPool<FakeDetector>(maxSessions = 2)
        val detector = FakeDetector()
        val lease = pool.acquireOrCreate { detector }!!
        pool.closeAll()

        assertEquals(0, detector.closeCount)
        assertNull(pool.acquireOrCreate { FakeDetector() })

        lease.close()
        assertEquals(1, detector.closeCount)
        assertTrue(pool.trackedSessionCount() == 0)
    }
}
