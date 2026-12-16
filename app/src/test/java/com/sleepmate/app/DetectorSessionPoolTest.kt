package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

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
        assertEquals(1, pool.activeSessionCount())

        val new = FakeDetector()
        val newLease = pool.acquireOrCreate { new }!!
        assertSame(new, newLease.resource)
        assertEquals(2, pool.activeSessionCount())

        oldLease.close()
        oldLease.close()
        assertEquals(1, old.closeCount)
        assertEquals(1, pool.activeSessionCount())

        newLease.close()
        pool.closeAll()
        assertEquals(1, new.closeCount)
        assertEquals(0, pool.activeSessionCount())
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
    fun capacityPreventsUnboundedReplacementWhenRetiredTaskHangs() {
        val pool = DetectorSessionPool<FakeDetector>(maxSessions = 2)
        val oldLease = pool.acquireOrCreate { FakeDetector() }!!
        pool.retireActive()

        val currentLease = pool.acquireOrCreate { FakeDetector() }!!
        pool.retireActive()

        assertNull(pool.acquireOrCreate { FakeDetector() })
        assertEquals(2, pool.activeSessionCount())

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
        assertEquals(1, pool.activeSessionCount())

        allowCloseToFinish.countDown()
        retireThread.join(2000)
        assertTrue(!retireThread.isAlive)

        val replacement = pool.acquireOrCreate { AutoCloseable {} }
        assertNotNull(replacement)
        replacement!!.close()
        pool.closeAll()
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
        assertTrue(pool.activeSessionCount() == 0)
    }
}
