package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicInteger

class ProtectionStartRequestGateTest {
    @Test
    fun duplicateRequestsRemainBlockedUntilDeliveryIsFinished() {
        val gate = ProtectionStartRequestGate()

        assertTrue(gate.tryMarkPending())
        assertTrue(gate.isPending())
        assertFalse(gate.tryMarkPending())

        gate.clear()

        assertFalse(gate.isPending())
        assertTrue(gate.tryMarkPending())
    }

    @Test
    fun concurrentRequestsAdmitOnlyOnePendingStart() {
        val gate = ProtectionStartRequestGate()
        val ready = CountDownLatch(32)
        val start = CountDownLatch(1)
        val admitted = AtomicInteger(0)
        val workers = List(32) {
            Thread {
                ready.countDown()
                start.await()
                if (gate.tryMarkPending()) admitted.incrementAndGet()
            }.apply { start() }
        }

        ready.await()
        start.countDown()
        workers.forEach { it.join() }

        assertEquals(1, admitted.get())
        assertTrue(gate.isPending())
    }
}
