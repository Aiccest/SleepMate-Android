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

        assertTrue(gate.tryMarkPending("START"))
        assertTrue(gate.isPending())
        assertFalse(gate.tryMarkPending("START"))

        gate.clearDelivered("START")

        assertFalse(gate.isPending())
        assertTrue(gate.tryMarkPending("START"))
    }

    @Test
    fun staleStopDeliveryCannotClearNewerStartRequest() {
        val gate = ProtectionStartRequestGate()

        assertTrue(gate.tryMarkPending("START"))
        gate.clearDelivered("STOP")

        assertTrue(gate.isPending())
        assertFalse(gate.tryMarkPending("RECOVER"))
        gate.clearDelivered("START")
        assertFalse(gate.isPending())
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
                if (gate.tryMarkPending("START")) admitted.incrementAndGet()
            }.apply { start() }
        }

        ready.await()
        start.countDown()
        workers.forEach { it.join() }

        assertEquals(1, admitted.get())
        assertTrue(gate.isPending())
    }
}
