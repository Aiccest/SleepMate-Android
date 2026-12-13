package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicInteger

class ProtectionStartRequestGateTest {
    @Test
    fun duplicateRequestsRemainBlockedUntilDeliveryIsFinished() {
        val gate = ProtectionStartRequestGate()

        val first = gate.tryMarkPending("START")
        assertNotNull(first)
        assertTrue(gate.isPending())
        assertNull(gate.tryMarkPending("START"))

        gate.clearDelivered(first)

        assertFalse(gate.isPending())
        assertNotNull(gate.tryMarkPending("START"))
    }

    @Test
    fun staleDeliveryCannotClearNewerRequestWithSameAction() {
        val gate = ProtectionStartRequestGate()

        val oldRequest = gate.tryMarkPending("START")
        gate.clear()
        val newRequest = gate.tryMarkPending("START")

        assertNotEquals(oldRequest, newRequest)
        gate.clearDelivered(oldRequest)

        assertTrue(gate.isPending())
        assertNull(gate.tryMarkPending("RECOVER"))
        gate.clearDelivered(newRequest)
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
                if (gate.tryMarkPending("START") != null) admitted.incrementAndGet()
            }.apply { start() }
        }

        ready.await()
        start.countDown()
        workers.forEach { it.join() }

        assertEquals(1, admitted.get())
        assertTrue(gate.isPending())
    }
}
