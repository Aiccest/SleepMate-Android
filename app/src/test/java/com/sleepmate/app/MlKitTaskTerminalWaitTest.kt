package com.sleepmate.app

import com.google.android.gms.tasks.TaskCompletionSource
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class MlKitTaskTerminalWaitTest {
    @Test
    fun interruptedWaitStillHoldsOwnershipUntilTaskIsTerminal() {
        val source = TaskCompletionSource<Void>()
        val returned = CountDownLatch(1)
        val interruptRestored = AtomicBoolean(false)
        val waiter = Thread {
            awaitMlKitTaskTerminal(source.task)
            interruptRestored.set(Thread.currentThread().isInterrupted)
            returned.countDown()
        }

        waiter.start()
        waiter.interrupt()

        // Interruption must not be mistaken for ML Kit task completion.
        assertFalse(returned.await(100, TimeUnit.MILLISECONDS))

        source.setResult(null)
        assertTrue(returned.await(2, TimeUnit.SECONDS))
        waiter.join(2_000)

        assertFalse(waiter.isAlive)
        assertTrue(interruptRestored.get())
    }

    @Test
    fun inFlightCompletionAccountingCallbackRunsOnlyOnce() {
        val callbackCount = AtomicInteger(0)
        val finishInFlightOnce = onceCallback { callbackCount.incrementAndGet() }

        finishInFlightOnce()
        finishInFlightOnce()

        assertTrue(callbackCount.get() == 1)
    }

    @Test
    fun inFlightCompletionCallbackIsSafeWhenInvokedConcurrently() {
        val callbackCount = AtomicInteger(0)
        val finishInFlightOnce = onceCallback { callbackCount.incrementAndGet() }
        val start = CountDownLatch(1)
        val finished = CountDownLatch(2)
        val first = Thread {
            start.await()
            finishInFlightOnce()
            finished.countDown()
        }
        val second = Thread {
            start.await()
            finishInFlightOnce()
            finished.countDown()
        }

        first.start()
        second.start()
        start.countDown()

        assertTrue(finished.await(2, TimeUnit.SECONDS))
        first.join(2_000)
        second.join(2_000)
        assertTrue(callbackCount.get() == 1)
    }
}
