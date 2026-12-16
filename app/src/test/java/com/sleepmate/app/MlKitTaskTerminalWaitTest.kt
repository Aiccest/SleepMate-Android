package com.sleepmate.app

import com.google.android.gms.tasks.TaskCompletionSource
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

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
}
