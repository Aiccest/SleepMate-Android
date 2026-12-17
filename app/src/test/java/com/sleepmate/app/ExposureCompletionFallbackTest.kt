package com.sleepmate.app

import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

class ExposureCompletionFallbackTest {
    @Test
    fun waiterRunsOffCallerThreadOnDedicatedWorker() {
        val callerThread = Thread.currentThread().name
        val completed = CountDownLatch(1)
        val executionThread = AtomicReference<String>()

        ExposureCompletionFallback.dispatch(
            Runnable {
                executionThread.set(Thread.currentThread().name)
                completed.countDown()
            }
        )

        assertTrue("fallback waiter did not run", completed.await(2, TimeUnit.SECONDS))
        assertNotEquals(callerThread, executionThread.get())
        assertTrue(executionThread.get().startsWith("SleepMate-exposure-completion-fallback"))
    }

    @Test
    fun fallbackWaiterUsesDaemonThread() {
        val completed = CountDownLatch(1)
        val daemon = AtomicBoolean(false)

        ExposureCompletionFallback.dispatch(
            Runnable {
                daemon.set(Thread.currentThread().isDaemon)
                completed.countDown()
            }
        )

        assertTrue("fallback waiter did not run", completed.await(2, TimeUnit.SECONDS))
        assertTrue("fallback waiter must not keep the process alive", daemon.get())
    }
}
