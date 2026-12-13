package com.sleepmate.app

import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class ExposureCompletionFallbackTest {
    @Test
    fun rejectedExecutorRunsWaiterOffCallerThread() {
        val callerThread = Thread.currentThread().name
        val completed = CountDownLatch(1)
        val executionThread = AtomicReference<String>()

        ExposureCompletionFallback.dispatch(
            Executor { throw RejectedExecutionException("closed") },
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
    fun acceptedExecutorReceivesTaskDirectly() {
        val callerThread = Thread.currentThread().name
        val executionThread = AtomicReference<String>()
        val completed = CountDownLatch(1)

        ExposureCompletionFallback.dispatch(
            Executor { task -> task.run() },
            Runnable {
                executionThread.set(Thread.currentThread().name)
                completed.countDown()
            }
        )

        assertTrue(completed.await(2, TimeUnit.SECONDS))
        assertTrue(executionThread.get() == callerThread)
    }
}
