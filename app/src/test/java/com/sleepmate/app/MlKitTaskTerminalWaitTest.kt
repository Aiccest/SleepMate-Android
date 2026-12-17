package com.sleepmate.app

import com.google.android.gms.tasks.TaskCompletionSource
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

class MlKitTaskTerminalWaitTest {
    @Test
    fun listenerRegistrationFailureDoesNotBlockCallerAndWaitsForUnderlyingTask() {
        val source = TaskCompletionSource<Void>()
        val callbackCount = AtomicInteger(0)
        val callbackFinished = CountDownLatch(1)
        val observedSuccess = AtomicBoolean(false)

        val registrationFailure = registerTerminalListenerOrDispatchWaiter(
            task = source.task,
            registerListener = { _ -> throw IllegalStateException("listener registration failed") },
            onComplete = { completed ->
                callbackCount.incrementAndGet()
                observedSuccess.set(completed.isSuccessful)
                callbackFinished.countDown()
            }
        )

        assertTrue(registrationFailure is IllegalStateException)
        assertEquals(0, callbackCount.get())
        source.setResult(null)
        assertTrue(callbackFinished.await(2, TimeUnit.SECONDS))
        assertTrue(observedSuccess.get())
        assertEquals(1, callbackCount.get())
    }

    @Test
    fun listenerRegistrationFailurePreservesUnderlyingTaskFailure() {
        val source = TaskCompletionSource<Void>()
        source.setException(IllegalStateException("underlying reset failed"))
        val callbackCount = AtomicInteger(0)
        val callbackFinished = CountDownLatch(1)
        val observedFailure = AtomicBoolean(false)

        val registrationFailure = registerTerminalListenerOrDispatchWaiter(
            task = source.task,
            registerListener = { _ -> throw IllegalStateException("listener registration failed") },
            onComplete = { completed ->
                callbackCount.incrementAndGet()
                observedFailure.set(!completed.isSuccessful && completed.exception != null)
                callbackFinished.countDown()
            }
        )

        assertTrue(registrationFailure is IllegalStateException)
        assertTrue(callbackFinished.await(2, TimeUnit.SECONDS))
        assertTrue(observedFailure.get())
        assertEquals(1, callbackCount.get())
    }

    @Test
    fun listenerAlreadyInvokedBeforeRegistrationThrowsIsHandledOnlyOnce() {
        val source = TaskCompletionSource<Void>()
        source.setResult(null)
        val callbackCount = AtomicInteger(0)

        val registrationFailure = registerTerminalListenerOrDispatchWaiter(
            task = source.task,
            registerListener = { listener ->
                listener(source.task)
                throw IllegalStateException("registration failed after callback")
            },
            onComplete = { callbackCount.incrementAndGet() },
            dispatchWaiter = { wait ->
                wait()
                true
            }
        )

        assertTrue(registrationFailure is IllegalStateException)
        assertEquals(1, callbackCount.get())
    }

    @Test
    fun waiterStartFailureRetainsCompletionOwnership() {
        val source = TaskCompletionSource<Void>()
        val callbackCount = AtomicInteger(0)

        val registrationFailure = registerTerminalListenerOrDispatchWaiter(
            task = source.task,
            registerListener = { _ -> throw IllegalStateException("listener registration failed") },
            onComplete = { callbackCount.incrementAndGet() },
            dispatchWaiter = { false }
        )

        assertTrue(registrationFailure is IllegalStateException)
        assertFalse(source.task.isComplete)
        assertEquals(0, callbackCount.get())
        source.setResult(null)
        assertTrue(source.task.isSuccessful)
        assertEquals(0, callbackCount.get())
    }
}
