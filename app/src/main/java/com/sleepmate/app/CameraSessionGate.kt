package com.sleepmate.app

import kotlinx.coroutines.sync.Mutex
import java.io.Closeable
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Serializes every CameraX owner in the process.
 *
 * Formal protection has priority by lifecycle: manual preview is only offered
 * while protection is stopped. If protection starts while a manual preview is
 * open, the UI tears the preview down and releases this gate before the next
 * formal camera window can bind.
 */
internal object CameraSessionGate {
    private val mutex = Mutex()

    suspend fun <T> withFormalOwner(block: suspend () -> T): T {
        mutex.lock()
        return try {
            block()
        } finally {
            mutex.unlock()
        }
    }

    fun tryAcquireManual(): Closeable? {
        if (!mutex.tryLock()) return null
        val released = AtomicBoolean(false)
        return Closeable {
            if (released.compareAndSet(false, true)) {
                mutex.unlock()
            }
        }
    }
}
