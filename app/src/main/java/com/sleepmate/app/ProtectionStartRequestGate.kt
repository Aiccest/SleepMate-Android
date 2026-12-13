package com.sleepmate.app

import java.util.concurrent.atomic.AtomicBoolean

/**
 * Deduplicates service start requests until Android delivers the queued request
 * and the service has either accepted or rejected it.
 *
 * The gate deliberately remains closed while onStartCommand is establishing
 * foreground state; clearing it at callback entry permits duplicate requests
 * while the service still reports running=false.
 */
internal class ProtectionStartRequestGate {
    private val pending = AtomicBoolean(false)

    fun tryMarkPending(): Boolean = pending.compareAndSet(false, true)

    fun clear() {
        pending.set(false)
    }

    fun isPending(): Boolean = pending.get()
}
