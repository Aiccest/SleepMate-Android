package com.sleepmate.app

/**
 * A removed launcher task must not end protection when the user still wants it
 * enabled and the service has not successfully entered its running state.
 */
internal fun shouldRequestTaskRemovalRecovery(
    protectionDesired: Boolean,
    serviceRunning: Boolean
): Boolean = protectionDesired && !serviceRunning
