package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TaskRemovalRecoveryPolicyTest {
    @Test
    fun requestsRecoveryWhenProtectionIsDesiredButServiceIsNotRunning() {
        assertTrue(shouldRequestTaskRemovalRecovery(protectionDesired = true, serviceRunning = false))
    }

    @Test
    fun doesNotRestartWhenProtectionWasExplicitlyDisabled() {
        assertFalse(shouldRequestTaskRemovalRecovery(protectionDesired = false, serviceRunning = false))
    }

    @Test
    fun doesNotDuplicateRecoveryForAnAlreadyRunningService() {
        assertFalse(shouldRequestTaskRemovalRecovery(protectionDesired = true, serviceRunning = true))
    }

    @Test
    fun doesNotRestartWhenProtectionIsDisabledAndServiceIsRunning() {
        assertFalse(shouldRequestTaskRemovalRecovery(protectionDesired = false, serviceRunning = true))
    }
}
