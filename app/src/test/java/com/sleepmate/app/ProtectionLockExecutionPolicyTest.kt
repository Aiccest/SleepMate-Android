package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ProtectionLockExecutionPolicyTest {
    @Test
    fun lockRequiresEveryFinalExecutionCondition() {
        assertTrue(
            shouldExecuteDeviceAdminLock(
                protectionJobActive = true,
                screenInteractive = true,
                deviceInteractive = true,
                protectionDesired = true,
                keyguardUnlocked = true,
                adminActive = true
            )
        )
    }

    @Test
    fun canceledProtectionJobCannotLock() = assertRejected(protectionJobActive = false)

    @Test
    fun screenOffBroadcastCannotLock() = assertRejected(screenInteractive = false)

    @Test
    fun nonInteractiveDeviceCannotLock() = assertRejected(deviceInteractive = false)

    @Test
    fun explicitStopCannotLock() = assertRejected(protectionDesired = false)

    @Test
    fun revokedDeviceAdminCannotLock() = assertRejected(adminActive = false)

    @Test
    fun lockedKeyguardCannotTriggerDeviceAdminLock() = assertRejected(keyguardUnlocked = false)

    @Test
    fun pendingExplicitStopBlocksLockEvenWhenPreferenceRollbackLeavesEnabled() =
        assertRejected(stopPending = true)

    @Test
    fun committedProtectionActionRequiresEveryStopAndDeviceGate() {
        assertTrue(
            shouldExecuteProtectionAction(
                protectionJobActive = true,
                screenInteractive = true,
                deviceInteractive = true,
                protectionDesired = true,
                keyguardUnlocked = true
            )
        )
        assertFalse(
            shouldExecuteProtectionAction(
                protectionJobActive = true,
                screenInteractive = true,
                deviceInteractive = true,
                protectionDesired = false,
                keyguardUnlocked = true
            )
        )
        assertFalse(
            shouldExecuteProtectionAction(
                protectionJobActive = false,
                screenInteractive = true,
                deviceInteractive = true,
                protectionDesired = true,
                keyguardUnlocked = true
            )
        )
        assertFalse(
            shouldExecuteProtectionAction(
                protectionJobActive = true,
                screenInteractive = false,
                deviceInteractive = true,
                protectionDesired = true,
                keyguardUnlocked = true
            )
        )
        assertFalse(
            shouldExecuteProtectionAction(
                protectionJobActive = true,
                screenInteractive = true,
                deviceInteractive = false,
                protectionDesired = true,
                keyguardUnlocked = true
            )
        )
        assertFalse(
            shouldExecuteProtectionAction(
                protectionJobActive = true,
                screenInteractive = true,
                deviceInteractive = true,
                protectionDesired = true,
                keyguardUnlocked = false
            )
        )
    }

    private fun assertRejected(
        protectionJobActive: Boolean = true,
        screenInteractive: Boolean = true,
        deviceInteractive: Boolean = true,
        protectionDesired: Boolean = true,
        keyguardUnlocked: Boolean = true,
        adminActive: Boolean = true,
        stopPending: Boolean = false
    ) {
        assertFalse(
            shouldExecuteDeviceAdminLock(
                protectionJobActive,
                screenInteractive,
                deviceInteractive,
                protectionDesired,
                keyguardUnlocked,
                adminActive,
                stopPending
            )
        )
    }
}
