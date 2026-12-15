package com.sleepmate.app

/**
 * Final synchronous gate for a device-admin lock request.
 * Call while holding the lifecycle request coordinator lock so explicit stop
 * cannot interleave between this decision and DevicePolicyManager.lockNow().
 */
internal fun shouldExecuteDeviceAdminLock(
    protectionJobActive: Boolean,
    screenInteractive: Boolean,
    deviceInteractive: Boolean,
    protectionDesired: Boolean,
    adminActive: Boolean
): Boolean =
    protectionJobActive &&
        screenInteractive &&
        deviceInteractive &&
        protectionDesired &&
        adminActive
