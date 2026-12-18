package com.sleepmate.app

/**
 * A pre-recreation non-target RESUMED record is not proof that the user left
 * the selected app during this service instance's recovery.
 *
 * A selected-app record remains usable: it can represent the selected Activity
 * that was already visible when Android recreated the service.
 */
internal fun shouldDeferRecoveredNonTargetForeground(
    isServiceRecovery: Boolean,
    selectedAppResumed: Boolean,
    latestResumedEventTimestamp: Long,
    serviceCreatedAtWallTimeMs: Long
): Boolean =
    isServiceRecovery &&
        !selectedAppResumed &&
        latestResumedEventTimestamp < serviceCreatedAtWallTimeMs
