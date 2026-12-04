package com.sleepmate.app

import android.app.AppOpsManager
import android.os.Build

/**
 * Checks an app-op for this process without using the deprecated API on
 * Android 10+. The supplied UID/package pair is always this app's own.
 */
@Suppress("DEPRECATION")
internal fun isAppOpAllowedCompat(
    appOps: AppOpsManager,
    operation: String,
    uid: Int,
    packageName: String
): Boolean {
    val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        appOps.unsafeCheckOpNoThrow(operation, uid, packageName)
    } else {
        appOps.checkOpNoThrow(operation, uid, packageName)
    }
    return mode == AppOpsManager.MODE_ALLOWED
}
