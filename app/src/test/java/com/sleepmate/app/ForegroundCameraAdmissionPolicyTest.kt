package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ForegroundCameraAdmissionPolicyTest {
    @Test
    fun admitsFramesOnlyForInteractiveUnlockedSelectedForegroundApp() {
        assertTrue(
            shouldAdmitForegroundCameraFrame(
                screenInteractive = true,
                deviceInteractive = true,
                targetAppForeground = true,
                keyguardLocked = false
            )
        )
    }

    @Test
    fun rejectsFramesWhenKeyguardIsShowingEvenIfForegroundSnapshotIsStale() {
        assertFalse(
            shouldAdmitForegroundCameraFrame(
                screenInteractive = true,
                deviceInteractive = true,
                targetAppForeground = true,
                keyguardLocked = true
            )
        )
    }

    @Test
    fun rejectsFramesWhenSelectedAppIsNotForegroundOrScreenIsOff() {
        assertFalse(shouldAdmitForegroundCameraFrame(true, true, false, false))
        assertFalse(shouldAdmitForegroundCameraFrame(false, true, true, false))
        assertFalse(shouldAdmitForegroundCameraFrame(true, false, true, false))
    }

}
