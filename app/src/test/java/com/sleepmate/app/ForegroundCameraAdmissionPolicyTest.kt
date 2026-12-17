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
                targetAppForeground = true,
                keyguardLocked = false,
                protectionTriggered = false
            )
        )
    }

    @Test
    fun rejectsFramesWhenKeyguardIsShowingEvenIfForegroundSnapshotIsStale() {
        assertFalse(
            shouldAdmitForegroundCameraFrame(
                screenInteractive = true,
                targetAppForeground = true,
                keyguardLocked = true,
                protectionTriggered = false
            )
        )
    }

    @Test
    fun rejectsFramesWhenSelectedAppIsNotForegroundOrScreenIsOff() {
        assertFalse(shouldAdmitForegroundCameraFrame(true, false, false, false))
        assertFalse(shouldAdmitForegroundCameraFrame(false, true, false, false))
    }

    @Test
    fun rejectsFramesAfterProtectionHasAlreadyTriggered() {
        assertFalse(shouldAdmitForegroundCameraFrame(true, true, false, true))
    }
}
