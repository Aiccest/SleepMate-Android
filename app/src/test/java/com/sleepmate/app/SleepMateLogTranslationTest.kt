package com.sleepmate.app

import org.junit.Assert.assertTrue
import org.junit.Test

class SleepMateLogTranslationTest {
    @Test
    fun cameraFrameClassAndActivityClassUseDifferentTranslations() {
        val camera = SleepMateLog.translateDiagnosticMessage("camera frame window class=OPEN")
        val activity = SleepMateLog.translateDiagnosticMessage(
            "前台Activity事件诊断 activityClass=com.example.ReaderActivity"
        )

        assertTrue(camera.contains("帧识别状态=双眼同时睁开"))
        assertTrue(activity.contains("页面类名=com.example.ReaderActivity"))
    }
}
