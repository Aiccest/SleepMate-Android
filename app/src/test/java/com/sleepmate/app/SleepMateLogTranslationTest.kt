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
        assertTrue(SleepMateLog.translateDiagnosticMessage("awakeAtWindowEnd").contains("检测窗口结束时已确认清醒"))
        assertTrue(SleepMateLog.translateDiagnosticMessage("imageNull").contains("图像为空"))
        assertTrue(
            SleepMateLog.translateDiagnosticMessage("open_frames_gte_unknown_frames")
                .contains("有效睁眼帧数不少于无法判断帧数")
        )
    }
}
