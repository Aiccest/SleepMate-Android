package com.sleepmate.app

import org.junit.Assert.assertTrue
import org.junit.Test

class SleepMateLogTranslationTest {
    @Test
    fun foregroundRuntimeLabelsAreTranslatedWithoutChangingExceptionPayload() {
        val translated = SleepMateLog.translateDiagnosticMessage(
            "foreground=true action=RECOVER error=IllegalStateException: sample"
        )

        assertTrue(translated.contains("前台=是"))
        assertTrue(translated.contains("启动动作=恢复"))
        assertTrue(translated.contains("error=IllegalStateException: sample"))
    }
}
