package com.sleepmate.app

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.util.Log

class ProtectionBootReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent?) {
        val action = intent?.action ?: return
        if (action != Intent.ACTION_BOOT_COMPLETED &&
            action != Intent.ACTION_MY_PACKAGE_REPLACED
        ) return

        val reason = if (action == Intent.ACTION_MY_PACKAGE_REPLACED) "应用更新完成" else "设备启动完成"
        SleepMateLog.add(context, "${reason}广播已收到；检查更新/开机前保护是否处于开启状态")
        try {
            ProtectionService.restoreIfEnabled(context)
            SleepMateLog.add(context, "${reason}恢复请求已执行；仅在此前保护状态为开启时尝试恢复")
        } catch (e: Exception) {
            // Some Android/OEM versions may reject starting a camera foreground
            // service from the background. Keep the saved user choice unchanged;
            // MainActivity retries when the user next opens the app.
            SleepMateLog.add(context, "${reason}后自动恢复失败：${e.javaClass.simpleName}: ${e.message}；保留原保护开启状态，等待用户打开应用重试")
            ProtectionService.notifyRecoveryRequired(context, "需要打开应用恢复保护")
            Log.w("SleepMate", "$reason recovery deferred: ${e.javaClass.simpleName}: ${e.message}", e)
        }
    }
}
