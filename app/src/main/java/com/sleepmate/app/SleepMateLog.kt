package com.sleepmate.app

import android.content.Context
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

object SleepMateLog {
    private const val PREFS = "sleepmate_diagnostic_logs"
    private const val KEY_ENTRIES = "entries"
    private const val MAX_ENTRIES = 300
    private const val PROTECTION_PREFS = "sleepmate_protection_state"
    private const val KEY_PROTECTION_ENABLED = "protection_enabled"
    private const val DIAGNOSTIC_PREFS = "sleepmate_diagnostic_settings"
    private const val KEY_LOGGING_ENABLED = "logging_enabled"
    private const val KEY_KEY_LOGS_ENABLED = "key_logs_enabled"
    private const val KEY_VERBOSE_CAMERA_DIAGNOSTICS = "verbose_camera_diagnostics"
    private const val KEY_VERBOSE_RUNTIME_DIAGNOSTICS = "verbose_runtime_diagnostics"

    fun isLoggingEnabled(context: Context): Boolean =
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_LOGGING_ENABLED, true)

    fun setLoggingEnabled(context: Context, enabled: Boolean) {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .edit().putBoolean(KEY_LOGGING_ENABLED, enabled).apply()
    }

    fun isKeyLogsEnabled(context: Context): Boolean =
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_KEY_LOGS_ENABLED, true)

    fun setKeyLogsEnabled(context: Context, enabled: Boolean) {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .edit().putBoolean(KEY_KEY_LOGS_ENABLED, enabled).apply()
    }

    @Synchronized
    fun add(context: Context, message: String) {
        val protectionEnabled = context.getSharedPreferences(PROTECTION_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_PROTECTION_ENABLED, false)
        if (!protectionEnabled || !isLoggingEnabled(context) || !isKeyLogsEnabled(context)) return
        appendEntry(context, message)
    }

    // Lifecycle records obey the same switches as all other key runtime logs.
    @Synchronized
    fun addCritical(context: Context, message: String) {
        add(context, message)
    }

    // Translate SleepMate-owned diagnostic labels at the single logging boundary.
    // Android/ML Kit exception class names, error codes, package names and values remain intact.
    private val diagnosticTranslations = mapOf(
        "camera summary" to "摄像头检测汇总",
        "awake confirmed in window" to "本轮检测已确认清醒",
        "awakePct" to "确认睁眼比例",
        "unknownPct" to "无法判断比例",
        "valid" to "本轮检测有效",
        "frames" to "检测画面数",
        "analyzerCallbacks" to "图像分析回调次数",
        "analyzeEntries" to "进入图像分析次数",
        "stale" to "过期画面",
        "triggered" to "已触发保护流程",
        "screenOff" to "屏幕已关闭",
        "targetBackground" to "目标应用已退到后台",
        "detectorUnavailable" to "人脸检测器不可用",
        "imageNull" to "无有效图像",
        "submitted" to "已提交分析",
        "success" to "分析成功",
        "failed" to "失败次数",
        "complete" to "分析完成",
        "coverageMs" to "有效检测覆盖时长毫秒",
        "maxGapMs" to "最长检测间隔毫秒",
        "drainTimeout" to "图像分析等待超时",
        "faceMissing" to "未检测到人脸帧数",
        "validationRejected" to "人脸验证未通过帧数",
        "openFrames" to "双眼同时达到睁眼标准帧数",
        "validEyeFrames" to "眼睛数据有效帧数",
        "unknownEyeFrames" to "无法判断眼睛状态帧数",
        "awakeRatio" to "确认睁眼比例",
        "unknownRatio" to "无法判断比例",
        "awakeAtWindowEnd" to "检测结束时已确认清醒",
        "thresholds" to "判定阈值",
        "faceCandidates" to "人脸候选总数",
        "invalidFrameDimensions" to "图像尺寸无效",
        "invalidFaceBounds" to "人脸框无效",
        "boundsOutside" to "人脸框完全超出图像",
        "boundsExceed" to "人脸框超出图像边界",
        "tooSmall" to "人脸宽度不足5%",
        "left" to "左眼",
        "right" to "右眼",
        "rawEAR" to "原始眼睛纵横比",
        "window" to "检测窗口",
        "rotation" to "图像旋转角度",
        "instance" to "服务实例",
        "pid" to "进程编号",
        "startId" to "启动编号",
        "action" to "启动动作",
        "flags" to "系统标记",
        "running" to "服务运行中",
        "monitoring" to "监测循环运行中",
        "loop" to "监测循环",
        "active" to "活动",
        "screen" to "屏幕",
        "target" to "目标应用",
        "foreground" to "前台",
        "background" to "后台",
        "package" to "应用包名",
        "class" to "页面类名",
        "timestamp" to "事件时间",
        "elapsedRealtime" to "系统运行时长",
        "pidChanged" to "进程是否变化",
        "previousInstance" to "上一个服务实例",
        "previousPid" to "上一个进程编号",
        "previousCreatedElapsed" to "上一个实例创建时长",
        "currentInstance" to "当前服务实例",
        "currentPid" to "当前进程编号",
        "expected-on" to "期望保持开启",
        "intent=null" to "启动指令为空",
        "RESUMED" to "页面已进入前台",
        "PAUSED" to "页面已离开前台",
        "START" to "启动",
        "RECOVER" to "恢复",
        "RECONCILE" to "状态校准",
        "SELECTION_CHANGED" to "所选应用已变更",
        "null intent" to "空启动指令",
        "timeout" to "超时",
        "exception" to "异常",
        "error" to "错误",
        "successfully" to "成功",
        "failed" to "失败",
        "started" to "已启动",
        "stopped" to "已停止",
        "true" to "是",
        "false" to "否"
    )

    private fun translateDiagnosticMessage(message: String): String {
        // Keep the original system/ML Kit exception payload byte-for-byte unchanged.
        val exceptionStart = Regex(
            """(?i)\\b(?:error|exception|cause)\\s*[:=]|\\b[A-Za-z0-9_]*(?:Exception|Error)\\b"""
        ).find(message)?.range?.first ?: message.length
        val ownedDiagnostic = message.substring(0, exceptionStart)
        val originalException = message.substring(exceptionStart)
        var translated = ownedDiagnostic
        diagnosticTranslations.entries
            .sortedByDescending { it.key.length }
            .forEach { (source, target) ->
                val pattern = Regex("(?<![A-Za-z0-9_])" + Regex.escape(source) + "(?![A-Za-z0-9_])", RegexOption.IGNORE_CASE)
                translated = pattern.replace(translated) { target }
            }
        return translated + originalException
    }

    private fun appendEntry(context: Context, message: String) {
        val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val time = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()).format(Date())
        val entries = prefs.getString(KEY_ENTRIES, "").orEmpty().lines().filter { it.isNotBlank() }.toMutableList()
        entries.add("$time  ${translateDiagnosticMessage(message)}")
        prefs.edit().putString(KEY_ENTRIES, entries.takeLast(MAX_ENTRIES).joinToString("\n")).apply()
    }

    fun isVerboseCameraDiagnosticsEnabled(context: Context): Boolean =
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_VERBOSE_CAMERA_DIAGNOSTICS, false)

    fun setVerboseCameraDiagnosticsEnabled(context: Context, enabled: Boolean) {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .edit().putBoolean(KEY_VERBOSE_CAMERA_DIAGNOSTICS, enabled).apply()
    }

    @Synchronized
    fun addCameraVerbose(context: Context, message: String) {
        val protectionEnabled = context.getSharedPreferences(PROTECTION_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_PROTECTION_ENABLED, false)
        if (!protectionEnabled || !isLoggingEnabled(context) ||
            !isVerboseCameraDiagnosticsEnabled(context)
        ) return
        appendEntry(context, message)
    }

    fun isVerboseRuntimeDiagnosticsEnabled(context: Context): Boolean =
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_VERBOSE_RUNTIME_DIAGNOSTICS, false)

    fun setVerboseRuntimeDiagnosticsEnabled(context: Context, enabled: Boolean) {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .edit().putBoolean(KEY_VERBOSE_RUNTIME_DIAGNOSTICS, enabled).apply()
    }

    @Synchronized
    fun addVerbose(context: Context, message: String) {
        if (!isLoggingEnabled(context) || !isVerboseRuntimeDiagnosticsEnabled(context)) return
        val protectionEnabled = context.getSharedPreferences(PROTECTION_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_PROTECTION_ENABLED, false)
        if (!protectionEnabled) return
        appendEntry(context, message)
    }

    fun record(context: Context, message: String) = add(context, message)

    fun read(context: Context): List<String> =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY_ENTRIES, "").orEmpty().lines().filter { it.isNotBlank() }

    fun clear(context: Context) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().remove(KEY_ENTRIES).apply()
    }
}
