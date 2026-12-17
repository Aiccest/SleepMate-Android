package com.sleepmate.app

import android.content.Context
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.ArrayDeque
import java.util.concurrent.Executors
import java.util.UUID

object SleepMateLog {
    private const val PREFS = "sleepmate_diagnostic_logs"
    private const val KEY_ENTRIES = "entries"
    private const val KEY_CRITICAL_ENTRIES = "critical_entries"
    private const val MAX_ENTRIES = 300
    private const val PERSISTED_ENTRY_ID_MARKER = "\u001Fsm-log-id:"
    private const val PROTECTION_PREFS = "sleepmate_protection_state"
    private const val KEY_PROTECTION_ENABLED = "protection_enabled"
    private const val DIAGNOSTIC_PREFS = "sleepmate_diagnostic_settings"
    private const val KEY_LOGGING_ENABLED = "logging_enabled"
    private const val KEY_KEY_LOGS_ENABLED = "key_logs_enabled"
    private const val KEY_VERBOSE_CAMERA_DIAGNOSTICS = "verbose_camera_diagnostics"
    private const val KEY_VERBOSE_RUNTIME_DIAGNOSTICS = "verbose_runtime_diagnostics"

    fun isLoggingEnabled(context: Context): Boolean = try {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_LOGGING_ENABLED, false)
    } catch (error: Exception) {
        reportAppendFailure(error)
        false
    }

    fun setLoggingEnabled(context: Context, enabled: Boolean): Boolean =
        setDiagnosticBoolean(context, KEY_LOGGING_ENABLED, enabled, defaultValue = false, flushCameraBatch = true)

    fun isKeyLogsEnabled(context: Context): Boolean = try {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_KEY_LOGS_ENABLED, true)
    } catch (error: Exception) {
        reportAppendFailure(error)
        false
    }

    fun setKeyLogsEnabled(context: Context, enabled: Boolean): Boolean =
        setDiagnosticBoolean(context, KEY_KEY_LOGS_ENABLED, enabled, defaultValue = true, flushCameraBatch = true)

    fun add(context: Context, message: String) {
        try {
            synchronized(stateLock) {
                val protectionEnabled = context.getSharedPreferences(PROTECTION_PREFS, Context.MODE_PRIVATE)
                    .getBoolean(KEY_PROTECTION_ENABLED, false)
                if (!protectionEnabled || !isLoggingEnabled(context) || !isKeyLogsEnabled(context)) return
                flushCameraBatchLocked(context)
                enqueueEntryLocked(context, message, critical = true)
            }
        } catch (error: Exception) {
            reportAppendFailure(error)
        }
    }

    // Lifecycle records remain available when protection is being stopped, but
    // still obey the user's diagnostic logging and key-log switches.
    fun addCritical(context: Context, message: String) {
        try {
            synchronized(stateLock) {
                if (!isLoggingEnabled(context) || !isKeyLogsEnabled(context)) return
                flushCameraBatchLocked(context)
                enqueueEntryLocked(context, message, critical = true)
            }
        } catch (error: Exception) {
            reportAppendFailure(error)
        }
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


    // 摄像头帧数、图像输入、识别状态及详细诊断字段统一在日志出口翻译。
    private val cameraDiagnosticTranslations = mapOf(
        "camera summary" to "摄像头检测汇总",
        "camera window" to "摄像头检测窗口",
        "camera round" to "摄像头检测轮次",
        "camera frame" to "摄像头图像帧",
        "camera analyzer" to "摄像头图像分析器",
        "camera input diagnostic" to "摄像头输入帧诊断",
        "camera input" to "摄像头输入图像",
        "camera exposure window summary" to "摄像头曝光窗口汇总",
        "ML Kit face detector config" to "人脸检测器配置",
        "ML Kit face result" to "人脸检测结果",
        "ML Kit frame" to "人脸检测帧",
        "ML Kit task" to "人脸检测任务",
        "FACE_BOX" to "人脸位置框",
        "UNKNOWN_CAUSE" to "无法判断原因",
        "motion sensor lookup FAILED" to "运动传感器查询失败",
        "motion sensor unavailable" to "运动传感器不可用",
        "motion sensor registration FAILED" to "运动传感器注册失败",
        "motion sensor register result" to "运动传感器注册结果",
        "motion detected" to "检测到手机移动",
        "camera cancelled" to "摄像头检测已取消",
        "phone became still" to "手机已静止",
        "stillness timer started" to "静止计时已开始",
        "detection scheduled" to "检测任务已安排",
        "full idle interval not reached" to "完整静止间隔尚未满足",
        "sensor registration deferred" to "暂缓注册运动传感器",
        "waiting for first accelerometer sample" to "等待首个加速度传感器采样",
        "motion sensor sampling invalid" to "运动传感器采样无效",
        "camera start skipped" to "跳过摄像头检测启动",
        "phone still for" to "手机已连续静止",
        "starting camera window" to "开始摄像头检测窗口",
        "camera round started" to "摄像头检测轮次开始",
        "camera round technical failure" to "摄像头检测轮次发生技术故障",
        "camera round invalid" to "摄像头检测轮次无效",
        "camera window technically invalid" to "摄像头检测窗口技术性无效",
        "awake confirmed" to "已确认清醒",
        "camera window opening" to "摄像头检测窗口开启",
        "camera permission granted" to "已获得摄像头权限",
        "waiting for ProcessCameraProvider" to "正在等待摄像头服务初始化",
        "camera provider ready" to "摄像头服务已就绪",
        "binding front camera" to "正在绑定前置摄像头",
        "front camera bound" to "前置摄像头绑定成功",
        "camera analysis ended" to "摄像头图像分析结束",
        "camera window failed" to "摄像头检测窗口失败",
        "camera analyzer frame dropped" to "摄像头分析器丢弃图像帧",
        "camera analyzer frame rejected" to "摄像头分析器拒绝图像帧",
        "camera input diagnostic failed" to "摄像头输入帧诊断失败",
        "face validation exception" to "人脸验证异常",
        "camera frame window" to "摄像头帧窗口",
        "camera input diagnostic:" to "摄像头输入帧诊断：",
        "awake confirmed in window" to "本轮检测已确认清醒",
        "motion sensor" to "运动传感器",
        "camera" to "摄像头",
        "faces" to "检测到的人脸数",
        "accepted" to "通过验证的人脸数",
        "targetIndex" to "目标人脸序号",
        "targetBox" to "目标人脸位置框",
        "leftProb" to "左眼睁眼概率",
        "rightProb" to "右眼睁眼概率",
        "image" to "图像尺寸",
        "orientedSize" to "旋转后图像尺寸",
        "format" to "图像格式",
        "rotation" to "图像旋转角度",
        "planes" to "图像数据平面数",
        "planeLayout" to "图像数据平面布局",
        "yLuma" to "亮度数据统计",
        "samples" to "采样数量",
        "min" to "最小值",
        "max" to "最大值",
        "mean" to "平均值",
        "stddev" to "标准差",
        "class" to "帧识别状态",
        "open" to "双眼睁开帧数",
        "validEye" to "眼睛状态有效帧数",
        "unknown" to "无法判断",
        "candidates" to "候选人脸详情",
        "cause" to "原因",
        "validationFailed" to "人脸验证失败",
        "frame" to "图像帧序号",
        "sample" to "诊断样本序号",
        "rule" to "清醒确认规则",
        "observationMs" to "有效观察时长毫秒",
        "elapsedMs" to "已用时毫秒",
        "duration" to "检测时长",
        "selector" to "摄像头选择方式",
        "verboseCameraDiagnostics" to "摄像头详细诊断已开启",
        "performance" to "检测性能模式",
        "landmark" to "面部关键点模式",
        "classification" to "眼睛状态分类模式",
        "contour" to "面部轮廓模式",
        "input" to "输入图像",
        "rotationDegrees" to "旋转角度",
        "frontCameraAvailable" to "前置摄像头可用",
        "maximumAnalysisMs" to "最长分析时长毫秒",
        "no message" to "无错误详情",
        "no_message" to "无错误详情",
        "unavailable" to "不可用",
        "none" to "无",
        "skipped_non_yuv_420_888" to "已跳过：图像格式不是YUV_420_888",
        "stale_window" to "检测窗口已过期",
        "protection_triggered" to "保护流程已触发",
        "screen_off" to "屏幕已关闭",
        "target_not_foreground" to "目标应用不在前台",
        "awake_confirmed" to "已确认清醒",
        "10_second_timeout_or_protection" to "达到10秒上限或保护流程已触发",
        "insufficient_valid_analysis" to "有效图像分析不足",
        "TECHNICAL_INVALID" to "技术性无效",
        "NO_FACE" to "未检测到人脸",
        "FACE_REJECTED" to "人脸验证未通过",
        "NO_UNIQUE_TARGET" to "当前帧没有唯一合格人脸",
        "EYE_PROBABILITY_INVALID" to "眼睛睁开概率无效",
        "VALIDATION_ERROR" to "人脸验证发生错误",
        "NOT_BOTH_OPEN" to "双眼未同时达到睁眼标准",
        "OPEN" to "双眼同时睁开",
        "UNKNOWN" to "无法判断",
        "ACCURATE" to "高精度",
        "ALL" to "全部",
        "DEFAULT_FRONT_CAMERA" to "默认前置摄像头",
        "InputImage.fromMediaImage(rotationDegrees)" to "MediaImage输入（按旋转角度校正）",
        "Unsupported camera image format" to "不支持的摄像头图像格式",
        "Invalid YUV dimensions" to "YUV图像尺寸无效",
        "YUV JPEG compression failed" to "YUV图像压缩为JPEG失败",
        "Unable to decode diagnostic JPEG" to "无法解码诊断照片",
        "Unable to create diagnostic image in MediaStore" to "无法创建诊断照片",
        "Unable to open diagnostic image output" to "无法打开诊断照片输出流",
        "Unable to create diagnostic directory" to "无法创建诊断目录",
        "Camera provider initialization timed out" to "摄像头服务初始化超时",
        "Front camera is unavailable" to "前置摄像头不可用",
        "original_thresholds" to "原有睁眼阈值规则",
        "open_ratio_gte_unknown_ratio" to "有效睁眼比例不低于无法判断比例",
        "detector_unavailable_or_closing" to "人脸检测器不可用或正在关闭",
        "unknownCause" to "无法判断的具体原因",
        "noFace" to "未检测到人脸",
        "faceRejected" to "人脸验证未通过",
        "trackingNoTarget" to "未锁定目标人脸",
        "eyeProbabilityInvalid" to "眼睛睁开概率无效",
        "validationError" to "人脸验证错误",
        "lastLeft" to "最近一次左眼睁眼概率",
        "lastRight" to "最近一次右眼睁眼概率",
        "awakeAtWindowEnd" to "检测窗口结束时已确认清醒",
        "drops" to "丢弃帧统计",
        "reject" to "拒绝原因统计",
        "cameraState" to "摄像头状态",
        "exposure" to "曝光参数",
        "exposureState" to "曝光状态",
        "exposureCompensation" to "曝光补偿",
        "iso" to "感光度",
        "fps" to "每秒帧数",
        "frameRate" to "帧率",
        "brightness" to "亮度",
        "meanLuma" to "平均亮度",
        "p95Luma" to "亮度第95百分位",
        "p99Luma" to "亮度第99百分位",
        "clippedRatio" to "高光过曝像素比例",
        "regionClippedRatio" to "目标区域过曝像素比例",
        "likelyHighlightDamage" to "可能存在高光细节损失",
        "provider" to "摄像头服务提供方",
        "bound" to "已绑定",
        "unbind" to "解除绑定",
        "analyzer" to "图像分析器",
        "YUV_420_888" to "YUV_420_888图像格式",
        "imageNull" to "图像为空",
        "no valid image" to "没有有效图像",
        "no face" to "未检测到人脸",
        "face rejected" to "人脸验证未通过",
        "tracking no target" to "未锁定目标人脸",
        "eye probability invalid" to "眼睛睁开概率无效",
        "notification enabled-state query FAILED" to "通知权限状态查询失败",
        "notification availability state changed" to "通知权限状态发生变化",
        "notification permission request entry" to "进入通知权限申请流程",
        "notification permission request launch" to "发起通知权限申请",
        "notification permission request skipped" to "跳过通知权限申请",
        "runtime_permission_not_required" to "当前系统版本无需运行时申请通知权限",
        "already_granted" to "通知权限已经授予",
        "sdk" to "系统版本",
        "currentlyGranted" to "当前是否已授权",
        "detection interval preference saved" to "检测间隔设置已保存",
        "minutes" to "分钟数",
        "previousInstance" to "上一个服务实例",
        "previousPid" to "上一个进程编号",
        "previousCreatedElapsed" to "上一个实例创建时长",
        "currentInstance" to "当前服务实例",
        "currentPid" to "当前进程编号",
        "pidChanged" to "进程是否变化",
        "elapsedRealtime" to "系统运行时长",
        "startId" to "启动编号",
        "startAction" to "启动动作",
        "lastStartAction" to "最近启动动作",
        "lastStartId" to "最近启动编号",
        "rootAction" to "原始启动动作",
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
        "expected-on" to "期望保持开启",
        "null intent" to "空启动指令",
        "RECOVER" to "恢复",
        "RECONCILE" to "状态校准",
        "SELECTION_CHANGED" to "所选应用已变更",
        "START" to "启动",
        "RESUMED" to "页面已进入前台",
        "PAUSED" to "页面已离开前台",
        "UsageStats queryEvents failed" to "前台应用事件查询失败",
        "Foreground monitor iteration failed" to "前台应用监测循环执行失败",
        "Deferred service recovery request failed" to "延迟服务恢复请求失败",
        "Media pause attempt failed; continuing protection flow" to "尝试暂停媒体失败；继续执行保护流程",
        "HOME_DIAG" to "返回桌面诊断",
        "SYSTEM_ALERT_WINDOW" to "悬浮窗特殊权限",
        "device-admin lock failed" to "设备管理员锁屏失败",
        "launcher return attempt failed; lock will still be evaluated" to "返回桌面尝试失败；仍将检查锁屏条件",
        "explicit launcher startActivity returned without exception" to "已调用默认桌面跳转且未发生异常",
        "Notification update failed" to "通知更新失败",
        "Notification" to "通知",
        "Media pause" to "媒体暂停",
        "MEDIA_PAUSE" to "媒体暂停",
        "HOME" to "返回桌面",
        "onStartCommand" to "服务启动命令",
        "onDestroy" to "服务销毁",
        "no message" to "无错误详情",
        "no_message" to "无错误详情"
    )

    private fun translateDiagnosticMessage(message: String): String {
        // Keep the original system/ML Kit exception payload byte-for-byte unchanged.
        val exceptionStart = Regex(
            """(?i)\b(?:error|exception|cause)\s*[:=]|\b[A-Za-z0-9_]*(?:Exception|Error)\b"""
        ).find(message)?.range?.first ?: message.length
        val ownedDiagnostic = message.substring(0, exceptionStart)
        val originalException = message.substring(exceptionStart)
        var translated = ownedDiagnostic
        (diagnosticTranslations + cameraDiagnosticTranslations).entries
            .sortedByDescending { it.key.length }
            .forEach { (source, target) ->
                val pattern = Regex("(?<![A-Za-z0-9_])" + Regex.escape(source) + "(?![A-Za-z0-9_])")
                translated = pattern.replace(translated) { target }
            }
        return translated + originalException
    }

    private const val CAMERA_LOG_BATCH_SIZE = 10

    private data class QueuedEntry(
        val id: Long,
        val timestampMs: Long,
        val message: String,
        val critical: Boolean = false,
        val persistenceId: String = UUID.randomUUID().toString(),
        @Volatile var translatedMessage: String? = null
    )

    private data class WriteOperation(
        val epoch: Long,
        val entries: MutableList<QueuedEntry> = mutableListOf(),
        val clear: Boolean = false
    )

    // All disk writes share one ordered worker. Camera callbacks only enqueue
    // immutable entries and never translate or rewrite the SharedPreferences blob.
    private val writeExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "SleepMateLogWriter").apply { isDaemon = true }
    }
    private val stateLock = Any()
    private val pendingEntries = mutableListOf<QueuedEntry>()
    private val pendingCameraEntries = mutableListOf<QueuedEntry>()
    private val writeOperations = ArrayDeque<WriteOperation>()
    private var writerScheduled = false
    private var nextEntryId = 1L
    private var clearEpoch = 0L
    private var persistedEntriesCache: MutableList<String>? = null
    private var persistedCriticalEntriesCache: MutableList<String>? = null

    private val timestampFormatter = object : ThreadLocal<SimpleDateFormat>() {
        override fun initialValue(): SimpleDateFormat =
            SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.getDefault())
    }

    private fun formatTimestamp(timestampMs: Long): String =
        timestampFormatter.get()!!.format(Date(timestampMs))

    /**
     * Sort all diagnostic classes together using millisecond precision.
     * Older persisted lines without milliseconds remain readable and sort as
     * the start of their recorded second.
     */
    internal fun sortDiagnosticLogEntries(
        entries: List<Pair<String, Boolean>>
    ): List<Pair<String, Boolean>> =
        entries.sortedBy { entry ->
            val timestamp = entry.first
            // Legacy records have no millisecond component. Treat them as the
            // beginning of their second and preserve input order for same-second
            // legacy entries instead of accidentally sorting by message text.
            timestamp.take(19) +
                if (timestamp.getOrNull(19) == '.') timestamp.substring(19, 23) else ""
        }.takeLast(MAX_ENTRIES)

    /** Merge a failed write batch without collapsing legitimate duplicate log lines. */
    internal fun mergeDiagnosticEntriesForRetry(
        persisted: List<Pair<String, Boolean>>,
        additions: List<Pair<String, Boolean>>
    ): List<Pair<String, Boolean>> {
        val merged = persisted.toMutableList()
        val persistedIds = persisted.mapNotNullTo(HashSet()) { persistedEntryId(it.first) }
        additions.forEach { entry ->
            val id = persistedEntryId(entry.first)
            if (id == null || persistedIds.add(id)) merged.add(entry)
        }
        return sortDiagnosticLogEntries(merged)
    }

    private fun persistedEntryId(line: String): String? {
        val markerIndex = line.lastIndexOf(PERSISTED_ENTRY_ID_MARKER)
        if (markerIndex < 0) return null
        return line.substring(markerIndex + PERSISTED_ENTRY_ID_MARKER.length).takeIf { it.isNotBlank() }
    }

    internal fun displayDiagnosticEntry(line: String): String {
        val markerIndex = line.lastIndexOf(PERSISTED_ENTRY_ID_MARKER)
        return if (markerIndex < 0) line else line.substring(0, markerIndex)
    }

    private fun trimPendingEntriesLocked() {
        if (pendingEntries.size <= MAX_ENTRIES) return
        val retained = pendingEntries.sortedBy { it.timestampMs }.takeLast(MAX_ENTRIES)
        pendingEntries.clear()
        pendingEntries.addAll(retained)
        val retainedIds = pendingEntries.mapTo(HashSet()) { it.id }
        pendingCameraEntries.removeAll { it.id !in retainedIds }
        val iterator = writeOperations.iterator()
        while (iterator.hasNext()) {
            val operation = iterator.next()
            if (operation.clear) continue
            operation.entries.removeAll { it.id !in retainedIds }
            if (operation.entries.isEmpty()) iterator.remove()
        }
    }

    private fun enqueueEntryLocked(context: Context, message: String, critical: Boolean = false) {
        val entry = QueuedEntry(
            id = nextEntryId++,
            timestampMs = System.currentTimeMillis(),
            message = message,
            critical = critical
        )
        pendingEntries.add(entry)
        trimPendingEntriesLocked()
        if (pendingEntries.any { it.id == entry.id }) enqueueBatchLocked(context, listOf(entry))
    }

    private fun flushCameraBatchLocked(context: Context) {
        if (pendingCameraEntries.isEmpty()) return
        val batch = pendingCameraEntries.toList()
        pendingCameraEntries.clear()
        enqueueBatchLocked(context, batch)
    }

    private fun enqueueBatchLocked(context: Context, batch: List<QueuedEntry>) {
        if (batch.isEmpty()) return
        val last = writeOperations.peekLast()
        if (last != null && !last.clear && last.epoch == clearEpoch) {
            writeOperations.removeLast()
            last.entries.addAll(batch)
        } else {
            writeOperations.addLast(WriteOperation(epoch = clearEpoch, entries = batch.toMutableList()))
        }
        scheduleWriterLocked(context)
    }

    private fun scheduleWriterLocked(context: Context) {
        if (writerScheduled) return
        writerScheduled = true
        try {
            writeExecutor.execute { drainWriteOperations(context.applicationContext) }
        } catch (error: Throwable) {
            // Thread creation/queue submission can fail under memory pressure.
            // Keep the queued records and make a later enqueue able to retry.
            writerScheduled = false
            try {
                android.util.Log.e("SleepMateLog", "Unable to schedule diagnostic log writer", error)
            } catch (_: Throwable) {
                // Logging failure must not escape into camera/service callbacks.
            }
        }
    }

    private fun drainWriteOperations(context: Context) {
        while (true) {
            val operation = synchronized(stateLock) {
                val first = writeOperations.pollFirst()
                if (first == null) {
                    writerScheduled = false
                    return
                }
                if (first.clear) {
                    first
                } else {
                    val combined = first.entries
                    while (true) {
                        val next = writeOperations.peekFirst() ?: break
                        if (next.clear || next.epoch != first.epoch) break
                        writeOperations.removeFirst()
                        combined.addAll(next.entries)
                    }
                    first.copy(entries = combined)
                }
            }

            try {
                if (operation.clear) {
                    val cleared = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                        .edit().remove(KEY_ENTRIES).remove(KEY_CRITICAL_ENTRIES).commit()
                    check(cleared) { "Unable to commit diagnostic log clear" }
                } else {
                    persistBatch(context, operation.entries, operation.epoch)
                }
            } catch (error: Throwable) {
                synchronized(stateLock) {
                    var continueWithQueuedWrite = false
                    // A clear may have advanced the epoch while this operation was
                    // in flight. Never put obsolete appends or clear barriers back
                    // ahead of the newer clear operation.
                    if (operation.epoch == clearEpoch) {
                        if (operation.clear) {
                            // Keep the clear barrier ahead of all later appends.
                            // A later enqueue will retry it without reordering data.
                            writeOperations.addFirst(operation)
                        } else {
                            // Capacity trimming may also have removed entries while
                            // this batch was in flight. Retry only entries that are
                            // still present in the bounded pending snapshot.
                            val pendingIds = pendingEntries.mapTo(HashSet()) { it.id }
                            val retainedEntries = operation.entries.filter { it.id in pendingIds }
                            val next = writeOperations.peekFirst()
                            if (next != null && !next.clear && next.epoch == operation.epoch) {
                                // A same-generation batch arrived while this write was
                                // in flight. Merge the failed older entries before it,
                                // then continue once; if that combined write also fails
                                // with no newer work, it remains queued for the next retry.
                                if (retainedEntries.isNotEmpty()) {
                                    next.entries.addAll(0, retainedEntries)
                                }
                                continueWithQueuedWrite = true
                            } else if (operation.entries.isEmpty() || retainedEntries.isNotEmpty()) {
                                writeOperations.addFirst(
                                    operation.copy(entries = retainedEntries.toMutableList())
                                )
                            }
                        }
                    }
                    writerScheduled = false
                    // A newer clear generation supersedes this failed operation.
                    // A same-generation append is also allowed to wake the writer,
                    // but only after the failed batch has been merged into it.
                    if (writeOperations.isNotEmpty() &&
                        (operation.epoch != clearEpoch || continueWithQueuedWrite)
                    ) {
                        scheduleWriterLocked(context)
                    }
                }
                try {
                    android.util.Log.e("SleepMateLog", "Diagnostic log persistence failed; queued data retained for retry", error)
                } catch (_: Throwable) {
                    // Preserve the writer's queue/epoch recovery even if logging fails.
                }
                if (error is Error) throw error
                return
            }
        }
    }

    private fun persistBatch(context: Context, batch: List<QueuedEntry>, epoch: Long) {
        // Expensive translation and string processing stay on the writer thread.
        val translated = batch.map { entry ->
            entry.translatedMessage ?: translateDiagnosticMessage(entry.message).also {
                entry.translatedMessage = it
            }
        }
        val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val baseVerboseEntries = prefs.getString(KEY_ENTRIES, "").orEmpty()
            .lines().filter { it.isNotBlank() }
        val baseCriticalEntries = prefs.getString(KEY_CRITICAL_ENTRIES, "").orEmpty()
            .lines().filter { it.isNotBlank() }

        // Capture the batch's currently eligible entries, but never hold stateLock
        // while committing disk I/O. A concurrent enqueue may trim this snapshot;
        // the post-commit reconciliation below removes any entries evicted in flight.
        val addedEntries = synchronized(stateLock) {
            if (epoch != clearEpoch) return
            val pendingIds = pendingEntries.mapTo(HashSet()) { it.id }
            batch.mapIndexedNotNull { index, entry ->
                if (entry.id !in pendingIds) null
                else Triple(
                    entry.id,
                    "${formatTimestamp(entry.timestampMs)}  ${translated[index]}$PERSISTED_ENTRY_ID_MARKER${entry.persistenceId}",
                    entry.critical
                )
            }
        }
        var retainedIds = addedEntries.mapTo(HashSet()) { it.first }

        fun buildRetainedEntries(): Pair<List<String>, List<String>> {
            // Match persisted occurrences one-for-one: retries remain idempotent,
            // while legitimate duplicate diagnostic events are never collapsed.
            val persisted = baseVerboseEntries.map { it to false } +
                baseCriticalEntries.map { it to true }
            val additions = addedEntries.filter { it.first in retainedIds }
                .map { it.second to it.third }
            val combined = mergeDiagnosticEntriesForRetry(persisted, additions)
            return Pair(
                combined.filterNot { it.second }.map { it.first },
                combined.filter { it.second }.map { it.first }
            )
        }

        var retained = buildRetainedEntries()
        while (true) {
            // apply() cannot report a disk-write failure. A checked commit lets the
            // outer writer retain/requeue these still-pending entries on failure.
            val committed = prefs.edit()
                .putString(KEY_ENTRIES, retained.first.joinToString("\n"))
                .putString(KEY_CRITICAL_ENTRIES, retained.second.joinToString("\n"))
                .commit()
            check(committed) { "Unable to commit diagnostic log batch" }

            val needsReconcile = synchronized(stateLock) {
                // A clear may have advanced the epoch during commit. Its queued
                // barrier runs next; never repopulate the cleared in-memory caches.
                if (epoch != clearEpoch) return
                val currentlyPendingIds = pendingEntries.mapTo(HashSet()) { it.id }
                val stillRetainedIds = retainedIds.filterTo(HashSet()) {
                    it in currentlyPendingIds
                }
                if (stillRetainedIds == retainedIds) {
                    persistedEntriesCache?.let { cache ->
                        cache.clear()
                        cache.addAll(retained.first)
                    }
                    persistedCriticalEntriesCache?.let { cache ->
                        cache.clear()
                        cache.addAll(retained.second)
                    }
                    pendingEntries.removeAll { it.id in retainedIds }
                    false
                } else {
                    // Some batch entries were evicted while commit() was running.
                    // Rewrite without those entries before acknowledging the batch.
                    retainedIds = stillRetainedIds
                    true
                }
            }
            if (!needsReconcile) return
            retained = buildRetainedEntries()
        }
    }

    fun isVerboseCameraDiagnosticsEnabled(context: Context): Boolean = try {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_VERBOSE_CAMERA_DIAGNOSTICS, false)
    } catch (error: Exception) {
        reportAppendFailure(error)
        false
    }

    fun setVerboseCameraDiagnosticsEnabled(context: Context, enabled: Boolean): Boolean =
        setDiagnosticBoolean(context, KEY_VERBOSE_CAMERA_DIAGNOSTICS, enabled, defaultValue = false, flushCameraBatch = true)

    fun addCameraVerbose(context: Context, message: String) {
        try {
            synchronized(stateLock) {
                val protectionEnabled = context.getSharedPreferences(PROTECTION_PREFS, Context.MODE_PRIVATE)
                    .getBoolean(KEY_PROTECTION_ENABLED, false)
                if (!protectionEnabled || !isLoggingEnabled(context) ||
                    !isVerboseCameraDiagnosticsEnabled(context)
                ) return

                val entry = QueuedEntry(
                    id = nextEntryId++,
                    timestampMs = System.currentTimeMillis(),
                    message = message
                )
                pendingEntries.add(entry)
                trimPendingEntriesLocked()
                if (pendingEntries.any { it.id == entry.id }) pendingCameraEntries.add(entry)
                if (pendingCameraEntries.size >= CAMERA_LOG_BATCH_SIZE) {
                    flushCameraBatchLocked(context)
                }
            }
        } catch (error: Exception) {
            reportAppendFailure(error)
        }
    }

    fun isVerboseRuntimeDiagnosticsEnabled(context: Context): Boolean = try {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_VERBOSE_RUNTIME_DIAGNOSTICS, false)
    } catch (error: Exception) {
        reportAppendFailure(error)
        false
    }

    fun setVerboseRuntimeDiagnosticsEnabled(context: Context, enabled: Boolean): Boolean =
        setDiagnosticBoolean(context, KEY_VERBOSE_RUNTIME_DIAGNOSTICS, enabled, defaultValue = false, flushCameraBatch = false)

    fun addVerbose(context: Context, message: String) {
        try {
            synchronized(stateLock) {
                if (!isLoggingEnabled(context) || !isVerboseRuntimeDiagnosticsEnabled(context)) return
                val protectionEnabled = context.getSharedPreferences(PROTECTION_PREFS, Context.MODE_PRIVATE)
                    .getBoolean(KEY_PROTECTION_ENABLED, false)
                if (!protectionEnabled) return
                flushCameraBatchLocked(context)
                enqueueEntryLocked(context, message)
            }
        } catch (error: Exception) {
            reportAppendFailure(error)
        }
    }

    // Diagnostic appends are observational: storage/settings failures must not
    // escape into camera callbacks, foreground-state transitions, or protection.
    /**
     * Persist diagnostic switches synchronously so the UI only publishes a new
     * checked state after disk commit succeeds. On failure, restore the previous
     * in-memory value; otherwise a later read could observe an uncommitted toggle.
     */
    private fun setDiagnosticBoolean(
        context: Context,
        key: String,
        enabled: Boolean,
        defaultValue: Boolean,
        flushCameraBatch: Boolean
    ): Boolean = synchronized(stateLock) {
        var preferences: android.content.SharedPreferences? = null
        var hadStoredValue = false
        var previousValue = defaultValue
        var previousValueRead = false
        try {
            if (flushCameraBatch) flushCameraBatchLocked(context)
            val prefs = context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            preferences = prefs
            hadStoredValue = prefs.contains(key)
            previousValue = try {
                prefs.getBoolean(key, defaultValue)
            } catch (error: Exception) {
                // Let an explicit user toggle replace a wrong-typed/corrupt value.
                android.util.Log.w("SleepMateLog", "Previous diagnostic switch value is invalid; using its default", error)
                defaultValue
            }
            previousValueRead = true
            val committed = prefs.edit().putBoolean(key, enabled).commit()
            if (committed) {
                true
            } else {
                restoreDiagnosticBoolean(prefs, key, hadStoredValue, previousValue)
                false
            }
        } catch (error: Exception) {
            if (previousValueRead) {
                preferences?.let {
                    restoreDiagnosticBoolean(it, key, hadStoredValue, previousValue)
                }
            }
            reportAppendFailure(error)
            false
        }
    }

    private fun restoreDiagnosticBoolean(
        preferences: android.content.SharedPreferences,
        key: String,
        hadStoredValue: Boolean,
        previousValue: Boolean
    ) {
        try {
            val rollback = preferences.edit()
            if (hadStoredValue) rollback.putBoolean(key, previousValue) else rollback.remove(key)
            rollback.apply()
        } catch (_: Throwable) {
            // Preserve the original preference-write failure.
        }
    }

    private fun reportAppendFailure(error: Exception) {
        try {
            android.util.Log.e("SleepMateLog", "Unable to append diagnostic log entry", error)
        } catch (_: Throwable) {
            // The diagnostic failure reporter must not become a second failure path.
        }
    }

    fun record(context: Context, message: String) = add(context, message)

    fun read(context: Context): List<String> {
        val snapshot = synchronized(stateLock) {
            // A previous storage failure leaves its operation queued; the UI poll may
            // safely restart the background worker without doing any disk write here.
            if (writeOperations.isNotEmpty()) scheduleWriterLocked(context)
            val prefs = try {
                context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            } catch (error: Exception) {
                android.util.Log.e("SleepMateLog", "Unable to open diagnostic log storage", error)
                null
            }
            val persisted = persistedEntriesCache ?: if (prefs == null) {
                null
            } else try {
                prefs.getString(KEY_ENTRIES, "").orEmpty()
                    .lines().filter { it.isNotBlank() }.toMutableList()
                    .also { persistedEntriesCache = it }
            } catch (error: Exception) {
                android.util.Log.e("SleepMateLog", "Unable to read verbose diagnostic logs", error)
                null
            }
            val critical = persistedCriticalEntriesCache ?: if (prefs == null) {
                null
            } else try {
                prefs.getString(KEY_CRITICAL_ENTRIES, "").orEmpty()
                    .lines().filter { it.isNotBlank() }.toMutableList()
                    .also { persistedCriticalEntriesCache = it }
            } catch (error: Exception) {
                android.util.Log.e("SleepMateLog", "Unable to read critical diagnostic logs", error)
                null
            }
            Triple(
                persisted?.toList().orEmpty(),
                critical?.toList().orEmpty(),
                pendingEntries.toList()
            )
        }

        // Timestamp formatting and display-list assembly do not hold the lock
        // needed by camera callbacks to enqueue their next diagnostic entry.
        val visiblePending = snapshot.third.map { entry ->
            val message = entry.translatedMessage ?: entry.message
            "${formatTimestamp(entry.timestampMs)}  $message"
        }
        // Both persisted classes and pending records share one global 300-entry window.
        return sortDiagnosticLogEntries(
            snapshot.first.map { it to false } +
                snapshot.second.map { it to true } +
                visiblePending.map { it to false }
        ).map { displayDiagnosticEntry(it.first) }
    }

    fun clear(context: Context) {
        synchronized(stateLock) {
            clearEpoch++
            pendingEntries.clear()
            pendingCameraEntries.clear()
            persistedEntriesCache = mutableListOf()
            persistedCriticalEntriesCache = mutableListOf()
            // Discard queued writes from before this clear. An operation already
            // taken by the writer is rejected by its epoch check; this clear
            // remains the barrier before any subsequently enqueued entries.
            writeOperations.clear()
            writeOperations.addLast(WriteOperation(epoch = clearEpoch, clear = true))
            scheduleWriterLocked(context)
        }
    }
}
