package com.sleepmate.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.admin.DevicePolicyManager
import android.content.BroadcastReceiver
import android.content.ComponentName
import android.content.Context
import android.content.pm.PackageManager
import android.content.Intent
import android.content.IntentFilter
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.TotalCaptureResult
import android.os.Build
import android.os.IBinder
import android.app.AppOpsManager
import android.app.usage.UsageEvents
import android.app.usage.UsageStatsManager
import android.os.Process
import android.os.PowerManager
import android.os.SystemClock
import android.provider.Settings
import android.util.Log
import android.graphics.Bitmap
import android.graphics.Rect
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.view.KeyEvent
import androidx.camera.core.CameraState
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector
import androidx.core.app.NotificationCompat
import androidx.lifecycle.LifecycleService
import androidx.lifecycle.Observer
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.LinkedHashSet
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

class ProtectionService : LifecycleService(), SensorEventListener {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    @Volatile private var detector: FaceDetector? = null
    @Volatile private var eyeRecoveryDetector: MlKitFaceDetector? = null
    @Volatile private var eyeRecoveryInitializationFailed = false
    @Volatile private var openVinoEyeClassifier: OpenVinoEyeClassifier? = null
    @Volatile private var openVinoInitializationFailed = false
    private val detectorLock = Any()
    private val detectorClosing = AtomicBoolean(false)
    private val inFlightDetectorTasks = AtomicInteger(0)
    @Volatile private var faceValidationEngine: FaceValidationEngine? = null
    private val faceValidationLock = Any()
    @Volatile private var activeImageAnalysis: ImageAnalysis? = null
    @Volatile private var activeExposureController: CameraExposureController? = null
    private lateinit var sensorManager: SensorManager
    private lateinit var usageStatsManager: UsageStatsManager

    private var targetAppForeground = false
    private var lastForegroundPackage: String? = null
    private var lastForegroundEventTimestamp = 0L
    private var lastUsageEventQueryAt = 0L
    // UsageEvents activity lifecycle events are per-Activity, not per-package.
    // Keep every resumed Activity so one Activity pausing cannot hide another
    // still-resumed Activity belonging to the same selected app.
    private val resumedActivities = LinkedHashMap<String, Long>()
    // The most recently resumed Activity is the best available UsageStats proxy
    // for the currently foreground app. Older resumed records can become stale
    // when an OEM/force-stop path omits a matching PAUSED event.
    private var latestResumedActivityKey: String? = null
    private val processedUsageEvents = LinkedHashSet<String>()
    private var foregroundMonitorJob: Job? = null
    private var lastMonitorHeartbeatAt = 0L
    private var lastLoggedForegroundPackage: String? = null
    private var lastStartAction: String = "尚未收到启动请求"
    private var lastStartId: Int = 0
    private var sensorRegistered = false
    private var sensorRegisteredAtElapsedMs = 0L
    @Volatile private var lastSensorEventAtElapsedMs = 0L
    @Volatile private var firstSuccessfulFrameArrivalElapsedMs = 0L
    @Volatile private var lastSuccessfulFrameArrivalElapsedMs = 0L
    @Volatile private var maxSuccessfulFrameGapMs = 0L
    @Volatile private var awakeConfirmedInWindow = false
    @Volatile private var firstEyeStateFrameAtElapsedMs = 0L
    @Volatile private var faceMissingFramesInWindow = 0
    @Volatile private var validationRejectedFramesInWindow = 0
    @Volatile private var faceCandidatesInWindow = 0
    @Volatile private var rejectedInvalidFrameDimensionsInWindow = 0
    @Volatile private var rejectedInvalidFaceBoundsInWindow = 0
    @Volatile private var rejectedFaceBoundsOutsideImageInWindow = 0
    @Volatile private var rejectedFaceBoundsExceedImageInWindow = 0
    @Volatile private var rejectedFaceTooSmallInWindow = 0
    @Volatile private var reliableEyeFramesInWindow = 0
    @Volatile private var unknownEyeFramesInWindow = 0
    @Volatile private var unknownNoFaceFramesInWindow = 0
    @Volatile private var unknownFaceRejectedFramesInWindow = 0
    @Volatile private var unknownTrackingNoTargetFramesInWindow = 0
    @Volatile private var unknownEyeProbabilityInvalidFramesInWindow = 0
    @Volatile private var unknownValidationErrorFramesInWindow = 0
    @Volatile private var unknownDiagnosticSamplesInWindow = 0
    @Volatile private var bothEyesOpenFramesInWindow = 0
    @Volatile private var detectorFailureFramesInWindow = 0
    private val cameraInputDiagnosticFramesLoggedInWindow = AtomicInteger(0)
    private val cameraInputNullFrameLoggedInWindow = AtomicBoolean(false)
    private val mlKitResultDiagnosticSamplesInWindow = AtomicInteger(0)
    @Volatile private var verboseCameraDiagnosticsInWindow = false
    @Volatile private var eyeDiagnosticSamplesInWindow = 0
    @Volatile private var lastLeftEyeProbabilityInWindow: Float? = null
    @Volatile private var lastRightEyeProbabilityInWindow: Float? = null
    private data class CameraWindowResult(
        val analysisWindowValid: Boolean,
        val awakeConfirmed: Boolean
    )
    @Volatile private var cameraTaskDrainTimedOutInWindow = false
    private val cameraWindowStateLock = Any()
    private var lastActivityAt = 0L
    private var stillSince = 0L
    private var motionDiagnosticWindowStartedAtElapsedMs = 0L
    private var motionDiagnosticSampleCount = 0
    private var motionDiagnosticMotionSampleCount = 0
    private var motionDiagnosticStillSampleCount = 0
    private var motionDiagnosticStateTransitionCount = 0
    private var lastMotionDiagnosticClassification: Boolean? = null
    @Volatile private var validFrameAnalyzedInWindow = false
    @Volatile private var analyzedFrameCount = 0
    @Volatile private var analyzerCallbackCountInWindow = 0
    @Volatile private var analyzeFrameEntryCountInWindow = 0
    @Volatile private var staleWindowDropCountInWindow = 0
    @Volatile private var triggeredDropCountInWindow = 0
    @Volatile private var screenOffDropCountInWindow = 0
    @Volatile private var targetForegroundDropCountInWindow = 0
    @Volatile private var detectorUnavailableCountInWindow = 0
    @Volatile private var imageNullCountInWindow = 0
    @Volatile private var mlKitSubmittedCountInWindow = 0
    @Volatile private var mlKitSuccessCountInWindow = 0
    @Volatile private var mlKitFailureCountInWindow = 0
    @Volatile private var mlKitCompleteCountInWindow = 0
    @Volatile private var framesWithFaceInWindow = 0
    private var serviceCreatedAtElapsed = 0L
    private val triggered = AtomicBoolean(false)
    @Volatile private var screenInteractive = true
    @Volatile private var lastNotificationMessage: String? = null

    private var detectionJob: Job? = null
    private var cameraJob: Job? = null
    private var protectionJob: Job? = null
    private val cameraMutex = Mutex()
    @Volatile private var cameraWindowId = 0L
    private val screenReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            when (intent?.action) {
                Intent.ACTION_SCREEN_OFF -> {
                    SleepMateLog.add(this@ProtectionService, "屏幕关闭广播；暂停前台应用监测")
                    screenInteractive = false
                    stopForegroundMonitor()
                    // Screen-off is an explicit termination condition for a committed
                    // protection run; cancel it before clearing the candidate state.
                    protectionJob?.cancel()
                    protectionJob = null
                    triggered.set(false)
                    detectionJob?.cancel()
                    detectionJob = null
                    cameraJob?.cancel()
                    cameraJob = null
                    stillSince = 0L
                    synchronized(cameraWindowStateLock) {
                        cameraWindowId++
                        resetOpenEyeConfirmationLocked()
                    }
                    unregisterMotionSensor("屏幕关闭", "暂停全部检测")
                    updateNotification("屏幕已关闭；睡眠检测与摄像头已停止")
                }
                Intent.ACTION_SCREEN_ON -> {
                    screenInteractive = true
                    SleepMateLog.add(this@ProtectionService, "屏幕亮起广播；检查并恢复前台应用监测")
                    if (hasUsageAccess()) startForegroundMonitor()
                    refreshForegroundState()
                    resumeMonitoringIfEligible()
                    if (!targetAppForeground) {
                        updateNotification("已离开所选应用，睡眠检测已暂停")
                    }
                }
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        serviceCreatedAtElapsed = SystemClock.elapsedRealtime()
        val instanceId = System.identityHashCode(this)
        val lifecyclePrefs = getSharedPreferences(PREFERENCES_NAME, Context.MODE_PRIVATE)
        val previousInstanceId = lifecyclePrefs.getInt("last_service_instance", 0)
        val previousPid = lifecyclePrefs.getInt("last_service_pid", -1)
        val previousCreatedAt = lifecyclePrefs.getLong("last_service_created_at", 0L)
        if (previousInstanceId != 0) {
            SleepMateLog.add(this, "检测到上一次服务实例记录；previousInstance=$previousInstanceId；previousPid=$previousPid；previousCreatedElapsed=$previousCreatedAt；currentInstance=$instanceId；currentPid=${Process.myPid()}；pidChanged=${previousPid != Process.myPid()}；说明=记录可确认实例变化，但不能单凭此记录确定系统回收原因")
        }
        lifecyclePrefs.edit().putInt("last_service_instance", instanceId).putInt("last_service_pid", Process.myPid()).putLong("last_service_created_at", serviceCreatedAtElapsed).apply()
        SleepMateLog.add(this, "服务实例创建；instance=$instanceId；pid=${Process.myPid()}；elapsedRealtime=$serviceCreatedAtElapsed；期望保持开启=${isProtectionDesired(this)}；说明=等待系统调用onStartCommand后再决定是否启动前台服务")
        createNotificationChannel()
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        usageStatsManager = getSystemService(Context.USAGE_STATS_SERVICE) as UsageStatsManager
        screenInteractive = (getSystemService(Context.POWER_SERVICE) as PowerManager).isInteractive
        val filter = IntentFilter().apply {
            addAction(Intent.ACTION_SCREEN_ON)
            addAction(Intent.ACTION_SCREEN_OFF)
        }
        if (Build.VERSION.SDK_INT >= 33) {
            registerReceiver(screenReceiver, filter, RECEIVER_NOT_EXPORTED)
        } else {
            registerReceiver(screenReceiver, filter)
        }

        // A service can be recreated before its start request is redelivered on some
        // device builds. If no onStartCommand arrives, make one bounded recovery request
        // from this newly-created instance instead of waiting for MainActivity to open.
        android.os.Handler(mainLooper).postDelayed({
            if (lastStartId == 0 && isProtectionDesired(this) && !running.value) {
                SleepMateLog.add(this, "服务恢复诊断：实例创建250毫秒后仍未收到onStartCommand；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；running=${running.value}；期望保持开启=true；动作=主动补发一次RECOVER启动请求")
                startRequestPending.set(false)
                try {
                    requestServiceStart(this, ACTION_RECOVER)
                    SleepMateLog.add(this, "服务恢复请求已提交；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；action=$ACTION_RECOVER")
                } catch (e: Exception) {
                    SleepMateLog.add(this, "实例创建后的RECOVER补发失败：${e.javaClass.simpleName}: ${e.message}")
                    Log.e(TAG, "延迟服务恢复请求失败", e)
                }
            }
        }, 250L)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        super.onStartCommand(intent, flags, startId)
        startRequestPending.set(false)
        lastStartAction = intent?.action ?: "系统重建（intent=null）"
        lastStartId = startId
        val isServiceRecreation = intent == null || intent.action == ACTION_RECOVER
        SleepMateLog.add(this, "onStartCommand进入；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；startId=$startId；action=$lastStartAction；服务实例存活=${SystemClock.elapsedRealtime() - serviceCreatedAtElapsed}毫秒；期望保持开启=${isProtectionDesired(this)}；flags=$flags；服务重建=$isServiceRecreation；前台状态=重新查询")
        if (intent?.action == ACTION_STOP) {
            setProtectionDesired(this, false)
            stopSelf()
            return START_NOT_STICKY
        }
        if (!isProtectionDesired(this)) {
            SleepMateLog.add(this, "收到启动/恢复请求，但用户期望状态为关闭；拒绝启动服务；action=${intent?.action ?: "系统重建（intent=null）"}")
            stopSelf(startId)
            return START_NOT_STICKY
        }
        if (intent == null) {
            SleepMateLog.add(this, "系统以null intent重建服务；用户期望保持开启=true；继续初始化前台服务和监测循环")
        }
        running.value = true
        SleepMateLog.add(this, "保护服务收到启动请求；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；action=${intent?.action ?: "系统重建"}；期望保持开启=${isProtectionDesired(this)}；监测循环活动=${foregroundMonitorJob?.isActive == true}")
        val initialNotificationMessage = "睡眠保护已启动，正在等待监测条件"
        lastNotificationMessage = initialNotificationMessage
        startForeground(NOTIFICATION_ID, notification(initialNotificationMessage))
        if (intent?.action == ACTION_SELECTION_CHANGED || intent?.action == ACTION_RECONCILE) {
            if (!hasUsageAccess()) {
                updateNotification("请开启使用情况访问权限")
                return START_STICKY
            }
            startForegroundMonitor()
            refreshForegroundState()
            return START_STICKY
        }
        if (!hasUsageAccess()) {
            updateNotification("请开启使用情况访问权限")
            return START_STICKY
        }
        startForegroundMonitor()
        refreshForegroundState()
        return START_STICKY
    }

    private fun hasUsageAccess(): Boolean {
        val ops = getSystemService(Context.APP_OPS_SERVICE) as AppOpsManager
        return try { ops.checkOpNoThrow(AppOpsManager.OPSTR_GET_USAGE_STATS, Process.myUid(), packageName) == AppOpsManager.MODE_ALLOWED }
        catch (_: Exception) { false }
    }

    private fun startForegroundMonitor() {
        if (!screenInteractive) {
            SleepMateLog.add(this, "未启动前台监测循环：屏幕处于关闭状态")
            return
        }
        if (foregroundMonitorJob?.isActive == true) return
        lastMonitorHeartbeatAt = SystemClock.elapsedRealtime()
        SleepMateLog.add(this, "前台应用监测循环已启动；心跳日志间隔=${MONITOR_HEARTBEAT_LOG_INTERVAL_MS / 60_000L}分钟；屏幕亮起=$screenInteractive")
        foregroundMonitorJob = scope.launch {
            while (isActive) {
                try {
                    refreshForegroundState()
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    SleepMateLog.add(this@ProtectionService, "前台监测循环异常，稍后继续：${e.javaClass.simpleName}: ${e.message}")
                    Log.e(TAG, "前台应用监测循环执行失败", e)
                }
                val now = SystemClock.elapsedRealtime()
                if (now - lastMonitorHeartbeatAt >= MONITOR_HEARTBEAT_LOG_INTERVAL_MS) {
                    lastMonitorHeartbeatAt = now
                    SleepMateLog.add(this@ProtectionService, "前台监测心跳正常；instance=${System.identityHashCode(this@ProtectionService)}；pid=${Process.myPid()}；循环活动=${foregroundMonitorJob?.isActive == true}；屏幕亮起=$screenInteractive；目标应用前台=$targetAppForeground；最近识别=$lastForegroundPackage")
                }
                delay(if (targetAppForeground) ACTIVE_FOREGROUND_POLL_MS else IDLE_FOREGROUND_POLL_MS)
            }
        }
    }

    private fun stopForegroundMonitor() {
        if (foregroundMonitorJob != null) SleepMateLog.add(this, "前台应用监测循环已请求停止/暂停")
        foregroundMonitorJob?.cancel()
        foregroundMonitorJob = null
    }

    private fun refreshForegroundState(): Boolean {
        if (!screenInteractive) return false
        if (!hasUsageAccess()) { setTargetAppForeground(false); return false }
        val selected = MediaAppPreferences.getSelectedPackages(this)
        val now = System.currentTimeMillis()
        // Every new service instance starts with empty in-memory event state.
        // Its first query rebuilds the foreground estimate from the original
        // 10-second UsageEvents window; no persisted state is trusted.
        val eventWindowStart = if (lastUsageEventQueryAt == 0L) {
            now - INITIAL_USAGE_EVENT_WINDOW_MS
        } else {
            (lastUsageEventQueryAt - USAGE_EVENT_OVERLAP_MS).coerceAtLeast(0L)
        }
        val events = try {
            usageStatsManager.queryEvents(eventWindowStart, now)
        } catch (e: Exception) {
            SleepMateLog.add(
                this,
                "UsageStats前台事件查询失败：${e.javaClass.simpleName}: ${e.message}；本轮不更新前台状态，稍后重试"
            )
            Log.e(TAG, "前台应用事件查询失败", e)
            setTargetAppForeground(false)
            return false
        }

        val event = UsageEvents.Event()
        while (events.hasNextEvent()) {
            events.getNextEvent(event)
            val className = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                event.className
            } else {
                null
            }
            val eventKey = "${event.timeStamp}:${event.eventType}:${event.packageName}:${className.orEmpty()}"
            if (!processedUsageEvents.add(eventKey)) continue
            if (processedUsageEvents.size > MAX_REMEMBERED_USAGE_EVENTS) {
                processedUsageEvents.remove(processedUsageEvents.firstOrNull())
            }

            // ACTIVITY_RESUMED/PAUSED are the API 29+ names for the legacy
            // MOVE_TO_FOREGROUND/BACKGROUND event values. Do not list both aliases
            // in a when branch: they are the same integer constants.
            val eventTypeName = when (event.eventType) {
                UsageEvents.Event.ACTIVITY_RESUMED -> "RESUMED"
                UsageEvents.Event.ACTIVITY_PAUSED -> "PAUSED"
                else -> null
            }
            val activityKey = "${event.packageName}\u0000${className ?: "<unknown-activity>"}"
            when (event.eventType) {
                UsageEvents.Event.ACTIVITY_RESUMED -> {
                    resumedActivities[activityKey] = event.timeStamp
                    latestResumedActivityKey = activityKey
                    if (event.timeStamp > lastForegroundEventTimestamp) {
                        lastForegroundEventTimestamp = event.timeStamp
                    }
                }
                UsageEvents.Event.ACTIVITY_PAUSED -> {
                    resumedActivities.remove(activityKey)
                    // Do not fall back to an older RESUMED record here: it may be
                    // stale if Android/OEM lifecycle events were missed. Wait for
                    // the next RESUMED event to establish the foreground again.
                    if (latestResumedActivityKey == activityKey) {
                        latestResumedActivityKey = null
                    }
                }
            }
            if (eventTypeName != null) {
                val eventPackage = event.packageName
                val relevant = eventPackage in selected ||
                    eventPackage == lastForegroundPackage ||
                    eventPackage == packageName ||
                    eventPackage == getDefaultLauncherPackage()
                if (relevant) {
                    val activePages = resumedActivities.entries
                        .filter { it.key.substringBefore('\u0000') in selected }
                        .joinToString(",") { entry ->
                            "${entry.key.substringBefore('\u0000')}/${entry.key.substringAfter('\u0000')}@${entry.value}"
                        }
                    SleepMateLog.add(
                        this,
                        "前台Activity事件诊断：type=$eventTypeName；package=$eventPackage；class=${className ?: "<null>"}；timestamp=${event.timeStamp}；className为空=${className == null}；处理后所选应用恢复页面=[${activePages.ifEmpty { "无" }}]"
                    )
                }
            }
        }

        lastUsageEventQueryAt = now
        val foreground = latestResumedActivityKey
            ?.substringBefore('\u0000')
        lastForegroundPackage = foreground
        val selectedAppResumed = foreground in selected
        if (lastLoggedForegroundPackage != foreground) {
            SleepMateLog.add(this, "前台应用识别变化：${lastLoggedForegroundPackage ?: "无/未知"} → ${foreground ?: "无/未知"}；所选应用仍有恢复中的页面=$selectedAppResumed")
            lastLoggedForegroundPackage = foreground
        }
        setTargetAppForeground(selectedAppResumed)
        return true
    }

    private fun getDefaultLauncherPackage(): String? {
        return try {
            val homeIntent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_HOME)
            packageManager.resolveActivity(homeIntent, PackageManager.MATCH_DEFAULT_ONLY)
                ?.activityInfo?.packageName
        } catch (_: Exception) {
            null
        }
    }

    private fun setTargetAppForeground(active: Boolean) {
        if (targetAppForeground == active) return
        targetAppForeground = active
        SleepMateLog.add(this, if (active) "所选监测应用进入前台；恢复睡眠检测" else "已离开全部所选监测应用；暂停睡眠检测")
        if (active) {
            // A foreground transition after formal sleep-candidate commitment must
            // not erase that commitment or restart detection during HOME/lock.
            if (protectionJob?.isActive == true) {
                SleepMateLog.add(this, "所选应用重新进入前台；正式保护流程仍在执行，不清除睡眠候选状态")
                return
            }
            lastActivityAt = SystemClock.elapsedRealtime()
            stillSince = 0L
            triggered.set(false)
            if (screenInteractive) {
                val minutes = DetectionIntervalPreferences.getMinutes(this)
                updateNotification("已进入所选应用；${minutes}分钟后启动静止检测")
                scheduleDetection(DetectionIntervalPreferences.getIntervalMs(this), requireIdle = true)
            }
        } else {
            detectionJob?.cancel()
            cameraJob?.cancel()
            unregisterMotionSensor("离开所选应用", "暂停检测")
            // Once formal protection has been queued, leaving the selected app must not
            // clear its triggered state or cancel the HOME/lock sequence.
            if (protectionJob?.isCompleted != false) {
                triggered.set(false)
            }
            synchronized(cameraWindowStateLock) {
                cameraWindowId++
                resetOpenEyeConfirmationLocked()
            }
            updateNotification("已离开所选应用，睡眠检测已暂停")
        }
    }

    private fun resumeMonitoringIfEligible() {
        if (!screenInteractive || !targetAppForeground || triggered.get()) return
        lastActivityAt = SystemClock.elapsedRealtime()
        stillSince = 0L
        val intervalMinutes = DetectionIntervalPreferences.getMinutes(this)
        updateNotification("屏幕已亮起且所选应用仍在前台；${intervalMinutes}分钟后启动静止检测")
        scheduleDetection(DetectionIntervalPreferences.getIntervalMs(this), requireIdle = true)
    }

    private fun registerMotionSensor() {
        if (sensorRegistered) return
        val sensor = try {
            sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        } catch (e: Exception) {
            SleepMateLog.record(this, "motion sensor lookup FAILED error=${e.javaClass.simpleName}:${e.message ?: "no message"}")
            null
        } ?: run {
            SleepMateLog.record(this, "motion sensor unavailable: accelerometer not found")
            return
        }
        // Sample at approximately 3.3 Hz without batching so movement callbacks are not delayed.
        // A missing sensor or failed registration is treated as a technical failure;
        // scheduleDetection retries at the user's configured interval, not in a rapid loop.
        sensorRegistered = try {
            sensorManager.registerListener(
                this,
                sensor,
                MOTION_SENSOR_SAMPLING_PERIOD_US,
                MOTION_SENSOR_MAX_REPORT_LATENCY_US
            )
        } catch (e: Exception) {
            SleepMateLog.record(this, "motion sensor registration FAILED error=${e.javaClass.simpleName}:${e.message ?: "no message"}")
            false
        }
        sensorRegisteredAtElapsedMs = if (sensorRegistered) SystemClock.elapsedRealtime() else 0L
        lastSensorEventAtElapsedMs = 0L
        stillSince = 0L
        SleepMateLog.record(this, "motion sensor register result=$sensorRegistered")
    }

    private fun unregisterMotionSensor(reason: String, nextStage: String) {
        val wasRegistered = sensorRegistered
        val registeredDurationMs = if (sensorRegisteredAtElapsedMs > 0L) {
            (SystemClock.elapsedRealtime() - sensorRegisteredAtElapsedMs).coerceAtLeast(0L)
        } else {
            0L
        }
        if (!wasRegistered) {
            SleepMateLog.add(this, "运动传感器注销跳过；原因=$reason；注销前已注册=false；下一阶段=$nextStage")
            return
        }
        flushMotionDiagnosticSummary("传感器监听结束：$reason")
        sensorManager.unregisterListener(this)
        sensorRegistered = false
        sensorRegisteredAtElapsedMs = 0L
        lastSensorEventAtElapsedMs = 0L
        stillSince = 0L
        SleepMateLog.add(this, "运动传感器已注销；原因=$reason；注销前已注册=true；注销调用=已执行；本轮注册时长=${registeredDurationMs}ms；下一阶段=$nextStage")
    }

    private fun recordMotionDiagnosticSample(now: Long, isMotion: Boolean) {
        if (motionDiagnosticWindowStartedAtElapsedMs == 0L) {
            motionDiagnosticWindowStartedAtElapsedMs = now
        }
        motionDiagnosticSampleCount++
        if (isMotion) motionDiagnosticMotionSampleCount++ else motionDiagnosticStillSampleCount++
        val previous = lastMotionDiagnosticClassification
        if (previous != null && previous != isMotion) {
            motionDiagnosticStateTransitionCount++
        }
        lastMotionDiagnosticClassification = isMotion
        if (now - motionDiagnosticWindowStartedAtElapsedMs >= 60_000L) {
            flushMotionDiagnosticSummary("60秒统计窗口")
        }
    }

    private fun flushMotionDiagnosticSummary(reason: String) {
        val sampleCount = motionDiagnosticSampleCount
        val transitionCount = motionDiagnosticStateTransitionCount
        if (sampleCount > 0 && transitionCount >= 4) {
            val elapsedMs = (SystemClock.elapsedRealtime() - motionDiagnosticWindowStartedAtElapsedMs).coerceAtLeast(0L)
            SleepMateLog.add(
                this,
                "运动/静止状态频繁切换汇总：时长=${elapsedMs}ms；采样=${sampleCount}；运动样本=${motionDiagnosticMotionSampleCount}；静止样本=${motionDiagnosticStillSampleCount}；状态切换=${transitionCount}；原因=${reason}"
            )
        }
        motionDiagnosticWindowStartedAtElapsedMs = 0L
        motionDiagnosticSampleCount = 0
        motionDiagnosticMotionSampleCount = 0
        motionDiagnosticStillSampleCount = 0
        motionDiagnosticStateTransitionCount = 0
        lastMotionDiagnosticClassification = null
    }

    override fun onSensorChanged(event: SensorEvent?) {
        // Ignore late callbacks after the accelerometer has been unregistered.
        if (!sensorRegistered || !screenInteractive || !targetAppForeground || triggered.get() ||
            event?.sensor?.type != Sensor.TYPE_ACCELEROMETER) return
        val magnitude = kotlin.math.sqrt(
            event.values[0] * event.values[0] +
            event.values[1] * event.values[1] +
            event.values[2] * event.values[2]
        )
        val now = SystemClock.elapsedRealtime()
        val wasStill = stillSince > 0L
        lastSensorEventAtElapsedMs = now
        val isMotion = kotlin.math.abs(magnitude - SensorManager.GRAVITY_EARTH) > MOVEMENT_THRESHOLD
        recordMotionDiagnosticSample(now, isMotion)
        if (isMotion) {
            if (wasStill || cameraJob?.isActive == true) {
                SleepMateLog.addVerbose(this, "motion detected; camera cancelled and selected detection interval restarted")
            }
            lastActivityAt = now
            stillSince = 0L
            cameraJob?.cancel()
            // End this sensor round immediately. The next round starts only after
            // the full user-configured waiting interval has elapsed.
            val minutes = DetectionIntervalPreferences.getMinutes(this)
            unregisterMotionSensor("检测到手机活动", "重新等待${minutes}分钟")
            updateNotificationIfChanged("检测到手机活动；传感器已停止，${minutes}分钟后重新检测")
            scheduleDetection(DetectionIntervalPreferences.getIntervalMs(this), requireIdle = true)
        } else if (stillSince == 0L) {
            stillSince = now
            SleepMateLog.addVerbose(this, "phone became still; 8-second stillness timer started")
        }
    }

    private fun scheduleDetection(delayMs: Long, requireIdle: Boolean = false) {
        SleepMateLog.addVerbose(
            this,
            "detection scheduled delayMs=${delayMs.coerceAtLeast(0L)} requireIdle=$requireIdle " +
                "foreground=$targetAppForeground screenOn=$screenInteractive"
        )
        detectionJob?.cancel()
        if (!screenInteractive || !targetAppForeground || triggered.get()) return
        detectionJob = scope.launch {
            delay(delayMs.coerceAtLeast(0L))
            if (!screenInteractive || !targetAppForeground || triggered.get()) return@launch
            val now = SystemClock.elapsedRealtime()
            if (requireIdle) {
                val idleFor = now - lastActivityAt
                val requiredIntervalMs = DetectionIntervalPreferences.getIntervalMs(this@ProtectionService)
                if (idleFor < requiredIntervalMs) {
                    val remainingMs = requiredIntervalMs - idleFor
                    // A stale/overlapping schedule must never leave the accelerometer
                    // active while the configured full waiting interval is incomplete.
                    unregisterMotionSensor("完整检测间隔尚未满足", "继续等待剩余时间")
                    val remainingMinutes = ((remainingMs + 59_999L) / 60_000L).coerceAtLeast(1L)
                    updateNotificationIfChanged("仍在等待完整检测间隔；约剩余${remainingMinutes}分钟")
                    SleepMateLog.addVerbose(
                        this@ProtectionService,
                        "full idle interval not reached; idleForMs=$idleFor remainingMs=$remainingMs; sensor registration deferred"
                    )
                    scheduleDetection(remainingMs, requireIdle = true)
                    return@launch
                }
            }

            // The complete configured wait must elapse before the accelerometer
            // is registered. It remains unregistered throughout any remaining wait.
            if (!(sensorRegistered && lastSensorEventAtElapsedMs == 0L)) {
                updateNotificationIfChanged("检测间隔已结束；正在检查运动传感器状态")
            }
            if (!sensorRegistered) {
                SleepMateLog.record(this@ProtectionService, "完整检测间隔已满足；开始注册运动传感器")
                registerMotionSensor()
                if (!sensorRegistered) {
                    val retryIntervalMs = DetectionIntervalPreferences.getIntervalMs(this@ProtectionService)
                    SleepMateLog.record(
                        this@ProtectionService,
                        "motion sensor registration unavailable; retrying after configured interval=" + retryIntervalMs + "ms"
                    )
                    updateNotification("运动传感器暂不可用；按设定间隔重新检测")
                    scheduleDetection(retryIntervalMs)
                    return@launch
                }
            }
            if (!isActive) return@launch

            // Use a timestamp captured after registerMotionSensor(). The earlier
            // schedule timestamp predates registration and can produce a negative
            // registrationAgeMs on the first sample check.
            val sensorCheckNow = SystemClock.elapsedRealtime()
            val sensorSampleIsFresh = lastSensorEventAtElapsedMs > 0L &&
                sensorCheckNow - lastSensorEventAtElapsedMs <= SENSOR_EVENT_STALE_TIMEOUT_MS
            val sensorRegistrationAgeMs = if (sensorRegisteredAtElapsedMs > 0L) {
                sensorCheckNow - sensorRegisteredAtElapsedMs
            } else {
                Long.MAX_VALUE
            }
            if (!sensorSampleIsFresh) {
                if (lastSensorEventAtElapsedMs == 0L && sensorRegistrationAgeMs <= SENSOR_INITIAL_SAMPLE_TIMEOUT_MS) {
                    val remainingSampleWaitMs = SENSOR_INITIAL_SAMPLE_TIMEOUT_MS - sensorRegistrationAgeMs
                    SleepMateLog.record(
                        this@ProtectionService,
                        "waiting for first accelerometer sample; registrationAgeMs=$sensorRegistrationAgeMs remainingMs=$remainingSampleWaitMs"
                    )
                    updateNotificationIfChanged("正在等待首个有效运动传感器数据")
                    scheduleDetection(remainingSampleWaitMs.coerceAtLeast(250L), requireIdle)
                    return@launch
                }
                SleepMateLog.record(
                    this@ProtectionService,
                    "motion sensor sampling invalid; fresh=$sensorSampleIsFresh registrationAgeMs=$sensorRegistrationAgeMs " +
                        "registeredAt=$sensorRegisteredAtElapsedMs lastEventAt=$lastSensorEventAtElapsedMs now=$now"
                )
                val retryIntervalMs = DetectionIntervalPreferences.getIntervalMs(this@ProtectionService)
                unregisterMotionSensor("传感器数据无效", "按设定间隔重试")
                SleepMateLog.record(
                    this@ProtectionService,
                    "motion sensor sampling invalid; retrying after configured interval=" + retryIntervalMs + "ms"
                )
                updateNotification("运动传感器数据无效；按设定间隔重新检测")
                scheduleDetection(retryIntervalMs)
                return@launch
            }

            val stillFor = if (stillSince == 0L) 0L else sensorCheckNow - stillSince
            if (stillFor < PHONE_STILL_REQUIRED_MS) {
                updateNotificationIfChanged("手机已静止，等待连续静止约8秒")
                scheduleDetection((PHONE_STILL_REQUIRED_MS - stillFor).coerceAtLeast(1000L), requireIdle)
                return@launch
            }

            val power = getSystemService(Context.POWER_SERVICE) as PowerManager
            if (!power.isInteractive || !screenInteractive) {
                SleepMateLog.record(this@ProtectionService, "camera start skipped: screen is off")
                return@launch
            }
            SleepMateLog.record(this@ProtectionService, "phone still for ${stillFor}ms; starting camera window")
            startCameraCheck()
        }
    }

    private fun startCameraCheck() {
        if (cameraJob?.isActive == true || !screenInteractive || !targetAppForeground || triggered.get()) return
        cameraJob = scope.launch {
            updateNotification("正在进行最多10秒双眼睁开确认")
            SleepMateLog.record(this@ProtectionService, "camera round started; maximumAnalysisMs=$CAMERA_WINDOW_MS")
            var roundResult: CameraWindowResult? = null
            var failureReason: String? = null
            try {
                roundResult = runCameraWindow()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                failureReason = e.javaClass.simpleName + ": " + (e.message ?: "no message")
                SleepMateLog.record(
                    this@ProtectionService,
                    "camera round technical failure: $failureReason"
                )
            } finally {
                if (!triggered.get()) unregisterMotionSensor("摄像头检测结束", "根据检测结果安排下一轮")
            }

            if (!isActive || !screenInteractive || !targetAppForeground || triggered.get()) {
                return@launch
            }

            val retryIntervalMs = DetectionIntervalPreferences.getIntervalMs(this@ProtectionService)
            val result = roundResult
            when {
                result == null -> {
                    SleepMateLog.record(
                        this@ProtectionService,
                        "camera round invalid; no result; reason=" + (failureReason ?: "unknown")
                    )
                    updateNotification("本轮摄像头检测无效；按设定间隔重新检测")
                    scheduleDetection(retryIntervalMs)
                }

                !result.analysisWindowValid -> {
                    SleepMateLog.record(
                        this@ProtectionService,
                        "camera window technically invalid; no sleep candidate; reason=" +
                            (failureReason ?: "insufficient_valid_analysis")
                    )
                    updateNotification("本轮检测数据不足；按设定间隔重新检测")
                    scheduleDetection(retryIntervalMs)
                }

                result.awakeConfirmed -> {
                    val minutes = DetectionIntervalPreferences.getMinutes(this@ProtectionService)
                    SleepMateLog.record(
                        this@ProtectionService,
                        "awake confirmed; next normal recheck in " + minutes + " minutes"
                    )
                    updateNotification("已连续确认双眼同时睁开；约" + minutes + "分钟后复查")
                    scheduleDetection(retryIntervalMs)
                }

                else -> {
                    enterSleepCandidate("camera_window_ended_without_awake_confirmation")
                }
            }
        }
    }

    @OptIn(ExperimentalCamera2Interop::class)
    private suspend fun runCameraWindow(): CameraWindowResult = cameraMutex.withLock {
        verboseCameraDiagnosticsInWindow = SleepMateLog.isVerboseCameraDiagnosticsEnabled(this)
        val windowId = synchronized(cameraWindowStateLock) {
            resetOpenEyeConfirmationLocked()
            faceValidationEngine = FaceValidationEngine()
            validFrameAnalyzedInWindow = false
            analyzedFrameCount = 0
            analyzerCallbackCountInWindow = 0
            analyzeFrameEntryCountInWindow = 0
            staleWindowDropCountInWindow = 0
            triggeredDropCountInWindow = 0
            screenOffDropCountInWindow = 0
            targetForegroundDropCountInWindow = 0
            detectorUnavailableCountInWindow = 0
            imageNullCountInWindow = 0
            mlKitSubmittedCountInWindow = 0
            mlKitSuccessCountInWindow = 0
            mlKitFailureCountInWindow = 0
            mlKitCompleteCountInWindow = 0
            framesWithFaceInWindow = 0
            faceMissingFramesInWindow = 0
            validationRejectedFramesInWindow = 0
            faceCandidatesInWindow = 0
            rejectedInvalidFrameDimensionsInWindow = 0
            rejectedInvalidFaceBoundsInWindow = 0
            rejectedFaceBoundsOutsideImageInWindow = 0
            rejectedFaceBoundsExceedImageInWindow = 0
            rejectedFaceTooSmallInWindow = 0
            reliableEyeFramesInWindow = 0
            unknownEyeFramesInWindow = 0
            unknownNoFaceFramesInWindow = 0
            unknownFaceRejectedFramesInWindow = 0
            unknownTrackingNoTargetFramesInWindow = 0
            unknownEyeProbabilityInvalidFramesInWindow = 0
            unknownValidationErrorFramesInWindow = 0
            unknownDiagnosticSamplesInWindow = 0
            bothEyesOpenFramesInWindow = 0
            detectorFailureFramesInWindow = 0
            cameraInputDiagnosticFramesLoggedInWindow.set(0)
            cameraInputNullFrameLoggedInWindow.set(false)
            eyeDiagnosticSamplesInWindow = 0
            mlKitResultDiagnosticSamplesInWindow.set(0)
            lastLeftEyeProbabilityInWindow = null
            lastRightEyeProbabilityInWindow = null
            firstEyeStateFrameAtElapsedMs = 0L
            firstSuccessfulFrameArrivalElapsedMs = 0L
            lastSuccessfulFrameArrivalElapsedMs = 0L
            maxSuccessfulFrameGapMs = 0L
            cameraTaskDrainTimedOutInWindow = false
            ++cameraWindowId
        }
        var analysis: ImageAnalysis? = null
        var provider: ProcessCameraProvider? = null
        var exposureController: CameraExposureController? = null
        var analysisDetached = false
        SleepMateLog.record(
            this,
            "camera window #$windowId opening; duration=${CAMERA_WINDOW_MS}ms; selector=DEFAULT_FRONT_CAMERA; verboseCameraDiagnostics=$verboseCameraDiagnosticsInWindow"
        )
        try {
            val cameraPermissionGranted = checkSelfPermission(android.Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

            if (!cameraPermissionGranted) throw SecurityException("CAMERA permission not granted")
            SleepMateLog.record(this, "camera permission granted")
            if (verboseCameraDiagnosticsInWindow) {
                SleepMateLog.addCameraVerbose(
                    this,
                    "ML Kit face detector config: performance=ACCURATE landmark=ALL classification=ALL contour=ALL " +
                        "input=rotated bitmap → adaptive Gamma + CLAHE → InputImage.fromBitmap"
                )
            }
            SleepMateLog.record(this, "waiting for ProcessCameraProvider; timeout=${CAMERA_PROVIDER_TIMEOUT_MS}ms")
            val future = ProcessCameraProvider.getInstance(this)
            val resolvedProvider = withTimeoutOrNull(CAMERA_PROVIDER_TIMEOUT_MS) {
                suspendCancellableCoroutine<ProcessCameraProvider> { cont ->
                    future.addListener({
                        try {
                            if (cont.isActive) cont.resume(future.get())
                        } catch (e: Exception) {
                            if (cont.isActive) cont.resumeWithException(e)
                        }
                    }, cameraExecutor)
                }
            } ?: throw IllegalStateException("Camera provider initialization timed out")
            provider = resolvedProvider
            val frontCameraAvailable = resolvedProvider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)
            SleepMateLog.record(this, "camera provider ready; frontCameraAvailable=$frontCameraAvailable")

            if (!frontCameraAvailable) throw IllegalStateException("Front camera is unavailable")
            val imageAnalysisBuilder = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            Camera2Interop.Extender(imageAnalysisBuilder).setSessionCaptureCallback(
                object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(
                        session: CameraCaptureSession,
                        request: CaptureRequest,
                        result: TotalCaptureResult
                    ) {
                        exposureController?.onCaptureResult(result)
                    }
                }
            )
            val imageAnalysis = imageAnalysisBuilder.build()
            analysis = imageAnalysis
            activeImageAnalysis = imageAnalysis
            imageAnalysis.setAnalyzer(cameraExecutor) { proxy ->
                analyzerCallbackCountInWindow++
                analyzeFrame(proxy, windowId)
            }
            SleepMateLog.record(this, "binding front camera to service lifecycle")
            val boundCamera = withContext(Dispatchers.Main) {
                resolvedProvider.bindToLifecycle(this@ProtectionService, CameraSelector.DEFAULT_FRONT_CAMERA, imageAnalysis)
            }
            exposureController = CameraExposureController(boundCamera, cameraExecutor) { message ->
                if (verboseCameraDiagnosticsInWindow) {
                    SleepMateLog.addCameraVerbose(this@ProtectionService, message)
                }
            }
            activeExposureController = exposureController
            SleepMateLog.record(this, "front camera bound; exposure capability detection started; analysis started; 10-second maximum timer begins")

            val windowStartedAtElapsedMs = SystemClock.elapsedRealtime()
            while (
                SystemClock.elapsedRealtime() - windowStartedAtElapsedMs < CAMERA_WINDOW_MS &&
                !awakeConfirmedInWindow &&
                !triggered.get()
            ) {
                delay(50L)
            }
            val windowEndedAtElapsedMs = SystemClock.elapsedRealtime()
            val endedEarlyForAwake = awakeConfirmedInWindow
            SleepMateLog.record(
                this,
                "camera analysis ended; reason=${if (endedEarlyForAwake) "awake_confirmed" else "10_second_timeout_or_protection"} " +
                    "elapsedMs=${windowEndedAtElapsedMs - windowStartedAtElapsedMs}; detaching analysis"
            )
            // Stop new frames first, then allow every already-submitted ML Kit task
            // to finish while this window is still current.
            withContext(NonCancellable + Dispatchers.Main) {
                exposureController?.close()
                if (activeExposureController === exposureController) activeExposureController = null
                analysis?.let { useCase ->
                    useCase.clearAnalyzer()
                    provider?.unbind(useCase)
                    if (activeImageAnalysis === useCase) activeImageAnalysis = null
                }
            }
            analysisDetached = true
            val tasksDrained = withTimeoutOrNull(CAMERA_TASK_DRAIN_TIMEOUT_MS) {
                while (inFlightDetectorTasks.get() != 0) delay(25L)
                true
            } ?: false
            if (!tasksDrained) cameraTaskDrainTimedOutInWindow = true
            synchronized(cameraWindowStateLock) {
                if (cameraWindowId == windowId) cameraWindowId++
            }
            val coverageMs = if (firstSuccessfulFrameArrivalElapsedMs > 0L) {
                lastSuccessfulFrameArrivalElapsedMs - firstSuccessfulFrameArrivalElapsedMs
            } else {
                0L
            }
            val leadingGapMs = if (firstSuccessfulFrameArrivalElapsedMs > 0L) {
                firstSuccessfulFrameArrivalElapsedMs - windowStartedAtElapsedMs
            } else {
                Long.MAX_VALUE
            }
            val trailingGapMs = if (lastSuccessfulFrameArrivalElapsedMs > 0L) {
                windowEndedAtElapsedMs - lastSuccessfulFrameArrivalElapsedMs
            } else {
                Long.MAX_VALUE
            }
            val maximumWindowGapMs = maxOf(maxSuccessfulFrameGapMs, leadingGapMs, trailingGapMs)
            val windowValid = validFrameAnalyzedInWindow &&
                analyzedFrameCount >= MIN_VALID_ANALYZED_FRAMES &&
                reliableEyeFramesInWindow > 0 &&
                coverageMs >= MIN_VALID_ANALYSIS_COVERAGE_MS &&
                maximumWindowGapMs <= MAX_VALID_ANALYSIS_FRAME_GAP_MS &&
                !cameraTaskDrainTimedOutInWindow
            SleepMateLog.record(
                this,
                "camera window #$windowId summary: valid=$windowValid verboseCameraDiagnostics=$verboseCameraDiagnosticsInWindow frames=$analyzedFrameCount validOpenVinoEyeFrames=$reliableEyeFramesInWindow " +
                    "analyzerCallbacks=$analyzerCallbackCountInWindow analyzeEntries=$analyzeFrameEntryCountInWindow " +
                    "drops(stale=$staleWindowDropCountInWindow,triggered=$triggeredDropCountInWindow,screenOff=$screenOffDropCountInWindow,targetBackground=$targetForegroundDropCountInWindow) " +
                    "detectorUnavailable=$detectorUnavailableCountInWindow imageNull=$imageNullCountInWindow " +
                    "mlKit(submitted=$mlKitSubmittedCountInWindow,success=$mlKitSuccessCountInWindow,failed=$mlKitFailureCountInWindow,complete=$mlKitCompleteCountInWindow) " +
                    "framesWithFace=$framesWithFaceInWindow " +
                    "coverageMs=$coverageMs maxGapMs=$maximumWindowGapMs drainTimeout=$cameraTaskDrainTimedOutInWindow " +
                    "faceMissing=$faceMissingFramesInWindow validationRejected=$validationRejectedFramesInWindow " +
                    "faceCandidates=$faceCandidatesInWindow reject(invalidFrameDimensions=$rejectedInvalidFrameDimensionsInWindow,invalidFaceBounds=$rejectedInvalidFaceBoundsInWindow,boundsOutside=$rejectedFaceBoundsOutsideImageInWindow,boundsExceed=$rejectedFaceBoundsExceedImageInWindow,tooSmall=$rejectedFaceTooSmallInWindow) " +
                    "openFrames=$bothEyesOpenFramesInWindow validEyeFrames=$reliableEyeFramesInWindow unknownEyeFrames=$unknownEyeFramesInWindow " +
                    "unknownCause(noFace=$unknownNoFaceFramesInWindow,faceRejected=$unknownFaceRejectedFramesInWindow,trackingNoTarget=$unknownTrackingNoTargetFramesInWindow,eyeContourOrClassifierInvalid=$unknownEyeProbabilityInvalidFramesInWindow,validationError=$unknownValidationErrorFramesInWindow) " +
                    "awakeRatio=${if (reliableEyeFramesInWindow > 0) String.format(java.util.Locale.US, "%.1f", bothEyesOpenFramesInWindow.toFloat() / reliableEyeFramesInWindow * 100f) else "0.0"}% " +
                    "unknownRatio=${if (reliableEyeFramesInWindow + unknownEyeFramesInWindow > 0) String.format(java.util.Locale.US, "%.1f", unknownEyeFramesInWindow.toFloat() / (reliableEyeFramesInWindow + unknownEyeFramesInWindow) * 100f) else "100.0"}% " +
                    "lastLeft=$lastLeftEyeProbabilityInWindow lastRight=$lastRightEyeProbabilityInWindow " +
                    "awakeAtWindowEnd=$awakeConfirmedInWindow classifier=OpenVINO-32x32-BGR-normalized-openThreshold=0.50"
            )
            if (verboseCameraDiagnosticsInWindow) {
                SleepMateLog.addCameraVerbose(this, "camera exposure window summary: ${exposureController?.summary() ?: "unavailable"}")
            }
            CameraWindowResult(
                analysisWindowValid = windowValid,
                awakeConfirmed = awakeConfirmedInWindow
            )
        } catch (e: Exception) {
            SleepMateLog.record(this, "camera window #$windowId failed: ${e.javaClass.simpleName}: ${e.message ?: "no message"}")
            throw e
        } finally {
            // Normal completion invalidates before building the result. This guarded
            // fallback invalidates only when cancellation/exception bypassed that path.
            synchronized(cameraWindowStateLock) {
                if (cameraWindowId == windowId) cameraWindowId++
            }
            withContext(NonCancellable + Dispatchers.Main) {
                exposureController?.close()
                if (activeExposureController === exposureController) activeExposureController = null
                if (!analysisDetached) {
                    analysis?.let { useCase ->
                        useCase.clearAnalyzer()
                        provider?.unbind(useCase)
                        if (activeImageAnalysis === useCase) activeImageAnalysis = null
                    }
                }
            }
            withContext(NonCancellable) {
                withTimeoutOrNull(CAMERA_TASK_DRAIN_TIMEOUT_MS) {
                    while (inFlightDetectorTasks.get() != 0) delay(25L)
                }
            }
        }
    }

    // A detector task outlives the coroutine that opened the camera window. Keep
    // the detector and its executor alive until every submitted ML Kit Task completes.
    private fun getFaceValidationEngine(): FaceValidationEngine = synchronized(faceValidationLock) {
        faceValidationEngine ?: FaceValidationEngine().also { faceValidationEngine = it }
    }

    private fun beginDetectorTask(): FaceDetector? = synchronized(detectorLock) {
        if (detectorClosing.get()) return@synchronized null
        val activeDetector = detector ?: run {
            val options = FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                .build()
            FaceDetection.getClient(options).also { detector = it }
        }
        if (eyeRecoveryDetector == null && !eyeRecoveryInitializationFailed) {
            try {
                eyeRecoveryDetector = MlKitFaceDetector(applicationContext)
            } catch (error: Exception) {
                eyeRecoveryInitializationFailed = true
                SleepMateLog.record(this, "ML Kit rotation-recovery detector initialization failed: ${error.javaClass.simpleName}: ${error.message ?: "no message"}")
            }
        }
        if (openVinoEyeClassifier == null && !openVinoInitializationFailed) {
            try {
                openVinoEyeClassifier = OpenVinoEyeClassifier(applicationContext)
            } catch (error: Exception) {
                openVinoInitializationFailed = true
                SleepMateLog.record(this, "OpenVINO eye classifier initialization failed: ${error.javaClass.simpleName}: ${error.message ?: "no message"}")
            }
        }
        inFlightDetectorTasks.incrementAndGet()
        activeDetector
    }

    // Reject obvious false-positive boxes without requiring a fixed screen position,
    // frontal pose, or a particular face size. A profile may expose only one eye;
    // at least one eye landmark plus a nose or mouth landmark is therefore enough.
    private fun finishDetectorTask() {
        val remaining = inFlightDetectorTasks.decrementAndGet()
        if (remaining < 0) {
            inFlightDetectorTasks.set(0)

        }
        closeDetectorIfIdle()
    }

    private fun closeDetectorIfIdle() {
        synchronized(detectorLock) {
            if (!detectorClosing.get() || inFlightDetectorTasks.get() != 0) return
            detector?.close()
            detector = null
            eyeRecoveryDetector?.close()
            eyeRecoveryDetector = null
            eyeRecoveryInitializationFailed = false
            openVinoEyeClassifier?.close()
            openVinoEyeClassifier = null
            openVinoInitializationFailed = false
            // shutdown() drains already queued analyzer/completion callbacks; it does
            // not interrupt an ML Kit operation that is still running.
            cameraExecutor.shutdown()
        }
    }

    private fun resetOpenEyeConfirmationLocked(preserveAwakeConfirmation: Boolean = false) {
        // Per-frame state is not accumulated across frames. Preserve an already
        // confirmed window when an asynchronous technical failure occurs.
        if (!preserveAwakeConfirmation) awakeConfirmedInWindow = false
    }

    private fun buildCameraInputDiagnostic(proxy: ImageProxy): String {
        val planes = proxy.planes
        val planeLayout = planes.mapIndexed { index, plane ->
            "p$index(rowStride=${plane.rowStride},pixelStride=${plane.pixelStride},limit=${plane.buffer.limit()})"
        }.joinToString("|")
        val yPlane = if (proxy.format == android.graphics.ImageFormat.YUV_420_888) planes.firstOrNull() else null
        val lumaSummary = if (proxy.format != android.graphics.ImageFormat.YUV_420_888) {
            "skipped_non_yuv_420_888"
        } else if (yPlane == null) {
            "unavailable"
        } else {
            val buffer = yPlane.buffer.duplicate()
            val xStep = maxOf(1, proxy.width / 16)
            val yStep = maxOf(1, proxy.height / 12)
            var minimum = 255
            var maximum = 0
            var sum = 0L
            var sumSquares = 0L
            var samples = 0
            for (y in 0 until proxy.height step yStep) {
                for (x in 0 until proxy.width step xStep) {
                    val offset = y * yPlane.rowStride + x * yPlane.pixelStride
                    if (offset >= 0 && offset < buffer.limit()) {
                        val value = buffer.get(offset).toInt() and 0xFF
                        minimum = minOf(minimum, value)
                        maximum = maxOf(maximum, value)
                        sum += value.toLong()
                        sumSquares += value.toLong() * value.toLong()
                        samples++
                    }
                }
            }
            val mean = if (samples > 0) sum.toDouble() / samples else 0.0
            val variance = if (samples > 0) {
                (sumSquares.toDouble() / samples - mean * mean).coerceAtLeast(0.0)
            } else {
                0.0
            }
            val standardDeviation = kotlin.math.sqrt(variance)
            "samples=$samples,min=$minimum,max=$maximum,mean=${String.format(java.util.Locale.US, "%.1f", mean)}," +
                "stddev=${String.format(java.util.Locale.US, "%.1f", standardDeviation)}"
        }
        val rotation = proxy.imageInfo.rotationDegrees
        val orientedWidth = if (rotation == 90 || rotation == 270) proxy.height else proxy.width
        val orientedHeight = if (rotation == 90 || rotation == 270) proxy.width else proxy.height
        val configurationOrientation = when (resources.configuration.orientation) {
            android.content.res.Configuration.ORIENTATION_LANDSCAPE -> "LANDSCAPE"
            android.content.res.Configuration.ORIENTATION_PORTRAIT -> "PORTRAIT"
            else -> "UNDEFINED"
        }
        val displayRotation = (getSystemService(Context.WINDOW_SERVICE) as? android.view.WindowManager)?.defaultDisplay?.rotation ?: -1
        return "camera input diagnostic: configOrientation=$configurationOrientation displayRotation=$displayRotation " +
            "size=${proxy.width}x${proxy.height} orientedSize=${orientedWidth}x${orientedHeight} " +
            "format=${proxy.format} rotation=$rotation planes=${planes.size} planeLayout=$planeLayout yLuma={$lumaSummary}"
    }

    private fun analyzeFrame(proxy: ImageProxy, windowId: Long) {
        analyzeFrameEntryCountInWindow++
        val dropReason = when {
            windowId != cameraWindowId -> "stale_window"
            triggered.get() -> "protection_triggered"
            !screenInteractive -> "screen_off"
            !targetAppForeground -> "target_not_foreground"
            else -> null
        }
        if (dropReason != null) {
            when (dropReason) {
                "stale_window" -> staleWindowDropCountInWindow++
                "protection_triggered" -> triggeredDropCountInWindow++
                "screen_off" -> screenOffDropCountInWindow++
                "target_not_foreground" -> targetForegroundDropCountInWindow++
            }
            if (verboseCameraDiagnosticsInWindow &&
                analyzeFrameEntryCountInWindow <= 3
            ) {
                SleepMateLog.addCameraVerbose(
                    this@ProtectionService,
                    "camera analyzer frame dropped: window=$windowId frame=$analyzeFrameEntryCountInWindow reason=$dropReason"
                )
            }
            proxy.close()
            return
        }
        val frameArrivalElapsedMs = SystemClock.elapsedRealtime()
        val activeDetector = beginDetectorTask()
        if (activeDetector == null) {
            detectorUnavailableCountInWindow++
            if (verboseCameraDiagnosticsInWindow &&
                detectorUnavailableCountInWindow <= 3
            ) {
                SleepMateLog.addCameraVerbose(this@ProtectionService, "camera analyzer frame rejected: window=$windowId reason=detector_unavailable_or_closing")
            }
            synchronized(cameraWindowStateLock) {
                if (windowId == cameraWindowId) resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
            }
            proxy.close()
            return
        }
        val proxyClosed = AtomicBoolean(false)
        val detectorTaskFinished = AtomicBoolean(false)
        val closeProxyOnce: () -> Unit = {
            if (proxyClosed.compareAndSet(false, true)) proxy.close()
        }
        val finishDetectorTaskOnce: () -> Unit = {
            if (detectorTaskFinished.compareAndSet(false, true)) finishDetectorTask()
        }
        var orientedBitmap: Bitmap? = null
        try {
            val mediaImage = proxy.image
            if (mediaImage == null) {
                imageNullCountInWindow++
                if (verboseCameraDiagnosticsInWindow &&
                    cameraInputNullFrameLoggedInWindow.compareAndSet(false, true)
                ) {
                    SleepMateLog.addCameraVerbose(
                        this@ProtectionService,
                        "camera input diagnostic: ImageProxy.image=null size=${proxy.width}x${proxy.height} " +
                            "format=${proxy.format} rotation=${proxy.imageInfo.rotationDegrees} planes=${proxy.planes.size}"
                    )
                }
                synchronized(cameraWindowStateLock) {
                    if (windowId == cameraWindowId) resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                }
                closeProxyOnce()
                finishDetectorTaskOnce()
                return
            }
            if (verboseCameraDiagnosticsInWindow &&
                cameraInputDiagnosticFramesLoggedInWindow.getAndIncrement() == 0
            ) {
                try {
                    SleepMateLog.addCameraVerbose(this@ProtectionService, buildCameraInputDiagnostic(proxy))
                } catch (diagnosticError: Exception) {
                    SleepMateLog.addCameraVerbose(
                        this@ProtectionService,
                        "camera input diagnostic failed: ${diagnosticError.javaClass.simpleName}: ${diagnosticError.message}"
                    )
                }
            }
            activeExposureController?.onImageFrame(proxy)
            orientedBitmap = try {
                val rawBitmap = proxy.toBitmap()
                val rotation = ((proxy.imageInfo.rotationDegrees % 360) + 360) % 360
                if (rotation == 0) rawBitmap else {
                    val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
                    Bitmap.createBitmap(rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true)
                        .also { if (it !== rawBitmap) rawBitmap.recycle() }
                }
            } catch (bitmapError: Exception) {
                SleepMateLog.addCameraVerbose(
                    this@ProtectionService,
                    "camera frame bitmap conversion failed: ${bitmapError.javaClass.simpleName}: ${bitmapError.message ?: "no message"}"
                )
                null
            }
            // Match the experiment pipeline: use the hardware-AE camera frame as-is.
            // Adaptive Gamma + CLAHE is applied only to the two contour-derived eye crops.
            val analysisBitmap = orientedBitmap
            val image = if (analysisBitmap != null) {
                InputImage.fromBitmap(analysisBitmap, 0)
            } else {
                // Preserve face-only diagnostics if bitmap conversion fails; eye classification remains UNKNOWN.
                InputImage.fromMediaImage(mediaImage, proxy.imageInfo.rotationDegrees)
            }
            val mlKitTask = activeDetector.process(image)
            mlKitSubmittedCountInWindow++
            mlKitTask
                .addOnSuccessListener(cameraExecutor) { faces ->
                    mlKitSuccessCountInWindow++
                    synchronized(cameraWindowStateLock) {
                        if (windowId != cameraWindowId || !screenInteractive ||
                            !targetAppForeground || triggered.get()) return@synchronized

                        if (faces.isEmpty()) faceMissingFramesInWindow++
                        if (analyzedFrameCount == 0) {
                            firstSuccessfulFrameArrivalElapsedMs = frameArrivalElapsedMs
                        } else {
                            val frameGap = frameArrivalElapsedMs - lastSuccessfulFrameArrivalElapsedMs
                            if (frameGap > maxSuccessfulFrameGapMs) maxSuccessfulFrameGapMs = frameGap
                        }
                        lastSuccessfulFrameArrivalElapsedMs = frameArrivalElapsedMs
                        validFrameAnalyzedInWindow = true
                        analyzedFrameCount++
                        if (verboseCameraDiagnosticsInWindow &&
                            (mlKitResultDiagnosticSamplesInWindow.getAndIncrement() < 3 || analyzedFrameCount % 30 == 0)
                        ) {
                            SleepMateLog.addCameraVerbose(
                                this@ProtectionService,
                                "ML Kit face result: window=$windowId frame=$analyzedFrameCount faces=${faces.size} " +
                                    "input=${proxy.width}x${proxy.height} format=${proxy.format} rotation=${proxy.imageInfo.rotationDegrees} " +
                                    "configOrientation=${resources.configuration.orientation} displayRotation=${(getSystemService(Context.WINDOW_SERVICE) as? android.view.WindowManager)?.defaultDisplay?.rotation ?: -1}"
                            )
                        }

                        val rotation = proxy.imageInfo.rotationDegrees
                        val orientedWidth = if (rotation == 90 || rotation == 270) proxy.height else proxy.width
                        val orientedHeight = if (rotation == 90 || rotation == 270) proxy.width else proxy.height

                        if (verboseCameraDiagnosticsInWindow && faces.isNotEmpty() &&
                            eyeDiagnosticSamplesInWindow < 3 &&
                            (analyzedFrameCount == 1 || analyzedFrameCount % 10 == 0)
                        ) {
                            eyeDiagnosticSamplesInWindow++
                            val snapshot = getFaceValidationEngine().diagnosticSnapshot(faces, orientedWidth, orientedHeight)
                            SleepMateLog.addCameraVerbose(
                                this@ProtectionService,
                                "FACE_BOX window=$windowId sample=$eyeDiagnosticSamplesInWindow frame=$analyzedFrameCount image=${orientedWidth}x${orientedHeight} rotation=$rotation $snapshot"
                            )
                        }

                        // Validate each face box independently, then aggregate one eye state per frame.
                        var validationFailed = false
                        val validationReport = try {
                            getFaceValidationEngine().validateFrameDetailed(faces, orientedWidth, orientedHeight)
                        } catch (e: Exception) {
                            validationFailed = true
                            if (verboseCameraDiagnosticsInWindow) {
                                SleepMateLog.addCameraVerbose(
                                    this@ProtectionService,
                                    "face validation exception: ${e.javaClass.simpleName}:${e.message ?: "no message"}"
                                )
                            }
                            null
                        }
                        validationReport?.candidates?.forEach { candidate ->
                            faceCandidatesInWindow++
                            when (candidate.rejectionReason) {
                                "invalid_frame_dimensions" -> rejectedInvalidFrameDimensionsInWindow++
                                "invalid_face_bounds" -> rejectedInvalidFaceBoundsInWindow++
                                "face_bounds_outside_image" -> rejectedFaceBoundsOutsideImageInWindow++
                                "face_bounds_exceed_image" -> rejectedFaceBoundsExceedImageInWindow++
                                "face_too_small" -> rejectedFaceTooSmallInWindow++
                            }
                        }
                        val acceptedIndexes = validationReport?.acceptedIndexes.orEmpty()
                        val acceptedFaces = faces.mapIndexedNotNull { index, face ->
                            if (acceptedIndexes.contains(index)) index to face else null
                        }
                        if (faces.isNotEmpty() && acceptedFaces.isEmpty()) validationRejectedFramesInWindow++
                        if (acceptedFaces.isNotEmpty()) framesWithFaceInWindow++
                        val trackingEngine = getFaceValidationEngine()
                        // When the primary pass returns no face, defer this frame's track
                        // update until the rotated-frame candidates are available.
                        val targetIndex = if (faces.isNotEmpty()) {
                            trackingEngine.targetIndexForFrame(faces, acceptedIndexes)
                        } else null
                        val targetFace = targetIndex?.let { faces.getOrNull(it) }
                        val frameBitmap = orientedBitmap
                        var leftContour = targetFace?.getContour(FaceContour.LEFT_EYE)?.points
                            ?.map { FaceKeypoint(it.x, it.y) }.orEmpty()
                        var rightContour = targetFace?.getContour(FaceContour.RIGHT_EYE)?.points
                            ?.map { FaceKeypoint(it.x, it.y) }.orEmpty()
                        var eyeEulerX = targetFace?.headEulerAngleX ?: 0f
                        var eyeEulerY = targetFace?.headEulerAngleY ?: 0f
                        var eyeEulerZ = targetFace?.headEulerAngleZ ?: 0f
                        var recoveredFaceBox = "none"
                        var recoveredCandidateCount = 0
                        var recoverySummary = "not_needed"
                        var hasEyeTarget = targetFace != null &&
                            leftContour.size >= 6 && rightContour.size >= 6

                        // Reuse the experiment's independent ML Kit rotation-recovery path
                        // when the primary pass cannot supply both complete eye contours.
                        // A recovered face must match the existing tracked face; rotation recovery
                        // never bypasses the formal multi-frame target-stability requirement.
                        if (frameBitmap != null && !hasEyeTarget) {
                            val recoveryResult = runCatching {
                                eyeRecoveryDetector?.detect(frameBitmap)
                            }.getOrNull()
                            if (recoveryResult != null) {
                                val eligibleRecovered = recoveryResult.faces.indices.filter { index ->
                                    val box = recoveryResult.faces[index]
                                    val width = box.right - box.left
                                    val height = box.bottom - box.top
                                    val area = width * height
                                    val visibleWidth = (minOf(frameBitmap.width.toFloat(), box.right) -
                                        maxOf(0f, box.left)).coerceAtLeast(0f)
                                    val visibleHeight = (minOf(frameBitmap.height.toFloat(), box.bottom) -
                                        maxOf(0f, box.top)).coerceAtLeast(0f)
                                    width > 0f && height > 0f &&
                                        width / frameBitmap.width.toFloat() >= 0.05f &&
                                        area > 0f && (visibleWidth * visibleHeight) / area >= 0.45f &&
                                        recoveryResult.poseData.getOrNull(index)?.let {
                                            it.leftEyeContour.size >= 6 && it.rightEyeContour.size >= 6
                                        } == true
                                }
                                recoveredCandidateCount = eligibleRecovered.size
                                val recoveredIndex = if (targetFace != null) {
                                    eligibleRecovered.map { index ->
                                        val box = recoveryResult.faces[index]
                                        val a = targetFace.boundingBox
                                        val left = maxOf(a.left.toFloat(), box.left)
                                        val top = maxOf(a.top.toFloat(), box.top)
                                        val right = minOf(a.right.toFloat(), box.right)
                                        val bottom = minOf(a.bottom.toFloat(), box.bottom)
                                        val intersection = (right - left).coerceAtLeast(0f) *
                                            (bottom - top).coerceAtLeast(0f)
                                        val union = a.width().toFloat() * a.height().toFloat() +
                                            (box.right - box.left) * (box.bottom - box.top) - intersection
                                        index to if (union > 0f) intersection / union else 0f
                                    }.maxByOrNull { it.second }?.takeIf { it.second >= 0.20f }?.first
                                } else if (faces.isEmpty() && eligibleRecovered.isNotEmpty()) {
                                    val recoveredBoxes = recoveryResult.faces.map { box ->
                                        Rect(
                                            box.left.toInt(), box.top.toInt(),
                                            box.right.toInt(), box.bottom.toInt()
                                        )
                                    }
                                    trackingEngine.targetIndexForBoxes(
                                        recoveredBoxes, eligibleRecovered.toSet()
                                    )
                                } else null
                                val recoveredPose = recoveredIndex?.let { recoveryResult.poseData.getOrNull(it) }
                                if (recoveredPose != null) {
                                    leftContour = recoveredPose.leftEyeContour
                                    rightContour = recoveredPose.rightEyeContour
                                    eyeEulerX = recoveredPose.eulerXDegrees
                                    eyeEulerY = recoveredPose.eulerYDegrees
                                    eyeEulerZ = recoveredPose.eulerZDegrees
                                    recoveredFaceBox = recoveryResult.faces[recoveredIndex].let {
                                        "${it.left.toInt()},${it.top.toInt()}-${it.right.toInt()},${it.bottom.toInt()}"
                                    }
                                    recoverySummary = "rotation=${recoveryResult.recoveryRotationDegrees} attempts=${recoveryResult.recoveryAttempts}"
                                    hasEyeTarget = true
                                } else {
                                    recoverySummary = "no_unambiguous_recovered_eye_target rotation=${recoveryResult.recoveryRotationDegrees} attempts=${recoveryResult.recoveryAttempts}"
                                }
                            } else {
                                recoverySummary = "recovery_detector_unavailable_or_failed"
                            }
                        }

                        var leftObservation: PairedEyeObservation? = null
                        var rightObservation: PairedEyeObservation? = null
                        var leftModelDiagnostic = "not_run"
                        var rightModelDiagnostic = "not_run"
                        var eyePipelineError: String? = null
                        if (hasEyeTarget && frameBitmap != null) {
                            var leftCrop: Bitmap? = null
                            var rightCrop: Bitmap? = null
                            var enhancedLeftCrop: Bitmap? = null
                            var enhancedRightCrop: Bitmap? = null
                            try {
                                val leftRegion = EyeContourCropFactory.create(
                                    frameBitmap, leftContour, eyeEulerX, eyeEulerY, eyeEulerZ
                                )
                                val leftCropBitmap = leftRegion?.first
                                leftCrop = leftCropBitmap
                                val rightRegion = EyeContourCropFactory.create(
                                    frameBitmap, rightContour, eyeEulerX, eyeEulerY, eyeEulerZ
                                )
                                val rightCropBitmap = rightRegion?.first
                                rightCrop = rightCropBitmap
                                if (leftCropBitmap == null || rightCropBitmap == null) {
                                    eyePipelineError = "contour_crop_invalid left=${leftCropBitmap != null} right=${rightCropBitmap != null}"
                                } else {
                                    val frameId = System.nanoTime()
                                    val enhancedLeft = EyeBitmapEnhancer.enhanceGammaClahe(leftCropBitmap, frameId)
                                    enhancedLeftCrop = enhancedLeft
                                    val enhancedRight = EyeBitmapEnhancer.enhanceGammaClahe(rightCropBitmap, frameId)
                                    enhancedRightCrop = enhancedRight
                                    val classifier = openVinoEyeClassifier
                                    if (classifier == null) {
                                        eyePipelineError = "openvino_classifier_unavailable"
                                    } else {
                                        leftObservation = classifier.classifyCrop(enhancedLeft, leftContour.size)
                                        leftModelDiagnostic = classifier.lastError
                                        rightObservation = classifier.classifyCrop(enhancedRight, rightContour.size)
                                        rightModelDiagnostic = classifier.lastError
                                    }
                                }
                            } catch (error: Exception) {
                                eyePipelineError = error.javaClass.simpleName + ": " + (error.message ?: "eye pipeline failed")
                            } catch (error: OutOfMemoryError) {
                                eyePipelineError = "OutOfMemoryError: eye crop enhancement/classification"
                            } finally {
                                enhancedLeftCrop?.takeIf { !it.isRecycled }?.recycle()
                                enhancedRightCrop?.takeIf { !it.isRecycled }?.recycle()
                                leftCrop?.takeIf { !it.isRecycled }?.recycle()
                                rightCrop?.takeIf { !it.isRecycled }?.recycle()
                            }
                        }
                        val left = leftObservation?.openProbability
                        val right = rightObservation?.openProbability
                        val leftState = leftObservation?.state
                        val rightState = rightObservation?.state
                        val eyeStatesValid = (leftState == PairedEyeState.OPEN || leftState == PairedEyeState.CLOSED) &&
                            (rightState == PairedEyeState.OPEN || rightState == PairedEyeState.CLOSED)
                        val bothOpen = eyeStatesValid && leftState == PairedEyeState.OPEN &&
                            rightState == PairedEyeState.OPEN
                        val frameState = if (!eyeStatesValid) "UNKNOWN" else if (bothOpen) "OPEN" else "NOT_BOTH_OPEN"
                        val unknownCause = if (eyeStatesValid) null else when {
                            validationFailed -> "VALIDATION_ERROR"
                            faces.isEmpty() && recoveredCandidateCount > 0 && !hasEyeTarget -> "TRACKING_NO_TARGET"
                            faces.isEmpty() && !hasEyeTarget -> "NO_FACE"
                            acceptedFaces.isEmpty() && !hasEyeTarget -> "FACE_REJECTED"
                            targetFace == null && !hasEyeTarget -> "TRACKING_NO_TARGET"
                            frameBitmap == null -> "FRAME_BITMAP_INVALID"
                            !hasEyeTarget || leftContour.size < 6 || rightContour.size < 6 -> "EYE_CONTOUR_INVALID"
                            else -> "OPENVINO_CLASSIFICATION_INVALID"
                        }
                        val faceEvidence = if (targetFace != null) {
                            listOf(Triple(targetIndex!!, targetFace, frameState))
                        } else emptyList()
                        lastLeftEyeProbabilityInWindow = if (eyeStatesValid) left else null
                        lastRightEyeProbabilityInWindow = if (eyeStatesValid) right else null
                        when (frameState) {
                            "OPEN" -> {
                                bothEyesOpenFramesInWindow++
                                reliableEyeFramesInWindow++
                            }
                            "NOT_BOTH_OPEN" -> reliableEyeFramesInWindow++
                            else -> {
                                unknownEyeFramesInWindow++
                                when (unknownCause) {
                                    "NO_FACE" -> unknownNoFaceFramesInWindow++
                                    "FACE_REJECTED" -> unknownFaceRejectedFramesInWindow++
                                    "TRACKING_NO_TARGET" -> unknownTrackingNoTargetFramesInWindow++
                                    "FRAME_BITMAP_INVALID", "EYE_CONTOUR_INVALID", "OPENVINO_CLASSIFICATION_INVALID" -> unknownEyeProbabilityInvalidFramesInWindow++
                                    else -> unknownValidationErrorFramesInWindow++
                                }
                                if (verboseCameraDiagnosticsInWindow && unknownDiagnosticSamplesInWindow < 8) {
                                    unknownDiagnosticSamplesInWindow++
                                    val targetBox = targetFace?.boundingBox?.toShortString() ?: recoveredFaceBox
                                    SleepMateLog.addCameraVerbose(
                                        this@ProtectionService,
                                        "UNKNOWN_CAUSE window=$windowId frame=$analyzedFrameCount cause=$unknownCause faces=${faces.size} accepted=${acceptedFaces.size} targetIndex=${targetIndex ?: "none"} targetBox=$targetBox contours=${leftContour.size}/${rightContour.size} leftProb=$left rightProb=$right leftState=$leftState rightState=$rightState recovery=$recoverySummary pipelineError=$eyePipelineError modelLeft=$leftModelDiagnostic modelRight=$rightModelDiagnostic validationFailed=$validationFailed"
                                    )
                                }
                            }
                        }
                        val now = SystemClock.elapsedRealtime()
                        val eyeStateFrames = reliableEyeFramesInWindow + unknownEyeFramesInWindow
                        val awakeRatio = if (reliableEyeFramesInWindow > 0) {
                            bothEyesOpenFramesInWindow.toFloat() / reliableEyeFramesInWindow
                        } else 0f
                        val unknownRatio = if (eyeStateFrames > 0) {
                            unknownEyeFramesInWindow.toFloat() / eyeStateFrames
                        } else 1f
                        if (frameState != "TECHNICAL_INVALID" && firstEyeStateFrameAtElapsedMs == 0L) {
                            firstEyeStateFrameAtElapsedMs = now
                        }
                        val eyeStateDuration = if (firstEyeStateFrameAtElapsedMs > 0L) now - firstEyeStateFrameAtElapsedMs else 0L
                        if (verboseCameraDiagnosticsInWindow) {
                            val faceDetails = faceEvidence.joinToString("|") { (index, face, state) ->
                                "i$index:$state,box=${face.boundingBox.toShortString()}"
                            }.take(1000)
                            SleepMateLog.addCameraVerbose(
                                this@ProtectionService,
                                "camera frame window=$windowId frame=$analyzedFrameCount image=${orientedWidth}x${orientedHeight} rotation=$rotation faces=${faces.size} accepted=${acceptedFaces.size} contours=${leftContour.size}/${rightContour.size} classifier=OpenVINO class=$frameState open=$bothEyesOpenFramesInWindow validEye=$reliableEyeFramesInWindow unknown=$unknownEyeFramesInWindow awakePct=${String.format(java.util.Locale.US, "%.1f", awakeRatio * 100f)} unknownPct=${String.format(java.util.Locale.US, "%.1f", unknownRatio * 100f)} recovery=$recoverySummary pipelineError=$eyePipelineError candidates=$faceDetails"
                            )
                        }
                        val hasMinimumAwakeEvidence =
                            reliableEyeFramesInWindow >= MIN_VALID_EYE_FRAMES &&
                            eyeStateDuration >= MIN_AWAKE_OBSERVATION_DURATION_MS
                        val originalAwakeRule = awakeRatio >= MIN_AWAKE_RATIO &&
                            unknownRatio <= MAX_UNKNOWN_FRAME_RATIO
                        // Alternative rule: when open-eye evidence is at least as common
                        // as UNKNOWN frames, do not reject awake confirmation solely because
                        // the UNKNOWN ratio exceeds the original 50% ceiling.
                        val openEvidenceDominatesUnknown = awakeRatio >= unknownRatio
                        val awakeConfirmationReason = when {
                            !hasMinimumAwakeEvidence -> null
                            originalAwakeRule -> "original_thresholds"
                            openEvidenceDominatesUnknown -> "open_ratio_gte_unknown_ratio"
                            else -> null
                        }
                        val awakeConfirmedNow = awakeConfirmationReason != null
                        if (awakeConfirmedNow && !awakeConfirmedInWindow) {
                            awakeConfirmedInWindow = true
                            SleepMateLog.record(
                                this@ProtectionService,
                                "awake confirmed in window #$windowId: rule=$awakeConfirmationReason open=$bothEyesOpenFramesInWindow valid=$reliableEyeFramesInWindow unknown=$unknownEyeFramesInWindow awakePct=${String.format(java.util.Locale.US, "%.1f", awakeRatio * 100f)} unknownPct=${String.format(java.util.Locale.US, "%.1f", unknownRatio * 100f)} observationMs=$eyeStateDuration"
                            )
                        }
                    }
                }
                .addOnFailureListener(cameraExecutor) { e ->
                    mlKitFailureCountInWindow++
                    synchronized(cameraWindowStateLock) {
                        if (windowId == cameraWindowId) {
                            detectorFailureFramesInWindow++
                            resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                        }
                    }
                    SleepMateLog.record(this@ProtectionService, "ML Kit frame failed: ${e.javaClass.simpleName}: ${e.message ?: "no message"}")
                }
                .addOnCompleteListener(cameraExecutor) {
                    mlKitCompleteCountInWindow++
                    try {
                        orientedBitmap?.takeIf { !it.isRecycled }?.recycle()
                        closeProxyOnce()
                    } finally {
                        finishDetectorTaskOnce()
                    }
                }
        } catch (e: Exception) {
            mlKitFailureCountInWindow++
            synchronized(cameraWindowStateLock) {
                if (windowId == cameraWindowId) {
                    detectorFailureFramesInWindow++
                    resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                }
            }
            SleepMateLog.record(this@ProtectionService, "ML Kit task submission failed: ${e.javaClass.simpleName}: ${e.message ?: "no message"}")
            // Submission can fail before a Task is returned; release both resources.
            try {
                orientedBitmap?.takeIf { !it.isRecycled }?.recycle()
                closeProxyOnce()
            } finally {
                finishDetectorTaskOnce()
            }
        }
    }

    private fun launchProtectionExecution() {
        if (protectionJob?.isActive == true) return
        val job = scope.launch(start = CoroutineStart.LAZY) {
            performProtection()
        }
        // Publish the job before it can run so a foreground-state callback cannot
        // clear the trigger in the small launch/assignment race.
        protectionJob = job
        job.start()
    }

    private fun enterSleepCandidate(reason: String) {
        if (!screenInteractive || !targetAppForeground || !isProtectionDesired(this)) {
            SleepMateLog.record(
                this,
                "sleep candidate not started because monitoring is no longer eligible reason=$reason screenOn=$screenInteractive foreground=$targetAppForeground"
            )
            return
        }
        if (triggered.compareAndSet(false, true)) {
            SleepMateLog.record(this, "sleep candidate confirmed by fail-closed rule reason=$reason")
            updateNotification("未能可靠确认双眼同时睁开；进入睡眠候选保护流程")
            launchProtectionExecution()
        } else {
            SleepMateLog.record(this, "sleep candidate already triggered; additional reason=$reason")
        }
    }

    private suspend fun performProtection() {
        val currentJob = currentCoroutineContext()[Job]
        cameraJob?.takeIf { it !== currentJob }?.cancel()
        synchronized(cameraWindowStateLock) {
            cameraWindowId++
            resetOpenEyeConfirmationLocked()
        }
        val power = getSystemService(Context.POWER_SERVICE) as PowerManager
        // enterSleepCandidate() is the single foreground-eligibility gate.
        // Once it commits the candidate, leaving the selected app is expected
        // during the HOME flow and must not abort the protection execution.
        if (!screenInteractive || !power.isInteractive || !isProtectionDesired(this)) {
            triggered.set(false)
            SleepMateLog.record(
                this,
                "committed protection execution aborted before media pause because a termination condition changed screenOn=$screenInteractive interactive=${power.isInteractive} desired=${isProtectionDesired(this)}"
            )
            return
        }
        updateNotification("确认符合睡眠条件；正在尝试暂停媒体")
        detectionJob?.cancel()
        unregisterMotionSensor("进入睡眠候选保护", "执行媒体暂停与返回桌面流程")

        // Media pause is best-effort. A player may not expose a media-button
        // receiver; that must never block HOME or the device-admin lock.
        try {
            pauseForegroundMediaBestEffort()
            delay(MEDIA_PAUSE_SETTLE_MS)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "尝试暂停媒体失败；继续执行保护流程", e)
            SleepMateLog.add(this, "主动暂停媒体尝试失败：${e.javaClass.simpleName}: ${e.message}；继续返回桌面和锁屏")
        }
        if (!screenInteractive || !power.isInteractive || !isProtectionDesired(this)) {
            triggered.set(false)
            SleepMateLog.add(this, "媒体暂停阶段结束后检测到保护终止条件；停止后续HOME/锁屏动作")
            return
        }
        val dpm = getSystemService(Context.DEVICE_POLICY_SERVICE) as DevicePolicyManager
        val adminActive = dpm.isAdminActive(ComponentName(this, SleepGuardAdminReceiver::class.java))
        val overlayAllowed = Settings.canDrawOverlays(this)
        Log.i(TAG, "返回桌面诊断：悬浮窗特殊权限已授权=$overlayAllowed")
        SleepMateLog.add(this, "悬浮窗特殊权限（SYSTEM_ALERT_WINDOW）已授权=$overlayAllowed")
        Log.i(TAG, "返回桌面诊断：已确认睡眠；设备管理员已启用=$adminActive；当前前台=$lastForegroundPackage；目标应用在前台=$targetAppForeground")
        SleepMateLog.add(this, "确认睡眠；设备管理员已启用=$adminActive；当前前台=$lastForegroundPackage；目标应用前台=$targetAppForeground")

        val homeIntent = Intent(Intent.ACTION_MAIN)
            .addCategory(Intent.CATEGORY_HOME)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_RESET_TASK_IF_NEEDED)
        val homeHandler = homeIntent.resolveActivity(packageManager)
        Log.i(TAG, "返回桌面诊断：解析到的默认桌面=$homeHandler")
        SleepMateLog.add(this, "解析到的默认桌面=$homeHandler")

        var returnedToLauncher = false
        try {
            if (homeHandler == null) {
                throw android.content.ActivityNotFoundException("No HOME activity resolved")
            }
            // HOME is best-effort only. Failure to switch apps must never prevent
            // an authorized device-admin lock after sleep has been confirmed.
            homeIntent.component = homeHandler
            val homeRequestAt = System.currentTimeMillis()
            updateNotification("已确认睡眠；正在先返回桌面")
            startActivity(homeIntent)
            Log.i(TAG, "返回桌面诊断：已调用默认桌面跳转且未发生异常")
            SleepMateLog.add(this, "已向默认桌面发送明确组件跳转请求；等待确认前台切换")

            var previousCheckAt = 0L
            for (checkAtMs in listOf(500L, 1500L, 3000L)) {
                delay(checkAtMs - previousCheckAt)
                previousCheckAt = checkAtMs
                if (!screenInteractive || !power.isInteractive) break
                val usageQuerySucceeded = refreshForegroundState()
                val freshLauncherEvent = lastForegroundEventTimestamp > homeRequestAt
                returnedToLauncher = usageQuerySucceeded && freshLauncherEvent &&
                    lastForegroundPackage == homeHandler.packageName
                val message = "发出HOME请求后${checkAtMs}毫秒：前台=$lastForegroundPackage；默认桌面=${homeHandler.packageName}；UsageStats查询成功=$usageQuerySucceeded；HOME请求后新前台事件=$freshLauncherEvent；已回桌面=$returnedToLauncher；屏幕亮起=$screenInteractive"
                Log.i(TAG, "返回桌面诊断：$message")
                SleepMateLog.add(this, message)
                if (returnedToLauncher) break
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "返回桌面诊断：返回桌面尝试失败；仍将检查锁屏条件", e)
            SleepMateLog.add(this, "返回桌面尝试失败：${e.javaClass.simpleName}: ${e.message}；继续检查锁屏条件")
        }

        if (!screenInteractive || !power.isInteractive) {
            SleepMateLog.add(this, "返回桌面尝试结束时屏幕已关闭；不再重复执行锁屏")
            return
        }

        if (!returnedToLauncher) {
            SleepMateLog.add(this, "未确认返回桌面；仍按设计继续执行自动锁屏")
            updateNotification("未确认返回桌面；继续执行自动锁屏")
        } else {
            SleepMateLog.add(this, "已确认返回桌面")
            updateNotification("已返回桌面；正在执行自动锁屏")
        }

        if (adminActive) {
            try {
                SleepMateLog.add(this, if (returnedToLauncher)
                    "已返回桌面；现在执行设备管理员锁屏"
                else
                    "未确认返回桌面；仍执行设备管理员锁屏")
                updateNotification("正在锁定屏幕")
                dpm.lockNow()
                SleepMateLog.add(this, "设备管理员锁屏请求已调用")
            } catch (e: Exception) {
                Log.e(TAG, "返回桌面诊断：设备管理员锁屏失败", e)
                SleepMateLog.add(this, "设备管理员锁屏调用失败：${e.javaClass.simpleName}: ${e.message}")
                updateNotification("自动锁屏失败；请检查设备管理员权限")
            }
        } else {
            updateNotification(if (returnedToLauncher)
                "已返回桌面；设备管理员未启用，无法自动锁屏"
            else
                "未确认返回桌面；设备管理员未启用，无法自动锁屏")
            SleepMateLog.add(this, if (returnedToLauncher)
                "已确认返回桌面；设备管理员未启用，本次仅返回桌面"
            else
                "未确认返回桌面；设备管理员未启用，本次无法自动锁屏")

            // If HOME did not leave the selected app in the background, do not leave
            // the service permanently triggered when device-admin lock is unavailable.
            if (screenInteractive && targetAppForeground && !returnedToLauncher) {
                triggered.set(false)
                val retryIntervalMs = DetectionIntervalPreferences.getIntervalMs(this)
                SleepMateLog.add(
                    this,
                    "保护流程未能锁屏且目标应用仍在前台；按设定间隔恢复检测，delayMs=" + retryIntervalMs
                )
                updateNotification("无法自动锁屏；按设定间隔恢复检测")
                scheduleDetection(retryIntervalMs)
            }
        }
    }

    private fun pauseForegroundMediaBestEffort() {
        val selectedPackages = MediaAppPreferences.getSelectedPackages(this)
        val targetPackage = lastForegroundPackage?.takeIf { it in selectedPackages }
        if (targetPackage == null) {
            SleepMateLog.add(this, "当前前台应用不在所选媒体应用列表中；跳过定向暂停广播，继续保护流程")
            return
        }

        val down = Intent(Intent.ACTION_MEDIA_BUTTON)
            .setPackage(targetPackage)
            .putExtra(
                Intent.EXTRA_KEY_EVENT,
                KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_MEDIA_PAUSE)
            )
        val up = Intent(Intent.ACTION_MEDIA_BUTTON)
            .setPackage(targetPackage)
            .putExtra(
                Intent.EXTRA_KEY_EVENT,
                KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_MEDIA_PAUSE)
            )

        sendOrderedBroadcast(down, null)
        sendOrderedBroadcast(up, null)
        SleepMateLog.add(this, "已向当前前台媒体应用发送MEDIA_PAUSE按键广播：$targetPackage；播放器是否响应由应用自身决定")
        updateNotification("已发送媒体暂停指令；正在返回桌面")
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    override fun onTaskRemoved(rootIntent: Intent?) {
        SleepMateLog.add(this, "SleepMate最近任务被划掉；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；startAction=$lastStartAction；startId=$lastStartId；期望保持开启=${isProtectionDesired(this)}；监测循环活动=${foregroundMonitorJob?.isActive == true}；屏幕亮起=$screenInteractive；目标应用前台=$targetAppForeground；最近识别=$lastForegroundPackage；rootAction=${rootIntent?.action}")
        super.onTaskRemoved(rootIntent)
    }

    override fun onDestroy() {
        SleepMateLog.addCritical(this, "保护服务 onDestroy；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；服务实例存活=${SystemClock.elapsedRealtime() - serviceCreatedAtElapsed}毫秒；lastStartAction=$lastStartAction；lastStartId=$lastStartId；期望保持开启=${isProtectionDesired(this)}；监测循环活动=${foregroundMonitorJob?.isActive == true}；说明=onDestroy本身无法区分系统回收、用户停止或其他销毁原因")
        running.value = false
        startRequestPending.set(false)
        detectionJob?.cancel()
        cameraJob?.cancel()
        protectionJob?.cancel()
        foregroundMonitorJob?.cancel()
        scope.cancel()
        unregisterMotionSensor("保护服务销毁", "服务停止")
        try { unregisterReceiver(screenReceiver) } catch (_: Exception) { }
        synchronized(cameraWindowStateLock) {
            cameraWindowId++
            resetOpenEyeConfirmationLocked()
        }
        // Stop new frames before marking the detector as closing. In-flight ML Kit
        // Tasks retain ownership until their completion listener closes each proxy.
        activeImageAnalysis?.clearAnalyzer()
        synchronized(detectorLock) {
            detectorClosing.set(true)
        }
        closeDetectorIfIdle()
        super.onDestroy()
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(CHANNEL_ID, "SleepMate 保护状态", NotificationManager.IMPORTANCE_LOW)
            getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
        }
    }

    private fun notification(message: String): Notification {
        val openAppIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
        }
        val contentPendingIntent = PendingIntent.getActivity(
            this, 0, openAppIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentIntent(contentPendingIntent)
            .setSmallIcon(android.R.drawable.ic_lock_idle_lock)
            .setContentTitle("SleepMate")
            .setContentText(message)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .build()
    }

    private fun updateNotificationIfChanged(message: String) {
        if (lastNotificationMessage == message) return
        updateNotification(message)
    }

    private fun updateNotification(message: String) {
        val instance = System.identityHashCode(this)
        SleepMateLog.add(this, "通知刷新请求；instance=$instance；pid=${Process.myPid()}；内容=$message")
        try {
            getSystemService(NotificationManager::class.java).notify(NOTIFICATION_ID, notification(message))
            lastNotificationMessage = message
            SleepMateLog.add(this, "通知刷新完成；instance=$instance；内容=$message")
        } catch (e: Exception) {
            SleepMateLog.add(this, "通知刷新失败；instance=$instance；异常=${e.javaClass.simpleName}: ${e.message}")
            Log.e(TAG, "通知更新失败", e)
        }
    }

    override fun onBind(intent: Intent): IBinder? {
        super.onBind(intent)
        return null
    }

    companion object {
        val running = MutableStateFlow(false)
        private val startRequestPending = AtomicBoolean(false)
        private const val PREFERENCES_NAME = "sleepmate_protection_state"
        private const val KEY_PROTECTION_DESIRED = "protection_enabled"

        private fun isProtectionDesired(context: Context): Boolean =
            context.getSharedPreferences(PREFERENCES_NAME, Context.MODE_PRIVATE)
                .getBoolean(KEY_PROTECTION_DESIRED, false)

        private fun setProtectionDesired(context: Context, enabled: Boolean) {
            context.getSharedPreferences(PREFERENCES_NAME, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_PROTECTION_DESIRED, enabled)
                .apply()
        }

        const val ACTION_START = "com.sleepmate.app.START"
        const val ACTION_STOP = "com.sleepmate.app.STOP"
        const val ACTION_RECOVER = "com.sleepmate.app.RECOVER"
        const val ACTION_SELECTION_CHANGED = "com.sleepmate.app.SELECTION_CHANGED"
        private const val ACTION_RECONCILE = "com.sleepmate.app.RECONCILE"
        private const val ACTIVE_FOREGROUND_POLL_MS = 2500L
        private const val IDLE_FOREGROUND_POLL_MS = 4500L
        private const val MOTION_SENSOR_SAMPLING_PERIOD_US = 300_000
        private const val MOTION_SENSOR_MAX_REPORT_LATENCY_US = 0
        private const val PHONE_STILL_REQUIRED_MS = 8000L
        // Technical window validity is evaluated independently from awake confirmation.
        // Initial values intentionally match the previous thresholds; tune separately only
        // after real-device frame timing has been measured.
        private const val MIN_VALID_ANALYZED_FRAMES = 5
        private const val MIN_VALID_ANALYSIS_COVERAGE_MS = 1000L
        private const val MAX_VALID_ANALYSIS_FRAME_GAP_MS = 1500L

        private const val MIN_VALID_EYE_FRAMES = 5
        private const val MIN_AWAKE_OBSERVATION_DURATION_MS = 1000L
        private const val MIN_AWAKE_RATIO = 0.30f
        private const val MAX_UNKNOWN_FRAME_RATIO = 0.50f
        private const val INITIAL_USAGE_EVENT_WINDOW_MS = 10_000L
        private const val USAGE_EVENT_OVERLAP_MS = 5_000L
        private const val MAX_REMEMBERED_USAGE_EVENTS = 128
        const val MONITOR_HEARTBEAT_LOG_INTERVAL_MS = 5 * 60_000L
        private const val CAMERA_WINDOW_MS = 10_000L
        private const val CAMERA_PROVIDER_TIMEOUT_MS = 10_000L
        private const val SENSOR_INITIAL_SAMPLE_TIMEOUT_MS = 10_000L
        private const val SENSOR_EVENT_STALE_TIMEOUT_MS = 5_000L
        private const val CAMERA_TASK_DRAIN_TIMEOUT_MS = 5_000L
        private const val MEDIA_PAUSE_SETTLE_MS = 250L
        private const val MOVEMENT_THRESHOLD = 1.0f
        private const val TAG = "SleepMate"
        private const val CHANNEL_ID = "sleepguard_protection"
        private const val NOTIFICATION_ID = 1001

        private fun requestServiceStart(context: Context, action: String) {
            if (action == ACTION_RECONCILE) {
                if (!running.value) return
            } else if (running.value) {
                return
            }
            if (!startRequestPending.compareAndSet(false, true)) return
            val intent = Intent(context, ProtectionService::class.java).setAction(action)
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) context.startForegroundService(intent)
                else context.startService(intent)
            } catch (e: Exception) {
                startRequestPending.set(false)
                throw e
            }
        }

        // User-initiated start: persist the user's intent before starting protection.
        fun start(context: Context) {
            setProtectionDesired(context, true)
            requestServiceStart(context, ACTION_START)
        }

        // Recovery never changes the saved preference; it only reconciles a missing service.
        fun restoreIfEnabled(context: Context) {
            if (!isProtectionDesired(context)) return
            requestServiceStart(context, if (running.value) ACTION_RECONCILE else ACTION_RECOVER)
        }

        fun stop(context: Context) {
            setProtectionDesired(context, false)
            startRequestPending.set(false)
            context.stopService(Intent(context, ProtectionService::class.java))
        }
    }
}
