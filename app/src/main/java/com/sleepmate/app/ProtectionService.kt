package com.sleepmate.app

import android.app.Notification
import android.app.KeyguardManager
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
import android.graphics.Matrix
import android.view.KeyEvent
import android.view.Surface
import android.view.WindowManager
import androidx.camera.core.CameraState
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.lifecycle.LifecycleService
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.Observer
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import java.util.LinkedHashSet
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

class ProtectionService : LifecycleService(), SensorEventListener {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val detectorLock = Any()
    private val detectorSessions = DetectorSessionPool<SharedMlKitDetectionCore>(maxSessions = 2)
    private val detectorClosing = AtomicBoolean(false)
    private val cameraExecutorShutdown = AtomicBoolean(false)
    private val inFlightDetectorTasks = AtomicInteger(0)
    @Volatile private var maxInFlightDetectorTasksInWindow = 0
    @Volatile private var totalRecoveryAttemptsInWindow = 0L
    @Volatile private var recoveryFramesInWindow = 0
    @Volatile private var totalMlKitNanosInWindow = 0L
    @Volatile private var activeImageAnalysis: ImageAnalysis? = null
    @Volatile private var activeCameraProvider: ProcessCameraProvider? = null
    @Volatile private var activeExposureController: CameraExposureController? = null
    private lateinit var sensorManager: SensorManager
    private lateinit var usageStatsManager: UsageStatsManager
    private var screenReceiverRegistered = false
    private var runtimeInitialized = false

    @Volatile private var targetAppForeground = false
    // False means foreground state is unknown, not that the selected app is backgrounded.
    @Volatile private var foregroundStateKnown = false
    private var lastForegroundPackage: String? = null
    private var lastForegroundEventTimestamp = 0L
    private var lastUsageEventQueryAt = 0L
    private var lastInitialUsageRecoveryAttemptElapsedMs = 0L
    // After an empty 24-hour reconstruction, do not convert "no known Activity"
    // into a confirmed background state until a new RESUMED event arrives.
    private var awaitingForegroundResumeAfterRecovery = false
    // A delayed historical RESUMED record must not release a recovery wait.
    private var awaitingForegroundResumeAfterTimestamp = 0L
    // Shared lifecycle state for startup replay and incremental UsageEvents.
    private var usageActivityState = UsageActivityState()
    private val resumedActivities get() = usageActivityState.resumedCounts
    // Older resumed records can become stale when an OEM/force-stop path omits PAUSED.
    private val latestResumedActivityKey get() = usageActivityState.latestActivityKey
    private val processedUsageEvents = LinkedHashSet<String>()
    private var foregroundMonitorJob: Job? = null
    private var lastMonitorHeartbeatAt = 0L
    private var lastLoggedForegroundPackage: String? = null
    private var lastStartAction: String = "尚未收到启动请求"
    private var lastStartId: Int = 0
    private var sensorRegistered = false
    private var motionSensorAccuracyReliable = true
    private var motionReference: AccelerometerReference? = null
    private var sensorRegisteredAtElapsedMs = 0L
    @Volatile private var lastSensorEventAtElapsedMs = 0L
    private var lastInvalidMotionSampleLogAtElapsedMs = 0L
    @Volatile private var firstSuccessfulFrameArrivalElapsedMs = 0L
    @Volatile private var firstAcceptedFaceResultElapsedMs = 0L
    @Volatile private var firstMlKitResultCompletedAtElapsedMs = 0L
    @Volatile private var lastSuccessfulFrameArrivalElapsedMs = 0L
    @Volatile private var maxSuccessfulFrameGapMs = 0L
    @Volatile private var awakeConfirmedInWindow = false
    // Decision evidence is scoped to one usable single-face evidence generation; diagnostic totals remain window-wide.
    @Volatile private var lastTargetEvidenceGenerationInWindow: Long? = null
    @Volatile private var awakeEvidenceReliableFramesInWindow = 0
    @Volatile private var awakeEvidenceUnknownFramesInWindow = 0
    @Volatile private var awakeEvidenceOpenFramesInWindow = 0
    @Volatile private var awakeEvidenceClosedFramesInWindow = 0
    @Volatile private var sleepCandidateInWindow = false
    @Volatile private var firstAwakeEvidenceFrameAtElapsedMs = 0L
    @Volatile private var lastAwakeEvidenceFrameAtElapsedMs = 0L
    @Volatile private var faceMissingFramesInWindow = 0
    @Volatile private var consecutiveNoFaceFramesInWindow = 0
    @Volatile private var lowLightEnhancementUsedInWindow = false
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
    @Volatile private var unknownNoUniqueTargetFramesInWindow = 0
    @Volatile private var unknownEyeProbabilityInvalidFramesInWindow = 0
    @Volatile private var unknownOtherFramesInWindow = 0
    @Volatile private var unknownDiagnosticSamplesInWindow = 0
    @Volatile private var bothEyesOpenFramesInWindow = 0
    @Volatile private var detectorFailureFramesInWindow = 0
    private val cameraInputDiagnosticFramesLoggedInWindow = AtomicInteger(0)
    private val cameraInputNullFrameLoggedInWindow = AtomicBoolean(false)
    private val mlKitResultDiagnosticSamplesInWindow = AtomicInteger(0)
    @Volatile private var eyeDiagnosticSamplesInWindow = 0
    @Volatile private var lastLeftEyeProbabilityInWindow: Float? = null
    @Volatile private var lastRightEyeProbabilityInWindow: Float? = null
    internal data class ExperimentFaceSnapshot(
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float,
        val rightEyeX: Float?,
        val rightEyeY: Float?,
        val leftEyeX: Float?,
        val leftEyeY: Float?
    )

    internal data class ExperimentRecognitionSnapshot(
        val frameWidth: Int,
        val frameHeight: Int,
        val faces: List<ExperimentFaceSnapshot>,
        val targetIndex: Int?,
        val leftEyeProbability: Float?,
        val rightEyeProbability: Float?,
        val frameState: String,
        val unknownCause: String?,
        val recoveryRotationDegrees: Int,
        val recoveryAttempts: Int,
        val elapsedNanos: Long,
        val frameBitmap: Bitmap
    )

    private data class CameraWindowResult(
        val analysisWindowValid: Boolean,
        val awakeConfirmed: Boolean,
        val sleepCandidate: Boolean
    )
    private data class CameraFrameAdmission(
        val dropReason: String?,
        val detector: SharedMlKitDetectionCore?,
        val frameEntryCount: Int,
        val detectorLease: DetectorSessionPool.Lease<SharedMlKitDetectionCore>? = null,
        val staleCallbackCount: Long? = null,
        val activeWindowId: Long? = null,
        val frameArrivalElapsedMs: Long = 0L,
        val orientationAdmissionGeneration: Long? = null
    )
    @Volatile private var cameraTaskDrainTimedOutInWindow = false
    internal val experimentRecognition = MutableStateFlow<ExperimentRecognitionSnapshot?>(null)
    internal val experimentCameraStatus = MutableStateFlow("未连接")
    @Volatile private var experimentObserverAttached = false
    @Volatile private var experimentLifecycleOwner: LifecycleOwner? = null
    @Volatile private var lastExperimentBitmapCaptureAtElapsedMs = 0L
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
    @Volatile private var analyzeFrameEntryCountInWindow = 0
    // Stale callbacks belong to no active window; keep only a process-wide diagnostic count.
    private val staleAnalyzerCallbackCount = AtomicLong(0L)
    @Volatile private var triggeredDropCountInWindow = 0
    @Volatile private var screenOffDropCountInWindow = 0
    @Volatile private var targetForegroundDropCountInWindow = 0
    @Volatile private var detectorUnavailableCountInWindow = 0
    @Volatile private var orientationResetDropCountInWindow = 0
    @Volatile private var detectorBusyDropCountInWindow = 0
    @Volatile private var imageNullCountInWindow = 0
    @Volatile private var mlKitSubmittedCountInWindow = 0
    @Volatile private var mlKitSuccessCountInWindow = 0
    @Volatile private var mlKitFailureCountInWindow = 0
    @Volatile private var mlKitCompleteCountInWindow = 0
    @Volatile private var framesWithFaceInWindow = 0
    private var serviceCreatedAtElapsed = 0L
    private val triggered = AtomicBoolean(false)

    // Read diagnostic switches once per admitted frame. A user toggle takes
    // effect on the next frame without repeated preference reads in callback locks.
    private fun shouldCollectVerboseCameraDiagnostics(): Boolean =
        SleepMateLog.isLoggingEnabled(this) &&
            SleepMateLog.isVerboseCameraDiagnosticsEnabled(this)
    @Volatile private var screenInteractive = true
    @Volatile private var lastNotificationMessage: String? = null

    private var detectionJob: Job? = null
    private var cameraJob: Job? = null
    private var sleepPromptJob: Job? = null
    private var sleepPromptView: android.view.View? = null
    private var experimentCameraJob: Job? = null
    private var protectionJob: Job? = null
    private val cameraMutex = Mutex()
    // Foreground refresh can be requested by both the monitor and service reconciliation.
    // Keep state reconstruction serialized while UsageEvents I/O runs off the main thread.
    private val foregroundRefreshMutex = Mutex()
    // Invalidates results whose UsageEvents read overlapped a screen-off or target change.
    private val foregroundRefreshGeneration = AtomicLong(0L)
    @Volatile private var cameraWindowId = 0L
    // Invalidates results captured before a display-orientation boundary.
    private val cameraOrientationGeneration = AtomicLong(0L)
    // Guarded by cameraWindowStateLock; closes admission at the window deadline
    // while allowing callbacks admitted before that point to finish normally.
    private var cameraWindowAcceptingFrames = false
    // Also guarded by cameraWindowStateLock. Frames arriving during an orientation
    // reset are closed immediately instead of entering the detector pipeline.
    private var cameraOrientationResetPending = false
    private val screenReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            when (intent?.action) {
                Intent.ACTION_SCREEN_OFF -> {
                    SleepMateLog.add(this@ProtectionService, "屏幕关闭广播；暂停前台应用监测")
                    foregroundRefreshGeneration.incrementAndGet()
                    screenInteractive = false
                    // Foreground state is no longer trustworthy while the screen is
                    // off: UsageEvents are not polled during this period. Invalidate
                    // the cached boolean so a failed screen-on query cannot restart
                    // detection using a package that was foreground before screen-off.
                    targetAppForeground = false
                    foregroundStateKnown = false
                    // Events are not polled while the screen is off. Force a fresh
                    // bounded history reconstruction when monitoring resumes.
                    lastUsageEventQueryAt = 0L
                    lastInitialUsageRecoveryAttemptElapsedMs = 0L
                    awaitingForegroundResumeAfterRecovery = false
                    awaitingForegroundResumeAfterTimestamp = 0L
                    lastForegroundEventTimestamp = 0L
                    usageActivityState = UsageActivityState()
                    processedUsageEvents.clear()
                    stopForegroundMonitor()
                    // Screen-off is an explicit termination condition for a committed
                    // protection run; cancel it before clearing the candidate state.
                    protectionJob?.cancel()
                    protectionJob = null
                    triggered.set(false)
                    detectionJob?.cancel()
                    detectionJob = null
                    dismissSleepPrompt()
                    cameraJob?.cancel()
                    cameraJob = null
                    experimentCameraJob?.cancel()
                    experimentCameraJob = null
                    experimentRecognition.value = null
                    experimentCameraStatus.value = "摄像头已暂停"
                    stillSince = 0L
                    synchronized(cameraWindowStateLock) {
                        cameraWindowAcceptingFrames = false
                        cameraWindowId++
                        resetOpenEyeConfirmationLocked()
                    }
                    unregisterMotionSensor("屏幕关闭", "暂停全部检测")
                    if (running.value) updateNotification("屏幕已关闭；睡眠检测与摄像头已停止")
                }
                Intent.ACTION_USER_PRESENT -> {
                    if (!running.value && experimentObserverAttached) {
                        startExperimentCamera()
                    }
                }
                Intent.ACTION_SCREEN_ON -> {
                    screenInteractive = true
                    SleepMateLog.add(this@ProtectionService, "屏幕亮起广播；检查并恢复前台应用监测")
                    // Keep permission reconciliation alive even when Usage
                    // Access is currently revoked; refreshForegroundState will
                    // remain unknown until a successful query becomes possible.
                    // A newly started monitor performs its first refresh asynchronously;
                    // avoid issuing a second query or rescheduling the same detection.
                    if (running.value) {
                        // The monitor's first refresh is asynchronous. Do not publish
                        // the cached targetAppForeground value here: screen-off has
                        // deliberately reset it to false, so doing so can overwrite
                        // the recovery result with a stale "left selected app" notice.
                        updateNotification("无法确认所选应用是否在前台；正在恢复前台状态")
                        startForegroundMonitor()
                    } else if (experimentObserverAttached) {
                        startExperimentCamera()
                    }
                }
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        activeInstance = this
        serviceCreatedAtElapsed = SystemClock.elapsedRealtime()
        SleepMateLog.addCritical(
            this,
            "保护服务 onCreate；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；elapsedRealtime=$serviceCreatedAtElapsed；thread=${Thread.currentThread().name}；说明=单独记录创建时刻，用于区分绑定创建与启动命令交付延迟"
        )
        // Build 1781 behavior: a bind-created replacement can otherwise wait
        // indefinitely for Activity recreation before receiving ACTION_RECOVER.
        // Normal startService/startForegroundService delivery arrives before this
        // bounded fallback and makes the guard below a no-op.
        android.os.Handler(mainLooper).postDelayed({
            if (
                activeInstance === this &&
                lastStartId == 0 &&
                !lifecycleRequests.isPending() &&
                !lifecycleRequests.isStopPending() &&
                isProtectionDesired(this) &&
                !running.value
            ) {
                SleepMateLog.addCritical(
                    this,
                    "服务恢复诊断：实例创建250毫秒后仍未收到onStartCommand；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；running=${running.value}；期望保持开启=true；动作=沿用1781逻辑主动补发一次RECOVER启动请求"
                )
                try {
                    requestServiceStart(this, ACTION_RECOVER)
                    SleepMateLog.addCritical(
                        this,
                        "服务恢复请求已提交；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；action=$ACTION_RECOVER"
                    )
                } catch (error: Exception) {
                    SleepMateLog.addCritical(
                        this,
                        "实例创建后的RECOVER补发失败：${error.javaClass.simpleName}: ${error.message}"
                    )
                    Log.e(TAG, "延迟服务恢复请求失败", error)
                }
            }
        }, 250L)
    }

    /**
     * Formal-monitoring dependencies are initialized only after Android accepts
     * the foreground notification. A bind-only experiment may register the shared
     * screen receiver earlier, but does not initialize sensors or UsageStats.
     */
    private fun initializeRuntimeAfterForegroundPromotion() {
        if (runtimeInitialized) return
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        usageStatsManager = getSystemService(Context.USAGE_STATS_SERVICE) as UsageStatsManager
        registerScreenReceiverIfNeeded()
        runtimeInitialized = true
    }

    // A bind-created experiment service needs screen transitions even though it
    // has not entered formal foreground monitoring.
    private fun registerScreenReceiverIfNeeded() {
        if (screenReceiverRegistered) return
        val filter = IntentFilter().apply {
            addAction(Intent.ACTION_SCREEN_ON)
            addAction(Intent.ACTION_SCREEN_OFF)
            addAction(Intent.ACTION_USER_PRESENT)
        }
        try {
            if (Build.VERSION.SDK_INT >= 33) {
                registerReceiver(screenReceiver, filter, RECEIVER_NOT_EXPORTED)
            } else {
                registerReceiver(screenReceiver, filter)
            }
            screenReceiverRegistered = true
        } catch (error: Exception) {
            SleepMateLog.add(
                this,
                "屏幕状态接收器注册失败；实验页仍由 Activity 生命周期控制；${error.javaClass.simpleName}: ${error.message}"
            )
            Log.w(TAG, "Unable to register screen-state receiver", error)
        }
        screenInteractive = (getSystemService(Context.POWER_SERVICE) as PowerManager).isInteractive
    }

    private fun recordServiceCreationDiagnostics() {
        val instanceId = System.identityHashCode(this)
        try {
            val lifecyclePrefs = getSharedPreferences(PREFERENCES_NAME, Context.MODE_PRIVATE)
            val previousInstanceId = lifecyclePrefs.getInt("last_service_instance", 0)
            val previousPid = lifecyclePrefs.getInt("last_service_pid", -1)
            val previousCreatedAt = lifecyclePrefs.getLong("last_service_created_at", 0L)
            if (previousInstanceId != 0) {
                SleepMateLog.add(this, "检测到上一次服务实例记录；previousInstance=$previousInstanceId；previousPid=$previousPid；previousCreatedElapsed=$previousCreatedAt；currentInstance=$instanceId；currentPid=${Process.myPid()}；pidChanged=${previousPid != Process.myPid()}；说明=记录可确认实例变化，但不能单凭此记录确定系统回收原因")
            }
            lifecyclePrefs.edit()
                .putInt("last_service_instance", instanceId)
                .putInt("last_service_pid", Process.myPid())
                .putLong("last_service_created_at", serviceCreatedAtElapsed)
                .apply()
        } catch (error: Exception) {
            Log.e(TAG, "Unable to read or persist service-instance diagnostics; continuing service initialization", error)
        }
        SleepMateLog.add(this, "服务实例创建；instance=$instanceId；pid=${Process.myPid()}；elapsedRealtime=$serviceCreatedAtElapsed；期望保持开启=${isProtectionDesired(this)}；说明=等待系统调用onStartCommand后再决定是否启动前台服务")
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        super.onStartCommand(intent, flags, startId)
        val startCommandEnteredAtElapsedMs = SystemClock.elapsedRealtime()
        var foregroundPromotionElapsedMs = -1L
        lastStartAction = intent?.action ?: "系统重建（intent=null）"
        lastStartId = startId
        SleepMateLog.addCritical(
            this,
            "保护服务 onStartCommand 入口；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；startId=$startId；action=$lastStartAction；flags=$flags；实例创建至命令入口耗时=${SystemClock.elapsedRealtime() - serviceCreatedAtElapsed}毫秒；thread=${Thread.currentThread().name}"
        )
        val isServiceRecreation = intent == null || intent.action == ACTION_RECOVER
        if (isServiceRecreation) {
            // A recovered service must not keep publishing a foreground decision
            // cached before its task/process was removed. Force the first successful
            // UsageEvents reconstruction to publish the new state, even when its
            // boolean value matches the old one.
            foregroundStateKnown = false
            targetAppForeground = false
            // A new service-recovery request starts a fresh reconstruction.
            // Do not carry forward a wait that belonged to an earlier failed
            // or unresolved UsageEvents timeline; if this replay is still empty,
            // the normal unknown-state path will establish a new wait.
            awaitingForegroundResumeAfterRecovery = false
            awaitingForegroundResumeAfterTimestamp = 0L
            lastNotificationMessage = "无法确认所选应用是否在前台；正在恢复前台状态"
            SleepMateLog.add(
                this,
                "服务恢复：清除旧前台状态缓存，先发布恢复状态，再由新查询确认所选应用"
            )
        }
        val deliveredStartRequestId = intent
            ?.getLongExtra(EXTRA_START_REQUEST_ID, -1L)
            ?.takeIf { it >= 0L }
        // Keep the request pending until the foreground transition succeeds
        // or the saved protection intent rejects it.
        // Serialize that decision with explicit start/stop calls so a stop
        // cannot slip between the desired-state check and foreground startup.
        val foregroundStarted = try {
            // Channel creation is required before posting, but does not need to
            // hold the lifecycle request lock that serializes explicit stop/start.
            createNotificationChannel()
            lifecycleRequests.acceptStartDelivery(
                deliveredStartRequestId,
                { isProtectionDesired(this) }
            ) {
                // Re-delivered reconcile/selection-change requests must not replace
                // an active detection or sleep-confirmation status with the startup text.
                val initialNotificationMessage = when {
                    isServiceRecreation ->
                        "无法确认所选应用是否在前台；正在恢复前台状态"
                    running.value ->
                        lastNotificationMessage ?: "睡眠保护已启动，正在等待监测条件"
                    else ->
                        "睡眠保护已启动，正在等待监测条件"
                }
                lastNotificationMessage = initialNotificationMessage
                startForeground(NOTIFICATION_ID, notification(initialNotificationMessage))
                foregroundPromotionElapsedMs =
                    SystemClock.elapsedRealtime() - startCommandEnteredAtElapsedMs
                // Publish running only after Android has accepted the foreground-service
                // transition. If startForeground throws, callers must not see a live service.
                running.value = true
            }
        } catch (error: Exception) {
            recordServiceCreationDiagnostics()
            SleepMateLog.addCritical(
                this,
                "保护服务未能进入前台；保留用户开启意图并发布恢复提示；异常=${error.javaClass.simpleName}: ${error.message}"
            )
            lifecycleRequests.withLock {
                // A failed foreground transition must stop all formal monitoring
                // work before publishing recovery. A bound experiment observer is
                // retained by stopFormalProtection() and is not treated as a stop.
                stopFormalProtection()
                notifyRecoveryRequired(this@ProtectionService, "等待系统允许恢复")
                stopSelf(startId)
            }
            return START_NOT_STICKY
        }
        if (!foregroundStarted) {
            recordServiceCreationDiagnostics()
            SleepMateLog.add(this, "收到启动/恢复请求，但用户期望状态为关闭；拒绝启动服务；action=${intent?.action ?: "系统重建（intent=null）"}")
            stopSelf(startId)
            return START_NOT_STICKY
        }
        // Serialize the formal takeover with explicit stop. A stop can arrive
        // after startForeground() succeeds but before this setup runs; without
        // this second gate, the stale start would cancel the bound experiment
        // camera and restart formal monitoring after the user had stopped it.
        val formalSetupAccepted = lifecycleRequests.withLock {
            if (lifecycleRequests.isStopPending() || !running.value) {
                false
            } else {
                initializeRuntimeAfterForegroundPromotion()
                // Formal protection takes the single service-owned camera. The
                // experiment observer remains attached and resumes after formal stop.
                experimentCameraJob?.cancel()
                experimentCameraJob = null
                experimentRecognition.value = null

                // Let refreshForegroundState() load the selected targets first.
                // A changed target list invalidates any older foreground decision.
                val requiresImmediateForegroundRefresh = intent == null ||
                    intent.action == ACTION_RECOVER ||
                    intent.action == ACTION_SELECTION_CHANGED ||
                    intent.action == ACTION_RECONCILE
                if (requiresImmediateForegroundRefresh) {
                    foregroundRefreshGeneration.incrementAndGet()
                    if (
                        intent == null ||
                        intent.action == ACTION_RECOVER ||
                        intent.action == ACTION_SELECTION_CHANGED
                    ) {
                        lastInitialUsageRecoveryAttemptElapsedMs = 0L
                    }
                }
                if (requiresImmediateForegroundRefresh && foregroundMonitorJob?.isActive == true) {
                    val refreshGeneration = foregroundRefreshGeneration.get()
                    scope.launch {
                        try {
                            refreshForegroundState(refreshGeneration)
                        } catch (error: CancellationException) {
                            throw error
                        } catch (error: Exception) {
                            if (!screenInteractive || refreshGeneration != foregroundRefreshGeneration.get()) {
                                return@launch
                            }
                            SleepMateLog.add(
                                this@ProtectionService,
                                "服务恢复/监测应用列表变更后立即刷新前台状态失败；转为未知并暂停检测：" +
                                    "${error.javaClass.simpleName}: ${error.message}"
                            )
                            markForegroundStateUnknown(
                                reason = "服务恢复/监测应用列表变更后的前台刷新异常：${error.javaClass.simpleName}",
                                notificationMessage = "无法确认所选应用是否在前台；睡眠检测已暂停，正在重试"
                            )
                        }
                    }
                }
                startForegroundMonitor()
                true
            }
        }
        if (!formalSetupAccepted) {
            SleepMateLog.add(
                this,
                "正式服务已收到停止请求；跳过过期启动命令的监测初始化；startId=$startId"
            )
            return START_NOT_STICKY
        }
        scope.launch(Dispatchers.IO) {
            recordServiceCreationDiagnostics()
            SleepMateLog.add(
                this@ProtectionService,
                "onStartCommand已完成前台提升；instance=${System.identityHashCode(this@ProtectionService)}；pid=${Process.myPid()}；startId=$startId；action=$lastStartAction；服务重建=$isServiceRecreation；onStartCommand到startForeground耗时=${foregroundPromotionElapsedMs}毫秒；服务实例创建后耗时=${SystemClock.elapsedRealtime() - serviceCreatedAtElapsed}毫秒；监测循环活动=${foregroundMonitorJob?.isActive == true}"
            )
        }
        return START_STICKY
    }

    private fun hasUsageAccess(): Boolean {
        val ops = getSystemService(Context.APP_OPS_SERVICE) as AppOpsManager
        return try { ops.checkOpNoThrow(AppOpsManager.OPSTR_GET_USAGE_STATS, Process.myUid(), packageName) == AppOpsManager.MODE_ALLOWED }
        catch (_: Exception) { false }
    }

    // Foreground polling is periodic, so it cannot be the only lock-screen gate.
    // Fail closed if the keyguard service cannot be queried.
    private fun isKeyguardLockedSafely(): Boolean = try {
        (getSystemService(Context.KEYGUARD_SERVICE) as? KeyguardManager)?.isKeyguardLocked ?: true
    } catch (_: Exception) {
        true
    }

    private fun startForegroundMonitor() {
        if (!screenInteractive) {
            SleepMateLog.add(this, "未启动前台监测循环：屏幕处于关闭状态")
            return
        }
        if (foregroundMonitorJob?.isActive == true) return
        lastMonitorHeartbeatAt = SystemClock.elapsedRealtime()
        foregroundMonitorJob = scope.launch {
            while (isActive) {
                val refreshGeneration = foregroundRefreshGeneration.get()
                try {
                    refreshForegroundState(refreshGeneration)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    // A newer refresh may have superseded this poll while it was
                    // waiting for the foreground mutex. Its failure is no longer
                    // authoritative and must not publish an unknown state.
                    if (!screenInteractive || refreshGeneration != foregroundRefreshGeneration.get()) {
                        continue
                    }
                    SleepMateLog.add(this@ProtectionService, "前台监测循环异常；前台状态转为未知并暂停检测，稍后重试：${e.javaClass.simpleName}: ${e.message}")
                    Log.e(TAG, "前台应用监测循环执行失败", e)
                    // An unexpected query/reducer failure means the cached foreground
                    // package is no longer authoritative. Never keep camera/sensor work
                    // running on the basis of that stale snapshot.
                    markForegroundStateUnknown(
                        reason = "前台监测循环异常：${e.javaClass.simpleName}",
                        notificationMessage = "无法确认所选应用是否在前台；睡眠检测已暂停，正在重试"
                    )
                }
                val now = SystemClock.elapsedRealtime()
                if (now - lastMonitorHeartbeatAt >= MONITOR_HEARTBEAT_LOG_INTERVAL_MS) {
                    lastMonitorHeartbeatAt = now
                    SleepMateLog.add(this@ProtectionService, "前台监测心跳正常；instance=${System.identityHashCode(this@ProtectionService)}；pid=${Process.myPid()}；循环活动=${foregroundMonitorJob?.isActive == true}；屏幕亮起=$screenInteractive；前台状态已确认=$foregroundStateKnown；目标应用前台=$targetAppForeground；最近识别=$lastForegroundPackage")
                }
                delay(if (targetAppForeground) ACTIVE_FOREGROUND_POLL_MS else IDLE_FOREGROUND_POLL_MS)
            }
        }
        // Start the first foreground query before doing synchronous diagnostics.
        scope.launch(Dispatchers.IO) {
            SleepMateLog.add(
                this@ProtectionService,
                "前台应用监测循环已启动；心跳日志间隔=${MONITOR_HEARTBEAT_LOG_INTERVAL_MS / 60_000L}分钟；屏幕亮起=$screenInteractive"
            )
        }
    }

    private fun stopForegroundMonitor() {
        if (foregroundMonitorJob != null) SleepMateLog.add(this, "前台应用监测循环已请求停止/暂停")
        foregroundMonitorJob?.cancel()
        foregroundMonitorJob = null
    }

    private suspend fun refreshForegroundState(
        requestGeneration: Long = foregroundRefreshGeneration.get()
    ): Boolean = foregroundRefreshMutex.withLock {
        // A refresh queued behind an older UsageEvents read must not become
        // current merely because it acquires the mutex after a newer recovery.
        if (!screenInteractive || requestGeneration != foregroundRefreshGeneration.get()) {
            return@withLock false
        }
        refreshForegroundStateLocked(requestGeneration)
    }

    private suspend fun refreshForegroundStateLocked(refreshGeneration: Long): Boolean {
        if (!screenInteractive || refreshGeneration != foregroundRefreshGeneration.get()) return false
        val selected = try {
            MediaAppPreferences.getSelectedPackages(this)
        } catch (error: Exception) {
            SleepMateLog.add(
                this,
                "所选应用配置读取失败：${error.javaClass.simpleName}: ${error.message}；前台状态转为未知，暂停检测并稍后重试"
            )
            Log.e(TAG, "读取所选监测应用配置失败", error)
            markForegroundStateUnknown("所选应用配置读取异常")
            return false
        }
        // With no selected targets there is nothing to monitor. Avoid checking
        // Usage Access/keyguard state or replaying UsageEvents until a target exists.
        if (selected.isEmpty()) {
            lastUsageEventQueryAt = 0L
            lastInitialUsageRecoveryAttemptElapsedMs = 0L
            lastForegroundEventTimestamp = 0L
            usageActivityState = UsageActivityState()
            processedUsageEvents.clear()
            awaitingForegroundResumeAfterRecovery = false
            awaitingForegroundResumeAfterTimestamp = 0L
            lastForegroundPackage = null
            lastLoggedForegroundPackage = null
            setTargetAppForeground(false)
            return true
        }
        if (isKeyguardLockedSafely()) {
            markForegroundStateUnknown(
                reason = "设备仍处于锁屏状态",
                resetRecoveryThrottle = true,
                notificationMessage = "等待解锁后恢复前台监测"
            )
            return false
        }
        if (!hasUsageAccess()) {
            markForegroundStateUnknown("使用情况访问权限不可用", resetRecoveryThrottle = true)
            return false
        }
        // Resolve the launcher once per poll. Initial recovery may replay many
        // UsageEvents; querying PackageManager inside that loop repeats the same work.
        val defaultLauncherPackage = getDefaultLauncherPackage()
        // UsageEvents timestamps use wall-clock time, but retry throttling must
        // use the monotonic elapsed-realtime clock so clock corrections cannot
        // postpone foreground-state recovery or trigger a rapid retry loop.
        val now = System.currentTimeMillis()
        val nowElapsedMs = SystemClock.elapsedRealtime()

        // UsageEvents uses wall-clock timestamps. If the clock moved back far
        // enough that the prior overlap query would start after its end, the
        // empty/invalid query must not leave a stale foreground Activity active.
        if (hasUsageEventQueryClockRollback(
                lastUsageEventQueryAt,
                now,
                USAGE_EVENT_OVERLAP_MS
            )
        ) {
            SleepMateLog.add(
                this,
                "检测到系统时间回拨导致UsageEvents查询窗口失效；前台状态转为未知并重新恢复历史"
            )
            markForegroundStateUnknown("系统时间回拨导致UsageEvents时间线中断")
            return false
        }

        data class UsageEventSnapshot(
            val timestamp: Long,
            val eventType: Int,
            val packageName: String,
            val className: String?
        )

        suspend fun readEvents(startTime: Long): List<UsageEventSnapshot>? {
            val snapshots = try {
                withContext(Dispatchers.IO) {
                    val events = usageStatsManager.queryEvents(startTime, now) ?: return@withContext null
                    val result = ArrayList<UsageEventSnapshot>()
                    val event = UsageEvents.Event()
                    var scannedEventCount = 0
                    while (events.hasNextEvent()) {
                        // UsageEvents iteration itself is synchronous and cannot be
                        // cancelled by the coroutine. Stop stale large reads in
                        // bounded batches so a fresh recovery is not held behind them.
                        if ((scannedEventCount++ and 0x3F) == 0 &&
                            (!screenInteractive || refreshGeneration != foregroundRefreshGeneration.get())
                        ) {
                            return@withContext null
                        }
                        events.getNextEvent(event)
                        val relevantLifecycleEvent =
                            isUsageActivityResumedEvent(event.eventType, Build.VERSION.SDK_INT) ||
                                isUsageActivityPausedEvent(event.eventType, Build.VERSION.SDK_INT) ||
                                (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q &&
                                    (event.eventType == UsageEvents.Event.DEVICE_SHUTDOWN ||
                                        event.eventType == UsageEvents.Event.DEVICE_STARTUP))
                        if (!relevantLifecycleEvent) continue
                        result += UsageEventSnapshot(
                            timestamp = event.timeStamp,
                            eventType = event.eventType,
                            packageName = event.packageName,
                            className = event.className
                        )
                    }
                    result
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                // A newer recovery/selection/screen transition may have invalidated
                // this read while UsageStatsManager was suspended on the IO dispatcher.
                // A stale failure must not clear the state established by that newer request.
                if (!screenInteractive || refreshGeneration != foregroundRefreshGeneration.get()) {
                    return null
                }
                SleepMateLog.add(
                    this,
                    "UsageStats前台事件查询/读取失败：${e.javaClass.simpleName}: ${e.message}；状态转为未知，暂停检测并稍后重试"
                )
                Log.e(TAG, "前台应用事件查询/读取失败", e)
                markForegroundStateUnknown("UsageEvents查询或读取异常")
                return null
            }
            if (snapshots == null) {
                // Treat a null result like an exception: only the current refresh
                // generation is allowed to publish an unknown foreground state.
                if (!screenInteractive || refreshGeneration != foregroundRefreshGeneration.get()) {
                    return null
                }
                SleepMateLog.add(
                    this,
                    "UsageStats前台事件查询返回null；本轮状态转为未知并稍后重试"
                )
                markForegroundStateUnknown("UsageEvents查询返回null")
            }
            return snapshots
        }

        val isInitialRecovery = lastUsageEventQueryAt == 0L
        val snapshots: List<UsageEventSnapshot>
        if (isInitialRecovery) {
            // Widen the startup replay only while the current foreground Activity
            // remains unresolved. The 24-hour value is a hard upper bound, not a
            // mandatory scan duration.
            if (lastInitialUsageRecoveryAttemptElapsedMs > 0L &&
                nowElapsedMs - lastInitialUsageRecoveryAttemptElapsedMs < INITIAL_USAGE_RECOVERY_RETRY_MS
            ) {
                markForegroundStateUnknown(
                    reason = "前台历史恢复仍处于重试间隔内",
                    notificationMessage = "无法确认所选应用是否在前台；正在恢复前台状态"
                )
                return false
            }
            lastInitialUsageRecoveryAttemptElapsedMs = nowElapsedMs.coerceAtLeast(1L)

            // Escalate only when the shorter history cannot reconstruct an active
            // Activity. The 24-hour window remains a hard recovery bound.
            val recoveryWindows = longArrayOf(
                INITIAL_USAGE_EVENT_WINDOW_MS / 24L,  // 1 hour: normal fast path
                INITIAL_USAGE_EVENT_WINDOW_MS / 4L,   // 6 hours: intermediate fallback
                INITIAL_USAGE_EVENT_WINDOW_MS        // 24-hour hard maximum
            )
            var resolvedRecentSnapshots: List<UsageEventSnapshot>? = null
            var resolvedState: UsageActivityState? = null
            var resolvedLastForegroundEventTimestamp = 0L
            // Retain the widest successfully reconstructed state even when no
            // Activity is currently resumed. A later retry can then read only
            // events newer than this anchor instead of replaying 24 hours again.
            var continuationState: UsageActivityState? = null
            var continuationRecentSnapshots: List<UsageEventSnapshot> = emptyList()
            var continuationLastForegroundEventTimestamp = 0L
            for (windowMs in recoveryWindows) {
                val candidate = readEvents((now - windowMs).coerceAtLeast(0L)) ?: return false
                // Do not widen an obsolete query after a screen or selection change.
                if (!screenInteractive || refreshGeneration != foregroundRefreshGeneration.get()) {
                    return false
                }
                val recovered = withContext(Dispatchers.Default) {
                    val state = UsageActivityState()
                    val recentEvents = ArrayList<UsageEventSnapshot>()
                    var latestResumedTimestamp = 0L
                    val overlapStart = (now - USAGE_EVENT_OVERLAP_MS).coerceAtLeast(0L)
                    for ((index, item) in candidate.withIndex()) {
                        // A large replay is CPU work too. Stop it promptly when the
                        // target selection or screen state invalidates this snapshot.
                        if ((index and 0x3F) == 0 &&
                            (!screenInteractive || refreshGeneration != foregroundRefreshGeneration.get())
                        ) {
                            return@withContext null
                        }
                        reduceUsageActivityState(
                            state, item.eventType, item.packageName,
                            item.className, Build.VERSION.SDK_INT
                        )
                        if (item.timestamp >= overlapStart) recentEvents += item
                        if (isUsageActivityResumedEvent(item.eventType, Build.VERSION.SDK_INT) &&
                            item.timestamp > latestResumedTimestamp
                        ) {
                            latestResumedTimestamp = item.timestamp
                        }
                    }
                    Triple(state, recentEvents, latestResumedTimestamp)
                } ?: return false
                if (!screenInteractive || refreshGeneration != foregroundRefreshGeneration.get()) {
                    return false
                }
                val candidateState = recovered.first
                val candidateLatest = candidateState.latestActivityKey
                val latestResumeCount = candidateLatest?.let { candidateState.resumedCounts[it] ?: 0 } ?: 0
                val activePageSummary = candidateState.resumedCounts.entries.joinToString(",") { entry ->
                    "${entry.key.substringBefore('\u0000')}/${entry.key.substringAfter('\u0000')}×${entry.value}"
                }
                val replayEventTail = candidate.takeLast(10).joinToString(" || ") { item ->
                    val typeName = when {
                        isUsageActivityResumedEvent(item.eventType, Build.VERSION.SDK_INT) -> "RESUMED"
                        isUsageActivityPausedEvent(item.eventType, Build.VERSION.SDK_INT) -> "PAUSED"
                        item.eventType == UsageEvents.Event.DEVICE_SHUTDOWN -> "DEVICE_SHUTDOWN"
                        item.eventType == UsageEvents.Event.DEVICE_STARTUP -> "DEVICE_STARTUP"
                        else -> item.eventType.toString()
                    }
                    "${item.timestamp}:$typeName:${item.packageName}/${item.className ?: "<null>"}"
                }
                val replayOutOfOrderPairs = candidate.zipWithNext().count { (before, after) ->
                    after.timestamp < before.timestamp
                }
                continuationState = candidateState
                continuationRecentSnapshots = recovered.second
                continuationLastForegroundEventTimestamp = recovered.third

                if (candidateLatest != null && (candidateState.resumedCounts[candidateLatest] ?: 0) > 0) {
                    resolvedRecentSnapshots = recovered.second
                    resolvedState = candidateState
                    resolvedLastForegroundEventTimestamp = recovered.third
                    val recoveredActivePages = candidateState.resumedCounts.entries
                        .filter { it.key.substringBefore('\u0000') in selected }
                        .joinToString(",") { entry ->
                            "${entry.key.substringBefore('\u0000')}/${entry.key.substringAfter('\u0000')}×${entry.value}"
                        }
                    SleepMateLog.add(
                        this,
                        "前台历史恢复已明确；回放窗口=${windowMs / 60_000L}分钟；事件数=${candidate.size}；最新页面=${candidateLatest.substringBefore('\u0000')}；最新页面恢复计数=$latestResumeCount；全部恢复页面=[$activePageSummary]；所选应用恢复页面=[${recoveredActivePages.ifEmpty { "无" }}]；事件时间倒序相邻对=$replayOutOfOrderPairs；最近10条事件=[$replayEventTail]；无需继续向更早历史追溯"
                    )
                    break
                }
            }

            snapshots = resolvedRecentSnapshots ?: run {
                SleepMateLog.add(
                    this,
                    "前台历史恢复仍无法明确；已达到24小时最大回放范围；保持待确认并稍后重试，不将未知状态判定为离开目标应用"
                )
                markForegroundStateUnknown(
                    reason = "前台历史回放后仍没有可确认的活动页面",
                    notificationMessage = "无法确认所选应用是否在前台；正在恢复前台状态"
                )
                // The history query itself succeeded, so its reducer state is a
                // valid continuation point even though it did not identify an
                // active page. Preserve only the overlap identities needed to
                // make the next incremental query idempotent.
                continuationState?.let { state ->
                    usageActivityState = state
                    lastForegroundEventTimestamp = continuationLastForegroundEventTimestamp
                    lastUsageEventQueryAt = now
                    processedUsageEvents.clear()
                    val overlapKeys = continuationRecentSnapshots
                        .filter { it.timestamp >= (now - USAGE_EVENT_OVERLAP_MS).coerceAtLeast(0L) }
                        .map { item ->
                            "${item.timestamp}:${item.eventType}:${item.packageName}:${item.className.orEmpty()}"
                        }
                    processedUsageEvents.addAll(buildUsageEventDeduplicationKeys(overlapKeys))
                    awaitingForegroundResumeAfterRecovery = true
                    awaitingForegroundResumeAfterTimestamp = now
                    SleepMateLog.add(
                        this,
                        "前台历史回放已建立增量续接点；后续仅查询新事件及5秒重叠区，不重复回放完整历史"
                    )
                }
                return false
            }

            // Keep the reconstructed state; replaying the same history again below
            // would repeat the expensive reducer pass without changing its result.
            usageActivityState = checkNotNull(resolvedState)
            lastForegroundEventTimestamp = resolvedLastForegroundEventTimestamp
            processedUsageEvents.clear()
        } else {
            snapshots = readEvents(
                (lastUsageEventQueryAt - USAGE_EVENT_OVERLAP_MS).coerceAtLeast(0L)
            ) ?: return false
        }

        // The query ran off-main. A screen-off or target-selection change may have
        // happened while it was suspended; never publish that now-stale snapshot.
        if (!screenInteractive || refreshGeneration != foregroundRefreshGeneration.get()) {
            return false
        }

        // UsageEvents does not expose its hidden Activity instance ID to ordinary
        // apps. Include an occurrence ordinal so identical records in one ordered
        // batch retain their multiplicity and overlapping queries remain idempotent.
        val deduplicationWindowStart = if (isInitialRecovery) {
            (now - USAGE_EVENT_OVERLAP_MS).coerceAtLeast(0L)
        } else {
            (lastUsageEventQueryAt - USAGE_EVENT_OVERLAP_MS).coerceAtLeast(0L)
        }
        // Keep every identity that can still reappear in the next overlapping
        // query. A fixed count cap can evict live keys during a dense event burst.
        pruneUsageEventDeduplicationKeys(processedUsageEvents, deduplicationWindowStart)
        // Only events in the overlap can reappear in the next query. Build
        // occurrence keys for that small tail instead of allocating a second
        // full-history list of base keys, keys, and zipped pairs.
        val recentEventOccurrences = HashMap<String, Int>()
        var observedResumeAfterUnresolvedRecovery = false
        for (item in snapshots) {
            val className = item.className
            if (item.timestamp >= deduplicationWindowStart) {
                val baseKey =
                    "${item.timestamp}:${item.eventType}:${item.packageName}:${item.className.orEmpty()}"
                val occurrence = recentEventOccurrences[baseKey] ?: 0
                recentEventOccurrences[baseKey] = occurrence + 1
                if (!processedUsageEvents.add("$baseKey:$occurrence")) continue
            }

            if (!isInitialRecovery && awaitingForegroundResumeAfterRecovery &&
                isUsageActivityResumedEvent(item.eventType, Build.VERSION.SDK_INT) &&
                isForegroundResumeEventFresh(item.timestamp, awaitingForegroundResumeAfterTimestamp)
            ) {
                observedResumeAfterUnresolvedRecovery = true
            }
            val eventTypeName = if (isInitialRecovery) null else when {
                isUsageActivityResumedEvent(item.eventType, Build.VERSION.SDK_INT) -> "RESUMED"
                isUsageActivityPausedEvent(item.eventType, Build.VERSION.SDK_INT) -> "PAUSED"
                else -> null
            }
            if (!isInitialRecovery) {
                reduceUsageActivityState(
                    usageActivityState, item.eventType, item.packageName,
                    className, Build.VERSION.SDK_INT
                )
            }
            if (!isInitialRecovery &&
                isUsageActivityResumedEvent(item.eventType, Build.VERSION.SDK_INT) &&
                item.timestamp > lastForegroundEventTimestamp
            ) {
                lastForegroundEventTimestamp = item.timestamp
            }
            if (!isInitialRecovery && eventTypeName != null) {
                val eventPackage = item.packageName
                val relevant = eventPackage in selected ||
                    eventPackage == lastForegroundPackage ||
                    eventPackage == packageName ||
                    eventPackage == defaultLauncherPackage
                if (relevant) {
                    val activePages = resumedActivities.entries
                        .filter { it.key.substringBefore('\u0000') in selected }
                        .joinToString(",") { entry ->
                            "${entry.key.substringBefore('\u0000')}/${entry.key.substringAfter('\u0000')}×${entry.value}"
                        }
                    SleepMateLog.add(
                        this,
                        "前台Activity事件诊断：type=$eventTypeName；package=$eventPackage；activityClass=${className ?: "<null>"}；timestamp=${item.timestamp}；className为空=${className == null}；处理后所选应用恢复页面=[${activePages.ifEmpty { "无" }}]"
                    )
                }
            }
        }

        lastUsageEventQueryAt = advanceUsageEventQueryAnchor(lastUsageEventQueryAt, now)
        if (awaitingForegroundResumeAfterRecovery &&
            !shouldResolveForegroundRecoveryWait(
                observedFreshResume = observedResumeAfterUnresolvedRecovery,
                hasActiveResumedActivity = latestResumedActivityKey != null
            )
        ) {
            // Incremental reads are succeeding, but an empty reconstructed state
            // is not proof that the selected app is in the background. Stay unknown
            // until the event stream supplies a new foreground Activity.
            updateNotificationIfChanged("无法确认所选应用是否在前台；正在恢复前台状态")
            return false
        }
        if (observedResumeAfterUnresolvedRecovery) {
            awaitingForegroundResumeAfterRecovery = false
            awaitingForegroundResumeAfterTimestamp = 0L
        }
        val foreground = latestResumedActivityKey?.substringBefore('\u0000')
        lastForegroundPackage = foreground
        val selectedAppResumed = foreground in selected
        if (lastLoggedForegroundPackage != foreground) {
            SleepMateLog.add(
                this,
                "前台应用识别变化：${lastLoggedForegroundPackage ?: "无/未知"} → ${foreground ?: "无/未知"}；所选应用仍有恢复中的页面=$selectedAppResumed"
            )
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

    private fun markForegroundStateUnknown(
        reason: String,
        resetRecoveryThrottle: Boolean = false,
        notificationMessage: String = "无法确认所选应用是否在前台；请检查使用情况访问权限"
    ) {
        val wasKnown = foregroundStateKnown
        val wasAwaitingFreshForegroundResume = awaitingForegroundResumeAfterRecovery
        foregroundStateKnown = false
        targetAppForeground = false
        // If recovery was already waiting for a post-recovery RESUMED event,
        // a broken UsageEvents timeline must not silently drop that requirement.
        // Restart the freshness boundary because the next reconstruction follows
        // this unknown interval and must be followed by a genuinely new event.
        awaitingForegroundResumeAfterRecovery = wasAwaitingFreshForegroundResume
        awaitingForegroundResumeAfterTimestamp =
            if (wasAwaitingFreshForegroundResume) System.currentTimeMillis() else 0L
        // The event stream can no longer be trusted as a continuous timeline.
        // Force a fresh bounded reconstruction on the next successful query.
        lastUsageEventQueryAt = 0L
        lastForegroundEventTimestamp = 0L
        // Permission restoration should recover immediately. Query failures,
        // however, must retain the 15-second retry throttle instead of polling
        // the same failing UsageEvents range on every foreground-monitor tick.
        if (resetRecoveryThrottle) lastInitialUsageRecoveryAttemptElapsedMs = 0L
        usageActivityState = UsageActivityState()
        processedUsageEvents.clear()
        val hasActiveDetectionResources =
            wasKnown ||
                detectionJob?.isActive == true ||
                cameraJob?.isActive == true ||
                sensorRegistered ||
                synchronized(cameraWindowStateLock) { cameraWindowAcceptingFrames }
        if (!hasActiveDetectionResources) {
            // No active window can publish another frame, but discard any old mirror.
            if (experimentObserverAttached) {
                synchronized(cameraWindowStateLock) { experimentRecognition.value = null }
            }
            // The first foreground query can fail before any known state exists.
            // Avoid repeating teardown/logging when there is nothing to stop, but
            // do not skip cleanup if an earlier platform unregister failed.
            updateNotificationIfChanged(notificationMessage)
            return
        }
        SleepMateLog.add(this, "所选应用前台状态变为未知：$reason；暂停检测但不判定为用户离开应用")
        detectionJob?.cancel()
        detectionJob = null
        // Unknown is not proof that the user left the selected app, but it is
        // insufficient authority to finish a camera decision. Cancel the window
        // coroutine and invalidate its token; submitted ML Kit Tasks still settle
        // through their own leases, while late callbacks cannot contribute evidence.
        cameraJob?.cancel()
        cameraJob = null
        synchronized(cameraWindowStateLock) {
            cameraWindowAcceptingFrames = false
            cameraWindowId++
            resetOpenEyeConfirmationLocked()
            // Share the publication lock: an in-flight old callback either
            // publishes before this clear or is rejected by the new window ID.
            if (experimentObserverAttached) experimentRecognition.value = null
        }
        if (sensorRegistered) {
            unregisterMotionSensor("前台状态未知", "暂停新检测")
        }
        updateNotification(notificationMessage)
    }

    private fun setTargetAppForeground(active: Boolean) {
        if (foregroundStateKnown && targetAppForeground == active) return
        foregroundStateKnown = true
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
            dismissSleepPrompt()
            cameraJob?.cancel()
            unregisterMotionSensor("离开所选应用", "暂停检测")
            // Once formal protection has been queued, leaving the selected app must not
            // clear its triggered state or cancel the HOME/lock sequence.
            if (protectionJob?.isCompleted != false) {
                triggered.set(false)
            }
            synchronized(cameraWindowStateLock) {
                cameraWindowAcceptingFrames = false
                cameraWindowId++
                resetOpenEyeConfirmationLocked()
                // Atomically invalidate the formal window and its mirrored frame.
                if (experimentObserverAttached) experimentRecognition.value = null
            }
            updateNotification("已离开所选应用，睡眠检测已暂停")
        }
    }

    private fun registerMotionSensor() {
        // A failed unregister leaves the platform listener's ownership uncertain.
        // Its callback admission has already been closed by clearing the registration
        // timestamp, so retry detachment before attempting to register a fresh listener.
        if (sensorRegistered) {
            unregisterMotionSensor("重新注册前清理旧监听", "注册新监听")
            if (sensorRegistered) {
                SleepMateLog.record(
                    this,
                    "运动传感器重新注册跳过：旧监听注销仍失败；避免重复注册或保留失效监听"
                )
                return
            }
        }
        motionSensorAccuracyReliable = true
        motionReference = null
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
        lastInvalidMotionSampleLogAtElapsedMs = 0L
        stillSince = 0L
        motionReference = null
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
            try {
                SleepMateLog.add(this, "运动传感器注销跳过；原因=$reason；注销前已注册=false；下一阶段=$nextStage")
            } catch (_: Exception) {
                // A missing listener requires no teardown; logging is best-effort.
            }
            return
        }

        var unregisterSucceeded = false
        try {
            try {
                flushMotionDiagnosticSummary("传感器监听结束：$reason")
            } catch (error: Exception) {
                try {
                    Log.w(TAG, "Motion diagnostic flush failed during unregister: ${error.javaClass.simpleName}: ${error.message}", error)
                } catch (_: Exception) {
                    // Diagnostics must not prevent listener teardown.
                }
            }
        } finally {
            // Even a fatal diagnostic failure must not skip platform listener
            // detachment. Fatal Errors are not converted into ordinary failures.
            try {
                sensorManager.unregisterListener(this)
                unregisterSucceeded = true
            } catch (error: Exception) {
                try {
                    Log.w(TAG, "Motion sensor unregister failed: ${error.javaClass.simpleName}: ${error.message}", error)
                } catch (_: Exception) {
                    // Continue resetting local state even if diagnostics fail.
                }
            } finally {
                // Close callback admission even when the platform call fails.
                // Keep the registration flag only on ordinary unregister failure
                // so a later lifecycle transition can retry.
                sensorRegistered = !unregisterSucceeded
                motionSensorAccuracyReliable = true
                sensorRegisteredAtElapsedMs = 0L
                lastSensorEventAtElapsedMs = 0L
                stillSince = 0L
                motionReference = null
            }
        }
        try {
            SleepMateLog.add(
                this,
                "运动传感器已请求注销；原因=$reason；注销前已注册=true；注销调用成功=$unregisterSucceeded；本轮注册时长=${registeredDurationMs}ms；下一阶段=$nextStage"
            )
        } catch (_: Exception) {
            // Teardown state must not depend on diagnostic persistence.
        }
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
            event?.sensor?.type != Sensor.TYPE_ACCELEROMETER || !motionSensorAccuracyReliable
        ) return
        // SensorEvent.timestamp uses the elapsed-realtime time base. Ignore samples
        // queued before this registration so an old callback cannot seed a new
        // stillness interval or make a stale sensor stream look fresh.
        val sampleAtElapsedMs = event.timestamp / 1_000_000L
        val registrationAtElapsedMs = sensorRegisteredAtElapsedMs
        if (registrationAtElapsedMs <= 0L || sampleAtElapsedMs < registrationAtElapsedMs) {
            return
        }
        val now = SystemClock.elapsedRealtime()
        val previousSensorEventAt = lastSensorEventAtElapsedMs
        if (!isFreshMotionSensorSample(
                sampleAtElapsedMs,
                now,
                registrationAtElapsedMs,
                SENSOR_EVENT_STALE_TIMEOUT_MS
            )
        ) {
            if (shouldResetStillnessForStaleSample(
                    previousSensorEventAt,
                    now,
                    SENSOR_EVENT_STALE_TIMEOUT_MS
                )
            ) {
                stillSince = 0L
                motionReference = null
            }
            return
        }
        // Ignore duplicate or out-of-order callbacks before inspecting payloads;
        // an old malformed callback must not reset a newer valid sensor interval.
        if (previousSensorEventAt > 0L && sampleAtElapsedMs <= previousSensorEventAt) {
            return
        }
        // A fresh malformed sample proves that this interval has no usable
        // motion evidence. Break stillness immediately rather than letting its
        // elapsed time count toward the sleep-detection trigger.
        val values = event.values
        if (values.size < 3 || !values[0].isFinite() || !values[1].isFinite() || !values[2].isFinite()) {
            // Freshness and monotonic ordering were established above, so this
            // malformed sample definitively breaks the current stillness interval.
            stillSince = 0L
            motionReference = null
            if (lastInvalidMotionSampleLogAtElapsedMs == 0L ||
                now - lastInvalidMotionSampleLogAtElapsedMs >= INVALID_SENSOR_SAMPLE_LOG_INTERVAL_MS
            ) {
                lastInvalidMotionSampleLogAtElapsedMs = now
                SleepMateLog.record(
                    this,
                    "motion sensor sample invalid: expected 3 finite accelerometer axes; stillness continuity reset"
                )
            }
            return
        }
        lastInvalidMotionSampleLogAtElapsedMs = 0L
        if (previousSensorEventAt == 0L) {
            SleepMateLog.record(
                this,
                "motion sensor first valid sample received; registrationToSampleMs=" +
                    (sampleAtElapsedMs - sensorRegisteredAtElapsedMs).coerceAtLeast(0L)
            )
        }
        // A fresh callback after a long delivery gap cannot continue an older
        // stillness interval: no sensor evidence exists for the missing period.
        if (shouldResetStillnessForStaleSample(
                previousSensorEventAt,
                sampleAtElapsedMs,
                SENSOR_EVENT_STALE_TIMEOUT_MS
            )
        ) {
            stillSince = 0L
            // A long delivery gap also invalidates the old gravity baseline:
            // the device may have rotated while no sensor evidence was available.
            motionReference = null
        }
        // Only a fresh, in-order sample may establish or compare the gravity baseline.
        // Stale queued callbacks must not influence the next valid motion decision.
        val magnitude = kotlin.math.sqrt(
            values[0] * values[0] +
            values[1] * values[1] +
            values[2] * values[2]
        )
        val reference = motionReference
        val isMotion = isAccelerometerMotion(
            magnitude = magnitude,
            x = values[0],
            y = values[1],
            z = values[2],
            reference = reference,
            gravityMagnitude = SensorManager.GRAVITY_EARTH,
            magnitudeThreshold = MOVEMENT_THRESHOLD,
            orientationDeltaThreshold = ORIENTATION_MOVEMENT_THRESHOLD
        )
        if (reference == null) {
            // Keep the first valid gravity vector for this sensor round.
            // Updating it every sample would hide slow device rotation.
            motionReference = AccelerometerReference(values[0], values[1], values[2])
        }
        val wasStill = stillSince > 0L
        lastSensorEventAtElapsedMs = sampleAtElapsedMs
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
            stillSince = sampleAtElapsedMs
            SleepMateLog.addVerbose(this, "phone became still; 8-second stillness timer started")
            // A newly valid still sample is the event that starts the 8-second
            // window. Wake the pending first-sample timeout so camera admission
            // is checked at the stillness deadline instead of waiting for the
            // original 10-second sensor-startup timeout to expire.
            scheduleDetection(PHONE_STILL_REQUIRED_MS, requireIdle = true)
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
            if (!(isMotionSensorRegistrationUsable(sensorRegistered, sensorRegisteredAtElapsedMs) && lastSensorEventAtElapsedMs == 0L)) {
                updateNotificationIfChanged("检测间隔已结束；正在检查运动传感器状态")
            }
            if (!isMotionSensorRegistrationUsable(sensorRegistered, sensorRegisteredAtElapsedMs)) {
                SleepMateLog.record(this@ProtectionService, "完整检测间隔已满足；开始注册运动传感器")
                registerMotionSensor()
                if (!isMotionSensorRegistrationUsable(sensorRegistered, sensorRegisteredAtElapsedMs)) {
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

    private fun isExperimentCameraOwnerActive(owner: LifecycleOwner): Boolean {
        val power = getSystemService(Context.POWER_SERVICE) as PowerManager
        return experimentObserverAttached &&
            experimentLifecycleOwner === owner &&
            owner.lifecycle.currentState.isAtLeast(androidx.lifecycle.Lifecycle.State.STARTED) &&
            power.isInteractive &&
            screenInteractive &&
            !isKeyguardLockedSafely()
    }

    /**
     * A pending explicit stop is authoritative even if persisting the disabled
     * preference failed. Serialize this decision with start/stop delivery so a
     * bound experiment client can keep its camera after formal protection stops.
     */
    private fun canRunExperimentCamera(): Boolean =
        lifecycleRequests.canRunExperimentCamera(
            formalRunning = { running.value },
            desiredEnabled = { isProtectionDesired(this) }
        )

    private fun startExperimentCamera() {
        val owner = experimentLifecycleOwner ?: return
        if (!isExperimentCameraOwnerActive(owner) || experimentCameraJob?.isActive == true) return
        if (!canRunExperimentCamera()) {
            experimentCameraStatus.value =
                if (running.value) "正式保护正在运行" else "正式保护状态切换中，实验摄像头暂不可用"
            return
        }
        experimentRecognition.value = null
        experimentCameraStatus.value = "正在启动摄像头…"
        experimentCameraJob = scope.launch {
            val thisJob = currentCoroutineContext()[Job]
            try {
                while (isActive && isExperimentCameraOwnerActive(owner) &&
                    canRunExperimentCamera()
                ) {
                    runCameraWindow(experimentOnly = true, cameraLifecycleOwner = owner)
                    if (isActive && experimentObserverAttached &&
                        experimentLifecycleOwner === owner && canRunExperimentCamera()
                    ) {
                        delay(250L)
                    }
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                SleepMateLog.add(this@ProtectionService,
                    "实验摄像头识别停止：${error.javaClass.simpleName}: ${error.message ?: "no message"}")
                experimentRecognition.value = null
                experimentCameraStatus.value = "摄像头启动或识别失败：${error.javaClass.simpleName}"
            } finally {
                if (experimentCameraJob === thisJob) {
                    experimentCameraJob = null
                    if (experimentCameraStatus.value == "正在启动摄像头…" ||
                        experimentCameraStatus.value == "摄像头已启动，正在识别") {
                        experimentCameraStatus.value = "摄像头已暂停"
                    }
                }
            }
        }
    }

    private fun startCameraCheck() {
        if (cameraJob?.isActive == true || !screenInteractive || !targetAppForeground || triggered.get()) return
        if (isKeyguardLockedSafely()) {
            markForegroundStateUnknown(
                reason = "设备在相机窗口启动前进入锁屏状态",
                resetRecoveryThrottle = true,
                notificationMessage = "等待解锁后恢复前台监测"
            )
            return
        }
        cameraJob = scope.launch {
            if (isKeyguardLockedSafely()) {
                markForegroundStateUnknown(
                    reason = "设备在相机窗口启动前进入锁屏状态",
                    resetRecoveryThrottle = true,
                    notificationMessage = "等待解锁后恢复前台监测"
                )
                return@launch
            }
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

            if (!isActive || !screenInteractive || !foregroundStateKnown ||
                !targetAppForeground || triggered.get()
            ) {
                return@launch
            }

            val retryIntervalMs = DetectionIntervalPreferences.getIntervalMs(this@ProtectionService)
            val result = roundResult
            when {
                result != null && result.analysisWindowValid && result.sleepCandidate -> {
                    SleepMateLog.record(this@ProtectionService, "camera decision: reliable bilateral closed-eye evidence")
                    enterSleepCandidate("reliable_bilateral_closed_eye_evidence")
                }

                result != null && result.analysisWindowValid && result.awakeConfirmed -> {
                    val minutes = DetectionIntervalPreferences.getMinutes(this@ProtectionService)
                    SleepMateLog.record(
                        this@ProtectionService,
                        "camera decision: both eyes simultaneously open; next recheck in " + minutes + " minutes"
                    )
                    updateNotification("已确认双眼同时睁开；约" + minutes + "分钟后复查")
                    scheduleDetection(retryIntervalMs)
                }

                else -> {
                    val reason = when {
                        result == null -> "no_result:" + (failureReason ?: "unknown")
                        !result.analysisWindowValid -> "invalid_analysis_window"
                        else -> "eye_state_not_reliably_classified"
                    }
                    SleepMateLog.record(this@ProtectionService, "camera decision unresolved; showing no-camera confirmation; reason=$reason")
                    showSleepPrompt()
                }
            }
        }
    }

    @androidx.annotation.OptIn(markerClass = [ExperimentalCamera2Interop::class])
    private suspend fun runCameraWindow(
        experimentOnly: Boolean = false,
        cameraLifecycleOwner: LifecycleOwner = this
    ): CameraWindowResult = cameraMutex.withLock {
        // The previous window closes frame admission before draining. Wait for
        // leases on its active detector session; on timeout, retire that session.
        // Its outstanding Tasks keep their own leases and remain isolated from a
        // replacement session, subject to the pool's bounded session capacity.
        val activeSessionLeasesDrained = withTimeoutOrNull(CAMERA_TASK_DRAIN_TIMEOUT_MS) {
            while (detectorSessions.activeLeaseCount() != 0) delay(25L)
            true
        } ?: false
        if (!activeSessionLeasesDrained) {
            // Detach a wedged session from future admissions. Its existing leases
            // retain the old core and MediaImage ownership until their Tasks finish.
            detectorSessions.retireActive()
        }
        // A previous detach failure must never be followed by a second bound
        // ImageAnalysis use case. Retry the retained binding before opening a window.
        val leftoverAnalysis = activeImageAnalysis
        if (leftoverAnalysis != null) {
            val leftoverProvider = activeCameraProvider
            val detached = withContext(NonCancellable + Dispatchers.Main) {
                runCameraCleanupStep("retry previous analyzer clear before new window") {
                    leftoverAnalysis?.clearAnalyzer()
                }
                // A successful unbind detaches the use case from CameraX even if
                // clearAnalyzer itself failed; do not keep a stale active binding.
                runCameraCleanupStep("retry previous analysis unbind before new window") {
                    leftoverProvider?.unbind(leftoverAnalysis)
                        ?: throw IllegalStateException("Previous camera provider reference is unavailable")
                }
            }
            if (!detached) {
                throw IllegalStateException(
                    "Previous CameraX analysis could not be detached; refusing to bind another window"
                )
            }
            if (activeImageAnalysis === leftoverAnalysis) activeImageAnalysis = null
            if (activeCameraProvider === leftoverProvider) activeCameraProvider = null
        }
        // CameraX provider initialization is independent of ML Kit's serialized
        // session reset. Start it now so both cold-start operations can progress
        // concurrently; the camera is still not bound until the reset completes.
        if (checkSelfPermission(android.Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            throw SecurityException("CAMERA permission not granted")
        }
        val providerRequestAtElapsedMs = SystemClock.elapsedRealtime()
        val future = ProcessCameraProvider.getInstance(this)
        val detectorResetStartedAtElapsedMs = SystemClock.elapsedRealtime()
        val sessionReset = submitDetectorSessionReset(createIfMissing = true)
            ?: throw IllegalStateException("No detector session capacity is available")
        sessionReset.let { task ->
            val resetCompleted = withTimeoutOrNull(CAMERA_TASK_DRAIN_TIMEOUT_MS) {
                suspendCancellableCoroutine<Unit> { continuation ->
                    task.addOnCompleteListener { completed ->
                        if (!continuation.isActive) return@addOnCompleteListener
                        if (completed.isSuccessful) continuation.resume(Unit)
                        else continuation.resumeWithException(
                            completed.exception ?: IllegalStateException("Unable to reset ML Kit camera session")
                        )
                    }
                }
                true
            } ?: false
            if (!resetCompleted) {
                // Retire this session. Its reset lease keeps the old core alive
                // until the Task is terminal; the next window may use a fresh core.
                detectorSessions.retireActive()
                throw IllegalStateException(
                    "ML Kit camera session reset did not complete within " +
                        "${CAMERA_TASK_DRAIN_TIMEOUT_MS}ms; refusing to start this window"
                )
            }
        }
        val detectorResetCompletedAtElapsedMs = SystemClock.elapsedRealtime()
        // A failed asynchronous orientation reset invalidates this window even
        // if enough valid frames were accumulated before the failure.
        val cameraWindowInvalidated = AtomicBoolean(false)
        val windowId = synchronized(cameraWindowStateLock) {
            resetOpenEyeConfirmationLocked()
            validFrameAnalyzedInWindow = false
            analyzedFrameCount = 0
            analyzeFrameEntryCountInWindow = 0
            triggeredDropCountInWindow = 0
            screenOffDropCountInWindow = 0
            targetForegroundDropCountInWindow = 0
            detectorUnavailableCountInWindow = 0
            orientationResetDropCountInWindow = 0
            detectorBusyDropCountInWindow = 0
            imageNullCountInWindow = 0
            mlKitSubmittedCountInWindow = 0
            maxInFlightDetectorTasksInWindow = inFlightDetectorTasks.get()
            totalRecoveryAttemptsInWindow = 0L
            recoveryFramesInWindow = 0
            totalMlKitNanosInWindow = 0L
            mlKitSuccessCountInWindow = 0
            mlKitFailureCountInWindow = 0
            mlKitCompleteCountInWindow = 0
            framesWithFaceInWindow = 0
            faceMissingFramesInWindow = 0
            consecutiveNoFaceFramesInWindow = 0
            lowLightEnhancementUsedInWindow = false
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
            unknownNoUniqueTargetFramesInWindow = 0
            unknownEyeProbabilityInvalidFramesInWindow = 0
            unknownOtherFramesInWindow = 0
            unknownDiagnosticSamplesInWindow = 0
            bothEyesOpenFramesInWindow = 0
            detectorFailureFramesInWindow = 0
            cameraInputDiagnosticFramesLoggedInWindow.set(0)
            cameraInputNullFrameLoggedInWindow.set(false)
            eyeDiagnosticSamplesInWindow = 0
            mlKitResultDiagnosticSamplesInWindow.set(0)
            lastLeftEyeProbabilityInWindow = null
            lastRightEyeProbabilityInWindow = null
            lastTargetEvidenceGenerationInWindow = null
            awakeEvidenceReliableFramesInWindow = 0
            awakeEvidenceUnknownFramesInWindow = 0
            awakeEvidenceOpenFramesInWindow = 0
            awakeEvidenceClosedFramesInWindow = 0
            sleepCandidateInWindow = false
            firstAwakeEvidenceFrameAtElapsedMs = 0L
            lastAwakeEvidenceFrameAtElapsedMs = 0L
            firstSuccessfulFrameArrivalElapsedMs = 0L
            firstAcceptedFaceResultElapsedMs = 0L
            firstMlKitResultCompletedAtElapsedMs = 0L
            lastSuccessfulFrameArrivalElapsedMs = 0L
            maxSuccessfulFrameGapMs = 0L
            cameraTaskDrainTimedOutInWindow = false
            ++cameraWindowId
            // The preceding session reset completed before this window was opened.
            cameraOrientationResetPending = false
            cameraWindowAcceptingFrames = true
            cameraWindowId
        }
        var analysis: ImageAnalysis? = null
        var provider: ProcessCameraProvider? = null
        var exposureController: CameraExposureController? = null
        var exposureSummary: String? = null
        var displayManager: android.hardware.display.DisplayManager? = null
        var displayRotationListener: android.hardware.display.DisplayManager.DisplayListener? = null
        var orientationEventListener: android.view.OrientationEventListener? = null
        var analysisDetached = false
        lateinit var orientationAdmission: OrientationFrameAdmission
        var orientationAdmissionInitialized = false
        SleepMateLog.record(
            this,
            "camera window #$windowId opening; mode=${if (experimentOnly) "experiment_until_released" else "formal_${CAMERA_WINDOW_MS}ms"}; selector=DEFAULT_FRONT_CAMERA; verboseCameraDiagnostics=${shouldCollectVerboseCameraDiagnostics()}"
        )
        try {
            SleepMateLog.record(this, "camera permission granted")
            if (shouldCollectVerboseCameraDiagnostics()) {
                SleepMateLog.addCameraVerbose(
                    this,
                    "ML Kit face detector config: shared MlKitFaceDetector; performance=FAST landmark=ALL classification=ALL contour=NONE " +
                        "input=CameraX MediaImage or bounded low-light NV21; rotation metadata; evidence-gated quarter-turn recovery"
                )
            }
            val providerWaitRemainingMs = (
                CAMERA_PROVIDER_TIMEOUT_MS -
                    (SystemClock.elapsedRealtime() - providerRequestAtElapsedMs)
                ).coerceAtLeast(0L)
            SleepMateLog.record(
                this,
                "waiting for ProcessCameraProvider; totalTimeout=${CAMERA_PROVIDER_TIMEOUT_MS}ms " +
                    "remainingMs=$providerWaitRemainingMs"
            )
            val resolvedProvider = if (future.isDone) {
                // The provider may have finished while the independent ML Kit reset
                // was running. Accept that completed result even if the reset itself
                // consumed the provider's original wait budget.
                future.get()
            } else {
                withTimeoutOrNull(providerWaitRemainingMs) {
                    suspendCancellableCoroutine<ProcessCameraProvider> { cont ->
                        // A timed-out provider future may finish much later. Drop the
                        // continuation reference on cancellation so its listener cannot
                        // retain this service/camera window until global CameraX init ends.
                        val continuationRef =
                            AtomicReference<kotlinx.coroutines.CancellableContinuation<ProcessCameraProvider>?>(cont)
                        cont.invokeOnCancellation { continuationRef.set(null) }
                        future.addListener({
                            val continuation = continuationRef.getAndSet(null)
                                ?: return@addListener
                            try {
                                continuation.resume(future.get())
                            } catch (e: Exception) {
                                continuation.resumeWithException(e)
                            }
                        // Provider initialization can outlive a timed-out/cancelled camera window.
                        // Do not schedule this tiny completion handoff on cameraExecutor: service
                        // teardown may shut that executor down while the provider future is pending.
                        }, java.util.concurrent.Executor { command -> command.run() })
                    }
                } ?: throw IllegalStateException("Camera provider initialization timed out")
            }
            provider = resolvedProvider
            val providerReadyAtElapsedMs = SystemClock.elapsedRealtime()
            val frontCameraAvailable = resolvedProvider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)
            SleepMateLog.record(this, "camera provider ready; frontCameraAvailable=$frontCameraAvailable")

            if (!frontCameraAvailable) throw IllegalStateException("Front camera is unavailable")
            // Each protection camera window is bound afresh. Read the current display
            // rotation at bind time so formal monitoring uses the same CameraX
            // target-rotation convention as the experiment page.
            @Suppress("DEPRECATION")
            val cameraTargetRotation = (getSystemService(WINDOW_SERVICE) as WindowManager)
                .defaultDisplay.rotation
            val imageAnalysisBuilder = ImageAnalysis.Builder()
                .setTargetRotation(cameraTargetRotation)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            // Share the UI-independent orientation gate with the experiment mirror.
            // Camera-window ownership and task draining remain service responsibilities.
            orientationAdmission = OrientationFrameAdmission(cameraTargetRotation)
            orientationAdmissionInitialized = true
            Camera2Interop.Extender(imageAnalysisBuilder).setSessionCaptureCallback(
                object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(
                        session: CameraCaptureSession,
                        request: CaptureRequest,
                        result: TotalCaptureResult
                    ) {
                        try {
                            exposureController?.onCaptureResult(result)
                        } catch (exposureError: Exception) {
                            try {
                                SleepMateLog.addCameraVerbose(
                                    this@ProtectionService,
                                    "exposure capture feedback failed; continuing camera detection: ${exposureError.javaClass.simpleName}: ${exposureError.message}"
                                )
                            } catch (_: Exception) {
                                // Exposure diagnostics must never interrupt camera capture.
                            }
                        }
                    }
                }
            )
            val imageAnalysis = imageAnalysisBuilder.build()
            analysis = imageAnalysis
            activeCameraProvider = resolvedProvider
            activeImageAnalysis = imageAnalysis

            // Display rotation alone may not change when the app/device locks
            // reverse-portrait orientation. CameraX recommends an orientation listener
            // in that case so ImageAnalysis receives the actual physical device heading.
            val rotationManager = getSystemService(Context.DISPLAY_SERVICE) as android.hardware.display.DisplayManager
            val rotationHandler = android.os.Handler(android.os.Looper.getMainLooper())
            // Once a physical sensor reading is available, it takes precedence over
            // a possibly locked display rotation for the remainder of this camera window.
            val physicalOrientationTargetRotation = java.util.concurrent.atomic.AtomicInteger(-1)
            // Preserve physical-orientation transitions even when queued callbacks
            // coalesce A→B→A before CameraX targetRotation is updated.
            val physicalOrientationEventGeneration = AtomicLong(0L)
            val appliedPhysicalOrientationEventGeneration = AtomicLong(0L)
            fun invalidateOrientationWindow(
                resetGeneration: Long,
                updatedRotation: Int,
                resetTicket: OrientationFrameAdmission.ResetTicket,
                retireDetectorSession: Boolean = false,
                claimCompletion: AtomicBoolean? = null
            ): Boolean {
                val invalidated = synchronized(cameraWindowStateLock) {
                    if (cameraWindowId == windowId &&
                        activeImageAnalysis === imageAnalysis &&
                        cameraOrientationGeneration.get() == resetGeneration &&
                        imageAnalysis.targetRotation == updatedRotation &&
                        cameraOrientationResetPending &&
                        orientationAdmission.isResetCurrent(resetTicket) &&
                        (claimCompletion == null || claimCompletion.compareAndSet(false, true))
                    ) {
                        // Validate the ticket and perform every destructive action
                        // under the same lock used by synchronous sensor requests.
                        // A newer A→B→A request therefore cannot be invalidated by
                        // this older reset's timeout or failure callback.
                        if (retireDetectorSession) detectorSessions.retireActive()
                        cameraOrientationResetPending = false
                        cameraWindowAcceptingFrames = false
                        cameraWindowInvalidated.set(true)
                        cameraWindowId++
                        validFrameAnalyzedInWindow = false
                        resetOpenEyeConfirmationLocked()
                        orientationAdmission.close()
                        true
                    } else false
                }
                if (invalidated) {
                    try {
                        SleepMateLog.record(
                            this@ProtectionService,
                            "camera window #$windowId invalidated because orientation reset did not complete"
                        )
                    } catch (_: Throwable) {
                        // Diagnostics must not interrupt camera analysis.
                    }
                }
                return invalidated
            }
            val applyTargetRotation: (Int, String) -> Unit = rotationUpdate@{ updatedRotation, source ->
                val requestedPhysicalGeneration = physicalOrientationEventGeneration.get()
                val physicalDirectionChanged = source == "physical device orientation" &&
                    requestedPhysicalGeneration != appliedPhysicalOrientationEventGeneration.get()
                val targetRotationChanged = imageAnalysis.targetRotation != updatedRotation
                if (activeImageAnalysis === imageAnalysis &&
                    cameraWindowId == windowId &&
                    (targetRotationChanged || physicalDirectionChanged)
                ) {
                    // Close frame admission before changing the coordinate space.
                    // The analyzer uses the same cameraExecutor, while the shared-core
                    // reset completes asynchronously on its detector/validation executors.
                    val resetState = synchronized(cameraWindowStateLock) {
                        if (cameraWindowId != windowId ||
                            activeImageAnalysis !== imageAnalysis ||
                            (source == "physical device orientation" &&
                                !FaceOrientationRecoveryPolicy.isCurrentPhysicalOrientationRequest(
                                    requestedRotation = updatedRotation,
                                    requestedGeneration = requestedPhysicalGeneration,
                                    currentRotation = physicalOrientationTargetRotation.get(),
                                    currentGeneration = physicalOrientationEventGeneration.get()
                                ))
                        ) {
                            // A newer sensor callback may arrive after this queued
                            // camera-thread update read its rotation. Do not let the
                            // stale update overwrite the synchronous admission request.
                            null
                        } else {
                            // Keep lock order consistent with frame admission:
                            // cameraWindowStateLock before the shared gate monitor.
                            orientationAdmission.requestRotation(updatedRotation)
                            val ticket = orientationAdmission.beginReset(updatedRotation)
                                ?: return@synchronized null
                            // Generation advance and admission closure are one atomic boundary.
                            cameraOrientationResetPending = true
                            // Capture one input snapshot after each completed orientation reset,
                            // rather than only the first frame of the whole camera window.
                            cameraInputDiagnosticFramesLoggedInWindow.set(0)
                            mlKitResultDiagnosticSamplesInWindow.set(0)
                            eyeDiagnosticSamplesInWindow = 0
                            consecutiveNoFaceFramesInWindow = 0
                            if (source == "physical device orientation") {
                                appliedPhysicalOrientationEventGeneration.set(requestedPhysicalGeneration)
                            }
                            ticket to cameraOrientationGeneration.incrementAndGet()
                        }
                    } ?: return@rotationUpdate
                    val resetTicket = resetState.first
                    val resetGeneration = resetState.second
                    imageAnalysis.targetRotation = updatedRotation
                    val orientationReset = try {
                        submitDetectorSessionReset(createIfMissing = true)
                    } catch (resetError: Throwable) {
                        if (resetError is Error) {
                            // The frame gate is already closed. Mark this window invalid
                            // before propagating a fatal failure; never reinterpret it as
                            // an ordinary unavailable-detector result.
                            synchronized(cameraWindowStateLock) {
                                if (cameraWindowId == windowId) {
                                    cameraWindowAcceptingFrames = false
                                    cameraWindowInvalidated.set(true)
                                    orientationAdmission.close()
                                }
                            }
                            throw resetError
                        }
                        try {
                            SleepMateLog.record(
                                this@ProtectionService,
                                "ML Kit orientation reset after $source rotation could not be submitted: " +
                                    "${resetError.javaClass.simpleName}: ${resetError.message ?: "no message"}"
                            )
                        } catch (_: Throwable) {
                            // Rotation diagnostics must not interrupt camera analysis.
                        }
                        null
                    }
                    if (orientationReset == null) {
                        // A live camera window without its shared detector is not a
                        // healthy session. Never reopen admission without a completed reset.
                        invalidateOrientationWindow(resetGeneration, updatedRotation, resetTicket)
                        try {
                            SleepMateLog.record(
                                this@ProtectionService,
                                "ML Kit orientation reset after $source rotation was not submitted: detector unavailable"
                            )
                        } catch (_: Throwable) {
                            // Diagnostics must not interrupt camera analysis.
                        }
                    } else {
                        val resetCompletionHandled = AtomicBoolean(false)
                        // A hung reset must not keep this window's frame gate closed forever.
                        // Retire only if this exact orientation generation is still current.
                        val resetTimeoutJob = scope.launch {
                            delay(CAMERA_TASK_DRAIN_TIMEOUT_MS)
                            // Keep the generation check, timeout claim, and session retirement
                            // inside the same window-state critical section. Otherwise a newer
                            // physical rotation can submit its reset between the check and
                            // retireActive(), allowing this stale timeout to retire the new session.
                            val retiredCurrentSession = invalidateOrientationWindow(
                                resetGeneration,
                                updatedRotation,
                                resetTicket,
                                retireDetectorSession = true,
                                claimCompletion = resetCompletionHandled
                            )
                            if (retiredCurrentSession) {
                                try {
                                    SleepMateLog.record(
                                        this@ProtectionService,
                                        "ML Kit orientation reset timed out after $CAMERA_TASK_DRAIN_TIMEOUT_MS ms; detector session retired"
                                    )
                                } catch (_: Throwable) {
                                    // Timeout recovery must not depend on diagnostics.
                                }
                            }
                        }
                        orientationReset.addOnCompleteListener(java.util.concurrent.Executor { command -> command.run() }) { completed ->
                            // The timeout is only a fallback for a genuinely unfinished reset.
                            // Do not keep a delayed coroutine alive after the Task has terminated.
                            resetTimeoutJob.cancel()
                            try {
                                cameraExecutor.execute {
                                    if (!resetCompletionHandled.compareAndSet(false, true)) return@execute
                                    if (completed.isSuccessful) {
                                        val reopened = synchronized(cameraWindowStateLock) {
                                            // The reset ticket is valid only for its originating
                                            // window and orientation generation.
                                            if (cameraWindowId == windowId &&
                                                activeImageAnalysis === imageAnalysis &&
                                                cameraOrientationGeneration.get() == resetGeneration &&
                                                imageAnalysis.targetRotation == updatedRotation &&
                                                cameraOrientationResetPending
                                            ) {
                                                val gateResult = orientationAdmission.completeReset(resetTicket, true)
                                                if (gateResult == OrientationFrameAdmission.ResetResult.REOPENED) {
                                                    cameraOrientationResetPending = false
                                                    true
                                                } else false
                                            } else false
                                        }
                                        if (reopened) {
                                            try {
                                                SleepMateLog.record(
                                                    this@ProtectionService,
                                                    "camera $source rotation reset reached REOPENED; frame admission resumed for window #$windowId"
                                                )
                                            } catch (_: Throwable) {
                                                // Diagnostics must not interrupt camera analysis.
                                            }
                                        }
                                    } else {
                                        val error = completed.exception
                                            ?: IllegalStateException("ML Kit orientation reset failed")
                                        invalidateOrientationWindow(resetGeneration, updatedRotation, resetTicket)
                                        try {
                                            SleepMateLog.record(
                                                this@ProtectionService,
                                                "ML Kit orientation reset after $source rotation failed: " +
                                                    "${error.javaClass.simpleName}: ${error.message ?: "no message"}"
                                            )
                                        } catch (_: Throwable) {
                                            // Rotation diagnostics must not interrupt camera analysis.
                                        }
                                    }
                                }
                            } catch (_: java.util.concurrent.RejectedExecutionException) {
                                // The camera window is already shutting down; its finalizer closes admission.
                            }
                        }
                    }
                    SleepMateLog.record(
                        this@ProtectionService,
                        "camera $source rotation updated during window #$windowId: $updatedRotation; " +
                            "frame admission paused until ML Kit orientation/target-evidence reset completes"
                    )
                }
            }
            val rotationListener = object : android.hardware.display.DisplayManager.DisplayListener {
                override fun onDisplayAdded(displayId: Int) = Unit
                override fun onDisplayRemoved(displayId: Int) = Unit
                override fun onDisplayChanged(displayId: Int) {
                    if (displayId != android.view.Display.DEFAULT_DISPLAY) return
                    rotationHandler.post {
                        try {
                            cameraExecutor.execute {
                                val display = rotationManager.getDisplay(displayId) ?: return@execute
                                val physicalRotation = physicalOrientationTargetRotation.get()
                                if (physicalRotation >= 0) {
                                    applyTargetRotation(physicalRotation, "physical device orientation")
                                } else {
                                    applyTargetRotation(display.rotation, "display")
                                }
                            }
                        } catch (rejected: java.util.concurrent.RejectedExecutionException) {
                            try {
                                SleepMateLog.record(
                                    this@ProtectionService,
                                    "display rotation update skipped because camera executor is shutting down for window #$windowId"
                                )
                            } catch (_: Throwable) {
                                // Diagnostics must not interrupt camera cleanup.
                            }
                        }
                    }
                }
            }
            try {
                rotationManager.registerDisplayListener(rotationListener, rotationHandler)
                displayManager = rotationManager
                displayRotationListener = rotationListener
            } catch (rotationError: Exception) {
                SleepMateLog.record(
                    this,
                    "display rotation listener registration failed; keep bind-time targetRotation: ${rotationError.javaClass.simpleName}: ${rotationError.message}"
                )
            }

            val orientationListener = object : android.view.OrientationEventListener(this) {
                override fun onOrientationChanged(orientation: Int) {
                    val currentPhysicalRotation = physicalOrientationTargetRotation.get()
                        .takeIf { it >= 0 } ?: imageAnalysis.targetRotation
                    val updatedRotation = FaceOrientationRecoveryPolicy
                        .cameraTargetRotationForDeviceOrientation(orientation, currentPhysicalRotation) ?: return
                    val previousRequestedRotation = physicalOrientationTargetRotation.getAndSet(updatedRotation)
                    val changedFromKnownDirection = if (previousRequestedRotation >= 0) {
                        previousRequestedRotation != updatedRotation
                    } else {
                        // The first sensor sample establishes the physical baseline;
                        // only count it as a transition when it differs from bind-time
                        // CameraX orientation.
                        imageAnalysis.targetRotation != updatedRotation
                    }
                    if (changedFromKnownDirection) {
                        physicalOrientationEventGeneration.incrementAndGet()
                        // Close admission synchronously: queued A→B→A updates must not
                        // leave a frame window open in an obsolete coordinate space.
                        synchronized(cameraWindowStateLock) {
                            if (cameraWindowId == windowId && activeImageAnalysis === imageAnalysis) {
                                orientationAdmission.requestRotation(updatedRotation)
                            }
                        }
                    }
                    rotationHandler.post {
                        try {
                            cameraExecutor.execute {
                                // Coalesce queued sensor events: apply the newest requested
                                // orientation, not a stale value captured by an older callback.
                                val latestRotation = physicalOrientationTargetRotation.get()
                                if (latestRotation >= 0) {
                                    applyTargetRotation(latestRotation, "physical device orientation")
                                }
                            }
                        } catch (rejected: java.util.concurrent.RejectedExecutionException) {
                            try {
                                SleepMateLog.record(
                                    this@ProtectionService,
                                    "physical orientation update skipped because camera executor is shutting down for window #$windowId"
                                )
                            } catch (_: Throwable) {
                                // Diagnostics must not interrupt camera cleanup.
                            }
                        }
                    }
                }
            }
            try {
                if (orientationListener.canDetectOrientation()) {
                    orientationListener.enable()
                    orientationEventListener = orientationListener
                    SleepMateLog.record(this, "physical device orientation listener enabled for camera window #$windowId")
                } else {
                    SleepMateLog.record(this, "physical device orientation listener unavailable; display rotation listener remains active")
                }
            } catch (orientationError: Exception) {
                SleepMateLog.record(
                    this,
                    "physical device orientation listener registration failed: ${orientationError.javaClass.simpleName}: ${orientationError.message}"
                )
            }

            imageAnalysis.setAnalyzer(cameraExecutor) { proxy ->
                analyzeFrame(proxy, windowId, orientationAdmission, experimentOnly)
            }
            // Provider initialization may finish at the same time that the
            // screen/foreground state invalidates this window. Re-check both
            // coroutine cancellation and the window token immediately before
            // the main-thread bind so an obsolete window cannot acquire CameraX.
            currentCoroutineContext().ensureActive()
            val windowStillEligible = synchronized(cameraWindowStateLock) {
                windowId == cameraWindowId &&
                    cameraWindowAcceptingFrames &&
                    screenInteractive &&
                    (experimentOnly || targetAppForeground) &&
                    (!experimentOnly || isExperimentCameraOwnerActive(cameraLifecycleOwner)) &&
                    !isKeyguardLockedSafely() &&
                    !triggered.get()
            }
            if (!windowStillEligible) {
                throw CancellationException("Camera window was invalidated before CameraX bind")
            }
            SleepMateLog.record(this, "binding front camera to selected lifecycle owner")
            val bindStartedAtElapsedMs = SystemClock.elapsedRealtime()
            val boundCamera = withContext(Dispatchers.Main) {
                resolvedProvider.bindToLifecycle(
                    cameraLifecycleOwner,
                    CameraSelector.DEFAULT_FRONT_CAMERA,
                    imageAnalysis
                )
            }
            val bindCompletedAtElapsedMs = SystemClock.elapsedRealtime()
            SleepMateLog.record(
                this,
                "camera startup timing: detectorResetMs=${detectorResetCompletedAtElapsedMs - detectorResetStartedAtElapsedMs} " +
                    "providerRequestToReadyMs=${providerReadyAtElapsedMs - providerRequestAtElapsedMs} " +
                    "providerReadyToBindStartMs=${bindStartedAtElapsedMs - providerReadyAtElapsedMs} " +
                    "bindMs=${bindCompletedAtElapsedMs - bindStartedAtElapsedMs} " +
                    "requestToBindMs=${bindCompletedAtElapsedMs - providerRequestAtElapsedMs} " +
                    "stillnessToProviderRequestMs=${if (stillSince > 0L) providerRequestAtElapsedMs - stillSince else -1L}"
            )
            exposureController = try {
                CameraExposureController(boundCamera) { message ->
                    if (shouldCollectVerboseCameraDiagnostics()) {
                        SleepMateLog.addCameraVerbose(this@ProtectionService, message)
                    }
                }
            } catch (exposureError: Exception) {
                try {
                    SleepMateLog.add(
                        this@ProtectionService,
                        "曝光辅助初始化失败；降级使用 CameraX 默认自动曝光；正式 ML Kit 检测继续：${exposureError.javaClass.simpleName}: ${exposureError.message}"
                    )
                } catch (_: Exception) {
                    // Exposure diagnostics must not block formal face detection.
                }
                null
            }
            activeExposureController = exposureController
            if (experimentOnly) experimentCameraStatus.value = "摄像头已启动，等待首帧识别"
            SleepMateLog.record(this, if (experimentOnly) {
                "experiment camera bound; shared ML Kit recognition active; formal evidence and protection actions disabled"
            } else {
                "front camera bound; exposure capability detection started; analysis started; 10-second maximum timer begins"
            })

            val windowStartedAtElapsedMs = SystemClock.elapsedRealtime()
            while (
                (experimentOnly || SystemClock.elapsedRealtime() - windowStartedAtElapsedMs < CAMERA_WINDOW_MS) &&
                !awakeConfirmedInWindow &&
                !sleepCandidateInWindow &&
                !triggered.get() &&
                !cameraWindowInvalidated.get() &&
                (!experimentOnly || isExperimentCameraOwnerActive(cameraLifecycleOwner))
            ) {
                delay(50L)
            }
            // The timestamp and admission cutoff share the same lock. A frame
            // admitted before this point belongs to the window; a later callback
            // is rejected and cannot extend the observation past its deadline.
            val windowEndedAtElapsedMs = synchronized(cameraWindowStateLock) {
                if (cameraWindowId == windowId) cameraWindowAcceptingFrames = false
                SystemClock.elapsedRealtime()
            }
            val endedEarlyForAwake = awakeConfirmedInWindow
            val endedEarlyForSleepCandidate = sleepCandidateInWindow
            SleepMateLog.record(
                this,
                "camera analysis ended; reason=${when {
                    experimentOnly -> "experiment_session_ended"
                    endedEarlyForAwake -> "awake_confirmed"
                    endedEarlyForSleepCandidate -> "reliable_bilateral_closed_eye_evidence"
                    else -> "10_second_timeout_or_protection"
                }} " +
                    "elapsedMs=${windowEndedAtElapsedMs - windowStartedAtElapsedMs}; detaching analysis"
            )
            // Stop new frames first, then wait boundedly for leases on the active
            // detector session. Retired sessions may still finish independently;
            // their Tasks cannot contribute results to this window.
            withContext(NonCancellable + Dispatchers.Main) {
                val closingExposureController = exposureController
                runCameraCleanupStep("capture window exposure summary") {
                    exposureSummary = closingExposureController?.summary()
                }
                runCameraCleanupStep("close window exposure controller") {
                    closingExposureController?.close()
                }
                if (activeExposureController === closingExposureController) activeExposureController = null
                // Capture callbacks close over this local variable. Release the closed
                // controller even if CameraX later rejects use-case unbinding.
                exposureController = null
                analysisDetached = analysis?.let { useCase ->
                    runCameraCleanupStep("clear window analyzer") {
                        useCase.clearAnalyzer()
                    }
                    val analysisUnbound = runCameraCleanupStep("unbind window use cases") {
                        provider?.let { cameraProvider ->
                            cameraProvider.unbind(useCase)
                        } ?: throw IllegalStateException("Window camera provider reference is unavailable")
                    }
                    // Unbind is the decisive CameraX detachment boundary. A
                    // clearAnalyzer failure is logged, but cannot keep an already-
                    // unbound use case marked as active or block executor shutdown.
                    if (analysisUnbound) {
                        if (activeImageAnalysis === useCase) activeImageAnalysis = null
                        if (activeCameraProvider === provider) activeCameraProvider = null
                    }
                    analysisUnbound
                } ?: true
            }
            // Both detach operations are attempted independently. A failed
            // unbind is retried in finally and cannot skip the in-flight task drain.
            val activeSessionLeasesDrained = withTimeoutOrNull(CAMERA_TASK_DRAIN_TIMEOUT_MS) {
                while (detectorSessions.activeLeaseCount() != 0) delay(25L)
                true
            } ?: false
            if (!activeSessionLeasesDrained) {
                cameraTaskDrainTimedOutInWindow = true
                detectorSessions.retireActive()
            }
            synchronized(cameraWindowStateLock) {
                if (cameraWindowId == windowId) {
                    cameraWindowAcceptingFrames = false
                    cameraWindowId++
                }
            }
            orientationAdmission.close()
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
            val windowValid = !cameraWindowInvalidated.get() &&
                validFrameAnalyzedInWindow &&
                analyzedFrameCount >= MIN_VALID_ANALYZED_FRAMES &&
                coverageMs >= MIN_VALID_ANALYSIS_COVERAGE_MS &&
                maximumWindowGapMs <= MAX_VALID_ANALYSIS_FRAME_GAP_MS &&
                !cameraTaskDrainTimedOutInWindow
            if (experimentOnly) {
                SleepMateLog.record(
                    this,
                    "experiment camera session #$windowId ended; elapsedMs=${windowEndedAtElapsedMs - windowStartedAtElapsedMs}; " +
                        "recognition snapshots are read-only and excluded from formal evidence"
                )
            } else if (shouldCollectVerboseCameraDiagnostics()) {
                SleepMateLog.record(
                    this,
                    "camera window #$windowId summary: valid=$windowValid verboseCameraDiagnostics=${shouldCollectVerboseCameraDiagnostics()} frames=$analyzedFrameCount " +
                        "analyzeEntries=$analyzeFrameEntryCountInWindow " +
                        "drops(staleCallbacksTotal=${staleAnalyzerCallbackCount.get()},triggered=$triggeredDropCountInWindow,screenOff=$screenOffDropCountInWindow,targetBackground=$targetForegroundDropCountInWindow) " +
                        "detectorUnavailable=$detectorUnavailableCountInWindow imageNull=$imageNullCountInWindow " +
                        "admissionDrops(orientationReset=$orientationResetDropCountInWindow,detectorBusy=$detectorBusyDropCountInWindow) " +
                        "mlKit(submitted=$mlKitSubmittedCountInWindow,success=$mlKitSuccessCountInWindow,failed=$mlKitFailureCountInWindow,complete=$mlKitCompleteCountInWindow) " +
                        "performance(maxInFlight=$maxInFlightDetectorTasksInWindow,recoveryFrames=$recoveryFramesInWindow,totalRecoveryAttempts=$totalRecoveryAttemptsInWindow,avgMlKitMs=${if (mlKitSuccessCountInWindow > 0) totalMlKitNanosInWindow / mlKitSuccessCountInWindow / 1_000_000.0 else 0.0}) " +
                        "framesWithFace=$framesWithFaceInWindow " +
                        "coverageMs=$coverageMs maxGapMs=$maximumWindowGapMs drainTimeout=$cameraTaskDrainTimedOutInWindow " +
                        "faceMissing=$faceMissingFramesInWindow validationRejected=$validationRejectedFramesInWindow " +
                        "faceCandidates=$faceCandidatesInWindow reject(invalidFrameDimensions=$rejectedInvalidFrameDimensionsInWindow,invalidFaceBounds=$rejectedInvalidFaceBoundsInWindow,boundsOutside=$rejectedFaceBoundsOutsideImageInWindow,boundsExceed=$rejectedFaceBoundsExceedImageInWindow,tooSmall=$rejectedFaceTooSmallInWindow) " +
                        "openFrames=$bothEyesOpenFramesInWindow closedEyeFrames=$awakeEvidenceClosedFramesInWindow validEyeFrames=$reliableEyeFramesInWindow unknownEyeFrames=$unknownEyeFramesInWindow " +
                        "recognitionQuality(faceFramePct=${if (analyzedFrameCount > 0) String.format(java.util.Locale.US, "%.1f", framesWithFaceInWindow.toFloat() / analyzedFrameCount * 100f) else "0.0"}," +
                        "validBilateralEyePct=${if (analyzedFrameCount > 0) String.format(java.util.Locale.US, "%.1f", reliableEyeFramesInWindow.toFloat() / analyzedFrameCount * 100f) else "0.0"}) " +
                        "unknownCause(noFace=$unknownNoFaceFramesInWindow,faceRejected=$unknownFaceRejectedFramesInWindow,noUniqueTarget=$unknownNoUniqueTargetFramesInWindow,eyeProbabilityInvalid=$unknownEyeProbabilityInvalidFramesInWindow,other=$unknownOtherFramesInWindow) " +
                        "awakeRatio=${if (reliableEyeFramesInWindow > 0) String.format(java.util.Locale.US, "%.1f", bothEyesOpenFramesInWindow.toFloat() / reliableEyeFramesInWindow * 100f) else "0.0"}% " +
                        "unknownRatio=${if (reliableEyeFramesInWindow + unknownEyeFramesInWindow > 0) String.format(java.util.Locale.US, "%.1f", unknownEyeFramesInWindow.toFloat() / (reliableEyeFramesInWindow + unknownEyeFramesInWindow) * 100f) else "100.0"}% " +
                        "lastLeft=$lastLeftEyeProbabilityInWindow lastRight=$lastRightEyeProbabilityInWindow " +
                        "awakeAtWindowEnd=$awakeConfirmedInWindow thresholds=${SharedMlKitDetectionCore.LEFT_EYE_OPEN_THRESHOLD}/${SharedMlKitDetectionCore.RIGHT_EYE_OPEN_THRESHOLD}"
                )
            } else {
                SleepMateLog.record(
                    this,
                    "camera window #$windowId: valid=$windowValid frames=$analyzedFrameCount " +
                        "faceFrames=$framesWithFaceInWindow validEyeFrames=$reliableEyeFramesInWindow " +
                        "unknownFrames=$unknownEyeFramesInWindow awakeConfirmed=$awakeConfirmedInWindow sleepCandidate=$sleepCandidateInWindow " +
                        "firstMlKitResultMs=${if (firstMlKitResultCompletedAtElapsedMs > 0L) firstMlKitResultCompletedAtElapsedMs - windowStartedAtElapsedMs else -1L} " +
                        "firstAcceptedFaceMs=${if (firstAcceptedFaceResultElapsedMs > 0L) firstAcceptedFaceResultElapsedMs - windowStartedAtElapsedMs else -1L} " +
                        "coverageMs=$coverageMs maxGapMs=$maximumWindowGapMs"
                )
            }
            if (shouldCollectVerboseCameraDiagnostics()) {
                SleepMateLog.addCameraVerbose(this, "camera exposure window summary: ${exposureSummary ?: "unavailable"}")
            }
            CameraWindowResult(
                analysisWindowValid = windowValid,
                awakeConfirmed = awakeConfirmedInWindow,
                sleepCandidate = sleepCandidateInWindow
            )
        } catch (e: Exception) {
            SleepMateLog.record(this, "camera window #$windowId failed: ${e.javaClass.simpleName}: ${e.message ?: "no message"}")
            throw e
        } finally {
            // Close frame admission and invalidate the window before unregistering.
            // Any already-posted rotation callback will then fail its window-token check.
            synchronized(cameraWindowStateLock) {
                if (cameraWindowId == windowId) {
                    cameraWindowAcceptingFrames = false
                    cameraWindowId++
                }
            }
            // Close the per-window orientation gate on every exit path, including
            // exceptions and cancellation before normal cleanup. Late ML Kit reset
            // completions must never reopen a torn-down camera window.
            if (orientationAdmissionInitialized) orientationAdmission.close()

            // Disable physical-orientation callbacks before detaching the analyzer so
            // no late sensor event can retarget a later camera window.
            orientationEventListener?.let { listener ->
                runCameraCleanupStep("disable physical device orientation listener") {
                    listener.disable()
                }
            }
            orientationEventListener = null

            // Unregister before camera teardown; no stale callback may retarget a later window.
            val rotationManager = displayManager
            val rotationListener = displayRotationListener
            if (rotationManager != null && rotationListener != null) {
                runCameraCleanupStep("unregister display rotation listener") {
                    rotationManager.unregisterDisplayListener(rotationListener)
                }
            }
            displayRotationListener = null
            displayManager = null

            withContext(NonCancellable + Dispatchers.Main) {
                val closingExposureController = exposureController
                if (exposureSummary == null) {
                    runCameraCleanupStep("capture window exposure summary in finally") {
                        exposureSummary = closingExposureController?.summary()
                    }
                }
                runCameraCleanupStep("close window exposure controller in finally") {
                    closingExposureController?.close()
                }
                if (activeExposureController === closingExposureController) activeExposureController = null
                // A failed unbind may retain the use case and its capture callback.
                // Do not let that callback retain the already-closed controller.
                exposureController = null
                if (!analysisDetached) {
                    analysis?.let { useCase ->
                        runCameraCleanupStep("clear window analyzer in finally") { useCase.clearAnalyzer() }
                        val analysisUnbound = runCameraCleanupStep("unbind window analysis in finally") {
                            provider?.unbind(useCase)
                                ?: throw IllegalStateException("Window camera provider reference is unavailable")
                        }
                        if (analysisUnbound) {
                            if (activeImageAnalysis === useCase) activeImageAnalysis = null
                            if (activeCameraProvider === provider) activeCameraProvider = null
                        }
                    }
                }
            }
            withContext(NonCancellable) {
                val activeSessionLeasesDrained = withTimeoutOrNull(CAMERA_TASK_DRAIN_TIMEOUT_MS) {
                    while (detectorSessions.activeLeaseCount() != 0) delay(25L)
                    true
                } ?: false
                if (!activeSessionLeasesDrained) detectorSessions.retireActive()
            }
        }
    }

    // CameraX cleanup steps are independent: one failing operation must not
    // prevent unbinding, draining in-flight detector tasks, or closing the detector.
    private fun runCameraCleanupStep(label: String, action: () -> Unit): Boolean {
        return try {
            action()
            true
        } catch (error: Exception) {
            try {
                Log.w(TAG, "Camera cleanup step failed: $label: ${error.javaClass.simpleName}: ${error.message}", error)
            } catch (_: Exception) {
                // Diagnostics must never interrupt the remaining cleanup steps.
            }
            false
        }
    }

    // A detector task outlives the coroutine that opened the camera window. Keep
    // the detector and its executor alive until every submitted ML Kit Task completes.
    private fun beginDetectorTask(): DetectorSessionPool.Lease<SharedMlKitDetectionCore>? =
        synchronized(detectorLock) {
            if (detectorClosing.get()) return@synchronized null
            val lease = detectorSessions.acquireOrCreate {
                SharedMlKitDetectionCore(applicationContext)
            } ?: return@synchronized null
            val inFlight = inFlightDetectorTasks.incrementAndGet()
            if (inFlight > maxInFlightDetectorTasksInWindow) maxInFlightDetectorTasksInWindow = inFlight
            lease
        }

    /**
     * Reset is itself a session-owned operation. Its lease is released only when
     * the underlying reset Task completes, including after the caller times out.
     */
    private fun submitDetectorSessionReset(
        createIfMissing: Boolean
    ): com.google.android.gms.tasks.Task<Void>? = synchronized(detectorLock) {
        if (detectorClosing.get()) return@synchronized null
        val lease = if (createIfMissing) {
            detectorSessions.acquireOrCreate { SharedMlKitDetectionCore(applicationContext) }
        } else {
            detectorSessions.acquireActive()
        } ?: return@synchronized null
        val task = try {
            lease.resource.resetSessionAsync()
        } catch (error: Throwable) {
            lease.close()
            throw error
        }
        try {
            task.addOnCompleteListener(java.util.concurrent.Executor { command -> command.run() }) {
                lease.close()
            }
        } catch (registrationError: Throwable) {
            // Retry with the Task API's default completion executor. The first
            // registration normally uses an inline executor, but an exceptional
            // registration failure should not permanently pin a completed reset
            // lease when the platform can still accept a main-thread callback.
            var fatalRegistrationError = registrationError as? Error
            try {
                task.addOnCompleteListener { lease.close() }
            } catch (fallbackError: Throwable) {
                if (fatalRegistrationError == null) {
                    fatalRegistrationError = fallbackError as? Error
                }
                // Never release a lease while the reset may still be running.
                // If both registrations fail, retain it as a bounded safety barrier.
                if (task.isComplete) lease.close()
            }
            // Cleanup remains scheduled where possible, but fatal VM/runtime
            // failures must still reach the service's fatal-error path.
            fatalRegistrationError?.let { throw it }
        }
        task
    }

    // Reject obvious false-positive boxes without requiring a fixed screen position,
    // frontal pose, or a particular face size. A profile may expose only one eye;
    // at least one eye landmark plus a nose or mouth landmark is therefore enough.
    private fun finishDetectorTask(lease: DetectorSessionPool.Lease<SharedMlKitDetectionCore>?) {
        // Every admitted frame reserves once and releases through its once-guarded
        // terminal path; the pre-submission failure path can release only once as well.
        inFlightDetectorTasks.decrementAndGet()
        try {
            lease?.close()
        } finally {
            // A fatal detector-close error must not skip the independent camera
            // executor shutdown gate after the final in-flight task is released.
            closeDetectorIfIdle()
        }
    }

    private fun closeDetectorIfIdle() {
        synchronized(detectorLock) {
            if (!detectorClosing.get()) return
            // Success/failure callbacks for admitted frames still use cameraExecutor.
            // Keep it alive until every detector task has completed and its serialized
            // cleanup callback has run; shutting it down earlier can reject those
            // callbacks even though a direct-executor fallback exists for cleanup.
            if (inFlightDetectorTasks.get() != 0) return

            // closeAll retires idle sessions immediately and lets outstanding
            // leases close their own cores when their Tasks reach terminal state.
            // A fatal close error must not skip the independent executor shutdown.
            var fatalCleanupError: Throwable? = null
            try {
                detectorSessions.closeAll()
            } catch (error: Throwable) {
                fatalCleanupError = error
            }
            // shutdown() drains callbacks already queued before detachment, but
            // must not reject callbacks CameraX may still enqueue while an active
            // use case is failing to detach from the destroyed lifecycle.
            try {
                val executorCanStop = shouldShutdownCameraExecutor(
                    detectorClosing = detectorClosing.get(),
                    inFlightDetectorTasks = inFlightDetectorTasks.get(),
                    cameraAnalysisDetached = activeImageAnalysis == null
                )
                if (executorCanStop && !cameraExecutorShutdown.get()) {
                    val executorStopped = runCameraCleanupStep("shutdown camera executor") {
                        cameraExecutor.shutdown()
                    }
                    if (executorStopped) cameraExecutorShutdown.set(true)
                }
            } catch (error: Throwable) {
                val previous = fatalCleanupError
                if (previous == null) fatalCleanupError = error
                else if (previous !== error) previous.addSuppressed(error)
            }
            fatalCleanupError?.let { throw it }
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
            "rotation=$rotation timestampNs=${proxy.imageInfo.timestamp} cropRect=${proxy.cropRect.toShortString()} " +
            "format=${proxy.format} planes=${planes.size} planeLayout=$planeLayout yLuma={$lumaSummary}"
    }

    @androidx.annotation.OptIn(markerClass = [androidx.camera.core.ExperimentalGetImage::class])
    private fun captureExperimentFrameBitmap(proxy: ImageProxy, experimentOnly: Boolean): Bitmap? {
        // Formal protection must never pay for or publish experiment preview frames.
        // Also reject late experiment callbacks after formal protection takes over.
        if (!experimentOnly || running.value || !experimentObserverAttached) return null
        val now = SystemClock.elapsedRealtime()
        if (now - lastExperimentBitmapCaptureAtElapsedMs < 200L) return null
        lastExperimentBitmapCaptureAtElapsedMs = now

        var source: Bitmap? = null
        var oriented: Bitmap? = null
        var result: Bitmap? = null
        try {
            val inputBitmap = proxy.toBitmap()
            source = inputBitmap
            val rotation = normalizeCameraRotationDegrees(proxy.imageInfo.rotationDegrees)
            val orientedBitmap = if (rotation == 0) {
                inputBitmap
            } else {
                Bitmap.createBitmap(
                    inputBitmap,
                    0,
                    0,
                    inputBitmap.width,
                    inputBitmap.height,
                    Matrix().apply { postRotate(rotation.toFloat()) },
                    true
                )
            }
            oriented = orientedBitmap
            val scale = minOf(1f, 640f / maxOf(orientedBitmap.width, orientedBitmap.height).toFloat())
            val scaledWidth = (orientedBitmap.width * scale).toInt().coerceAtLeast(1)
            val scaledHeight = (orientedBitmap.height * scale).toInt().coerceAtLeast(1)
            val displayBitmap = if (scaledWidth == orientedBitmap.width && scaledHeight == orientedBitmap.height) {
                orientedBitmap
            } else {
                Bitmap.createScaledBitmap(orientedBitmap, scaledWidth, scaledHeight, true)
            }
            result = displayBitmap
            return displayBitmap
        } catch (_: Exception) {
            return null
        } catch (_: OutOfMemoryError) {
            return null
        } finally {
            if (source != null && source !== result) {
                try { source.recycle() } catch (_: Throwable) { }
            }
            if (oriented != null && oriented !== source && oriented !== result) {
                try { oriented.recycle() } catch (_: Throwable) { }
            }
        }
    }

    @androidx.annotation.OptIn(markerClass = [androidx.camera.core.ExperimentalGetImage::class])
    private fun analyzeFrame(
        proxy: ImageProxy,
        windowId: Long,
        orientationAdmission: OrientationFrameAdmission,
        experimentOnly: Boolean
    ) {
        // Analyzer callbacks and display-rotation boundaries share cameraExecutor.
        // Capture the epoch before submission; late Task callbacks from an older
        // epoch are ignored while their resources are still released normally.
        val frameOrientationGeneration = cameraOrientationGeneration.get()
        // A keyguard transition can occur between foreground polling ticks while
        // the display remains interactive. Recheck at frame admission so a stale
        // foreground snapshot cannot feed ML Kit from the lock screen.
        val keyguardLocked = isKeyguardLockedSafely()
        // Screen broadcasts update the cached state, but can arrive after a queued
        // analyzer callback. Confirm the system's live interactive state as well.
        val deviceInteractive = try {
            (getSystemService(Context.POWER_SERVICE) as? PowerManager)?.isInteractive ?: false
        } catch (_: Exception) {
            false
        }
        // Allocate the once-guards before reserving an in-flight detector task.
        // If allocation fails, no task reference has been registered yet.
        val proxyClosed: AtomicBoolean
        val detectorTaskFinished: AtomicBoolean
        val frameResultHandled: AtomicBoolean
        try {
            proxyClosed = AtomicBoolean(false)
            detectorTaskFinished = AtomicBoolean(false)
            frameResultHandled = AtomicBoolean(false)
        } catch (error: OutOfMemoryError) {
            try {
                synchronized(cameraWindowStateLock) {
                    if (windowId == cameraWindowId) {
                        mlKitFailureCountInWindow++
                        detectorFailureFramesInWindow++
                        consecutiveNoFaceFramesInWindow = 0
                        resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                    }
                }
            } catch (_: Throwable) {
                // Preserve proxy cleanup even if failure accounting is unavailable.
            }
            try {
                proxy.close()
            } catch (_: Throwable) {
                // Best-effort release when even the once-guards cannot be allocated.
            }
            Log.e(TAG, "Unable to allocate camera-frame lifecycle guards", error)
            return
        }

        // Admission and window invalidation share one lock. A callback must
        // either reserve its in-flight detector reference while its window is
        // current, or be rejected as stale. This closes the check-then-submit
        // gap where an old analyzer callback could submit after session reset.
        var admittedDetectorLease: DetectorSessionPool.Lease<SharedMlKitDetectionCore>? = null
        val admission = try {
            synchronized(cameraWindowStateLock) {
                if (windowId != cameraWindowId) {
                    // A stale callback belongs to neither the old completed summary nor
                    // the new active window. Track it globally without touching window counters.
                    CameraFrameAdmission(
                        dropReason = "stale_window",
                        detector = null,
                        frameEntryCount = 0,
                        staleCallbackCount = staleAnalyzerCallbackCount.incrementAndGet(),
                        activeWindowId = cameraWindowId
                    )
                } else if (!cameraWindowAcceptingFrames) {
                    CameraFrameAdmission(
                        dropReason = "window_closed",
                        detector = null,
                        frameEntryCount = 0
                    )
                } else {
                    analyzeFrameEntryCountInWindow++
                    val frameEntryCount = analyzeFrameEntryCountInWindow
                    val orientationAdmissionGeneration =
                        orientationAdmission.tryBeginFrame(activeImageAnalysis?.targetRotation ?: -1)
                    val dropReason = when {
                        orientationAdmissionGeneration == null -> "orientation_reset"
                        cameraOrientationResetPending -> "orientation_reset"
                        triggered.get() -> "protection_triggered"
                        !screenInteractive || !deviceInteractive -> "screen_off"
                        (!experimentOnly && !shouldAdmitForegroundCameraFrame(
                            screenInteractive = screenInteractive,
                            deviceInteractive = deviceInteractive,
                            targetAppForeground = targetAppForeground,
                            keyguardLocked = keyguardLocked
                        )) || (experimentOnly && keyguardLocked) -> "target_not_foreground"
                        // Match the experiment mirror's single-flight sampling:
                        // do not queue stale camera frames behind an unfinished inference.
                        detectorSessions.activeLeaseCount() > 0 -> "detector_busy"
                        else -> null
                    }
                    if (dropReason != null) {
                        when (dropReason) {
                            "orientation_reset" -> orientationResetDropCountInWindow++
                            "detector_busy" -> detectorBusyDropCountInWindow++
                            "protection_triggered" -> triggeredDropCountInWindow++
                            "screen_off" -> screenOffDropCountInWindow++
                            "target_not_foreground" -> targetForegroundDropCountInWindow++
                        }
                        CameraFrameAdmission(dropReason, null, frameEntryCount)
                    } else {
                        val detectorLease = beginDetectorTask()
                        admittedDetectorLease = detectorLease
                        CameraFrameAdmission(
                            dropReason = null,
                            detector = detectorLease?.resource,
                            frameEntryCount = frameEntryCount,
                            detectorLease = detectorLease,
                            // Capture arrival while admission and window cutoff share
                            // cameraWindowStateLock; otherwise a paused analyzer could
                            // timestamp an already-admitted frame after window end.
                            frameArrivalElapsedMs = SystemClock.elapsedRealtime(),
                            orientationAdmissionGeneration = orientationAdmissionGeneration
                        )
                    }
                }
            }
        } catch (error: Throwable) {
            // Detector construction/admission happens before the main frame try.
            // If it fails, close the proxy and undo any reservation made before
            // an allocation failure while constructing the admission record.
            admittedDetectorLease?.let { lease ->
                try { finishDetectorTask(lease) } catch (_: Throwable) {}
            }
            try { proxy.close() } catch (_: Throwable) {}
            try {
                synchronized(cameraWindowStateLock) {
                    if (windowId == cameraWindowId) {
                        mlKitFailureCountInWindow++
                        detectorFailureFramesInWindow++
                        consecutiveNoFaceFramesInWindow = 0
                        resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                    }
                }
            } catch (_: Throwable) {
                // Failure accounting must not prevent propagation or frame cleanup.
            }
            if (error is Error) throw error
            try {
                SleepMateLog.record(
                    this@ProtectionService,
                    "Camera frame admission failed: ${error.javaClass.simpleName}: ${error.message ?: "no message"}"
                )
            } catch (_: Throwable) {}
            return
        }
        val dropReason = admission.dropReason
        if (dropReason != null) {
            try {
                if (dropReason == "detector_busy") {
                    // The experiment mirror samples raw exposure before single-flight
                    // admission. Keep the formal path equivalent: busy frames are
                    // dropped for ML Kit, but still feed the 500 ms exposure sampler.
                    try {
                        activeExposureController?.onImageFrame(proxy)
                    } catch (exposureError: Exception) {
                        try {
                            SleepMateLog.addCameraVerbose(
                                this@ProtectionService,
                                "exposure sampling on detector-busy frame failed: ${exposureError.javaClass.simpleName}: ${exposureError.message}"
                            )
                        } catch (_: Throwable) {
                            // Exposure diagnostics must not interrupt proxy release.
                        }
                    }
                }
                if (dropReason == "stale_window") {
                    if (shouldCollectVerboseCameraDiagnostics()) {
                        SleepMateLog.addCameraVerbose(
                            this@ProtectionService,
                            "camera analyzer stale callback: callbackWindow=$windowId activeWindow=${admission.activeWindowId} total=${admission.staleCallbackCount}"
                        )
                    }
                } else if (shouldCollectVerboseCameraDiagnostics() && admission.frameEntryCount <= 3) {
                    SleepMateLog.addCameraVerbose(
                        this@ProtectionService,
                        "camera analyzer frame dropped: window=$windowId frame=${admission.frameEntryCount} reason=$dropReason"
                    )
                }
            } finally {
                // A diagnostic failure must never leak the rejected ImageProxy.
                proxy.close()
            }
            return
        }
        val frameArrivalElapsedMs = admission.frameArrivalElapsedMs
        val activeDetector = admission.detector
        val detectorLease = admission.detectorLease
        if (activeDetector == null || detectorLease == null) {
            val unavailableCount = synchronized(cameraWindowStateLock) {
                if (windowId == cameraWindowId) {
                    detectorUnavailableCountInWindow++
                    consecutiveNoFaceFramesInWindow = 0
                    resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                    detectorUnavailableCountInWindow
                } else null
            }
            try {
                if (unavailableCount != null && shouldCollectVerboseCameraDiagnostics() && unavailableCount <= 3) {
                    SleepMateLog.addCameraVerbose(this@ProtectionService, "camera analyzer frame rejected: window=$windowId reason=detector_unavailable_or_closing")
                }
            } finally {
                // The detector was not reserved; this callback still owns the proxy.
                proxy.close()
            }
            return
        }
        var releaseFrameResources: (() -> Unit)? = null
        var finishDetectorTaskOnce: (() -> Unit)? = null
        var closeProxyOnce: (() -> Unit)? = null
        var submittedMlKitTask: com.google.android.gms.tasks.Task<MlKitRecognizedFrame>? = null
        var taskCompletionExecutor: java.util.concurrent.Executor? = null
        try {
            // Everything allocated after task admission belongs inside this
            // try: an OOM here must not strand the in-flight reference.
            closeProxyOnce = {
                if (proxyClosed.compareAndSet(false, true)) proxy.close()
            }
            finishDetectorTaskOnce = {
                if (detectorTaskFinished.compareAndSet(false, true)) finishDetectorTask(detectorLease)
            }
            // Resource cleanup is independent for every owned resource.
            releaseFrameResources = {
                try {
                    closeProxyOnce?.invoke()
                } catch (_: Throwable) {
                    // Continue releasing every other owned resource.
                }
            }
            // Snapshot after cleanup ownership is established so even a preference
            // read failure follows the normal proxy/lease release path.
            val collectVerboseDiagnostics = shouldCollectVerboseCameraDiagnostics()
            if (collectVerboseDiagnostics &&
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
            // Hardware exposure feedback always samples the untouched camera Y plane.
            try {
                activeExposureController?.onImageFrame(proxy)
            } catch (exposureError: Exception) {
                try {
                    SleepMateLog.addCameraVerbose(
                        this@ProtectionService,
                        "曝光帧采样/反馈失败；本帧继续正式 ML Kit 检测：${exposureError.javaClass.simpleName}: ${exposureError.message}"
                    )
                } catch (_: Exception) {
                    // Exposure diagnostics must not block formal face detection.
                }
            }

            // Raw ImageProxy exposure feedback above remains untouched. Formal monitoring
            // uses the unenhanced frame; Gamma + CLAHE is opt-in for experiment or
            // a separately bounded low-light fallback, never a per-frame default.
            // Only use Gamma + CLAHE after repeated no-face results in a genuinely
            // dark raw Y-plane sample. Limit it to one fallback frame per camera
            // window; the frame still follows the same bounded base-frame and evidence-gated orientation-recovery path.
            val enableLowLightFallback = synchronized(cameraWindowStateLock) {
                if (windowId == cameraWindowId &&
                    consecutiveNoFaceFramesInWindow >= LOW_LIGHT_ENHANCEMENT_AFTER_NO_FACE_FRAMES &&
                    !lowLightEnhancementUsedInWindow &&
                    activeExposureController?.isLowLightForRecognitionFallback == true
                ) {
                    // Reserve this fallback decision for the current analyzer callback.
                    // Commit the one-shot flag only after detectFormalFrame actually submits
                    // an ML Kit task; preparation failures must not consume the fallback.
                    true
                } else false
            }
            if (!enableLowLightFallback && proxy.image == null) {
                val belongsToCurrentWindow = synchronized(cameraWindowStateLock) {
                    if (windowId == cameraWindowId) {
                        imageNullCountInWindow++
                        consecutiveNoFaceFramesInWindow = 0
                        resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                        true
                    } else false
                }
                if (belongsToCurrentWindow && collectVerboseDiagnostics &&
                    cameraInputNullFrameLoggedInWindow.compareAndSet(false, true)
                ) {
                    SleepMateLog.addCameraVerbose(
                        this@ProtectionService,
                        "camera input diagnostic: ImageProxy.image=null size=${proxy.width}x${proxy.height} " +
                            "format=${proxy.format} rotation=${proxy.imageInfo.rotationDegrees} planes=${proxy.planes.size}"
                    )
                }
                closeProxyOnce?.invoke()
                finishDetectorTaskOnce?.invoke()
                return
            }
            // Normal formal frames stay on the direct MediaImage path; low-light
            // enhancement uses an owned NV21 buffer. Sideways recovery changes
            // rotation metadata and maps results, without materializing a Bitmap.
            // Both the formal service and the recognition monitor enter the
            // exact same frame-preparation/inference path here.
            taskCompletionExecutor = java.util.concurrent.Executor { command -> command.run() }
            val formalSubmission = activeDetector.detectFormalFrame(
                proxy,
                enableLowLightFallback
            ) { task ->
                // Capture ownership inside the core before it allocates the
                // FormalFrameSubmission wrapper that returns to this analyzer.
                submittedMlKitTask = task
                if (enableLowLightFallback) {
                    synchronized(cameraWindowStateLock) {
                        if (windowId == cameraWindowId) lowLightEnhancementUsedInWindow = true
                    }
                }
            }
            val preparedFrame = formalSubmission.preparedFrame
            if (collectVerboseDiagnostics &&
                preparedFrame?.enhancementDiagnostic != null &&
                (mlKitSubmittedCountInWindow < 3 || mlKitSubmittedCountInWindow % 30 == 0)
            ) {
                SleepMateLog.addCameraVerbose(
                    this@ProtectionService,
                    "FRAME_ENHANCEMENT window=$windowId frame=${mlKitSubmittedCountInWindow + 1} " +
                        "${preparedFrame.enhancementDiagnostic} mode=Y_PLANE_GAMMA_CLAHE " +
                        "prepareMs=${preparedFrame.preparationNanos / 1_000_000.0} " +
                        "sampleMs=${preparedFrame.samplingNanos / 1_000_000.0} " +
                        "gammaClaheMs=${preparedFrame.enhancementNanos / 1_000_000.0} " +
                        "nv21Ms=${preparedFrame.packingNanos / 1_000_000.0}"
                )
            }
            // detectFormalFrame retains the CameraX frame until the same ML Kit
            // task completes; low-light fallback remains bounded by the formal window.
            val mlKitTask = formalSubmission.task
            synchronized(cameraWindowStateLock) {
                if (windowId == cameraWindowId) mlKitSubmittedCountInWindow++
            }
            mlKitTask
                .addOnSuccessListener(cameraExecutor) { recognizedFrame ->
                    if (!frameResultHandled.compareAndSet(false, true)) return@addOnSuccessListener
                    val experimentBitmap = captureExperimentFrameBitmap(proxy, experimentOnly)
                    var experimentBitmapPublished = false
                    try {
                        val detection = recognizedFrame.detection
                        val currentTargetEvidenceGeneration = recognizedFrame.targetEvidenceGeneration
                        val orientedWidth = recognizedFrame.frameWidth
                        val orientedHeight = recognizedFrame.frameHeight
                        val faces = detection.faces
                        val deferredCameraLogMessages = mutableListOf<String>()
                        var deferredAwakeConfirmationLog: String? = null
                        synchronized(cameraWindowStateLock) {
                            if (windowId != cameraWindowId ||
                                frameOrientationGeneration != cameraOrientationGeneration.get() ||
                                admission.orientationAdmissionGeneration?.let {
                                    orientationAdmission.isGenerationCurrent(it)
                                } != true
                            ) return@synchronized
                            // Publish only in the independent experiment mode, before formal protection's
                            // foreground gates. Experiment recognition remains read-only and
                            // never contributes formal sleep evidence.
                            if (experimentOnly && !running.value && experimentObserverAttached) {
                                experimentCameraStatus.value = "摄像头已启动，正在识别"
                            }
                            val experimentQuality = recognizedFrame.quality
                            fun validEyePoint(point: MlKitFacePoint?): Pair<Float, Float>? =
                                point?.takeIf {
                                    it.x.isFinite() && it.y.isFinite() &&
                                        it.x in 0f..orientedWidth.toFloat() &&
                                        it.y in 0f..orientedHeight.toFloat()
                                }?.let { it.x to it.y }
                            if (experimentOnly && !running.value && experimentObserverAttached && experimentBitmap != null) {
                                experimentRecognition.value = ExperimentRecognitionSnapshot(
                                    frameWidth = orientedWidth,
                                    frameHeight = orientedHeight,
                                    faces = faces.map { face ->
                                        val rightEye = validEyePoint(face.keypoints.getOrNull(0))
                                        val leftEye = validEyePoint(face.keypoints.getOrNull(1))
                                        ExperimentFaceSnapshot(
                                            left = face.left,
                                            top = face.top,
                                            right = face.right,
                                            bottom = face.bottom,
                                            rightEyeX = rightEye?.first,
                                            rightEyeY = rightEye?.second,
                                            leftEyeX = leftEye?.first,
                                            leftEyeY = leftEye?.second
                                        )
                                    },
                                    targetIndex = experimentQuality.targetIndex,
                                    leftEyeProbability = experimentQuality.leftEyeProbability,
                                    rightEyeProbability = experimentQuality.rightEyeProbability,
                                    frameState = experimentQuality.frameState,
                                    unknownCause = experimentQuality.unknownCause,
                                    recoveryRotationDegrees = detection.recoveryRotationDegrees,
                                    recoveryAttempts = detection.recoveryAttempts,
                                    elapsedNanos = detection.elapsedNanos,
                                    frameBitmap = experimentBitmap
                                )
                                experimentBitmapPublished = true
                            }
                            // Experiment mode is a read-only mirror of this exact
                            // inference. It must not accumulate formal sleep evidence.
                            if (experimentOnly) return@synchronized
                            // All callback diagnostics are attributed to the window that
                            // submitted this task, never whichever window is currently active.
                            totalMlKitNanosInWindow += detection.elapsedNanos
                            if (detection.recoveryAttempts > 0) {
                                recoveryFramesInWindow++
                                totalRecoveryAttemptsInWindow += detection.recoveryAttempts.toLong()
                            }
                            mlKitSuccessCountInWindow++
                            // Awake confirmation is a terminal decision for this camera window.
                            // Later in-flight frames may still complete, but must not let a
                            // target-generation change revoke the already-confirmed result.
                            if (!screenInteractive || !foregroundStateKnown || !targetAppForeground ||
                                triggered.get() || awakeConfirmedInWindow || sleepCandidateInWindow
                            ) return@synchronized
                            if (lastTargetEvidenceGenerationInWindow != currentTargetEvidenceGeneration) {
                                // Never combine eye evidence across distinct single-face evidence generations or coordinate spaces.
                                lastTargetEvidenceGenerationInWindow = currentTargetEvidenceGeneration
                                awakeConfirmedInWindow = false
                                awakeEvidenceReliableFramesInWindow = 0
                                awakeEvidenceUnknownFramesInWindow = 0
                                awakeEvidenceOpenFramesInWindow = 0
                                awakeEvidenceClosedFramesInWindow = 0
                                sleepCandidateInWindow = false
                                firstAwakeEvidenceFrameAtElapsedMs = 0L
                                lastAwakeEvidenceFrameAtElapsedMs = 0L
                            }

                            if (faces.isEmpty()) {
                                faceMissingFramesInWindow++
                                consecutiveNoFaceFramesInWindow++
                            } else {
                                consecutiveNoFaceFramesInWindow = 0
                            }
                            // The detector recovery executor and validation executor are both
                            // single-threaded, so successful frame callbacks preserve submission order.
                            val resultCompletedAtElapsedMs = SystemClock.elapsedRealtime()
                            if (firstMlKitResultCompletedAtElapsedMs == 0L) {
                                firstMlKitResultCompletedAtElapsedMs = resultCompletedAtElapsedMs
                            }
                            if (analyzedFrameCount == 0) {
                                firstSuccessfulFrameArrivalElapsedMs = frameArrivalElapsedMs
                            } else {
                                val frameGap = frameArrivalElapsedMs - lastSuccessfulFrameArrivalElapsedMs
                                if (frameGap > maxSuccessfulFrameGapMs) maxSuccessfulFrameGapMs = frameGap
                            }
                            lastSuccessfulFrameArrivalElapsedMs = frameArrivalElapsedMs
                            validFrameAnalyzedInWindow = true
                            analyzedFrameCount++
                            if (collectVerboseDiagnostics &&
                                (mlKitResultDiagnosticSamplesInWindow.getAndIncrement() < 3 || analyzedFrameCount % 30 == 0)
                            ) {
                                deferredCameraLogMessages.add(
                                    "ML Kit face result: window=$windowId frame=$analyzedFrameCount faces=${faces.size} " +
                                        "input=${proxy.width}x${proxy.height} oriented=${orientedWidth}x${orientedHeight} " +
                                        "resolutionAtLeast480x360=${maxOf(proxy.width, proxy.height) >= 480 && minOf(proxy.width, proxy.height) >= 360} " +
                                        "format=${proxy.format} rotation=${proxy.imageInfo.rotationDegrees} " +
                                        "captureTimestampNs=${proxy.imageInfo.timestamp} " +
                                        "completionLatencyMs=${(SystemClock.elapsedRealtime() - frameArrivalElapsedMs).coerceAtLeast(0L)} " +
                                        "mlKitElapsedMs=${detection.elapsedNanos / 1_000_000.0} " +
                                        "configOrientation=${resources.configuration.orientation} displayRotation=${(getSystemService(Context.WINDOW_SERVICE) as? android.view.WindowManager)?.defaultDisplay?.rotation ?: -1}"
                                )
                            }

                            val rotation = proxy.imageInfo.rotationDegrees

                            if (collectVerboseDiagnostics && faces.isNotEmpty() &&
                                eyeDiagnosticSamplesInWindow < 3
                            ) {
                                eyeDiagnosticSamplesInWindow++
                                val snapshot = activeDetector.diagnosticSnapshot(faces, orientedWidth, orientedHeight)
                                deferredCameraLogMessages.add(
                                    "FACE_BOX window=$windowId sample=$eyeDiagnosticSamplesInWindow frame=$analyzedFrameCount image=${orientedWidth}x${orientedHeight} rotation=$rotation $snapshot"
                                )
                            }

                            // Geometric admission and current-frame unique-face selection are
                            // performed once by the shared recognition core.
                            val quality = recognizedFrame.quality
                            recognizedFrame.validation.candidates.forEach { candidate ->
                                faceCandidatesInWindow++
                                when (candidate.rejectionReason) {
                                    "invalid_frame_dimensions" -> rejectedInvalidFrameDimensionsInWindow++
                                    "invalid_face_bounds" -> rejectedInvalidFaceBoundsInWindow++
                                    "face_bounds_outside_image" -> rejectedFaceBoundsOutsideImageInWindow++
                                    "face_bounds_exceed_image" -> rejectedFaceBoundsExceedImageInWindow++
                                    "face_too_small" -> rejectedFaceTooSmallInWindow++
                                }
                            }
                            if (faces.isNotEmpty() && quality.acceptedFaceCount == 0) validationRejectedFramesInWindow++
                            if (quality.acceptedFaceCount > 0) {
                                framesWithFaceInWindow++
                                if (firstAcceptedFaceResultElapsedMs == 0L) {
                                    firstAcceptedFaceResultElapsedMs = resultCompletedAtElapsedMs
                                }
                            }
                            val targetIndex = quality.targetIndex
                            val targetFace = recognizedFrame.targetFace
                            val left = quality.leftEyeProbability
                            val right = quality.rightEyeProbability
                            val probabilitiesValid = quality.probabilitiesValid
                            val frameState = quality.frameState
                            val unknownCause = quality.unknownCause
                            val faceEvidence = if (targetFace != null) {
                                listOf(Triple(targetIndex!!, targetFace, frameState))
                            } else emptyList()
                            lastLeftEyeProbabilityInWindow = if (probabilitiesValid) left else null
                            lastRightEyeProbabilityInWindow = if (probabilitiesValid) right else null
                            when (frameState) {
                                "OPEN" -> {
                                    bothEyesOpenFramesInWindow++
                                    reliableEyeFramesInWindow++
                                    awakeEvidenceOpenFramesInWindow++
                                    awakeEvidenceReliableFramesInWindow++
                                }
                                "CLOSED" -> {
                                    reliableEyeFramesInWindow++
                                    awakeEvidenceReliableFramesInWindow++
                                    awakeEvidenceClosedFramesInWindow++
                                }
                                "NOT_BOTH_OPEN" -> {
                                    reliableEyeFramesInWindow++
                                    awakeEvidenceReliableFramesInWindow++
                                }
                                else -> {
                                    awakeEvidenceUnknownFramesInWindow++
                                    unknownEyeFramesInWindow++
                                    when (unknownCause) {
                                        "NO_FACE" -> unknownNoFaceFramesInWindow++
                                        "FACE_REJECTED" -> unknownFaceRejectedFramesInWindow++
                                        "NO_UNIQUE_TARGET" -> unknownNoUniqueTargetFramesInWindow++
                                        "EYE_PROBABILITY_INVALID" -> unknownEyeProbabilityInvalidFramesInWindow++
                                        else -> unknownOtherFramesInWindow++
                                    }
                                    if (collectVerboseDiagnostics && unknownDiagnosticSamplesInWindow < 8) {
                                        unknownDiagnosticSamplesInWindow++
                                        val targetBox = targetFace?.let { "[${it.left.toInt()},${it.top.toInt()}-${it.right.toInt()},${it.bottom.toInt()}]" } ?: "none"
                                        deferredCameraLogMessages.add(
                                            "UNKNOWN_CAUSE window=$windowId frame=$analyzedFrameCount cause=$unknownCause faces=${faces.size} accepted=${quality.acceptedFaceCount} targetIndex=${targetIndex ?: "none"} targetBox=$targetBox leftProb=$left rightProb=$right"
                                        )
                                    }
                                }
                            }
                            val eyeStateFrames = awakeEvidenceReliableFramesInWindow + awakeEvidenceUnknownFramesInWindow
                            val awakeRatio = if (awakeEvidenceReliableFramesInWindow > 0) {
                                awakeEvidenceOpenFramesInWindow.toFloat() / awakeEvidenceReliableFramesInWindow
                            } else 0f
                            val unknownRatio = if (eyeStateFrames > 0) {
                                awakeEvidenceUnknownFramesInWindow.toFloat() / eyeStateFrames
                            } else 1f
                            if (frameState == "OPEN" || frameState == "CLOSED" || frameState == "NOT_BOTH_OPEN") {
                                // Observation duration follows capture timestamps, not callback
                                // execution time; ML Kit may deliver completed tasks out of order.
                                if (firstAwakeEvidenceFrameAtElapsedMs == 0L ||
                                    frameArrivalElapsedMs < firstAwakeEvidenceFrameAtElapsedMs
                                ) firstAwakeEvidenceFrameAtElapsedMs = frameArrivalElapsedMs
                                if (frameArrivalElapsedMs > lastAwakeEvidenceFrameAtElapsedMs) {
                                    lastAwakeEvidenceFrameAtElapsedMs = frameArrivalElapsedMs
                                }
                            }
                            val eyeStateDuration = if (
                                firstAwakeEvidenceFrameAtElapsedMs > 0L &&
                                lastAwakeEvidenceFrameAtElapsedMs >= firstAwakeEvidenceFrameAtElapsedMs
                            ) {
                                lastAwakeEvidenceFrameAtElapsedMs - firstAwakeEvidenceFrameAtElapsedMs
                            } else 0L
                            if (collectVerboseDiagnostics) {
                                val faceDetails = faceEvidence.joinToString("|") { (index, face, state) ->
                                    "i$index:$state,pL=${face.leftEyeOpenProbability},pR=${face.rightEyeOpenProbability},box=[${face.left.toInt()},${face.top.toInt()}-${face.right.toInt()},${face.bottom.toInt()}]"
                                }.take(1000)
                                deferredCameraLogMessages.add(
                                    "camera frame window=$windowId frame=$analyzedFrameCount image=${orientedWidth}x${orientedHeight} rotation=$rotation faces=${faces.size} accepted=${quality.acceptedFaceCount} class=$frameState open=${bothEyesOpenFramesInWindow} validEye=$reliableEyeFramesInWindow unknown=$unknownEyeFramesInWindow awakePct=${String.format(java.util.Locale.US, "%.1f", awakeRatio * 100f)} unknownPct=${String.format(java.util.Locale.US, "%.1f", unknownRatio * 100f)} candidates=$faceDetails"
                                )
                            }
                            val hasMinimumAwakeEvidence =
                                awakeEvidenceReliableFramesInWindow >= MIN_VALID_EYE_FRAMES &&
                                eyeStateDuration >= MIN_AWAKE_OBSERVATION_DURATION_MS
                            val awakeConfirmationReason = evaluateAwakeConfirmationReason(
                                hasMinimumEvidence = hasMinimumAwakeEvidence,
                                awakeRatio = awakeRatio,
                                unknownRatio = unknownRatio,
                                openFrames = awakeEvidenceOpenFramesInWindow,
                                unknownFrames = awakeEvidenceUnknownFramesInWindow,
                                minimumAwakeRatio = MIN_AWAKE_RATIO,
                                maximumUnknownRatio = MAX_UNKNOWN_FRAME_RATIO
                            )
                            val sleepCandidateEvidenceReason =
                                if (awakeConfirmationReason == "original_thresholds") null else {
                                    evaluateSleepCandidateReason(
                                        reliableEyeFrames = awakeEvidenceReliableFramesInWindow,
                                        closedEyeFrames = awakeEvidenceClosedFramesInWindow,
                                        observationDurationMs = eyeStateDuration,
                                        unknownRatio = unknownRatio,
                                        minimumReliableFrames = MIN_VALID_EYE_FRAMES,
                                        minimumObservationDurationMs = MIN_AWAKE_OBSERVATION_DURATION_MS,
                                        minimumClosedRatio = MIN_SLEEP_CLOSED_EYE_RATIO,
                                        maximumUnknownRatio = MAX_UNKNOWN_FRAME_RATIO
                                    )
                                }
                            val eyeDecisionReason = resolveEyeEvidenceDecisionReason(
                                awakeConfirmationReason,
                                sleepCandidateEvidenceReason
                            )
                            val awakeConfirmedNow =
                                eyeDecisionReason == "original_thresholds" ||
                                    eyeDecisionReason == "open_frames_gte_unknown_frames"
                            if (awakeConfirmedNow && !awakeConfirmedInWindow) {
                                awakeConfirmedInWindow = true
                                // Close frame admission immediately. Already-submitted
                                // tasks are drained by the normal window cleanup, but no
                                // additional camera frames are admitted after confirmation.
                                cameraWindowAcceptingFrames = false
                                deferredAwakeConfirmationLog =
                                    "awake confirmed in window #$windowId: rule=$eyeDecisionReason open=$bothEyesOpenFramesInWindow valid=$reliableEyeFramesInWindow unknown=$unknownEyeFramesInWindow awakePct=${String.format(java.util.Locale.US, "%.1f", awakeRatio * 100f)} unknownPct=${String.format(java.util.Locale.US, "%.1f", unknownRatio * 100f)} observationMs=$eyeStateDuration"
                            }
                            val sleepCandidateReason =
                                eyeDecisionReason?.takeIf { it == "reliable_bilateral_closed_eye_evidence" }
                            if (sleepCandidateReason != null && !sleepCandidateInWindow) {
                                sleepCandidateInWindow = true
                                // Repeated bilateral CLOSED observations are sufficient
                                // to end this window early. UNKNOWN and one-eye-closed
                                // NOT_BOTH_OPEN frames are never counted as sleep evidence.
                                cameraWindowAcceptingFrames = false
                                deferredAwakeConfirmationLog =
                                    "sleep candidate in window #$windowId: rule=$sleepCandidateReason closed=$awakeEvidenceClosedFramesInWindow valid=$reliableEyeFramesInWindow unknown=$awakeEvidenceUnknownFramesInWindow closedPct=${String.format(java.util.Locale.US, "%.1f", awakeEvidenceClosedFramesInWindow.toFloat() / awakeEvidenceReliableFramesInWindow * 100f)} unknownPct=${String.format(java.util.Locale.US, "%.1f", unknownRatio * 100f)} observationMs=$eyeStateDuration"
                            }
                        }
                        deferredCameraLogMessages.forEach { message ->
                            SleepMateLog.addCameraVerbose(this@ProtectionService, message)
                        }
                        deferredAwakeConfirmationLog?.let { message ->
                            SleepMateLog.record(this@ProtectionService, message)
                        }
                    } catch (error: Throwable) {
                        try {
                            synchronized(cameraWindowStateLock) {
                                if (windowId == cameraWindowId &&
                                    frameOrientationGeneration == cameraOrientationGeneration.get() &&
                                    admission.orientationAdmissionGeneration?.let {
                                        orientationAdmission.isGenerationCurrent(it)
                                    } == true
                                ) {
                                    mlKitFailureCountInWindow++
                                    detectorFailureFramesInWindow++
                                    consecutiveNoFaceFramesInWindow = 0
                                    resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                                }
                            }
                        } catch (_: Throwable) {
                            // Callback failure accounting must not block task completion cleanup.
                        }
                        try {
                            SleepMateLog.record(
                                this@ProtectionService,
                                "ML Kit success callback processing failed: ${error.javaClass.simpleName}: ${error.message ?: "no message"}"
                            )
                        } catch (_: Throwable) {
                            // Diagnostics must not block the completion listener.
                        }
                        if (error is Error) throw error
                    } finally {
                        if (experimentBitmap != null && !experimentBitmapPublished) {
                            try { experimentBitmap.recycle() } catch (_: Throwable) { }
                        }
                    }
                }
                .addOnFailureListener(cameraExecutor) { e ->
                    if (!frameResultHandled.compareAndSet(false, true)) return@addOnFailureListener
                    synchronized(cameraWindowStateLock) {
                        if (windowId == cameraWindowId &&
                            frameOrientationGeneration == cameraOrientationGeneration.get() &&
                            admission.orientationAdmissionGeneration?.let {
                                orientationAdmission.isGenerationCurrent(it)
                            } == true
                        ) {
                            mlKitFailureCountInWindow++
                            detectorFailureFramesInWindow++
                            consecutiveNoFaceFramesInWindow = 0
                            resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                        }
                    }
                    SleepMateLog.record(this@ProtectionService, "ML Kit frame failed: ${e.javaClass.simpleName}: ${e.message ?: "no message"}")
                }
                // The completion signal itself must not depend on cameraExecutor:
                // that executor may be shutting down while the ML Kit Task completes.
                // Queue cleanup behind already-enqueued success/failure callbacks;
                // if the executor rejects it, clean up on this completion thread.
                .addOnCompleteListener(taskCompletionExecutor!!) {
                    val cleanup = {
                        synchronized(cameraWindowStateLock) {
                            if (windowId == cameraWindowId) mlKitCompleteCountInWindow++
                        }
                        try {
                            releaseFrameResources?.invoke()
                        } finally {
                            finishDetectorTaskOnce?.invoke() ?: run {
                                if (detectorTaskFinished.compareAndSet(false, true)) finishDetectorTask(detectorLease)
                            }
                        }
                    }
                    try {
                        cameraExecutor.execute { cleanup() }
                    } catch (_: Throwable) {
                        cleanup()
                    }
                }
        } catch (e: Exception) {
            val submittedTask = submittedMlKitTask
            if (submittedTask != null) {
                if (frameResultHandled.compareAndSet(false, true)) {
                    try {
                        synchronized(cameraWindowStateLock) {
                            if (windowId == cameraWindowId) {
                                mlKitFailureCountInWindow++
                                detectorFailureFramesInWindow++
                                consecutiveNoFaceFramesInWindow = 0
                                resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                            }
                        }
                    } catch (_: Throwable) {}
                }
                // Inference is already running. Never recycle its input or close
                // the proxy from this catch: a listener-registration failure is
                // not proof that the underlying Task has stopped using them.
                try {
                    submittedTask.addOnCompleteListener(taskCompletionExecutor ?: java.util.concurrent.Executor { command -> command.run() }) {
                        val cleanup: () -> Unit = {
                            try {
                                releaseFrameResources?.invoke()
                            } finally {
                                finishDetectorTaskOnce?.invoke() ?: run {
                                    if (detectorTaskFinished.compareAndSet(false, true)) finishDetectorTask(detectorLease)
                                }
                            }
                            Unit
                        }
                        try {
                            cameraExecutor.execute(cleanup)
                        } catch (_: Throwable) {
                            cleanup()
                        }
                    }
                } catch (cleanupRegistrationError: Throwable) {
                    // Keep the single CameraX analyzer executor free while waiting
                    // for ML Kit's terminal state. If no waiter can start, retain ownership.
                    val waitDispatched = try {
                        dispatchMlKitTaskTerminalWait(task = submittedTask, onTerminal = {
                            val cleanup: () -> Unit = {
                                try {
                                    releaseFrameResources?.invoke()
                                } finally {
                                    finishDetectorTaskOnce?.invoke() ?: run {
                                        if (detectorTaskFinished.compareAndSet(false, true)) finishDetectorTask(detectorLease)
                                    }
                                }
                                Unit
                            }
                            try {
                                cameraExecutor.execute(cleanup)
                            } catch (_: Throwable) {
                                cleanup()
                            }
                        })
                    } catch (waitError: Throwable) {
                        try { Log.e(TAG, "Unable to start ML Kit terminal waiter after callback registration failure", waitError) } catch (_: Throwable) {}
                        false
                    }
                    if (!waitDispatched) {
                        try { Log.e(TAG, "ML Kit terminal waiter unavailable; retaining frame lease", cleanupRegistrationError) } catch (_: Throwable) {}
                    }
                }
                try {
                    SleepMateLog.record(this@ProtectionService, "ML Kit callback registration failed after task submission: ${e.javaClass.simpleName}: ${e.message ?: "no message"}")
                } catch (_: Throwable) {}
                return
            }
            synchronized(cameraWindowStateLock) {
                if (windowId == cameraWindowId) {
                    mlKitFailureCountInWindow++
                    detectorFailureFramesInWindow++
                    consecutiveNoFaceFramesInWindow = 0
                    resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                }
            }
            try {
                SleepMateLog.record(this@ProtectionService, "ML Kit task submission failed: ${e.javaClass.simpleName}: ${e.message ?: "no message"}")
            } catch (_: Throwable) {
                // Diagnostics must not prevent release of the frame resources.
            }
            // Submission can fail before a Task is returned; release both resources.
            try {
                releaseFrameResources?.invoke() ?: run {
                    // Initialization itself may have failed; use allocation-free guards.
                    try { if (proxyClosed.compareAndSet(false, true)) proxy.close() } catch (_: Throwable) {}
                }
            } finally {
                finishDetectorTaskOnce?.invoke() ?: run {
                    if (detectorTaskFinished.compareAndSet(false, true)) finishDetectorTask(detectorLease)
                }
            }
        } catch (e: OutOfMemoryError) {
            val submittedTask = submittedMlKitTask
            if (submittedTask != null) {
                if (frameResultHandled.compareAndSet(false, true)) {
                    try {
                        synchronized(cameraWindowStateLock) {
                            if (windowId == cameraWindowId) {
                                mlKitFailureCountInWindow++
                                detectorFailureFramesInWindow++
                                consecutiveNoFaceFramesInWindow = 0
                                resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                            }
                        }
                    } catch (_: Throwable) {}
                }
                // An OOM after Task submission cannot authorize early release.
                // Attach a minimal completion cleanup; otherwise retain ownership.
                try {
                    submittedTask.addOnCompleteListener(taskCompletionExecutor ?: java.util.concurrent.Executor { command -> command.run() }) {
                        val cleanup: () -> Unit = {
                            try {
                                releaseFrameResources?.invoke()
                            } finally {
                                finishDetectorTaskOnce?.invoke() ?: run {
                                    if (detectorTaskFinished.compareAndSet(false, true)) finishDetectorTask(detectorLease)
                                }
                            }
                            Unit
                        }
                        try {
                            cameraExecutor.execute(cleanup)
                        } catch (_: Throwable) {
                            cleanup()
                        }
                    }
                } catch (cleanupRegistrationError: Throwable) {
                    // Do not block cameraExecutor while the already-submitted task drains.
                    // If the daemon waiter cannot start, retain the proxy and lease.
                    val waitDispatched = try {
                        dispatchMlKitTaskTerminalWait(task = submittedTask, onTerminal = {
                            val cleanup: () -> Unit = {
                                try {
                                    releaseFrameResources?.invoke()
                                } finally {
                                    finishDetectorTaskOnce?.invoke() ?: run {
                                        if (detectorTaskFinished.compareAndSet(false, true)) finishDetectorTask(detectorLease)
                                    }
                                }
                                Unit
                            }
                            try {
                                cameraExecutor.execute(cleanup)
                            } catch (_: Throwable) {
                                cleanup()
                            }
                        })
                    } catch (waitError: Throwable) {
                        try { Log.e(TAG, "Unable to start ML Kit terminal waiter after OOM cleanup registration failure", waitError) } catch (_: Throwable) {}
                        false
                    }
                    if (!waitDispatched) {
                        try { Log.e(TAG, "ML Kit terminal waiter unavailable after OOM; retaining frame lease", cleanupRegistrationError) } catch (_: Throwable) {}
                    }
                }
                try { Log.e(TAG, "OOM while registering ML Kit callbacks after submission", e) } catch (_: Throwable) {}
                return
            }
            // OOM is not an Exception. Keep this cleanup allocation-light and
            // make it best-effort so the ImageProxy and in-flight accounting are
            // still released even when diagnostics cannot allocate memory.
            try {
                releaseFrameResources?.invoke() ?: run {
                    try { if (proxyClosed.compareAndSet(false, true)) proxy.close() } catch (_: Throwable) {}
                }
                try {
                    synchronized(cameraWindowStateLock) {
                        if (windowId == cameraWindowId) {
                            mlKitFailureCountInWindow++
                            detectorFailureFramesInWindow++
                            consecutiveNoFaceFramesInWindow = 0
                            resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                        }
                    }
                } catch (_: Throwable) {
                    // Preserve the original OOM and finish resource accounting.
                }
                try {
                    Log.e(TAG, "ML Kit frame preparation/submission ran out of memory", e)
                } catch (_: Throwable) {
                    // Logging must not prevent cleanup.
                }
            } finally {
                if (detectorTaskFinished.compareAndSet(false, true)) finishDetectorTask(detectorLease)
            }
        } catch (error: Throwable) {
            val submittedTask = submittedMlKitTask
            if (frameResultHandled.compareAndSet(false, true)) {
                try {
                    synchronized(cameraWindowStateLock) {
                        if (windowId == cameraWindowId &&
                            frameOrientationGeneration == cameraOrientationGeneration.get()
                        ) {
                            mlKitFailureCountInWindow++
                            detectorFailureFramesInWindow++
                            consecutiveNoFaceFramesInWindow = 0
                            resetOpenEyeConfirmationLocked(preserveAwakeConfirmation = true)
                        }
                    }
                } catch (_: Throwable) {
                    // Fatal analyzer cleanup and propagation must not depend on accounting.
                }
            }
            if (submittedTask != null) {
                // A fatal failure after submission cannot release ML Kit-owned
                // inputs early. Attach a minimal terminal-state cleanup first.
                try {
                    submittedTask.addOnCompleteListener(
                        taskCompletionExecutor ?: java.util.concurrent.Executor { command -> command.run() }
                    ) {
                        val cleanup: () -> Unit = {
                            try {
                                releaseFrameResources?.invoke()
                            } finally {
                                try {
                                    finishDetectorTaskOnce?.invoke() ?: run {
                                        if (detectorTaskFinished.compareAndSet(false, true)) finishDetectorTask(detectorLease)
                                    }
                                } finally {
                                    // ML Kit no longer owns the proxy. Propagate the fatal
                                    // analyzer error only after both resources are released.
                                    throw error
                                }
                            }
                            Unit
                        }
                        try {
                            cameraExecutor.execute(cleanup)
                        } catch (_: Throwable) {
                            cleanup()
                        }
                    }
                } catch (cleanupRegistrationError: Throwable) {
                    // Never block cameraExecutor waiting for ML Kit. The waiter
                    // propagates the fatal error only after the proxy and lease are released.
                    val waitDispatched = try {
                        dispatchMlKitTaskTerminalWait(task = submittedTask, onTerminal = {
                            val cleanup: () -> Unit = {
                                try {
                                    releaseFrameResources?.invoke()
                                } finally {
                                    try {
                                        finishDetectorTaskOnce?.invoke() ?: run {
                                            if (detectorTaskFinished.compareAndSet(false, true)) finishDetectorTask(detectorLease)
                                        }
                                    } finally {
                                        throw error
                                    }
                                }
                                Unit
                            }
                            try {
                                cameraExecutor.execute(cleanup)
                            } catch (_: Throwable) {
                                cleanup()
                            }
                        })
                    } catch (waitError: Throwable) {
                        try {
                            Log.e(TAG, "Unable to start ML Kit terminal waiter after fatal cleanup registration failure", waitError)
                        } catch (_: Throwable) {}
                        false
                    }
                    if (!waitDispatched) {
                        try {
                            Log.e(TAG, "ML Kit terminal waiter unavailable after fatal analyzer failure; retaining frame lease", cleanupRegistrationError)
                        } catch (_: Throwable) {}
                    }
                }
                // Do not rethrow from the analyzer callback while ML Kit owns the
                // frame. The terminal cleanup propagates this fatal error only after
                // proxy and detector-lease release; if completion cannot be observed,
                // retain ownership rather than letting CameraX close the input early.
                try {
                    Log.e(TAG, "Fatal analyzer failure after ML Kit submission; frame cleanup deferred", error)
                } catch (_: Throwable) {}
                return
            } else {
                // No ML Kit Task owns the frame yet, so all frame resources can
                // be released immediately before propagating the fatal failure.
                try {
                    releaseFrameResources?.invoke() ?: run {
                        try { if (proxyClosed.compareAndSet(false, true)) proxy.close() } catch (_: Throwable) {}
                    }
                } finally {
                    finishDetectorTaskOnce?.invoke() ?: run {
                        if (detectorTaskFinished.compareAndSet(false, true)) finishDetectorTask(detectorLease)
                    }
                }
            }
            throw error
        }
    }

    private fun launchProtectionExecution() {
        if (protectionJob?.isActive == true) return
        val job = scope.launch(start = CoroutineStart.LAZY) {
            try {
                performProtection()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                // A failure anywhere in the committed protection sequence must not
                // leave the service permanently latched in the triggered state.
                // This is a protection-execution failure, not new sleep evidence:
                // release the latch and resume only through the normal configured
                // detection interval when monitoring is still eligible.
                triggered.set(false)
                val failure = "${e.javaClass.simpleName}: ${e.message ?: "no message"}"
                try {
                    SleepMateLog.addCritical(
                        this@ProtectionService,
                        "保护执行发生未处理异常；已解除睡眠候选锁定；failure=$failure"
                    )
                    Log.e(TAG, "保护流程发生未处理异常；将按正常检测间隔恢复", e)
                } catch (_: Exception) {
                    // Recovery must not depend on diagnostic logging succeeding.
                }
                // The completion handler performs the retry after this job is no
                // longer active, covering foreground re-entry during this failure.
            }
        }
        // Publish the job before it can run so a foreground-state callback cannot
        // clear the trigger in the small launch/assignment race. Reconcile only
        // after completion: the selected app may return while this job is still
        // active, in which case setTargetAppForeground() deliberately defers restart.
        protectionJob = job
        job.invokeOnCompletion {
            scope.launch(Dispatchers.Main.immediate) {
                if (!triggered.get() && screenInteractive && targetAppForeground &&
                    isProtectionDesired(this@ProtectionService)
                ) {
                    val retryIntervalMs = DetectionIntervalPreferences.getIntervalMs(this@ProtectionService)
                    updateNotification("保护流程未完成；按设定间隔恢复检测")
                    scheduleDetection(retryIntervalMs)
                }
            }
        }
        job.start()
    }


    /** Final no-camera decision for every completed round without either reliable eye-state result. */
    private fun showSleepPrompt() {
        if (!screenInteractive || !foregroundStateKnown || !targetAppForeground || triggered.get() ||
            isKeyguardLockedSafely() || sleepPromptJob?.isActive == true
        ) return
        if (!Settings.canDrawOverlays(this)) {
            SleepMateLog.record(this, "sleep confirmation overlay unavailable: draw-overlays permission not granted")
            updateNotification("无法显示睡眠确认提示；请允许显示在其他应用上层")
            scheduleDetection(DetectionIntervalPreferences.getIntervalMs(this), requireIdle = true)
            return
        }

        val wm = getSystemService(WINDOW_SERVICE) as WindowManager
        val density = resources.displayMetrics.density
        fun dp(value: Int) = (value * density).toInt()
        val root = android.widget.FrameLayout(this).apply {
            setBackgroundColor(android.graphics.Color.argb(150, 9, 11, 15))
            isClickable = true
            systemUiVisibility = (
                android.view.View.SYSTEM_UI_FLAG_LAYOUT_STABLE or
                    android.view.View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN or
                    android.view.View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION or
                    android.view.View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                )
        }
        val content = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            gravity = android.view.Gravity.CENTER_HORIZONTAL
            setPadding(dp(30), dp(34), dp(30), dp(34))
            background = android.graphics.drawable.GradientDrawable().apply {
                setColor(android.graphics.Color.argb(220, 25, 29, 36))
                cornerRadius = dp(28).toFloat()
            }
            elevation = dp(18).toFloat()
        }
        val title = android.widget.TextView(this).apply {
            text = "你还醒着吗？"
            textSize = 25f
            typeface = android.graphics.Typeface.create("sans-serif-medium", android.graphics.Typeface.NORMAL)
            setTextColor(android.graphics.Color.WHITE)
            gravity = android.view.Gravity.CENTER
            setPadding(0, dp(12), 0, dp(30))
        }
        val countdownSize = dp(156)
        val countdown = object : android.view.View(this) {
            private val trackPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
                color = android.graphics.Color.argb(75, 210, 218, 230)
                style = android.graphics.Paint.Style.STROKE
                strokeWidth = dp(5).toFloat()
                strokeCap = android.graphics.Paint.Cap.ROUND
            }
            private val progressPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
                color = android.graphics.Color.rgb(222, 228, 238)
                style = android.graphics.Paint.Style.STROKE
                strokeWidth = dp(5).toFloat()
                strokeCap = android.graphics.Paint.Cap.ROUND
            }
            private val numberPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
                color = android.graphics.Color.WHITE
                textSize = dp(43).toFloat()
                textAlign = android.graphics.Paint.Align.CENTER
                typeface = android.graphics.Typeface.create("sans-serif-light", android.graphics.Typeface.NORMAL)
            }
            private val unitPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
                color = android.graphics.Color.rgb(157, 165, 178)
                textSize = dp(11).toFloat()
                textAlign = android.graphics.Paint.Align.CENTER
            }
            var remainingFraction: Float = 1f
                set(value) { field = value.coerceIn(0f, 1f); invalidate() }
            override fun onDraw(canvas: android.graphics.Canvas) {
                super.onDraw(canvas)
                val inset = dp(9).toFloat()
                val bounds = android.graphics.RectF(inset, inset, width - inset, height - inset)
                canvas.drawArc(bounds, 0f, 360f, false, trackPaint)
                if (remainingFraction > 0f) canvas.drawArc(bounds, -90f, 360f * remainingFraction, false, progressPaint)
                val seconds = kotlin.math.ceil(10f * remainingFraction).toInt().coerceAtLeast(0)
                val centerX = width / 2f
                val baseline = height / 2f - (numberPaint.ascent() + numberPaint.descent()) / 2f - dp(5)
                canvas.drawText(seconds.toString(), centerX, baseline, numberPaint)
                canvas.drawText("秒", centerX, baseline + dp(25), unitPaint)
            }
        }
        val awake = android.widget.Button(this).apply {
            text = "我还醒着"
            textSize = 16f
            isAllCaps = false
            setTextColor(android.graphics.Color.rgb(20, 23, 29))
            background = android.graphics.drawable.GradientDrawable().apply {
                setColor(android.graphics.Color.rgb(232, 236, 243))
                cornerRadius = dp(16).toFloat()
            }
            minHeight = dp(54)
            elevation = dp(2).toFloat()
        }
        content.addView(title, android.widget.LinearLayout.LayoutParams(-1, -2))
        content.addView(countdown, android.widget.LinearLayout.LayoutParams(countdownSize, countdownSize).apply {
            gravity = android.view.Gravity.CENTER_HORIZONTAL
            bottomMargin = dp(30)
        })
        content.addView(awake, android.widget.LinearLayout.LayoutParams(-1, dp(54)))
        root.addView(content, android.widget.FrameLayout.LayoutParams(dp(320), -2, android.view.Gravity.CENTER).apply {
            leftMargin = dp(24)
            rightMargin = dp(24)
        })
        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY else WindowManager.LayoutParams.TYPE_PHONE,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            android.graphics.PixelFormat.TRANSLUCENT
        ).apply { gravity = android.view.Gravity.CENTER }

        fun removePrompt(cancelTimer: Boolean) {
            if (cancelTimer) {
                sleepPromptJob?.cancel()
                sleepPromptJob = null
            }
            if (sleepPromptView === root) sleepPromptView = null
            try { wm.removeView(root) } catch (_: Exception) { }
        }

        awake.setOnClickListener {
            if (sleepPromptView !== root) return@setOnClickListener
            removePrompt(cancelTimer = true)
            if (!isProtectionDesired(this) || !screenInteractive || !foregroundStateKnown ||
                !targetAppForeground || isKeyguardLockedSafely()
            ) return@setOnClickListener
            lastActivityAt = SystemClock.elapsedRealtime()
            stillSince = 0L
            unregisterMotionSensor("用户点击我还醒着", "按设定间隔重新等待")
            val interval = DetectionIntervalPreferences.getIntervalMs(this)
            updateNotification("已确认仍然清醒；" + DetectionIntervalPreferences.getMinutes(this) + "分钟后重新检测")
            SleepMateLog.record(this, "sleep prompt answered awake; this sleep-protection decision cancelled")
            scheduleDetection(interval, requireIdle = true)
        }

        try {
            wm.addView(root, params)
            sleepPromptView = root
        } catch (error: Exception) {
            SleepMateLog.record(this, "sleep confirmation overlay display failed: " + error.javaClass.simpleName + ":" + error.message)
            updateNotification("睡眠确认提示无法显示；请检查悬浮窗权限")
            scheduleDetection(DetectionIntervalPreferences.getIntervalMs(this), requireIdle = true)
            return
        }
        updateNotification("正在等待睡眠确认；10秒内点击表示仍然清醒")
        SleepMateLog.record(this, "no-camera sleep confirmation prompt shown; timeoutMs=10000")
        unregisterMotionSensor("睡眠确认叠层已显示", "等待用户响应")
        sleepPromptJob = scope.launch {
            val deadline = SystemClock.elapsedRealtime() + 10_000L
            while (isActive) {
                val remainingMs = (deadline - SystemClock.elapsedRealtime()).coerceAtLeast(0L)
                countdown.remainingFraction = remainingMs / 10_000f
                if (remainingMs == 0L) break
                delay(minOf(50L, remainingMs))
            }
            if (isActive && sleepPromptView === root) {
                countdown.remainingFraction = 0f
                removePrompt(cancelTimer = false)
                sleepPromptJob = null
                SleepMateLog.record(this@ProtectionService, "sleep prompt timed out without response; treating as closed eyes")
                enterSleepCandidate("no_camera_prompt_timeout")
            }
        }
    }

    private fun dismissSleepPrompt() {
        sleepPromptJob?.cancel()
        sleepPromptJob = null
        val view = sleepPromptView
        sleepPromptView = null
        if (view != null) {
            try { (getSystemService(WINDOW_SERVICE) as WindowManager).removeView(view) } catch (_: Exception) { }
        }
    }

    private fun enterSleepCandidate(reason: String) {
        if (!screenInteractive || !foregroundStateKnown || !targetAppForeground ||
            isKeyguardLockedSafely() || !isProtectionDesired(this)
        ) {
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
            cameraWindowAcceptingFrames = false
            cameraWindowId++
            resetOpenEyeConfirmationLocked()
        }
        val power = getSystemService(Context.POWER_SERVICE) as PowerManager
        // enterSleepCandidate() is the single foreground-eligibility gate.
        // Once it commits the candidate, leaving the selected app is expected
        // during the HOME flow and must not abort the protection execution.
        if (!screenInteractive || !power.isInteractive || isKeyguardLockedSafely() ||
            !isProtectionDesired(this)
        ) {
            triggered.set(false)
            SleepMateLog.record(
                this,
                "committed protection execution aborted before media pause because a termination condition changed screenOn=$screenInteractive interactive=${power.isInteractive} desired=${isProtectionDesired(this)}"
            )
            return
        }
        detectionJob?.cancel()
        unregisterMotionSensor("进入睡眠候选保护", "执行媒体暂停与返回桌面流程")

        // Serialize the media side effect with explicit stop. A stop that wins
        // this lock must prevent a late pause command from reaching the player.
        try {
            val mediaPauseAllowed = lifecycleRequests.withLock {
                shouldExecuteProtectionAction(
                    protectionJobActive = currentJob?.isActive == true,
                    screenInteractive = screenInteractive,
                    deviceInteractive = power.isInteractive,
                    protectionDesired = isProtectionDesired(this),
                    stopPending = lifecycleRequests.isStopPending(),
                    keyguardUnlocked = !isKeyguardLockedSafely()
                ).also { allowed ->
                    if (allowed) {
                        updateNotification("确认符合睡眠条件；正在尝试暂停媒体")
                        pauseForegroundMediaBestEffort()
                    }
                }
            }
            if (!mediaPauseAllowed) {
                triggered.set(false)
                SleepMateLog.add(this, "暂停媒体前的最终闸门发现保护已停止或设备状态变化；取消后续HOME/锁屏动作")
                return
            }
            // Media pause is best-effort. A player may not expose a media-button
            // receiver; that must never block HOME or the device-admin lock.
            delay(MEDIA_PAUSE_SETTLE_MS)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "尝试暂停媒体失败；继续执行保护流程", e)
            SleepMateLog.add(this, "主动暂停媒体尝试失败：${e.javaClass.simpleName}: ${e.message}；继续返回桌面和锁屏")
        }
        if (!screenInteractive || !power.isInteractive || isKeyguardLockedSafely() ||
            !isProtectionDesired(this)
        ) {
            triggered.set(false)
            SleepMateLog.add(this, "媒体暂停阶段结束后检测到保护终止条件（含锁屏状态）；停止后续HOME/锁屏动作")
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
            val homeRequestAllowed = lifecycleRequests.withLock {
                shouldExecuteProtectionAction(
                    protectionJobActive = currentJob?.isActive == true,
                    screenInteractive = screenInteractive,
                    deviceInteractive = power.isInteractive,
                    protectionDesired = isProtectionDesired(this),
                    stopPending = lifecycleRequests.isStopPending(),
                    keyguardUnlocked = !isKeyguardLockedSafely()
                ).also { allowed ->
                    if (allowed) {
                        updateNotification("已确认睡眠；正在先返回桌面")
                        startActivity(homeIntent)
                    }
                }
            }
            if (!homeRequestAllowed) {
                triggered.set(false)
                SleepMateLog.add(this, "HOME请求前的最终闸门发现保护已停止或设备状态变化；取消HOME/锁屏动作")
                return
            }
            Log.i(TAG, "返回桌面诊断：已调用默认桌面跳转且未发生异常")
            SleepMateLog.add(this, "已向默认桌面发送明确组件跳转请求；等待确认前台切换")

            var previousCheckAt = 0L
            for (checkAtMs in listOf(500L, 1500L)) {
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
                // Linearize the final lock decision with explicit start/stop requests.
                // The earlier admin snapshot may be stale after the HOME confirmation
                // delay, and cancellation can race the final synchronous lock call.
                val lockRequested = lifecycleRequests.withLock {
                    shouldExecuteDeviceAdminLock(
                        protectionJobActive = currentJob?.isActive == true,
                        screenInteractive = screenInteractive,
                        deviceInteractive = power.isInteractive,
                        protectionDesired = isProtectionDesired(this),
                        stopPending = lifecycleRequests.isStopPending(),
                        keyguardUnlocked = !isKeyguardLockedSafely(),
                        adminActive = dpm.isAdminActive(
                            ComponentName(this, SleepGuardAdminReceiver::class.java)
                        )
                    ).also { allowed ->
                        if (allowed) dpm.lockNow()
                    }
                }
                if (!lockRequested) {
                    if (!screenInteractive || !power.isInteractive || isKeyguardLockedSafely() ||
                        !isProtectionDesired(this)
                    ) {
                        SleepMateLog.add(this, "最终锁屏闸门发现保护流程已停止或屏幕已关闭；取消锁屏请求")
                        return
                    }
                    triggered.set(false)
                    updateNotification("设备管理员权限已不可用；无法自动锁屏，等待恢复")
                    SleepMateLog.add(this, "最终锁屏闸门发现设备管理员权限已撤销；取消本次锁屏并解除候选锁定")
                    return
                }
                SleepMateLog.add(this, "设备管理员锁屏请求已调用")
            } catch (e: Exception) {
                Log.e(TAG, "返回桌面诊断：设备管理员锁屏失败", e)
                SleepMateLog.add(this, "设备管理员锁屏调用失败：${e.javaClass.simpleName}: ${e.message}；解除睡眠候选锁定，等待前台状态恢复后重试")
                triggered.set(false)
                updateNotification("自动锁屏失败；请检查设备管理员权限，返回应用后将恢复检测")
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

            // Locking was unavailable. Release the candidate latch whether HOME
            // succeeded or not. If the selected app is currently foreground, the
            // protection-job completion handler schedules the normal retry; if it
            // is in the background, the next foreground transition will do so.
            triggered.set(false)
        }
    }

    private fun pauseForegroundMediaBestEffort() {
        val selectedPackages = MediaAppPreferences.getSelectedPackages(this)
        // The last package is only a usable media target while the foreground
        // monitor still confirms that a selected app is actually in front.
        // Unknown state must never send a stale pause broadcast to an old app.
        val targetPackage = lastForegroundPackage?.takeIf {
            foregroundStateKnown && targetAppForeground && it in selectedPackages
        }
        if (targetPackage == null) {
            val reason = if (!foregroundStateKnown) "前台状态未知" else "当前前台应用不在所选媒体应用列表中"
            SleepMateLog.add(this, "$reason；跳过定向暂停广播，继续保护流程")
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

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {
        if (!sensorRegistered || sensor?.type != Sensor.TYPE_ACCELEROMETER) return
        val reliable = isMotionSensorAccuracyReliable(accuracy)
        if (motionSensorAccuracyReliable == reliable) return

        // An unreliable accelerometer report is not evidence of stillness. Drop
        // the current continuity interval and require a fresh valid sample after
        // accuracy recovers; the existing sample timeout handles prolonged failure.
        motionSensorAccuracyReliable = reliable
        stillSince = 0L
        lastSensorEventAtElapsedMs = 0L
        motionReference = null
        SleepMateLog.record(
            this,
            "motion sensor accuracy changed reliable=$reliable status=$accuracy; stillness continuity reset"
        )
        updateNotificationIfChanged(
            if (reliable) "运动传感器数据已恢复；重新累计静止时间"
            else "运动传感器数据不可靠；暂停静止判断"
        )
    }

    override fun onTaskRemoved(rootIntent: Intent?) {
        val protectionDesired = isProtectionDesired(this)
        val serviceRunning = running.value
        SleepMateLog.addCritical(
            this,
            "SleepMate最近任务被划掉；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；startAction=$lastStartAction；startId=$lastStartId；期望保持开启=$protectionDesired；服务运行中=$serviceRunning；监测循环活动=${foregroundMonitorJob?.isActive == true}；屏幕亮起=$screenInteractive；目标应用前台=$targetAppForeground；最近识别=$lastForegroundPackage；rootAction=${rootIntent?.action}"
        )
        if (shouldRequestTaskRemovalRecovery(protectionDesired, serviceRunning)) {
            try {
                // Task removal can be followed by immediate teardown of a bind-created
                // instance. Submit a real start request here instead of relying only
                // on that instance's delayed onCreate fallback.
                requestServiceStart(this, ACTION_RECOVER)
                SleepMateLog.addCritical(
                    this,
                    "最近任务移除后已提交保护服务恢复启动；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；action=$ACTION_RECOVER"
                )
            } catch (error: Exception) {
                SleepMateLog.addCritical(
                    this,
                    "最近任务移除后保护服务恢复启动失败；instance=${System.identityHashCode(this)}；异常=${error.javaClass.simpleName}:${error.message}"
                )
                // If Android rejects the background FGS start, keep a normal
                // recovery notice visible instead of silently losing all status.
                notifyRecoveryRequired(this, "等待系统允许恢复")
                Log.e(TAG, "Unable to restart protection after task removal", error)
            }
        }
        super.onTaskRemoved(rootIntent)
    }

    override fun onDestroy() {
        if (activeInstance === this) activeInstance = null
        try {
            SleepMateLog.addCritical(this, "保护服务 onDestroy；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；服务实例存活=${SystemClock.elapsedRealtime() - serviceCreatedAtElapsed}毫秒；lastStartAction=$lastStartAction；lastStartId=$lastStartId；期望保持开启=${isProtectionDesired(this)}；监测循环活动=${foregroundMonitorJob?.isActive == true}；说明=onDestroy本身无法区分系统回收、用户停止或其他销毁原因")
        } catch (_: Exception) {
            // Teardown must proceed even if critical diagnostics cannot be persisted.
        }
        running.value = false
        // Request markers are shared across service instances. Their request/delivery
        // paths own the transitions; clearing them during this instance's teardown
        // could erase a newer start already queued for its replacement.
        detectionJob?.cancel()
        dismissSleepPrompt()
        cameraJob?.cancel()
        experimentCameraJob?.cancel()
        protectionJob?.cancel()
        foregroundMonitorJob?.cancel()
        scope.cancel()
        unregisterMotionSensor("保护服务销毁", "服务停止")
        if (sensorRegistered) {
            // One bounded retry for a transient platform unregister failure.
            unregisterMotionSensor("保护服务销毁（二次清理）", "服务停止")
        }
        if (screenReceiverRegistered) {
            try {
                unregisterReceiver(screenReceiver)
            } catch (_: Exception) {
                // Receiver teardown is best-effort once the service is already stopping.
            } finally {
                screenReceiverRegistered = false
            }
        }
        synchronized(cameraWindowStateLock) {
            cameraWindowAcceptingFrames = false
            cameraWindowId++
            resetOpenEyeConfirmationLocked()
        }
        // Close exposure feedback synchronously before service teardown. An analyzer
        // callback may already have passed frame admission and still be sampling luma;
        // close() prevents it from submitting a control request to the dying camera.
        runCameraCleanupStep("close exposure controller during service destroy") {
            activeExposureController?.close()
        }
        activeExposureController = null
        // Stop new frames before marking the detector as closing. Even if
        // CameraX rejects analyzer detachment, detector shutdown must continue.
        val analysisAtDestroy = activeImageAnalysis
        val providerAtDestroy = activeCameraProvider
        runCameraCleanupStep("clear analyzer during service destroy") {
            analysisAtDestroy?.clearAnalyzer()
        }
        val analysisUnboundAtDestroy = runCameraCleanupStep("unbind analysis during service destroy") {
            analysisAtDestroy?.let { analysis ->
                providerAtDestroy?.unbind(analysis)
                    ?: throw IllegalStateException("Active camera provider reference is unavailable during service destroy")
            }
        }
        // A successful unbind is the decisive boundary: even if clearAnalyzer()
        // failed, CameraX can no longer submit new callbacks for this use case.
        // Keep the references only when unbind itself failed so the executor
        // shutdown gate can protect callbacks queued during lifecycle teardown.
        if (analysisUnboundAtDestroy) {
            if (activeImageAnalysis === analysisAtDestroy) activeImageAnalysis = null
            if (activeCameraProvider === providerAtDestroy) activeCameraProvider = null
        }
        synchronized(detectorLock) {
            // Stop all future session acquisition immediately. closeDetectorIfIdle()
            // retires the pool after LifecycleService reaches DESTROYED; outstanding
            // frame/reset leases keep their own sessions alive until terminal completion.
            detectorClosing.set(true)
        }
        // Let LifecycleService publish DESTROYED before the camera executor is
        // shut down. CameraX may still be detaching lifecycle-bound use cases
        // after an explicit clearAnalyzer/unbind failure; queued callbacks must
        // retain a live executor long enough to close their ImageProxy instances.
        try {
            super.onDestroy()
        } finally {
            // LifecycleService now reports DESTROYED, allowing CameraX to detach
            // lifecycle-bound use cases. Retry once after that transition before
            // deciding whether analyzer callbacks can no longer arrive.
            val lingeringAnalysis = activeImageAnalysis
            if (lingeringAnalysis != null) {
                val lingeringProvider = activeCameraProvider
                val analyzerClearedAfterDestroy = runCameraCleanupStep("retry analyzer clear after lifecycle destroy") {
                    lingeringAnalysis?.clearAnalyzer()
                }
                val detachedAfterDestroy = runCameraCleanupStep("retry analysis unbind after lifecycle destroy") {
                    lingeringProvider?.unbind(lingeringAnalysis)
                        ?: throw IllegalStateException("Camera provider reference is unavailable after lifecycle destroy")
                }
                // CameraX automatically removes lifecycle-bound use cases when the
                // LifecycleOwner reaches DESTROYED. If explicit unbind still failed,
                // verify the provider's actual binding state before retaining the
                // executor forever. shutdown() still drains callbacks already queued.
                val providerReportsDetached = if (
                    !detachedAfterDestroy && !analyzerClearedAfterDestroy && lingeringProvider != null
                ) {
                    runCameraCleanupStep("verify analysis detached by destroyed lifecycle") {
                        if (lingeringAnalysis != null && lingeringProvider.isBound(lingeringAnalysis)) {
                            throw IllegalStateException("CameraX still reports the analysis use case as bound")
                        }
                    }
                } else false
                if (isCameraAnalysisDetached(
                        unbindSucceeded = detachedAfterDestroy,
                        providerReportsDetached = providerReportsDetached,
                        analyzerCleared = analyzerClearedAfterDestroy
                    )
                ) {
                    // A successful clearAnalyzer() is sufficient for executor safety:
                    // no new analyzer callbacks can be submitted. shutdown() drains
                    // callbacks already queued, while in-flight ML Kit leases are gated
                    // separately. Keep the provider unbind attempt independent.
                    if (activeImageAnalysis === lingeringAnalysis) activeImageAnalysis = null
                    if (activeCameraProvider === lingeringProvider) activeCameraProvider = null
                }
            }
            closeDetectorIfIdle()
        }
    }

    private fun stopFormalProtection() {
        val wasRunning = running.value
        // Invalidate every foreground UsageEvents read, including the one-shot
        // refresh launched during service startup, before stopping the monitor.
        foregroundRefreshGeneration.incrementAndGet()
        stopForegroundMonitor()
        detectionJob?.cancel()
        detectionJob = null
        dismissSleepPrompt()
        cameraJob?.cancel()
        cameraJob = null
        protectionJob?.cancel()
        protectionJob = null
        triggered.set(false)
        // cameraWindowId and frame admission are shared with the experiment
        // Analysis window. A repeated formal stop must not invalidate that
        // window when formal protection is already off and the experiment owns it.
        if (wasRunning || experimentCameraJob?.isActive != true) {
            synchronized(cameraWindowStateLock) {
                cameraWindowAcceptingFrames = false
                cameraWindowId++
                resetOpenEyeConfirmationLocked()
            }
        }
        if (sensorRegistered) unregisterMotionSensor("正式保护已关闭", "保留实验页摄像头观察")
        running.value = false

        if (wasRunning) {
            // Remove only the formal foreground state. A bound experiment client
            // keeps the service alive independently and never owns this notification.
            try {
                stopForeground(true)
            } catch (error: Exception) {
                Log.w(TAG, "Unable to remove formal foreground notification after stop", error)
            }
        } else {
            // A failed formal start may have left a recovery notice even though
            // no foreground service is active. Preserve the existing clear behavior.
            try {
                getSystemService(NotificationManager::class.java).cancel(NOTIFICATION_ID)
            } catch (error: Exception) {
                Log.w(TAG, "Unable to clear protection notice after explicit stop", error)
            }
        }

        // stopSelf() drops only the started-service state. An experiment page
        // still bound to this service keeps it alive and owns its own camera window.
        stopSelf()
        if (experimentObserverAttached) startExperimentCamera()
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(PROTECTION_NOTIFICATION_CHANNEL_ID, "SleepMate 保护状态", NotificationManager.IMPORTANCE_LOW)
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
        return NotificationCompat.Builder(this, PROTECTION_NOTIFICATION_CHANNEL_ID)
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
            // notify() returning without an exception confirms only that the
            // update request was submitted; Android/OEM policy may still hide it.
            SleepMateLog.add(this, "通知更新请求已提交；instance=$instance；内容=$message")
        } catch (e: SecurityException) {
            SleepMateLog.add(
                this,
                "通知更新被系统拒绝；instance=$instance；异常=${e.javaClass.simpleName}: ${e.message}"
            )
            Log.e(TAG, "通知更新被系统拒绝", e)
        } catch (e: Exception) {
            SleepMateLog.add(this, "通知更新失败；instance=$instance；异常=${e.javaClass.simpleName}: ${e.message}")
            Log.e(TAG, "通知更新失败", e)
        }
    }

    private val experimentBinder = ExperimentBinder()

    inner class ExperimentBinder : android.os.Binder() {
        fun service(): ProtectionService = this@ProtectionService
        fun attachObserver(owner: LifecycleOwner) {
            experimentLifecycleOwner = owner
            experimentObserverAttached = true
            lastExperimentBitmapCaptureAtElapsedMs = 0L
            experimentRecognition.value = null
            experimentCameraStatus.value = "正在启动摄像头…"
            if (!running.value) startExperimentCamera()
        }
        fun detachObserver() {
            experimentObserverAttached = false
            experimentLifecycleOwner = null
            experimentCameraJob?.cancel()
            experimentCameraJob = null
            experimentRecognition.value = null
            experimentCameraStatus.value = "未连接"
        }
    }

    override fun onBind(intent: Intent): IBinder? {
        super.onBind(intent)
        registerScreenReceiverIfNeeded()
        SleepMateLog.addCritical(
            this,
            "保护服务 onBind；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；action=${intent.action}；实例创建后=${SystemClock.elapsedRealtime() - serviceCreatedAtElapsed}毫秒；已有启动命令=$lastStartId"
        )
        return experimentBinder
    }

    override fun onUnbind(intent: Intent): Boolean {
        // A bound-only experiment service must not retain the Activity or camera
        // session if Android drops the final client without a normal UI dispose.
        if (experimentObserverAttached) experimentBinder.detachObserver()
        SleepMateLog.addCritical(
            this,
            "保护服务 onUnbind；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；action=${intent.action}；实例创建后=${SystemClock.elapsedRealtime() - serviceCreatedAtElapsed}毫秒；已有启动命令=$lastStartId"
        )
        return super.onUnbind(intent)
    }

    companion object {
        val running = MutableStateFlow(false)
        // Shared lifecycle request state is isolated in a pure Kotlin coordinator
        // so production transitions and JVM tests exercise the same implementation.
        private val lifecycleRequests = ProtectionLifecycleRequestCoordinator()
        @Volatile private var activeInstance: ProtectionService? = null
        private const val PREFERENCES_NAME = "sleepmate_protection_state"
        private const val KEY_PROTECTION_DESIRED = "protection_enabled"
        private const val EXTRA_START_REQUEST_ID = "protection_start_request_id"

        internal fun isProtectionDesired(context: Context): Boolean {
            return try {
                context.getSharedPreferences(PREFERENCES_NAME, Context.MODE_PRIVATE)
                    .getBoolean(KEY_PROTECTION_DESIRED, false)
            } catch (error: Exception) {
                Log.e(TAG, "Unable to read persisted protection state; refusing automatic start", error)
                false
            }
        }

        private fun setProtectionDesired(context: Context, enabled: Boolean) {
            val preferences = context.getSharedPreferences(PREFERENCES_NAME, Context.MODE_PRIVATE)
            val writer = ProtectionDesiredStateWriter(
                object : ProtectionDesiredStatePreferences {
                    override fun contains(key: String): Boolean = preferences.contains(key)

                    override fun getBoolean(key: String, defaultValue: Boolean): Boolean =
                        preferences.getBoolean(key, defaultValue)

                    override fun commitBoolean(key: String, value: Boolean): Boolean =
                        preferences.edit().putBoolean(key, value).commit()

                    override fun restoreBoolean(
                        key: String,
                        hadStoredValue: Boolean,
                        previousValue: Boolean
                    ) {
                        val rollback = preferences.edit()
                        if (hadStoredValue) {
                            rollback.putBoolean(key, previousValue)
                        } else {
                            rollback.remove(key)
                        }
                        // apply() restores the in-memory value immediately even if
                        // the underlying storage remains unavailable.
                        rollback.apply()
                    }
                },
                KEY_PROTECTION_DESIRED
            )
            writer.setDesired(enabled) { error ->
                Log.w(TAG, "Stored protection state is invalid; rollback baseline defaults to disabled", error)
            }
        }

        const val ACTION_START = "com.sleepmate.app.START"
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
        private const val MIN_SLEEP_CLOSED_EYE_RATIO = 0.80f
        private const val MIN_AWAKE_RATIO = 0.30f
        private const val MAX_UNKNOWN_FRAME_RATIO = 0.50f
        private const val INITIAL_USAGE_EVENT_WINDOW_MS = 24 * 60 * 60 * 1000L
        private const val INITIAL_USAGE_RECOVERY_RETRY_MS = 15_000L
        private const val USAGE_EVENT_OVERLAP_MS = 5_000L
        const val MONITOR_HEARTBEAT_LOG_INTERVAL_MS = 5 * 60_000L
        private const val CAMERA_WINDOW_MS = 10_000L
        private const val CAMERA_PROVIDER_TIMEOUT_MS = 10_000L
        private const val SENSOR_INITIAL_SAMPLE_TIMEOUT_MS = 10_000L
        private const val SENSOR_EVENT_STALE_TIMEOUT_MS = 5_000L
        private const val INVALID_SENSOR_SAMPLE_LOG_INTERVAL_MS = 5_000L
        private const val CAMERA_TASK_DRAIN_TIMEOUT_MS = 5_000L
        private const val MEDIA_PAUSE_SETTLE_MS = 250L
        private const val MOVEMENT_THRESHOLD = 1.0f
        // A 1.5 m/s² gravity-vector change is approximately a 9° device rotation.
        private const val ORIENTATION_MOVEMENT_THRESHOLD = 1.5f
        private const val TAG = "SleepMate"
        // Keep the legacy channel ID: Android persists channel identity and user-controlled settings by ID.
        const val PROTECTION_NOTIFICATION_CHANNEL_ID = "sleepguard_protection"
        private const val NOTIFICATION_ID = 1001

        private fun requestServiceStart(
            context: Context,
            action: String,
            explicitRestartAfterStop: Boolean = false
        ) {
            lifecycleRequests.withLock {
                if (lifecycleRequests.shouldSkipStart(
                        action == ACTION_RECONCILE,
                        running.value,
                        explicitRestartAfterStop
                    )
                ) return@withLock
                val requestId = lifecycleRequests.tryMarkPending() ?: return@withLock
                val intent = Intent(context, ProtectionService::class.java)
                    .setAction(action)
                    .putExtra(EXTRA_START_REQUEST_ID, requestId)
                try {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) context.startForegroundService(intent)
                    else context.startService(intent)
                } catch (e: Exception) {
                    lifecycleRequests.clearDelivered(requestId)
                    throw e
                }
            }
        }

        // User-initiated start: persist the user's intent before starting protection.
        fun start(context: Context) {
            lifecycleRequests.withLock {
                // stopService() is asynchronous. If the user immediately starts
                // again, the old instance may still report running=true even though
                // its destruction is already queued. Preserve that transition so
                // the explicit new start is not deduplicated against the dying one.
                val restartingAfterStop = lifecycleRequests.isStopPending()
                setProtectionDesired(context, true)
                lifecycleRequests.beginExplicitStart()
                requestServiceStart(
                    context,
                    ACTION_START,
                    explicitRestartAfterStop = restartingAfterStop
                )
            }
        }

        /**
         * Publishes a user-visible recovery notice only while protection is still
         * desired but this process has no running service. It must never replace
         * the foreground notification of a service that is actually active.
         */
        fun notifyRecoveryRequired(context: Context, message: String) {
            // Serialize the final state check and notification replacement with
            // startForeground(). Otherwise a delayed recovery notice can overwrite
            // the foreground notification after a concurrent service startup.
            lifecycleRequests.withLock {
                // A failed preference write leaves the previous enabled value in
                // storage, but an explicit stop still wins in this process.
                if (!lifecycleRequests.shouldRestore(isProtectionDesired(context)) || running.value) {
                    return@withLock
                }
                try {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                        val channel = NotificationChannel(
                            PROTECTION_NOTIFICATION_CHANNEL_ID,
                            "SleepMate 保护状态",
                            NotificationManager.IMPORTANCE_LOW
                        )
                        context.getSystemService(NotificationManager::class.java)
                            .createNotificationChannel(channel)
                    }
                    val openAppIntent = Intent(context, MainActivity::class.java).apply {
                        flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
                    }
                    val contentPendingIntent = PendingIntent.getActivity(
                        context,
                        0,
                        openAppIntent,
                        PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
                    )
                    val notificationManager = context.getSystemService(NotificationManager::class.java)
                    val notificationsEnabled = NotificationManagerCompat.from(context).areNotificationsEnabled()
                    val runtimePermissionGranted = Build.VERSION.SDK_INT < 33 ||
                        context.checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) ==
                        PackageManager.PERMISSION_GRANTED
                    val channelEnabled = Build.VERSION.SDK_INT < Build.VERSION_CODES.O ||
                        notificationManager.getNotificationChannel(PROTECTION_NOTIFICATION_CHANNEL_ID)
                            ?.importance?.let { it != NotificationManager.IMPORTANCE_NONE } == true
                    if (!notificationsEnabled || !runtimePermissionGranted || !channelEnabled) {
                        SleepMateLog.add(
                            context,
                            "保护恢复通知未能显示；通知开关=$notificationsEnabled；运行时权限=$runtimePermissionGranted；通知渠道=$channelEnabled；内容=$message"
                        )
                        return@withLock
                    }
                    val notice = NotificationCompat.Builder(context, PROTECTION_NOTIFICATION_CHANNEL_ID)
                        .setContentIntent(contentPendingIntent)
                        .setSmallIcon(android.R.drawable.ic_lock_idle_lock)
                        .setContentTitle("SleepMate")
                        .setContentText(message)
                        .setOngoing(true)
                        .setOnlyAlertOnce(true)
                        .build()
                    notificationManager.notify(NOTIFICATION_ID, notice)
                    SleepMateLog.add(context, "保护恢复通知发布请求已提交；内容=$message")
                } catch (error: Exception) {
                    SleepMateLog.add(
                        context,
                        "保护恢复通知发布失败；内容=$message；异常=${error.javaClass.simpleName}: ${error.message}"
                    )
                    Log.w(TAG, "Unable to publish protection recovery notification", error)
                }
            }
        }

        // Recovery never changes the saved preference; it only reconciles a missing service.
        fun restoreIfEnabled(context: Context) {
            lifecycleRequests.withLock {
                // A failed persistence write must not let Activity recreation undo
                // an explicit stop request in the still-running process.
                if (!lifecycleRequests.shouldRestore(isProtectionDesired(context))) return@withLock
                requestServiceStart(context, if (running.value) ACTION_RECONCILE else ACTION_RECOVER)
            }
        }

        fun stop(context: Context): Boolean {
            return lifecycleRequests.withLock {
                lifecycleRequests.markStopPending()
                var desiredStatePersisted = true
                try {
                    setProtectionDesired(context, false)
                } catch (error: Exception) {
                    desiredStatePersisted = false
                    Log.e(TAG, "Unable to persist protection-disabled state; stopping the current service anyway", error)
                } finally {
                    lifecycleRequests.clear()
                    try {
                        val service = activeInstance
                        if (service != null) {
                            // Stop formal monitoring even if the experiment bind has
                            // not delivered onServiceConnected/attachObserver yet.
                            service.stopFormalProtection()
                        } else {
                            context.stopService(Intent(context, ProtectionService::class.java))
                        }
                    } catch (error: Exception) {
                        lifecycleRequests.clearStopPending()
                        Log.e(TAG, "Unable to stop protection service", error)
                        throw error
                    }
                    // Clear any stale recovery notice after formal protection stops.
                    if (!running.value && activeInstance?.experimentObserverAttached != true) {
                        try {
                            context.getSystemService(NotificationManager::class.java)
                                .cancel(NOTIFICATION_ID)
                        } catch (error: Exception) {
                            // Notification cleanup must not turn a successful stop into
                            // a reported service-stop failure.
                            Log.w(TAG, "Unable to clear protection notification after stop", error)
                        }
                    }
                }
                desiredStatePersisted
            }
        }
    }
}

/** A RESUMED record is fresh only when it occurred after the current unresolved wait began. */
internal fun isForegroundResumeEventFresh(
    eventTimestamp: Long,
    waitingStartedAtWallTimeMs: Long
): Boolean = waitingStartedAtWallTimeMs > 0L && eventTimestamp >= waitingStartedAtWallTimeMs

/** A fresh RESUMED event is useful only if the reconstructed stream still has an active Activity. */
internal fun shouldResolveForegroundRecoveryWait(
    observedFreshResume: Boolean,
    hasActiveResumedActivity: Boolean
): Boolean = observedFreshResume && hasActiveResumedActivity

// Small predicates used only by ProtectionService stay beside their call sites.
// They remain internal so JVM tests can verify the exact safety conditions.
internal fun shouldAdmitForegroundCameraFrame(
    screenInteractive: Boolean,
    deviceInteractive: Boolean,
    targetAppForeground: Boolean,
    keyguardLocked: Boolean
): Boolean =
    screenInteractive && deviceInteractive && targetAppForeground && !keyguardLocked

internal fun isMotionSensorRegistrationUsable(
    sensorRegistered: Boolean,
    registrationAtElapsedMs: Long
): Boolean = sensorRegistered && registrationAtElapsedMs > 0L

internal fun isMotionSensorAccuracyReliable(accuracy: Int): Boolean =
    accuracy in SensorManager.SENSOR_STATUS_ACCURACY_LOW..SensorManager.SENSOR_STATUS_ACCURACY_HIGH

internal fun isFreshMotionSensorSample(
    sampleAtElapsedMs: Long,
    nowElapsedMs: Long,
    registrationAtElapsedMs: Long,
    staleTimeoutMs: Long
): Boolean = sampleAtElapsedMs >= registrationAtElapsedMs &&
    sampleAtElapsedMs > 0L &&
    nowElapsedMs >= sampleAtElapsedMs &&
    nowElapsedMs - sampleAtElapsedMs <= staleTimeoutMs

internal fun shouldResetStillnessForStaleSample(
    previousSampleAtElapsedMs: Long,
    currentSampleAtElapsedMs: Long,
    staleTimeoutMs: Long
): Boolean = previousSampleAtElapsedMs > 0L &&
    currentSampleAtElapsedMs - previousSampleAtElapsedMs > staleTimeoutMs

internal fun shouldShutdownCameraExecutor(
    detectorClosing: Boolean,
    inFlightDetectorTasks: Int,
    cameraAnalysisDetached: Boolean
): Boolean = detectorClosing && inFlightDetectorTasks == 0 && cameraAnalysisDetached

internal fun isCameraAnalysisDetached(
    unbindSucceeded: Boolean,
    providerReportsDetached: Boolean,
    analyzerCleared: Boolean = false
): Boolean = unbindSucceeded || providerReportsDetached || analyzerCleared

internal fun shouldExecuteProtectionAction(
    protectionJobActive: Boolean,
    screenInteractive: Boolean,
    deviceInteractive: Boolean,
    protectionDesired: Boolean,
    keyguardUnlocked: Boolean,
    stopPending: Boolean = false
): Boolean =
    protectionJobActive &&
        screenInteractive &&
        deviceInteractive &&
        protectionDesired &&
        !stopPending &&
        keyguardUnlocked

internal fun shouldExecuteDeviceAdminLock(
    protectionJobActive: Boolean,
    screenInteractive: Boolean,
    deviceInteractive: Boolean,
    protectionDesired: Boolean,
    keyguardUnlocked: Boolean,
    adminActive: Boolean,
    stopPending: Boolean = false
): Boolean =
    shouldExecuteProtectionAction(
        protectionJobActive = protectionJobActive,
        screenInteractive = screenInteractive,
        deviceInteractive = deviceInteractive,
        protectionDesired = protectionDesired,
        keyguardUnlocked = keyguardUnlocked,
        stopPending = stopPending
    ) && adminActive
