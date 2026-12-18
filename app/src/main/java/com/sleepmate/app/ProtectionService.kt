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
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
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
    private val mediaPauseFocusChangeListener = AudioManager.OnAudioFocusChangeListener { }
    @Volatile private var mediaPauseAudioFocusRequest: Any? = null
    @Volatile private var mediaPauseAudioFocusRequested = false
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
    // After ACTION_RECOVER, a historical non-target RESUMED page alone is not enough
    // to publish "left selected app"; wait for a post-recovery foreground event.
    private var serviceRecoveryNeedsFreshForegroundEvent = false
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
    @Volatile private var experimentObserverAttached = false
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
    private var serviceCreatedAtWallTimeMs = 0L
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
    private var experimentCameraJob: Job? = null
    private var protectionJob: Job? = null
    private var sleepPromptJob: Job? = null
    private var sleepPromptView: android.view.View? = null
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
                    cameraJob?.cancel()
                    cameraJob = null
                    experimentCameraJob?.cancel()
                    experimentCameraJob = null
                    experimentRecognition.value = null
                    stillSince = 0L
                    synchronized(cameraWindowStateLock) {
                        cameraWindowAcceptingFrames = false
                        cameraWindowId++
                        resetOpenEyeConfirmationLocked()
                    }
                    unregisterMotionSensor("屏幕关闭", "暂停全部检测")
                    updateNotification(if (lifecycleRequests.hasExperimentHolders() && !running.value) {
                        "实验摄像头已暂停；等待屏幕亮起"
                    } else "屏幕已关闭；睡眠检测与摄像头已停止")
                }
                Intent.ACTION_USER_PRESENT -> {
                    if (!running.value && lifecycleRequests.hasExperimentHolders()) {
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
                    } else if (lifecycleRequests.hasExperimentHolders()) {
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
        serviceCreatedAtWallTimeMs = System.currentTimeMillis()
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
     * Runtime dependencies are initialized only after Android has accepted the
     * foreground notification. None of these are needed to construct that first
     * notification; keep screen registration before the interactive snapshot.
     */
    private fun initializeRuntimeAfterForegroundPromotion() {
        if (runtimeInitialized) return
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        usageStatsManager = getSystemService(Context.USAGE_STATS_SERVICE) as UsageStatsManager
        val filter = IntentFilter().apply {
            addAction(Intent.ACTION_SCREEN_ON)
            addAction(Intent.ACTION_SCREEN_OFF)
            addAction(Intent.ACTION_USER_PRESENT)
        }
        if (Build.VERSION.SDK_INT >= 33) {
            registerReceiver(screenReceiver, filter, RECEIVER_NOT_EXPORTED)
        } else {
            registerReceiver(screenReceiver, filter)
        }
        screenReceiverRegistered = true
        screenInteractive = (getSystemService(Context.POWER_SERVICE) as PowerManager).isInteractive
        runtimeInitialized = true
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
        serviceRecoveryNeedsFreshForegroundEvent = isServiceRecreation
        val deliveredStartRequestId = intent
            ?.getLongExtra(EXTRA_START_REQUEST_ID, -1L)
            ?.takeIf { it >= 0L }
        val experimentStartAction = intent?.action == ACTION_EXPERIMENT_START
        var experimentOnlyStart = false
        // Keep the request marked pending until the foreground transition has
        // succeeded or the saved desired state / experiment holder has rejected it.
        // Serialize that decision with explicit start/stop calls so a stop
        // cannot slip between the desired-state check and foreground startup.
        val foregroundStarted = try {
            // Channel creation is required before posting, but does not need to
            // hold the lifecycle request lock that serializes explicit stop/start.
            createNotificationChannel()
            lifecycleRequests.acceptStartDelivery(
                deliveredStartRequestId,
                {
                    val protectionDesired = isProtectionDesired(this)
                    experimentOnlyStart = experimentStartAction && (lifecycleRequests.isStopPending() || !protectionDesired)
                    if (experimentOnlyStart) lifecycleRequests.hasExperimentHolders() else protectionDesired
                },
                allowWhenStopPending = experimentStartAction
            ) {
                // Re-delivered reconcile/selection-change requests must not replace
                // an active detection or sleep-confirmation status with the startup text.
                val initialNotificationMessage = if (experimentOnlyStart) {
                    "识别实验运行中"
                } else if (running.value) {
                    lastNotificationMessage ?: "睡眠保护已启动，正在等待监测条件"
                } else {
                    "睡眠保护已启动，正在等待监测条件"
                }
                lastNotificationMessage = initialNotificationMessage
                startForeground(NOTIFICATION_ID, notification(initialNotificationMessage))
                foregroundPromotionElapsedMs =
                    SystemClock.elapsedRealtime() - startCommandEnteredAtElapsedMs
                // Publish running only after Android has accepted the foreground-service
                // transition. If startForeground throws, callers must not see a live service.
                if (!experimentOnlyStart) running.value = true
            }
        } catch (error: Exception) {
            recordServiceCreationDiagnostics()
            SleepMateLog.addCritical(
                this,
                if (experimentOnlyStart) {
                    "识别实验服务未能进入前台；不改变正式保护意图；异常=${error.javaClass.simpleName}: ${error.message}"
                } else {
                    "保护服务未能进入前台；保留用户开启意图并发布恢复提示；异常=${error.javaClass.simpleName}: ${error.message}"
                }
            )
            lifecycleRequests.withLock {
                // A repeated foreground transition can fail on an already-running
                // instance (for example after a permission/policy change). Mark it
                // unavailable before publishing recovery; otherwise the shared
                // notification guard mistakes this failed instance for a live one.
                val wasRunning = running.value
                running.value = false
        abandonMediaPauseAudioFocus()
                if (wasRunning) {
                    try {
                        stopForeground(true)
                    } catch (cleanupError: Exception) {
                        Log.w(TAG, "Unable to remove the failed foreground notification", cleanupError)
                    }
                }
                if (!experimentOnlyStart) {
                    notifyRecoveryRequired(this@ProtectionService, "等待系统允许恢复")
                }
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
        initializeRuntimeAfterForegroundPromotion()
        if (experimentOnlyStart) {
            if (running.value) {
                stopFormalMonitoringForExperiment()
            } else if (experimentObserverAttached && lifecycleRequests.hasExperimentHolders()) {
                startExperimentCamera()
            }
            scope.launch(Dispatchers.IO) {
                recordServiceCreationDiagnostics()
                SleepMateLog.add(
                    this@ProtectionService,
                    "onStartCommand已完成前台提升；instance=${System.identityHashCode(this@ProtectionService)}；pid=${Process.myPid()}；startId=$startId；action=$lastStartAction；服务重建=$isServiceRecreation；onStartCommand到startForeground耗时=${foregroundPromotionElapsedMs}毫秒；服务实例创建后耗时=${SystemClock.elapsedRealtime() - serviceCreatedAtElapsed}毫秒；监测循环活动=${foregroundMonitorJob?.isActive == true}"
                )
                SleepMateLog.add(this@ProtectionService, "识别实验已独立启动；使用服务唯一摄像头与正式识别核心；不累计正式保护证据")
            }
            // When the experiment alone started the service, wait for the UI's
            // read-only observer attachment before opening its Analysis window.
            return START_NOT_STICKY
        }
        // A formal start takes over the service-owned camera. The cancelled
        // experiment window detaches and drains before formal monitoring binds.
        experimentCameraJob?.cancel()
        experimentCameraJob = null
        experimentRecognition.value = null
        // Let refreshForegroundState() load the selected targets first. With an
        // explicitly empty selection, Usage Access is unnecessary and must not
        // trigger a permission warning; non-empty selections are gated there.
        // A live monitor may currently be sleeping in its polling delay. A
        // changed target list must invalidate the old foreground decision now,
        // not keep analyzing an app that the user has just deselected.
        val requiresImmediateForegroundRefresh = intent == null ||
            intent.action == ACTION_RECOVER ||
            intent.action == ACTION_SELECTION_CHANGED ||
            intent.action == ACTION_RECONCILE
        if (requiresImmediateForegroundRefresh) {
            // Invalidate any poll already suspended in UsageEvents before starting
            // this refresh, so an older result cannot publish after the recovery.
            foregroundRefreshGeneration.incrementAndGet()
            if (intent?.action == ACTION_SELECTION_CHANGED) {
                lastInitialUsageRecoveryAttemptElapsedMs = 0L
            }
        }
        if (requiresImmediateForegroundRefresh && foregroundMonitorJob?.isActive == true) {
            // Capture before launch so a later recovery can invalidate even a
            // coroutine that has not yet been scheduled.
            val refreshGeneration = foregroundRefreshGeneration.get()
            scope.launch {
                try {
                    refreshForegroundState()
                } catch (error: CancellationException) {
                    throw error
                } catch (error: Exception) {
                    // Do not let an exception from this refresh overwrite a newer
                    // recovery/selection/screen transition.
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
        // When no monitor is active, startForegroundMonitor() launches the
        // initial refresh; UsageEvents retrieval is suspended onto Dispatchers.IO.
        startForegroundMonitor()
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
                    refreshForegroundState()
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

    private suspend fun refreshForegroundState(): Boolean =
        foregroundRefreshMutex.withLock { refreshForegroundStateLocked() }

    private suspend fun refreshForegroundStateLocked(): Boolean {
        if (!screenInteractive) return false
        val refreshGeneration = foregroundRefreshGeneration.get()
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
            serviceRecoveryNeedsFreshForegroundEvent = false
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
                    while (events.hasNextEvent()) {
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
                isUsageActivityResumedEvent(item.eventType, Build.VERSION.SDK_INT)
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
        if (awaitingForegroundResumeAfterRecovery && !observedResumeAfterUnresolvedRecovery) {
            // Incremental reads are succeeding, but an empty reconstructed state
            // is not proof that the selected app is in the background. Stay unknown
            // until the event stream supplies a new foreground Activity.
            updateNotificationIfChanged("无法确认所选应用是否在前台；正在恢复前台状态")
            return false
        }
        if (observedResumeAfterUnresolvedRecovery) {
            awaitingForegroundResumeAfterRecovery = false
            serviceRecoveryNeedsFreshForegroundEvent = false
        }
        val foreground = latestResumedActivityKey?.substringBefore('\u0000')
        lastForegroundPackage = foreground
        val selectedAppResumed = foreground in selected
        if (shouldDeferRecoveredNonTargetForeground(
                isServiceRecovery = serviceRecoveryNeedsFreshForegroundEvent,
                selectedAppResumed = selectedAppResumed,
                latestResumedEventTimestamp = lastForegroundEventTimestamp,
                serviceCreatedAtWallTimeMs = serviceCreatedAtWallTimeMs
            )) {
            // A restored desktop/other-app Activity may predate service recreation.
            // Only a RESUMED event at or after this instance was created can prove
            // that the user actually moved to another app during recovery.
            serviceRecoveryNeedsFreshForegroundEvent = false
            awaitingForegroundResumeAfterRecovery = true
            SleepMateLog.add(
                this,
                "服务恢复后历史回放仅找到非所选应用页面；暂不判定已离开，等待恢复后的新RESUMED事件；latest=${foreground ?: "无/未知"}"
            )
            updateNotificationIfChanged("无法确认所选应用是否在前台；正在恢复前台状态")
            return false
        }
        serviceRecoveryNeedsFreshForegroundEvent = false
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
        foregroundStateKnown = false
        targetAppForeground = false
        awaitingForegroundResumeAfterRecovery = false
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
            cameraJob?.cancel()
            dismissSleepPrompt()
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
            showSleepPrompt()
        }
    }

    /** Shows a non-camera confirmation overlay after the normal idle + stillness gates. */
    private fun showSleepPrompt() {
        if (!screenInteractive || !foregroundStateKnown || !targetAppForeground || triggered.get() ||
            isKeyguardLockedSafely() || sleepPromptJob?.isActive == true
        ) return
        if (!Settings.canDrawOverlays(this)) {
            updateNotification("需要允许显示在其他应用上层，才能显示睡眠确认提示")
            SleepMateLog.add(this, "无摄像头确认提示未显示：悬浮窗权限未授予")
            return
        }
        val wm = getSystemService(WINDOW_SERVICE) as WindowManager
        val density = resources.displayMetrics.density
        fun dp(value: Int) = (value * density).toInt()
        val panel = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            setPadding(dp(20), dp(16), dp(20), dp(16))
            setBackgroundColor(android.graphics.Color.rgb(35, 39, 48))
            elevation = dp(12).toFloat()
        }
        val title = android.widget.TextView(this).apply { text = "你还醒着吗？"; textSize = 19f; setTextColor(android.graphics.Color.WHITE); gravity = android.view.Gravity.CENTER }
        val detail = android.widget.TextView(this).apply { text = "如果仍在使用手机，请点击下方按钮"; textSize = 14f; setTextColor(android.graphics.Color.LTGRAY); gravity = android.view.Gravity.CENTER; setPadding(0, dp(8), 0, dp(14)) }
        val awake = android.widget.Button(this).apply { text = "我还醒着" }
        panel.addView(title, android.widget.LinearLayout.LayoutParams(-1, -2))
        panel.addView(detail, android.widget.LinearLayout.LayoutParams(-1, -2))
        panel.addView(awake, android.widget.LinearLayout.LayoutParams(-1, -2))
        val params = WindowManager.LayoutParams(dp(300), WindowManager.LayoutParams.WRAP_CONTENT,
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY else WindowManager.LayoutParams.TYPE_PHONE,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN, android.graphics.PixelFormat.TRANSLUCENT
        ).apply { gravity = android.view.Gravity.CENTER }
        fun dismissPrompt() {
            sleepPromptJob?.cancel(); sleepPromptJob = null
            val old = sleepPromptView; sleepPromptView = null
            if (old != null) try { wm.removeView(old) } catch (_: Exception) { }
        }
        awake.setOnClickListener {
            dismissPrompt()
            if (!isProtectionDesired(this) || !screenInteractive || !targetAppForeground || isKeyguardLockedSafely()) return@setOnClickListener
            triggered.set(false); lastActivityAt = SystemClock.elapsedRealtime(); stillSince = 0L
            unregisterMotionSensor("用户确认仍然清醒", "按设定间隔重新等待")
            val interval = DetectionIntervalPreferences.getIntervalMs(this)
            updateNotification("已确认仍然清醒；${DetectionIntervalPreferences.getMinutes(this)}分钟后重新检测")
            SleepMateLog.add(this, "用户点击我还醒着；本轮睡眠保护取消")
            scheduleDetection(interval, requireIdle = true)
        }
        try { wm.addView(panel, params); sleepPromptView = panel }
        catch (error: Exception) {
            SleepMateLog.add(this, "睡眠确认叠层显示失败：${error.javaClass.simpleName}: ${error.message}")
            updateNotification("睡眠确认提示无法显示；请检查悬浮窗权限"); return
        }
        updateNotification("正在等待睡眠确认提示响应（最多10秒）")
        SleepMateLog.add(this, "已显示无摄像头睡眠确认叠层；timeoutMs=10000")
        sleepPromptJob = scope.launch {
            delay(10_000L)
            if (sleepPromptView === panel) {
                dismissPrompt()
                if (screenInteractive && targetAppForeground && foregroundStateKnown && !isKeyguardLockedSafely() && isProtectionDesired(this@ProtectionService))
                    enterSleepCandidate("overlay_prompt_timeout")
            }
        }
    }

    private fun dismissSleepPrompt() {
        sleepPromptJob?.cancel(); sleepPromptJob = null
        val view = sleepPromptView; sleepPromptView = null
        if (view != null) try { (getSystemService(WINDOW_SERVICE) as WindowManager).removeView(view) } catch (_: Exception) { }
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
            // Release focus on every terminal path, including early returns,
            // cancellation, and failures that never reach the lock attempt.
            abandonMediaPauseAudioFocus()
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
                val lockRequested = try {
                    lifecycleRequests.withLock {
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
                } finally {
                    // Media focus is only needed for the pause/lock handoff.
                    // Release it immediately after the lock attempt, not when the
                    // long-lived foreground protection service is eventually destroyed.
                    abandonMediaPauseAudioFocus()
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
        // Only dispatch global media controls while a selected app is confirmed
        // in front. Unknown foreground state must never pause an unrelated player.
        if (!foregroundStateKnown || !targetAppForeground) {
            val reason = if (!foregroundStateKnown) "前台状态未知" else "当前没有所选应用处于前台"
            SleepMateLog.add(this, "$reason；跳过系统媒体暂停和音频焦点请求，继续保护流程")
            return
        }

        val audioManager = getSystemService(Context.AUDIO_SERVICE) as AudioManager
        audioManager.dispatchMediaKeyEvent(
            KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_MEDIA_PAUSE)
        )
        audioManager.dispatchMediaKeyEvent(
            KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_MEDIA_PAUSE)
        )

        // Also take permanent media focus, matching the system-level strategy:
        // this asks the active player to yield audio focus instead of relying
        // solely on its handling of the media-button event.
        val focusResult = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                        .build()
                )
                .setOnAudioFocusChangeListener(mediaPauseFocusChangeListener)
                .build()
            mediaPauseAudioFocusRequest = request
            audioManager.requestAudioFocus(request)
        } else {
            @Suppress("DEPRECATION")
            audioManager.requestAudioFocus(
                mediaPauseFocusChangeListener,
                AudioManager.STREAM_MUSIC,
                AudioManager.AUDIOFOCUS_GAIN
            )
        }
        // A delayed request remains pending with the system and must also be abandoned.
        mediaPauseAudioFocusRequested =
            focusResult == AudioManager.AUDIOFOCUS_REQUEST_GRANTED ||
                (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O &&
                    focusResult == AudioManager.AUDIOFOCUS_REQUEST_DELAYED)

        val focusDescription = when (focusResult) {
            AudioManager.AUDIOFOCUS_REQUEST_GRANTED -> "已获得音频焦点"
            AudioManager.AUDIOFOCUS_REQUEST_DELAYED -> "音频焦点请求已延迟"
            AudioManager.AUDIOFOCUS_REQUEST_FAILED -> "音频焦点请求未获批准"
            else -> "音频焦点请求结果=$focusResult"
        }
        SleepMateLog.add(
            this,
            "已通过AudioManager向Android系统分发MEDIA_PAUSE按键；$focusDescription；播放器是否暂停仍由当前媒体会话决定"
        )
        updateNotification("已向系统发送媒体暂停和音频焦点请求；正在返回桌面")
    }

    private fun abandonMediaPauseAudioFocus() {
        if (!mediaPauseAudioFocusRequested) return
        val audioManager = getSystemService(Context.AUDIO_SERVICE) as AudioManager
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                (mediaPauseAudioFocusRequest as? AudioFocusRequest)?.let(audioManager::abandonAudioFocusRequest)
            } else {
                @Suppress("DEPRECATION")
                audioManager.abandonAudioFocus(mediaPauseFocusChangeListener)
            }
        } catch (error: Exception) {
            Log.w(TAG, "释放媒体暂停音频焦点失败", error)
        } finally {
            mediaPauseAudioFocusRequested = false
            mediaPauseAudioFocusRequest = null
        }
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
        abandonMediaPauseAudioFocus()
        // Request markers are shared across service instances. Their request/delivery
        // paths own the transitions; clearing them during this instance's teardown
        // could erase a newer start already queued for its replacement.
        detectionJob?.cancel()
        cameraJob?.cancel()
        dismissSleepPrompt()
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

    private fun stopFormalMonitoringForExperiment() {
        stopForegroundMonitor()
        detectionJob?.cancel()
        detectionJob = null
        cameraJob?.cancel()
        cameraJob = null
        protectionJob?.cancel()
        protectionJob = null
        triggered.set(false)
        synchronized(cameraWindowStateLock) {
            cameraWindowAcceptingFrames = false
            cameraWindowId++
            resetOpenEyeConfirmationLocked()
        }
        unregisterMotionSensor("正式保护已关闭", "实验页仍持有服务")
        running.value = false
        updateNotification("识别实验运行中")
        if (lifecycleRequests.hasExperimentHolders()) startExperimentCamera()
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
        fun attachObserver() {
            experimentObserverAttached = true
            lastExperimentBitmapCaptureAtElapsedMs = 0L
            experimentRecognition.value = null
            if (!running.value && lifecycleRequests.hasExperimentHolders()) {
                startExperimentCamera()
            }
        }
        fun detachObserver() {
            experimentObserverAttached = false
            experimentRecognition.value = null
        }
    }

    override fun onBind(intent: Intent): IBinder? {
        super.onBind(intent)
        SleepMateLog.addCritical(
            this,
            "保护服务 onBind；instance=${System.identityHashCode(this)}；pid=${Process.myPid()}；action=${intent.action}；实例创建后=${SystemClock.elapsedRealtime() - serviceCreatedAtElapsed}毫秒；已有启动命令=$lastStartId"
        )
        return experimentBinder
    }

    override fun onUnbind(intent: Intent): Boolean {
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

        private fun isProtectionDesired(context: Context): Boolean {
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
        private const val ACTION_EXPERIMENT_START = "com.sleepmate.app.EXPERIMENT_START"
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
                // An experiment holder can attach to the already-running formal
                // service. Delivering ACTION_EXPERIMENT_START to that instance
                // would replace its protection notification with experiment text
                // and take the experiment-only early return in onStartCommand().
                if (action == ACTION_EXPERIMENT_START && running.value && !lifecycleRequests.isStopPending()) return@withLock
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

        fun acquireExperiment(context: Context, token: String) {
            val shouldStartService = lifecycleRequests.withLock {
                val added = lifecycleRequests.acquireExperimentHolder(token)
                added && (activeInstance == null || lifecycleRequests.isStopPending())
            }
            if (shouldStartService) {
                try {
                    val action = if (lifecycleRequests.isStopPending() || !isProtectionDesired(context)) {
                        ACTION_EXPERIMENT_START
                    } else ACTION_RECOVER
                    requestServiceStart(context, action)
                } catch (error: Exception) {
                    lifecycleRequests.releaseExperimentHolder(token)
                    throw error
                }
            }
        }

        fun releaseExperiment(context: Context, token: String) {
            lifecycleRequests.withLock {
                lifecycleRequests.releaseExperimentHolder(token)
                val protectionStillDesired = isProtectionDesired(context) && !lifecycleRequests.isStopPending()
                if (!lifecycleRequests.shouldKeepService(protectionStillDesired)) {
                    // Serialize stopService with a later acquire. A new page that
                    // arrives while Android is processing this stop sees the gate
                    // and reissues an experiment start instead of binding a dying service.
                    lifecycleRequests.markStopPending()
                    lifecycleRequests.clear()
                    context.stopService(Intent(context, ProtectionService::class.java))
                }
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
                        if (lifecycleRequests.hasExperimentHolders()) {
                            val service = activeInstance
                            if (service != null) {
                                service.stopFormalMonitoringForExperiment()
                            } else {
                                requestServiceStart(context, ACTION_EXPERIMENT_START)
                            }
                        } else {
                            context.stopService(Intent(context, ProtectionService::class.java))
                        }
                    } catch (error: Exception) {
                        lifecycleRequests.clearStopPending()
                        Log.e(TAG, "Unable to stop protection service", error)
                        throw error
                    }
                    // When neither formal protection nor an experiment holder
                    // retains the service, the shared ID may still hold an ordinary
                    // recovery notice and can be cleared. Otherwise the foreground
                    // service still owns this ID and its ongoing notification.
                    if (!running.value && !lifecycleRequests.hasExperimentHolders()) {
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
