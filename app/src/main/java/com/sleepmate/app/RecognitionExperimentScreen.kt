package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Handler
import android.os.Looper
import android.app.Activity
import android.app.Application
import android.os.Bundle
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.TotalCaptureResult
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.compose.foundation.Image
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextOverflow
import androidx.core.content.ContextCompat
import androidx.activity.ComponentActivity
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference


private data class LiveFaceOverlay(
    val faceNumber: Int,
    val isTarget: Boolean,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val accepted: Boolean,
    val leftEye: Pair<Float, Float>?,
    val rightEye: Pair<Float, Float>?,
    val leftEyeOpenProbability: Float?,
    val rightEyeOpenProbability: Float?,
    val eyeLineAngleDegrees: Float?,
    val stale: Boolean = false
)

@androidx.annotation.OptIn(markerClass = [ExperimentalCamera2Interop::class])
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun RecognitionExperimentScreen(
    activity: ComponentActivity,
    protectionRunning: Boolean,
    cameraGranted: Boolean,
    onRequestCamera: () -> Unit,
    onBack: () -> Unit
) {
    // Read configuration so a device rotation recomposes this screen and rebinds CameraX.
    @Suppress("UNUSED_VARIABLE")
    val currentConfiguration = LocalConfiguration.current
    val displayRotation = activity.windowManager.defaultDisplay.rotation
    var liveFrame by remember { mutableStateOf<Bitmap?>(null) }
    var liveOverlays by remember { mutableStateOf(emptyList<LiveFaceOverlay>()) }
    var liveFrameWidth by remember { mutableStateOf(1) }
    var liveFrameHeight by remember { mutableStateOf(1) }
    var liveDiagnostic by remember { mutableStateOf("等待正式识别管道的首个分析帧……") }
    var exposureDiagnostic by remember { mutableStateOf("曝光反馈初始化中……") }
    var cameraReady by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("") }
    // Keep page and diagnostic viewport scroll states stable across per-frame updates.
    val experimentPageScrollState = rememberScrollState()
    val liveDiagnosticVerticalScrollState = rememberScrollState()
    DisposableEffect(activity, cameraGranted, protectionRunning, displayRotation) {
        var provider: ProcessCameraProvider? = null
        var boundAnalysis: ImageAnalysis? = null
        var exposureController: CameraExposureController? = null
        val disposed = AtomicBoolean(false)
        // The global CameraX provider future may outlive this Compose effect.
        // Store the Activity-capturing continuation behind a clearable reference
        // so disposal releases it even if provider initialization never completes.
        val providerInitCallbackRef = AtomicReference<(() -> Unit)?>(null)
        val mainHandler = Handler(Looper.getMainLooper())
        // Compose may still be drawing a just-replaced Bitmap. Retire display
        // images after two UI frames instead of leaking every preview forever
        // or recycling memory while a draw pass can still reference it.
        val retiredDisplayBitmaps = java.util.Collections.newSetFromMap(
            java.util.IdentityHashMap<Bitmap, Boolean>()
        )
        fun recycleDisplayBitmap(bitmap: Bitmap?) {
            try {
                bitmap?.takeIf { !it.isRecycled }?.recycle()
            } catch (_: Throwable) {
                // One failed native recycle must not block other display resources.
            }
        }
        fun scheduleDisplayBitmapFallback(bitmap: Bitmap) {
            val posted = runCatching {
                mainHandler.postDelayed({
                    retiredDisplayBitmaps.remove(bitmap)
                    recycleDisplayBitmap(bitmap)
                }, 500L)
            }.getOrDefault(false)
            if (!posted) {
                retiredDisplayBitmaps.remove(bitmap)
                recycleDisplayBitmap(bitmap)
            }
        }
        fun retireDisplayBitmap(bitmap: Bitmap?) {
            if (bitmap == null || bitmap.isRecycled) return
            retiredDisplayBitmaps.add(bitmap)
            val choreographer = try {
                android.view.Choreographer.getInstance()
            } catch (_: Throwable) {
                null
            }
            if (choreographer == null) {
                scheduleDisplayBitmapFallback(bitmap)
                return
            }
            var framesRemaining = 2
            val callback = object : android.view.Choreographer.FrameCallback {
                override fun doFrame(frameTimeNanos: Long) {
                    if (disposed.get()) return
                    framesRemaining--
                    if (framesRemaining > 0) {
                        try {
                            choreographer.postFrameCallback(this)
                        } catch (_: Throwable) {
                            scheduleDisplayBitmapFallback(bitmap)
                        }
                    } else {
                        retiredDisplayBitmaps.remove(bitmap)
                        recycleDisplayBitmap(bitmap)
                    }
                }
            }
            try {
                choreographer.postFrameCallback(callback)
            } catch (_: Throwable) {
                scheduleDisplayBitmapFallback(bitmap)
            }
        }
        val inFlight = AtomicInteger(0)
        // Admission and disposal must share one lock: otherwise onDispose can
        // observe zero in-flight frames and close the detector just before an
        // analyzer callback registers its frame.
        val frameAdmissionLock = Any()
        // Permit at most one asynchronous ML Kit frame per experiment session.
        val detectInFlight = AtomicBoolean(false)
        val detectorClosed = AtomicBoolean(false)
        val analyzerDetached = AtomicBoolean(true)
        val activityDestroyed = AtomicBoolean(false)
        val activityDestroyCleanupScheduled = AtomicBoolean(false)
        val analysisExecutorShutdown = AtomicBoolean(false)
        var applicationLifecycleCallbacks: Application.ActivityLifecycleCallbacks? = null
        val analysisExecutor = if (cameraGranted && !protectionRunning) Executors.newSingleThreadExecutor() else null
        // A task can complete after onDispose shuts down the analyzer executor.
        // Fall back to the task-completion thread so its frame owner always runs.
        val detectionCompletionExecutor = java.util.concurrent.Executor { command ->
            try {
                analysisExecutor?.execute(command) ?: command.run()
            } catch (_: Throwable) {
                command.run()
            }
        }
        var detector: SharedMlKitDetectionCore? = null
        val lastPreviewUpdate = AtomicLong(0L)
        var lastStableOverlays = emptyList<LiveFaceOverlay>()
        var lastStableOverlayAtNanos = 0L
        cameraReady = false

        fun finishIfDrained() {
            val shouldClose = synchronized(frameAdmissionLock) {
                disposed.get() && inFlight.get() == 0 &&
                    detectorClosed.compareAndSet(false, true)
            }
            if (shouldClose) {
                // A failure in one owned-resource shutdown must not prevent the
                // remaining independent resources from being released.
                runCatching { detector?.close() }
            }
            // Never stop the analyzer executor while a bound ImageAnalysis may
            // still deliver frames. If both explicit detach paths fail, retain
            // it until the Activity lifecycle reaches DESTROYED.
            if (disposed.get() && inFlight.get() == 0 &&
                (analyzerDetached.get() || activityDestroyed.get()) &&
                analysisExecutorShutdown.compareAndSet(false, true)
            ) {
                runCatching { analysisExecutor?.shutdown() }
            }
        }
        fun handleActivityDestroyedAfterDispatch() {
            if (!activityDestroyCleanupScheduled.compareAndSet(false, true)) return
            // Wait until LifecycleRegistry has delivered ON_DESTROY to CameraX's
            // own observers before treating Activity destruction as an analyzer
            // detach boundary. A queued analyzer callback still needs its executor.
            val posted = runCatching {
                Handler(Looper.getMainLooper()).post {
                    activityDestroyed.set(true)
                    applicationLifecycleCallbacks?.let { callbacks ->
                        runCatching { activity.application.unregisterActivityLifecycleCallbacks(callbacks) }
                        applicationLifecycleCallbacks = null
                    }
                    if (provider != null &&
                        runCatching { provider?.unbindAll() }.isSuccess
                    ) {
                        analyzerDetached.set(true)
                    }
                    finishIfDrained()
                }
            }.getOrDefault(false)
            if (!posted) activityDestroyCleanupScheduled.set(false)
        }

        fun tryBeginFrame(): Boolean = synchronized(frameAdmissionLock) {
            if (disposed.get() || !detectInFlight.compareAndSet(false, true)
            ) {
                false
            } else {
                inFlight.incrementAndGet()
                true
            }
        }

        if (cameraGranted && !protectionRunning && analysisExecutor != null) {
            detector = try {
                SharedMlKitDetectionCore(
                    activity.applicationContext,
                    detectionProfile = MlKitDetectionProfile.FORMAL_MONITORING
                )
            } catch (error: Exception) {
                status = "人脸识别器初始化失败：" + error.javaClass.simpleName + "：" +
                    (error.message ?: "未知错误")
                liveDiagnostic = status
                null
            }
            val activeCore = detector
            if (activeCore != null) {
                try {
                    val future = ProcessCameraProvider.getInstance(activity)
                    providerInitCallbackRef.set {
                        if (!disposed.get()) {
                            try {
                        provider = future.get()
                        val targetRotation = displayRotation
                        val analysisBuilder = ImageAnalysis.Builder()
                            .setTargetRotation(targetRotation)
                            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        Camera2Interop.Extender(analysisBuilder).setSessionCaptureCallback(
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
                        val analysis = analysisBuilder.build()
                        analysis.setAnalyzer(analysisExecutor) { proxy ->
                            // Match formal monitoring: sample untouched camera exposure first;
                            // exposure feedback failure must not suppress face recognition.
                            try {
                                exposureController?.onImageFrame(proxy)
                            } catch (error: Throwable) {
                                if (error is Error) throw error
                                runCatching {
                                    ContextCompat.getMainExecutor(activity).execute {
                                        if (!disposed.get()) {
                                            exposureDiagnostic = "曝光反馈暂不可用：${error.javaClass.simpleName}"
                                        }
                                    }
                                }
                            }
                            if (!tryBeginFrame()) {
                                runCatching { proxy.close() }
                                return@setAnalyzer
                            }

                            var ownedBitmap: Bitmap? = null
                            val frameFinished = AtomicBoolean(false)
                            fun finishFrame() {
                                if (!frameFinished.compareAndSet(false, true)) return
                                try {
                                    ownedBitmap?.takeIf { !it.isRecycled }?.let { bitmap ->
                                        runCatching { bitmap.recycle() }
                                    }
                                    ownedBitmap = null
                                } finally {
                                    runCatching { proxy.close() }
                                    detectInFlight.set(false)
                                    inFlight.decrementAndGet()
                                    finishIfDrained()
                                }
                            }

                            try {
                                // This Bitmap is display-only. The sole inference below
                                // consumes the original CameraX MediaImage through the same
                                // formal entry point as ProtectionService.
                                val rawDisplayBitmap = proxy.toBitmap()
                                val displayBitmap = try {
                                    normalizeCameraFrame(rawDisplayBitmap, proxy.imageInfo.rotationDegrees)
                                        .also { normalized ->
                                            if (normalized !== rawDisplayBitmap && !rawDisplayBitmap.isRecycled) {
                                                rawDisplayBitmap.recycle()
                                            }
                                        }
                                } catch (error: Throwable) {
                                    if (!rawDisplayBitmap.isRecycled) rawDisplayBitmap.recycle()
                                    throw error
                                }
                                ownedBitmap = displayBitmap

                                val formalSubmission = activeCore.detectFormalFrame(proxy)
                                formalSubmission.task.addOnCompleteListener(detectionCompletionExecutor) { completed ->
                                    try {
                                        if (disposed.get()) {
                                            if (completed.isSuccessful) {
                                                completed.result.bitmap?.takeIf {
                                                    it !== displayBitmap && !it.isRecycled
                                                }?.let { runCatching { it.recycle() } }
                                            }
                                            return@addOnCompleteListener
                                        }
                                        if (!completed.isSuccessful) {
                                            throw completed.exception
                                                ?: IllegalStateException("Formal ML Kit detection failed")
                                        }

                                        val recognizedFrame = completed.result
                                        val recoveredDisplayBitmap = recognizedFrame.bitmap
                                        val frameBitmap = if (
                                            recoveredDisplayBitmap != null &&
                                            recoveredDisplayBitmap !== displayBitmap
                                        ) {
                                            if (!displayBitmap.isRecycled) displayBitmap.recycle()
                                            ownedBitmap = recoveredDisplayBitmap
                                            recoveredDisplayBitmap
                                        } else {
                                            displayBitmap
                                        }
                                        val detection = recognizedFrame.detection
                                        val faces = detection.faces
                                        val validation = recognizedFrame.validation
                                        val targetIndex = recognizedFrame.targetIndex

                                        val overlays = faces.mapIndexed { index, face ->
                                            val pose = detection.poseData.getOrNull(index)
                                            fun normalizedEyePoint(point: MlKitFacePoint?): Pair<Float, Float>? {
                                                if (point == null || !point.x.isFinite() || !point.y.isFinite()) return null
                                                if (point.x !in 0f..frameBitmap.width.toFloat() ||
                                                    point.y !in 0f..frameBitmap.height.toFloat()
                                                ) return null
                                                return (point.x / frameBitmap.width) to (point.y / frameBitmap.height)
                                            }
                                            // MlKitFaceBox.keypoints keeps the shared convention:
                                            // index 0 = right eye, index 1 = left eye. These are
                                            // single Landmark centers when Contours are disabled.
                                            val rightEye = normalizedEyePoint(face.keypoints.getOrNull(0))
                                            val leftEye = normalizedEyePoint(face.keypoints.getOrNull(1))
                                            val eyeLineAngle = pose?.eyeLineAngleDegrees
                                                ?.takeIf { it.isFinite() && leftEye != null && rightEye != null }
                                            LiveFaceOverlay(
                                                faceNumber = index + 1,
                                                isTarget = index == targetIndex,
                                                left = face.left / frameBitmap.width,
                                                top = face.top / frameBitmap.height,
                                                right = face.right / frameBitmap.width,
                                                bottom = face.bottom / frameBitmap.height,
                                                accepted = index in validation.acceptedIndexes,
                                                leftEye = leftEye,
                                                rightEye = rightEye,
                                                leftEyeOpenProbability = face.leftEyeOpenProbability
                                                    ?.takeIf { it.isFinite() && it in 0f..1f },
                                                rightEyeOpenProbability = face.rightEyeOpenProbability
                                                    ?.takeIf { it.isFinite() && it in 0f..1f },
                                                eyeLineAngleDegrees = eyeLineAngle
                                            )
                                        }

                                        // Formal monitoring selects targets by validated face box;
                                        // contour availability is not an acceptance requirement.
                                        val nowNanos = System.nanoTime()
                                        val currentAcceptedOverlays = overlays.filter { it.accepted }
                                        if (currentAcceptedOverlays.isNotEmpty()) {
                                            lastStableOverlays = currentAcceptedOverlays
                                            lastStableOverlayAtNanos = nowNanos
                                        }
                                        // Show every face returned by the one formal inference.
                                        // The selected target is highlighted; other detected faces
                                        // remain visible so an empty contour list cannot hide detection.
                                        val displayOverlays = when {
                                            overlays.isNotEmpty() -> overlays
                                            lastStableOverlays.isNotEmpty() &&
                                                nowNanos - lastStableOverlayAtNanos <= 400_000_000L ->
                                                lastStableOverlays.map { it.copy(stale = true) }
                                            else -> emptyList()
                                        }

                                        val quality = recognizedFrame.quality
                                        val leftProbabilityText = quality.leftEyeProbability
                                            ?.let { String.format(Locale.US, "%.2f", it) } ?: "--"
                                        val rightProbabilityText = quality.rightEyeProbability
                                            ?.let { String.format(Locale.US, "%.2f", it) } ?: "--"
                                        val validationDetails = if (validation.candidates.isEmpty()) {
                                            "无检测人脸"
                                        } else validation.candidates.joinToString("\n") { candidate ->
                                            "Face ${candidate.index + 1}：" +
                                                if (candidate.accepted) "通过"
                                                else "未通过（${candidate.rejectionReason ?: "未知原因"}）"
                                        }
                                        val diagnostic = String.format(
                                            Locale.US,
                                            "人脸数量：%d\n合格人脸：%d\n目标编号：%s\n左眼概率：%s\n右眼概率：%s\n恢复旋转：%+d°\n探测次数：%d\n检测耗时：%.1f ms\n帧状态：%s\n目标状态：%s",
                                            quality.faceCount,
                                            quality.acceptedFaceCount,
                                            targetIndex?.let { "F${it + 1}" } ?: "--",
                                            leftProbabilityText,
                                            rightProbabilityText,
                                            detection.recoveryRotationDegrees,
                                            detection.recoveryAttempts,
                                            detection.elapsedNanos / 1_000_000.0,
                                            quality.frameState,
                                            if (recognizedFrame.targetFace != null) "已锁定" else "未锁定"
                                        ) + "\n未知原因：${quality.unknownCause ?: "无"}" +
                                            "\n正式管道：CameraX MediaImage → ML Kit 正式配置 → 共用人脸校验与目标跟踪" +
                                            "\nCameraX rotationDegrees：${proxy.imageInfo.rotationDegrees}°；显示帧：${frameBitmap.width}×${frameBitmap.height}" +
                                            "\n人脸校验：\n${validationDetails}" +
                                            (detection.errorMessage?.let { "\n检测异常：$it" } ?: "") +
                                            (recognizedFrame.validationErrorMessage?.let { "\n校验异常：$it" } ?: "") +
                                            "\n本页只映像正式识别结果，不执行睡眠判定"

                                        val now = android.os.SystemClock.elapsedRealtime()
                                        if (now - lastPreviewUpdate.get() >= 250L) {
                                            lastPreviewUpdate.set(now)
                                            val preview = scaleLivePreview(frameBitmap, 960)
                                            if (preview !== frameBitmap && !frameBitmap.isRecycled) frameBitmap.recycle()
                                            ownedBitmap = null
                                            ContextCompat.getMainExecutor(activity).execute {
                                                if (disposed.get()) {
                                                    runCatching { if (!preview.isRecycled) preview.recycle() }
                                                    return@execute
                                                }
                                                val previousLiveFrame = liveFrame
                                                liveFrame = preview
                                                retireDisplayBitmap(previousLiveFrame)
                                                liveFrameWidth = preview.width
                                                liveFrameHeight = preview.height
                                                liveOverlays = displayOverlays
                                                liveDiagnostic = diagnostic
                                            }
                                        } else {
                                            if (!frameBitmap.isRecycled) frameBitmap.recycle()
                                            ownedBitmap = null
                                            ContextCompat.getMainExecutor(activity).execute {
                                                if (!disposed.get()) {
                                                    liveOverlays = displayOverlays
                                                    liveDiagnostic = diagnostic
                                                }
                                            }
                                        }
                                    } catch (error: Throwable) {
                                        ContextCompat.getMainExecutor(activity).execute {
                                            if (!disposed.get()) {
                                                liveDiagnostic = "正式识别失败：${error.javaClass.simpleName}：${error.message ?: "未知错误"}"
                                            }
                                        }
                                        if (error is Error) throw error
                                    } finally {
                                        finishFrame()
                                    }
                                }
                            } catch (error: Throwable) {
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) {
                                        liveDiagnostic = "正式识别帧处理失败：${error.javaClass.simpleName}：${error.message ?: "未知错误"}"
                                    }
                                }
                                finishFrame()
                                if (error is Error) throw error
                            }
                        }
                        // Publish use-case ownership before binding: if CameraX
                        // throws after partially attaching a use case, onDispose still
                        // has the exact instances needed for targeted cleanup.
                        boundAnalysis = analysis
                        analyzerDetached.set(false)
                        val boundCamera = provider!!.bindToLifecycle(
                            activity, CameraSelector.DEFAULT_FRONT_CAMERA, analysis
                        )
                        exposureController = CameraExposureController(boundCamera, analysisExecutor) { message ->
                            ContextCompat.getMainExecutor(activity).execute {
                                if (!disposed.get()) exposureDiagnostic = message
                            }
                        }
                        cameraReady = true
                        status = "正式识别映像已就绪：与保护服务共用 MediaImage 分析入口（仅展示，不做睡眠判定）"
                    } catch (error: Exception) {
                        status = "摄像头启动失败：" + error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
                        liveDiagnostic = status
                    }
                        }
                    }
                    try {
                        future.addListener({
                            providerInitCallbackRef.getAndSet(null)?.invoke()
                        }, ContextCompat.getMainExecutor(activity))
                    } catch (error: Throwable) {
                        providerInitCallbackRef.set(null)
                        throw error
                    }
                } catch (error: Exception) {
                    status = "摄像头服务初始化请求失败：" +
                        error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
                    liveDiagnostic = status
                }
            }
        }

        onDispose {
            // Prevent any callback from registering new work after disposal
            // has committed. Already admitted frames remain counted until their
            // completion callbacks release their resources.
            synchronized(frameAdmissionLock) { disposed.set(true) }
            providerInitCallbackRef.set(null)
            runCatching { exposureController?.close() }
            exposureController = null
            // Analyzer detachment and provider unbinding are independent cleanup
            // steps. A failed clearAnalyzer must never skip unbind or executor drain.
            val analyzerClearSucceeded = if (boundAnalysis == null) {
                true
            } else {
                runCatching { boundAnalysis?.clearAnalyzer() }.isSuccess
            }
            if (analyzerClearSucceeded) analyzerDetached.set(true)

            val useCases = listOfNotNull(boundAnalysis)
            var unbindSucceeded = useCases.isEmpty()
            if (useCases.isNotEmpty()) {
                unbindSucceeded = runCatching {
                    val activeProvider = provider
                        ?: throw IllegalStateException("Camera provider reference is unavailable during experiment disposal")
                    activeProvider.unbind(*useCases.toTypedArray())
                }.isSuccess
            }
            if (!unbindSucceeded && provider != null) {
                // A failed targeted unbind must not leave the preview/use cases
                // attached to the Activity while the experiment page is gone.
                unbindSucceeded = runCatching { provider?.unbindAll() }.isSuccess
            }
            if (unbindSucceeded) analyzerDetached.set(true)

            if (!unbindSucceeded) {
                // If CameraX rejects both detach attempts, keep the analyzer executor
                // alive until Activity destruction so late ImageProxy callbacks can close.
                lateinit var cleanupObserver: LifecycleEventObserver
                cleanupObserver = LifecycleEventObserver { owner, event ->
                    if (event == Lifecycle.Event.ON_DESTROY) {
                        owner.lifecycle.removeObserver(cleanupObserver)
                        handleActivityDestroyedAfterDispatch()
                    }
                }
                val observerRegistered = runCatching {
                    activity.lifecycle.addObserver(cleanupObserver)
                }.isSuccess
                if (!observerRegistered) {
                    // Independent fallback when Lifecycle observer registration fails.
                    val callbacks = object : Application.ActivityLifecycleCallbacks {
                        override fun onActivityCreated(activity: Activity, savedInstanceState: Bundle?) = Unit
                        override fun onActivityStarted(activity: Activity) = Unit
                        override fun onActivityResumed(activity: Activity) = Unit
                        override fun onActivityPaused(activity: Activity) = Unit
                        override fun onActivityStopped(activity: Activity) = Unit
                        override fun onActivitySaveInstanceState(activity: Activity, outState: Bundle) = Unit
                        override fun onActivityDestroyed(destroyedActivity: Activity) {
                            if (destroyedActivity === activity) {
                                handleActivityDestroyedAfterDispatch()
                            }
                        }
                    }
                    val callbacksRegistered = runCatching {
                        activity.application.registerActivityLifecycleCallbacks(callbacks)
                    }.isSuccess
                    if (callbacksRegistered) {
                        applicationLifecycleCallbacks = callbacks
                    }
                }
                if (activity.lifecycle.currentState == Lifecycle.State.DESTROYED) {
                    activity.lifecycle.removeObserver(cleanupObserver)
                    handleActivityDestroyedAfterDispatch()
                }
            }
            boundAnalysis = null
            // Clear Compose references on disposal; do not recycle bitmaps that may
            // still be referenced by an in-progress Compose draw pass.
            retiredDisplayBitmaps.addAll(listOfNotNull(liveFrame))
            liveFrame = null
            // Compose is disposed now; give any already-submitted render work a
            // short grace period, then release every display bitmap still owned.
            val finalDisplayCleanup = Runnable {
                retiredDisplayBitmaps.toList().forEach { recycleDisplayBitmap(it) }
                retiredDisplayBitmaps.clear()
            }
            if (!runCatching { mainHandler.postDelayed(finalDisplayCleanup, 500L) }.getOrDefault(false)) {
                finalDisplayCleanup.run()
            }
            liveOverlays = emptyList()
            cameraReady = false
            finishIfDrained()
        }
    }
    Column(
        Modifier.fillMaxSize().verticalScroll(experimentPageScrollState).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text("识别监视（正式管道）", style = MaterialTheme.typography.titleLarge)
            Spacer(Modifier.weight(1f))
            TextButton(onClick = onBack) { Text("返回") }
        }

        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                when {
                    protectionRunning -> Text(
                        "正式保护正在运行。请先在首页主动停止保护，再进入实验；实验不会替你停止正式保护。",
                        color = MaterialTheme.colorScheme.error
                    )
                    !cameraGranted -> {
                        Text("需要摄像头权限才能运行实时识别。")
                        Button(onClick = onRequestCamera) { Text("授权摄像头") }
                    }
                    else -> {
                        val currentFrame = liveFrame
                        if (currentFrame != null) {
                            Text("正式分析画面（人脸框、双眼 Landmark 与倾角）", style = MaterialTheme.typography.labelMedium)
                            Box(Modifier.fillMaxWidth().height(280.dp)) {
                                Image(
                                    bitmap = currentFrame.asImageBitmap(),
                                    contentDescription = "最近一次摄像头分析帧及正式人脸检测框",
                                    contentScale = ContentScale.Fit,
                                    modifier = Modifier.fillMaxSize()
                                )
                                LiveFaceOverlayCanvas(
                                    faces = liveOverlays,
                                    frameWidth = liveFrameWidth,
                                    frameHeight = liveFrameHeight,
                                    modifier = Modifier.fillMaxSize()
                                )
                                if (liveOverlays.isEmpty()) {
                                    Text(
                                        "当前帧未检测到人脸",
                                        modifier = Modifier.align(Alignment.TopCenter).padding(8.dp),
                                        color = MaterialTheme.colorScheme.error,
                                        style = MaterialTheme.typography.labelMedium
                                    )
                                }
                            }
                            Text(
                                "框颜色：黄色=当前目标；绿色=通过校验；红色=未通过；灰色=上一帧短暂保留。",
                                modifier = Modifier.fillMaxWidth(),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            Text(
                                "眼睛标记：黄色=左眼 Landmark；紫红色=右眼 Landmark；青色连线旁显示双眼倾角。",
                                modifier = Modifier.fillMaxWidth(),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        } else {
                            Text("等待首个正式分析帧……")
                        }
                        // Frame diagnostics change frequently and can vary in line count. Keep them in a
                        // bounded, independently scrollable viewport so they cannot resize the page and
                        // pull the outer parameter/page scroll position upward on every camera update.
                        Column(
                            Modifier.fillMaxWidth().height(220.dp)
                                .verticalScroll(liveDiagnosticVerticalScrollState),
                            verticalArrangement = Arrangement.spacedBy(3.dp)
                        ) {
                            FlowRow(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                                verticalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                liveDiagnostic.lineSequence().filter { it.isNotBlank() }.forEach { line ->
                                    val separator = line.indexOf('：')
                                    val isCompactParameter = separator > 0 && line.length <= 34
                                    if (isCompactParameter) {
                                        Row(
                                            modifier = Modifier.widthIn(max = 360.dp),
                                            verticalAlignment = Alignment.CenterVertically
                                        ) {
                                            Text(
                                                line.substring(0, separator + 1),
                                                style = MaterialTheme.typography.bodySmall,
                                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                                softWrap = false
                                            )
                                            Text(
                                                line.substring(separator + 1).trimStart(),
                                                style = MaterialTheme.typography.bodySmall,
                                                fontFamily = FontFamily.Monospace,
                                                softWrap = true
                                            )
                                        }
                                    } else if (separator > 0) {
                                        Row(
                                            Modifier.fillMaxWidth(),
                                            verticalAlignment = Alignment.Top
                                        ) {
                                            Text(
                                                line.substring(0, separator + 1),
                                                modifier = Modifier.width(120.dp),
                                                style = MaterialTheme.typography.bodySmall,
                                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                                softWrap = false
                                            )
                                            Text(
                                                line.substring(separator + 1).trimStart(),
                                                modifier = Modifier.weight(1f),
                                                style = MaterialTheme.typography.bodySmall,
                                                fontFamily = FontFamily.Monospace,
                                                softWrap = true
                                            )
                                        }
                                    } else {
                                        Text(
                                            line,
                                            modifier = Modifier.fillMaxWidth(),
                                            style = MaterialTheme.typography.bodySmall,
                                            fontFamily = FontFamily.Monospace,
                                            softWrap = true
                                        )
                                    }
                                }
                            }
                        }
                        Row(
                            Modifier.fillMaxWidth().heightIn(min = 64.dp),
                            verticalAlignment = Alignment.Top
                        ) {
                            Text(
                                "曝光反馈：",
                                modifier = Modifier.width(96.dp),
                                maxLines = 1,
                                softWrap = false,
                                style = MaterialTheme.typography.bodySmall
                            )
                            Text(
                                exposureDiagnostic,
                                modifier = Modifier.weight(1f),
                                maxLines = 3,
                                softWrap = true,
                                overflow = TextOverflow.Ellipsis,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        Text(
                            status,
                            modifier = Modifier.fillMaxWidth().height(24.dp),
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Ellipsis,
                            style = MaterialTheme.typography.bodySmall
                        )
                    }
                }
            }
        }

    }

}

internal data class EyeOutlineSize(val halfWidth: Float, val halfHeight: Float)

internal fun estimateEyeOutlineSize(interocularDistance: Float): EyeOutlineSize? {
    if (!interocularDistance.isFinite() || interocularDistance <= 0f) return null
    // A restrained geometric cue, not a measured eyelid boundary.
    return EyeOutlineSize(
        halfWidth = interocularDistance * 0.18f,
        halfHeight = interocularDistance * 0.065f
    )
}

@Composable
private fun LiveFaceOverlayCanvas(
    faces: List<LiveFaceOverlay>,
    frameWidth: Int,
    frameHeight: Int,
    modifier: Modifier = Modifier
) {
    Canvas(modifier) {
        if (faces.isEmpty() || frameWidth <= 0 || frameHeight <= 0 ||
            size.width <= 0f || size.height <= 0f
        ) return@Canvas
        val canvas = drawContext.canvas.nativeCanvas
        val scale = minOf(size.width / frameWidth, size.height / frameHeight)
        val offsetX = (size.width - frameWidth * scale) * 0.5f
        val offsetY = (size.height - frameHeight * scale) * 0.5f
        val save = canvas.save()
        canvas.translate(offsetX, offsetY)
        canvas.scale(scale, scale)

        val facePaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            style = android.graphics.Paint.Style.STROKE
            strokeWidth = 5f
        }
        val eyeLinePaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            style = android.graphics.Paint.Style.STROKE
            strokeWidth = 3.5f
        }
        val eyePointPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            style = android.graphics.Paint.Style.FILL
        }
        val eyeOutlinePaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            style = android.graphics.Paint.Style.STROKE
            strokeWidth = 2.5f
            strokeCap = android.graphics.Paint.Cap.ROUND
            strokeJoin = android.graphics.Paint.Join.ROUND
        }
        val eyeOutlinePath = android.graphics.Path()
        val labelPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            style = android.graphics.Paint.Style.FILL
            textSize = 34f
            typeface = android.graphics.Typeface.create(
                android.graphics.Typeface.DEFAULT, android.graphics.Typeface.BOLD
            )
        }
        faces.forEach { face ->
            val alpha = if (face.stale) 115 else 255
            facePaint.color = when {
                face.stale -> android.graphics.Color.LTGRAY
                face.isTarget -> android.graphics.Color.YELLOW
                face.accepted -> android.graphics.Color.GREEN
                else -> android.graphics.Color.RED
            }
            facePaint.alpha = alpha
            val left = face.left * frameWidth
            val top = face.top * frameHeight
            val right = face.right * frameWidth
            val bottom = face.bottom * frameHeight
            canvas.drawRect(left, top, right, bottom, facePaint)
            labelPaint.color = facePaint.color
            labelPaint.alpha = alpha
            val label = when {
                face.stale -> "F${face.faceNumber} · 上一帧"
                face.isTarget -> "F${face.faceNumber} · 目标"
                face.accepted -> "F${face.faceNumber} · 合格"
                else -> "F${face.faceNumber} · 未通过"
            }
            canvas.drawText(label, left, (top - 10f).coerceAtLeast(34f), labelPaint)
            val leftEye = face.leftEye?.let { it.first * frameWidth to it.second * frameHeight }
            val rightEye = face.rightEye?.let { it.first * frameWidth to it.second * frameHeight }
            if (leftEye != null && rightEye != null) {
                eyeLinePaint.color = android.graphics.Color.CYAN
                eyeLinePaint.alpha = alpha
                canvas.drawLine(leftEye.first, leftEye.second, rightEye.first, rightEye.second, eyeLinePaint)
                val dx = rightEye.first - leftEye.first
                val dy = rightEye.second - leftEye.second
                val interocularDistance = kotlin.math.hypot(dx.toDouble(), dy.toDouble()).toFloat()
                val outlineSize = estimateEyeOutlineSize(interocularDistance)
                if (outlineSize != null) {
                    val rotationDegrees = Math.toDegrees(kotlin.math.atan2(dy.toDouble(), dx.toDouble())).toFloat()
                    eyeOutlinePaint.color = android.graphics.Color.WHITE
                    eyeOutlinePaint.alpha = alpha
                    listOf(leftEye, rightEye).forEach { eye ->
                        val eyeSave = canvas.save()
                        canvas.rotate(rotationDegrees, eye.first, eye.second)
                        val rx = outlineSize.halfWidth
                        val ry = outlineSize.halfHeight
                        eyeOutlinePath.reset()
                        eyeOutlinePath.moveTo(eye.first - rx, eye.second)
                        eyeOutlinePath.cubicTo(
                            eye.first - rx * 0.45f, eye.second - ry * 1.15f,
                            eye.first + rx * 0.45f, eye.second - ry * 1.15f,
                            eye.first + rx, eye.second
                        )
                        eyeOutlinePath.cubicTo(
                            eye.first + rx * 0.45f, eye.second + ry * 1.15f,
                            eye.first - rx * 0.45f, eye.second + ry * 1.15f,
                            eye.first - rx, eye.second
                        )
                        eyeOutlinePath.close()
                        canvas.drawPath(eyeOutlinePath, eyeOutlinePaint)
                        canvas.restoreToCount(eyeSave)
                    }
                }
                val centerX = (leftEye.first + rightEye.first) * 0.5f
                val centerY = (leftEye.second + rightEye.second) * 0.5f
                face.eyeLineAngleDegrees?.let { angle ->
                    labelPaint.color = android.graphics.Color.CYAN
                    labelPaint.alpha = alpha
                    canvas.drawText(
                        String.format(Locale.US, "%.1f°", angle),
                        centerX + 10f,
                        centerY - 12f,
                        labelPaint
                    )
                }
            }
            leftEye?.let { point ->
                eyePointPaint.color = android.graphics.Color.YELLOW
                eyePointPaint.alpha = alpha
                canvas.drawCircle(point.first, point.second, 8f, eyePointPaint)
                face.leftEyeOpenProbability?.let { probability ->
                    labelPaint.color = android.graphics.Color.YELLOW
                    labelPaint.alpha = alpha
                    labelPaint.textAlign = android.graphics.Paint.Align.CENTER
                    canvas.drawText(
                        String.format(Locale.US, "L %.2f", probability),
                        point.first,
                        point.second - 18f,
                        labelPaint
                    )
                }
            }
            rightEye?.let { point ->
                eyePointPaint.color = android.graphics.Color.MAGENTA
                eyePointPaint.alpha = alpha
                canvas.drawCircle(point.first, point.second, 8f, eyePointPaint)
                face.rightEyeOpenProbability?.let { probability ->
                    labelPaint.color = android.graphics.Color.MAGENTA
                    labelPaint.alpha = alpha
                    labelPaint.textAlign = android.graphics.Paint.Align.CENTER
                    canvas.drawText(
                        String.format(Locale.US, "R %.2f", probability),
                        point.first,
                        point.second + 34f,
                        labelPaint
                    )
                }
            }
            labelPaint.textAlign = android.graphics.Paint.Align.LEFT
        }
        canvas.restoreToCount(save)
    }
}

private fun scaleLivePreview(source: Bitmap, maxDimension: Int): Bitmap {
    val largest = maxOf(source.width, source.height)
    if (largest <= maxDimension) return source
    val scale = maxDimension.toFloat() / largest
    val width = (source.width * scale).toInt().coerceAtLeast(1)
    val height = (source.height * scale).toInt().coerceAtLeast(1)
    return Bitmap.createScaledBitmap(source, width, height, true)
}

