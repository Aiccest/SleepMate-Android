package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Handler
import android.os.Looper
import android.app.Activity
import android.app.Application
import android.os.Bundle
import com.google.android.gms.tasks.Task
import com.google.android.gms.tasks.Tasks
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.view.PreviewView
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.TotalCaptureResult
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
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
import androidx.compose.ui.viewinterop.AndroidView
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


/**
 * Do not release an input Bitmap merely because the waiting thread was interrupted.
 * ML Kit may still be reading it; wait for the Task's terminal state, then restore
 * the caller's interrupt flag so cancellation remains observable to its owner.
 */
private fun <T> awaitTaskBeforeReleasingBitmap(task: Task<T>): T {
    var interrupted = false
    try {
        while (true) {
            try {
                return Tasks.await(task)
            } catch (_: InterruptedException) {
                interrupted = true
            }
        }
    } finally {
        if (interrupted) Thread.currentThread().interrupt()
    }
}

private fun formatAbEyeDiagnostics(frame: MlKitRecognizedFrame): String {
    val detection = frame.detection
    val quality = frame.quality
    val accepted = frame.validation.acceptedIndexes.sorted()
    val candidates = accepted.ifEmpty { detection.rawFaces.indices.toList() }
    val details = candidates.joinToString("; ") { index ->
        val pose = detection.poseData.getOrNull(index)
        val face = detection.rawFaces.getOrNull(index)
        val leftContour = pose?.leftEyeContour?.size ?: 0
        val rightContour = pose?.rightEyeContour?.size ?: 0
        val leftProbability = face?.leftEyeOpenProbability
        val rightProbability = face?.rightEyeOpenProbability
        val probabilityText = "${leftProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "--"}/" +
            "${rightProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "--"}"
        "#${index + 1} 轮廓L/R=${leftContour}/${rightContour}点，" +
            "方向=${pose?.uprightOrderReason ?: "无姿态数据"}(${if (pose?.uprightOrderValid == true) "通过" else "未通过"})，" +
            "MLKit原始概率=$probabilityText"
    }.ifEmpty { "无可诊断人脸" }
    val targetText = quality.targetIndex?.let { "#${it + 1}" } ?: "未锁定"
    val cause = when (quality.unknownCause) {
        "TRACKING_NO_TARGET" -> frame.targetSelectionDiagnostic
        "EYE_PROBABILITY_INVALID" -> "已锁定目标，但ML Kit概率缺失或无效"
        "FACE_REJECTED" -> "人脸未通过框校验"
        "NO_FACE" -> "未检测到人脸"
        "VALIDATION_ERROR" -> "人脸校验异常"
        null -> "概率有效"
        else -> quality.unknownCause
    }
    return "目标=$targetText；原因=$cause；跟踪=${frame.targetSelectionDiagnostic}；候选：$details"
}

private data class LiveEyeOverlay(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val contour: List<Pair<Float, Float>>
)

private data class LiveFaceOverlay(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val accepted: Boolean,
    val eyeRegion: LiveEyeOverlay?,
    val leftEye: LiveEyeOverlay?,
    val rightEye: LiveEyeOverlay?,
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
    val cameraPreviewView = remember(activity) {
        PreviewView(activity).apply {
            // TextureView avoids SurfaceView overlay/clipping glitches in a scrolling Compose page.
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            // Preserve aspect ratio rather than stretching/cropping the camera frame.
            scaleType = PreviewView.ScaleType.FIT_CENTER
            isClickable = false
            isFocusable = false
            isFocusableInTouchMode = false
        }
    }
    var liveFrame by remember { mutableStateOf<Bitmap?>(null) }
    var rawSnapshotFrame by remember { mutableStateOf<Bitmap?>(null) }
    var enhancedSnapshotFrame by remember { mutableStateOf<Bitmap?>(null) }
    var snapshotComparisonReport by remember { mutableStateOf<String?>(null) }
    val snapshotRequest = remember(activity) { AtomicBoolean(false) }
    var snapshotPending by remember(activity) { mutableStateOf(false) }
    var liveOverlays by remember { mutableStateOf(emptyList<LiveFaceOverlay>()) }
    var liveFrameWidth by remember { mutableStateOf(1) }
    var liveFrameHeight by remember { mutableStateOf(1) }
    var liveDiagnostic by remember { mutableStateOf("等待实验页摄像头分析帧与 ML Kit 结果……") }
    var exposureDiagnostic by remember { mutableStateOf("曝光反馈初始化中……") }
    var cameraReady by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("") }
    // Keep page and diagnostic viewport scroll states stable across per-frame updates.
    val experimentPageScrollState = rememberScrollState()
    val liveDiagnosticVerticalScrollState = rememberScrollState()
    DisposableEffect(activity, cameraGranted, protectionRunning, displayRotation) {
        var provider: ProcessCameraProvider? = null
        var boundAnalysis: ImageAnalysis? = null
        var boundPreview: Preview? = null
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
        val comparisonInFlight = AtomicBoolean(false)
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
        val comparisonExecutor = if (cameraGranted && !protectionRunning) Executors.newSingleThreadExecutor() else null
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
                runCatching { comparisonExecutor?.shutdown() }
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
            if (disposed.get() || comparisonInFlight.get() ||
                !detectInFlight.compareAndSet(false, true)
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
                    detectionProfile = MlKitDetectionProfile.EXPERIMENT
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
                        val preview = Preview.Builder()
                            .setTargetRotation(targetRotation)
                            .build()
                        preview.setSurfaceProvider(cameraPreviewView.surfaceProvider)
                        analysis.setAnalyzer(analysisExecutor) { proxy ->
                            // Keep raw-frame exposure feedback current even when this frame
                            // is skipped because the previous ML Kit request is still active.
                            try {
                                exposureController?.onImageFrame(proxy)
                            } catch (error: Exception) {
                                runCatching { proxy.close() }
                                return@setAnalyzer
                            } catch (error: OutOfMemoryError) {
                                runCatching { proxy.close() }
                                return@setAnalyzer
                            } catch (error: Throwable) {
                                runCatching { proxy.close() }
                                if (error is Error) throw error
                                return@setAnalyzer
                            }
                            if (!tryBeginFrame()) {
                                runCatching { proxy.close() }
                                return@setAnalyzer
                            }
                            var ownedBitmap: Bitmap? = null
                            var ownedRawSnapshot: Bitmap? = null
                            var ownedEnhancedSnapshot: Bitmap? = null
                            var rawComparisonTask: Task<MlKitRecognizedFrame>? = null
                            var enhancedComparisonTask: Task<MlKitRecognizedFrame>? = null
                            val frameFinished = AtomicBoolean(false)
                            var snapshotWasRequested = false
                            fun finishFrame() {
                                if (!frameFinished.compareAndSet(false, true)) return
                                // Cleanup each owned resource independently. A
                                // failed recycle must not skip proxy closure or
                                // leave the frame permanently counted in-flight.
                                fun recycleOwned(bitmap: Bitmap?) {
                                    try {
                                        bitmap?.takeIf { !it.isRecycled }?.recycle()
                                    } catch (_: Throwable) {
                                        // Continue releasing the remaining frame resources.
                                    }
                                }
                                try {
                                    recycleOwned(ownedBitmap)
                                    ownedBitmap = null
                                    recycleOwned(ownedRawSnapshot)
                                    ownedRawSnapshot = null
                                    recycleOwned(ownedEnhancedSnapshot)
                                    ownedEnhancedSnapshot = null
                                } finally {
                                    runCatching { proxy.close() }
                                    detectInFlight.set(false)
                                    inFlight.decrementAndGet()
                                    finishIfDrained()
                                    if (snapshotWasRequested) {
                                        runCatching {
                                            ContextCompat.getMainExecutor(activity).execute {
                                                if (!disposed.get() && !comparisonInFlight.get()) {
                                                    snapshotPending = snapshotRequest.get()
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            try {
                                // Submit one prepared frame at a time. Frames arriving while
                                // ML Kit is active are closed instead of building a stale queue.
                                val includeRawSnapshot = snapshotRequest.getAndSet(false)
                                snapshotWasRequested = includeRawSnapshot
                                val preparedFrame = SharedMlKitDetectionCore.prepareCameraFrame(
                                    proxy,
                                    includeRawSnapshot = includeRawSnapshot,
                                    enableEnhancement = true
                                )
                                val cameraOrientedBitmap = preparedFrame.bitmap
                                ownedBitmap = cameraOrientedBitmap
                                preparedFrame.rawSnapshotBitmap?.let { raw ->
                                    ownedRawSnapshot = raw
                                    ownedEnhancedSnapshot = cameraOrientedBitmap.copy(Bitmap.Config.ARGB_8888, false)

                                    // Preserve the same-frame inputs; do not launch extra inference before live recognition.
                                }
                                activeCore.detectAndValidateAsync(cameraOrientedBitmap)
                                    .addOnCompleteListener(detectionCompletionExecutor) { completed ->
                                        try {
                                            if (disposed.get()) {
                                                if (completed.isSuccessful) {
                                                    val completedBitmap = completed.result.bitmap
                                                    if (completedBitmap !== cameraOrientedBitmap) {
                                                        runCatching {
                                                            if (!completedBitmap.isRecycled) completedBitmap.recycle()
                                                        }
                                                    }
                                                }
                                                return@addOnCompleteListener
                                            }
                                            if (!completed.isSuccessful) {
                                                throw completed.exception
                                                    ?: IllegalStateException("Shared ML Kit detection failed")
                                            }
                                            val recognizedFrame = completed.result
                                            // A/B inference is deferred until the live result is complete.
                                            val comparisonReport = ""
                                            val uprightBitmap = requireNotNull(recognizedFrame.bitmap) {
                                                "Recognition experiment requires its prepared Bitmap frame"
                                            }
                                            if (uprightBitmap !== cameraOrientedBitmap &&
                                                !cameraOrientedBitmap.isRecycled
                                            ) cameraOrientedBitmap.recycle()
                                            ownedBitmap = uprightBitmap

                                            val detection = recognizedFrame.detection
                                            val faces = detection.faces
                                            val validation = recognizedFrame.validation
                                            val targetIndex = recognizedFrame.targetIndex
                                            val target = recognizedFrame.targetFace
                                            val orientationDiagnosticIndex = targetIndex ?: detection.poseData.indices.firstOrNull { index ->
                                                detection.poseData[index].leftEyeContour.size >= 6 &&
                                                    detection.poseData[index].rightEyeContour.size >= 6
                                            }
            
                                            val overlays = faces.mapIndexed { index, face ->
                                                val pose = detection.poseData.getOrNull(index)
                                                fun eyeOverlay(points: List<MlKitFacePoint>): LiveEyeOverlay? {
                                                    if (points.size < 4 || points.any { !it.x.isFinite() || !it.y.isFinite() }) return null
                                                    val minX = points.minOf { it.x }.coerceIn(0f, uprightBitmap.width.toFloat())
                                                    val maxX = points.maxOf { it.x }.coerceIn(0f, uprightBitmap.width.toFloat())
                                                    val minY = points.minOf { it.y }.coerceIn(0f, uprightBitmap.height.toFloat())
                                                    val maxY = points.maxOf { it.y }.coerceIn(0f, uprightBitmap.height.toFloat())
                                                    if (maxX - minX < 2f || maxY - minY < 2f) return null
                                                    return LiveEyeOverlay(
                                                        minX / uprightBitmap.width, minY / uprightBitmap.height,
                                                        maxX / uprightBitmap.width, maxY / uprightBitmap.height,
                                                        points.map { (it.x / uprightBitmap.width) to (it.y / uprightBitmap.height) }
                                                    )
                                                }
                                                val leftEye = eyeOverlay(pose?.leftEyeContour.orEmpty())
                                                val rightEye = eyeOverlay(pose?.rightEyeContour.orEmpty())
                                                val allEyePoints = pose?.let { it.leftEyeContour + it.rightEyeContour }.orEmpty()
                                                val eyeRegion = if (leftEye != null && rightEye != null && allEyePoints.isNotEmpty()) {
                                                    val corners = listOf(
                                                        allEyePoints.minOf { it.x } to allEyePoints.minOf { it.y },
                                                        allEyePoints.maxOf { it.x } to allEyePoints.minOf { it.y },
                                                        allEyePoints.maxOf { it.x } to allEyePoints.maxOf { it.y },
                                                        allEyePoints.minOf { it.x } to allEyePoints.maxOf { it.y }
                                                    ).map { (x, y) -> (x / uprightBitmap.width) to (y / uprightBitmap.height) }
                                                    LiveEyeOverlay(
                                                        corners.minOf { it.first }, corners.minOf { it.second },
                                                        corners.maxOf { it.first }, corners.maxOf { it.second }, corners
                                                    )
                                                } else null
                                                LiveFaceOverlay(
                                                    face.left / uprightBitmap.width,
                                                    face.top / uprightBitmap.height,
                                                    face.right / uprightBitmap.width,
                                                    face.bottom / uprightBitmap.height,
                                                    index in validation.acceptedIndexes && pose?.uprightOrderValid == true,
                                                    eyeRegion, leftEye, rightEye
                                                )
                                            }
                                            // Keep the overlay tied to the same uniquely selected, complete-eye target.
                                            val targetOverlay = targetIndex?.let { overlays.getOrNull(it) }
                                                ?.takeIf { it.accepted }
                                            val nowNanos = System.nanoTime()
                                            val currentValidOverlays = targetOverlay?.let { listOf(it) }.orEmpty()
                                            if (currentValidOverlays.isNotEmpty()) {
                                                lastStableOverlays = currentValidOverlays
                                                lastStableOverlayAtNanos = nowNanos
                                            }
                                            val displayOverlays = when {
                                                targetOverlay != null -> listOf(targetOverlay)
                                                lastStableOverlays.isNotEmpty() &&
                                                    nowNanos - lastStableOverlayAtNanos <= 400_000_000L ->
                                                    lastStableOverlays.map { it.copy(stale = true) }
                                                else -> emptyList()
                                            }
            
                                            val completePair = orientationDiagnosticIndex?.let { index ->
                                                val pose = detection.poseData.getOrNull(index)
                                                pose != null && pose.leftEyeContour.size >= 6 &&
                                                    pose.rightEyeContour.size >= 6
                                            } == true
                                            val targetRoll = orientationDiagnosticIndex?.let { detection.poseData.getOrNull(it)?.eulerZDegrees }
                                            val rejectedCount = validation.candidates.size - validation.acceptedIndexes.size
                                            val validationDetails = if (validation.candidates.isEmpty()) {
                                                "无检测人脸"
                                            } else validation.candidates.joinToString("\n") { candidate ->
                                                val name = "Face ${candidate.index + 1}"
                                                if (candidate.accepted) name + "：通过"
                                                else name + "：未通过（" + (candidate.rejectionReason ?: "未知原因") + "）"
                                            }
                                            val leftProbabilityText = recognizedFrame.quality.leftEyeProbability
                                                ?.let { String.format(Locale.US, "%4.2f", it) } ?: "  --"
                                            val rightProbabilityText = recognizedFrame.quality.rightEyeProbability
                                                ?.let { String.format(Locale.US, "%4.2f", it) } ?: "  --"
                                            val diagnosticSummary = String.format(
                                                Locale.US,
                                                "人脸数量：%d\n合格人脸：%d\n目标编号：%s\n左眼概率：%s\n右眼概率：%s\n恢复旋转：%+d°\n探测次数：%d\n检测耗时：%.1f ms\n帧状态：%s\n目标状态：%s",
                                                recognizedFrame.quality.faceCount,
                                                recognizedFrame.quality.acceptedFaceCount,
                                                targetIndex?.let { "F${it + 1}" } ?: "--",
                                                leftProbabilityText.trim(),
                                                rightProbabilityText.trim(),
                                                detection.recoveryRotationDegrees,
                                                detection.recoveryAttempts,
                                                detection.elapsedNanos / 1_000_000.0,
                                                recognizedFrame.quality.frameState,
                                                if (target != null) "已锁定" else "未锁定"
                                            )
                                            val diagnostic =
                                                diagnosticSummary + "\n" +
                                                "共同检测核心输入：Gamma + CLAHE → CameraX rotationDegrees 手机方向校正 → 异步 ML Kit 姿态恢复" +
                                                "\nCameraX targetRotation ${targetRotation}" +
                                                "\nCameraX rotationDegrees：${proxy.imageInfo.rotationDegrees}°；校正后尺寸：${cameraOrientedBitmap.width}×${cameraOrientedBitmap.height}" +
                                                "\n统一质量统计：拒绝人脸 ${recognizedFrame.quality.rejectedFaceCount}" +
                                                "；未知原因 ${recognizedFrame.quality.unknownCause ?: "无"}" +
                                                "\n人脸校验：\n${validationDetails}" +
                                                "\n人脸方向恢复：双眼完整：${completePair}；残余 roll：${targetRoll?.let { String.format(Locale.US, "%.1f°", it) } ?: "无"}" +
                                                "\n五官方向：${targetIndex?.let { "通过" } ?: detection.poseData.indices.firstOrNull { index -> detection.poseData[index].leftEyeContour.size >= 6 && detection.poseData[index].rightEyeContour.size >= 6 }?.let { detection.poseData[it].uprightOrderReason + "（拒绝锁定）" } ?: "无法验证：缺少完整双眼或关键点"}" +
                                                "\n双眼连线倾角：${orientationDiagnosticIndex?.let { detection.poseData[it].eyeLineAngleDegrees }?.let { String.format(Locale.US, "%.1f°", it) } ?: "无"}" +
                                                "；鼻部中心：${orientationDiagnosticIndex?.let { detection.poseData[it].noseCenter }?.let { "(${it.x.toInt()},${it.y.toInt()})" } ?: "无"}" +
                                                "；嘴部中心：${orientationDiagnosticIndex?.let { detection.poseData[it].mouthCenter }?.let { "(${it.x.toInt()},${it.y.toInt()})" } ?: "无"}" +
                                                "\n稳定目标脸：${if (target != null) "Face ${targetIndex!! + 1} 已通过五官方向校验" else "尚未锁定：人脸框/双眼完整不代表五官方向正确"}" +
                                                "\n恢复规则：原图优先；先试 ±90°；仍不可靠才试斜角/180°；成功后锁定；失效后至少 700ms 才重搜" +
                                                "" +
                                                (detection.errorMessage?.let { "\n检测异常：${it}" } ?: "") +
                                    (recognizedFrame.validationErrorMessage?.let { "\n校验异常：${it}" } ?: "") +
                                                "\n实验页与正式监测共用 SharedMlKitDetectionCore；本页仅展示结果，睡眠判定规则不变"
            
                                            if (ownedRawSnapshot != null && ownedEnhancedSnapshot != null) {
                                                val rawPair = ownedRawSnapshot!!
                                                val enhancedPair = ownedEnhancedSnapshot!!
                                                ownedRawSnapshot = null
                                                ownedEnhancedSnapshot = null
                                                var rawDisplay: Bitmap? = null
                                                var enhancedDisplay: Bitmap? = null
                                                try {
                                                    rawDisplay = rawPair.copy(Bitmap.Config.ARGB_8888, false)
                                                    enhancedDisplay = enhancedPair.copy(Bitmap.Config.ARGB_8888, false)
                                                } catch (error: Throwable) {
                                                    rawDisplay?.takeIf { !it.isRecycled }?.recycle()
                                                    enhancedDisplay?.takeIf { !it.isRecycled }?.recycle()
                                                    if (!rawPair.isRecycled) rawPair.recycle()
                                                    if (!enhancedPair.isRecycled) enhancedPair.recycle()
                                                    throw error
                                                }
                                                val rawDisplayFrame = rawDisplay!!
                                                val enhancedDisplayFrame = enhancedDisplay!!
                                                comparisonInFlight.set(true)
                                                try {
                                                    ContextCompat.getMainExecutor(activity).execute {
                                                        if (disposed.get()) {
                                                            rawDisplayFrame.recycle()
                                                            enhancedDisplayFrame.recycle()
                                                        } else {
                                                            val previousRawSnapshot = rawSnapshotFrame
                                                            val previousEnhancedSnapshot = enhancedSnapshotFrame
                                                            rawSnapshotFrame = rawDisplayFrame
                                                            enhancedSnapshotFrame = enhancedDisplayFrame
                                                            retireDisplayBitmap(previousRawSnapshot)
                                                            retireDisplayBitmap(previousEnhancedSnapshot)
                                                            snapshotComparisonReport = "实时识别已完成；正在依次执行 A/B 诊断。"
                                                        }
                                                    }
                                                } catch (error: Throwable) {
                                                    // If the main-thread executor rejects the UI update, neither
                                                    // display copy nor either A/B input has transferred ownership.
                                                    runCatching { if (!rawDisplayFrame.isRecycled) rawDisplayFrame.recycle() }
                                                    runCatching { if (!enhancedDisplayFrame.isRecycled) enhancedDisplayFrame.recycle() }
                                                    runCatching { if (!rawPair.isRecycled) rawPair.recycle() }
                                                    runCatching { if (!enhancedPair.isRecycled) enhancedPair.recycle() }
                                                    throw error
                                                }
                                                try {
                                                    comparisonExecutor?.execute {
                                                    fun describe(frame: MlKitRecognizedFrame): String {
                                                        val bitmap = frame.bitmap
                                                        if (bitmap !== rawPair && bitmap !== enhancedPair && !bitmap.isRecycled) bitmap.recycle()
                                                        return formatAbEyeDiagnostics(frame) +
                                                            "\n质量：人脸${frame.quality.faceCount}，合格${frame.quality.acceptedFaceCount}，拒绝${frame.quality.rejectedFaceCount}，未知=${frame.quality.unknownCause ?: "无"}" +
                                                            "\n旋转恢复：${frame.detection.recoveryRotationDegrees}°；尝试${frame.detection.recoveryAttempts}次"
                                                    }
                                                    var rawReport = "未执行"
                                                    var enhancedReport = "未执行"
                                                    try {
                                                        val rawCore = SharedMlKitDetectionCore(
                                                            activity.applicationContext,
                                                            detectionProfile = MlKitDetectionProfile.EXPERIMENT
                                                        )
                                                        try {
                                                            awaitTaskBeforeReleasingBitmap(rawCore.resetForIndependentComparison())
                                                            rawReport = describe(awaitTaskBeforeReleasingBitmap(rawCore.detectAndValidateAsync(rawPair)))
                                                        } finally {
                                                            rawCore.close()
                                                        }
                                                        val enhancedCore = SharedMlKitDetectionCore(
                                                            activity.applicationContext,
                                                            detectionProfile = MlKitDetectionProfile.EXPERIMENT
                                                        )
                                                        try {
                                                            awaitTaskBeforeReleasingBitmap(enhancedCore.resetForIndependentComparison())
                                                            enhancedReport = describe(awaitTaskBeforeReleasingBitmap(enhancedCore.detectAndValidateAsync(enhancedPair)))
                                                        } finally {
                                                            enhancedCore.close()
                                                        }
                                                    } catch (error: Exception) {
                                                        val failure = "对照异常：${error.javaClass.simpleName}：${error.message ?: "未知错误"}"
                                                        if (rawReport == "未执行") rawReport = failure else enhancedReport = failure
                                                    } finally {
                                                        if (!rawPair.isRecycled) rawPair.recycle()
                                                        if (!enhancedPair.isRecycled) enhancedPair.recycle()
                                                        comparisonInFlight.set(false)
                                                        ContextCompat.getMainExecutor(activity).execute {
                                                            if (!disposed.get()) {
                                                                snapshotComparisonReport = "A 原始图：\n$rawReport\n\nB Gamma + CLAHE：\n$enhancedReport"
                                                                snapshotPending = false
                                                            }
                                                        }
                                                    }
                                                    } ?: run {
                                                        rawPair.recycle()
                                                        enhancedPair.recycle()
                                                        comparisonInFlight.set(false)
                                                    }
                                                } catch (error: Exception) {
                                                    if (!rawPair.isRecycled) rawPair.recycle()
                                                    if (!enhancedPair.isRecycled) enhancedPair.recycle()
                                                    comparisonInFlight.set(false)
                                                    val failure = "A/B 任务提交失败：" + error.javaClass.simpleName +
                                                        "：" + (error.message ?: "未知错误")
                                                    ContextCompat.getMainExecutor(activity).execute {
                                                        if (!disposed.get()) {
                                                            snapshotComparisonReport = failure
                                                            snapshotPending = false
                                                        }
                                                    }
                                                } catch (error: Throwable) {
                                                    runCatching { if (!rawPair.isRecycled) rawPair.recycle() }
                                                    runCatching { if (!enhancedPair.isRecycled) enhancedPair.recycle() }
                                                    comparisonInFlight.set(false)
                                                    if (error is Error) throw error
                                                }
                                            }
                                            val now = android.os.SystemClock.elapsedRealtime()
                                            if (now - lastPreviewUpdate.get() >= 250L) {
                                                lastPreviewUpdate.set(now)
                                                val preview = scaleLivePreview(uprightBitmap, 960)
                                                if (preview !== uprightBitmap) uprightBitmap.recycle()
                                                ownedBitmap = null
                                                try {
                                                    ContextCompat.getMainExecutor(activity).execute {
                                                        if (disposed.get()) {
                                                            // This bitmap was never published to Compose, so it is safe to recycle.
                                                            preview.recycle()
                                                            return@execute
                                                        }
                                                        // Replacing the state drops the previous UI reference. Do not
                                                        // recycle it here because Compose may still be rendering it.
                                                        val previousLiveFrame = liveFrame
                                                        liveFrame = preview
                                                        retireDisplayBitmap(previousLiveFrame)
                                                        liveFrameWidth = preview.width
                                                        liveFrameHeight = preview.height
                                                        liveOverlays = displayOverlays
                                                        liveDiagnostic = diagnostic
                                                    }
                                                } catch (error: Throwable) {
                                                    // Rejected main-thread dispatch means Compose never took ownership.
                                                    runCatching { if (!preview.isRecycled) preview.recycle() }
                                                    throw error
                                                }
                                            } else {
                                                uprightBitmap.recycle()
                                                ownedBitmap = null
                                                ContextCompat.getMainExecutor(activity).execute {
                                                    if (!disposed.get()) {
                                                        liveDiagnostic = diagnostic
                                                    }
                                                }
                                            }
            
                                        } catch (error: Exception) {
                                            val message = "实验页图像识别失败：" + error.javaClass.simpleName +
                                                "：" + (error.message ?: "未知错误")
                                            ContextCompat.getMainExecutor(activity).execute {
                                                if (!disposed.get()) exposureDiagnostic = message
                                            }
                                        } catch (error: OutOfMemoryError) {
                                            val message = "实验页图像内存不足：" + (error.message ?: "OutOfMemoryError")
                                            ContextCompat.getMainExecutor(activity).execute {
                                                if (!disposed.get()) liveDiagnostic = message
                                            }
                                        } finally {
                                            finishFrame()
                                        }
                                    }
                            } catch (error: Exception) {
                                val message = "实验页图像识别失败：" + error.javaClass.simpleName +
                                    "：" + (error.message ?: "未知错误")
                                try {
                                    ContextCompat.getMainExecutor(activity).execute {
                                        if (!disposed.get()) liveDiagnostic = message
                                    }
                                } finally {
                                    // A rejected UI dispatch must not strand the ImageProxy,
                                    // prepared bitmaps, or the session's in-flight reference.
                                    finishFrame()
                                }
                            } catch (error: OutOfMemoryError) {
                                val message = "实验页图像内存不足：" + (error.message ?: "OutOfMemoryError")
                                try {
                                    ContextCompat.getMainExecutor(activity).execute {
                                        if (!disposed.get()) liveDiagnostic = message
                                    }
                                } finally {
                                    finishFrame()
                                }
                            } catch (error: Throwable) {
                                try {
                                    ContextCompat.getMainExecutor(activity).execute {
                                        if (!disposed.get()) {
                                            liveDiagnostic = "实验页图像处理异常：" +
                                                error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
                                        }
                                    }
                                } finally {
                                    finishFrame()
                                }
                                if (error is Error) throw error
                            }
                        }
                        // Publish use-case ownership before binding: if CameraX
                        // throws after partially attaching a use case, onDispose still
                        // has the exact instances needed for targeted cleanup.
                        boundPreview = preview
                        boundAnalysis = analysis
                        analyzerDetached.set(false)
                        val boundCamera = provider!!.bindToLifecycle(
                            activity, CameraSelector.DEFAULT_FRONT_CAMERA, preview, analysis
                        )
                        exposureController = CameraExposureController(boundCamera, analysisExecutor) { message ->
                            ContextCompat.getMainExecutor(activity).execute {
                                if (!disposed.get()) exposureDiagnostic = message
                            }
                        }
                        cameraReady = true
                        status = "实验摄像头已就绪：共用正式监测的识别核心与自动曝光反馈"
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

            val useCases = listOfNotNull(boundPreview, boundAnalysis)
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
            boundPreview = null
            boundAnalysis = null
            // Clear Compose references on disposal; do not recycle bitmaps that may
            // still be referenced by an in-progress Compose draw pass.
            retiredDisplayBitmaps.addAll(
                listOfNotNull(liveFrame, rawSnapshotFrame, enhancedSnapshotFrame)
            )
            liveFrame = null
            rawSnapshotFrame = null
            enhancedSnapshotFrame = null
            // Compose is disposed now; give any already-submitted render work a
            // short grace period, then release every display bitmap still owned.
            val finalDisplayCleanup = Runnable {
                retiredDisplayBitmaps.toList().forEach { recycleDisplayBitmap(it) }
                retiredDisplayBitmaps.clear()
            }
            if (!runCatching { mainHandler.postDelayed(finalDisplayCleanup, 500L) }.getOrDefault(false)) {
                finalDisplayCleanup.run()
            }
            snapshotComparisonReport = null
            snapshotRequest.set(false)
            snapshotPending = false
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
            Text("图像识别实验", style = MaterialTheme.typography.titleLarge)
            Spacer(Modifier.weight(1f))
            TextButton(onClick = onBack) { Text("返回") }
        }

        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("实时摄像头识别", style = MaterialTheme.typography.titleMedium)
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
                        // CameraX Preview runs independently of ImageAnalysis/ML Kit.
                        // The large view therefore stays live even while detection is busy.
                        AndroidView(
                            factory = { cameraPreviewView },
                            modifier = Modifier.fillMaxWidth().height(220.dp)
                        )
                        Text("独立摄像头预览（不等待 ML Kit）", style = MaterialTheme.typography.labelMedium)
                        Button(
                            onClick = {
                                if (snapshotRequest.compareAndSet(false, true)) {
                                    snapshotPending = true
                                    snapshotComparisonReport = "等待下一帧：将对同一帧原图 A 与增强图 B 分别执行检测。"
                                    liveDiagnostic = "已请求同帧 A/B 检测；等待下一张分析帧……"
                                }
                            },
                            enabled = cameraReady && !snapshotPending
                        ) { Text(if (snapshotPending) "正在执行 A/B 检测对照……" else "同帧原图 / 增强图 A/B 检测") }
                        val rawPairFrame = rawSnapshotFrame
                        val enhancedPairFrame = enhancedSnapshotFrame
                        if (rawPairFrame != null && enhancedPairFrame != null) {
                            Text("同一帧 A/B 对照（已统一方向与尺寸）", style = MaterialTheme.typography.labelMedium)
                            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                Column(Modifier.weight(1f)) {
                                    Text("原始 YUV 转 Bitmap", style = MaterialTheme.typography.labelSmall)
                                    Image(
                                        bitmap = rawPairFrame.asImageBitmap(),
                                        contentDescription = "同帧原始图像",
                                        contentScale = ContentScale.Fit,
                                        modifier = Modifier.fillMaxWidth().height(120.dp)
                                    )
                                }
                                Column(Modifier.weight(1f)) {
                                    Text("Gamma + CLAHE 增强", style = MaterialTheme.typography.labelSmall)
                                    Image(
                                        bitmap = enhancedPairFrame.asImageBitmap(),
                                        contentDescription = "同帧增强图像",
                                        contentScale = ContentScale.Fit,
                                        modifier = Modifier.fillMaxWidth().height(120.dp)
                                    )
                                }
                            }
                        }
                        snapshotComparisonReport?.let { report ->
                            Text(report, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        val currentFrame = liveFrame
                        if (currentFrame != null) {
                            Text("最近一次识别分析帧（含检测轮廓）", style = MaterialTheme.typography.labelMedium)
                            Box(Modifier.fillMaxWidth().height(180.dp)) {
                                Image(
                                    bitmap = currentFrame.asImageBitmap(),
                                    contentDescription = "最近一次摄像头分析帧及识别轮廓",
                                    contentScale = ContentScale.Fit,
                                    modifier = Modifier.fillMaxSize()
                                )
                                LiveFaceOverlayCanvas(
                                    faces = liveOverlays,
                                    frameWidth = liveFrameWidth,
                                    frameHeight = liveFrameHeight,
                                    modifier = Modifier.fillMaxSize()
                                )
                            }
                        } else {
                            Text("等待首个识别结果；上方摄像头预览不受检测等待影响。")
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
            strokeWidth = 1.5f
        }
        val contourPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            style = android.graphics.Paint.Style.STROKE
            strokeWidth = 1.2f
        }
        fun drawContour(roi: LiveEyeOverlay, color: Int, alpha: Int) {
            if (roi.contour.size < 3) return
            contourPaint.color = color
            contourPaint.alpha = alpha
            val path = android.graphics.Path().apply {
                moveTo(roi.contour.first().first * frameWidth, roi.contour.first().second * frameHeight)
                roi.contour.drop(1).forEach { point ->
                    lineTo(point.first * frameWidth, point.second * frameHeight)
                }
                close()
            }
            canvas.drawPath(path, contourPaint)
        }
        faces.forEach { face ->
            val alpha = if (face.stale) 115 else 255
            facePaint.color = if (face.stale) android.graphics.Color.LTGRAY
                else if (face.accepted) android.graphics.Color.GREEN else android.graphics.Color.RED
            facePaint.alpha = alpha
            canvas.drawRect(
                face.left * frameWidth, face.top * frameHeight,
                face.right * frameWidth, face.bottom * frameHeight, facePaint
            )
            face.eyeRegion?.let { drawContour(it, android.graphics.Color.CYAN, alpha) }
            face.leftEye?.let { drawContour(it, android.graphics.Color.YELLOW, alpha) }
            face.rightEye?.let { drawContour(it, android.graphics.Color.MAGENTA, alpha) }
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

