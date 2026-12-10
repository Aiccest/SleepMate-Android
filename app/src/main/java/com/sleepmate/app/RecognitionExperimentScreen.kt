package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.Matrix
import android.view.OrientationEventListener
import android.view.Surface
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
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
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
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
import androidx.core.content.ContextCompat
import androidx.activity.ComponentActivity
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicInteger
import com.google.android.gms.tasks.Tasks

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

@OptIn(ExperimentalCamera2Interop::class)
@Composable
internal fun RecognitionExperimentScreen(
    activity: ComponentActivity,
    protectionRunning: Boolean,
    cameraGranted: Boolean,
    onRequestCamera: () -> Unit,
    onBack: () -> Unit
) {
    val deviceOrientation = LocalConfiguration.current.orientation
    // Match ProtectionService's fixed CameraX target rotation so both callers
    // receive the same ImageProxy.rotationDegrees for the same sensor frame.
    val displayRotation = Surface.ROTATION_0
    var sensorOrientation by remember(activity) { mutableStateOf(OrientationEventListener.ORIENTATION_UNKNOWN) }

    // Use the phone's physical orientation sensor to choose CameraX's target rotation.
    // CameraX then combines this target rotation with the front camera's sensor mounting angle.
    DisposableEffect(activity) {
        val listener = object : OrientationEventListener(activity) {
            override fun onOrientationChanged(orientation: Int) {
                if (orientation == ORIENTATION_UNKNOWN) return
                sensorOrientation = orientation
                // Sensor orientation is diagnostic only; targetRotation stays fixed
                // to match the formal monitoring camera pipeline.
            }
        }
        if (listener.canDetectOrientation()) listener.enable()
        onDispose { listener.disable() }
    }
    var liveFrame by remember { mutableStateOf<Bitmap?>(null) }
    var liveOverlays by remember { mutableStateOf(emptyList<LiveFaceOverlay>()) }
    var liveFrameWidth by remember { mutableStateOf(1) }
    var liveFrameHeight by remember { mutableStateOf(1) }
    var liveDiagnostic by remember { mutableStateOf("等待实验页摄像头分析帧与 ML Kit 结果……") }
    var comparisonDiagnostic by remember { mutableStateOf("同帧 A/B 对照：等待采集") }
    var exposureDiagnostic by remember { mutableStateOf("曝光反馈初始化中……") }
    var cameraReady by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("") }
    DisposableEffect(activity, cameraGranted, protectionRunning, deviceOrientation, displayRotation) {
        var provider: ProcessCameraProvider? = null
        var boundAnalysis: ImageAnalysis? = null
        var exposureController: CameraExposureController? = null
        val disposed = AtomicBoolean(false)
        val inFlight = AtomicInteger(0)
        val pairInFlight = AtomicBoolean(false)
        val detectorClosed = AtomicBoolean(false)
        val analysisExecutor = if (cameraGranted && !protectionRunning) Executors.newSingleThreadExecutor() else null
        var rawDetector: SharedMlKitDetectionCore? = null
        var enhancedDetector: SharedMlKitDetectionCore? = null
        val pairedFrames = AtomicLong(0L)
        val failedPairs = AtomicLong(0L)
        val rawFaceFrames = AtomicLong(0L)
        val enhancedFaceFrames = AtomicLong(0L)
        val rawCompleteEyeFrames = AtomicLong(0L)
        val enhancedCompleteEyeFrames = AtomicLong(0L)
        val rawTargetFrames = AtomicLong(0L)
        val enhancedTargetFrames = AtomicLong(0L)
        val lastPreviewUpdate = AtomicLong(0L)
        var lastStableOverlays = emptyList<LiveFaceOverlay>()
        var lastStableOverlayAtNanos = 0L
        cameraReady = false

        fun finishIfDrained() {
            if (disposed.get() && inFlight.get() == 0) {
                if (detectorClosed.compareAndSet(false, true)) {
                    rawDetector?.let { activeCore -> runCatching { activeCore.close() } }
                    enhancedDetector?.let { activeCore -> runCatching { activeCore.close() } }
                }
                analysisExecutor?.shutdown()
            }
        }

        if (cameraGranted && !protectionRunning && analysisExecutor != null) {
            try {
                rawDetector = SharedMlKitDetectionCore(activity.applicationContext)
                enhancedDetector = SharedMlKitDetectionCore(activity.applicationContext)
            } catch (error: Exception) {
                status = "A/B 检测器初始化失败：" + error.javaClass.simpleName + "：" +
                    (error.message ?: "未知错误")
                liveDiagnostic = status
                rawDetector?.close()
                enhancedDetector?.close()
                rawDetector = null
                enhancedDetector = null
            }
            val rawCore = rawDetector
            val enhancedCore = enhancedDetector
            if (rawCore != null && enhancedCore != null) {
                val future = ProcessCameraProvider.getInstance(activity)
                future.addListener({
                    if (disposed.get()) return@addListener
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
                            // Keep one paired frame in flight to bound memory and avoid queued comparisons.
                            if (!pairInFlight.compareAndSet(false, true)) {
                                runCatching { proxy.close() }
                                return@setAnalyzer
                            }
                            inFlight.incrementAndGet()
                            val ownedBitmaps = mutableListOf<Bitmap>()
                            val pairedTimestampNs = proxy.imageInfo.timestamp
                            val frameFinished = AtomicBoolean(false)
                            fun finishFrame() {
                                if (!frameFinished.compareAndSet(false, true)) return
                                ownedBitmaps.distinct().forEach { bitmap ->
                                    if (!bitmap.isRecycled) bitmap.recycle()
                                }
                                ownedBitmaps.clear()
                                runCatching { proxy.close() }
                                pairInFlight.set(false)
                                inFlight.decrementAndGet()
                                finishIfDrained()
                            }
                            try {
                                // Match formal monitoring: feed untouched Y-plane luma into
                                // the same automatic exposure controller before enhancement.
                                exposureController?.onImageFrame(proxy)
                                // Both pages submit the same prepared frame to the same
                                // asynchronous recognition core. The analyzer thread is
                                // released immediately; it does not wait for ML Kit.
                                val rawPreparedFrame = SharedMlKitDetectionCore.prepareCameraFrame(
                                    proxy, applyEnhancement = false
                                )
                                val enhancedPreparedFrame = SharedMlKitDetectionCore.prepareCameraFrame(
                                    proxy, applyEnhancement = true
                                )
                                val rawInputBitmap = rawPreparedFrame.bitmap
                                val enhancedInputBitmap = enhancedPreparedFrame.bitmap
                                ownedBitmaps += rawInputBitmap
                                ownedBitmaps += enhancedInputBitmap
                                val rawTask = rawCore.detectAndValidateAsync(rawInputBitmap)
                                val enhancedTask = enhancedCore.detectAndValidateAsync(enhancedInputBitmap)
                                Tasks.whenAllComplete(rawTask, enhancedTask)
                                    .addOnCompleteListener(analysisExecutor) { pairCompleted ->
                                        try {
                                            val rawRecognizedFrame = if (rawTask.isSuccessful) rawTask.result else null
                                            val enhancedRecognizedFrame = if (enhancedTask.isSuccessful) enhancedTask.result else null
                                            rawRecognizedFrame?.let { ownedBitmaps += it.bitmap }
                                            enhancedRecognizedFrame?.let { ownedBitmaps += it.bitmap }
                                            if (rawRecognizedFrame == null || enhancedRecognizedFrame == null) {
                                                val failure = rawTask.exception ?: enhancedTask.exception
                                                throw failure ?: IllegalStateException("A/B ML Kit detection failed")
                                            }
                                            val recognizedFrame = enhancedRecognizedFrame
                                            val rawUprightBitmap = rawRecognizedFrame.bitmap
                                            val uprightBitmap = recognizedFrame.bitmap
                                            val pairCount = pairedFrames.incrementAndGet()
                                            if (rawRecognizedFrame.quality.faceCount > 0) rawFaceFrames.incrementAndGet()
                                            if (recognizedFrame.quality.faceCount > 0) enhancedFaceFrames.incrementAndGet()
                                            fun hasCompleteEyePair(frame: MlKitRecognizedFrame): Boolean =
                                                frame.detection.poseData.any { pose ->
                                                    pose.leftEyeContour.size >= 6 && pose.rightEyeContour.size >= 6
                                                }
                                            if (hasCompleteEyePair(rawRecognizedFrame)) rawCompleteEyeFrames.incrementAndGet()
                                            if (hasCompleteEyePair(recognizedFrame)) enhancedCompleteEyeFrames.incrementAndGet()
                                            if (rawRecognizedFrame.targetIndex != null) rawTargetFrames.incrementAndGet()
                                            if (recognizedFrame.targetIndex != null) enhancedTargetFrames.incrementAndGet()
                                            val rawQuality = rawRecognizedFrame.quality
                                            val enhancedQuality = recognizedFrame.quality
                                            val stats = "同帧 A/B 对照（已配对 $pairCount 帧；时间戳 " + pairedTimestampNs + "ns）" +
                                                "\n原图 A：人脸 " + rawQuality.faceCount + "；合格 " + rawQuality.acceptedFaceCount +
                                                "；双眼完整 " + hasCompleteEyePair(rawRecognizedFrame) + "；目标锁定 " + (rawQuality.targetIndex != null) +
                                                "；眼睛概率 " + (rawQuality.leftEyeProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无") +
                                                "/" + (rawQuality.rightEyeProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无") +
                                                "\n增强 B：人脸 " + enhancedQuality.faceCount + "；合格 " + enhancedQuality.acceptedFaceCount +
                                                "；双眼完整 " + hasCompleteEyePair(recognizedFrame) + "；目标锁定 " + (enhancedQuality.targetIndex != null) +
                                                "；眼睛概率 " + (enhancedQuality.leftEyeProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无") +
                                                "/" + (enhancedQuality.rightEyeProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无") +
                                                "\n累计检出率：A " + rawFaceFrames.get() + "/" + pairCount + "；B " + enhancedFaceFrames.get() + "/" + pairCount +
                                                "\n累计双眼轮廓完整率：A " + rawCompleteEyeFrames.get() + "/" + pairCount +
                                                "；B " + enhancedCompleteEyeFrames.get() + "/" + pairCount +
                                                "\n累计稳定目标锁定率：A " + rawTargetFrames.get() + "/" + pairCount +
                                                "；B " + enhancedTargetFrames.get() + "/" + pairCount +
                                                "\n双路失败配对数：" + failedPairs.get() +
                                                "\n旋转恢复：A " + rawRecognizedFrame.detection.recoveryRotationDegrees + "°/" + rawRecognizedFrame.detection.recoveryAttempts +
                                                " 次；B " + recognizedFrame.detection.recoveryRotationDegrees + "°/" + recognizedFrame.detection.recoveryAttempts + " 次
                                            ContextCompat.getMainExecutor(activity).execute {
                                                if (!disposed.get()) comparisonDiagnostic = stats
                                            }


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
                                                overlays.isEmpty() && lastStableOverlays.isNotEmpty() &&
                                                    nowNanos - lastStableOverlayAtNanos <= 300_000_000L ->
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
                                            val diagnostic =
                                                "增强组 B：Gamma + CLAHE → CameraX rotationDegrees 手机方向校正 → 异步 ML Kit 姿态恢复" +
                                                "\n手机方向：屏幕配置 ${deviceOrientation}；传感器角度 ${sensorOrientation}°；targetRotation ${targetRotation}" +
                                                "\nCameraX rotationDegrees：${proxy.imageInfo.rotationDegrees}°；校正后尺寸：${cameraOrientedBitmap.width}×${cameraOrientedBitmap.height}" +
                                                "\n统一质量统计：人脸 ${recognizedFrame.quality.faceCount}；合格 ${recognizedFrame.quality.acceptedFaceCount}；拒绝 ${recognizedFrame.quality.rejectedFaceCount}；逐帧状态 ${recognizedFrame.quality.frameState}" +
                                                "；未知原因 ${recognizedFrame.quality.unknownCause ?: "无"}；双眼概率 ${recognizedFrame.quality.leftEyeProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无"}/${recognizedFrame.quality.rightEyeProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无"}" +
                                                "\n人脸校验：\n${validationDetails}" +
                                                "\n人脸方向恢复：额外旋转 ${detection.recoveryRotationDegrees}°；本次探测 ${detection.recoveryAttempts} 次" +
                                                "；双眼完整：${completePair}；残余 roll：${targetRoll?.let { String.format(Locale.US, "%.1f°", it) } ?: "无"}" +
                                                "\n五官方向：${targetIndex?.let { "通过" } ?: detection.poseData.indices.firstOrNull { index -> detection.poseData[index].leftEyeContour.size >= 6 && detection.poseData[index].rightEyeContour.size >= 6 }?.let { detection.poseData[it].uprightOrderReason + "（拒绝锁定）" } ?: "无法验证：缺少完整双眼或关键点"}" +
                                                "\n双眼连线倾角：${orientationDiagnosticIndex?.let { detection.poseData[it].eyeLineAngleDegrees }?.let { String.format(Locale.US, "%.1f°", it) } ?: "无"}" +
                                                "；鼻部中心：${orientationDiagnosticIndex?.let { detection.poseData[it].noseCenter }?.let { "(${it.x.toInt()},${it.y.toInt()})" } ?: "无"}" +
                                                "；嘴部中心：${orientationDiagnosticIndex?.let { detection.poseData[it].mouthCenter }?.let { "(${it.x.toInt()},${it.y.toInt()})" } ?: "无"}" +
                                                "\n稳定目标脸：${if (target != null) "已锁定（Face ${targetIndex!! + 1}）" else "尚未锁定：人脸框/双眼完整不代表五官方向正确"}" +
                                                "\n目标左眼概率：${target?.leftEyeOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无法判断"}" +
                                                "；右眼概率：${target?.rightEyeOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无法判断"}" +
                                                "\n恢复规则：原图优先；先试 ±90°；仍不可靠才试斜角/180°；成功后锁定；失效后至少 700ms 才重搜" +
                                                "\n检测耗时：${String.format(Locale.US, "%.2f ms", detection.elapsedNanos / 1_000_000.0)}" +
                                                (detection.errorMessage?.let { "\n检测异常：${it}" } ?: "") +
                                    (recognizedFrame.validationErrorMessage?.let { "\n校验异常：${it}" } ?: "") +
                                                "\n实验页与正式监测共用 SharedMlKitDetectionCore；本页仅展示结果，睡眠判定规则不变"
            
                                            // Raw output is used for metrics only; release it before preview rendering.
                                            if (rawUprightBitmap !== rawInputBitmap && !rawUprightBitmap.isRecycled) rawUprightBitmap.recycle()
                                            ownedBitmaps.remove(rawUprightBitmap)
                                            if (rawInputBitmap !== rawUprightBitmap && !rawInputBitmap.isRecycled) rawInputBitmap.recycle()
                                            ownedBitmaps.remove(rawInputBitmap)
                                            if (enhancedInputBitmap !== uprightBitmap && !enhancedInputBitmap.isRecycled) enhancedInputBitmap.recycle()
                                            ownedBitmaps.remove(enhancedInputBitmap)
                                            val now = android.os.SystemClock.elapsedRealtime()
                                            if (now - lastPreviewUpdate.get() >= 250L) {
                                                lastPreviewUpdate.set(now)
                                                val preview = scaleLivePreview(uprightBitmap, 960)
                                                if (preview !== uprightBitmap) {
                                                    uprightBitmap.recycle()
                                                    ownedBitmaps.remove(uprightBitmap)
                                                } else {
                                                    ownedBitmaps.remove(uprightBitmap)
                                                }
                                                ContextCompat.getMainExecutor(activity).execute {
                                                    if (disposed.get()) {
                                                        preview.recycle()
                                                        return@execute
                                                    }
                                                    liveFrame = preview
                                                    liveFrameWidth = preview.width
                                                    liveFrameHeight = preview.height
                                                    liveOverlays = displayOverlays
                                                    liveDiagnostic = diagnostic
                                                }
                                            } else {
                                                uprightBitmap.recycle()
                                                ownedBitmaps.remove(uprightBitmap)
                                                ContextCompat.getMainExecutor(activity).execute {
                                                    if (!disposed.get()) {
                                                        liveDiagnostic = diagnostic
                                                    }
                                                }
                                            }
            
                                        } catch (error: Exception) {
                                            val message = "A/B 同帧检测失败：" + error.javaClass.simpleName +
                                                "：" + (error.message ?: "未知错误")
                                            failedPairs.incrementAndGet()
                                            ContextCompat.getMainExecutor(activity).execute {
                                                if (!disposed.get()) comparisonDiagnostic = message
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
                                val message = "A/B 同帧图像准备失败：" + error.javaClass.simpleName +
                                    "：" + (error.message ?: "未知错误")
                                failedPairs.incrementAndGet()
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) comparisonDiagnostic = message
                                }
                                finishFrame()
                            } catch (error: OutOfMemoryError) {
                                val message = "实验页图像内存不足：" + (error.message ?: "OutOfMemoryError")
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) liveDiagnostic = message
                                }
                                finishFrame()
                            }
                        }
                        val boundCamera = provider!!.bindToLifecycle(
                            activity, CameraSelector.DEFAULT_FRONT_CAMERA, analysis
                        )
                        boundAnalysis = analysis
                        exposureController = CameraExposureController(boundCamera, analysisExecutor) { message ->
                            ContextCompat.getMainExecutor(activity).execute {
                                if (!disposed.get()) liveDiagnostic = message
                            }
                        }
                        cameraReady = true
                        status = "实验摄像头已就绪：共用正式监测的识别核心与自动曝光反馈"
                    } catch (error: Exception) {
                        status = "摄像头启动失败：" + error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
                        liveDiagnostic = status
                    }
                }, ContextCompat.getMainExecutor(activity))
            }
        }

        onDispose {
            disposed.set(true)
            exposureController?.close()
            exposureController = null
            boundAnalysis?.let { analysis ->
                analysis.clearAnalyzer()
                runCatching { provider?.unbind(analysis) }
            }
            liveFrame = null
            liveOverlays = emptyList()
            comparisonDiagnostic = "同帧 A/B 对照：摄像头已停止"
            cameraReady = false
            finishIfDrained()
        }
    }
    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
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
                        val currentFrame = liveFrame
                        if (currentFrame != null) {
                            Box(Modifier.fillMaxWidth().height(300.dp)) {
                                Image(
                                    bitmap = currentFrame.asImageBitmap(),
                                    contentDescription = "摄像头实时分析帧预览",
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
                            Box(
                                Modifier.fillMaxWidth().height(300.dp),
                                contentAlignment = Alignment.Center
                            ) { Text("正在获取摄像头分析帧……") }
                        }
                        Text(liveDiagnostic, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        Text(comparisonDiagnostic, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        Text("曝光反馈：$exposureDiagnostic", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        Text(status, style = MaterialTheme.typography.bodySmall)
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

