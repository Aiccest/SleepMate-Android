package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.view.OrientationEventListener
import android.view.Surface
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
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
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.activity.ComponentActivity
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicInteger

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

@Composable
internal fun RecognitionExperimentScreen(
    activity: ComponentActivity,
    protectionRunning: Boolean,
    cameraGranted: Boolean,
    onRequestCamera: () -> Unit,
    onBack: () -> Unit
) {
    val store = remember(activity) { RecognitionExperimentStore(activity) }
    val deviceOrientation = LocalConfiguration.current.orientation
    var displayRotation by remember(activity) { mutableStateOf(activity.windowManager.defaultDisplay.rotation) }
    var sensorOrientation by remember(activity) { mutableStateOf(OrientationEventListener.ORIENTATION_UNKNOWN) }

    // Use the phone's physical orientation sensor to choose CameraX's target rotation.
    // CameraX then combines this target rotation with the front camera's sensor mounting angle.
    DisposableEffect(activity) {
        val listener = object : OrientationEventListener(activity) {
            override fun onOrientationChanged(orientation: Int) {
                if (orientation == ORIENTATION_UNKNOWN) return
                sensorOrientation = orientation
                val rotation = when {
                    orientation >= 315 || orientation < 45 -> Surface.ROTATION_0
                    orientation >= 45 && orientation < 135 -> Surface.ROTATION_270
                    orientation >= 135 && orientation < 225 -> Surface.ROTATION_180
                    else -> Surface.ROTATION_90
                }
                if (displayRotation != rotation) displayRotation = rotation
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
    var cameraReady by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("") }
    DisposableEffect(activity, cameraGranted, protectionRunning, deviceOrientation, displayRotation) {
        var provider: ProcessCameraProvider? = null
        var boundAnalysis: ImageAnalysis? = null
        val disposed = AtomicBoolean(false)
        val inFlight = AtomicInteger(0)
        val detectorClosed = AtomicBoolean(false)
        val analysisExecutor = if (cameraGranted && !protectionRunning) Executors.newSingleThreadExecutor() else null
        var detector: MlKitFaceDetector? = null
        // Keep the Build 645 experiment's 45% visible-area tolerance.
        // Orientation probing itself is isolated inside MlKitFaceDetector.
        val faceValidationEngine = FaceValidationEngine(minimumVisibleAreaRatio = 0.45f)
        val lastPreviewUpdate = AtomicLong(0L)
        var lastStableOverlays = emptyList<LiveFaceOverlay>()
        var lastStableOverlayAtNanos = 0L
        cameraReady = false

        fun finishIfDrained() {
            if (disposed.get() && inFlight.get() == 0) {
                if (detectorClosed.compareAndSet(false, true)) {
                    detector?.let { activeDetector -> runCatching { activeDetector.close() } }
                }
                analysisExecutor?.shutdown()
            }
        }

        if (cameraGranted && !protectionRunning && analysisExecutor != null) {
            detector = try {
                MlKitFaceDetector(activity.applicationContext)
            } catch (error: Exception) {
                status = "人脸识别器初始化失败：" + error.javaClass.simpleName + "：" +
                    (error.message ?: "未知错误")
                liveDiagnostic = status
                null
            }
            val activeDetector = detector
            if (activeDetector != null) {
                val future = ProcessCameraProvider.getInstance(activity)
                future.addListener({
                    if (disposed.get()) return@addListener
                    try {
                        provider = future.get()
                        val targetRotation = displayRotation
                        val analysis = ImageAnalysis.Builder()
                            .setTargetRotation(targetRotation)
                            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                            .build()
                        analysis.setAnalyzer(analysisExecutor) { proxy ->
                            inFlight.incrementAndGet()
                            var ownedBitmap: Bitmap? = null
                            try {
                                // Stage 1: normalize the phone/camera orientation.
                                val rawBitmap = proxy.toBitmap()
                                ownedBitmap = rawBitmap
                                val cameraOrientedBitmap = rotateAnalysisFrame(
                                    rawBitmap, proxy.imageInfo.rotationDegrees
                                )
                                if (cameraOrientedBitmap !== rawBitmap) rawBitmap.recycle()
                                ownedBitmap = cameraOrientedBitmap

                                // Stage 2: detect the person's own in-frame roll.
                                // The detector first tries the normalized source frame,
                                // conditionally probes +/-90, then uses fallback angles
                                // only if a complete upright bilateral pair is not found.
                                val orientedFrame = activeDetector.detectUpright(cameraOrientedBitmap)
                                val uprightBitmap = orientedFrame.bitmap
                                if (uprightBitmap !== cameraOrientedBitmap &&
                                    !cameraOrientedBitmap.isRecycled
                                ) cameraOrientedBitmap.recycle()
                                ownedBitmap = uprightBitmap

                                val detection = orientedFrame.detection
                                val faces = detection.faces
                                val validation = faceValidationEngine.validateMlKitFrameDetailed(
                                    faces, uprightBitmap.width, uprightBitmap.height
                                )
                                val contourTargetIndex = faceValidationEngine.targetMlKitIndexForFrame(
                                    faces,
                                    validation.acceptedIndexes,
                                    detection.poseData,
                                    requireCompleteContours = true
                                )
                                // A face can pass box/eye validation while upside down.
                                // Only expose a stable target after eyes -> nose -> mouth validation.
                                val targetIndex = contourTargetIndex?.takeIf { index ->
                                    detection.poseData.getOrNull(index)?.uprightOrderValid == true
                                }
                                val target = targetIndex?.let { faces.getOrNull(it) }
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
                                    "实验页输入：ImageProxy.toBitmap() → CameraX rotationDegrees 手机方向校正 → 人脸姿态条件恢复" +
                                    "\n手机方向：屏幕配置 ${deviceOrientation}；传感器角度 ${sensorOrientation}°；targetRotation ${targetRotation}" +
                                    "\nCameraX rotationDegrees：${proxy.imageInfo.rotationDegrees}°；校正后尺寸：${cameraOrientedBitmap.width}×${cameraOrientedBitmap.height}" +
                                    "\nML Kit 检测：${detection.faceCount}；合格人脸：${validation.acceptedIndexes.size}；未通过：${rejectedCount}" +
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
                                    "\n本流程仅属于 Build 645 图像识别实验页；正式睡眠监测流程未修改"

                                val now = android.os.SystemClock.elapsedRealtime()
                                if (now - lastPreviewUpdate.get() >= 250L) {
                                    lastPreviewUpdate.set(now)
                                    val preview = scaleExperimentPreview(uprightBitmap, 960)
                                    if (preview !== uprightBitmap) uprightBitmap.recycle()
                                    ownedBitmap = null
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
                                    ownedBitmap = null
                                    ContextCompat.getMainExecutor(activity).execute {
                                        if (!disposed.get()) {
                                            liveDiagnostic = diagnostic
                                        }
                                    }
                                }
                            } catch (error: Exception) {
                                ownedBitmap?.takeIf { !it.isRecycled }?.recycle()
                                ownedBitmap = null
                                val message = "实验页图像识别失败：" + error.javaClass.simpleName +
                                    "：" + (error.message ?: "未知错误")
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) liveDiagnostic = message
                                }
                            } catch (error: OutOfMemoryError) {
                                ownedBitmap?.takeIf { !it.isRecycled }?.recycle()
                                ownedBitmap = null
                                if (captureAttempted || captureRequested.get()) {
                                                            ContextCompat.getMainExecutor(activity).execute { capturing = false }
                                }
                                val message = "实验页图像内存不足：" + (error.message ?: "OutOfMemoryError")
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) liveDiagnostic = message
                                }
                            } finally {
                                ownedBitmap?.takeIf { !it.isRecycled }?.recycle()
                                runCatching { proxy.close() }
                                inFlight.decrementAndGet()
                                finishIfDrained()
                            }
                        }
                        provider!!.bindToLifecycle(activity, CameraSelector.DEFAULT_FRONT_CAMERA, analysis)
                        boundAnalysis = analysis
                        cameraReady = true
                        status = "实验摄像头已就绪：先校正手机方向，再独立判断人脸 roll；恢复角度锁定仅作用于实验页"
                    } catch (error: Exception) {
                        status = "摄像头启动失败：" + error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
                        liveDiagnostic = status
                    }
                }, ContextCompat.getMainExecutor(activity))
            }
        }

        onDispose {
            disposed.set(true)
            captureRequested.set(false)
            boundAnalysis?.let { analysis ->
                analysis.clearAnalyzer()
                runCatching { provider?.unbind(analysis) }
            }
            liveFrame = null
            liveOverlays = emptyList()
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
                        "正式保护正在运行。请先在首页主动停止保护，再进入实验采集；实验不会替你停止正式保护。",
                        color = MaterialTheme.colorScheme.error
                    )
                    !cameraGranted -> {
                        Text("需要摄像头权限才能采集样本。")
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

private fun rotateAnalysisFrame(source: Bitmap, rotationDegrees: Int): Bitmap {
    val normalized = ((rotationDegrees % 360) + 360) % 360
    if (normalized == 0) return source
    val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
    return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
}
