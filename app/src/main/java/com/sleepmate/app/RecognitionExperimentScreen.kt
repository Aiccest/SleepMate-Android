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
    var samples by remember { mutableStateOf(emptyList<RecognitionExperimentSample>()) }
    var selectedId by rememberSaveable { mutableStateOf<String?>(null) }
    var leftLabel by rememberSaveable { mutableStateOf(SampleEyeLabel.UNCERTAIN) }
    var rightLabel by rememberSaveable { mutableStateOf(SampleEyeLabel.UNCERTAIN) }
    var lightingCondition by rememberSaveable { mutableStateOf(SampleLightingCondition.OTHER) }
    var captureLightingCondition by rememberSaveable { mutableStateOf(SampleLightingCondition.OTHER) }
    val captureRequested = remember { AtomicBoolean(false) }
    val requestedLighting = remember { AtomicReference(SampleLightingCondition.OTHER) }
    var liveFrame by remember { mutableStateOf<Bitmap?>(null) }
    var liveOverlays by remember { mutableStateOf(emptyList<LiveFaceOverlay>()) }
    var liveFrameWidth by remember { mutableStateOf(1) }
    var liveFrameHeight by remember { mutableStateOf(1) }
    var liveDiagnostic by remember { mutableStateOf("等待实验页摄像头分析帧与 ML Kit 结果……") }
    var cameraReady by remember { mutableStateOf(false) }
    var capturing by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("") }
    var confirmClear by remember { mutableStateOf(false) }
    var comparing by remember { mutableStateOf(false) }
    var comparisonResult by remember { mutableStateOf<RecognitionExperimentRun?>(null) }
    val scope = rememberCoroutineScope()
    val selectedSample = samples.firstOrNull { it.id == selectedId } ?: samples.firstOrNull()
    var samplePreview by remember { mutableStateOf<Bitmap?>(null) }

    LaunchedEffect(store) {
        samples = withContext(Dispatchers.IO) { store.listSamples() }
    }

    LaunchedEffect(selectedSample?.id) {
        val imagePath = selectedSample?.imageFile?.absolutePath
        samplePreview = null
        if (imagePath != null) {
            kotlinx.coroutines.yield()
            samplePreview = withContext(Dispatchers.IO) {
                decodeExperimentPreview(imagePath)
            }
        }
    }

    // Do not manually recycle bitmaps when these state values change.
    // Compose may still be drawing the previous ImageBitmap on another frame;
    // Bitmap is reclaimed by GC after the old composition releases its reference.

    LaunchedEffect(samples, selectedId) {
        val sample = samples.firstOrNull { it.id == selectedId } ?: samples.firstOrNull()
        if (sample != null) {
            selectedId = sample.id
            leftLabel = sample.leftEye
            rightLabel = sample.rightEye
            lightingCondition = sample.lightingCondition
            comparisonResult = null
        }
    }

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
        captureRequested.set(false)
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
                            var captureAttempted = false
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

                                var savedSample: RecognitionExperimentSample? = null
                                if (captureRequested.compareAndSet(true, false)) {
                                    captureAttempted = true
                                    savedSample = store.registerAnalysisFrame(
                                        uprightBitmap, 0, requestedLighting.get()
                                    )
                                }

                                val now = android.os.SystemClock.elapsedRealtime()
                                if (savedSample != null || now - lastPreviewUpdate.get() >= 250L) {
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
                                        savedSample?.let { sample ->
                                            scope.launch {
                                                samples = withContext(Dispatchers.IO) { store.listSamples() }
                                            }
                                            selectedId = sample.id
                                            status = "已保存这张最终转正的 ML Kit 分析帧：" + sample.id
                                            capturing = false
                                        }
                                    }
                                } else {
                                    uprightBitmap.recycle()
                                    ownedBitmap = null
                                    ContextCompat.getMainExecutor(activity).execute {
                                        if (!disposed.get()) {
                                            liveDiagnostic = diagnostic
                                            savedSample?.let { capturing = false }
                                        }
                                    }
                                }
                            } catch (error: Exception) {
                                ownedBitmap?.takeIf { !it.isRecycled }?.recycle()
                                ownedBitmap = null
                                if (captureAttempted || captureRequested.get()) {
                                    captureRequested.set(false)
                                    ContextCompat.getMainExecutor(activity).execute { capturing = false }
                                }
                                val message = "实验页图像识别失败：" + error.javaClass.simpleName +
                                    "：" + (error.message ?: "未知错误")
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) liveDiagnostic = message
                                }
                            } catch (error: OutOfMemoryError) {
                                ownedBitmap?.takeIf { !it.isRecycled }?.recycle()
                                ownedBitmap = null
                                if (captureAttempted || captureRequested.get()) {
                                    captureRequested.set(false)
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
                Text("前置摄像头采集", style = MaterialTheme.typography.titleMedium)
                Text(
                    "照片仅保存到 SleepMate 应用内部私有目录，不进入系统相册、不上传网络。建议分别采集暗光、强光、逆光和正常光样本，并覆盖睁眼、闭眼、半睁眼及戴眼镜等情况。",
                    style = MaterialTheme.typography.bodySmall
                )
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
                        Text("拍摄环境", style = MaterialTheme.typography.labelLarge)
                        LightingConditionPicker(captureLightingCondition) { captureLightingCondition = it }
                        Text(status, style = MaterialTheme.typography.bodySmall)
                        Button(
                            onClick = {
                                if (!cameraReady || capturing) return@Button
                                capturing = true
                                requestedLighting.set(captureLightingCondition)
                                captureRequested.set(true)
                                status = "等待下一帧摄像头分析图像并保存……"
                            },
                            enabled = cameraReady && !capturing,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            if (capturing) CircularProgressIndicator(Modifier.size(18.dp))
                            else Text("保存下一帧分析样本")
                        }
                    }
                }
            }
        }

        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("本机样本", style = MaterialTheme.typography.titleMedium)
                    Spacer(Modifier.weight(1f))
                    Text("${samples.size} 张", style = MaterialTheme.typography.labelLarge)
                    TextButton(onClick = { confirmClear = true }, enabled = samples.isNotEmpty()) {
                        Text("清空")
                    }
                }
                if (selectedSample == null) {
                    Text("还没有样本。先用前置摄像头拍摄一张。", style = MaterialTheme.typography.bodySmall)
                } else {
                    val bitmap = samplePreview
                    if (bitmap != null) {
                        Image(
                            bitmap = bitmap.asImageBitmap(),
                            contentDescription = "实验样本照片",
                            modifier = Modifier.fillMaxWidth().height(220.dp)
                        )
                    } else {
                        Text("正在加载样本缩略预览……", style = MaterialTheme.typography.bodySmall)
                    }
                    Text(
                        SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault())
                            .format(Date(selectedSample.capturedAtMillis)),
                        style = MaterialTheme.typography.bodySmall
                    )
                    Text("核对光照环境，并按照片中的真实状态填写双眼；左右眼按被拍摄者自身左右区分，不按屏幕左右判断。不要按算法结果填写。")
                    LightingConditionPicker(lightingCondition) { lightingCondition = it }
                    EyeLabelPicker("左眼", leftLabel) { leftLabel = it }
                    EyeLabelPicker("右眼", rightLabel) { rightLabel = it }
                    Button(
                        onClick = {
                            runCatching {
                                store.saveLabels(selectedSample.id, leftLabel, rightLabel, lightingCondition)
                                scope.launch {
                                    samples = withContext(Dispatchers.IO) { store.listSamples() }
                                }
                                status = "人工标注已保存在本机。"
                            }.onFailure { status = "保存标注失败：${it.message}" }
                        },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("保存人工标注") }
                    Text("样本：${selectedSample.id}", style = MaterialTheme.typography.labelSmall)
                    Button(
                        onClick = {
                            if (comparing) return@Button
                            comparing = true
                            comparisonResult = null
                            status = "正在运行四路同帧识别对照……"
                            scope.launch {
                                runCatching {
                                    withContext(Dispatchers.Default) {
                                        RecognitionExperimentRunner.run(selectedSample)
                                    }
                                }.onSuccess { result ->
                                    comparisonResult = result
                                    status = "识别对照完成。结果仅供实验分析，不作为睡眠判断。"
                                }.onFailure { error ->
                                    status = "识别对照失败：${error.message ?: error.javaClass.simpleName}"
                                }
                                comparing = false
                            }
                        },
                        enabled = selectedSample.annotated && !comparing,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        if (comparing) CircularProgressIndicator(Modifier.size(18.dp))
                        else Text("运行四路识别对照")
                    }
                    if (!selectedSample.annotated) {
                        Text(
                            "请先保存左右眼人工标注，才能运行准确率对照。",
                            color = MaterialTheme.colorScheme.error,
                            style = MaterialTheme.typography.bodySmall
                        )
                    }
                    comparisonResult?.let { result ->
                        Card(Modifier.fillMaxWidth()) {
                            Column(
                                Modifier.padding(12.dp),
                                verticalArrangement = Arrangement.spacedBy(10.dp)
                            ) {
                                Text("四路同帧对照结果（2×2）", style = MaterialTheme.typography.titleMedium)
                                Text("样本：${result.sampleId}；光照：${result.lightingCondition.displayName}")
                                Text("四组统一使用同一张原始彩色样本、同一尺寸、同一旋转方向和相同 ML Kit 参数；增强只作用于各路径独立副本。")
                                result.paths.chunked(2).forEach { rowPaths ->
                                    Row(
                                        Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                                    ) {
                                        rowPaths.forEach { path ->
                                            Card(Modifier.weight(1f)) {
                                                Column(
                                                    Modifier.padding(8.dp),
                                                    verticalArrangement = Arrangement.spacedBy(5.dp)
                                                ) {
                                                    Text(path.pathName, style = MaterialTheme.typography.titleSmall)
                                                    Image(
                                                        bitmap = path.bitmap.asImageBitmap(),
                                                        contentDescription = path.pathName,
                                                        contentScale = ContentScale.Fit,
                                                        modifier = Modifier.fillMaxWidth().height(125.dp)
                                                    )
                                            if (path.detectionError != null) {
                                                Text(
                                                    "检测异常：${path.detectionError}",
                                                    color = MaterialTheme.colorScheme.error
                                                )
                                            } else {
                                                Text("检测人脸：${path.faceCount}；符合宽度至少 5% 条件：${path.eligibleFaceCount}")
                                                Text("左眼：${eyeStateText(path.observation.leftEye?.state)}（${path.observation.leftEye?.openProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无概率"}）")
                                                Text("右眼：${eyeStateText(path.observation.rightEye?.state)}（${path.observation.rightEye?.openProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无概率"}）")
                                                Text("人工标注准确性：左眼 ${accuracyText(path.leftEyeCorrect)}；右眼 ${accuracyText(path.rightEyeCorrect)}")
                                            }
                                            Text("平均亮度：${String.format(Locale.US, "%.1f", path.meanLuma)}；标准差：${String.format(Locale.US, "%.1f", path.standardDeviation)}")
                                            Text("高光裁切比例（像素值≥250）：${String.format(Locale.US, "%.2f%%", path.highlightClipRatio * 100f)}")
                                                    Text("增强处理：${path.enhancementNanos / 1_000_000} ms；ML Kit：${path.inferenceNanos / 1_000_000} ms")
                                                }
                                            }
                                        }
                                        if (rowPaths.size == 1) {
                                            Spacer(Modifier.weight(1f))
                                        }
                                    }
                                }
                                Text(
                                    "C/D 的 +1 EV 是软件亮度模拟，不是真实摄像头曝光补偿。识别异常和无法判断不计作闭眼或错误；UNKNOWN 不计为正确或错误。",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    }
                }
                if (samples.size > 1) {
                    samples.forEach { sample ->
                        TextButton(
                            onClick = { selectedId = sample.id },
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                "${if (sample.id == selectedSample?.id) "● " else ""}${sample.id}  ·  ${if (sample.annotated) "已标注" else "待标注"}"
                            )
                        }
                    }
                }
            }
        }
        Text(
            "当前对照仅在本机运行：同一张原始彩色样本生成 A 原始彩色图、B Gamma + CLAHE、C 软件 EV +1、D 软件 EV +1 后 Gamma + CLAHE 四路彩色图像，使用相同 ML Kit 参数独立检测。它只用于实验分析，不会进入正式睡眠判断。",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
    }

    if (confirmClear) {
        AlertDialog(
            onDismissRequest = { confirmClear = false },
            title = { Text("清空全部实验样本？") },
            text = { Text("将删除应用内部保存的全部实验照片和标注，无法恢复。") },
            confirmButton = {
                TextButton(onClick = {
                    store.deleteAll()
                    samples = emptyList()
                    selectedId = null
                    confirmClear = false
                    status = "本机实验样本已清空。"
                }) { Text("删除全部") }
            },
            dismissButton = {
                TextButton(onClick = { confirmClear = false }) { Text("取消") }
            }
        )
    }
}

@Composable
private fun LightingConditionPicker(
    selected: SampleLightingCondition,
    onSelect: (SampleLightingCondition) -> Unit
) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text("光照环境", style = MaterialTheme.typography.labelLarge)
        SampleLightingCondition.entries.chunked(3).forEach { rowConditions ->
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                rowConditions.forEach { condition ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        RadioButton(
                            selected = selected == condition,
                            onClick = { onSelect(condition) }
                        )
                        Text(condition.displayName, style = MaterialTheme.typography.bodySmall)
                    }
                }
            }
        }
    }
}

@Composable
private fun EyeLabelPicker(
    title: String,
    selected: SampleEyeLabel,
    onSelect: (SampleEyeLabel) -> Unit
) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(title, style = MaterialTheme.typography.labelLarge)
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            SampleEyeLabel.entries.forEach { label ->
                Row(verticalAlignment = Alignment.CenterVertically) {
                    RadioButton(
                        selected = selected == label,
                        onClick = { onSelect(label) }
                    )
                    Text(label.displayName, style = MaterialTheme.typography.bodySmall)
                }
            }
        }
    }
}

private fun eyeStateText(value: PairedEyeState?): String = when (value) {
    PairedEyeState.OPEN -> "睁开"
    PairedEyeState.CLOSED -> "闭合"
    PairedEyeState.UNKNOWN, null -> "无法判断"
}

private fun accuracyText(value: Boolean?): String = when (value) {
    true -> "正确"
    false -> "错误"
    null -> "未判定"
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

private fun scaleExperimentPreview(source: Bitmap, maxDimension: Int): Bitmap {
    val largest = maxOf(source.width, source.height)
    if (largest <= maxDimension) return source
    val scale = maxDimension.toFloat() / largest
    val width = (source.width * scale).toInt().coerceAtLeast(1)
    val height = (source.height * scale).toInt().coerceAtLeast(1)
    return Bitmap.createScaledBitmap(source, width, height, true)
}

private fun decodeExperimentPreview(path: String?): Bitmap? {
    if (path.isNullOrBlank()) return null
    return try {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null

        var sampleSize = 1
        while (bounds.outWidth / sampleSize > 1200 || bounds.outHeight / sampleSize > 1200) {
            sampleSize *= 2
        }
        val options = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        BitmapFactory.decodeFile(path, options)
    } catch (_: OutOfMemoryError) {
        null
    } catch (_: Exception) {
        null
    }
}

private fun rotateAnalysisFrame(source: Bitmap, rotationDegrees: Int): Bitmap {
    val normalized = ((rotationDegrees % 360) + 360) % 360
    if (normalized == 0) return source
    val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
    return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
}
