package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.RectF
import android.graphics.Paint
import android.view.OrientationEventListener
import android.view.Surface
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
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
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicInteger

private data class LiveEyeOverlay(
    val left: Float, val top: Float, val right: Float, val bottom: Float,
    val contour: List<Pair<Float, Float>> = emptyList()
)
private data class LiveFaceOverlay(
    val left: Float, val top: Float, val right: Float, val bottom: Float,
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
    var liveFaceOverlays by remember { mutableStateOf(emptyList<LiveFaceOverlay>()) }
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
        // Keep Build 823's 5% face-width, 45% visible-area and stable-target rules.
        val faceValidationEngine = FaceValidationEngine(minimumVisibleAreaRatio = 0.45f)
        val lastPreviewUpdate = AtomicLong(0L)
        // Briefly retain the last valid overlay across isolated ML Kit zero-face frames.
        // This is display-only: diagnostics still report the current frame's real result.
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
                // Build 776's independent ML Kit adapter: Bitmap input, full bilateral
                // contours, contour-derived eye centers and physical-rotation recovery.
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
                                val rawBitmap = proxy.toBitmap()
                                val cameraOrientedBitmap = rotateAnalysisFrame(
                                    rawBitmap, proxy.imageInfo.rotationDegrees
                                )
                                if (cameraOrientedBitmap !== rawBitmap) rawBitmap.recycle()

                                // Resolve the person's in-frame roll once. The selected upright
                                // bitmap becomes the sole source for ML Kit, validation, eye
                                // geometry, preview and saved samples for this camera frame.
                                // Transfer ownership before detector work so an unexpected
                                // exception cannot leak this frame's Bitmap.
                                ownedBitmap = cameraOrientedBitmap
                                val uprightFrame = activeDetector.detectUpright(cameraOrientedBitmap)
                                val uprightBitmap = uprightFrame.bitmap
                                if (uprightBitmap !== cameraOrientedBitmap &&
                                    !cameraOrientedBitmap.isRecycled
                                ) {
                                    cameraOrientedBitmap.recycle()
                                }
                                ownedBitmap = uprightBitmap
                                val detection = uprightFrame.detection
                                val faces = detection.faces
                                val validation = faceValidationEngine.validateMlKitFrameDetailed(
                                    faces, uprightBitmap.width, uprightBitmap.height
                                )
                                val overlays = faces.mapIndexed { index, face ->
                                    val pose = detection.poseData.getOrNull(index)
                                    fun eyeBounds(points: List<MlKitFacePoint>): LiveEyeOverlay? {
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
                                    val leftEye = eyeBounds(pose?.leftEyeContour.orEmpty())
                                    val rightEye = eyeBounds(pose?.rightEyeContour.orEmpty())
                                    val orientedEyeRegion = pose?.let {
                                        bilateralContourEyeRegion(
                                            it.leftEyeContour,
                                            it.rightEyeContour,
                                            uprightBitmap.width,
                                            uprightBitmap.height,
                                            it.eulerZDegrees
                                        )
                                    }
                                    val eyeRegion = orientedEyeRegion?.let { region ->
                                        val corners = region.corners.map {
                                            (it.x / uprightBitmap.width) to (it.y / uprightBitmap.height)
                                        }
                                        val xs = corners.map { it.first }
                                        val ys = corners.map { it.second }
                                        LiveEyeOverlay(
                                            xs.minOrNull() ?: 0f,
                                            ys.minOrNull() ?: 0f,
                                            xs.maxOrNull() ?: 0f,
                                            ys.maxOrNull() ?: 0f,
                                            corners
                                        )
                                    }
                                    LiveFaceOverlay(
                                        face.left / uprightBitmap.width,
                                        face.top / uprightBitmap.height,
                                        face.right / uprightBitmap.width,
                                        face.bottom / uprightBitmap.height,
                                        index in validation.acceptedIndexes,
                                        eyeRegion,
                                        leftEye,
                                        rightEye
                                    )
                                }
                                // Match Build 776: prefer candidates with complete bilateral
                                // contours, but retain the accepted-face fallback when no face
                                // has a complete pair so side-lying frames remain trackable and diagnosable.
                                val targetIndex = faceValidationEngine.targetMlKitIndexForFrame(
                                    faces, validation.acceptedIndexes, detection.poseData
                                )
                                // The live overlay must follow the same uniquely selected target
                                // as the diagnostics and eye probabilities. Never draw every face.
                                val targetOverlay = targetIndex?.let { overlays.getOrNull(it) }
                                    ?.takeIf { it.accepted }
                                val validationDetails = if (validation.candidates.isEmpty()) {
                                    "无检测人脸"
                                } else {
                                    validation.candidates.joinToString("\n") { candidate ->
                                        val name = "Face " + (candidate.index + 1)
                                        if (candidate.accepted) name + "：通过"
                                        else {
                                            val reason = when (candidate.rejectionReason) {
                                                "face_too_small" -> "人脸框宽度不足"
                                                "face_bounds_outside_image", "face_bounds_exceed_image" -> "超出图像边界"
                                                "invalid_face_bounds" -> "人脸框尺寸无效"
                                                "invalid_frame_dimensions" -> "图像尺寸无效"
                                                else -> candidate.rejectionReason ?: "未通过校验"
                                            }
                                            name + "：未通过（" + reason + "）"
                                        }
                                    }
                                }
                                val faceDetails = faces.mapIndexed { index, face ->
                                    val pose = detection.poseData.getOrNull(index)
                                    val rightCenter = face.keypoints.getOrNull(0)
                                    val leftCenter = face.keypoints.getOrNull(1)
                                    fun pointText(point: MlKitFacePoint?): String =
                                        point?.takeIf { it.x.isFinite() && it.y.isFinite() }
                                            ?.let { it.x.toInt().toString() + "," + it.y.toInt() } ?: "未提供"
                                    "Face " + (index + 1) + "：框 [" + face.left.toInt() + "," +
                                        face.top.toInt() + "–" + face.right.toInt() + "," + face.bottom.toInt() +
                                        "]；右眼中心 " + pointText(rightCenter) + "；左眼中心 " + pointText(leftCenter) +
                                        "；中心来源 左/右：" +
                                        (if (pose?.leftEyeCenterFromContour == true) "轮廓质心" else "关键点回退") + "/" +
                                        (if (pose?.rightEyeCenterFromContour == true) "轮廓质心" else "关键点回退") +
                                        "；轮廓点 左/右：" +
                                        (pose?.leftEyeContour?.size ?: 0) + "/" + (pose?.rightEyeContour?.size ?: 0) +
                                        "；Euler X/Y/Z：" +
                                        (pose?.let { String.format(Locale.US, "%.1f/%.1f/%.1f°", it.eulerXDegrees, it.eulerYDegrees, it.eulerZDegrees) } ?: "无")
                                }.let { if (it.isEmpty()) "当前帧未检测到人脸" else it.joinToString("\n") }
                                val rejectedCount = validation.candidates.size - validation.acceptedIndexes.size
                                val target = targetIndex?.let { faces.getOrNull(it) }
                                fun probabilityText(value: Float?): String =
                                    value?.takeIf { it.isFinite() && it >= 0f }?.let {
                                        String.format(Locale.US, "%.2f", it)
                                    } ?: "无法判断"
                                val targetLeftEyeProbability = probabilityText(target?.leftEyeOpenProbability)
                                val targetRightEyeProbability = probabilityText(target?.rightEyeOpenProbability)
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
                                val overlayDisplayNote = when {
                                    targetOverlay != null -> "当前帧唯一目标脸实时框"
                                    overlays.isNotEmpty() -> "检测到人脸，但当前帧未能唯一锁定合格目标；不显示其他人脸框"
                                    displayOverlays.isNotEmpty() -> "当前帧未检出人脸；灰色框为上一目标脸暂留（仅显示，不代表本帧检测成功）"
                                    else -> "当前帧未检出可显示的目标脸"
                                }
                                val diagnostic = "实际检测器：MlKitFaceDetector.detectUpright(Bitmap)；实时框数据来自最终转正帧的检测结果" +
                                    "\\n实验页实时 ML Kit 输入：ImageProxy.toBitmap() → CameraX rotationDegrees 校正 → 人脸 roll 自动转正（同一转正 Bitmap 供后续流程使用）" +
                                    "\n屏幕方向配置值：" + deviceOrientation + "；方向传感器角度：" + sensorOrientation +
                                    "°；CameraX targetRotation：" + targetRotation +
                                    "\n原始帧：" + proxy.width + "×" + proxy.height +
                                    "；rotationDegrees：" + proxy.imageInfo.rotationDegrees + "°；送入 ML Kit 的 Bitmap：" +
                                    uprightBitmap.width + "×" + uprightBitmap.height +
                                    "\nML Kit 人脸：" + detection.faceCount +
                                    "；叠框显示：" + overlayDisplayNote +
                                    "；通过人脸框校验：" + validation.acceptedIndexes.size +
                                    "；未通过：" + rejectedCount +
                                    "\n人脸框校验明细：\n" + validationDetails +
                                    "\n人脸与双眼轮廓详情：\n" + faceDetails +
                                    "\n稳定目标脸：" + (if (target != null) "已锁定（Face " + (targetIndex!! + 1) + "）" else "尚未锁定/无法唯一确定") +
                                    "\n目标左眼 ML Kit 睁眼概率：" + targetLeftEyeProbability +
                                    "；目标右眼 ML Kit 睁眼概率：" + targetRightEyeProbability +
                                    "\n概率来自当前帧最终选定的 ML Kit 检测结果；未锁定目标时不借用其他人脸概率" +
                                    "\n人脸自动转正探测：" + detection.recoveryAttempts + " 次；最终采用人脸旋转：" +
                                    detection.recoveryRotationDegrees + "°；当前目标双眼轮廓完整：" +
                                    (targetIndex?.let { idx ->
                                        val pose = detection.poseData.getOrNull(idx)
                                        pose != null &&
                                            pose.leftEyeContour.size >= 6 &&
                                            pose.rightEyeContour.size >= 6
                                    } == true) +
                                    "；目标 roll：" +
                                    (targetIndex?.let { idx ->
                                        detection.poseData.getOrNull(idx)?.eulerZDegrees
                                            ?.let { String.format(Locale.US, "%.1f°", it) }
                                    } ?: "无") +
                                    "；检测耗时：" +
                                    String.format(Locale.US, "%.2f ms", detection.elapsedNanos / 1_000_000.0) +
                                    (detection.errorMessage?.let { "\n检测异常：" + it } ?: "") +
                                    "\n相机曝光：使用手机原生自动曝光；正式保护监测路径未作修改"

                                val savedSample = if (captureRequested.compareAndSet(true, false)) {
                                    store.registerAnalysisFrame(uprightBitmap, 0, requestedLighting.get())
                                } else null
                                val now = android.os.SystemClock.elapsedRealtime()
                                val publishFrame = savedSample != null || now - lastPreviewUpdate.get() >= 250L
                                if (publishFrame) {
                                    lastPreviewUpdate.set(now)
                                    val previewBitmap = scaleExperimentPreview(uprightBitmap, 960)
                                    if (previewBitmap !== uprightBitmap) uprightBitmap.recycle()
                                    ownedBitmap = null
                                    ContextCompat.getMainExecutor(activity).execute {
                                        if (disposed.get()) {
                                            previewBitmap.recycle()
                                            return@execute
                                        }
                                        liveFrame = previewBitmap
                                        liveFaceOverlays = displayOverlays
                                        liveDiagnostic = diagnostic
                                        if (savedSample != null) {
                                            scope.launch {
                                                samples = withContext(Dispatchers.IO) { store.listSamples() }
                                            }
                                            selectedId = savedSample.id
                                            status = "已保存这张 ML Kit 分析帧：" + savedSample.id
                                            capturing = false
                                        }
                                    }
                                } else {
                                    ContextCompat.getMainExecutor(activity).execute {
                                        if (!disposed.get()) liveDiagnostic = diagnostic
                                    }
                                }
                            } catch (error: Exception) {
                                if (captureRequested.compareAndSet(true, false)) {
                                    ContextCompat.getMainExecutor(activity).execute {
                                        if (!disposed.get()) {
                                            capturing = false
                                            status = "分析帧处理失败：" + error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
                                        }
                                    }
                                }
                                val message = "ML Kit Bitmap 检测失败：" + error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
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
                        status = "实验摄像头已就绪：ML Kit 使用物理旋转 Bitmap、双眼轮廓与轮廓中心；曝光使用手机原生自动曝光"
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
            liveFaceOverlays = emptyList()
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
                                    liveFaceOverlays, currentFrame.width, currentFrame.height,
                                    Modifier.fillMaxSize()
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
private fun LiveFaceOverlayCanvas(faces: List<LiveFaceOverlay>, frameWidth: Int, frameHeight: Int, modifier: Modifier = Modifier) {
    Canvas(modifier) {
        if (faces.isEmpty() || size.width <= 0f || size.height <= 0f) return@Canvas
        if (frameWidth <= 0 || frameHeight <= 0) return@Canvas
        val canvas = drawContext.canvas.nativeCanvas
        val fitScale = minOf(size.width / frameWidth, size.height / frameHeight)
        val offsetX = (size.width - frameWidth * fitScale) * 0.5f
        val offsetY = (size.height - frameHeight * fitScale) * 0.5f
        val viewportSave = canvas.save()
        canvas.translate(offsetX, offsetY)
        canvas.scale(fitScale, fitScale)

        // Keep the head box and the actual eye-region contours only.
        // Thin strokes avoid obscuring the eye details in the live preview.
        val facePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 1.5f
        }
        val contourPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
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
            val faceRect = RectF(
                face.left * frameWidth, face.top * frameHeight,
                face.right * frameWidth, face.bottom * frameHeight
            )
            facePaint.color = if (face.stale) android.graphics.Color.LTGRAY
                else if (face.accepted) android.graphics.Color.GREEN else android.graphics.Color.RED
            facePaint.alpha = alpha
            canvas.drawRect(faceRect, facePaint)

            // Cyan: one shared region covering both complete eye contours.
            face.eyeRegion?.let {
                drawContour(it, android.graphics.Color.CYAN, alpha)
            }
            // Yellow / magenta: the actual left and right ML Kit eye contours.
            face.leftEye?.let {
                drawContour(it, android.graphics.Color.YELLOW, alpha)
            }
            face.rightEye?.let {
                drawContour(it, android.graphics.Color.MAGENTA, alpha)
            }
        }
        canvas.restoreToCount(viewportSave)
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
