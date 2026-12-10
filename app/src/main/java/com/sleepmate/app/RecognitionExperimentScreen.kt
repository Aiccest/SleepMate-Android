package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.view.OrientationEventListener
import android.view.Surface
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import com.google.mlkit.vision.common.InputImage
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceContour
import androidx.compose.foundation.Canvas
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.compose.foundation.Image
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
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.min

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
    var liveOverlay by remember { mutableStateOf<LiveFaceOverlay?>(null) }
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
        var detector: FaceDetector? = null
        // Slight edge tolerance is limited to the experiment page; production keeps the default strict validation.
        val faceValidationEngine = FaceValidationEngine(minimumVisibleAreaRatio = 0.45f)
        val lastPreviewUpdate = AtomicLong(0L)
        // Keep the chosen landscape correction stable across frames. A new direction
        // must clearly win for several consecutive frames before the preview can rotate.
        var committedExtraRotation: Int? = null
        var pendingExtraRotation: Int? = null
        var pendingRotationFrames = 0
        val requiredRotationWins = 3
        val minimumRotationScoreLead = 10_000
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

        if (cameraGranted && !protectionRunning) {
            // Only initialize ML Kit when camera use is actually permitted.
            // A detector initialization failure must be shown in the page, not crash navigation.
            detector = try {
                FaceDetection.getClient(
                    FaceDetectorOptions.Builder()
                        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                        .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                        .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                        .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                        .build()
                )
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
                    val builder = ImageAnalysis.Builder()
                        .setTargetRotation(targetRotation)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    val analysis = builder.build()
                    analysis.setAnalyzer(analysisExecutor ?: return@addListener) { proxy ->
                        val now = android.os.SystemClock.elapsedRealtime()
                        val shouldCreateBitmap = captureRequested.get() || now - lastPreviewUpdate.get() >= 200L
                        var frameBitmap: Bitmap? = null
                        var savedSample: RecognitionExperimentSample? = null
                        var bitmapError: String? = null

                        if (shouldCreateBitmap) {
                            try {
                                val rawBitmap = proxy.toBitmap()
                                val orientedBitmap = rotateAnalysisFrame(rawBitmap, proxy.imageInfo.rotationDegrees)
                                frameBitmap = orientedBitmap
                                if (orientedBitmap !== rawBitmap) rawBitmap.recycle()
                                lastPreviewUpdate.set(now)
                                if (captureRequested.compareAndSet(true, false)) {
                                    savedSample = store.registerAnalysisFrame(orientedBitmap, 0, requestedLighting.get())
                                }
                            } catch (error: Exception) {
                                bitmapError = error.javaClass.simpleName + ": " + (error.message ?: "未知错误")
                                if (captureRequested.get()) captureRequested.set(false)
                            }
                        }

                        val deliveredFrame = frameBitmap
                        if (deliveredFrame != null || savedSample != null || bitmapError != null) {
                            ContextCompat.getMainExecutor(activity).execute {
                                if (disposed.get()) {
                                    deliveredFrame?.recycle()
                                    return@execute
                                }
                                deliveredFrame?.let { liveFrame = it }
                                savedSample?.let { sample ->
                                    scope.launch {
                                        samples = withContext(Dispatchers.IO) { store.listSamples() }
                                    }
                                    selectedId = sample.id
                                    status = "已保存这张 ML Kit 分析帧：" + sample.id
                                }
                                bitmapError?.let { status = "分析帧显示/保存失败：" + it }
                                if (savedSample != null || bitmapError != null) capturing = false
                            }
                        }

                        inFlight.incrementAndGet()
                        val candidateBitmaps = mutableListOf<Bitmap>()
                        var retainedBitmap: Bitmap? = null
                        try {
                            // Stage 1: normalize the phone/camera orientation using CameraX.
                            // Stage 2: infer the face's own in-frame roll; never use bitmap
                            // width/height as a proxy for whether the face is sideways.
                            val cameraBitmap = rotateAnalysisFrame(proxy.toBitmap(), proxy.imageInfo.rotationDegrees)
                            candidateBitmaps += cameraBitmap

                            fun evaluateRotation(extraRotation: Int): RotationEvaluation {
                                val candidateBitmap = if (extraRotation == 0) cameraBitmap else rotateAnalysisFrame(cameraBitmap, extraRotation)
                                if (candidateBitmap !== cameraBitmap) candidateBitmaps += candidateBitmap
                                val candidateFaces = Tasks.await(activeDetector.process(InputImage.fromBitmap(candidateBitmap, 0)))
                                val candidateValidation = faceValidationEngine.validateFrameDetailed(
                                    candidateFaces, candidateBitmap.width, candidateBitmap.height
                                )
                                val acceptedFaces = candidateValidation.acceptedIndexes.mapNotNull(candidateFaces::getOrNull)
                                val completeEyes = acceptedFaces.count { face ->
                                    (face.getContour(FaceContour.LEFT_EYE)?.points?.size ?: 0) >= 4 &&
                                        (face.getContour(FaceContour.RIGHT_EYE)?.points?.size ?: 0) >= 4
                                }
                                val uprightError = acceptedFaces.mapNotNull(::faceUprightErrorDegrees).minOrNull()
                                val uprightScore = uprightError?.let { (90f - it).coerceIn(0f, 90f).toInt() } ?: 0
                                val acceptedWidth = candidateValidation.acceptedIndexes.sumOf { index ->
                                    candidateFaces[index].boundingBox.width()
                                }
                                // Valid face count first, then upright posture, then bilateral contours.
                                val score = candidateValidation.acceptedIndexes.size * 1_000_000 +
                                    uprightScore * 10_000 + completeEyes * 1_000 + acceptedWidth
                                return RotationEvaluation(
                                    extraRotation, candidateBitmap, candidateFaces, candidateValidation,
                                    completeEyes, uprightError, score
                                )
                            }

                            // Always test the CameraX-normalized frame first. Only spend two
                            // additional ML Kit passes when face geometry says the face may be
                            // sideways, the first pass is insufficient, or a prior non-zero
                            // lock needs to be checked for a return to upright.
                            val base = evaluateRotation(0)
                            val shouldTryQuarterTurns = base.validation.acceptedIndexes.isEmpty() ||
                                base.uprightErrorDegrees == null ||
                                base.uprightErrorDegrees > 35f ||
                                base.completeEyes == 0 ||
                                committedExtraRotation != null && committedExtraRotation != 0
                            val rotationCandidates = if (shouldTryQuarterTurns) listOf(0, -90, 90) else listOf(0)
                            val evaluated = if (shouldTryQuarterTurns) {
                                listOf(base, evaluateRotation(-90), evaluateRotation(90))
                            } else listOf(base)
                            val bestCandidate = evaluated.maxByOrNull { it.score } ?: base

                            if (!shouldTryQuarterTurns) {
                                committedExtraRotation = 0
                                pendingExtraRotation = null
                                pendingRotationFrames = 0
                            } else if (committedExtraRotation == null) {
                                committedExtraRotation = bestCandidate.rotation
                                pendingExtraRotation = null
                                pendingRotationFrames = 0
                            } else if (bestCandidate.rotation != committedExtraRotation) {
                                val current = evaluated.firstOrNull { it.rotation == committedExtraRotation }
                                val scoreLead = bestCandidate.score - (current?.score ?: Int.MIN_VALUE / 2)
                                if (scoreLead >= minimumRotationScoreLead) {
                                    if (pendingExtraRotation == bestCandidate.rotation) {
                                        pendingRotationFrames += 1
                                    } else {
                                        pendingExtraRotation = bestCandidate.rotation
                                        pendingRotationFrames = 1
                                    }
                                    if (pendingRotationFrames >= requiredRotationWins) {
                                        committedExtraRotation = bestCandidate.rotation
                                        pendingExtraRotation = null
                                        pendingRotationFrames = 0
                                    }
                                } else {
                                    pendingExtraRotation = null
                                    pendingRotationFrames = 0
                                }
                            } else {
                                pendingExtraRotation = null
                                pendingRotationFrames = 0
                            }

                            val chosen = evaluated.firstOrNull { it.rotation == committedExtraRotation } ?: base
                            val uprightBitmap = chosen.bitmap
                            retainedBitmap = uprightBitmap
                            val faces = chosen.faces
                            val appliedRotation = chosen.rotation
                            val rotationStabilityText =
                                "方向锁定：${if (appliedRotation > 0) "+" else ""}${appliedRotation}°" +
                                    (if (pendingExtraRotation != null) "；候选 ${if (pendingExtraRotation!! > 0) "+" else ""}${pendingExtraRotation}° 连续优势 ${pendingRotationFrames}/${requiredRotationWins} 帧" else "；无待切换方向")
                            val width = uprightBitmap.width
                            val height = uprightBitmap.height
                            val validation = faceValidationEngine.validateFrameDetailed(faces, width, height)
                            val targetIndex = faceValidationEngine.targetIndexForFrame(faces, validation.acceptedIndexes)
                            val target = targetIndex?.let { faces.getOrNull(it) }
                            val overlay = target?.let { face ->
                                LiveFaceOverlay(
                                    frameWidth = width,
                                    frameHeight = height,
                                    faceLeft = face.boundingBox.left.toFloat(),
                                    faceTop = face.boundingBox.top.toFloat(),
                                    faceRight = face.boundingBox.right.toFloat(),
                                    faceBottom = face.boundingBox.bottom.toFloat(),
                                    leftEye = face.getContour(FaceContour.LEFT_EYE)?.points?.map { it.x to it.y }.orEmpty(),
                                    rightEye = face.getContour(FaceContour.RIGHT_EYE)?.points?.map { it.x to it.y }.orEmpty()
                                )
                            }
                            val left = target?.leftEyeOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无法判断"
                            val right = target?.rightEyeOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无法判断"
                            val validationDetails = if (validation.candidates.isEmpty()) "无检测人脸" else
                                validation.candidates.joinToString("\\n") { candidate ->
                                    val faceName = "Face ${candidate.index + 1}"
                                    if (candidate.accepted) faceName + "：通过" else {
                                        val reason = when (candidate.rejectionReason) {
                                            "face_too_small" -> "人脸框宽度不足"
                                            "face_bounds_outside_image", "face_bounds_exceed_image" -> "超出图像边界"
                                            "invalid_face_bounds" -> "人脸框尺寸无效"
                                            "invalid_frame_dimensions" -> "图像尺寸无效"
                                            else -> candidate.rejectionReason ?: "未通过校验"
                                        }
                                        faceName + "：未通过（" + reason + "）"
                                    }
                                }
                            val rejectedCount = validation.candidates.size - validation.acceptedIndexes.size
                            val rotationText = if (appliedRotation == 0) "无需横向转正" else
                                "横向转正：${if (appliedRotation > 0) "+" else ""}${appliedRotation}°"
                            val directionCandidates = evaluated.joinToString("；") { item ->
                                "${if (item.rotation > 0) "+" else ""}${item.rotation}°：人脸${item.faces.size}/合格${item.validation.acceptedIndexes.size}" +
                                    "/双眼完整${item.completeEyes}/roll偏差${item.uprightErrorDegrees?.let { String.format(Locale.US, "%.1f", it) } ?: "无"}/评分${item.score}"
                            }
                            val diagnostic = "实验页实时 ML Kit 输入：ImageProxy → CameraX 手机方向校正 → 人脸姿态判断 → 必要时 ±90° → ML Kit" +
                                "\\n屏幕方向配置值：" + deviceOrientation + "；方向传感器角度：" + sensorOrientation + "°；CameraX targetRotation：" + targetRotation +
                                "\\n原始帧：" + proxy.width + "×" + proxy.height + "；rotationDegrees：" + proxy.imageInfo.rotationDegrees + "°" +
                                "\\n" + rotationText + "；" + rotationStabilityText + "；候选比较：" + directionCandidates +
                                "\\nML Kit 人脸：" + faces.size + "；通过人脸框校验：" + validation.acceptedIndexes.size + "；未通过人脸框校验：" + rejectedCount +
                                "\\n人脸框校验明细：\\n" + validationDetails +
                                "\\n稳定目标脸：" + (if (target != null) "已锁定（Face " + (targetIndex!! + 1) + "）" else "尚未锁定/无法唯一确定") +
                                "\\n目标左眼概率：" + left + "；右眼概率：" + right +
                                "\\n目标左右眼轮廓点数：" + (target?.getContour(FaceContour.LEFT_EYE)?.points?.size ?: 0) + " / " +
                                (target?.getContour(FaceContour.RIGHT_EYE)?.points?.size ?: 0) +
                                "\\n睁眼阈值：0.25；正式流程还会执行窗口统计与睡眠规则" +
                                "\\n相机曝光：使用手机原生自动曝光；本轮样本采集未启用 SleepMate 主动 EV/手动曝光"
                            ContextCompat.getMainExecutor(activity).execute {
                                if (!disposed.get()) {
                                    liveFrame = uprightBitmap
                                    liveDiagnostic = diagnostic
                                    liveOverlay = overlay
                                }
                            }
                        } catch (error: Exception) {
                            val message = "ML Kit 旋转/检测失败：" + error.javaClass.simpleName + ": " + (error.message ?: "未知错误")
                            ContextCompat.getMainExecutor(activity).execute {
                                if (!disposed.get()) { liveDiagnostic = message; liveOverlay = null }
                            }
                        } finally {
                            candidateBitmaps.forEach { bitmap ->
                                if (bitmap !== retainedBitmap) runCatching { bitmap.recycle() }
                            }
                            proxy.close()
                            inFlight.decrementAndGet()
                            finishIfDrained()
                        }
                    }
                    provider!!.bindToLifecycle(activity, CameraSelector.DEFAULT_FRONT_CAMERA, analysis)
                    boundAnalysis = analysis
                    cameraReady = true
                    status = "实验摄像头已就绪：预览、ML Kit 实时结果和保存样本均来自 ImageAnalysis；曝光使用手机原生自动曝光"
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
            liveOverlay = null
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
                                Canvas(Modifier.fillMaxSize()) {
                                    val overlay = liveOverlay ?: return@Canvas
                                    if (overlay.frameWidth <= 0 || overlay.frameHeight <= 0) return@Canvas
                                    val scale = minOf(
                                        size.width / overlay.frameWidth.toFloat(),
                                        size.height / overlay.frameHeight.toFloat()
                                    )
                                    val offsetX = (size.width - overlay.frameWidth * scale) / 2f
                                    val offsetY = (size.height - overlay.frameHeight * scale) / 2f
                                    val stroke = 1.dp.toPx()
                                    drawRect(
                                        color = Color(0xFF00E676),
                                        topLeft = Offset(
                                            offsetX + overlay.faceLeft * scale,
                                            offsetY + overlay.faceTop * scale
                                        ),
                                        size = Size(
                                            (overlay.faceRight - overlay.faceLeft) * scale,
                                            (overlay.faceBottom - overlay.faceTop) * scale
                                        ),
                                        style = Stroke(width = stroke)
                                    )
                                    fun drawEyeContour(points: List<Pair<Float, Float>>) {
                                        if (points.size < 2) return
                                        val path = Path().apply {
                                            moveTo(offsetX + points[0].first * scale, offsetY + points[0].second * scale)
                                            points.drop(1).forEach { point ->
                                                lineTo(offsetX + point.first * scale, offsetY + point.second * scale)
                                            }
                                            if (points.size >= 3) close()
                                        }
                                        drawPath(
                                            path = path,
                                            color = Color(0xFF40C4FF),
                                            style = Stroke(width = stroke)
                                        )
                                    }
                                    drawEyeContour(overlay.leftEye)
                                    drawEyeContour(overlay.rightEye)
                                }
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

private data class RotationEvaluation(
    val rotation: Int,
    val bitmap: Bitmap,
    val faces: List<Face>,
    val validation: FaceFrameValidation,
    val completeEyes: Int,
    val uprightErrorDegrees: Float?,
    val score: Int
)

/** Returns the angle between the two eye centers and the image's horizontal axis (0..90°). */
private fun faceEyeLineTiltDegrees(face: Face): Float? {
    fun center(points: List<android.graphics.PointF>?): Pair<Float, Float>? {
        if (points == null || points.size < 2) return null
        return points.map { it.x }.average().toFloat() to points.map { it.y }.average().toFloat()
    }
    val left = center(face.getContour(FaceContour.LEFT_EYE)?.points) ?: return null
    val right = center(face.getContour(FaceContour.RIGHT_EYE)?.points) ?: return null
    val dx = right.first - left.first
    val dy = right.second - left.second
    if (abs(dx) + abs(dy) < 1f) return null
    val angle = abs(Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat()) % 180f
    return min(angle, 180f - angle)
}

/** Combines ML Kit's in-plane head roll with the independently measured eye-line tilt. */
private fun faceUprightErrorDegrees(face: Face): Float? {
    val roll = abs(face.headEulerAngleZ).let { min(it, 180f - it) }
    val eyeTilt = faceEyeLineTiltDegrees(face)
    return if (eyeTilt == null) roll else (roll + eyeTilt) / 2f
}

private data class LiveFaceOverlay(
    val frameWidth: Int,
    val frameHeight: Int,
    val faceLeft: Float,
    val faceTop: Float,
    val faceRight: Float,
    val faceBottom: Float,
    val leftEye: List<Pair<Float, Float>>,
    val rightEye: List<Pair<Float, Float>>
)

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
