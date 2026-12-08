package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.view.OrientationEventListener
import android.view.Surface
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.compose.foundation.Canvas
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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size as DrawSize
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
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
import kotlin.math.roundToInt

// Live OpenVINO diagnostics are experimental-only and do not feed formal protection.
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
    var leftVisibility by rememberSaveable { mutableStateOf(SampleEyeVisibility.UNCERTAIN) }
    var rightVisibility by rememberSaveable { mutableStateOf(SampleEyeVisibility.UNCERTAIN) }
    var lightingCondition by rememberSaveable { mutableStateOf(SampleLightingCondition.OTHER) }
    var captureLightingCondition by rememberSaveable { mutableStateOf(SampleLightingCondition.OTHER) }
    val captureRequested = remember { AtomicBoolean(false) }
    val requestedLighting = remember { AtomicReference(SampleLightingCondition.OTHER) }
    var liveFrame by remember { mutableStateOf<Bitmap?>(null) }
    var liveMlKitFaceBounds by remember { mutableStateOf<OrientedRegion?>(null) }
    var liveMlKitEyeRegionBounds by remember { mutableStateOf<OrientedRegion?>(null) }
    var liveMlKitLeftEyeContour by remember { mutableStateOf(emptyList<FaceKeypoint>()) }
    var liveMlKitRightEyeContour by remember { mutableStateOf(emptyList<FaceKeypoint>()) }
    var liveMlKitPoseDetails by remember { mutableStateOf("等待姿态与轮廓数据") }
    var liveMlKitEyeCropPreview by remember { mutableStateOf<Bitmap?>(null) }
    var liveMlKitFaceCount by remember { mutableStateOf("等待") }
    var liveMlKitFaceDetails by remember { mutableStateOf("等待检测结果") }
    var liveMlKitLeftEye by remember { mutableStateOf("无法判断") }
    var liveMlKitRightEye by remember { mutableStateOf("无法判断") }
    var liveMlKitDetectionTime by remember { mutableStateOf("—") }
    var liveMlKitEyeTime by remember { mutableStateOf("—") }
    var liveMlKitError by remember { mutableStateOf("") }
    var liveDirectLeft by remember { mutableStateOf("未提供") }; var liveDirectRight by remember { mutableStateOf("未提供") }
    var liveOpenVinoLeft by remember { mutableStateOf("等待") }; var liveOpenVinoRight by remember { mutableStateOf("等待") }; var liveOpenVinoTime by remember { mutableStateOf("—") }; var liveOpenVinoError by remember { mutableStateOf("") }
    var liveDrowsyLeft by remember { mutableStateOf("等待") }; var liveDrowsyRight by remember { mutableStateOf("等待") }; var liveDrowsyTime by remember { mutableStateOf("—") }; var liveDrowsyError by remember { mutableStateOf("") }
    var liveOpenVinoLeftDiagnostics by remember { mutableStateOf("") }; var liveOpenVinoRightDiagnostics by remember { mutableStateOf("") }; var liveDrowsyLeftDiagnostics by remember { mutableStateOf("") }; var liveDrowsyRightDiagnostics by remember { mutableStateOf("") }
    var samplePreviewFaceBounds by remember { mutableStateOf<OrientedRegion?>(null) }
    var samplePreviewEyeBounds by remember { mutableStateOf<OrientedRegion?>(null) }
    var cameraReady by remember { mutableStateOf(false) }
    var capturing by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("") }
    var confirmClear by remember { mutableStateOf(false) }
    var comparing by remember { mutableStateOf(false) }
    var showEnhancementComparison by rememberSaveable { mutableStateOf(false) }
    var showSampleTechnicalDetails by rememberSaveable { mutableStateOf(false) }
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
        samplePreviewFaceBounds = null
        samplePreviewEyeBounds = null
        if (imagePath != null) {
            kotlinx.coroutines.yield()
            val previewData = withContext(Dispatchers.IO) {
                val bitmap = decodeExperimentPreview(imagePath)
                if (bitmap == null) return@withContext Triple(null, null, null)
                val detector = MlKitFaceDetector(activity.applicationContext)
                try {
                    val detection = detector.detect(bitmap, forceRecovery = true)
                    val eligible = detection.faces.filter { face ->
                        face.left.isFinite() && face.top.isFinite() && face.right.isFinite() && face.bottom.isFinite() &&
                            face.right > face.left && face.bottom > face.top &&
                            (face.right - face.left) / bitmap.width.toFloat() >= 0.05f &&
                            faceVisibleAreaRatio(face, bitmap.width, bitmap.height) >= MIN_VISIBLE_FACE_AREA_RATIO
                    }
                    val face = eligible.maxByOrNull { (it.right - it.left) * (it.bottom - it.top) }
                    val index = face?.let { detection.faces.indexOf(it) } ?: -1
                    val pose = detection.poseData.getOrNull(index)
                    val faceRegion = face?.let { orientedFaceRegion(it) }
                    val eyeRegion = pose?.let { bilateralContourEyeRegion(it.leftEyeContour, it.rightEyeContour, bitmap.width, bitmap.height, it.eulerZDegrees) }
                    Triple(bitmap, faceRegion, eyeRegion)
                } finally { detector.close() }
            }
            samplePreview = previewData.first
            samplePreviewFaceBounds = previewData.second
            samplePreviewEyeBounds = previewData.third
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
            leftVisibility = sample.leftEyeVisibility
            rightVisibility = sample.rightEyeVisibility
            lightingCondition = sample.lightingCondition
            comparisonResult = null
        }
    }

    DisposableEffect(activity, cameraGranted, protectionRunning, deviceOrientation, displayRotation) {
        val disposed = AtomicBoolean(false)
        var provider: ProcessCameraProvider? = null
        var boundAnalysis: ImageAnalysis? = null
        var mlKitFaceDetector: MlKitFaceDetector? = null
        var eyeClassifier: OcecEyeClassifier? = null
        var openVinoClassifier: OpenVinoEyeClassifier? = null
        var drowsyGuardClassifier: DrowsyGuardEyeClassifier? = null
        val analysisExecutor = if (cameraGranted && !protectionRunning) {
            Executors.newSingleThreadExecutor()
        } else null
        val lastUiUpdate = AtomicLong(0L)
        captureRequested.set(false)
        cameraReady = false

        if (cameraGranted && !protectionRunning && analysisExecutor != null) {
            try { mlKitFaceDetector = MlKitFaceDetector(activity.applicationContext, includeEyeClassification = true) }
            catch (error: Exception) { liveMlKitError = "ML Kit 初始化失败：" + (error.message ?: error.javaClass.simpleName) }
            try { eyeClassifier = OcecEyeClassifier(activity.applicationContext) }
            catch (error: Exception) { liveMlKitError = listOf(liveMlKitError, "OCEC-S 初始化失败：" + (error.message ?: error.javaClass.simpleName)).filter { it.isNotBlank() }.joinToString("；") }
            try { openVinoClassifier = OpenVinoEyeClassifier(activity.applicationContext) }
            catch (error: Exception) { liveOpenVinoError = "初始化失败：" + (error.message ?: error.javaClass.simpleName) }
            try { drowsyGuardClassifier = DrowsyGuardEyeClassifier(activity.applicationContext) }
            catch (error: Exception) { liveDrowsyError = "初始化失败：" + (error.message ?: error.javaClass.simpleName) }
            val activeMlKitFaceDetector = mlKitFaceDetector
            val activeEyeClassifier = eyeClassifier
            val activeOpenVinoClassifier = openVinoClassifier
            val activeDrowsyGuardClassifier = drowsyGuardClassifier
            if (activeMlKitFaceDetector != null) {
                val future = ProcessCameraProvider.getInstance(activity)
                future.addListener({
                    if (disposed.get()) return@addListener
                    try {
                        provider = future.get()
                        val analysis = ImageAnalysis.Builder()
                            .setTargetRotation(displayRotation)
                            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                            .build()

                        analysis.setAnalyzer(analysisExecutor) { proxy ->
                            var workingBitmap: Bitmap? = null
                            try {
                                val rawBitmap = proxy.toBitmap()
                                val orientedBitmap = rotateAnalysisFrame(
                                    rawBitmap,
                                    proxy.imageInfo.rotationDegrees
                                )
                                if (orientedBitmap !== rawBitmap) rawBitmap.recycle()
                                workingBitmap = orientedBitmap

                                val mlKitResult = activeMlKitFaceDetector.detect(orientedBitmap)
                                val mlKitEligibleFaces = mlKitResult.faces.filter { face ->
                                    face.left.isFinite() && face.top.isFinite() &&
                                        face.right.isFinite() && face.bottom.isFinite() &&
                                        face.right > face.left && face.bottom > face.top &&
                                        (face.right - face.left) / orientedBitmap.width.toFloat() >= 0.05f &&
                                        faceVisibleAreaRatio(face, orientedBitmap.width, orientedBitmap.height) >= MIN_VISIBLE_FACE_AREA_RATIO
                                }

                                var mlKitFaceBounds: OrientedRegion? = null
                                var mlKitEyeRegionBounds: OrientedRegion? = null
                                var mlKitLeftEyeText = "无法判断"
                                var mlKitRightEyeText = "无法判断"
                                var mlKitEyeAnalysisTime = "—"
                                var directLeftText = "未提供"; var directRightText = "未提供"
                                var openVinoLeftText = "无法判断"; var openVinoRightText = "无法判断"; var openVinoTimeText = "—"
                                var openVinoLeftDiagnosticsText = activeOpenVinoClassifier?.lastError.orEmpty(); var openVinoRightDiagnosticsText = activeOpenVinoClassifier?.lastError.orEmpty(); var drowsyLeftDiagnosticsText = activeDrowsyGuardClassifier?.lastError.orEmpty(); var drowsyRightDiagnosticsText = activeDrowsyGuardClassifier?.lastError.orEmpty()
                                var drowsyLeftText = "无法判断"; var drowsyRightText = "无法判断"; var drowsyTimeText = "—"
                                var mlKitErrorText = mlKitResult.errorMessage.orEmpty()
                                var mlKitLeftContour = emptyList<FaceKeypoint>()
                                var mlKitRightContour = emptyList<FaceKeypoint>()
                                var mlKitPoseSummary = "未取得姿态数据"
                                var mlKitCropPreview: Bitmap? = null
                                var mlKitFaceDetailsText = mlKitResult.faces.mapIndexed { index, face ->
                                    val rightEye = face.keypoints.getOrNull(0)
                                    val leftEye = face.keypoints.getOrNull(1)
                                    val pose = mlKitResult.poseData.getOrNull(index)
                                    "Face " + (index + 1) + "：框 [" + face.left.toInt() + "," +
                                        face.top.toInt() + "–" + face.right.toInt() + "," + face.bottom.toInt() +
                                        "]；右眼中心 " +
                                        (rightEye?.takeIf { it.x.isFinite() && it.y.isFinite() }?.let { it.x.toInt().toString() + "," + it.y.toInt() } ?: "未提供") +
                                        "；左眼中心 " +
                                        (leftEye?.takeIf { it.x.isFinite() && it.y.isFinite() }?.let { it.x.toInt().toString() + "," + it.y.toInt() } ?: "未提供") +
                                        "；Euler X/Y/Z " +
                                        (pose?.let { String.format(Locale.US, "%.1f/%.1f/%.1f°", it.eulerXDegrees, it.eulerYDegrees, it.eulerZDegrees) } ?: "无") +
                                        "；眼轮廓点 左/右 " +
                                        (pose?.let { it.leftEyeContour.size.toString() + "/" + it.rightEyeContour.size } ?: "0/0")
                                }.let { if (it.isEmpty()) "当前帧未检测到人脸" else it.joinToString("\n") }

                                if (mlKitErrorText.isBlank()) {
                                    when {
                                        mlKitEligibleFaces.isEmpty() -> {
                                            if (mlKitResult.faceCount > 0) {
                                                mlKitErrorText = "检测到人脸，但没有人脸框同时满足宽度≥5%、可见面积≥45%。"
                                            }
                                        }
                                        else -> {
                                            // Prefer the face for which ML Kit returned both eye contours;
                                            // otherwise use the largest eligible face and report missing contours.
                                            val mlKitFace = mlKitEligibleFaces.maxByOrNull { face ->
                                                val index = mlKitResult.faces.indexOf(face)
                                                val pose = mlKitResult.poseData.getOrNull(index)
                                                val contourScore = if (pose != null &&
                                                    pose.leftEyeContour.size >= 6 && pose.rightEyeContour.size >= 6
                                                ) 1_000_000f else 0f
                                                contourScore + (face.right - face.left) * (face.bottom - face.top)
                                            }!!
                                            val mlKitFaceIndex = mlKitResult.faces.indexOf(mlKitFace)
                                            val pose = mlKitResult.poseData.getOrNull(mlKitFaceIndex)
                                            mlKitLeftContour = pose?.leftEyeContour.orEmpty()
                                            mlKitRightContour = pose?.rightEyeContour.orEmpty()
                                            mlKitFaceBounds = orientedFaceRegion(mlKitFace)
                                            mlKitEyeRegionBounds = if (pose != null) {
                                                bilateralContourEyeRegion(
                                                    pose.leftEyeContour,
                                                    pose.rightEyeContour,
                                                    orientedBitmap.width,
                                                    orientedBitmap.height,
                                                    pose.eulerZDegrees
                                                )
                                            } else null

                                            mlKitPoseSummary = if (pose != null) {
                                                "姿态 Euler X/Y/Z：" +
                                                    String.format(Locale.US, "%.1f° / %.1f° / %.1f°",
                                                        pose.eulerXDegrees, pose.eulerYDegrees, pose.eulerZDegrees) +
                                                    "；完整眼轮廓点 左/右：" + pose.leftEyeContour.size + "/" +
                                                    pose.rightEyeContour.size +
                                                    "；中心来源 左/右：" +
                                                    (if (pose.leftEyeCenterFromContour) "轮廓质心" else "关键点回退") + "/" +
                                                    (if (pose.rightEyeCenterFromContour) "轮廓质心" else "关键点回退") +
                                                    "；姿态补偿：X/Y用于透视缩短时的裁剪边界扩展，Z与轮廓主轴核对Roll方向" +
                                                    "；旋转恢复：" +
                                                    (if (mlKitResult.recoveryAttempts > 0)
                                                        "尝试" + mlKitResult.recoveryAttempts + "次，采用" +
                                                            mlKitResult.recoveryRotationDegrees + "°" else "未触发")
                                            } else "未取得姿态数据"

                                            if (pose != null) {
                                                directLeftText = pose.leftEyeOpenProbability?.let { String.format(Locale.US, "%.3f", it) } ?: "未提供"
                                                directRightText = pose.rightEyeOpenProbability?.let { String.format(Locale.US, "%.3f", it) } ?: "未提供"
                                            }
                                            if (pose == null || pose.leftEyeContour.size < 6 ||
                                                pose.rightEyeContour.size < 6
                                            ) {
                                                mlKitErrorText =
                                                    "ML Kit 检测到人脸，但左右眼完整轮廓不足，不能用中心点冒充完整眼部区域；" +
                                                        (if (mlKitResult.recoveryAttempts > 0)
                                                            "本轮已尝试" + mlKitResult.recoveryAttempts + "次旋转恢复，仍未获得双眼轮廓。"
                                                        else "实时恢复节流期间本帧未重复执行旋转搜索；请结合下一轮检测结果判断。")
                                            } else {
                                                val cropStarted = System.nanoTime()
                                                val leftCrop = EyeContourCropFactory.create(orientedBitmap, pose.leftEyeContour,
                                                    pose.eulerXDegrees, pose.eulerYDegrees, pose.eulerZDegrees)
                                                val rightCrop = EyeContourCropFactory.create(orientedBitmap, pose.rightEyeContour,
                                                    pose.eulerXDegrees, pose.eulerYDegrees, pose.eulerZDegrees)
                                                fun resultText(v: PairedEyeObservation?) = v?.let {
                                                    eyeStateText(it.state) + "（" + (it.openProbability?.let { q -> String.format(Locale.US, "%.3f", q) } ?: "无概率") + "）"
                                                } ?: "模型不可用"
                                                try {
                                                    if (leftCrop == null || rightCrop == null) {
                                                        val reason = "ML Kit 轮廓裁剪失败：左眼=" + (leftCrop != null) + "；右眼=" + (rightCrop != null)
                                                        mlKitErrorText = reason
                                                        openVinoLeftText = reason; openVinoRightText = reason
                                                        drowsyLeftText = reason; drowsyRightText = reason
                                                        mlKitLeftEyeText = reason; mlKitRightEyeText = reason
                                                    } else {
                                                        // The exact same two Bitmap instances are passed to all three classifiers.
                                                        val ovStart = System.nanoTime()
                                                        val ovL = activeOpenVinoClassifier?.classifyCrop(leftCrop.first, pose.leftEyeContour.size)
                                                        openVinoLeftDiagnosticsText = activeOpenVinoClassifier?.lastError.orEmpty()
                                                        val ovR = activeOpenVinoClassifier?.classifyCrop(rightCrop.first, pose.rightEyeContour.size)
                                                        openVinoRightDiagnosticsText = activeOpenVinoClassifier?.lastError.orEmpty()
                                                        openVinoTimeText = String.format(Locale.US, "%.2f ms", (System.nanoTime()-ovStart)/1_000_000.0)
                                                        openVinoLeftText = resultText(ovL)
                                                        openVinoRightText = resultText(ovR)

                                                        val dgStart = System.nanoTime()
                                                        val dgL = activeDrowsyGuardClassifier?.classifyCrop(leftCrop.first, pose.leftEyeContour.size)
                                                        drowsyLeftDiagnosticsText = activeDrowsyGuardClassifier?.lastError.orEmpty()
                                                        val dgR = activeDrowsyGuardClassifier?.classifyCrop(rightCrop.first, pose.rightEyeContour.size)
                                                        drowsyRightDiagnosticsText = activeDrowsyGuardClassifier?.lastError.orEmpty()
                                                        drowsyTimeText = String.format(Locale.US, "%.2f ms", (System.nanoTime()-dgStart)/1_000_000.0)
                                                        drowsyLeftText = resultText(dgL)
                                                        drowsyRightText = resultText(dgR)

                                                        val ocStart = System.nanoTime()
                                                        val ocL = activeEyeClassifier?.classifyCrop(leftCrop.first, leftCrop.second, pose.leftEyeContour.size)
                                                        val ocR = activeEyeClassifier?.classifyCrop(rightCrop.first, rightCrop.second, pose.rightEyeContour.size)
                                                        mlKitEyeAnalysisTime = String.format(Locale.US, "%.2f ms", (System.nanoTime()-ocStart)/1_000_000.0)
                                                        if (ocL != null && ocR != null) {
                                                            mlKitLeftEyeText = resultText(ocL.observation)
                                                            mlKitRightEyeText = resultText(ocR.observation)
                                                            val errors = listOfNotNull(ocL.errorMessage, ocR.errorMessage)
                                                            if (errors.isNotEmpty()) mlKitErrorText = errors.joinToString("；")
                                                        } else {
                                                            mlKitLeftEyeText = if (activeEyeClassifier == null) "OCEC-S 模型未初始化" else "无法判断"
                                                            mlKitRightEyeText = mlKitLeftEyeText
                                                        }
                                                        val previewWidth = maxOf(leftCrop.first.width, rightCrop.first.width)
                                                        val previewHeight = maxOf(leftCrop.first.height, rightCrop.first.height)
                                                        mlKitCropPreview = Bitmap.createBitmap(previewWidth * 2, previewHeight, Bitmap.Config.ARGB_8888).also { preview ->
                                                            val canvas = android.graphics.Canvas(preview)
                                                            val paint = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)
                                                            canvas.drawBitmap(leftCrop.first, null, android.graphics.Rect(0, 0, previewWidth, previewHeight), paint)
                                                            canvas.drawBitmap(rightCrop.first, null, android.graphics.Rect(previewWidth, 0, previewWidth * 2, previewHeight), paint)
                                                        }
                                                    }
                                                } finally {
                                                    leftCrop?.first?.recycle()
                                                    rightCrop?.first?.recycle()
                                                }
                                                if (activeOpenVinoClassifier == null) openVinoLeftText = "模型未初始化"
                                                if (activeDrowsyGuardClassifier == null) drowsyLeftText = "模型未初始化"
                                                mlKitEyeAnalysisTime = if (mlKitEyeAnalysisTime == "—")
                                                    String.format(Locale.US, "%.2f ms", (System.nanoTime()-cropStarted)/1_000_000.0)
                                                else mlKitEyeAnalysisTime
                                            }
                                        }
                                    }
                                }

                                val savedSample = if (captureRequested.compareAndSet(true, false)) {
                                    store.registerAnalysisFrame(
                                        orientedBitmap,
                                        0,
                                        requestedLighting.get()
                                    )
                                } else null

                                val now = android.os.SystemClock.elapsedRealtime()
                                val publishFrame = savedSample != null || now - lastUiUpdate.get() >= 250L
                                if (publishFrame) {
                                    lastUiUpdate.set(now)
                                    val previewBitmap = orientedBitmap
                                    workingBitmap = null
                                    ContextCompat.getMainExecutor(activity).execute {
                                        if (disposed.get()) {
                                            previewBitmap.recycle()
                                            mlKitCropPreview?.recycle()
                                            return@execute
                                        }
                                        liveFrame = previewBitmap
                                        liveMlKitFaceBounds = mlKitFaceBounds
                                        liveMlKitEyeRegionBounds = mlKitEyeRegionBounds
                                        liveMlKitLeftEyeContour = mlKitLeftContour
                                        liveMlKitRightEyeContour = mlKitRightContour
                                        liveMlKitPoseDetails = mlKitPoseSummary
                                        liveMlKitEyeCropPreview = mlKitCropPreview
                                        liveMlKitFaceCount = "检测到人脸：" + mlKitResult.faceCount + " 张；宽度≥5%且可见面积≥45%：" + mlKitEligibleFaces.size + " 张；旋转恢复：" + mlKitResult.recoveryAttempts + "次（采用 " + mlKitResult.recoveryRotationDegrees + "°）"
                                        liveMlKitFaceDetails = mlKitFaceDetailsText
                                        liveMlKitLeftEye = mlKitLeftEyeText
                                        liveMlKitRightEye = mlKitRightEyeText
                                        liveMlKitDetectionTime = String.format(Locale.US, "%.2f ms", mlKitResult.elapsedNanos / 1_000_000.0)
                                        liveMlKitEyeTime = mlKitEyeAnalysisTime
                                        liveDirectLeft = directLeftText; liveDirectRight = directRightText
                                        liveOpenVinoLeft = openVinoLeftText; liveOpenVinoRight = openVinoRightText; liveOpenVinoTime = openVinoTimeText
                                        liveOpenVinoLeftDiagnostics = openVinoLeftDiagnosticsText; liveOpenVinoRightDiagnostics = openVinoRightDiagnosticsText
                                        liveDrowsyLeftDiagnostics = drowsyLeftDiagnosticsText; liveDrowsyRightDiagnostics = drowsyRightDiagnosticsText
                                        liveDrowsyLeft = drowsyLeftText; liveDrowsyRight = drowsyRightText; liveDrowsyTime = drowsyTimeText
                                        liveMlKitError = mlKitErrorText
                                        if (savedSample != null) {
                                            scope.launch {
                                                samples = withContext(Dispatchers.IO) {
                                                    store.listSamples()
                                                }
                                            }
                                            selectedId = savedSample.id
                                            status = "已保存 ML Kit + OCEC-S 样本：" + savedSample.id
                                            capturing = false
                                        }
                                    }
                                } else {
                                    mlKitCropPreview?.recycle()
                                }
                            } catch (error: Exception) {
                                captureRequested.set(false)
                                val message = "摄像头帧分析失败：" + error.javaClass.simpleName +
                                    "：" + (error.message ?: "未知错误")
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) {
                                        liveMlKitError = message
                                        liveMlKitLeftEye = "无法判断"
                                        liveMlKitRightEye = "无法判断"
                                        liveMlKitEyeTime = "—"
                                        if (capturing) {
                                            capturing = false
                                            status = message
                                        }
                                    }
                                }
                            } catch (error: OutOfMemoryError) {
                                captureRequested.set(false)
                                val message = "摄像头帧处理内存不足：" + (error.message ?: "OutOfMemoryError")
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) {
                                        liveMlKitError = message
                                        liveMlKitLeftEye = "无法判断"
                                        liveMlKitRightEye = "无法判断"
                                        liveMlKitEyeTime = "—"
                                        if (capturing) {
                                            capturing = false
                                            status = message
                                        }
                                    }
                                }
                            } finally {
                                workingBitmap?.recycle()
                                proxy.close()
                            }
                        }

                        provider!!.bindToLifecycle(
                            activity,
                            CameraSelector.DEFAULT_FRONT_CAMERA,
                            analysis
                        )
                        boundAnalysis = analysis
                        cameraReady = true
                        status = "实验摄像头已就绪：ML Kit 独立检测人脸、提取完整双眼轮廓，并由 OCEC-S 分类。"
                    } catch (error: Exception) {
                        status = "摄像头启动失败：" + error.javaClass.simpleName +
                            "：" + (error.message ?: "未知错误")
                    }
                }, ContextCompat.getMainExecutor(activity))
            }
        }

        onDispose {
            disposed.set(true)
            captureRequested.set(false)
            boundAnalysis?.clearAnalyzer()
            runCatching { provider?.unbindAll() }
            liveFrame = null
            liveMlKitFaceBounds = null
            liveMlKitEyeRegionBounds = null
            liveMlKitLeftEyeContour = emptyList()
            liveMlKitRightEyeContour = emptyList()
            liveMlKitEyeCropPreview = null
            cameraReady = false

            val cleanup = {
                runCatching { eyeClassifier?.close() }
                runCatching { openVinoClassifier?.close() }
                runCatching { drowsyGuardClassifier?.close() }
                runCatching { mlKitFaceDetector?.close() }
                analysisExecutor?.shutdown()
            }
            if (analysisExecutor != null) {
                runCatching {
                    analysisExecutor.execute { cleanup() }
                }.onFailure { cleanup() }
            } else {
                cleanup()
            }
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
                    "照片仅保存到 SleepMate 应用内部私有目录，不进入系统相册、不上传网络。建议同一光照下分别采集正脸、左右转头（Yaw）、抬头/低头（Pitch）、头部左右倾斜（Roll）及组合姿势，并记录真实左右眼状态。",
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
                                Canvas(Modifier.matchParentSize()) {
                                    val scale = minOf(size.width / currentFrame.width, size.height / currentFrame.height)
                                    val imageWidth = currentFrame.width * scale
                                    val imageHeight = currentFrame.height * scale
                                    val offsetX = (size.width - imageWidth) / 2f
                                    val offsetY = (size.height - imageHeight) / 2f
                                    val strokeWidth = 2.dp.toPx()
                                    fun drawOrientedRegion(region: OrientedRegion?, color: Color) {
                                        val points = region?.corners ?: return
                                        if (points.size != 4) return
                                        val path = Path().apply {
                                            moveTo(offsetX + points[0].x * scale, offsetY + points[0].y * scale)
                                            for (index in 1 until points.size) {
                                                lineTo(offsetX + points[index].x * scale, offsetY + points[index].y * scale)
                                            }
                                            close()
                                        }
                                        drawPath(path, color, style = Stroke(width = strokeWidth))
                                    }
                                    drawOrientedRegion(liveMlKitFaceBounds, Color(0xFFFF9800))
                                    drawOrientedRegion(liveMlKitEyeRegionBounds, Color(0xFFFF4081))
                                    fun drawContour(points: List<FaceKeypoint>, color: Color) {
                                        if (points.size < 3) return
                                        val path = Path().apply {
                                            moveTo(offsetX + points[0].x * scale, offsetY + points[0].y * scale)
                                            points.drop(1).forEach {
                                                lineTo(offsetX + it.x * scale, offsetY + it.y * scale)
                                            }
                                            close()
                                        }
                                        drawPath(path, color, style = Stroke(width = strokeWidth * 1.5f))
                                    }
                                    drawContour(liveMlKitLeftEyeContour, Color(0xFFFFEB3B))
                                    drawContour(liveMlKitRightEyeContour, Color(0xFFFF80AB))
                                }
                            }
                        } else {
                            Box(
                                Modifier.fillMaxWidth().height(300.dp),
                                contentAlignment = Alignment.Center
                            ) { Text("正在获取摄像头分析帧……") }
                        }
                        Card(Modifier.fillMaxWidth()) {
                            Column(Modifier.padding(8.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                                Text("ML Kit 独立人脸 + 完整眼轮廓定位 + OCEC-S（橙框/粉框）", style = MaterialTheme.typography.titleSmall)
                                Text(liveMlKitFaceCount, style = MaterialTheme.typography.bodySmall)
                                Text("人脸框、姿态角与眼轮廓：\\n" + liveMlKitFaceDetails, style = MaterialTheme.typography.bodySmall)
                                Text(liveMlKitPoseDetails, style = MaterialTheme.typography.bodySmall)
                                liveMlKitEyeCropPreview?.let { crop ->
                                    Text("左右眼完整轮廓生成的实际 OCEC-S 模型输入裁剪（左/右并排）",
                                        style = MaterialTheme.typography.bodySmall)
                                    Image(
                                        bitmap = crop.asImageBitmap(),
                                        contentDescription = "ML Kit 双眼区域实际裁剪预览",
                                        contentScale = ContentScale.Fit,
                                        modifier = Modifier.fillMaxWidth().height(100.dp)
                                    )
                                }
                                Text("左眼：" + liveMlKitLeftEye, style = MaterialTheme.typography.bodySmall)
                                Text("右眼：" + liveMlKitRightEye, style = MaterialTheme.typography.bodySmall)
                                Text("① ML Kit 自身眼睑概率：左 " + liveDirectLeft + "；右 " + liveDirectRight, style = MaterialTheme.typography.bodySmall)
                                Text("② OCEC-S：左 " + liveMlKitLeftEye + "；右 " + liveMlKitRightEye + "；耗时 " + liveMlKitEyeTime, style = MaterialTheme.typography.bodySmall)
                                Text("③ OpenVINO open-closed-eye-0001：左 " + liveOpenVinoLeft + "；右 " + liveOpenVinoRight + "；耗时 " + liveOpenVinoTime, style = MaterialTheme.typography.bodySmall)
                                Text("④ DrowsyGuard eye_state_cnn：左 " + liveDrowsyLeft + "；右 " + liveDrowsyRight + "；耗时 " + liveDrowsyTime, style = MaterialTheme.typography.bodySmall)
                                if (liveOpenVinoError.isNotBlank()) Text("OpenVINO：" + liveOpenVinoError, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
                                if (liveOpenVinoLeftDiagnostics.isNotBlank()) Text("OpenVINO 左眼原始诊断：" + liveOpenVinoLeftDiagnostics, style = MaterialTheme.typography.bodySmall)
                                if (liveOpenVinoRightDiagnostics.isNotBlank()) Text("OpenVINO 右眼原始诊断：" + liveOpenVinoRightDiagnostics, style = MaterialTheme.typography.bodySmall)
                                if (liveDrowsyLeftDiagnostics.isNotBlank()) Text("DrowsyGuard 左眼原始诊断：" + liveDrowsyLeftDiagnostics, style = MaterialTheme.typography.bodySmall)
                                if (liveDrowsyRightDiagnostics.isNotBlank()) Text("DrowsyGuard 右眼原始诊断：" + liveDrowsyRightDiagnostics, style = MaterialTheme.typography.bodySmall)
                                if (liveDrowsyError.isNotBlank()) Text("DrowsyGuard：" + liveDrowsyError, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
                                Text("ML Kit 人脸检测耗时：" + liveMlKitDetectionTime, style = MaterialTheme.typography.bodySmall)
                                if (liveMlKitError.isNotBlank()) {
                                    Text("状态：" + liveMlKitError, style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.error)
                                }
                            }
                        }
                        Text(
                            "画面框颜色：ML Kit 橙色人脸框/粉色双眼区域框，黄/粉线为 ML Kit 左右眼完整轮廓。ML Kit独立检测人脸并以完整眼轮廓生成左右眼模型输入裁剪。ML Kit的Euler X/Y用于姿态相关裁剪边界扩展，Euler Z与轮廓主轴核对Roll方向；初次检测失败或双眼轮廓不完整时，独立尝试旋转原图并把检测坐标映射回原图。旋转恢复次数、采用角度和实际模型输入裁剪均显示在ML Kit面板。注意ML Kit轮廓模式只为最显著人脸提供轮廓，极端侧转仍可能缺失眼部轮廓；本实验不参与正式睡眠判断。",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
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
                        Box(Modifier.fillMaxWidth().height(220.dp)) {
                            Image(
                                bitmap = bitmap.asImageBitmap(),
                                contentDescription = "实验样本照片",
                                contentScale = ContentScale.Fit,
                                modifier = Modifier.fillMaxSize()
                            )
                            Canvas(Modifier.matchParentSize()) {
                                val scale = minOf(size.width / bitmap.width, size.height / bitmap.height)
                                val imageWidth = bitmap.width * scale
                                val imageHeight = bitmap.height * scale
                                val offsetX = (size.width - imageWidth) / 2f
                                val offsetY = (size.height - imageHeight) / 2f
                                val strokeWidth = 2.dp.toPx()
                                fun drawOrientedRegion(region: OrientedRegion?, color: Color) {
                                    val points = region?.corners ?: return
                                    if (points.size != 4) return
                                    val path = Path().apply {
                                        moveTo(offsetX + points[0].x * scale, offsetY + points[0].y * scale)
                                        for (index in 1 until points.size) {
                                            lineTo(offsetX + points[index].x * scale, offsetY + points[index].y * scale)
                                        }
                                        close()
                                    }
                                    drawPath(path, color, style = Stroke(width = strokeWidth))
                                }
                                drawOrientedRegion(samplePreviewFaceBounds, Color(0xFFFF9800))
                                drawOrientedRegion(samplePreviewEyeBounds, Color(0xFFFF4081))
                            }
                        }
                    } else {
                        Text("正在加载样本缩略预览……", style = MaterialTheme.typography.bodySmall)
                    }
                    Text(
                        SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault())
                            .format(Date(selectedSample.capturedAtMillis)),
                        style = MaterialTheme.typography.bodySmall
                    )
                    Text("核对光照环境，并按照片中的真实状态填写双眼睁闭与可见性；左右眼按被拍摄者自身左右区分。被遮挡或无法确认的眼睛不得标成闭眼。不要按算法结果填写。")
                    LightingConditionPicker(lightingCondition) { lightingCondition = it }
                    EyeLabelPicker("左眼状态", leftLabel) { leftLabel = it }
                    EyeLabelPicker("右眼状态", rightLabel) { rightLabel = it }
                    EyeVisibilityPicker("左眼可见性", leftVisibility) {
                        leftVisibility = it
                        if (it != SampleEyeVisibility.VISIBLE) leftLabel = SampleEyeLabel.UNCERTAIN
                    }
                    EyeVisibilityPicker("右眼可见性", rightVisibility) {
                        rightVisibility = it
                        if (it != SampleEyeVisibility.VISIBLE) rightLabel = SampleEyeLabel.UNCERTAIN
                    }
                    Button(
                        onClick = {
                            runCatching {
                                store.saveLabels(selectedSample.id, leftLabel, rightLabel, lightingCondition, leftVisibility, rightVisibility)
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
                            status = "正在运行识别、Roll 校正和头部姿态对照……"
                            scope.launch {
                                runCatching {
                                    withContext(Dispatchers.Default) {
                                        RecognitionExperimentRunner.run(selectedSample, activity.applicationContext)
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
                        else Text("运行识别与姿态对照")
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
                                Text("识别与姿态对照结果", style = MaterialTheme.typography.titleMedium)
                                Text("样本：${result.sampleId}；光照：${result.lightingCondition.displayName}")
                                Text("各路径统一使用同一张原始彩色样本、同一尺寸和方向；增强及 Roll 校正均只作用于独立副本，左右眼状态统一由 OCEC-S 分类。")
                                val primary = result.paths.firstOrNull()
                                if (primary == null) {
                                    Text("没有可显示的识别结果。", color = MaterialTheme.colorScheme.error)
                                } else {
                                    Text("原始样本", style = MaterialTheme.typography.titleSmall)
                                    FaceDetectionOverlay(
                                        bitmap = primary.bitmap,
                                        faceBoxes = primary.faceBoxes,
                                        detectorLabel = "ML Kit"
                                    )
                                    if (primary.detectionError != null) {
                                        Text("检测失败：${primary.detectionError}", color = MaterialTheme.colorScheme.error)
                                    } else {
                                        Text("检测人脸：${primary.faceCount}；符合尺寸与可见面积条件：${primary.eligibleFaceCount}")
                                        Text("左眼：${eyeStateText(primary.observation.leftEye?.state)}（${primary.observation.leftEye?.openProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无概率"}）")
                                        Text("右眼：${eyeStateText(primary.observation.rightEye?.state)}（${primary.observation.rightEye?.openProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无概率"}）")
                                        Text("眼部定位：ML Kit 完整左右眼轮廓裁剪；左眼 ${if (primary.observation.leftEye?.landmarkDetected == true) "有效" else "无效/无法定位"}；右眼 ${if (primary.observation.rightEye?.landmarkDetected == true) "有效" else "无效/无法定位"}；睁闭眼由 OCEC-S 分类。")
                                        Text("人工标注：左眼 ${selectedSample.leftEye.displayName}/${selectedSample.leftEyeVisibility.displayName}；右眼 ${selectedSample.rightEye.displayName}/${selectedSample.rightEyeVisibility.displayName}")
                                        Text("人工标注对照：左眼 ${accuracyText(primary.leftEyeCorrect)}；右眼 ${accuracyText(primary.rightEyeCorrect)}")
                                    }
                                    TextButton(onClick = { showSampleTechnicalDetails = !showSampleTechnicalDetails }) {
                                        Text(if (showSampleTechnicalDetails) "收起技术详情" else "查看技术详情")
                                    }
                                    if (showSampleTechnicalDetails) {
                                        Text("ML Kit 定位与 OCEC-S 推理：${primary.inferenceNanos / 1_000_000} ms")
                                        Text("平均亮度：${String.format(Locale.US, "%.1f", primary.meanLuma)}；标准差：${String.format(Locale.US, "%.1f", primary.standardDeviation)}")
                                        Text("高光裁切比例（像素值≥250）：${String.format(Locale.US, "%.2f%%", primary.highlightClipRatio * 100f)}")
                                        Text("头部姿态：Yaw ${angleText(primary.observation.yawDegrees)}；Pitch ${angleText(primary.observation.pitchDegrees)}；Euler Roll ${angleText(primary.observation.rollEulerDegrees)}")
                                        Text("双眼连线 Roll：${angleText(primary.observation.eyeLineRollDegrees)}")
                                    }
                                }
                                if (result.paths.size > 1) {
                                    TextButton(onClick = { showEnhancementComparison = !showEnhancementComparison }) {
                                        Text(if (showEnhancementComparison) "收起图像增强对照" else "展开图像增强对照（Gamma/CLAHE、软件 EV）")
                                    }
                                    if (showEnhancementComparison) {
                                        result.paths.drop(1).forEach { path ->
                                            Card(Modifier.fillMaxWidth()) {
                                                Column(Modifier.padding(8.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                                                    Text(path.pathName, style = MaterialTheme.typography.titleSmall)
                                                    FaceDetectionOverlay(bitmap = path.bitmap, faceBoxes = path.faceBoxes, detectorLabel = "ML Kit")
                                                    if (path.detectionError != null) {
                                                        Text("检测失败：${path.detectionError}", color = MaterialTheme.colorScheme.error)
                                                    } else {
                                                        Text("左眼：${eyeStateText(path.observation.leftEye?.state)}；右眼：${eyeStateText(path.observation.rightEye?.state)}")
                                                        Text("人工标注对照：左眼 ${accuracyText(path.leftEyeCorrect)}；右眼 ${accuracyText(path.rightEyeCorrect)}")
                                                    }
                                                    Text("增强处理：${path.enhancementNanos / 1_000_000} ms；ML Kit + OCEC-S：${path.inferenceNanos / 1_000_000} ms")
                                                }
                                            }
                                        }
                                    }
                                }
                                Text(
                                    "眼部结构线索只用于发现关键点/轮廓缺失，不单独认定遮挡或闭眼；被遮挡/不确定的人工标注不参与准确率统计。C/D 的 +1 EV 是软件亮度模拟。UNKNOWN 不计为正确或错误。",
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
            "当前对照仅在本机运行：每张样本的原始图及增强图只交给 ML Kit 独立检测；ML Kit 使用 Euler X/Y/Z 和完整左右眼轮廓生成姿态感知裁剪。两组统一使用 OCEC-S 分类睁闭眼，便于比较检测框、眼部裁剪和分类准确性；多张合格人脸时选择最显著/有完整轮廓的人脸。ML Kit旋转恢复只在初次检测或轮廓缺失时触发，仍不能保证极端侧转/遮挡时恢复。实验结果不进入正式睡眠判断。",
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
private fun FaceDetectionOverlay(
    bitmap: Bitmap,
    faceBoxes: List<NormalizedFaceBox>,
    detectorLabel: String
) {
    Box(Modifier.fillMaxWidth().height(125.dp)) {
        Image(
            bitmap = bitmap.asImageBitmap(),
            contentDescription = detectorLabel + " 人脸检测框",
            contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxSize()
        )
        Canvas(Modifier.matchParentSize()) {
            val scale = minOf(size.width / bitmap.width, size.height / bitmap.height)
            val imageWidth = bitmap.width * scale
            val imageHeight = bitmap.height * scale
            val offsetX = (size.width - imageWidth) / 2f
            val offsetY = (size.height - imageHeight) / 2f
            val strokeWidth = 2.dp.toPx()

            fun drawNormalizedBox(box: NormalizedFaceBox, color: Color) {
                val values = listOf(box.left, box.top, box.right, box.bottom)
                if (values.any { !it.isFinite() }) return
                val left = offsetX + box.left * imageWidth
                val top = offsetY + box.top * imageHeight
                val right = offsetX + box.right * imageWidth
                val bottom = offsetY + box.bottom * imageHeight
                if (right <= left || bottom <= top) return
                drawRect(
                    color = color,
                    topLeft = Offset(left, top),
                    size = DrawSize(right - left, bottom - top),
                    style = Stroke(width = strokeWidth)
                )
            }

            val boxColor = if (detectorLabel == "ML Kit") Color(0xFFFF9800) else Color(0xFF3B82F6)
            faceBoxes.forEach { drawNormalizedBox(it, boxColor) }
        }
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

@Composable
private fun EyeVisibilityPicker(
    title: String,
    selected: SampleEyeVisibility,
    onSelect: (SampleEyeVisibility) -> Unit
) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(title, style = MaterialTheme.typography.labelLarge)
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            SampleEyeVisibility.entries.forEach { value ->
                Row(verticalAlignment = Alignment.CenterVertically) {
                    RadioButton(selected = selected == value, onClick = { onSelect(value) })
                    Text(value.displayName, style = MaterialTheme.typography.bodySmall)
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

private fun angleText(value: Float?): String = value?.takeIf { it.isFinite() }?.let { String.format(Locale.US, "%.1f°", it) } ?: "未知/无关键点"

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
