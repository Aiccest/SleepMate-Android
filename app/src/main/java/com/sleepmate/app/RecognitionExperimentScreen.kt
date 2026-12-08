package com.sleepmate.app

import android.graphics.Bitmap
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.TotalCaptureResult
import android.util.Log
import android.graphics.Matrix
import android.view.OrientationEventListener
import android.view.Surface
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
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
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.activity.ComponentActivity
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.roundToInt

// Experimental camera compensation and eye-model diagnostics never feed formal protection.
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
    var liveOriginalFrame by remember { mutableStateOf<Bitmap?>(null) }
    var liveFrame by remember { mutableStateOf<Bitmap?>(null) }
    var liveMlKitFaceBounds by remember { mutableStateOf<OrientedRegion?>(null) }
    var liveMlKitEyeRegionBounds by remember { mutableStateOf<OrientedRegion?>(null) }
    var liveMlKitLeftEyeContour by remember { mutableStateOf(emptyList<FaceKeypoint>()) }
    var liveMlKitRightEyeContour by remember { mutableStateOf(emptyList<FaceKeypoint>()) }
    var liveMlKitPoseDetails by remember { mutableStateOf("等待姿态与轮廓数据") }
    var liveMlKitEyeCropPreview by remember { mutableStateOf<Bitmap?>(null) }
    var liveMlKitFaceCount by remember { mutableStateOf("等待") }
    var liveMlKitFaceDetails by remember { mutableStateOf("等待检测结果") }
    var liveMlKitDetectionTime by remember { mutableStateOf("—") }
    var liveMlKitError by remember { mutableStateOf("") }
    var liveExposureStatus by remember { mutableStateOf("等待摄像头启动") }
    var liveDirectLeft by remember { mutableStateOf("未提供") }; var liveDirectRight by remember { mutableStateOf("未提供") }
    var liveOpenVinoLeft by remember { mutableStateOf("等待") }; var liveOpenVinoRight by remember { mutableStateOf("等待") }; var liveOpenVinoTime by remember { mutableStateOf("—") }; var liveOpenVinoError by remember { mutableStateOf("") }
    var cameraReady by remember { mutableStateOf(false) }

    // Do not manually recycle bitmaps when these state values change.
    // Compose may still be drawing the previous ImageBitmap on another frame;
    // Bitmap is reclaimed by GC after the old composition releases its reference.

    DisposableEffect(activity, cameraGranted, protectionRunning, deviceOrientation, displayRotation) {
        val disposed = AtomicBoolean(false)
        var provider: ProcessCameraProvider? = null
        var boundAnalysis: ImageAnalysis? = null
        var mlKitFaceDetector: MlKitFaceDetector? = null
        var openVinoClassifier: OpenVinoEyeClassifier? = null
        var exposureController: CameraExposureController? = null
        val exposureControllerRef = AtomicReference<CameraExposureController?>(null)
        val analysisExecutor = if (cameraGranted && !protectionRunning) {
            Executors.newSingleThreadExecutor()
        } else null
        val lastUiUpdate = AtomicLong(0L)

        cameraReady = false

        if (cameraGranted && !protectionRunning && analysisExecutor != null) {
            try { mlKitFaceDetector = MlKitFaceDetector(activity.applicationContext, includeEyeClassification = true) }
            catch (error: Exception) { liveMlKitError = "ML Kit 初始化失败：" + (error.message ?: error.javaClass.simpleName) }
            try { openVinoClassifier = OpenVinoEyeClassifier(activity.applicationContext) }
            catch (error: Exception) { liveOpenVinoError = "初始化失败：" + (error.message ?: error.javaClass.simpleName) }
            val activeMlKitFaceDetector = mlKitFaceDetector
            val activeOpenVinoClassifier = openVinoClassifier
            if (activeMlKitFaceDetector != null) {
                val future = ProcessCameraProvider.getInstance(activity)
                future.addListener({
                    if (disposed.get()) return@addListener
                    try {
                        provider = future.get()
                        val analysisBuilder = ImageAnalysis.Builder()
                            .setTargetRotation(displayRotation)
                            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        Camera2Interop.Extender(analysisBuilder).setSessionCaptureCallback(
                            object : CameraCaptureSession.CaptureCallback() {
                                override fun onCaptureCompleted(
                                    session: CameraCaptureSession,
                                    request: CaptureRequest,
                                    result: TotalCaptureResult
                                ) {
                                    exposureControllerRef.get()?.onCaptureResult(result)
                                }
                            }
                        )
                        val analysis = analysisBuilder.build()

                        analysis.setAnalyzer(analysisExecutor) { proxy ->
                            var workingBitmap: Bitmap? = null
                            try {
                                // Camera exposure compensation adjusts subsequent captured frames.
                                // ML Kit processes the camera-produced, compensated frame.
                                runCatching { exposureControllerRef.get()?.onImageFrame(proxy) }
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
                                var directLeftText = "未提供"; var directRightText = "未提供"
                                var openVinoLeftText = "无法判断"; var openVinoRightText = "无法判断"; var openVinoTimeText = "—"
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
                                                    } else {
                                                        val enhancementFrameId = System.nanoTime()
                                                        val enhancedLeftCrop = EyeBitmapEnhancer.enhanceGammaClahe(leftCrop.first, enhancementFrameId)
                                                        val enhancedRightCrop = EyeBitmapEnhancer.enhanceGammaClahe(rightCrop.first, enhancementFrameId)
                                                        try {
                                                            // OpenVINO receives the exact enhanced crops shown in the preview.
                                                            val ovStart = System.nanoTime()
                                                            val ovL = activeOpenVinoClassifier?.classifyCrop(enhancedLeftCrop, pose.leftEyeContour.size)
                                                            val ovR = activeOpenVinoClassifier?.classifyCrop(enhancedRightCrop, pose.rightEyeContour.size)
                                                            openVinoTimeText = String.format(Locale.US, "%.2f ms", (System.nanoTime()-ovStart)/1_000_000.0)
                                                            openVinoLeftText = resultText(ovL)
                                                            openVinoRightText = resultText(ovR)
                                                            val previewWidth = maxOf(enhancedLeftCrop.width, enhancedRightCrop.width)
                                                            val previewHeight = maxOf(enhancedLeftCrop.height, enhancedRightCrop.height)
                                                            mlKitCropPreview = Bitmap.createBitmap(previewWidth * 2, previewHeight, Bitmap.Config.ARGB_8888).also { preview ->
                                                                val canvas = android.graphics.Canvas(preview)
                                                                val paint = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)
                                                                canvas.drawBitmap(enhancedLeftCrop, null, android.graphics.Rect(0, 0, previewWidth, previewHeight), paint)
                                                                canvas.drawBitmap(enhancedRightCrop, null, android.graphics.Rect(previewWidth, 0, previewWidth * 2, previewHeight), paint)
                                                            }
                                                        } finally {
                                                            enhancedLeftCrop.recycle()
                                                            enhancedRightCrop.recycle()
                                                        }
                                                    }
                                                } finally {
                                                    leftCrop?.first?.recycle()
                                                    rightCrop?.first?.recycle()
                                                }
                                                if (activeOpenVinoClassifier == null) openVinoLeftText = "模型未初始化"
                                            }
                                        }
                                    }
                                }
                                val now = android.os.SystemClock.elapsedRealtime()
                                val publishFrame = now - lastUiUpdate.get() >= 250L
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
                                        if (liveOriginalFrame == null) liveOriginalFrame = previewBitmap.copy(Bitmap.Config.ARGB_8888, false)
                                        liveFrame = previewBitmap
                                        liveMlKitFaceBounds = mlKitFaceBounds
                                        liveMlKitEyeRegionBounds = mlKitEyeRegionBounds
                                        liveMlKitLeftEyeContour = mlKitLeftContour
                                        liveMlKitRightEyeContour = mlKitRightContour
                                        liveMlKitPoseDetails = mlKitPoseSummary
                                        liveMlKitEyeCropPreview = mlKitCropPreview
                                        liveMlKitFaceCount = "检测到人脸：" + mlKitResult.faceCount + " 张；宽度≥5%且可见面积≥45%：" + mlKitEligibleFaces.size + " 张；旋转恢复：" + mlKitResult.recoveryAttempts + "次（采用 " + mlKitResult.recoveryRotationDegrees + "°）"
                                        liveMlKitFaceDetails = mlKitFaceDetailsText
                                        liveMlKitDetectionTime = String.format(Locale.US, "%.2f ms", mlKitResult.elapsedNanos / 1_000_000.0)
                                        liveDirectLeft = directLeftText; liveDirectRight = directRightText
                                        liveOpenVinoLeft = openVinoLeftText; liveOpenVinoRight = openVinoRightText; liveOpenVinoTime = openVinoTimeText
                                        liveMlKitError = mlKitErrorText

                                    }
                                } else {
                                    mlKitCropPreview?.recycle()
                                }
                            } catch (error: Exception) {

                                val message = "摄像头帧分析失败：" + error.javaClass.simpleName +
                                    "：" + (error.message ?: "未知错误")
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) {
                                        liveMlKitError = message
                                                                                                                                
                                    }
                                }
                            } catch (error: OutOfMemoryError) {

                                val message = "摄像头帧处理内存不足：" + (error.message ?: "OutOfMemoryError")
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) {
                                        liveMlKitError = message
                                                                                                                                
                                    }
                                }
                            } finally {
                                workingBitmap?.recycle()
                                proxy.close()
                            }
                        }

                        val boundCamera = provider!!.bindToLifecycle(
                            activity,
                            CameraSelector.DEFAULT_FRONT_CAMERA,
                            analysis
                        )
                        exposureController = runCatching {
                            CameraExposureController(
                                boundCamera,
                                ContextCompat.getMainExecutor(activity)
                            ) { message -> Log.d("SleepMateExposure", message) }
                        }.onFailure {
                            Log.w("SleepMateExposure", "实验页自动曝光补偿初始化失败", it)
                        }.getOrNull()
                        exposureControllerRef.set(exposureController)
                        liveExposureStatus = if (exposureController != null) {
                            "已连接摄像头自动曝光控制；正在采样亮度并按设备能力调整后续帧"
                        } else {
                            "自动曝光补偿未启用：控制器初始化失败，ML Kit 将继续处理摄像头当前曝光帧"
                        }
                        boundAnalysis = analysis
                        cameraReady = true
                    } catch (error: Exception) {
                        liveMlKitError = "摄像头启动失败：" + error.javaClass.simpleName +
                            "：" + (error.message ?: "未知错误")
                    }
                }, ContextCompat.getMainExecutor(activity))
            }
        }

        onDispose {
            disposed.set(true)

            boundAnalysis?.clearAnalyzer()
            runCatching { provider?.unbindAll() }
            liveFrame = null
            liveOriginalFrame = null
            liveMlKitFaceBounds = null
            liveMlKitEyeRegionBounds = null
            liveMlKitLeftEyeContour = emptyList()
            liveMlKitRightEyeContour = emptyList()
            liveMlKitEyeCropPreview = null
            liveExposureStatus = "摄像头已停止"
            cameraReady = false

            val cleanup = {
                runCatching { exposureController?.close() }
                runCatching { openVinoClassifier?.close() }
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
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("前置摄像头实时识别", style = MaterialTheme.typography.titleMedium)
                Text("实验仅用于观察 ML Kit、图像增强与 OpenVINO 的实时处理，不参与正式睡眠判断，也不会保存分析样本。",
                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                when {
                    protectionRunning -> Text("正式保护正在运行。请先在首页主动停止保护，再进入实验；实验不会替你停止正式保护。", color = MaterialTheme.colorScheme.error)
                    !cameraGranted -> { Text("需要摄像头权限才能进行实时识别。"); Button(onClick = onRequestCamera) { Text("授权摄像头") } }
                    else -> {
                        val originalFrame = liveOriginalFrame
                        val compensatedFrame = liveFrame
                        if (originalFrame != null || compensatedFrame != null) {
                            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                    Text("原始画面", style = MaterialTheme.typography.labelMedium)
                                    originalFrame?.let { Image(it.asImageBitmap(), "摄像头自动曝光调整前的基准画面", contentScale = ContentScale.Fit, modifier = Modifier.fillMaxWidth().height(145.dp)) }
                                }
                                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                    Text("自动曝光补偿画面（实时）", style = MaterialTheme.typography.labelMedium)
                                    compensatedFrame?.let { frame ->
                                        Box(Modifier.fillMaxWidth().height(145.dp)) {
                                            Image(frame.asImageBitmap(), "摄像头自动曝光补偿后的实时画面",
                                                contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
                                            Canvas(Modifier.matchParentSize()) {
                                                val scale = minOf(size.width / frame.width, size.height / frame.height)
                                                val imageWidth = frame.width * scale
                                                val imageHeight = frame.height * scale
                                                val offsetX = (size.width - imageWidth) / 2f
                                                val offsetY = (size.height - imageHeight) / 2f
                                                val strokeWidth = 2.dp.toPx()
                                                fun drawRegion(region: OrientedRegion?, color: Color) {
                                                    val points = region?.corners ?: return
                                                    if (points.size != 4) return
                                                    val path = Path().apply {
                                                        moveTo(offsetX + points[0].x * scale, offsetY + points[0].y * scale)
                                                        points.drop(1).forEach { lineTo(offsetX + it.x * scale, offsetY + it.y * scale) }
                                                        close()
                                                    }
                                                    drawPath(path, color, style = Stroke(width = strokeWidth))
                                                }
                                                drawRegion(liveMlKitFaceBounds, Color(0xFFFF9800))
                                                drawRegion(liveMlKitEyeRegionBounds, Color(0xFFFF4081))
                                                fun drawContour(points: List<FaceKeypoint>, color: Color) {
                                                    if (points.size < 3) return
                                                    val path = Path().apply {
                                                        moveTo(offsetX + points[0].x * scale, offsetY + points[0].y * scale)
                                                        points.drop(1).forEach { lineTo(offsetX + it.x * scale, offsetY + it.y * scale) }
                                                        close()
                                                    }
                                                    drawPath(path, color, style = Stroke(width = strokeWidth * 1.5f))
                                                }
                                                drawContour(liveMlKitLeftEyeContour, Color(0xFFFFEB3B))
                                                drawContour(liveMlKitRightEyeContour, Color(0xFFFF80AB))
                                            }
                                        }
                                    }
                                }
                            }
                            Text("左侧为摄像头启动时的基准帧；右侧为自动曝光控制后的当前帧。暗光时才提高整图曝光，正常或强光环境不主动增亮。",
                                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        } else Box(Modifier.fillMaxWidth().height(180.dp), contentAlignment = Alignment.Center) { Text("正在获取摄像头分析帧……") }
                        Card(Modifier.fillMaxWidth()) {
                            Column(Modifier.padding(8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                Text("ML Kit 独立人脸检测与左右眼完整轮廓", style = MaterialTheme.typography.titleSmall)
                                Text(liveMlKitFaceCount, style = MaterialTheme.typography.bodySmall)
                                Text("检测信息：\n" + liveMlKitFaceDetails, style = MaterialTheme.typography.bodySmall)
                                Text(liveMlKitPoseDetails, style = MaterialTheme.typography.bodySmall)
                                liveMlKitEyeCropPreview?.let { crop ->
                                    Text("Gamma + CLAHE 增强后的 OpenVINO 实际左右眼输入（与预览完全相同）", style = MaterialTheme.typography.bodySmall)
                                    Image(crop.asImageBitmap(), "增强后的左右眼实际模型输入", contentScale = ContentScale.Fit, modifier = Modifier.fillMaxWidth().height(105.dp))
                                }
                                Text("摄像头整图自动曝光补偿：" + liveExposureStatus, style = MaterialTheme.typography.bodySmall,
                                    color = if (liveExposureStatus.startsWith("自动曝光补偿未启用")) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant)
                                Text("ML Kit 眼睑概率（相机实际曝光帧）：左 " + liveDirectLeft + "；右 " + liveDirectRight, style = MaterialTheme.typography.bodySmall)
                                Text("OpenVINO（Gamma + CLAHE 增强裁剪图）：左 " + liveOpenVinoLeft + "；右 " + liveOpenVinoRight + "；耗时 " + liveOpenVinoTime, style = MaterialTheme.typography.bodySmall)
                                if (liveOpenVinoError.isNotBlank()) Text("OpenVINO：" + liveOpenVinoError, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
                                Text("ML Kit 检测耗时：" + liveMlKitDetectionTime, style = MaterialTheme.typography.bodySmall)
                                if (liveMlKitError.isNotBlank()) Text("状态：" + liveMlKitError, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                            }
                        }
                    }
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



private fun rotateAnalysisFrame(source: Bitmap, rotationDegrees: Int): Bitmap {
    val normalized = ((rotationDegrees % 360) + 360) % 360
    if (normalized == 0) return source
    val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
    return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
}
