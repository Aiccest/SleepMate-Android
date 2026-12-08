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
    var liveFaceBounds by remember { mutableStateOf<OrientedRegion?>(null) }
    var liveEyeRegionBounds by remember { mutableStateOf<OrientedRegion?>(null) }
    var liveMlKitFaceBounds by remember { mutableStateOf<OrientedRegion?>(null) }
    var liveMlKitEyeRegionBounds by remember { mutableStateOf<OrientedRegion?>(null) }
    var liveMlKitLeftEyeContour by remember { mutableStateOf(emptyList<MediaPipeFaceKeypoint>()) }
    var liveMlKitRightEyeContour by remember { mutableStateOf(emptyList<MediaPipeFaceKeypoint>()) }
    var liveMlKitPoseDetails by remember { mutableStateOf("等待姿态与轮廓数据") }
    var liveMlKitEyeCropPreview by remember { mutableStateOf<Bitmap?>(null) }
    var liveMlKitFaceCount by remember { mutableStateOf("等待") }
    var liveMlKitFaceDetails by remember { mutableStateOf("等待检测结果") }
    var liveMlKitLeftEye by remember { mutableStateOf("无法判断") }
    var liveMlKitRightEye by remember { mutableStateOf("无法判断") }
    var liveMlKitDetectionTime by remember { mutableStateOf("—") }
    var liveMlKitEyeTime by remember { mutableStateOf("—") }
    var liveMlKitError by remember { mutableStateOf("") }
    var samplePreviewFaceBounds by remember { mutableStateOf<OrientedRegion?>(null) }
    var samplePreviewEyeBounds by remember { mutableStateOf<OrientedRegion?>(null) }
    var liveMediaPipeFaceCount by remember { mutableStateOf("等待") }
    var liveMediaPipeFaceDetails by remember { mutableStateOf("等待检测结果") }
    var liveMediaPipeDetectionTime by remember { mutableStateOf("—") }
    var liveMediaPipeLeftEye by remember { mutableStateOf("无法判断") }
    var liveMediaPipeRightEye by remember { mutableStateOf("无法判断") }
    var liveMediaPipeEyeAnalysisTime by remember { mutableStateOf("—") }
    var liveMediaPipeError by remember { mutableStateOf("") }
    var liveDrowsyGuardLeftEye by remember { mutableStateOf("等待") }
    var liveDrowsyGuardRightEye by remember { mutableStateOf("等待") }
    var liveDrowsyGuardTime by remember { mutableStateOf("—") }
    var liveDrowsyGuardStatus by remember { mutableStateOf("等待模型初始化") }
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
        samplePreviewFaceBounds = null
        samplePreviewEyeBounds = null
        if (imagePath != null) {
            kotlinx.coroutines.yield()
            val previewData = withContext(Dispatchers.IO) {
                val bitmap = decodeExperimentPreview(imagePath)
                if (bitmap == null) return@withContext Triple(null, null, null)
                val detector = runCatching { MediaPipeBlazeFaceDetector(activity.applicationContext) }.getOrNull()
                try {
                    val detection = detector?.detect(bitmap)
                    val eligible = detection?.faces.orEmpty().filter { face ->
                        face.left.isFinite() && face.top.isFinite() && face.right.isFinite() && face.bottom.isFinite() &&
                            face.right > face.left && face.bottom > face.top &&
                            (face.right - face.left) / bitmap.width.toFloat() >= 0.05f &&
                            faceVisibleAreaRatio(face, bitmap.width, bitmap.height) >= MIN_VISIBLE_FACE_AREA_RATIO
                    }
                    val face = eligible.singleOrNull()
                    val faceRegion = face?.let { orientedFaceRegion(it) }
                    val eyeRegion = face?.let { bilateralEyeRegion(it, bitmap.width, bitmap.height) }
                    Triple(bitmap, faceRegion, eyeRegion)
                } finally {
                    runCatching { detector?.close() }
                }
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
        var faceDetector: MediaPipeBlazeFaceDetector? = null
        var mlKitFaceDetector: MlKitFaceDetector? = null
        var eyeClassifier: OcecEyeClassifier? = null
        var drowsyGuardClassifier: DrowsyGuardEyeClassifier? = null
        val analysisExecutor = if (cameraGranted && !protectionRunning) {
            Executors.newSingleThreadExecutor()
        } else null
        val lastUiUpdate = AtomicLong(0L)
        val blazeFaceOverlayStabilizer = LiveRegionStabilizer()
        val blazeEyeOverlayStabilizer = LiveRegionStabilizer()
        val mlKitFaceOverlayStabilizer = LiveRegionStabilizer()
        val mlKitEyeOverlayStabilizer = LiveRegionStabilizer()
        captureRequested.set(false)
        cameraReady = false

        if (cameraGranted && !protectionRunning && analysisExecutor != null) {
            try {
                faceDetector = MediaPipeBlazeFaceDetector(activity.applicationContext)
                mlKitFaceDetector = MlKitFaceDetector(activity.applicationContext)
                eyeClassifier = OcecEyeClassifier(activity.applicationContext)
                liveMediaPipeError = ""
                runCatching {
                    drowsyGuardClassifier = DrowsyGuardEyeClassifier(activity.applicationContext)
                    liveDrowsyGuardStatus = "模型已加载"
                }.onFailure { error ->
                    liveDrowsyGuardStatus = "模型初始化失败：" + error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
                }
            } catch (error: Exception) {
                liveMediaPipeError = "识别模型初始化失败：" + error.javaClass.simpleName +
                    "：" + (error.message ?: "未知错误")
                status = liveMediaPipeError
            }

            val activeFaceDetector = faceDetector
            val activeMlKitFaceDetector = mlKitFaceDetector
            val activeEyeClassifier = eyeClassifier
            val activeDrowsyGuardClassifier = drowsyGuardClassifier
            if (activeFaceDetector != null && activeMlKitFaceDetector != null && activeEyeClassifier != null) {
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

                                val faceResult = activeFaceDetector.detect(orientedBitmap)
                                // Both detectors receive the same oriented camera frame in this analyzer pass.
                                val mlKitResult = activeMlKitFaceDetector.detect(orientedBitmap)
                                val mlKitEligibleFaces = mlKitResult.faces.filter { face ->
                                    face.left.isFinite() && face.top.isFinite() &&
                                        face.right.isFinite() && face.bottom.isFinite() &&
                                        face.right > face.left && face.bottom > face.top &&
                                        (face.right - face.left) / orientedBitmap.width.toFloat() >= 0.05f &&
                                        faceVisibleAreaRatio(face, orientedBitmap.width, orientedBitmap.height) >=
                                            MIN_VISIBLE_FACE_AREA_RATIO
                                }
                                val eligibleFaces = faceResult.faces.filter { face ->
                                    face.left.isFinite() && face.top.isFinite() &&
                                        face.right.isFinite() && face.bottom.isFinite() &&
                                        face.right > face.left && face.bottom > face.top &&
                                        (face.right - face.left) / orientedBitmap.width.toFloat() >= 0.05f &&
                                        faceVisibleAreaRatio(face, orientedBitmap.width, orientedBitmap.height) >=
                                            MIN_VISIBLE_FACE_AREA_RATIO
                                }

                                var eyeRegionBounds: OrientedRegion? = null
                                var faceBounds: OrientedRegion? = null
                                var leftEyeText = "无法判断"
                                var rightEyeText = "无法判断"
                                var eyeAnalysisTime = "—"
                                var errorText = faceResult.errorMessage.orEmpty()

                                if (errorText.isBlank()) {
                                    when {
                                        eligibleFaces.isEmpty() -> {
                                            if (faceResult.faceCount > 0) {
                                                errorText = "检测到人脸，但没有人脸框同时满足宽度≥画面宽度5%、画面内可见面积≥45%。"
                                            }
                                        }
                                        else -> {
                                            // Multiple eligible faces are not a technical failure. Select the
                                            // largest eligible face, matching the prominent-face policy used
                                            // by ML Kit contour mode.
                                            val selectedFace = eligibleFaces.maxByOrNull {
                                                (it.right - it.left) * (it.bottom - it.top)
                                            }!!
                                            faceBounds = orientedFaceRegion(selectedFace)
                                            eyeRegionBounds = bilateralEyeRegion(
                                                selectedFace, orientedBitmap.width, orientedBitmap.height
                                            )
                                            // Extract the exact combined region represented by the cyan polygon.
                                            // Keep it separate from the single-eye classifier input.
                                            eyeRegionBounds?.let { region ->
                                                cropOrientedRegion(orientedBitmap, region)?.recycle()
                                            }
                                            // Normalize the source frame and all six face keypoints using the
                                            // measured eye-line angle. OCEC-S and DrowsyGuard then receive
                                            // eye crops in a consistent horizontal orientation.
                                            val normalizedFrame = normalizeFaceToEyeLine(orientedBitmap, selectedFace)
                                            val eyeResult: OcecFaceEyePrediction
                                            var drowsyResult: DrowsyGuardEyePairPrediction? = null
                                            if (normalizedFrame == null) {
                                                errorText = "双眼关键点无效，无法进行姿态归一化；本帧眼睛结果记为无法判断。"
                                                val unknown = OcecEyePrediction(
                                                    PairedEyeObservation(PairedEyeState.UNKNOWN),
                                                    null,
                                                    "双眼关键点无效"
                                                )
                                                eyeResult = OcecFaceEyePrediction(unknown, unknown, 0L)
                                            } else {
                                                try {
                                                    eyeResult = activeEyeClassifier.classify(
                                                        normalizedFrame.bitmap,
                                                        normalizedFrame.face
                                                    )
                                                    drowsyResult = activeDrowsyGuardClassifier?.classify(
                                                        normalizedFrame.bitmap,
                                                        eyeResult.leftEye.cropBounds,
                                                        eyeResult.rightEye.cropBounds
                                                    )
                                                } finally {
                                                    if (normalizedFrame.ownsBitmap) {
                                                        normalizedFrame.bitmap.recycle()
                                                    }
                                                }
                                            }
                                            if (drowsyResult != null) {
                                                liveDrowsyGuardLeftEye = eyeStateText(drowsyResult.leftEye.state) + "（睁眼概率 " +
                                                    (drowsyResult.leftEye.openProbability?.let { String.format(Locale.US, "%.3f", it) } ?: "无概率") + "）"
                                                liveDrowsyGuardRightEye = eyeStateText(drowsyResult.rightEye.state) + "（睁眼概率 " +
                                                    (drowsyResult.rightEye.openProbability?.let { String.format(Locale.US, "%.3f", it) } ?: "无概率") + "）"
                                                liveDrowsyGuardTime = String.format(Locale.US, "%.2f ms", drowsyResult.elapsedNanos / 1_000_000.0)
                                            } else {
                                                liveDrowsyGuardLeftEye = "无法判断"
                                                liveDrowsyGuardRightEye = "无法判断"
                                                liveDrowsyGuardTime = "—"
                                            }
                                            fun formatEye(value: PairedEyeObservation): String {
                                                val probability = value.openProbability?.let {
                                                    String.format(Locale.US, "%.3f", it)
                                                } ?: "无概率"
                                                return eyeStateText(value.state) + "（睁眼概率 " + probability + "）"
                                            }
                                            leftEyeText = formatEye(eyeResult.leftEye.observation)
                                            rightEyeText = formatEye(eyeResult.rightEye.observation)
                                            eyeAnalysisTime = String.format(
                                                Locale.US,
                                                "%.2f ms",
                                                eyeResult.elapsedNanos / 1_000_000.0
                                            )
                                            val cropErrors = listOfNotNull(
                                                eyeResult.leftEye.errorMessage?.let { "左眼：" + it },
                                                eyeResult.rightEye.errorMessage?.let { "右眼：" + it }
                                            )
                                            if (cropErrors.isNotEmpty()) {
                                                errorText = cropErrors.joinToString("；")
                                            }
                                        }
                                    }
                                }

                                val faceDetails = faceResult.faces.mapIndexed { index, face ->
                                    val rightEye = face.keypoints.getOrNull(0)
                                    val leftEye = face.keypoints.getOrNull(1)
                                    "Face " + (index + 1) + "：置信度 " +
                                        String.format(Locale.US, "%.2f", face.score) +
                                        "；框 [" + face.left.toInt() + "," + face.top.toInt() + "–" +
                                        face.right.toInt() + "," + face.bottom.toInt() + "]；" +
                                        "关键点0 " +
                                        (rightEye?.let { it.x.toInt().toString() + "," + it.y.toInt() } ?: "无") +
                                        "；关键点1 " +
                                        (leftEye?.let { it.x.toInt().toString() + "," + it.y.toInt() } ?: "无")
                                }.let { lines ->
                                    if (lines.isEmpty()) "当前帧未检测到人脸" else lines.joinToString("\n")
                                }

                                var mlKitFaceBounds: OrientedRegion? = null
                                var mlKitEyeRegionBounds: OrientedRegion? = null
                                var mlKitLeftEyeText = "无法判断"
                                var mlKitRightEyeText = "无法判断"
                                var mlKitEyeAnalysisTime = "—"
                                var mlKitErrorText = mlKitResult.errorMessage.orEmpty()
                                var mlKitLeftContour = emptyList<MediaPipeFaceKeypoint>()
                                var mlKitRightContour = emptyList<MediaPipeFaceKeypoint>()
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

                                            if (pose == null || pose.leftEyeContour.size < 6 ||
                                                pose.rightEyeContour.size < 6
                                            ) {
                                                mlKitErrorText =
                                                    "ML Kit 检测到人脸，但左右眼完整轮廓不足，不能用中心点冒充完整眼部区域；" +
                                                        (if (mlKitResult.recoveryAttempts > 0)
                                                            "本轮已尝试" + mlKitResult.recoveryAttempts + "次旋转恢复，仍未获得双眼轮廓。"
                                                        else "实时恢复节流期间本帧未重复执行旋转搜索；请结合下一轮检测结果判断。")
                                            } else {
                                                val prediction = activeEyeClassifier.classifyContours(
                                                    orientedBitmap,
                                                    pose.leftEyeContour,
                                                    pose.rightEyeContour,
                                                    pose.eulerXDegrees,
                                                    pose.eulerYDegrees,
                                                    pose.eulerZDegrees
                                                )
                                                mlKitCropPreview = prediction.contourCropPreview
                                                fun formatMlKitEye(value: PairedEyeObservation): String {
                                                    val probability = value.openProbability?.let {
                                                        String.format(Locale.US, "%.3f", it)
                                                    } ?: "无概率"
                                                    return eyeStateText(value.state) + "（睁眼概率 " + probability + "）"
                                                }
                                                mlKitLeftEyeText = formatMlKitEye(prediction.leftEye.observation)
                                                mlKitRightEyeText = formatMlKitEye(prediction.rightEye.observation)
                                                mlKitEyeAnalysisTime = String.format(
                                                    Locale.US, "%.2f ms",
                                                    prediction.elapsedNanos / 1_000_000.0
                                                )
                                                val cropErrors = listOfNotNull(
                                                    prediction.leftEye.errorMessage,
                                                    prediction.rightEye.errorMessage
                                                )
                                                if (cropErrors.isNotEmpty()) {
                                                    mlKitErrorText = cropErrors.joinToString("；")
                                                }
                                            }
                                        }
                                    }
                                }

                                val overlayNow = android.os.SystemClock.elapsedRealtime()
                                val stableFaceBounds = blazeFaceOverlayStabilizer.update(faceBounds, overlayNow)
                                val stableEyeRegionBounds = blazeEyeOverlayStabilizer.update(eyeRegionBounds, overlayNow)
                                val stableMlKitFaceBounds = mlKitFaceOverlayStabilizer.update(mlKitFaceBounds, overlayNow)
                                val stableMlKitEyeRegionBounds = mlKitEyeOverlayStabilizer.update(mlKitEyeRegionBounds, overlayNow)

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
                                        liveFaceBounds = stableFaceBounds
                                        liveEyeRegionBounds = stableEyeRegionBounds
                                        liveMlKitFaceBounds = stableMlKitFaceBounds
                                        liveMlKitEyeRegionBounds = stableMlKitEyeRegionBounds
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
                                        liveMlKitError = mlKitErrorText
                                        liveMediaPipeFaceCount =
                                            "检测到人脸：" + faceResult.faceCount +
                                                " 张；宽度≥5%且可见面积≥45%：" + eligibleFaces.size + " 张"
                                        liveMediaPipeFaceDetails = faceDetails
                                        liveMediaPipeLeftEye = leftEyeText
                                        liveMediaPipeRightEye = rightEyeText
                                        liveMediaPipeDetectionTime = String.format(
                                            Locale.US,
                                            "%.2f ms",
                                            faceResult.elapsedNanos / 1_000_000.0
                                        )
                                        liveMediaPipeEyeAnalysisTime = eyeAnalysisTime
                                        liveMediaPipeError = errorText
                                        if (savedSample != null) {
                                            scope.launch {
                                                samples = withContext(Dispatchers.IO) {
                                                    store.listSamples()
                                                }
                                            }
                                            selectedId = savedSample.id
                                            status = "已保存这张 BlazeFace / ML Kit 同帧对照样本：" + savedSample.id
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
                                        liveMediaPipeError = message
                                        liveMediaPipeLeftEye = "无法判断"
                                        liveMediaPipeRightEye = "无法判断"
                                        liveMediaPipeEyeAnalysisTime = "—"
                                        liveDrowsyGuardLeftEye = "无法判断"
                                        liveDrowsyGuardRightEye = "无法判断"
                                        liveDrowsyGuardTime = "—"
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
                                        liveMediaPipeError = message
                                        liveMediaPipeLeftEye = "无法判断"
                                        liveMediaPipeRightEye = "无法判断"
                                        liveMediaPipeEyeAnalysisTime = "—"
                                        liveDrowsyGuardLeftEye = "无法判断"
                                        liveDrowsyGuardRightEye = "无法判断"
                                        liveDrowsyGuardTime = "—"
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
                        status = "实验摄像头已就绪：BlazeFace 与 ML Kit 同帧定位人脸，分别校正双眼区域并由 OCEC-S 对照分类。"
                    } catch (error: Exception) {
                        status = "摄像头启动失败：" + error.javaClass.simpleName +
                            "：" + (error.message ?: "未知错误")
                        liveMediaPipeError = status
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
            liveFaceBounds = null
            liveEyeRegionBounds = null
            liveMlKitFaceBounds = null
            liveMlKitEyeRegionBounds = null
            liveMlKitLeftEyeContour = emptyList()
            liveMlKitRightEyeContour = emptyList()
            liveMlKitEyeCropPreview = null
            cameraReady = false

            val cleanup = {
                runCatching { drowsyGuardClassifier?.close() }
                runCatching { eyeClassifier?.close() }
                runCatching { faceDetector?.close() }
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
                                    drawOrientedRegion(liveFaceBounds, Color(0xFF2979FF))
                                    drawOrientedRegion(liveEyeRegionBounds, Color(0xFF00E5FF))
                                    drawOrientedRegion(liveMlKitFaceBounds, Color(0xFFFF9800))
                                    drawOrientedRegion(liveMlKitEyeRegionBounds, Color(0xFFFF4081))
                                    fun drawContour(points: List<MediaPipeFaceKeypoint>, color: Color) {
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
                        Card(Modifier.fillMaxWidth().height(260.dp)) {
                            Column(
                                Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(8.dp),
                                verticalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                Text("MediaPipe BlazeFace + OCEC-S（蓝框/青框）", style = MaterialTheme.typography.titleSmall)
                                Text(liveMediaPipeFaceCount, style = MaterialTheme.typography.bodySmall)
                                Text("人脸框与六点关键点：", style = MaterialTheme.typography.bodySmall)
                                Text(liveMediaPipeFaceDetails, style = MaterialTheme.typography.bodySmall)
                                Text("左眼：" + liveMediaPipeLeftEye, style = MaterialTheme.typography.bodySmall)
                                Text("右眼：" + liveMediaPipeRightEye, style = MaterialTheme.typography.bodySmall)
                                Text("DrowsyGuard：" + liveDrowsyGuardStatus, style = MaterialTheme.typography.bodySmall)
                                Text("DrowsyGuard 左眼：" + liveDrowsyGuardLeftEye, style = MaterialTheme.typography.bodySmall)
                                Text("DrowsyGuard 右眼：" + liveDrowsyGuardRightEye, style = MaterialTheme.typography.bodySmall)
                                Text(
                                    "BlazeFace：" + liveMediaPipeDetectionTime +
                                        "；OCEC-S 双眼分类：" + liveMediaPipeEyeAnalysisTime +
                                        "；DrowsyGuard 双眼分类：" + liveDrowsyGuardTime,
                                    style = MaterialTheme.typography.bodySmall
                                )
                                if (liveMediaPipeError.isNotBlank()) {
                                    Text(
                                        "状态：" + liveMediaPipeError,
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.error
                                    )
                                }
                            }
                        }
                        Card(Modifier.fillMaxWidth()) {
                            Column(Modifier.padding(8.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                                Text("ML Kit 独立人脸 + 完整眼轮廓定位 + OCEC-S（橙框/粉框）", style = MaterialTheme.typography.titleSmall)
                                Text(liveMlKitFaceCount, style = MaterialTheme.typography.bodySmall)
                                Text("人脸框、姿态角与眼轮廓：\\n" + liveMlKitFaceDetails, style = MaterialTheme.typography.bodySmall)
                                Text(liveMlKitPoseDetails, style = MaterialTheme.typography.bodySmall)
                                liveMlKitEyeCropPreview?.let { crop ->
                                    Text("左右眼完整轮廓生成的实际模型输入裁剪（左/右并排；与BlazeFace组使用同一OCEC-S模型）",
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
                                Text("ML Kit：" + liveMlKitDetectionTime + "；OCEC-S 双眼分类：" + liveMlKitEyeTime,
                                    style = MaterialTheme.typography.bodySmall)
                                if (liveMlKitError.isNotBlank()) {
                                    Text("状态：" + liveMlKitError, style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.error)
                                }
                            }
                        }
                        Text(
                            "画面框颜色：BlazeFace 蓝色人脸框/青色双眼框；ML Kit 橙色人脸框/粉色双眼框，黄/粉线为 ML Kit 左右眼完整轮廓。两组使用同一原始帧、同一OCEC-S分类模型；BlazeFace使用六点关键点定位，ML Kit独立检测人脸并以完整眼轮廓生成左右眼模型输入裁剪。ML Kit的Euler X/Y用于姿态相关裁剪边界扩展，Euler Z与轮廓主轴核对Roll方向；初次检测失败或双眼轮廓不完整时，独立尝试旋转原图并把检测坐标映射回原图。旋转恢复次数、采用角度和实际模型输入裁剪均显示在ML Kit面板。注意ML Kit轮廓模式只为最显著人脸提供轮廓，极端侧转仍可能缺失眼部轮廓；本实验不参与正式睡眠判断。",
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
                                drawOrientedRegion(samplePreviewFaceBounds, Color(0xFF2979FF))
                                drawOrientedRegion(samplePreviewEyeBounds, Color(0xFF00E5FF))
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
                                                    val isMlKitPath = path.pathName.contains("ML Kit")
                                                    val detectorLabel = if (isMlKitPath) "ML Kit" else "BlazeFace"
                                                    FaceDetectionOverlay(
                                                        bitmap = path.bitmap,
                                                        faceBoxes = path.faceBoxes,
                                                        detectorLabel = detectorLabel
                                                    )
                                                    Text(
                                                        "框：${detectorLabel} 独立人脸定位",
                                                        style = MaterialTheme.typography.labelSmall,
                                                        color = MaterialTheme.colorScheme.onSurfaceVariant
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
                                                Text("眼部定位：${if (isMlKitPath) "ML Kit完整左右眼轮廓裁剪" else "BlazeFace六点关键点中心裁剪"}；左眼 ${if (path.observation.leftEye?.landmarkDetected == true) "有效" else "无效/无法定位"}；右眼 ${if (path.observation.rightEye?.landmarkDetected == true) "有效" else "无效/无法定位"}；睁闭眼统一由OCEC-S分类。")
                                                Text("头部姿态：Yaw ${angleText(path.observation.yawDegrees)}；Pitch ${angleText(path.observation.pitchDegrees)}；Euler Roll ${angleText(path.observation.rollEulerDegrees)}")
                                                Text("双眼连线 Roll：${angleText(path.observation.eyeLineRollDegrees)}；本轮校正：${angleText(path.observation.rollCorrectionDegrees)}")
                                                Text("人工真值：左眼 ${selectedSample.leftEye.displayName}/${selectedSample.leftEyeVisibility.displayName}；右眼 ${selectedSample.rightEye.displayName}/${selectedSample.rightEyeVisibility.displayName}")
                                                Text("可见眼准确性：左眼 ${accuracyText(path.leftEyeCorrect)}；右眼 ${accuracyText(path.rightEyeCorrect)}")
                                            }
                                            Text("平均亮度：${String.format(Locale.US, "%.1f", path.meanLuma)}；标准差：${String.format(Locale.US, "%.1f", path.standardDeviation)}")
                                            Text("高光裁切比例（像素值≥250）：${String.format(Locale.US, "%.2f%%", path.highlightClipRatio * 100f)}")
                                                    Text("增强处理：${path.enhancementNanos / 1_000_000} ms；${detectorLabel}定位 + OCEC-S双眼分类：${path.inferenceNanos / 1_000_000} ms")
                                                }
                                            }
                                        }
                                        if (rowPaths.size == 1) {
                                            Spacer(Modifier.weight(1f))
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
            "当前对照仅在本机运行：每张样本的原始图及增强图分别交给 BlazeFace 和 ML Kit 独立检测；BlazeFace 使用六点关键点确定左右眼裁剪中心，ML Kit 使用 Euler X/Y/Z 和完整左右眼轮廓生成姿态感知裁剪。两组统一使用 OCEC-S 分类睁闭眼，便于比较检测框、眼部裁剪和分类准确性；多张合格人脸时选择最显著/有完整轮廓的人脸。ML Kit旋转恢复只在初次检测或轮廓缺失时触发，仍不能保证极端侧转/遮挡时恢复。实验结果不进入正式睡眠判断。",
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
