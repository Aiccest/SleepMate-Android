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
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.atan2
import kotlin.math.hypot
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
    var liveDiagnostic by remember { mutableStateOf("等待实验页摄像头分析帧与 ML Kit 结果……") }
    var liveYuNetFaceCount by remember { mutableStateOf("等待") }
    var liveYuNetFaceDetails by remember { mutableStateOf("等待检测结果") }
    var liveYuNetLeftEye by remember { mutableStateOf("无法判断") }
    var liveYuNetRightEye by remember { mutableStateOf("无法判断") }
    var liveYuNetDetectionTime by remember { mutableStateOf("—") }
    var liveYuNetEyeAnalysisTime by remember { mutableStateOf("—") }
    var liveYuNetError by remember { mutableStateOf("") }
    var liveMediaPipeFaceCount by remember { mutableStateOf("等待") }
    var liveMediaPipeFaceDetails by remember { mutableStateOf("等待检测结果") }
    var liveMediaPipeDetectionTime by remember { mutableStateOf("—") }
    var liveMediaPipeLeftEye by remember { mutableStateOf("无法判断") }
    var liveMediaPipeRightEye by remember { mutableStateOf("无法判断") }
    var liveMediaPipeEyeAnalysisTime by remember { mutableStateOf("—") }
    var liveMediaPipeError by remember { mutableStateOf("") }
    var cameraReady by remember { mutableStateOf(false) }
    var capturing by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("") }
    var confirmClear by remember { mutableStateOf(false) }
    var comparing by remember { mutableStateOf(false) }
    var comparisonResult by remember { mutableStateOf<RecognitionExperimentRun?>(null) }
    var burstPosture by rememberSaveable { mutableStateOf("站立") }
    var burstSummary by remember { mutableStateOf("") }
    var burstFormalSummary by remember { mutableStateOf("") }
    var burstPreviews by remember { mutableStateOf<List<Bitmap>>(emptyList()) }
    val burstActive = remember { AtomicBoolean(false) }
    val burstFrameBusy = remember { AtomicBoolean(false) }
    val burstPostureRef = remember { AtomicReference("站立") }
    val burstFrameCount = remember { AtomicInteger(0) }
    val burstFramesSubmitted = remember { AtomicInteger(0) }
    val burstFormalCompleted = remember { AtomicInteger(0) }
    val burstFormalSuccess = remember { AtomicInteger(0) }
    val burstFormalPassed = remember { AtomicInteger(0) }
    val burstFormalErrors = remember { AtomicInteger(0) }
    val burstFormalTimeMs = remember { AtomicLong(0L) }
    val burstSuccess = remember { Array(4) { AtomicInteger(0) } }
    val burstErrors = remember { Array(4) { AtomicInteger(0) } }
    val burstTimeMs = remember { Array(4) { AtomicLong(0L) } }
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
            leftVisibility = sample.leftEyeVisibility
            rightVisibility = sample.rightEyeVisibility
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
        var mediaPipeDetector: MediaPipeBlazeFaceDetector? = null
        var ocecClassifier: OcecEyeClassifier? = null
        var yuNetGuidedDetector: FaceDetector? = null
        var fastDetector: FaceDetector? = null
        var bitmapRotateDetector: FaceDetector? = null
        val burstDetectors = mutableListOf<FaceDetector>()
        // Slight edge tolerance is limited to the experiment page; production keeps the default strict validation.
        val faceValidationEngine = FaceValidationEngine(minimumVisibleAreaRatio = 0.45f)
        val lastPreviewUpdate = AtomicLong(0L)
        val lastDiagnosticUiUpdate = AtomicLong(0L)
        val diagnosticFrameSequence = AtomicInteger(0)
        captureRequested.set(false)
        cameraReady = false

        fun finishIfDrained() {
            if (disposed.get() && inFlight.get() == 0) {
                if (detectorClosed.compareAndSet(false, true)) {
                    detector?.let { activeDetector -> runCatching { activeDetector.close() } }
                    yuNetGuidedDetector?.let { activeDetector -> runCatching { activeDetector.close() } }
                    fastDetector?.let { activeDetector -> runCatching { activeDetector.close() } }
                    bitmapRotateDetector?.let { activeDetector -> runCatching { activeDetector.close() } }
                    mediaPipeDetector?.let { activeDetector -> runCatching { activeDetector.close() } }
                    ocecClassifier?.let { activeClassifier -> runCatching { activeClassifier.close() } }
                    burstDetectors.forEach { activeDetector -> runCatching { activeDetector.close() } }
                }
                analysisExecutor?.shutdown()
            }
        }

        if (cameraGranted && !protectionRunning) {
            mediaPipeDetector = try {
                MediaPipeBlazeFaceDetector(activity).also {
                    liveMediaPipeError = ""
                    liveMediaPipeFaceCount = "MediaPipe BlazeFace 已初始化"
                }
            } catch (error: Exception) {
                liveMediaPipeError = "模型初始化失败：" + error.javaClass.simpleName +
                    "：" + (error.message ?: "未知错误")
                null
            }
            ocecClassifier = try {
                OcecEyeClassifier(activity.applicationContext).also {
                    liveMediaPipeLeftEye = "等待识别"
                    liveMediaPipeRightEye = "等待识别"
                }
            } catch (error: Exception) {
                liveMediaPipeError = "OCEC-S 初始化失败：" + error.javaClass.simpleName +
                    "：" + (error.message ?: "未知错误")
                null
            }
            // Only initialize ML Kit when camera use is actually permitted.
            // A detector initialization failure must be shown in the page, not crash navigation.
            detector = try {
                FaceDetection.getClient(
                    FaceDetectorOptions.Builder()
                        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                        .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                        .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                        .build()
                )
            } catch (error: Exception) {
                status = "人脸识别器初始化失败：" + error.javaClass.simpleName + "：" +
                    (error.message ?: "未知错误")
                liveDiagnostic = status
                null
            }
            yuNetGuidedDetector = try {
                FaceDetection.getClient(
                    FaceDetectorOptions.Builder()
                        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                        .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                        .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                        .build()
                )
            } catch (error: Exception) {
                status = "YuNet 引导眼部分析器初始化失败：" + error.javaClass.simpleName +
                    "：" + (error.message ?: "未知错误")
                liveYuNetError = status
                null
            }
            // Isolation build: keep only the formal ACCURATE media.Image detector active.
            // FAST and live rotated-Bitmap detectors are intentionally disabled to test
            // whether concurrent same-frame inference is related to the first-frame crash.
            fastDetector = null
            bitmapRotateDetector = null
            val activeDetector = detector
            val activeFastDetector = activeDetector
            val activeBitmapRotateDetector: FaceDetector? = null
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
                        val diagnosticFrame = diagnosticFrameSequence.incrementAndGet()
                        if (diagnosticFrame <= 5) android.util.Log.i("SleepMateCameraExp", "frame#$diagnosticFrame analyzer-enter size=${proxy.width}x${proxy.height} rotation=${proxy.imageInfo.rotationDegrees}")
                        val now = android.os.SystemClock.elapsedRealtime()
                        val burstSubmission = if (burstActive.get() && burstFrameBusy.compareAndSet(false, true)) burstFramesSubmitted.incrementAndGet() else 0
                        val burstFrameForComparison = burstSubmission in 1..30
                        val burstFrameRoutesRemaining = if (burstFrameForComparison) AtomicInteger(2) else null
                        fun finishBurstRoute() {
                            if (burstFrameRoutesRemaining?.decrementAndGet() == 0) burstFrameBusy.set(false)
                        }
                        if (burstSubmission >= 30) burstActive.set(false)
                        val shouldCreateBitmap = captureRequested.get() || burstFrameForComparison || now - lastPreviewUpdate.get() >= 200L
                        var frameBitmap: Bitmap? = null
                        var yuNetGuidedCrop: Bitmap? = null
                        var yuNetFrameResult: NativeFaceDetectionResult? = null
                        var yuNetDiagnosticSummary = "YuNet 人脸：等待检测结果……"
                        val yuNetFaceCount = AtomicReference("—")
                        val yuNetFaceDetails = AtomicReference("等待检测结果")
                        var yuNetRollCorrectionSummary = "未执行"
                        val yuNetDetectionTime = AtomicReference("—")
                        val yuNetLeftEye = AtomicReference("无法判断")
                        val yuNetRightEye = AtomicReference("无法判断")
                        val yuNetEyeAnalysisTime = AtomicReference("—")
                        val yuNetError = AtomicReference("")
                        val mediaPipeFaceCount = AtomicReference("—")
                        val mediaPipeFaceDetails = AtomicReference("等待检测结果")
                        val mediaPipeDetectionTime = AtomicReference("—")
                        val mediaPipeError = AtomicReference(liveMediaPipeError)
                        var bitmapRotate90: Bitmap? = null
                        var bitmapRotate270: Bitmap? = null
                        var savedSample: RecognitionExperimentSample? = null
                        var bitmapError: String? = null

                        if (shouldCreateBitmap) {
                            try {
                                val rawBitmap = proxy.toBitmap()
                                if (diagnosticFrame <= 5) android.util.Log.i("SleepMateCameraExp", "frame#$diagnosticFrame proxy.toBitmap-ok size=${rawBitmap.width}x${rawBitmap.height}")
                                // The burst reuses one ACCURATE Bitmap detector and runs four pixel rotations
                                // sequentially, avoiding four extra native detectors and parallel inference.
                                if (burstFrameForComparison && burstDetectors.isEmpty()) {
                                    val burstOptions = FaceDetectorOptions.Builder()
                                        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                                        .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                                        .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                                        .build()
                                    runCatching { FaceDetection.getClient(burstOptions) }
                                        .onSuccess { burstDetectors += it }
                                        .onFailure { error ->
                                            bitmapError = "连续测试检测器初始化失败：" + error.javaClass.simpleName +
                                                "：" + (error.message ?: "未知错误")
                                        }
                                }
                                if (burstFrameForComparison && burstDetectors.size == 1) {
                                    val rotation = proxy.imageInfo.rotationDegrees
                                    val variants = listOf(
                                        rawBitmap.copy(Bitmap.Config.ARGB_8888, false),
                                        rotateExperimentBitmap(rawBitmap, 90),
                                        rotateExperimentBitmap(rawBitmap, 180),
                                        rotateExperimentBitmap(rawBitmap, 270)
                                    )
                                    if (burstPreviews.isEmpty()) {
                                        val formal = rotateAnalysisFrame(rawBitmap, rotation)
                                        val previews = listOf(
                                            variants[0].copy(Bitmap.Config.ARGB_8888, false),
                                            variants[1].copy(Bitmap.Config.ARGB_8888, false),
                                            variants[2].copy(Bitmap.Config.ARGB_8888, false),
                                            variants[3].copy(Bitmap.Config.ARGB_8888, false),
                                            formal.copy(Bitmap.Config.ARGB_8888, false)
                                        )
                                        if (formal !== rawBitmap) formal.recycle()
                                        ContextCompat.getMainExecutor(activity).execute {
                                            if (!disposed.get()) burstPreviews = previews
                                            else previews.forEach { it.recycle() }
                                        }
                                    }
                                    val serialDetector = burstDetectors[0]
                                    fun runBurstBitmap(index: Int) {
                                        if (index >= variants.size) {
                                            finishBurstRoute()
                                            inFlight.decrementAndGet()
                                            finishIfDrained()
                                            val frames = burstFrameCount.incrementAndGet()
                                            if (frames >= 30) burstActive.set(false)
                                            if (frames == 30 || frames % 5 == 0) {
                                                val report = buildString {
                                                    append("姿势：").append(burstPostureRef.get())
                                                        .append("；四方向完整帧数：").append(frames).append("/30\n")
                                                    listOf("Bitmap 0°", "Bitmap +90°", "Bitmap +180°", "Bitmap +270°")
                                                        .forEachIndexed { i, name ->
                                                            val ok = burstSuccess[i].get()
                                                            val errors = burstErrors[i].get()
                                                            val valid = (frames - errors).coerceAtLeast(0)
                                                            val avg = if (valid > 0) burstTimeMs[i].get() / valid else 0L
                                                            append(name).append("：").append(ok).append("/").append(frames)
                                                                .append("；成功率 ")
                                                                .append(String.format(Locale.US, "%.1f", ok * 100.0 / frames))
                                                                .append("%；平均 ").append(avg).append(" ms；异常 ")
                                                                .append(errors).append("\n")
                                                        }
                                                    if (frames == 30) append("四种 Bitmap 方向各完成30次；异常单独统计。")
                                                }
                                                ContextCompat.getMainExecutor(activity).execute {
                                                    if (!disposed.get()) burstSummary = report
                                                }
                                            }
                                            return
                                        }
                                        val bitmap = variants[index]
                                        val startedAt = android.os.SystemClock.elapsedRealtime()
                                        try {
                                            serialDetector.process(InputImage.fromBitmap(bitmap, 0))
                                                .addOnCompleteListener(analysisExecutor!!) { completed ->
                                                    val elapsed = android.os.SystemClock.elapsedRealtime() - startedAt
                                                    if (completed.isSuccessful) {
                                                        if (completed.result.isNotEmpty()) burstSuccess[index].incrementAndGet()
                                                        burstTimeMs[index].addAndGet(elapsed)
                                                    } else {
                                                        burstErrors[index].incrementAndGet()
                                                        burstTimeMs[index].addAndGet(elapsed)
                                                    }
                                                    runCatching { bitmap.recycle() }
                                                    runBurstBitmap(index + 1)
                                                }
                                        } catch (error: Exception) {
                                            burstErrors[index].incrementAndGet()
                                            burstTimeMs[index].addAndGet(
                                                android.os.SystemClock.elapsedRealtime() - startedAt
                                            )
                                            runCatching { bitmap.recycle() }
                                            runBurstBitmap(index + 1)
                                        }
                                    }
                                    inFlight.incrementAndGet()
                                    runBurstBitmap(0)
                                } else if (burstFrameForComparison) {
                                    burstActive.set(false)
                                    ContextCompat.getMainExecutor(activity).execute {
                                        if (!disposed.get()) burstSummary =
                                            "连续测试检测器初始化失败，未将该帧计入有效样本。"
                                        finishBurstRoute()
                                    }
                                }
                                // Experimental copies from this exact ImageProxy frame; not used by formal monitoring.
                                if (!burstFrameForComparison && activeBitmapRotateDetector != null) {
                                    bitmapRotate90 = rotateExperimentBitmap(rawBitmap, 90)
                                    bitmapRotate270 = rotateExperimentBitmap(rawBitmap, 270)
                                }
                                val orientedBitmap = rotateAnalysisFrame(rawBitmap, proxy.imageInfo.rotationDegrees)
                                frameBitmap = orientedBitmap
                                if (orientedBitmap !== rawBitmap) rawBitmap.recycle()
                                // Run native YuNet on the same oriented camera frame shown in the preview.
                                // This is diagnostic-only; it never feeds formal protection or sleep decisions.
                                val yuNetResult = YuNetNative.detect(orientedBitmap)
                                yuNetFrameResult = yuNetResult

                                // MediaPipe and native YuNet consume this exact same oriented Bitmap.
                                // Its result is diagnostic-only and never enters sleep/protection logic.
                                val mediaPipeResult = mediaPipeDetector?.detect(orientedBitmap)
                                if (mediaPipeResult != null) {
                                    val eligibleBlazeFaces = mediaPipeResult.faces.filter { face ->
                                        face.left.isFinite() && face.top.isFinite() &&
                                            face.right.isFinite() && face.bottom.isFinite() &&
                                            face.right > face.left && face.bottom > face.top &&
                                            (face.right - face.left) / orientedBitmap.width.toFloat() >= 0.05f
                                    }
                                    val classifier = ocecClassifier
                                    if (mediaPipeResult.errorMessage == null &&
                                        eligibleBlazeFaces.size == 1 && classifier != null
                                    ) {
                                        val eyeResult = classifier.classify(orientedBitmap, eligibleBlazeFaces.single())
                                        fun eyeText(value: PairedEyeObservation): String {
                                            val probability = value.openProbability?.let {
                                                String.format(Locale.US, "%.3f", it)
                                            } ?: "无概率"
                                            return eyeStateText(value.state) + "（睁眼概率 " + probability + "）"
                                        }
                                        mediaPipeLeftEye.set(eyeText(eyeResult.leftEye.observation))
                                        mediaPipeRightEye.set(eyeText(eyeResult.rightEye.observation))
                                        mediaPipeEyeAnalysisTime.set(
                                            String.format(Locale.US, "%.2f ms", eyeResult.elapsedNanos / 1_000_000.0)
                                        )
                                        val cropErrors = listOfNotNull(
                                            eyeResult.leftEye.errorMessage?.let { "左眼：$it" },
                                            eyeResult.rightEye.errorMessage?.let { "右眼：$it" }
                                        )
                                        if (cropErrors.isNotEmpty()) {
                                            mediaPipeError.set(cropErrors.joinToString("；"))
                                        } else {
                                            mediaPipeError.set(mediaPipeResult.errorMessage ?: "")
                                        }
                                    } else {
                                        val reason = when {
                                            mediaPipeResult.errorMessage != null -> "BlazeFace 检测异常"
                                            eligibleBlazeFaces.isEmpty() -> "没有符合尺寸的人脸"
                                            eligibleBlazeFaces.size > 1 -> "检测到多张合格人脸，不选择目标"
                                            classifier == null -> "OCEC-S 未初始化"
                                            else -> "无法确定眼部区域"
                                        }
                                        mediaPipeLeftEye.set("无法判断")
                                        mediaPipeRightEye.set("无法判断")
                                        mediaPipeEyeAnalysisTime.set("—")
                                        mediaPipeError.set(mediaPipeResult.errorMessage ?: reason)
                                    }
                                    mediaPipeFaceCount.set(
                                        "检测到人脸：${mediaPipeResult.faceCount} 张；宽度≥5%：${mediaPipeResult.eligibleFaceCount} 张"
                                    )
                                    mediaPipeFaceDetails.set(
                                        mediaPipeResult.faces.mapIndexed { index, face ->
                                            val rightEye = face.keypoints.getOrNull(0)
                                            val leftEye = face.keypoints.getOrNull(1)
                                            "Face ${index + 1}：置信度 ${String.format(Locale.US, "%.2f", face.score)}；" +
                                                "框 [${face.left.toInt()},${face.top.toInt()}–${face.right.toInt()},${face.bottom.toInt()}]；" +
                                                "眼部关键点0 ${rightEye?.let { "${it.x.toInt()},${it.y.toInt()}" } ?: "无"}；" +
                                                "眼部关键点1 ${leftEye?.let { "${it.x.toInt()},${it.y.toInt()}" } ?: "无"}"
                                        }.let { lines -> if (lines.isEmpty()) "当前帧未检测到人脸" else lines.joinToString("\n") }
                                    )
                                    mediaPipeDetectionTime.set(
                                        String.format(Locale.US, "%.2f ms", mediaPipeResult.elapsedNanos / 1_000_000.0)
                                    )
                                    if (mediaPipeResult.errorMessage != null) mediaPipeError.set(mediaPipeResult.errorMessage)
                                } else {
                                    mediaPipeFaceCount.set("检测器未初始化")
                                    mediaPipeLeftEye.set("无法判断")
                                    mediaPipeRightEye.set("无法判断")
                                    mediaPipeEyeAnalysisTime.set("—")
                                    mediaPipeFaceDetails.set("无法执行 MediaPipe 检测")
                                }

                                val guidedFaces = yuNetResult.faces.filter { face ->
                                    face.left.isFinite() && face.top.isFinite() && face.right.isFinite() && face.bottom.isFinite() &&
                                        face.right > face.left && face.bottom > face.top &&
                                        (face.right - face.left) / orientedBitmap.width.toFloat() >= 0.05f
                                }
                                if (yuNetResult.errorMessage == null && guidedFaces.size == 1) {
                                    val face = guidedFaces.single()
                                    val padX = ((face.right - face.left) * 0.22f).roundToInt()
                                    val padY = ((face.bottom - face.top) * 0.22f).roundToInt()
                                    val left = (face.left.roundToInt() - padX).coerceIn(0, orientedBitmap.width - 1)
                                    val top = (face.top.roundToInt() - padY).coerceIn(0, orientedBitmap.height - 1)
                                    val right = (face.right.roundToInt() + padX).coerceIn(left + 1, orientedBitmap.width)
                                    val bottom = (face.bottom.roundToInt() + padY).coerceIn(top + 1, orientedBitmap.height)
                                    val faceCrop = Bitmap.createBitmap(orientedBitmap, left, top, right - left, bottom - top)
                                    // The five-point model convention is eye, eye, nose, mouth, mouth.
                                    // Use the eye pair only to correct in-plane roll; landmarks never
                                    // determine whether either eye is open or closed.
                                    val eyeLeft = face.landmarks.getOrNull(0)
                                    val eyeRight = face.landmarks.getOrNull(1)
                                    val aligned = if (eyeLeft != null && eyeRight != null) {
                                        alignFaceCropByEyeLandmarks(
                                            faceCrop,
                                            eyeLeft.x - left,
                                            eyeLeft.y - top,
                                            eyeRight.x - left,
                                            eyeRight.y - top
                                        )
                                    } else null
                                    if (aligned != null) {
                                        yuNetGuidedCrop = aligned.first
                                        if (aligned.first !== faceCrop) faceCrop.recycle()
                                        yuNetRollCorrectionSummary = "眼线 Roll 校正 " +
                                            String.format(Locale.US, "%.1f", aligned.second) + "°"
                                    } else {
                                        // Preserve the unmodified crop when landmarks cannot define a
                                        // reliable eye line; ML Kit remains the only eye-state judge.
                                        yuNetGuidedCrop = faceCrop
                                        yuNetRollCorrectionSummary = "眼部关键点无效，未执行 Roll 校正"
                                    }
                                }
                                val yuNetValidationDetails = if (yuNetResult.faces.isEmpty()) {
                                    "无检测人脸"
                                } else {
                                    yuNetResult.faces.mapIndexed { index, face ->
                                        val coordinatesValid = face.left.isFinite() && face.top.isFinite() &&
                                            face.right.isFinite() && face.bottom.isFinite() &&
                                            face.right > face.left && face.bottom > face.top
                                        val widthValid = coordinatesValid &&
                                            (face.right - face.left) / orientedBitmap.width.toFloat() >= 0.05f
                                        when {
                                            !coordinatesValid -> "Face ${index + 1}：未通过（人脸框坐标/尺寸无效）"
                                            !widthValid -> "Face ${index + 1}：未通过（人脸框宽度不足5%）"
                                            else -> "Face ${index + 1}：通过"
                                        }
                                    }.joinToString("\n")
                                }
                                yuNetFaceCount.set(if (yuNetResult.errorMessage == null) yuNetResult.faces.size.toString() else "检测异常")
                                yuNetFaceDetails.set(
                                    if (guidedFaces.size == 1 && yuNetResult.errorMessage == null) {
                                        yuNetValidationDetails + "；" + yuNetRollCorrectionSummary
                                    } else yuNetValidationDetails
                                )
                                yuNetDetectionTime.set((yuNetResult.elapsedNanos / 1_000_000L).toString() + " ms")
                                if (yuNetResult.errorMessage != null) {
                                    yuNetError.set(yuNetResult.errorMessage)
                                    yuNetFaceDetails.set("检测异常，无法判断人脸")
                                }
                                lastPreviewUpdate.set(now)
                                if (captureRequested.compareAndSet(true, false)) {
                                    savedSample = store.registerAnalysisFrame(orientedBitmap, 0, requestedLighting.get())
                                }
                            } catch (error: Exception) {
                                runCatching { yuNetGuidedCrop?.recycle() }
                                if (burstFrameForComparison) finishBurstRoute()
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

                        val mediaImage = proxy.image
                        if (mediaImage == null) {
                            runCatching { yuNetGuidedCrop?.recycle() }
                            if (burstFrameForComparison) finishBurstRoute()
                            proxy.close()
                            ContextCompat.getMainExecutor(activity).execute {
                                if (!disposed.get()) liveDiagnostic = "ImageProxy.image=null；本帧未送入 ML Kit"
                            }
                            return@setAnalyzer
                        }

                        inFlight.incrementAndGet()
                        try {
                            val frameRotation = proxy.imageInfo.rotationDegrees
                            val inputImage = InputImage.fromMediaImage(mediaImage, frameRotation)
                            if (diagnosticFrame <= 5) android.util.Log.i("SleepMateCameraExp", "frame#$diagnosticFrame mediaImage-input-created rotation=$frameRotation")
                            val accurateStartedAt = android.os.SystemClock.elapsedRealtime()
                            val fastStartedAt = android.os.SystemClock.elapsedRealtime()
                            val accurateSummary = AtomicReference<String>("ACCURATE：等待检测结果")
                            val fastSummary = AtomicReference<String>("FAST：本次隔离测试已停用")
                            val rotate90Bitmap = bitmapRotate90
                            val rotate270Bitmap = bitmapRotate270
                            val guidedCrop = yuNetGuidedCrop
                            val guidedDetector = yuNetGuidedDetector
                            if (guidedCrop != null && guidedDetector == null) runCatching { guidedCrop.recycle() }
                            val guidedSummary = AtomicReference<String>(when {
                                yuNetFrameResult?.errorMessage != null -> "YuNet定位异常，未执行眼部分析"
                                guidedCrop == null -> "没有唯一合格人脸，未执行眼部分析"
                                guidedDetector == null -> "眼部分析器初始化失败"
                                else -> "等待眼部分析"
                            })
                            if (guidedCrop == null) {
                                yuNetLeftEye.set("无法判断")
                                yuNetRightEye.set("无法判断")
                                yuNetEyeAnalysisTime.set("—")
                            }
                            val rotate90Summary = AtomicReference<String>(
                                if (rotate90Bitmap != null) "BITMAP +90°：等待检测结果" else "BITMAP +90°：未生成测试图像"
                            )
                            val rotate270Summary = AtomicReference<String>(
                                if (rotate270Bitmap != null) "BITMAP +270°：等待检测结果" else "BITMAP +270°：未生成测试图像"
                            )
                            val rotateTaskCount = (if (rotate90Bitmap != null) 1 else 0) +
                                (if (rotate270Bitmap != null) 1 else 0)
                            val includeFastComparison = false
                            val guidedTaskCount = if (guidedCrop != null && guidedDetector != null) 1 else 0
                            val remainingTasks = AtomicInteger(1 + guidedTaskCount + (if (includeFastComparison) 1 else 0) + rotateTaskCount)

                            fun finishModeComparison() {
                                if (remainingTasks.decrementAndGet() != 0) return
                                proxy.close()
                                inFlight.decrementAndGet()
                                val publishAt = android.os.SystemClock.elapsedRealtime()
                                val previousPublishAt = lastDiagnosticUiUpdate.get()
                                if (publishAt - previousPublishAt >= 500L &&
                                    lastDiagnosticUiUpdate.compareAndSet(previousPublishAt, publishAt)
                                ) {
                                    val mlKitResult = accurateSummary.get()
                                    val faceCountResult = yuNetFaceCount.get()
                                    val faceDetailsResult = yuNetFaceDetails.get()
                                    val leftEyeResult = yuNetLeftEye.get()
                                    val rightEyeResult = yuNetRightEye.get()
                                    val detectionTimeResult = yuNetDetectionTime.get()
                                    val eyeTimeResult = yuNetEyeAnalysisTime.get()
                                    val errorResult = yuNetError.get()
                                    val mediaPipeCountResult = mediaPipeFaceCount.get()
                                    val mediaPipeDetailsResult = mediaPipeFaceDetails.get()
                                    val mediaPipeTimeResult = mediaPipeDetectionTime.get()
                                    val mediaPipeErrorResult = mediaPipeError.get()
                                    val mediaPipeLeftEyeResult = mediaPipeLeftEye.get()
                                    val mediaPipeRightEyeResult = mediaPipeRightEye.get()
                                    val mediaPipeEyeTimeResult = mediaPipeEyeAnalysisTime.get()
                                    ContextCompat.getMainExecutor(activity).execute {
                                        if (!disposed.get()) {
                                            if (liveDiagnostic != mlKitResult) liveDiagnostic = mlKitResult
                                            if (liveYuNetFaceCount != faceCountResult) liveYuNetFaceCount = faceCountResult
                                            if (liveYuNetFaceDetails != faceDetailsResult) liveYuNetFaceDetails = faceDetailsResult
                                            if (liveYuNetLeftEye != leftEyeResult) liveYuNetLeftEye = leftEyeResult
                                            if (liveYuNetRightEye != rightEyeResult) liveYuNetRightEye = rightEyeResult
                                            if (liveYuNetDetectionTime != detectionTimeResult) liveYuNetDetectionTime = detectionTimeResult
                                            if (liveYuNetEyeAnalysisTime != eyeTimeResult) liveYuNetEyeAnalysisTime = eyeTimeResult
                                            if (liveYuNetError != errorResult) liveYuNetError = errorResult
                                            if (liveMediaPipeFaceCount != mediaPipeCountResult) liveMediaPipeFaceCount = mediaPipeCountResult
                                            if (liveMediaPipeFaceDetails != mediaPipeDetailsResult) liveMediaPipeFaceDetails = mediaPipeDetailsResult
                                            if (liveMediaPipeDetectionTime != mediaPipeTimeResult) liveMediaPipeDetectionTime = mediaPipeTimeResult
                                            if (liveMediaPipeLeftEye != mediaPipeLeftEyeResult) liveMediaPipeLeftEye = mediaPipeLeftEyeResult
                                            if (liveMediaPipeRightEye != mediaPipeRightEyeResult) liveMediaPipeRightEye = mediaPipeRightEyeResult
                                            if (liveMediaPipeEyeAnalysisTime != mediaPipeEyeTimeResult) liveMediaPipeEyeAnalysisTime = mediaPipeEyeTimeResult
                                            if (liveMediaPipeError != mediaPipeErrorResult) liveMediaPipeError = mediaPipeErrorResult
                                        }
                                    }
                                }
                                finishIfDrained()
                            }

                            if (diagnosticFrame <= 5) android.util.Log.i("SleepMateCameraExp", "frame#$diagnosticFrame detector-process-start fast=$includeFastComparison bitmap90=${rotate90Bitmap != null} bitmap270=${rotate270Bitmap != null}")
                            val accurateTask = activeDetector.process(inputImage)
                            val fastTask = if (includeFastComparison) activeFastDetector.process(inputImage) else null
                            if (guidedCrop != null && guidedDetector != null) {
                                val guidedStartedAt = android.os.SystemClock.elapsedRealtime()
                                try {
                                    guidedDetector.process(InputImage.fromBitmap(guidedCrop, 0))
                                        .addOnCompleteListener(analysisExecutor!!) { guidedCompleted ->
                                            val elapsed = android.os.SystemClock.elapsedRealtime() - guidedStartedAt
                                            if (guidedCompleted.isSuccessful) {
                                                val guidedFaces = guidedCompleted.result
                                                val eligibleGuided = guidedFaces.filter {
                                                    it.boundingBox.width() > 0 && it.boundingBox.height() > 0 &&
                                                        it.boundingBox.width().toFloat() / guidedCrop.width >= 0.05f
                                                }
                                                val selected = eligibleGuided.singleOrNull()
                                                val leftEye = selected?.leftEyeOpenProbability?.let {
                                                    String.format(Locale.US, "%.2f", it)
                                                } ?: "无法判断"
                                                val rightEye = selected?.rightEyeOpenProbability?.let {
                                                    String.format(Locale.US, "%.2f", it)
                                                } ?: "无法判断"
                                                yuNetLeftEye.set(if (selected == null) "无法判断" else leftEye)
                                                yuNetRightEye.set(if (selected == null) "无法判断" else rightEye)
                                                yuNetEyeAnalysisTime.set(elapsed.toString() + " ms")
                                                guidedSummary.set(if (selected == null) "裁剪区域未能唯一确认眼部目标" else "眼部分析完成")
                                            } else {
                                                val error = guidedCompleted.exception
                                                guidedSummary.set("眼部分析失败：" + (error?.javaClass?.simpleName ?: "未知异常"))
                                                yuNetLeftEye.set("无法判断")
                                                yuNetRightEye.set("无法判断")
                                                yuNetEyeAnalysisTime.set(elapsed.toString() + " ms")
                                                yuNetError.set(error?.message ?: "眼部分析失败")
                                            }
                                            runCatching { guidedCrop.recycle() }
                                            finishModeComparison()
                                        }
                                } catch (error: Exception) {
                                    guidedSummary.set(
                                        "YuNet→ML Kit眼部分析失败：" + error.javaClass.simpleName +
                                            "：" + (error.message ?: "未知错误")
                                    )
                                    runCatching { guidedCrop.recycle() }
                                    yuNetLeftEye.set("无法判断")
                                    yuNetRightEye.set("无法判断")
                                    yuNetError.set(error.message ?: "眼部分析失败")
                                    finishModeComparison()
                                }
                            }

                            accurateTask.addOnCompleteListener(analysisExecutor!!) { completed ->
                                if (diagnosticFrame <= 5) android.util.Log.i("SleepMateCameraExp", "frame#$diagnosticFrame accurate-complete success=${completed.isSuccessful}")
                                val elapsed = android.os.SystemClock.elapsedRealtime() - accurateStartedAt
                                if (completed.isSuccessful) {
                                    val faces = completed.result
                                    val rotation = frameRotation
                                    val width = if (rotation == 90 || rotation == 270) proxy.height else proxy.width
                                    val height = if (rotation == 90 || rotation == 270) proxy.width else proxy.height
                                    val validation = faceValidationEngine.validateFrameDetailed(faces, width, height)
                                    val targetIndex = faceValidationEngine.targetIndexForFrame(faces, validation.acceptedIndexes)
                                    val target = targetIndex?.let { faces.getOrNull(it) }
                                    val left = target?.leftEyeOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无法判断"
                                    val right = target?.rightEyeOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无法判断"
                                    val validationDetails = if (validation.candidates.isEmpty()) {
                                        "无检测人脸"
                                    } else {
                                        validation.candidates.joinToString("\n") { candidate ->
                                            val faceName = "Face ${candidate.index + 1}"
                                            if (candidate.accepted) {
                                                faceName + "：通过"
                                            } else {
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
                                    }
                                    val rejectedCount = validation.candidates.size - validation.acceptedIndexes.size
                                    val rotatedWidth = if (rotation == 90 || rotation == 270) proxy.height else proxy.width
                                    val rotatedHeight = if (rotation == 90 || rotation == 270) proxy.width else proxy.height
                                    val diagnostic = "ACCURATE 整帧基准检测（非YuNet引导）：" +
                                        "\n屏幕方向配置值：" + deviceOrientation + "；方向传感器角度：" + sensorOrientation + "°；传感器换算的 CameraX targetRotation：" + targetRotation +
                                        "\n原始帧：" + proxy.width + "×" + proxy.height + "；rotationDegrees：" + rotation + "°；旋转后尺寸：" + rotatedWidth + "×" + rotatedHeight +
                                        "\nML Kit 人脸：" + faces.size +
                                        "；通过正式人脸框校验：" + validation.acceptedIndexes.size +
                                        "；未通过正式人脸框校验：" + rejectedCount +
                                        "\n人脸框校验明细：\n" + validationDetails +
                                        "\n稳定目标脸：" + (if (target != null) "已锁定（Face " + (targetIndex!! + 1) + "）" else "尚未锁定/无法唯一确定") +
                                        "\n目标左眼概率：" + left + "；右眼概率：" + right +
                                        "\n头部姿态角：Yaw " + (target?.headEulerAngleY?.let { String.format(Locale.US, "%.1f°", it) } ?: "未知") +
                                        "；Pitch " + (target?.headEulerAngleX?.let { String.format(Locale.US, "%.1f°", it) } ?: "未知") +
                                        "；Euler Roll " + (target?.headEulerAngleZ?.let { String.format(Locale.US, "%.1f°", it) } ?: "未知") +
                                        "\n睁眼阈值：0.25；正式流程还会执行窗口统计与睡眠规则" +
                                        "\n检测耗时：" + elapsed + " ms" +
                                        "\n相机曝光：使用手机原生自动曝光；本轮样本采集未启用 SleepMate 主动 EV/手动曝光"
                                    accurateSummary.set(diagnostic)
                                    if (burstFrameForComparison) {
                                        if (faces.isNotEmpty()) burstFormalSuccess.incrementAndGet()
                                        if (validation.acceptedIndexes.isNotEmpty()) burstFormalPassed.incrementAndGet()
                                        burstFormalTimeMs.addAndGet(elapsed)
                                        burstFormalCompleted.incrementAndGet()
                                        val formalReport = "正式路径 media.Image：完成 " + burstFormalCompleted.get() + "/30；检测到人脸 " +
                                            burstFormalSuccess.get() + "；通过正式人脸框校验 " + burstFormalPassed.get() +
                                            "；异常 " + burstFormalErrors.get() + "；平均耗时 " +
                                            (burstFormalTimeMs.get() / burstFormalCompleted.get().coerceAtLeast(1)) + " ms"
                                        ContextCompat.getMainExecutor(activity).execute { if (!disposed.get()) burstFormalSummary = formalReport }
                                    }
                                } else {
                                    val error = completed.exception
                                    if (burstFrameForComparison) {
                                        burstFormalErrors.incrementAndGet()
                                        burstFormalTimeMs.addAndGet(elapsed)
                                        burstFormalCompleted.incrementAndGet()
                                        val formalReport = "正式路径 media.Image：完成 " + burstFormalCompleted.get() + "/30；检测到人脸 " +
                                            burstFormalSuccess.get() + "；通过正式人脸框校验 " + burstFormalPassed.get() +
                                            "；异常 " + burstFormalErrors.get() + "；平均耗时 " +
                                            (burstFormalTimeMs.get() / burstFormalCompleted.get().coerceAtLeast(1)) + " ms"
                                        ContextCompat.getMainExecutor(activity).execute { if (!disposed.get()) burstFormalSummary = formalReport }
                                    }
                                    accurateSummary.set(
                                        "ACCURATE 检测异常：" + (error?.javaClass?.simpleName ?: "未知异常") +
                                            "：" + (error?.message ?: "未知错误") + "；耗时：" + elapsed + " ms"
                                    )
                                }
                                if (burstFrameForComparison) finishBurstRoute()
                                finishModeComparison()
                            }

                            fastTask?.addOnCompleteListener(analysisExecutor!!) { completed ->
                                if (diagnosticFrame <= 5) android.util.Log.i("SleepMateCameraExp", "frame#$diagnosticFrame fast-complete success=${completed.isSuccessful}")
                                val elapsed = android.os.SystemClock.elapsedRealtime() - fastStartedAt
                                if (completed.isSuccessful) {
                                    fastSummary.set(
                                        "FAST 检测：ML Kit 人脸 " + completed.result.size +
                                            "；检测耗时：" + elapsed + " ms"
                                    )
                                } else {
                                    val error = completed.exception
                                    fastSummary.set(
                                        "FAST 检测异常：" + (error?.javaClass?.simpleName ?: "未知异常") +
                                            "：" + (error?.message ?: "未知错误") + "；耗时：" + elapsed + " ms"
                                    )
                                }
                                finishModeComparison()
                            }

                            fun runRotatedBitmap(bitmap: Bitmap?, rotation: Int, summary: AtomicReference<String>) {
                                if (bitmap == null) return
                                val startedAt = android.os.SystemClock.elapsedRealtime()
                                try {
                                    val rotateDetector = activeBitmapRotateDetector
                                    if (rotateDetector == null) {
                                        summary.set("BITMAP 像素旋转 +" + rotation + "°：检测器未初始化")
                                        runCatching { bitmap.recycle() }
                                        finishModeComparison()
                                        return
                                    }
                                    val task = rotateDetector.process(InputImage.fromBitmap(bitmap, 0))
                                    task.addOnCompleteListener(analysisExecutor!!) { completed ->
                                        val elapsed = android.os.SystemClock.elapsedRealtime() - startedAt
                                        if (completed.isSuccessful) {
                                            summary.set(
                                                "BITMAP 像素旋转 +" + rotation + "°：图像 " +
                                                    bitmap.width + "×" + bitmap.height +
                                                    "；ML Kit 人脸 " + completed.result.size +
                                                    "；耗时：" + elapsed + " ms"
                                            )
                                        } else {
                                            val error = completed.exception
                                            summary.set(
                                                "BITMAP 像素旋转 +" + rotation + "° 检测异常：" +
                                                    (error?.javaClass?.simpleName ?: "未知异常") + "：" +
                                                    (error?.message ?: "未知错误") + "；耗时：" + elapsed + " ms"
                                            )
                                        }
                                        runCatching { bitmap.recycle() }
                                        finishModeComparison()
                                    }
                                } catch (error: Exception) {
                                    summary.set(
                                        "BITMAP 像素旋转 +" + rotation + "° 输入异常：" +
                                            error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
                                    )
                                    runCatching { bitmap.recycle() }
                                    finishModeComparison()
                                }
                            }

                            runRotatedBitmap(rotate90Bitmap, 90, rotate90Summary)
                            runRotatedBitmap(rotate270Bitmap, 270, rotate270Summary)
                        } catch (error: Exception) {
                            android.util.Log.e("SleepMateCameraExp", "frame#$diagnosticFrame analyzer-failed", error)
                            if (burstFrameForComparison) finishBurstRoute()
                            runCatching { bitmapRotate90?.recycle() }
                            runCatching { bitmapRotate270?.recycle() }
                            proxy.close()
                            inFlight.decrementAndGet()
                            val message = "ML Kit 双模式输入失败：" + error.javaClass.simpleName + ": " + (error.message ?: "未知错误")
                            ContextCompat.getMainExecutor(activity).execute {
                                if (!disposed.get()) liveDiagnostic = message
                            }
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
                            Image(
                                bitmap = currentFrame.asImageBitmap(),
                                contentDescription = "摄像头实时分析帧预览",
                                contentScale = ContentScale.Fit,
                                modifier = Modifier.fillMaxWidth().height(300.dp)
                            )
                        } else {
                            Box(
                                Modifier.fillMaxWidth().height(300.dp),
                                contentAlignment = Alignment.Center
                            ) { Text("正在获取摄像头分析帧……") }
                        }
                        Row(
                            Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.Top
                        ) {
                            Card(Modifier.weight(1f).height(360.dp)) {
                                Column(
                                    Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(8.dp),
                                    verticalArrangement = Arrangement.spacedBy(4.dp)
                                ) {
                                    Text("ML Kit（整帧）", style = MaterialTheme.typography.titleSmall)
                                    Text(
                                        liveDiagnostic,
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurface
                                    )
                                }
                            }
                            Card(Modifier.weight(1f).height(360.dp)) {
                                Column(
                                    Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(8.dp),
                                    verticalArrangement = Arrangement.spacedBy(4.dp)
                                ) {
                                    Text("YuNet（整帧）", style = MaterialTheme.typography.titleSmall)
                                    Text("检测到人脸：", style = MaterialTheme.typography.bodySmall)
                                    Text(liveYuNetFaceCount, style = MaterialTheme.typography.bodySmall)
                                    Text("人脸详细信息：", style = MaterialTheme.typography.bodySmall)
                                    Text(liveYuNetFaceDetails, style = MaterialTheme.typography.bodySmall)
                                    Text("左眼睁眼率：", style = MaterialTheme.typography.bodySmall)
                                    Text(liveYuNetLeftEye, style = MaterialTheme.typography.bodySmall)
                                    Text("右眼睁眼率：", style = MaterialTheme.typography.bodySmall)
                                    Text(liveYuNetRightEye, style = MaterialTheme.typography.bodySmall)
                                    Text("YuNet 检测耗时：", style = MaterialTheme.typography.bodySmall)
                                    Text(liveYuNetDetectionTime, style = MaterialTheme.typography.bodySmall)
                                    Text("双眼分析耗时：", style = MaterialTheme.typography.bodySmall)
                                    Text(liveYuNetEyeAnalysisTime, style = MaterialTheme.typography.bodySmall)
                                    if (liveYuNetError.isNotBlank()) {
                                        Text("异常：$liveYuNetError", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                                    }
                                }
                            }
                        }
                        Card(Modifier.fillMaxWidth().height(250.dp)) {
                            Column(
                                Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(8.dp),
                                verticalArrangement = Arrangement.spacedBy(4.dp)
                            ) {
                                Text("MediaPipe BlazeFace（同一整帧）", style = MaterialTheme.typography.titleSmall)
                                Text(liveMediaPipeFaceCount, style = MaterialTheme.typography.bodySmall)
                                Text("检测框与六点关键点：", style = MaterialTheme.typography.bodySmall)
                                Text(liveMediaPipeFaceDetails, style = MaterialTheme.typography.bodySmall)
                                Text("左眼状态：$liveMediaPipeLeftEye", style = MaterialTheme.typography.bodySmall)
                                Text("右眼状态：$liveMediaPipeRightEye", style = MaterialTheme.typography.bodySmall)
                                Text("BlazeFace 检测耗时：$liveMediaPipeDetectionTime；OCEC-S 双眼分析耗时：$liveMediaPipeEyeAnalysisTime", style = MaterialTheme.typography.bodySmall)
                                if (liveMediaPipeError.isNotBlank()) {
                                    Text("异常：$liveMediaPipeError", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                                }
                            }
                        }
                        Text(
                            "ML Kit、原生 YuNet 与 MediaPipe BlazeFace 在同一张转正摄像头帧上分别运行。MediaPipe 六点只表示粗略面部位置，不是眼睛睁闭判断；全部结果仅用于实验页，不参与正式睡眠判断。",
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
                        Text("姿势连续测试（实验页）", style = MaterialTheme.typography.titleSmall)
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceEvenly) {
                            listOf("站立", "左侧卧", "右侧卧").forEach { posture ->
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    RadioButton(selected = burstPosture == posture, onClick = { burstPosture = posture })
                                    Text(posture, style = MaterialTheme.typography.bodySmall)
                                }
                            }
                        }
                        Button(onClick = {
                            burstFrameCount.set(0); burstFramesSubmitted.set(0)
                            burstFormalCompleted.set(0); burstFormalSuccess.set(0); burstFormalPassed.set(0); burstFormalErrors.set(0); burstFormalTimeMs.set(0L)
                            burstFormalSummary = "正式路径 media.Image：等待同帧检测结果"
                            burstSuccess.forEach { it.set(0) }; burstErrors.forEach { it.set(0) }; burstTimeMs.forEach { it.set(0L) }
                            burstPostureRef.set(burstPosture); burstPreviews = emptyList()
                            burstSummary = "请保持当前姿势和手机方向不变，正在采集连续30帧……"
                            burstActive.set(true)
                        }, enabled = cameraReady && !burstActive.get(), modifier = Modifier.fillMaxWidth()) {
                            Text("开始30帧四方向测试")
                        }
                        if (burstPreviews.isNotEmpty()) {
                            Text("首帧五张图像预览：原始图、+90°、+180°、+270°、正式输入方向")
                            listOf("原始像素 0°", "像素 +90°", "像素 +180°", "像素 +270°", "正式输入方向").forEachIndexed { i, label ->
                                Text(label, style = MaterialTheme.typography.labelMedium)
                                Image(bitmap = burstPreviews[i].asImageBitmap(), contentDescription = label, contentScale = ContentScale.Fit, modifier = Modifier.fillMaxWidth().height(170.dp))
                            }
                        }
                        if (burstSummary.isNotBlank()) Text(burstSummary, style = MaterialTheme.typography.bodySmall)
                        if (burstFormalSummary.isNotBlank()) Text(burstFormalSummary, style = MaterialTheme.typography.bodySmall)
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
                                Text("各路径统一使用同一张原始彩色样本、同一尺寸和方向；增强及 Roll 校正均只作用于独立副本，眼睛状态统一由 OCEC-S 分类。")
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
                                                    FaceDetectionOverlay(
                                                        bitmap = path.bitmap,
                                                        mlKitBoxes = path.faceBoxes,
                                                        yuNetFaces = path.nativeDetection
                                                            ?.takeIf { it.errorMessage == null }
                                                            ?.faces.orEmpty()
                                                    )
                                                    Text(
                                                        "框：BlazeFace 人脸定位",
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
                                                Text("眼部结构线索：左眼关键点 ${if (path.observation.leftEye?.landmarkDetected == true) "有" else "无"}、轮廓点 ${path.observation.leftEye?.contourPointCount ?: 0}；右眼关键点 ${if (path.observation.rightEye?.landmarkDetected == true) "有" else "无"}、轮廓点 ${path.observation.rightEye?.contourPointCount ?: 0}")
                                                Text("头部姿态：Yaw ${angleText(path.observation.yawDegrees)}；Pitch ${angleText(path.observation.pitchDegrees)}；Euler Roll ${angleText(path.observation.rollEulerDegrees)}")
                                                Text("双眼连线 Roll：${angleText(path.observation.eyeLineRollDegrees)}；本轮校正：${angleText(path.observation.rollCorrectionDegrees)}")
                                                Text("人工真值：左眼 ${selectedSample.leftEye.displayName}/${selectedSample.leftEyeVisibility.displayName}；右眼 ${selectedSample.rightEye.displayName}/${selectedSample.rightEyeVisibility.displayName}")
                                                Text("可见眼准确性：左眼 ${accuracyText(path.leftEyeCorrect)}；右眼 ${accuracyText(path.rightEyeCorrect)}")
                                            }
                                            path.nativeDetection?.let { native ->
                                                Text("原生 YuNet 独立定位：人脸 ${native.faceCount} 张；宽度≥5%：${native.eligibleFaceCount} 张；耗时 ${native.elapsedNanos / 1_000_000} ms")
                                                if (native.errorMessage != null) {
                                                    Text("YuNet 异常：${native.errorMessage}", color = MaterialTheme.colorScheme.error)
                                                } else {
                                                    native.faces.firstOrNull()?.let { face ->
                                                        Text("首张人脸框：${face.left.toInt()},${face.top.toInt()} — ${face.right.toInt()},${face.bottom.toInt()}；置信度 ${String.format(Locale.US, "%.2f", face.score)}")
                                                    }
                                                    Text("YuNet 五点仅用于备用定位，不作为眼睛睁闭证据。")
                                                }
                                            }
                                            Text("平均亮度：${String.format(Locale.US, "%.1f", path.meanLuma)}；标准差：${String.format(Locale.US, "%.1f", path.standardDeviation)}")
                                            Text("高光裁切比例（像素值≥250）：${String.format(Locale.US, "%.2f%%", path.highlightClipRatio * 100f)}")
                                                    Text("增强处理：${path.enhancementNanos / 1_000_000} ms；YuNet定位→ML Kit眼部分析：${path.inferenceNanos / 1_000_000} ms")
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
            "当前对照仅在本机运行：每条样本路径由 MediaPipe BlazeFace 定位唯一人脸，再用 OCEC-S 对左右眼分别分类；BlazeFace 的眼部关键点只用于确定裁剪中心，不直接作为睁眼/闭眼证据。关键点只辅助几何定位，不代表睁眼/闭眼；无效时保留原裁剪，眼睛状态仍由 ML Kit 独立给出。该校正不能消除 Yaw/Pitch 造成的遮挡或透视变化。多人脸、定位异常时不回退到整图结果；实验结果不进入正式睡眠判断。",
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
    mlKitBoxes: List<NormalizedFaceBox>,
    yuNetFaces: List<NativeFaceBox>
) {
    Box(Modifier.fillMaxWidth().height(125.dp)) {
        Image(
            bitmap = bitmap.asImageBitmap(),
            contentDescription = "ML Kit 与 YuNet 人脸检测框叠加图",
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

            mlKitBoxes.forEach { drawNormalizedBox(it, Color(0xFF22C55E)) }
            yuNetFaces.forEach { face ->
                drawNormalizedBox(
                    NormalizedFaceBox(
                        face.left / bitmap.width.toFloat(),
                        face.top / bitmap.height.toFloat(),
                        face.right / bitmap.width.toFloat(),
                        face.bottom / bitmap.height.toFloat()
                    ),
                    Color(0xFF3B82F6)
                )
            }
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

private fun alignFaceCropByEyeLandmarks(
    source: Bitmap,
    eye1X: Float,
    eye1Y: Float,
    eye2X: Float,
    eye2Y: Float
): Pair<Bitmap, Float>? {
    if (!eye1X.isFinite() || !eye1Y.isFinite() || !eye2X.isFinite() || !eye2Y.isFinite()) return null
    val dx = eye2X - eye1X
    val dy = eye2Y - eye1Y
    val eyeDistance = hypot(dx.toDouble(), dy.toDouble())
    if (!eyeDistance.isFinite() || eyeDistance < source.width * 0.08) return null
    if (eyeDistance > source.width * 0.95) return null

    val rollDegrees = Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat()
    if (!rollDegrees.isFinite() || kotlin.math.abs(rollDegrees) > 60f) return null
    if (kotlin.math.abs(rollDegrees) < 1f) return source to rollDegrees

    return try {
        val matrix = Matrix().apply { postRotate(-rollDegrees) }
        Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true) to rollDegrees
    } catch (_: Exception) {
        null
    } catch (_: OutOfMemoryError) {
        null
    }
}

private fun rotateExperimentBitmap(source: Bitmap, degrees: Int): Bitmap {
    val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
    return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
}

private fun rotateAnalysisFrame(source: Bitmap, rotationDegrees: Int): Bitmap {
    val normalized = ((rotationDegrees % 360) + 360) % 360
    if (normalized == 0) return source
    val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
    return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
}
