package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.TotalCaptureResult
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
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
import androidx.compose.ui.platform.LocalContext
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

@Composable
internal fun RecognitionExperimentScreen(
    activity: ComponentActivity,
    protectionRunning: Boolean,
    cameraGranted: Boolean,
    onRequestCamera: () -> Unit,
    onBack: () -> Unit
) {
    val store = remember(activity) { RecognitionExperimentStore(activity) }
    var samples by remember { mutableStateOf(emptyList<RecognitionExperimentSample>()) }
    var selectedId by rememberSaveable { mutableStateOf<String?>(null) }
    var leftLabel by rememberSaveable { mutableStateOf(SampleEyeLabel.UNCERTAIN) }
    var rightLabel by rememberSaveable { mutableStateOf(SampleEyeLabel.UNCERTAIN) }
    var lightingCondition by rememberSaveable { mutableStateOf(SampleLightingCondition.OTHER) }
    var captureLightingCondition by rememberSaveable { mutableStateOf(SampleLightingCondition.OTHER) }
    val captureRequested = remember { AtomicBoolean(false) }
    val requestedLighting = remember { AtomicReference(SampleLightingCondition.OTHER) }
    var liveFrame by remember { mutableStateOf<Bitmap?>(null) }
    var liveEnhancedFrame by remember { mutableStateOf<Bitmap?>(null) }
    var liveDiagnostic by remember { mutableStateOf("等待正式检测路径的分析帧与 ML Kit 结果……") }
    var cameraReady by remember { mutableStateOf(false) }
    var capturing by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("") }
    var confirmClear by remember { mutableStateOf(false) }
    var comparing by remember { mutableStateOf(false) }
    var comparisonResult by remember { mutableStateOf<RecognitionExperimentRun?>(null) }
    val scope = rememberCoroutineScope()
    val selectedSample = samples.firstOrNull { it.id == selectedId } ?: samples.firstOrNull()
    var samplePreview by remember(selectedSample?.id) { mutableStateOf<Bitmap?>(null) }

    LaunchedEffect(store) {
        samples = withContext(Dispatchers.IO) { store.listSamples() }
    }
    LaunchedEffect(selectedSample?.id) {
        val imagePath = selectedSample?.imageFile?.absolutePath
        samplePreview = if (imagePath == null) null else withContext(Dispatchers.IO) {
            BitmapFactory.decodeFile(imagePath)
        }
    }
    DisposableEffect(samplePreview) {
        val displayedSample = samplePreview
        onDispose { displayedSample?.recycle() }
    }

    DisposableEffect(liveFrame) {
        val displayedFrame = liveFrame
        onDispose { displayedFrame?.recycle() }
    }

    LaunchedEffect(liveFrame) {
        val source = liveFrame
        liveEnhancedFrame = null
        if (source != null && !source.isRecycled) {
            val enhanced = withContext(Dispatchers.Default) {
                val sourceCopy = source.copy(Bitmap.Config.ARGB_8888, false)
                try {
                    RecognitionExperimentRunner.enhanceLivePreview(
                        sourceCopy,
                        android.os.SystemClock.elapsedRealtime()
                    )
                } finally {
                    sourceCopy.recycle()
                }
            }
            if (liveFrame === source) {
                liveEnhancedFrame = enhanced
            } else {
                enhanced.recycle()
            }
        }
    }

    DisposableEffect(liveEnhancedFrame) {
        val displayedFrame = liveEnhancedFrame
        onDispose { displayedFrame?.recycle() }
    }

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

    DisposableEffect(activity, cameraGranted, protectionRunning) {
        var provider: ProcessCameraProvider? = null
        var boundAnalysis: ImageAnalysis? = null
        var exposureController: CameraExposureController? = null
        val disposed = AtomicBoolean(false)
        val inFlight = AtomicInteger(0)
        val detectorClosed = AtomicBoolean(false)
        val analysisExecutor = if (cameraGranted && !protectionRunning) Executors.newSingleThreadExecutor() else null
        val detector = FaceDetection.getClient(
            FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                .build()
        )
        val faceValidationEngine = FaceValidationEngine()
        val lastPreviewUpdate = AtomicLong(0L)
        val lastMlKitStart = AtomicLong(Long.MIN_VALUE)
        val mlKitInFlight = AtomicBoolean(false)
        captureRequested.set(false)
        cameraReady = false

        fun finishIfDrained() {
            if (disposed.get() && inFlight.get() == 0) {
                if (detectorClosed.compareAndSet(false, true)) runCatching { detector.close() }
                analysisExecutor?.shutdown()
            }
        }

        if (cameraGranted && !protectionRunning) {
            val future = ProcessCameraProvider.getInstance(activity)
            future.addListener({
                if (disposed.get()) return@addListener
                try {
                    provider = future.get()
                    val builder = ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    Camera2Interop.Extender(builder).setSessionCaptureCallback(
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
                                    samples = (listOf(sample) + samples.filterNot { it.id == sample.id })
                                        .sortedByDescending { it.capturedAtMillis }
                                    selectedId = sample.id
                                    status = "已保存这张 ML Kit 分析帧：" + sample.id
                                }
                                bitmapError?.let { status = "分析帧显示/保存失败：" + it }
                                if (savedSample != null || bitmapError != null) capturing = false
                            }
                        }

                        val mediaImage = proxy.image
                        if (mediaImage == null) {
                            proxy.close()
                            ContextCompat.getMainExecutor(activity).execute {
                                if (!disposed.get()) liveDiagnostic = "ImageProxy.image=null；本帧未送入 ML Kit"
                            }
                            return@setAnalyzer
                        }

                        // Exposure sampling remains independent of the ML Kit rate limit.
                        exposureController?.onImageFrame(proxy)
                        val previousMlKitStart = lastMlKitStart.get()
                        val rateLimited = previousMlKitStart != Long.MIN_VALUE &&
                            now - previousMlKitStart < ML_KIT_MIN_INTERVAL_MS
                        if (rateLimited || !mlKitInFlight.compareAndSet(false, true)) {
                            // This frame was not submitted; release it immediately instead of queuing it.
                            proxy.close()
                            return@setAnalyzer
                        }
                        lastMlKitStart.set(now)
                        inFlight.incrementAndGet()
                        try {
                            val task = detector.process(InputImage.fromMediaImage(mediaImage, proxy.imageInfo.rotationDegrees))
                            task.addOnSuccessListener(analysisExecutor!!) { faces ->
                                val rotation = proxy.imageInfo.rotationDegrees
                                val width = if (rotation == 90 || rotation == 270) proxy.height else proxy.width
                                val height = if (rotation == 90 || rotation == 270) proxy.width else proxy.height
                                val validation = faceValidationEngine.validateFrameDetailed(faces, width, height)
                                val targetIndex = faceValidationEngine.targetIndexForFrame(faces, validation.acceptedIndexes)
                                val target = targetIndex?.let { faces.getOrNull(it) }
                                val left = target?.leftEyeOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无法判断"
                                val right = target?.rightEyeOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无法判断"
                                val diagnostic = "正式路径 ML Kit 输入：ImageProxy.mediaImage（同一帧）" +
                                    "\n分析帧：" + proxy.width + "×" + proxy.height + "，旋转 " + rotation + "°" +
                                    "\nML Kit 人脸：" + faces.size + "；通过正式人脸框校验：" + validation.acceptedIndexes.size +
                                    "\n稳定目标脸：" + (if (target != null) "已锁定" else "尚未锁定/无法唯一确定") +
                                    "\n目标左眼概率：" + left + "；右眼概率：" + right +
                                    "\n睁眼阈值：0.25；正式流程还会执行窗口统计与睡眠规则" +
                                    "\n曝光控制：" + (exposureController?.summary() ?: "初始化中")
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) liveDiagnostic = diagnostic
                                }
                            }.addOnFailureListener(analysisExecutor!!) { error ->
                                val message = "ML Kit 检测失败：" + error.javaClass.simpleName + ": " + (error.message ?: "未知错误")
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) liveDiagnostic = message
                                }
                            }.addOnCompleteListener(analysisExecutor!!) {
                                proxy.close()
                                mlKitInFlight.set(false)
                                inFlight.decrementAndGet()
                                finishIfDrained()
                            }
                        } catch (error: Exception) {
                            proxy.close()
                            mlKitInFlight.set(false)
                            inFlight.decrementAndGet()
                            val message = "ML Kit 输入失败：" + error.javaClass.simpleName + ": " + (error.message ?: "未知错误")
                            ContextCompat.getMainExecutor(activity).execute {
                                if (!disposed.get()) liveDiagnostic = message
                            }
                            finishIfDrained()
                        }
                    }
                    val boundCamera = provider!!.bindToLifecycle(activity, CameraSelector.DEFAULT_FRONT_CAMERA, analysis)
                    boundAnalysis = analysis
                    exposureController = CameraExposureController(boundCamera, analysisExecutor!!) { }
                    cameraReady = true
                    status = "正式检测同源分析已就绪：显示帧、ML Kit 输入和保存样本均来自 ImageAnalysis"
                } catch (error: Exception) {
                    status = "摄像头启动失败：" + error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
                    liveDiagnostic = status
                }
            }, ContextCompat.getMainExecutor(activity))
        }

        onDispose {
            disposed.set(true)
            captureRequested.set(false)
            boundAnalysis?.let { analysis ->
                analysis.clearAnalyzer()
                runCatching { provider?.unbind(analysis) }
            }
            runCatching { exposureController?.close() }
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
                        val currentEnhancedFrame = liveEnhancedFrame
                        Row(
                            Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
                                Text("原始图像", style = MaterialTheme.typography.labelLarge)
                                if (currentFrame != null) {
                                    Image(
                                        bitmap = currentFrame.asImageBitmap(),
                                        contentDescription = "原始摄像头图像",
                                        contentScale = ContentScale.Fit,
                                        modifier = Modifier.fillMaxWidth().height(180.dp)
                                    )
                                } else {
                                    Box(Modifier.fillMaxWidth().height(180.dp), contentAlignment = Alignment.Center) {
                                        Text("等待图像")
                                    }
                                }
                            }
                            Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
                                Text("增强图像（Gamma + CLAHE）", style = MaterialTheme.typography.labelLarge)
                                if (currentEnhancedFrame != null) {
                                    Image(
                                        bitmap = currentEnhancedFrame.asImageBitmap(),
                                        contentDescription = "Gamma 和 CLAHE 增强后的摄像头图像",
                                        contentScale = ContentScale.Fit,
                                        modifier = Modifier.fillMaxWidth().height(180.dp)
                                    )
                                } else {
                                    Box(Modifier.fillMaxWidth().height(180.dp), contentAlignment = Alignment.Center) {
                                        Text(if (currentFrame == null) "等待图像" else "正在生成增强图")
                                    }
                                }
                            }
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
                            scope.launch {
                                runCatching {
                                    withContext(Dispatchers.IO) {
                                        store.saveLabels(selectedSample.id, leftLabel, rightLabel, lightingCondition)
                                        store.listSamples()
                                    }
                                }.onSuccess { updatedSamples ->
                                    samples = updatedSamples
                                    status = "人工标注已保存在本机。"
                                }.onFailure { status = "保存标注失败：${it.message}" }
                            }
                        },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("保存人工标注") }
                    Text("样本：${selectedSample.id}", style = MaterialTheme.typography.labelSmall)
                    Button(
                        onClick = {
                            if (comparing) return@Button
                            comparing = true
                            comparisonResult = null
                            status = "正在运行原图与增强图识别对照……"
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
                        else Text("运行原图 / 增强图识别对照")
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
                                verticalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Text("本次对照结果", style = MaterialTheme.typography.titleMedium)
                                Text("光照：${result.lightingCondition.displayName}")
                                Text("原图识别耗时：${result.originalDetectionNanos / 1_000_000} ms")
                                if (result.originalDetectionError != null) {
                                    Text("原图检测异常：${result.originalDetectionError}")
                                } else {
                                    Text("原图检测到的人脸数：${result.originalFaceCount}")
                                    Text("符合画面宽度至少 5% 条件的人脸数：${result.originalEligibleFaceCount}")
                                    Text(
                                        when (result.originalEligibleFaceCount) {
                                            0 -> "原图结果：未检测到符合条件的人脸"
                                            1 -> "原图结果：检测到一张符合条件的人脸"
                                            else -> "原图结果：检测到多张符合条件的人脸，无法唯一确定目标脸"
                                        }
                                    )
                                }
                                Text("原图左眼：${eyeStateText(result.originalObservation.leftEye?.state)}；睁眼概率：${result.originalObservation.leftEye?.openProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无"}")
                                Text("原图右眼：${eyeStateText(result.originalObservation.rightEye?.state)}；睁眼概率：${result.originalObservation.rightEye?.openProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无"}")
                                result.originalObservation.faceBox?.let { box ->
                                    Text("原图人脸框（归一化）：左 ${String.format(Locale.US, "%.3f", box.left)}，上 ${String.format(Locale.US, "%.3f", box.top)}，右 ${String.format(Locale.US, "%.3f", box.right)}，下 ${String.format(Locale.US, "%.3f", box.bottom)}")
                                }
                                result.results.forEach { item ->
                                    Text(item.variantName, style = MaterialTheme.typography.titleSmall)
                                    Text("识别对照结论：${consistencyText(item.report.result)}")
                                    Text("人脸框重叠度（IoU）：${item.report.faceIou?.let { String.format(Locale.US, "%.3f", it) } ?: "不可比较"}")
                                    Text("左眼：原图 ${eyeStateText(item.report.leftEye?.originalState)} → 增强图 ${eyeStateText(item.report.leftEye?.enhancedState)}；睁眼概率 ${item.report.leftEye?.originalOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无"} / ${item.report.leftEye?.enhancedOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无"}")
                                    Text("右眼：原图 ${eyeStateText(item.report.rightEye?.originalState)} → 增强图 ${eyeStateText(item.report.rightEye?.enhancedState)}；睁眼概率 ${item.report.rightEye?.originalOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无"} / ${item.report.rightEye?.enhancedOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无"}")
                                    Text("人工标注准确性：左眼 原图 ${accuracyText(item.originalLeftCorrect)} / 增强图 ${accuracyText(item.enhancedLeftCorrect)}；右眼 原图 ${accuracyText(item.originalRightCorrect)} / 增强图 ${accuracyText(item.enhancedRightCorrect)}")
                                    Text("增强处理+识别耗时：${item.processingNanos / 1_000_000} ms")
                                    Text("增强图检测耗时：${item.enhancedDetectionNanos / 1_000_000} ms")
                                    if (item.enhancedDetectionError != null) {
                                        Text(
                                            "增强图检测异常：${item.enhancedDetectionError}",
                                            color = MaterialTheme.colorScheme.error
                                        )
                                    } else {
                                        Text("增强图检测到的人脸数：${item.enhancedFaceCount ?: "未知"}")
                                        Text("增强图符合画面宽度至少 5% 条件的人脸数：${item.enhancedEligibleFaceCount ?: "未知"}")
                                    }
                                    Text(
                                        "注意：一致性不等于正确；准确性以人工标注为准。UNKNOWN 不计为正确或错误。",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant
                                    )
                                }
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
            "当前对照仅在本机运行：同一张照片分别送入原图和 Gamma + CLAHE 增强图进行独立 ML Kit 检测，结果按人工标注统计。它只用于实验分析，不会进入正式睡眠判断。",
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
                    confirmClear = false
                    scope.launch {
                        withContext(Dispatchers.IO) { store.deleteAll() }
                        samples = emptyList()
                        selectedId = null
                        status = "本机实验样本已清空。"
                    }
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

private fun consistencyText(value: EnhancementConsistency): String = when (value) {
    EnhancementConsistency.CONSISTENT -> "原图与增强图识别一致"
    EnhancementConsistency.BOTH_FACE_MISSING -> "原图和增强图均未检测到人脸"
    EnhancementConsistency.FACE_MISSING_IN_ENHANCED -> "原图检测到人脸，增强图未检测到"
    EnhancementConsistency.FACE_ONLY_IN_ENHANCED -> "仅增强图检测到人脸"
    EnhancementConsistency.FACE_IDENTITY_MISMATCH -> "两张图的人脸位置不匹配"
    EnhancementConsistency.LEFT_EYE_STATE_DISAGREEMENT -> "左眼识别结果不一致"
    EnhancementConsistency.RIGHT_EYE_STATE_DISAGREEMENT -> "右眼识别结果不一致"
    EnhancementConsistency.BOTH_EYE_STATE_DISAGREEMENT -> "左右眼识别结果均不一致"
    EnhancementConsistency.EYE_STATE_UNKNOWN -> "至少一只眼睛无法判断"
    EnhancementConsistency.ORIGINAL_INVALID -> "原图检测无效"
    EnhancementConsistency.ENHANCED_INVALID -> "增强图检测无效"
    EnhancementConsistency.FRAME_MISMATCH -> "对照图像帧不匹配"
}

private fun accuracyText(value: Boolean?): String = when (value) {
    true -> "正确"
    false -> "错误"
    null -> "未判定"
}



private const val ML_KIT_MIN_INTERVAL_MS = 200L

private fun rotateAnalysisFrame(source: Bitmap, rotationDegrees: Int): Bitmap {
    val normalized = ((rotationDegrees % 360) + 360) % 360
    if (normalized == 0) return source
    val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
    return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
}
