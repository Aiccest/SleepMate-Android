package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.util.Log
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.TotalCaptureResult
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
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
    var sampleEnhancedPreview by remember { mutableStateOf<Bitmap?>(null) }
    var showManualValidation by rememberSaveable { mutableStateOf(false) }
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
    LaunchedEffect(selectedSample?.id, selectedSample?.analysisFrameId) {
        val imagePath = selectedSample?.imageFile?.absolutePath
        val enhancedPath = selectedSample?.enhancedImageFile?.absolutePath
        // 先让页面完成首帧显示，再按需在 IO 线程逐张加载缩略预览。
        kotlinx.coroutines.yield()
        samplePreview = withContext(Dispatchers.IO) {
            decodeExperimentPreview(imagePath)
        }
        sampleEnhancedPreview = withContext(Dispatchers.IO) {
            decodeExperimentPreview(enhancedPath)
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

    DisposableEffect(sampleEnhancedPreview) {
        val displayedFrame = sampleEnhancedPreview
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
        var detector: FaceDetector? = null
        val lastMlKitStart = AtomicLong(Long.MIN_VALUE)
        val nextFrameId = AtomicLong(0L)
        val mlKitInFlight = AtomicBoolean(false)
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

        fun diagnosticFor(
            label: String,
            faces: List<com.google.mlkit.vision.face.Face>,
            width: Int,
            height: Int,
            elapsedNanos: Long
        ): String {
            // 单帧校验直接复用正式监测的 FaceValidationEngine 规则。
            // 本页不模拟多帧目标脸锁定；多帧跟踪仍只由正式监测负责。
            val validation = FaceValidationEngine().validateFrameDetailed(faces, width, height)
            val eligibleIndexes = validation.acceptedIndexes
            val target = eligibleIndexes.singleOrNull()?.let { faces.getOrNull(it) }
            val targetStatus = when (eligibleIndexes.size) {
                0 -> "无符合条件的人脸"
                1 -> "唯一合格人脸已选取（单帧实验）"
                else -> "存在多张合格人脸，目标不唯一"
            }
            val leftProbability = target?.leftEyeOpenProbability
            val rightProbability = target?.rightEyeOpenProbability
            // Match formal monitoring: both probabilities must be present, finite and within [0, 1].
            val probabilitiesValid = leftProbability != null && rightProbability != null &&
                leftProbability.isFinite() && rightProbability.isFinite() &&
                leftProbability in 0f..1f && rightProbability in 0f..1f
            val left = if (probabilitiesValid) String.format(Locale.US, "%.2f", leftProbability) else "无法判断"
            val right = if (probabilitiesValid) String.format(Locale.US, "%.2f", rightProbability) else "无法判断"
            val eyeState = when {
                !probabilitiesValid -> "无法判断"
                leftProbability!! >= 0.25f && rightProbability!! >= 0.25f -> "双眼同时睁开"
                else -> "未满足双眼同时睁开"
            }
            return label + "：检测到人脸 " + faces.size +
                "；通过 5% 人脸框校验 " + eligibleIndexes.size +
                "；单帧选择 " + targetStatus +
                "；左眼 " + left + "；右眼 " + right +
                "；双眼状态 " + eyeState +
                "；检测耗时 " + (elapsedNanos / 1_000_000L) + " ms"
        }

        if (cameraGranted && !protectionRunning) {
            // 只有确实具备摄像头使用条件时才初始化 ML Kit；查看样本或等待授权时不创建识别器。
            var initializationStage = "FaceDetectorOptions.Builder"
            detector = try {
                initializationStage = "FaceDetection.getClient"
                FaceDetection.getClient(createSleepMateFaceDetectorOptions())
            } catch (error: Exception) {
                val detail = Log.getStackTraceString(error)
                Log.e("SleepMateFaceInit", "ML Kit face detector initialization failed at $initializationStage", error)
                status = "人脸识别器初始化失败（阶段：$initializationStage）：" +
                    error.javaClass.simpleName + "：" + (error.message ?: "未知错误") +
                    "\n\n完整异常堆栈：\n" + detail
                null
            }
            val activeDetector = detector
            if (activeDetector != null) {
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
                        // 采集区只做低频原图预览；只有用户按下保存时才执行增强和双路 ML Kit。
                        val previousStart = lastMlKitStart.get()
                        val rateLimited = previousStart != Long.MIN_VALUE &&
                            now - previousStart < ML_KIT_MIN_INTERVAL_MS
                        val forceCapture = captureRequested.get()
                        if ((rateLimited && !forceCapture) || !mlKitInFlight.compareAndSet(false, true)) {
                            exposureController?.onImageFrame(proxy)
                            proxy.close()
                            return@setAnalyzer
                        }

                        lastMlKitStart.set(now)
                        inFlight.incrementAndGet()
                        exposureController?.onImageFrame(proxy)
                        var originalBitmap: Bitmap? = null
                        var enhancedBitmap: Bitmap? = null
                        val frameId = nextFrameId.incrementAndGet()

                        fun finishFrame(originalResult: String, enhancedResult: String, sampleId: String) {
                            val originalForUi = originalBitmap
                            val enhancedForSave = enhancedBitmap
                            try {
                                val updatedSample = store.saveAnalysisComparison(
                                    sampleId,
                                    enhancedForSave ?: throw IllegalStateException("增强图为空"),
                                    frameId,
                                    originalResult,
                                    enhancedResult
                                )
                                enhancedForSave.recycle()
                                enhancedBitmap = null
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) {
                                        originalForUi?.let { liveFrame = it }
                                        samples = (listOf(updatedSample) + samples.filterNot { it.id == updatedSample.id })
                                            .sortedByDescending { it.capturedAtMillis }
                                        selectedId = updatedSample.id
                                        status = "样本已保存并完成双路分析：" + updatedSample.id
                                        capturing = false
                                    } else {
                                        originalForUi?.recycle()
                                    }
                                }
                                originalBitmap = null
                            } catch (error: Exception) {
                                originalForUi?.recycle()
                                enhancedForSave?.recycle()
                                originalBitmap = null
                                enhancedBitmap = null
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) {
                                        status = "对比结果保存失败：" + (error.message ?: error.javaClass.simpleName)
                                        capturing = false
                                    }
                                }
                            } finally {
                                proxy.close()
                                mlKitInFlight.set(false)
                                inFlight.decrementAndGet()
                                finishIfDrained()
                            }
                        }

                        try {
                            val rawBitmap = proxy.toBitmap()
                            originalBitmap = rotateAnalysisFrame(rawBitmap, proxy.imageInfo.rotationDegrees)
                            if (originalBitmap !== rawBitmap) rawBitmap.recycle()

                            if (!captureRequested.compareAndSet(true, false)) {
                                val preview = originalBitmap
                                originalBitmap = null
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) preview?.let { liveFrame = it } else preview?.recycle()
                                }
                                proxy.close()
                                mlKitInFlight.set(false)
                                inFlight.decrementAndGet()
                                finishIfDrained()
                                return@setAnalyzer
                            }

                            val sample = store.registerAnalysisFrame(
                                originalBitmap!!,
                                0,
                                requestedLighting.get()
                            )
                            // 以刚刚落盘的 JPEG 作为两路共同输入，确保分析对象与保存样本完全一致。
                            val storedOriginal = BitmapFactory.decodeFile(sample.imageFile.absolutePath)
                                ?: throw IllegalStateException("无法重新读取已保存的原始样本")
                            originalBitmap?.recycle()
                            originalBitmap = storedOriginal
                            enhancedBitmap = RecognitionExperimentRunner.enhanceLivePreview(
                                storedOriginal,
                                frameId
                            )
                            ContextCompat.getMainExecutor(activity).execute {
                                if (!disposed.get()) {
                                    samples = (listOf(sample) + samples.filterNot { it.id == sample.id })
                                        .sortedByDescending { it.capturedAtMillis }
                                    selectedId = sample.id
                                    status = "原始样本已保存，正在分析同一帧的原图和增强图……"
                                }
                            }

                            // 关键：原图识别直接使用正式监测同款 CameraX MediaImage 输入与旋转角度。
                            // ImageProxy 必须保持打开，直到原图和增强图两路识别全部完成。
                            val mediaImage = proxy.image
                                ?: throw IllegalStateException("CameraX 当前帧没有可用的 MediaImage")
                            val rotationDegrees = proxy.imageInfo.rotationDegrees
                            val orientedWidth = if (rotationDegrees == 90 || rotationDegrees == 270) proxy.height else proxy.width
                            val orientedHeight = if (rotationDegrees == 90 || rotationDegrees == 270) proxy.width else proxy.height
                            val originalInputImage = InputImage.fromMediaImage(mediaImage, rotationDegrees)
                            val originalStarted = System.nanoTime()
                            val originalTask = activeDetector.process(originalInputImage)
                            originalTask.addOnCompleteListener(analysisExecutor!!) { originalCompleted ->
                                val originalElapsed = System.nanoTime() - originalStarted
                                val originalResult = if (originalCompleted.isSuccessful) {
                                    runCatching {
                                        diagnosticFor(
                                            "原图 ML Kit",
                                            originalCompleted.result,
                                            orientedWidth,
                                            orientedHeight,
                                            originalElapsed
                                        )
                                    }.getOrElse { "原图结果校验失败：" + (it.message ?: it.javaClass.simpleName) }
                                } else {
                                    "原图检测失败：" + (originalCompleted.exception?.message ?: "未知错误")
                                }

                                try {
                                    val enhancedStarted = System.nanoTime()
                                    val enhancedTask = activeDetector.process(InputImage.fromBitmap(enhancedBitmap!!, 0))
                                    enhancedTask.addOnCompleteListener(analysisExecutor!!) { enhancedCompleted ->
                                        val enhancedElapsed = System.nanoTime() - enhancedStarted
                                        val enhancedResult = if (enhancedCompleted.isSuccessful) {
                                            runCatching {
                                                diagnosticFor(
                                                    "增强图 ML Kit",
                                                    enhancedCompleted.result,
                                                        enhancedBitmap!!.width,
                                                    enhancedBitmap!!.height,
                                                    enhancedElapsed
                                                )
                                            }.getOrElse { "增强图结果校验失败：" + (it.message ?: it.javaClass.simpleName) }
                                        } else {
                                            "增强图检测失败：" + (enhancedCompleted.exception?.message ?: "未知错误")
                                        }
                                        finishFrame(originalResult, enhancedResult, sample.id)
                                    }
                                } catch (error: Exception) {
                                    finishFrame(
                                        originalResult,
                                        "增强图输入失败：" + (error.message ?: error.javaClass.simpleName),
                                        sample.id
                                    )
                                }
                            }
                        } catch (error: Exception) {
                            captureRequested.set(false)
                            originalBitmap?.recycle()
                            enhancedBitmap?.recycle()
                            originalBitmap = null
                            enhancedBitmap = null
                            ContextCompat.getMainExecutor(activity).execute {
                                if (!disposed.get()) {
                                    status = "采集/分析失败：" + error.javaClass.simpleName + "：" +
                                        (error.message ?: "未知错误")
                                    capturing = false
                                }
                            }
                            proxy.close()
                            mlKitInFlight.set(false)
                            inFlight.decrementAndGet()
                            finishIfDrained()
                        }
                    }
                    val boundCamera = provider!!.bindToLifecycle(activity, CameraSelector.DEFAULT_FRONT_CAMERA, analysis)
                    boundAnalysis = analysis
                    exposureController = CameraExposureController(boundCamera, analysisExecutor!!) { }
                    cameraReady = true
                    status = "摄像头预览已就绪；保存样本后才执行原图/增强图双路识别"
                } catch (error: Exception) {
                    status = "摄像头启动失败：" + error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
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
            runCatching { exposureController?.close() }
            liveFrame = null
            sampleEnhancedPreview = null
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
                        Text(
                            if (cameraReady) "摄像头状态：已连接" else "摄像头状态：正在初始化",
                            style = MaterialTheme.typography.bodySmall
                        )
                        if (currentFrame != null) {
                            Image(
                                bitmap = currentFrame.asImageBitmap(),
                                contentDescription = "前置摄像头实时原始画面",
                                contentScale = ContentScale.Fit,
                                modifier = Modifier.fillMaxWidth().height(240.dp)
                            )
                        } else {
                            Box(Modifier.fillMaxWidth().height(240.dp), contentAlignment = Alignment.Center) {
                                Text("等待摄像头画面")
                            }
                        }
                        Text(
                            "人脸状态：保存样本后检测",
                            style = MaterialTheme.typography.bodySmall
                        )
                        Text(
                            "采集预览仅显示原始画面；此时不运行人脸识别和图像增强。保存后才对该样本执行双路分析。",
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
                            else Text("保存样本并分析对比")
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
                    TextButton(
                        onClick = { if (!capturing && !comparing) confirmClear = true },
                        enabled = samples.isNotEmpty() && !capturing && !comparing
                    ) {
                        Text("清空")
                    }
                }
                if (selectedSample == null) {
                    Text("还没有样本。先用前置摄像头拍摄一张。", style = MaterialTheme.typography.bodySmall)
                } else {
                    Row(
                        Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
                            Text("原始图像", style = MaterialTheme.typography.labelLarge)
                            samplePreview?.let { bitmap ->
                                Image(
                                    bitmap = bitmap.asImageBitmap(),
                                    contentDescription = "保存的原始样本图",
                                    contentScale = ContentScale.Fit,
                                    modifier = Modifier.fillMaxWidth().height(180.dp)
                                )
                            } ?: Text("暂无原图")
                        }
                        Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
                            Text("彩色增强图", style = MaterialTheme.typography.labelLarge)
                            sampleEnhancedPreview?.let { bitmap ->
                                Image(
                                    bitmap = bitmap.asImageBitmap(),
                                    contentDescription = "同一样本生成的彩色增强图",
                                    contentScale = ContentScale.Fit,
                                    modifier = Modifier.fillMaxWidth().height(180.dp)
                                )
                            } ?: Text("等待保存后生成")
                        }
                    }
                    Text(
                        selectedSample.originalDiagnostic ?: "原图识别结果：尚未完成分析",
                        style = MaterialTheme.typography.bodySmall
                    )
                    Text(
                        selectedSample.enhancedDiagnostic ?: "增强图识别结果：尚未完成分析",
                        style = MaterialTheme.typography.bodySmall
                    )
                    Text(
                        "帧编号：" + (selectedSample.analysisFrameId?.toString() ?: "待分析"),
                        style = MaterialTheme.typography.labelSmall
                    )
                    Text(
                        SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault())
                            .format(Date(selectedSample.capturedAtMillis)),
                        style = MaterialTheme.typography.bodySmall
                    )
                    TextButton(onClick = { showManualValidation = !showManualValidation }) {
                        Text(if (showManualValidation) "收起人工标注准确率验证" else "人工标注准确率验证（可选）")
                    }
                    if (showManualValidation) {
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
            "自动对比仅在本机运行：对保存的同一张原始样本生成彩色增强图，再分别进行 ML Kit 检测。没有人工标注时只比较识别结果与一致性，不代表准确率；人工标注准确率验证为可选功能。所有结果仅用于实验分析，不会进入正式睡眠判断。",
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
                TextButton(
                    onClick = {
                        confirmClear = false
                        if (!capturing && !comparing) {
                            scope.launch {
                                withContext(Dispatchers.IO) { store.deleteAll() }
                                samples = emptyList()
                                selectedId = null
                                status = "本机实验样本已清空。"
                            }
                        }
                    },
                    enabled = !capturing && !comparing
                ) { Text("删除全部") }
            },
            dismissButton = {
                TextButton(onClick = { confirmClear = false }) { Text("取消") }
            }
        )
    }
}


/**
 * Experiment cards display images at a small fixed height. Avoid decoding
 * full-resolution camera JPEGs into two large bitmaps when the page opens.
 */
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
