package com.sleepmate.app

import android.graphics.BitmapFactory
import android.view.Surface
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.activity.ComponentActivity
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
internal fun RecognitionExperimentScreen(
    activity: ComponentActivity,
    protectionRunning: Boolean,
    cameraGranted: Boolean,
    onRequestCamera: () -> Unit,
    onBack: () -> Unit
) {
    val store = remember(activity) { RecognitionExperimentStore(activity) }
    var samples by remember { mutableStateOf(store.listSamples()) }
    var selectedId by rememberSaveable { mutableStateOf<String?>(null) }
    var leftLabel by rememberSaveable { mutableStateOf(SampleEyeLabel.UNCERTAIN) }
    var rightLabel by rememberSaveable { mutableStateOf(SampleEyeLabel.UNCERTAIN) }
    var lightingCondition by rememberSaveable { mutableStateOf(SampleLightingCondition.OTHER) }
    var captureLightingCondition by rememberSaveable { mutableStateOf(SampleLightingCondition.OTHER) }
    var imageCapture by remember { mutableStateOf<ImageCapture?>(null) }
    var previewView by remember { mutableStateOf<PreviewView?>(null) }
    var cameraReady by remember { mutableStateOf(false) }
    var capturing by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("") }
    var confirmClear by remember { mutableStateOf(false) }
    var comparing by remember { mutableStateOf(false) }
    var comparisonResult by remember { mutableStateOf<RecognitionExperimentRun?>(null) }
    var testingOriginalFace by remember { mutableStateOf(false) }
    var originalFaceTestResult by remember { mutableStateOf<OriginalFaceDetectionTestResult?>(null) }
    val scope = rememberCoroutineScope()
    val selectedSample = samples.firstOrNull { it.id == selectedId } ?: samples.firstOrNull()

    LaunchedEffect(samples, selectedId) {
        val sample = samples.firstOrNull { it.id == selectedId } ?: samples.firstOrNull()
        if (sample != null) {
            selectedId = sample.id
            leftLabel = sample.leftEye
            rightLabel = sample.rightEye
            lightingCondition = sample.lightingCondition
            comparisonResult = null
            originalFaceTestResult = null
        }
    }

    DisposableEffect(activity, cameraGranted, protectionRunning, previewView) {
        var provider: ProcessCameraProvider? = null
        var boundPreview: Preview? = null
        var boundCapture: ImageCapture? = null
        var disposed = false
        imageCapture = null
        cameraReady = false

        if (cameraGranted && !protectionRunning && previewView != null) {
            val future = ProcessCameraProvider.getInstance(activity)
            future.addListener({
                if (disposed) return@addListener
                try {
                    provider = future.get()
                    val preview = Preview.Builder().build().also {
                        it.setSurfaceProvider(previewView?.surfaceProvider)
                    }
                    val capture = ImageCapture.Builder()
                        .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                        .setTargetRotation(previewView?.display?.rotation ?: Surface.ROTATION_0)
                        .build()
                    provider?.bindToLifecycle(
                        activity,
                        CameraSelector.DEFAULT_FRONT_CAMERA,
                        preview,
                        capture
                    )
                    boundPreview = preview
                    boundCapture = capture
                    imageCapture = capture
                    cameraReady = true
                    status = "前置摄像头已就绪。请保持脸部和双眼完整入镜。"
                } catch (error: Exception) {
                    status = "摄像头启动失败：${error.javaClass.simpleName}：${error.message ?: "未知错误"}"
                }
            }, ContextCompat.getMainExecutor(activity))
        }

        onDispose {
            disposed = true
            val preview = boundPreview
            val capture = boundCapture
            if (preview != null && capture != null) {
                runCatching { provider?.unbind(preview, capture) }
            }
            imageCapture = null
            cameraReady = false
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
                        AndroidView(
                            factory = { context ->
                                PreviewView(context).also {
                                    it.scaleType = PreviewView.ScaleType.FILL_CENTER
                                    it.implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                                    previewView = it
                                }
                            },
                            modifier = Modifier.fillMaxWidth().height(300.dp),
                            update = { view ->
                                if (previewView !== view) previewView = view
                            }
                        )
                        Text("拍摄环境", style = MaterialTheme.typography.labelLarge)
                        LightingConditionPicker(captureLightingCondition) { captureLightingCondition = it }
                        Text(status, style = MaterialTheme.typography.bodySmall)
                        Button(
                            onClick = {
                                val capture = imageCapture
                                if (capture == null || capturing) return@Button
                                capturing = true
                                status = "正在保存样本……"
                                val file = runCatching { store.createCaptureFile() }.getOrElse {
                                    capturing = false
                                    status = "创建样本文件失败：${it.message}"
                                    return@Button
                                }
                                val rotation = previewView?.display?.rotation ?: Surface.ROTATION_0
                                capture.targetRotation = rotation
                                val options = ImageCapture.OutputFileOptions.Builder(file).build()
                                capture.takePicture(
                                    options,
                                    ContextCompat.getMainExecutor(activity),
                                    object : ImageCapture.OnImageSavedCallback {
                                        override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                                            runCatching { store.registerCapture(file, rotationToDegrees(rotation), captureLightingCondition) }
                                                .onSuccess { sample ->
                                                    samples = store.listSamples()
                                                    selectedId = sample.id
                                                    status = "已保存样本：${sample.id}"
                                                }
                                                .onFailure {
                                                    file.delete()
                                                    status = "登记样本失败：${it.message}"
                                                }
                                            capturing = false
                                        }

                                        override fun onError(exception: ImageCaptureException) {
                                            file.delete()
                                            capturing = false
                                            status = "拍摄失败：${exception.message ?: exception.javaClass.simpleName}"
                                        }
                                    }
                                )
                            },
                            enabled = cameraReady && !capturing,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            if (capturing) CircularProgressIndicator(Modifier.size(18.dp))
                            else Text("拍摄并保存样本")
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
                    val bitmap = remember(selectedSample.id) {
                        BitmapFactory.decodeFile(selectedSample.imageFile.absolutePath)
                    }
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
                            runCatching {
                                store.saveLabels(selectedSample.id, leftLabel, rightLabel, lightingCondition)
                                samples = store.listSamples()
                                status = "人工标注已保存在本机。"
                            }.onFailure { status = "保存标注失败：${it.message}" }
                        },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("保存人工标注") }
                    Text("样本：${selectedSample.id}", style = MaterialTheme.typography.labelSmall)
                    Button(
                        onClick = {
                            if (testingOriginalFace) return@Button
                            testingOriginalFace = true
                            originalFaceTestResult = null
                            status = "正在检测原始照片中的人脸……"
                            scope.launch {
                                val result = runCatching {
                                    withContext(Dispatchers.Default) {
                                        RecognitionExperimentRunner.runOriginalFaceDetection(selectedSample)
                                    }
                                }
                                result.onSuccess {
                                    originalFaceTestResult = it
                                    status = if (it.errorMessage == null) {
                                        "原图人脸检测测试完成。"
                                    } else {
                                        "原图人脸检测失败：${it.errorMessage}"
                                    }
                                }.onFailure {
                                    status = "原图人脸检测测试失败：${it.message ?: it.javaClass.simpleName}"
                                }
                                testingOriginalFace = false
                            }
                        },
                        enabled = !testingOriginalFace && !comparing,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        if (testingOriginalFace) CircularProgressIndicator(Modifier.size(18.dp))
                        else Text("仅测试原图人脸检测")
                    }
                    originalFaceTestResult?.let { result ->
                        Card(Modifier.fillMaxWidth()) {
                            Column(
                                Modifier.padding(12.dp),
                                verticalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                Text("原图人脸检测结果", style = MaterialTheme.typography.titleSmall)
                                if (result.errorMessage != null) {
                                    Text("检测异常：${result.errorMessage}")
                                } else {
                                    Text("ML Kit 检测到的人脸数：${result.detectedFaceCount}")
                                    Text("符合宽度至少占画面 5% 条件的人脸数：${result.eligibleFaceCount}")
                                    Text(
                                        when (result.eligibleFaceCount) {
                                            0 -> "结果：未检测到符合条件的人脸"
                                            1 -> "结果：成功检测到一张符合条件的人脸"
                                            else -> "结果：检测到多张符合条件的人脸，无法唯一确定目标脸"
                                        }
                                    )
                                    result.faceBox?.let { box ->
                                        Text(
                                            "人脸框（归一化）：左 ${String.format(Locale.US, "%.3f", box.left)}，上 ${String.format(Locale.US, "%.3f", box.top)}，右 ${String.format(Locale.US, "%.3f", box.right)}，下 ${String.format(Locale.US, "%.3f", box.bottom)}"
                                        )
                                    }
                                }
                                Text("原图人脸检测耗时：${result.elapsedNanos / 1_000_000} ms")
                                Text(
                                    "此项只测试原始照片的人脸检测，不进行眼睛睁闭判断，也不运行任何增强算法。",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    }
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
                                result.results.forEach { item ->
                                    Text(item.variantName, style = MaterialTheme.typography.titleSmall)
                                    Text("一致性：${item.report.result}")
                                    Text("人脸框 IoU：${item.report.faceIou?.let { String.format(Locale.US, "%.3f", it) } ?: "不可比较"}")
                                    Text("左眼：原图 ${item.report.leftEye?.originalState ?: "UNKNOWN"} → 增强图 ${item.report.leftEye?.enhancedState ?: "UNKNOWN"}；概率 ${item.report.leftEye?.originalOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无"} / ${item.report.leftEye?.enhancedOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无"}")
                                    Text("右眼：原图 ${item.report.rightEye?.originalState ?: "UNKNOWN"} → 增强图 ${item.report.rightEye?.enhancedState ?: "UNKNOWN"}；概率 ${item.report.rightEye?.originalOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无"} / ${item.report.rightEye?.enhancedOpenProbability?.let { String.format(Locale.US, "%.2f", it) } ?: "无"}")
                                    Text("人工标注准确性：左眼 原图 ${accuracyText(item.originalLeftCorrect)} / 增强图 ${accuracyText(item.enhancedLeftCorrect)}；右眼 原图 ${accuracyText(item.originalRightCorrect)} / 增强图 ${accuracyText(item.enhancedRightCorrect)}")
                                    Text("增强处理+识别耗时：${item.processingNanos / 1_000_000} ms")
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
            "当前对照仅在本机运行：同一张照片分别送入原图和两种增强图的独立 ML Kit 检测，结果按人工标注统计。它只用于实验分析，不会进入正式睡眠判断。",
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

private fun accuracyText(value: Boolean?): String = when (value) {
    true -> "正确"
    false -> "错误"
    null -> "未判定"
}

private fun rotationToDegrees(rotation: Int): Int = when (rotation) {
    Surface.ROTATION_90 -> 90
    Surface.ROTATION_180 -> 180
    Surface.ROTATION_270 -> 270
    else -> 0
}
