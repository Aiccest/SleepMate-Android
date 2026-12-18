package com.sleepmate.app

import android.content.Context
import androidx.camera.core.CameraSelector
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.LifecycleOwner
import java.util.Locale
import kotlin.math.min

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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import java.util.Locale
import kotlin.math.min

/**
 * Shows the formal service camera mirror, with an explicitly separate manual
 * preview available only while formal protection is stopped. Manual preview
 * never creates a detector or contributes recognition/decision evidence.
 */
@Composable
internal fun RecognitionExperimentScreen(
    protectionRunning: Boolean,
    cameraGranted: Boolean,
    onRequestCamera: () -> Unit,
    onBack: () -> Unit
) {
    val mirror by FormalCameraMirror.snapshot.collectAsState()
    DisposableEffect(Unit) {
        val subscription = FormalCameraMirror.subscribe()
        onDispose { subscription.close() }
    }
    var manualPreviewRequested by remember { mutableStateOf(false) }
    var manualPreviewStatus by remember { mutableStateOf("手动预览未启动") }
    LaunchedEffect(protectionRunning, mirror.active) {
        if (protectionRunning || mirror.active) manualPreviewRequested = false
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text("正式识别监视", style = MaterialTheme.typography.titleLarge)
            Spacer(Modifier.weight(1f))
            TextButton(onClick = onBack) { Text("返回") }
        }

        if (cameraGranted && !mirror.active) {
            Card(Modifier.fillMaxWidth()) {
                Column(
                    Modifier.padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text("手动预览", style = MaterialTheme.typography.titleMedium)
                            Text(
                                "只显示实时画面，不运行 ML Kit，也不产生正式识别结果。",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        Button(
                            enabled = !protectionRunning,
                            onClick = { manualPreviewRequested = !manualPreviewRequested }
                        ) {
                            Text(if (manualPreviewRequested) "停止预览" else "开始预览")
                        }
                    }
                    if (protectionRunning) {
                        Text(
                            "正式保护运行中；手动预览已禁用，等待正式监测自己的摄像头窗口。",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    } else if (manualPreviewRequested) {
                        ManualCameraPreview(
                            modifier = Modifier.fillMaxWidth().height(280.dp),
                            onStatus = { manualPreviewStatus = it },
                            onStopped = { manualPreviewRequested = false }
                        )
                        Text(
                            manualPreviewStatus,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    } else {
                        Text(
                            manualPreviewStatus,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }
            }
        }

        Card(Modifier.fillMaxWidth()) {
            Column(
                Modifier.padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                when {
                    !cameraGranted -> {
                        Text("需要摄像头权限才能显示正式监测画面。")
                        Button(onClick = onRequestCamera) { Text("授权摄像头") }
                    }
                    else -> {
                        Text(
                            when {
                                mirror.active -> "正式监测摄像头画面（同一帧映像）"
                                protectionRunning -> "正式保护正在运行；等待正式摄像头窗口"
                                else -> "正式摄像头当前未启动"
                            },
                            style = MaterialTheme.typography.labelMedium
                        )

                        Box(
                            Modifier
                                .fillMaxWidth()
                                .height(280.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            val bitmap = mirror.bitmap
                            if (bitmap != null) {
                                Image(
                                    bitmap = bitmap.asImageBitmap(),
                                    contentDescription = "正式监测摄像头画面",
                                    modifier = Modifier.fillMaxSize(),
                                    contentScale = ContentScale.Fit
                                )
                            } else {
                                Text(
                                    mirror.status,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }

                            val displayResult = mirror.displayResult
                            val overlay = displayResult
                                ?.takeIf { it.timestampNs == mirror.bitmapTimestampNs }
                                ?.overlay
                            if (bitmap != null && displayResult != null && overlay != null &&
                                displayResult.frameWidth > 0 && displayResult.frameHeight > 0
                            ) {
                                Canvas(Modifier.fillMaxSize()) {
                                    val scale = min(
                                        size.width / displayResult.frameWidth.toFloat(),
                                        size.height / displayResult.frameHeight.toFloat()
                                    )
                                    val offsetX = (size.width - displayResult.frameWidth * scale) / 2f
                                    val offsetY = (size.height - displayResult.frameHeight * scale) / 2f
                                    val left = offsetX + overlay.left * scale
                                    val top = offsetY + overlay.top * scale
                                    val right = offsetX + overlay.right * scale
                                    val bottom = offsetY + overlay.bottom * scale
                                    drawRect(
                                        color = Color.Yellow,
                                        topLeft = Offset(left, top),
                                        size = Size(right - left, bottom - top),
                                        style = Stroke(width = 1.5.dp.toPx())
                                    )
                                    listOfNotNull(overlay.leftEye, overlay.rightEye).forEach { eye ->
                                        drawCircle(
                                            color = Color.Yellow,
                                            radius = 3.5.dp.toPx(),
                                            center = Offset(
                                                offsetX + eye.first * scale,
                                                offsetY + eye.second * scale
                                            )
                                        )
                                    }
                                }
                            }
                        }

                        Text(
                            "黄色细框：正式检测选中的目标人脸；黄色点：同一检测结果中的眼睛位置",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Text(
                            mirror.status,
                            style = MaterialTheme.typography.bodySmall
                        )

                        // Parameters are shown only beside a decoded bitmap and must
                        // belong to that exact frame; never fall back to another result.
                        val result = mirror.displayResult?.takeIf {
                            mirror.bitmap != null && it.timestampNs == mirror.bitmapTimestampNs
                        }
                        if (result != null) {
                            val left = result.leftEyeProbability
                                ?.takeIf { it.isFinite() }
                                ?.let { String.format(Locale.US, "%.2f", it) } ?: "--"
                            val right = result.rightEyeProbability
                                ?.takeIf { it.isFinite() }
                                ?.let { String.format(Locale.US, "%.2f", it) } ?: "--"
                            Text(
                                "人脸：${result.faceCount}    合格：${result.acceptedFaceCount}    目标：${result.targetIndex?.let { "F${it + 1}" } ?: "--"}"
                            )
                            Text("左眼概率：$left    右眼概率：$right    状态：${result.frameState}")
                            Text(
                                "相机方向：${result.cameraRotationDegrees}°    方向恢复：${result.recoveryRotationDegrees}°    探测：${result.recoveryAttempts}"
                            )
                            Text("检测耗时：${String.format(Locale.US, "%.1f", result.elapsedMs)} ms")
                            result.unknownCause?.let { Text("未知原因：$it") }
                        }
                        Text(
                            "曝光：${mirror.exposureDiagnostic}",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 3
                        )
                        if (result == null) {
                            Text(
                                if (mirror.bitmap != null) {
                                    "等待当前画面的同帧 ML Kit 结果；不会显示其他帧参数。"
                                } else {
                                    "等待正式摄像头画面及其同帧 ML Kit 结果；本页不会启动第二个检测器。"
                                },
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ManualCameraPreview(
    modifier: Modifier = Modifier,
    onStatus: (String) -> Unit,
    onStopped: () -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = context as? LifecycleOwner
    val previewView = remember(context) {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }

    DisposableEffect(previewView, lifecycleOwner) {
        val lease = CameraSessionGate.tryAcquireManual()
        if (lease == null) {
            onStatus("摄像头当前正由正式监测占用；不能同时启动手动预览。")
            onDispose { }
        } else if (lifecycleOwner == null) {
            lease.close()
            onStatus("当前页面没有可用的 Android 生命周期，无法启动预览。")
            onDispose { }
        } else {
            var active = true
            var released = false
            var boundProvider: ProcessCameraProvider? = null
            var boundPreview: Preview? = null
            fun releaseCamera() {
                if (released) return
                released = true
                active = false
                try {
                    val provider = boundProvider
                    val preview = boundPreview
                    if (provider != null && preview != null) provider.unbind(preview)
                } catch (_: Exception) {
                    // The preview is optional; releasing the process-wide gate is
                    // still required so formal protection can acquire the camera.
                } finally {
                    lease.close()
                }
            }
            val lifecycleObserver = LifecycleEventObserver { _, event ->
                if (event == Lifecycle.Event.ON_STOP) {
                    releaseCamera()
                    onStatus("应用进入后台，手动预览已自动停止。")
                    onStopped()
                }
            }
            lifecycleOwner.lifecycle.addObserver(lifecycleObserver)
            onStatus("正在申请前置摄像头…")
            try {
                val providerFuture = ProcessCameraProvider.getInstance(context)
                providerFuture.addListener({
                    if (!active) return@addListener
                    try {
                        val provider = providerFuture.get()
                        val preview = Preview.Builder().build().also {
                            it.setSurfaceProvider(previewView.surfaceProvider)
                        }
                        boundProvider = provider
                        boundPreview = preview
                        provider.bindToLifecycle(
                            lifecycleOwner,
                            CameraSelector.DEFAULT_FRONT_CAMERA,
                            preview
                        )
                        onStatus("手动预览中；此画面不参与正式识别或锁屏判断。")
                    } catch (error: Exception) {
                        onStatus("手动预览启动失败：${error.javaClass.simpleName}")
                        releaseCamera()
                    }
                }, ContextCompat.getMainExecutor(context))
            } catch (error: Exception) {
                onStatus("手动预览初始化失败：${error.javaClass.simpleName}")
                releaseCamera()
            }

            onDispose {
                lifecycleOwner.lifecycle.removeObserver(lifecycleObserver)
                releaseCamera()
            }
        }
    }

    AndroidView(
        factory = { previewView },
        modifier = modifier
    )
}
