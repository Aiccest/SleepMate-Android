package com.sleepmate.app

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.graphics.RectF
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.camera.view.PreviewView
import androidx.camera.view.transform.CoordinateTransform
import androidx.activity.ComponentActivity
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
import androidx.compose.foundation.layout.width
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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import java.util.Locale
import java.util.UUID
import kotlin.math.min

/**
 * The service owns the only CameraX session and ML Kit detector.
 * This screen only attaches a Preview surface and observes the service's
 * recognition snapshots; it never creates an analyzer or detector.
 */
@androidx.annotation.OptIn(markerClass = [androidx.camera.view.TransformExperimental::class])
@Composable
internal fun RecognitionExperimentScreen(
    activity: ComponentActivity,
    protectionRunning: Boolean,
    cameraGranted: Boolean,
    onRequestCamera: () -> Unit,
    onBack: () -> Unit
) {
    val previewView = remember(activity) {
        PreviewView(activity).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }
    val holderToken = remember(activity) { "experiment-ui-${UUID.randomUUID()}" }
    var service by remember { mutableStateOf<ProtectionService?>(null) }
    var connectionStatus by remember { mutableStateOf("等待服务连接") }
    var recognition by remember {
        mutableStateOf<ProtectionService.ExperimentRecognitionSnapshot?>(null)
    }

    DisposableEffect(activity, cameraGranted, holderToken) {
        if (!cameraGranted) {
            service = null
            connectionStatus = "需要摄像头权限"
            onDispose { }
        } else {
            var acquired = false
            var bound = false
            var disposed = false
            var connectedBinder: ProtectionService.ExperimentBinder? = null
            lateinit var stopExperimentPageSession: () -> Unit
            lateinit var startExperimentPageSession: () -> Unit

            val connection = object : ServiceConnection {
                override fun onServiceConnected(name: ComponentName?, binder: android.os.IBinder?) {
                    if (disposed || !acquired || !bound) return
                    val experimentBinder = binder as? ProtectionService.ExperimentBinder
                    if (experimentBinder == null) {
                        stopExperimentPageSession()
                        connectionStatus = "服务接口不可用"
                        return
                    }
                    connectedBinder = experimentBinder
                    experimentBinder.attachPreview(previewView.surfaceProvider)
                    service = experimentBinder.service()
                    connectionStatus = if (protectionRunning) {
                        "已连接正式保护服务；共享识别结果，预览随正式摄像头窗口接入"
                    } else {
                        "实验摄像头已连接；使用正式识别管线"
                    }
                }

                override fun onServiceDisconnected(name: ComponentName?) {
                    connectedBinder?.attachPreview(null)
                    connectedBinder = null
                    service = null
                    recognition = null
                    connectionStatus = "服务连接中断，等待恢复"
                }

                override fun onBindingDied(name: ComponentName?) {
                    stopExperimentPageSession()
                    connectionStatus = "服务绑定已失效，正在重新连接…"
                    // Android requires a fresh bind after onBindingDied. Reacquire
                    // the holder as well so a dying service cannot leave a stale
                    // experiment request behind.
                    startExperimentPageSession()
                }

                override fun onNullBinding(name: ComponentName?) {
                    stopExperimentPageSession()
                    connectionStatus = "服务未提供绑定接口"
                }
            }

            stopExperimentPageSession = {
                connectedBinder?.attachPreview(null)
                connectedBinder = null
                service = null
                recognition = null
                if (bound) {
                    try { activity.unbindService(connection) } catch (_: IllegalArgumentException) { }
                    bound = false
                }
                if (acquired) {
                    try { ProtectionService.releaseExperiment(activity, holderToken) } catch (_: Exception) { }
                    acquired = false
                }
            }

            startExperimentPageSession = start@{
                if (disposed || acquired ||
                    !activity.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
                ) return@start
                try {
                    ProtectionService.acquireExperiment(activity, holderToken)
                    acquired = true
                    bound = activity.bindService(
                        Intent(activity, ProtectionService::class.java),
                        connection,
                        Context.BIND_AUTO_CREATE
                    )
                    if (bound) {
                        connectionStatus = "正在连接唯一摄像头服务…"
                    } else {
                        connectionStatus = "无法绑定摄像头服务"
                        stopExperimentPageSession()
                    }
                } catch (error: Exception) {
                    connectionStatus = "启动实验失败：${error.javaClass.simpleName}"
                    stopExperimentPageSession()
                }
            }



            val lifecycleObserver = LifecycleEventObserver { _, event ->
                when (event) {
                    Lifecycle.Event.ON_START -> startExperimentPageSession()
                    Lifecycle.Event.ON_STOP -> stopExperimentPageSession()
                    else -> Unit
                }
            }
            activity.lifecycle.addObserver(lifecycleObserver)
            startExperimentPageSession()

            onDispose {
                disposed = true
                activity.lifecycle.removeObserver(lifecycleObserver)
                stopExperimentPageSession()
            }
        }
    }

    LaunchedEffect(service) {
        recognition = null
        service?.experimentRecognition?.collect { recognition = it }
    }

    val snapshot = recognition
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
            Text("识别实验", style = MaterialTheme.typography.titleLarge)
            Spacer(Modifier.width(8.dp))
            TextButton(onClick = onBack) { Text("返回") }
        }

        Card(Modifier.fillMaxWidth()) {
            Column(
                Modifier.padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    when {
                        !cameraGranted -> "需要摄像头权限"
                        protectionRunning -> "正式保护运行中：实验页只映射正式摄像头会话"
                        else -> "正式保护未启用：实验页独立请求服务摄像头"
                    },
                    style = MaterialTheme.typography.titleMedium
                )
                if (!cameraGranted) {
                    Text("授权后，实验页会直接启动服务端识别流程。")
                    Button(onClick = onRequestCamera) { Text("授权摄像头") }
                } else {
                    Box(
                        Modifier
                            .fillMaxWidth()
                            .height(300.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        AndroidView(
                            factory = { previewView },
                            modifier = Modifier.fillMaxSize()
                        )
                        if (snapshot != null && snapshot.frameWidth > 0 && snapshot.frameHeight > 0) {
                            Canvas(Modifier.fillMaxSize()) {
                                val coordinateTransform = snapshot.sourceTransform?.let { source ->
                                    previewView.outputTransform?.let { output ->
                                        CoordinateTransform(source, output)
                                    }
                                }
                                snapshot.targetIndex
                                    ?.let { snapshot.faces.getOrNull(it) }
                                    ?.let { face ->
                                        if (coordinateTransform != null) {
                                            val faceRect = RectF(face.left, face.top, face.right, face.bottom)
                                            coordinateTransform.mapRect(faceRect)
                                            drawRect(
                                                color = Color.Yellow,
                                                topLeft = Offset(faceRect.left, faceRect.top),
                                                size = Size(faceRect.width(), faceRect.height()),
                                                style = Stroke(width = 1.5.dp.toPx())
                                            )
                                            listOfNotNull(
                                                face.leftEyeX?.let { x -> face.leftEyeY?.let { y -> x to y } },
                                                face.rightEyeX?.let { x -> face.rightEyeY?.let { y -> x to y } }
                                            ).forEach { eye ->
                                                val point = floatArrayOf(eye.first, eye.second)
                                                coordinateTransform.mapPoints(point)
                                                drawCircle(
                                                    color = Color.Yellow,
                                                    radius = 3.dp.toPx(),
                                                    center = Offset(point[0], point[1])
                                                )
                                            }
                                        } else {
                                            val scale = min(
                                                size.width / snapshot.frameWidth.toFloat(),
                                                size.height / snapshot.frameHeight.toFloat()
                                            )
                                            val offsetX = (size.width - snapshot.frameWidth * scale) / 2f
                                            val offsetY = (size.height - snapshot.frameHeight * scale) / 2f
                                            val left = offsetX + face.left * scale
                                            val top = offsetY + face.top * scale
                                            val right = offsetX + face.right * scale
                                            val bottom = offsetY + face.bottom * scale
                                            drawRect(
                                                color = Color.Yellow,
                                                topLeft = Offset(left, top),
                                                size = Size(right - left, bottom - top),
                                                style = Stroke(width = 1.5.dp.toPx())
                                            )
                                            listOfNotNull(
                                                face.leftEyeX?.let { x -> face.leftEyeY?.let { y -> x to y } },
                                                face.rightEyeX?.let { x -> face.rightEyeY?.let { y -> x to y } }
                                            ).forEach { eye ->
                                                drawCircle(
                                                    color = Color.Yellow,
                                                    radius = 3.dp.toPx(),
                                                    center = Offset(offsetX + eye.first * scale, offsetY + eye.second * scale)
                                                )
                                            }
                                        }
                                    }
                            }
                        }
                    }
                    Text(connectionStatus, style = MaterialTheme.typography.bodySmall)
                    Text(
                        if (snapshot == null) {
                            if (protectionRunning) "等待正式监测的下一帧；不会另开摄像头或检测器。"
                            else "等待服务摄像头首帧及 ML Kit 识别结果…"
                        } else {
                            "人脸：${snapshot.faces.size}    目标：${snapshot.targetIndex?.let { "F${it + 1}" } ?: "--"}    状态：${snapshot.frameState}"
                        },
                        style = MaterialTheme.typography.bodyMedium
                    )
                    if (snapshot != null) {
                        val left = snapshot.leftEyeProbability
                            ?.takeIf { it.isFinite() }
                            ?.let { String.format(Locale.US, "%.2f", it) } ?: "--"
                        val right = snapshot.rightEyeProbability
                            ?.takeIf { it.isFinite() }
                            ?.let { String.format(Locale.US, "%.2f", it) } ?: "--"
                        Text("左眼概率：$left    右眼概率：$right")
                        Text(
                            "方向恢复：${snapshot.recoveryRotationDegrees}°    探测：${snapshot.recoveryAttempts}    " +
                                "耗时：${String.format(Locale.US, "%.1f", snapshot.elapsedNanos / 1_000_000.0)} ms"
                        )
                        snapshot.unknownCause?.let { Text("未知原因：$it") }
                    }
                }
            }
        }
        Text(
            "实验页与正式保护使用同一个服务摄像头、同一帧和同一次 ML Kit 推理。实验模式不累计正式睡眠证据，也不会触发锁屏或返回主页。",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
    }
}
