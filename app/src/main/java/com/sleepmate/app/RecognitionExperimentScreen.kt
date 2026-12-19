package com.sleepmate.app

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.activity.ComponentActivity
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
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.unit.dp
import androidx.compose.ui.layout.ContentScale
import java.util.Locale
import kotlin.math.min

/**
 * When formal protection is stopped, the bound service owns the experiment CameraX
 * session and ML Kit detector. While formal protection runs, this screen only shows
 * an availability notice and does not attach an observer or start a camera.
 */
@Composable
internal fun RecognitionExperimentScreen(
    activity: ComponentActivity,
    cameraGranted: Boolean,
    onRequestCamera: () -> Unit,
    onBack: () -> Unit
) {
    val formalProtectionRunning by ProtectionService.running.collectAsState()
    val formalProtectionEnabled = formalProtectionRunning || ProtectionService.isProtectionDesired(activity)
    var service by remember { mutableStateOf<ProtectionService?>(null) }
    var connectionStatus by remember { mutableStateOf("等待服务连接") }
    var cameraStatus by remember { mutableStateOf("等待摄像头启动") }
    var recognition by remember {
        mutableStateOf<ProtectionService.ExperimentRecognitionSnapshot?>(null)
    }

    DisposableEffect(activity, cameraGranted, formalProtectionEnabled) {
        if (formalProtectionEnabled) {
            service = null
            recognition = null
            connectionStatus = "正式保护已开启，实验页暂不可用。"
            onDispose { }
        } else if (!cameraGranted) {
            service = null
            connectionStatus = "需要摄像头权限"
            onDispose { }
        } else {
            var bound = false
            var disposed = false
            var connectedBinder: ProtectionService.ExperimentBinder? = null
            lateinit var stopExperimentPageSession: () -> Unit
            lateinit var startExperimentPageSession: () -> Unit

            val connection = object : ServiceConnection {
                override fun onServiceConnected(name: ComponentName?, binder: android.os.IBinder?) {
                    if (disposed || !bound) return
                    val experimentBinder = binder as? ProtectionService.ExperimentBinder
                    if (experimentBinder == null) {
                        stopExperimentPageSession()
                        connectionStatus = "服务接口不可用"
                        return
                    }
                    connectedBinder = experimentBinder
                    experimentBinder.attachObserver(activity)
                    service = experimentBinder.service()
                    connectionStatus = "实验服务已连接"
                    cameraStatus = experimentBinder.service().experimentCameraStatus.value
                }

                override fun onServiceDisconnected(name: ComponentName?) {
                    connectedBinder?.detachObserver()
                    connectedBinder = null
                    service = null
                    recognition = null
                    connectionStatus = "服务连接中断，等待恢复"
                    cameraStatus = "摄像头已暂停"
                }

                override fun onBindingDied(name: ComponentName?) {
                    stopExperimentPageSession()
                    connectionStatus = "服务绑定已失效，正在重新连接…"
                    // Android requires a fresh bind after onBindingDied.
                    startExperimentPageSession()
                }

                override fun onNullBinding(name: ComponentName?) {
                    stopExperimentPageSession()
                    connectionStatus = "服务未提供绑定接口"
                }
            }

            stopExperimentPageSession = {
                connectedBinder?.detachObserver()
                connectedBinder = null
                cameraStatus = "未连接"
                service = null
                recognition = null
                if (bound) {
                    try { activity.unbindService(connection) } catch (_: IllegalArgumentException) { }
                    bound = false
                }
            }

            startExperimentPageSession = start@{
                if (disposed || bound ||
                    !activity.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
                ) return@start
                try {
                    bound = activity.bindService(
                        Intent(activity, ProtectionService::class.java),
                        connection,
                        Context.BIND_AUTO_CREATE
                    )
                    if (bound) {
                        connectionStatus = "正在连接摄像头识别服务…"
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

    LaunchedEffect(service) {
        service?.experimentCameraStatus?.collect { cameraStatus = it }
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
                if (formalProtectionEnabled) {
                    Text(
                        "正式保护已开启，实验页暂不可用。",
                        style = MaterialTheme.typography.bodyMedium
                    )
                } else if (!cameraGranted) {
                    Text("需要摄像头权限", style = MaterialTheme.typography.titleMedium)
                    Text("授权后，实验页会独立启动摄像头识别；不执行正式保护决策，也不改变正式保护通知。")
                    Button(onClick = onRequestCamera) { Text("授权摄像头") }
                } else {
                    Text(
                        "实验页独立运行摄像头识别，不累计正式睡眠证据，也不会触发锁屏或返回主页。",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Box(
                        Modifier
                            .fillMaxWidth()
                            .height(300.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        if (snapshot?.frameBitmap != null) {
                            Image(
                                bitmap = snapshot.frameBitmap.asImageBitmap(),
                                contentDescription = "当前识别帧",
                                modifier = Modifier.fillMaxSize(),
                                contentScale = ContentScale.Fit
                            )
                        }
                        if (snapshot != null && snapshot.frameWidth > 0 && snapshot.frameHeight > 0) {
                            Canvas(Modifier.fillMaxSize()) {
                                val scale = min(
                                    size.width / snapshot.frameWidth.toFloat(),
                                    size.height / snapshot.frameHeight.toFloat()
                                )
                                val offsetX = (size.width - snapshot.frameWidth * scale) / 2f
                                val offsetY = (size.height - snapshot.frameHeight * scale) / 2f
                                snapshot.faces.forEachIndexed { index, face ->
                                    val isTarget = index == snapshot.targetIndex
                                    val left = offsetX + face.left * scale
                                    val top = offsetY + face.top * scale
                                    val right = offsetX + face.right * scale
                                    val bottom = offsetY + face.bottom * scale
                                    // Show every detected face; the selected sleep-evidence
                                    // target remains visually distinct without hiding others.
                                    val markerColor = if (isTarget) Color.Yellow else Color.LightGray
                                    drawRect(
                                        color = markerColor,
                                        topLeft = Offset(left, top),
                                        size = Size(right - left, bottom - top),
                                        style = Stroke(width = if (isTarget) 0.65f else 0.5f)
                                    )
                                    listOfNotNull(
                                        face.leftEyeX?.let { x -> face.leftEyeY?.let { y -> x to y } },
                                        face.rightEyeX?.let { x -> face.rightEyeY?.let { y -> x to y } }
                                    ).forEach { eye ->
                                        drawCircle(
                                            color = markerColor,
                                            radius = if (isTarget) 1.2f else 0.9f,
                                            center = Offset(
                                                offsetX + eye.first * scale,
                                                offsetY + eye.second * scale
                                            )
                                        )
                                    }
                                }
                            }
                        }
                    }
                    Text(
                        "$connectionStatus · $cameraStatus",
                        modifier = Modifier.height(24.dp),
                        maxLines = 1,
                        softWrap = false,
                        overflow = TextOverflow.Ellipsis,
                        style = MaterialTheme.typography.bodySmall
                    )
                    Text(
                        if (snapshot == null) {
                            "人脸：--    目标：--    状态：等待摄像头分析帧"
                        } else {
                            "人脸：${snapshot.faces.size}    目标：${snapshot.targetIndex?.let { "F${it + 1}" } ?: "--"}    状态：${snapshot.frameState}"
                        },
                        modifier = Modifier.height(24.dp),
                        maxLines = 1,
                        softWrap = false,
                        overflow = TextOverflow.Ellipsis,
                        style = MaterialTheme.typography.bodyMedium
                    )
                    val left = snapshot?.leftEyeProbability
                        ?.takeIf { it.isFinite() }
                        ?.let { String.format(Locale.US, "%.2f", it) } ?: "--"
                    val right = snapshot?.rightEyeProbability
                        ?.takeIf { it.isFinite() }
                        ?.let { String.format(Locale.US, "%.2f", it) } ?: "--"
                    Text(
                        "左眼概率：$left    右眼概率：$right",
                        modifier = Modifier.height(24.dp),
                        maxLines = 1,
                        softWrap = false,
                        overflow = TextOverflow.Ellipsis
                    )
                    Text(
                        "方向恢复：${snapshot?.recoveryRotationDegrees ?: "--"}°    探测：${snapshot?.recoveryAttempts ?: "--"}    " +
                            "耗时：${snapshot?.let { String.format(Locale.US, "%.1f", it.elapsedNanos / 1_000_000.0) } ?: "--"} ms",
                        modifier = Modifier.height(24.dp),
                        maxLines = 1,
                        softWrap = false,
                        overflow = TextOverflow.Ellipsis
                    )
                    Text(
                        "未知原因：${snapshot?.unknownCause ?: "--"}",
                        modifier = Modifier.height(24.dp),
                        maxLines = 1,
                        softWrap = false,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
        }

    }
}
