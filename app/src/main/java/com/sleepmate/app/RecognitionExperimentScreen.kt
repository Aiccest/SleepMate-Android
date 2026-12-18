package com.sleepmate.app

import android.content.Intent
import android.graphics.RectF
import androidx.activity.ComponentActivity
import androidx.camera.view.PreviewView
import androidx.camera.view.transform.CoordinateTransform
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
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver

private data class LiveFaceOverlay(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val leftEye: Pair<Float, Float>?,
    val rightEye: Pair<Float, Float>?,
)

@androidx.annotation.OptIn(markerClass = [androidx.camera.view.TransformExperimental::class])
@Composable
internal fun RecognitionExperimentScreen(
    activity: ComponentActivity,
    protectionRunning: Boolean,
    protectionEnabled: Boolean,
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
    val frame by RecognitionExperimentBridge.frame.collectAsState()
    val serviceStatus by RecognitionExperimentBridge.status.collectAsState()
    val overlays = remember(frame, previewView) {
        val current = frame
        val sourceTransform = current?.sourceTransform
        val targetTransform = previewView.outputTransform
        val targetFace = current?.targetFace
        if (sourceTransform == null || targetTransform == null || targetFace == null) {
            emptyList()
        } else {
            try {
                val transform = CoordinateTransform(sourceTransform, targetTransform)
                val rect = RectF(
                    targetFace.left,
                    targetFace.top,
                    targetFace.right,
                    targetFace.bottom
                )
                transform.mapRect(rect)
                fun mapEye(index: Int): Pair<Float, Float>? {
                    val point = targetFace.keypoints.getOrNull(index) ?: return null
                    if (!point.x.isFinite() || !point.y.isFinite()) return null
                    val xy = floatArrayOf(point.x, point.y)
                    transform.mapPoints(xy)
                    return xy[0] to xy[1]
                }
                listOf(
                    LiveFaceOverlay(
                        left = rect.left,
                        top = rect.top,
                        right = rect.right,
                        bottom = rect.bottom,
                        leftEye = mapEye(0),
                        rightEye = mapEye(1)
                    )
                )
            } catch (_: Exception) {
                emptyList()
            }
        }
    }

    DisposableEffect(previewView) {
        val layoutListener = android.view.View.OnLayoutChangeListener {
                _, left, top, right, bottom, oldLeft, oldTop, oldRight, oldBottom ->
            if (left != oldLeft || top != oldTop || right != oldRight || bottom != oldBottom) {
                RecognitionExperimentBridge.clearFrame()
            }
        }
        previewView.addOnLayoutChangeListener(layoutListener)
        onDispose { previewView.removeOnLayoutChangeListener(layoutListener) }
    }

    DisposableEffect(activity, cameraGranted, protectionRunning, protectionEnabled, previewView) {
        val shouldRequestCamera = cameraGranted && !protectionRunning && !protectionEnabled
        var requestActive = false
        fun startExperimentRequest() {
            if (!shouldRequestCamera || requestActive) return
            requestActive = true
            RecognitionExperimentBridge.clearFrame()
            RecognitionExperimentBridge.attachSurfaceProvider(previewView.surfaceProvider)
            val request = Intent(activity, ProtectionService::class.java).apply {
                action = ProtectionService.ACTION_EXPERIMENT_START
            }
            try {
                ContextCompat.startForegroundService(activity, request)
            } catch (error: Exception) {
                requestActive = false
                RecognitionExperimentBridge.attachSurfaceProvider(null)
                RecognitionExperimentBridge.publishStatus(
                    "实验摄像头服务启动失败：${error.javaClass.simpleName}：${error.message ?: "未知错误"}"
                )
            }
        }
        fun stopExperimentRequest() {
            if (!shouldRequestCamera || !requestActive) return
            requestActive = false
            RecognitionExperimentBridge.attachSurfaceProvider(null)
            RecognitionExperimentBridge.clearFrame()
            val stop = Intent(activity, ProtectionService::class.java).apply {
                action = ProtectionService.ACTION_EXPERIMENT_STOP
            }
            try {
                ContextCompat.startForegroundService(activity, stop)
            } catch (_: Exception) {
                // If Android rejects the stop command while the Activity is leaving
                // the foreground, stopping this experiment-only service is still
                // safe. Never stop a service that owns or is recovering protection.
                if (!ProtectionService.running.value && !ProtectionService.isProtectionDesired(activity)) {
                    activity.stopService(stop)
                }
            }
        }
        val lifecycleObserver = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> startExperimentRequest()
                Lifecycle.Event.ON_PAUSE -> stopExperimentRequest()
                else -> Unit
            }
        }
        activity.lifecycle.addObserver(lifecycleObserver)
        onDispose {
            activity.lifecycle.removeObserver(lifecycleObserver)
            stopExperimentRequest()
        }
    }

    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text("正式识别监视", style = MaterialTheme.typography.titleLarge)
            Spacer(Modifier.weight(1f))
            TextButton(onClick = onBack) { Text("返回") }
        }

        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                when {
                    protectionRunning -> Text(
                        "正式保护正在运行。请先在首页主动停止保护，再打开识别监视；本页不会替你停止正式保护。",
                        color = MaterialTheme.colorScheme.error
                    )
                    protectionEnabled -> Text(
                        "正式保护已启用。请先在首页主动停止保护，再打开识别监视；本页不会替你停止正式保护。",
                        color = MaterialTheme.colorScheme.error
                    )
                    !cameraGranted -> {
                        Text("需要摄像头权限才能运行实时识别。")
                        Button(onClick = onRequestCamera) { Text("授权摄像头") }
                    }
                    else -> {
                        Text("正式检测画面（同一摄像头会话）", style = MaterialTheme.typography.labelMedium)
                        Box(Modifier.fillMaxWidth().height(280.dp)) {
                            AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())
                            LiveFaceOverlayCanvas(faces = overlays, modifier = Modifier.fillMaxSize())
                        }
                        Text(
                            "黄色细框：当前目标 · 黄色点：双眼位置",
                            modifier = Modifier.fillMaxWidth(),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Text(
                            frame?.diagnostic ?: serviceStatus,
                            modifier = Modifier.fillMaxWidth(),
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace
                        )
                        Text(
                            "曝光：${frame?.exposureDiagnostic ?: "等待曝光反馈"}",
                            modifier = Modifier.fillMaxWidth(),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 3
                        )
                        Text(
                            serviceStatus,
                            modifier = Modifier.fillMaxWidth(),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun LiveFaceOverlayCanvas(faces: List<LiveFaceOverlay>, modifier: Modifier = Modifier) {
    Canvas(modifier) {
        if (size.width <= 0f || size.height <= 0f) return@Canvas
        val target = faces.firstOrNull() ?: return@Canvas
        val canvas = drawContext.canvas.nativeCanvas
        val save = canvas.save()
        val facePaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            color = android.graphics.Color.YELLOW
            style = android.graphics.Paint.Style.STROKE
            strokeWidth = 1.5f
        }
        val eyePaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            color = android.graphics.Color.YELLOW
            style = android.graphics.Paint.Style.FILL
        }
        canvas.drawRect(target.left, target.top, target.right, target.bottom, facePaint)
        listOfNotNull(target.leftEye, target.rightEye).forEach { eye ->
            if (eye.first.isFinite() && eye.second.isFinite()) {
                canvas.drawCircle(eye.first, eye.second, 3.5f, eyePaint)
            }
        }
        canvas.restoreToCount(save)
    }
}
