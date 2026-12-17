package com.sleepmate.app

import android.graphics.RectF
import android.os.Handler
import android.os.Looper
import android.app.Activity
import android.app.Application
import android.os.Bundle
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.view.PreviewView
import androidx.camera.view.transform.CoordinateTransform
import androidx.camera.view.transform.ImageProxyTransformFactory
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.TotalCaptureResult
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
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
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextOverflow
import androidx.core.content.ContextCompat
import androidx.activity.ComponentActivity
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference


private data class LiveFaceOverlay(
    val faceNumber: Int,
    val isTarget: Boolean,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val accepted: Boolean,
    val leftEye: Pair<Float, Float>?,
    val rightEye: Pair<Float, Float>?,
)

@androidx.annotation.OptIn(markerClass = [ExperimentalCamera2Interop::class, androidx.camera.view.TransformExperimental::class])
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun RecognitionExperimentScreen(
    activity: ComponentActivity,
    protectionRunning: Boolean,
    cameraGranted: Boolean,
    onRequestCamera: () -> Unit,
    onBack: () -> Unit
) {
    // Observe configuration for Compose recomposition, but do not key the camera
    // session to display rotation: the physical-orientation listener updates the
    // two CameraX use cases in place without tearing down the analyzer.
    @Suppress("UNUSED_VARIABLE")
    val currentConfiguration = LocalConfiguration.current
    val displayRotation = activity.windowManager.defaultDisplay.rotation
    val configurationOrientation = currentConfiguration.orientation
    var previewViewLayoutVersion by remember { mutableStateOf(0) }
    val previewView = remember(activity) {
        PreviewView(activity).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            addOnAttachStateChangeListener(object : android.view.View.OnAttachStateChangeListener {
                override fun onViewAttachedToWindow(view: android.view.View) {
                    previewViewLayoutVersion++
                }

                override fun onViewDetachedFromWindow(view: android.view.View) {
                    previewViewLayoutVersion++
                }
            })
        }
    }
    var previewViewSize by remember { mutableStateOf(IntSize.Zero) }
    var liveOverlays by remember { mutableStateOf(emptyList<LiveFaceOverlay>()) }
    var liveDiagnostic by remember { mutableStateOf("等待正式识别管道的首个分析帧……") }
    var exposureDiagnostic by remember { mutableStateOf("曝光反馈初始化中……") }
    var cameraReady by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("") }
    // Keep page and diagnostic viewport scroll states stable across per-frame updates.
    val experimentPageScrollState = rememberScrollState()
    val liveDiagnosticVerticalScrollState = rememberScrollState()
    val previewViewMeasured = previewViewSize.width > 0 && previewViewSize.height > 0
    DisposableEffect(activity, cameraGranted, protectionRunning, previewView, previewViewMeasured, previewViewLayoutVersion) {
        var provider: ProcessCameraProvider? = null
        var boundAnalysis: ImageAnalysis? = null
        var boundPreview: Preview? = null
        var exposureController: CameraExposureController? = null
        var orientationEventListener: android.view.OrientationEventListener? = null
        val disposed = AtomicBoolean(false)
        // The global CameraX provider future may outlive this Compose effect.
        // Store the Activity-capturing continuation behind a clearable reference
        // so disposal releases it even if provider initialization never completes.
        val providerInitCallbackRef = AtomicReference<(() -> Unit)?>(null)
        val mainHandler = Handler(Looper.getMainLooper())
        val inFlight = AtomicInteger(0)
        // Admission and disposal must share one lock: otherwise onDispose can
        // observe zero in-flight frames and close the detector just before an
        // analyzer callback registers its frame.
        val frameAdmissionLock = Any()
        // Permit at most one asynchronous ML Kit frame per experiment session.
        val detectInFlight = AtomicBoolean(false)
        val detectorClosed = AtomicBoolean(false)
        val analyzerDetached = AtomicBoolean(true)
        val activityDestroyed = AtomicBoolean(false)
        val activityDestroyCleanupScheduled = AtomicBoolean(false)
        val analysisExecutorShutdown = AtomicBoolean(false)
        var applicationLifecycleCallbacks: Application.ActivityLifecycleCallbacks? = null
        val analysisExecutor = if (cameraGranted && !protectionRunning) Executors.newSingleThreadExecutor() else null
        // A task can complete after onDispose shuts down the analyzer executor.
        // Fall back to the task-completion thread so its frame owner always runs.
        val detectionCompletionExecutor = java.util.concurrent.Executor { command ->
            try {
                analysisExecutor?.execute(command) ?: command.run()
            } catch (_: java.util.concurrent.RejectedExecutionException) {
                // Disposal may shut down the analyzer executor after ML Kit completes.
                // Only that expected handoff failure needs the completion-thread fallback.
                command.run()
            }
        }
        var detector: SharedMlKitDetectionCore? = null
        val lastPreviewUpdate = AtomicLong(0L)
        // Results admitted before a physical-orientation change must never be
        // projected with the Preview transform belonging to the newer direction.
        val previewOrientationGeneration = AtomicInteger(0)
        val requestedPreviewRotation = AtomicInteger(displayRotation)
        // Shared direction barrier; local generation also covers Preview layout changes.
        val orientationAdmission = OrientationFrameAdmission(displayRotation)
        // A PreviewView layout change alters its output transform even when the camera
        // target rotation is unchanged. Invalidate in-flight frame results at that
        // boundary so an old source transform is never mapped through a new view matrix.
        val previewLayoutChangeListener = android.view.View.OnLayoutChangeListener { _, left, top, right, bottom, oldLeft, oldTop, oldRight, oldBottom ->
            if (left != oldLeft || top != oldTop || right != oldRight || bottom != oldBottom) {
                previewOrientationGeneration.incrementAndGet()
                liveOverlays = emptyList()
            }
        }
        previewView.addOnLayoutChangeListener(previewLayoutChangeListener)
        // Mirror the formal camera-window fallback: only one enhanced frame after
        // three consecutive successful no-face results and a fresh low-light sample.
        val consecutiveNoFaceFrames = AtomicInteger(0)
        // The streak is valid only within one CameraX-normalized coordinate space.
        // Recovery angles do not change that space because their results are mapped back.
        val lastNoFaceCoordinateSpace = AtomicReference<Int?>(null)
        val lowLightEnhancementUsed = AtomicBoolean(false)
        cameraReady = false

        fun finishIfDrained() {
            val shouldClose = synchronized(frameAdmissionLock) {
                disposed.get() && inFlight.get() == 0 &&
                    detectorClosed.compareAndSet(false, true)
            }
            if (shouldClose) {
                // A failure in one owned-resource shutdown must not prevent the
                // remaining independent resources from being released.
                runCatching { detector?.close() }
            }
            // Never stop the analyzer executor while a bound ImageAnalysis may
            // still deliver frames. If both explicit detach paths fail, retain
            // it until the Activity lifecycle reaches DESTROYED.
            if (disposed.get() && inFlight.get() == 0 &&
                (analyzerDetached.get() || activityDestroyed.get()) &&
                analysisExecutorShutdown.compareAndSet(false, true)
            ) {
                runCatching { analysisExecutor?.shutdown() }
            }
        }
        fun handleActivityDestroyedAfterDispatch() {
            if (!activityDestroyCleanupScheduled.compareAndSet(false, true)) return
            // Wait until LifecycleRegistry has delivered ON_DESTROY to CameraX's
            // own observers before treating Activity destruction as an analyzer
            // detach boundary. A queued analyzer callback still needs its executor.
            val posted = runCatching {
                Handler(Looper.getMainLooper()).post {
                    activityDestroyed.set(true)
                    applicationLifecycleCallbacks?.let { callbacks ->
                        runCatching { activity.application.unregisterActivityLifecycleCallbacks(callbacks) }
                        applicationLifecycleCallbacks = null
                    }
                    if (provider != null &&
                        runCatching { provider?.unbindAll() }.isSuccess
                    ) {
                        analyzerDetached.set(true)
                    }
                    finishIfDrained()
                }
            }.getOrDefault(false)
            if (!posted) activityDestroyCleanupScheduled.set(false)
        }

        fun isFrameOrientationAdmissibleForExposure(analysis: ImageAnalysis): Boolean =
            synchronized(frameAdmissionLock) {
                // Exposure sampling follows the same orientation barrier as formal monitoring,
                // but does not claim the detector's single-flight slot. This preserves sampling
                // on frames dropped only because ML Kit is still processing the previous frame.
                !disposed.get() &&
                    analysis.targetRotation == requestedPreviewRotation.get() &&
                    orientationAdmission.isHealthy()
            }

        fun tryBeginFrame(analysis: ImageAnalysis): Int? = synchronized(frameAdmissionLock) {
            // Rotation requests and frame admission share the gate's monitor.
            // This local lock additionally couples disposal and single-flight ownership.
            val requestedRotation = requestedPreviewRotation.get()
            val admittedGeneration = if (
                !disposed.get() && analysis.targetRotation == requestedRotation
            ) orientationAdmission.tryBeginFrame(analysis.targetRotation) else null
            if (admittedGeneration == null ||
                !detectInFlight.compareAndSet(false, true)
            ) {
                null
            } else {
                inFlight.incrementAndGet()
                previewOrientationGeneration.get()
            }
        }

        if (cameraGranted && !protectionRunning && analysisExecutor != null && previewView.isAttachedToWindow && previewViewMeasured) {
            detector = try {
                SharedMlKitDetectionCore(
                    activity.applicationContext
                )
            } catch (error: Exception) {
                status = "人脸识别器初始化失败：" + error.javaClass.simpleName + "：" +
                    (error.message ?: "未知错误")
                liveDiagnostic = status
                null
            }
            val activeCore = detector
            if (activeCore != null) {
                try {
                    val future = ProcessCameraProvider.getInstance(activity)
                    providerInitCallbackRef.set {
                        if (!disposed.get()) {
                            try {
                        provider = future.get()
                        val targetRotation = displayRotation
                        // PreviewView may be measured before CameraX publishes its ViewPort.
                        // Keep camera startup alive; use a shared viewport when available.
                        // The app may remain locked to portrait while the device is
                        // physically rotated. Use the physical target rotation for the
                        // PreviewView viewport too; the default viewPort follows display
                        // rotation and can leave the preview crop/orientation stale.
                        val viewPort = previewView.getViewPort(targetRotation)
                        val preview = Preview.Builder().setTargetRotation(targetRotation).build()
                        preview.setSurfaceProvider(previewView.surfaceProvider)
                        val analysisBuilder = ImageAnalysis.Builder()
                            .setTargetRotation(targetRotation)
                            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        Camera2Interop.Extender(analysisBuilder).setSessionCaptureCallback(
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
                        val analysis = analysisBuilder.build()
                        analysis.setAnalyzer(analysisExecutor) { proxy ->
                            // Do not feed exposure control with frames from a pending or
                            // obsolete orientation epoch. Keep sampling before detector
                            // single-flight admission so ML Kit-busy frames still inform exposure,
                            // matching the formal monitor's detector_busy path.
                            if (isFrameOrientationAdmissibleForExposure(analysis)) {
                                try {
                                    exposureController?.onImageFrame(proxy)
                                } catch (error: Throwable) {
                                    if (error is Error) {
                                        // Sampling precedes ImageProxy ownership transfer.
                                        runCatching { proxy.close() }
                                        throw error
                                    }
                                    runCatching {
                                        ContextCompat.getMainExecutor(activity).execute {
                                            if (!disposed.get()) {
                                                exposureDiagnostic = "曝光反馈暂不可用：${error.javaClass.simpleName}"
                                            }
                                        }
                                    }
                                }
                            }
                            // A physical-orientation event invalidates the current
                            // coordinate space before the analyzer executor applies the new
                            // targetRotation.
                            val frameOrientationGeneration = tryBeginFrame(analysis)
                            if (frameOrientationGeneration == null) {
                                runCatching { proxy.close() }
                                return@setAnalyzer
                            }
                            val frameFinished = AtomicBoolean(false)
                            fun finishFrame() {
                                if (!frameFinished.compareAndSet(false, true)) return
                                try {
                                    // PreviewView owns display rendering; no frame bitmap is retained.
                                } finally {
                                    runCatching { proxy.close() }
                                    detectInFlight.set(false)
                                    inFlight.decrementAndGet()
                                    finishIfDrained()
                                }
                            }
                            // The core may submit ML Kit work before allocating its
                            // FormalFrameSubmission wrapper. Capture that Task immediately so
                            // an allocation failure cannot make finishFrame() close its MediaImage
                            // while ML Kit is still reading it.
                            var submittedMlKitTask: com.google.android.gms.tasks.Task<MlKitRecognizedFrame>? = null
                            try {
                                val rawWidth = proxy.width
                                val rawHeight = proxy.height
                                val rotationDegrees = proxy.imageInfo.rotationDegrees
                                // Match the formal monitor's orientation boundary before
                                // deciding whether this frame may consume the low-light fallback.
                                // Waiting for the detection callback would let the first frame
                                // in a new coordinate space inherit the previous space's no-face streak.
                                val coordinateSpace = normalizeCameraRotationDegrees(rotationDegrees)
                                val coordinateSpaceCurrent = synchronized(frameAdmissionLock) {
                                    if (disposed.get() ||
                                        frameOrientationGeneration != previewOrientationGeneration.get()
                                    ) {
                                        false
                                    } else {
                                        val previousCoordinateSpace =
                                            lastNoFaceCoordinateSpace.getAndSet(coordinateSpace)
                                        if (previousCoordinateSpace != null &&
                                            previousCoordinateSpace != coordinateSpace
                                        ) {
                                            consecutiveNoFaceFrames.set(0)
                                        }
                                        true
                                    }
                                }
                                if (!coordinateSpaceCurrent) {
                                    finishFrame()
                                    return@setAnalyzer
                                }
                                val sourceTransform = ImageProxyTransformFactory().apply {
                                    // ML Kit MediaImage coordinates are expressed in the frame
                                    // rotated by ImageProxy.rotationDegrees. Build the source
                                    // transform in that same rotated coordinate space so
                                    // CoordinateTransform maps boxes/landmarks onto PreviewView.
                                    // Keep the full buffer: ML Kit coordinates are not crop-relative.
                                    setUsingCropRect(false)
                                    setUsingRotationDegrees(true)
                                }.getOutputTransform(proxy)
                                val enableLowLightFallback =
                                    consecutiveNoFaceFrames.get() >= LOW_LIGHT_ENHANCEMENT_AFTER_NO_FACE_FRAMES &&
                                        !lowLightEnhancementUsed.get() &&
                                        exposureController?.isLowLightForRecognitionFallback == true
                                val formalSubmission = activeCore.detectFormalFrame(
                                    proxy,
                                    enableLowLightEnhancement = enableLowLightFallback
                                ) { task ->
                                    submittedMlKitTask = task
                                    // A failed YUV/NV21 preparation is not a consumed
                                    // fallback attempt. Commit only once ML Kit owns a task.
                                    if (enableLowLightFallback) lowLightEnhancementUsed.set(true)
                                }
                                formalSubmission.task.addOnCompleteListener(detectionCompletionExecutor) { completed ->
                                    try {
                                        if (disposed.get() || frameOrientationGeneration != previewOrientationGeneration.get()) return@addOnCompleteListener
                                        if (!completed.isSuccessful) {
                                            // A technical failure has no current-frame face result.
                                            // Never leave the previous frame's boxes visible as if
                                            // they belonged to this failed frame.
                                            ContextCompat.getMainExecutor(activity).execute {
                                                if (!disposed.get() && frameOrientationGeneration == previewOrientationGeneration.get()) {
                                                    liveOverlays = emptyList()
                                                }
                                            }
                                            throw completed.exception
                                                ?: IllegalStateException("Formal ML Kit detection failed")
                                        }

                                        val recognizedFrame = completed.result
                                        val frameWidth = recognizedFrame.frameWidth
                                        val frameHeight = recognizedFrame.frameHeight
                                        val detection = recognizedFrame.detection
                                        // The base coordinate-space boundary was handled
                                        // before submission, so recovery angles do not reset
                                        // this low-light no-face streak.
                                        val faces = detection.faces
                                        // Serialize result-derived fallback state with physical
                                        // orientation changes. A stale completion must not add to
                                        // the next coordinate space's no-face streak, including A→B→A.
                                        val fallbackStateCurrent = synchronized(frameAdmissionLock) {
                                            if (disposed.get() ||
                                                frameOrientationGeneration != previewOrientationGeneration.get()
                                            ) {
                                                false
                                            } else {
                                                if (faces.isEmpty()) {
                                                    consecutiveNoFaceFrames.incrementAndGet()
                                                } else {
                                                    consecutiveNoFaceFrames.set(0)
                                                }
                                                true
                                            }
                                        }
                                        if (!fallbackStateCurrent) return@addOnCompleteListener
                                        val validation = recognizedFrame.validation
                                        val targetIndex = recognizedFrame.targetIndex

                                        val overlays = faces.mapIndexed { index, face ->
                                            fun normalizedEyePoint(point: MlKitFacePoint?): Pair<Float, Float>? {
                                                if (point == null || !point.x.isFinite() || !point.y.isFinite()) return null
                                                if (point.x !in 0f..frameWidth.toFloat() ||
                                                    point.y !in 0f..frameHeight.toFloat()
                                                ) return null
                                                return point.x to point.y
                                            }
                                            // MlKitFaceBox.keypoints keeps the shared convention:
                                            // index 0 = right eye, index 1 = left eye. These are
                                            // single Landmark centers when Contours are disabled.
                                            val rightEye = normalizedEyePoint(face.keypoints.getOrNull(0))
                                            val leftEye = normalizedEyePoint(face.keypoints.getOrNull(1))
                                            LiveFaceOverlay(
                                                faceNumber = index + 1,
                                                isTarget = index == targetIndex,
                                                left = face.left,
                                                top = face.top,
                                                right = face.right,
                                                bottom = face.bottom,
                                                accepted = index in validation.acceptedIndexes,
                                                leftEye = leftEye,
                                                rightEye = rightEye,
                                            )
                                        }

                                        // This is a frame-mirroring window: never carry an
                                        // older frame's face boxes onto a newer camera image.
                                        // Empty current-frame detections therefore render no overlays.
                                        val displayOverlays = overlays

                                        val quality = recognizedFrame.quality
                                        val leftProbabilityText = quality.leftEyeProbability
                                            ?.let { String.format(Locale.US, "%.2f", it) } ?: "--"
                                        val rightProbabilityText = quality.rightEyeProbability
                                            ?.let { String.format(Locale.US, "%.2f", it) } ?: "--"
                                        val validationDetails = if (validation.candidates.isEmpty()) {
                                            "无检测人脸"
                                        } else validation.candidates.joinToString("\n") { candidate ->
                                            "Face ${candidate.index + 1}：" +
                                                if (candidate.accepted) "通过"
                                                else "未通过（${candidate.rejectionReason ?: "未知原因"}）"
                                        }
                                        val diagnostic = String.format(
                                            Locale.US,
                                            "人脸：%d\n合格：%d\n目标：%s\n左眼：%s\n右眼：%s\n旋转：%+d°\n探测：%d\n耗时：%.1f ms\n帧：%s\n锁定：%s",
                                            quality.faceCount,
                                            quality.acceptedFaceCount,
                                            targetIndex?.let { "F${it + 1}" } ?: "--",
                                            leftProbabilityText,
                                            rightProbabilityText,
                                            detection.recoveryRotationDegrees,
                                            detection.recoveryAttempts,
                                            detection.elapsedNanos / 1_000_000.0,
                                            quality.frameState,
                                            if (recognizedFrame.targetFace != null) "已锁定" else "未锁定"
                                        ) + "\n原因：${quality.unknownCause ?: "无"}" +
                                            "\n来源：正式识别链路" +
                                            "\n方向链路：displayRotation=${displayRotation}；configurationOrientation=${configurationOrientation}" +
                                            "；raw=${rawWidth}×${rawHeight}；CameraX rotationDegrees=${rotationDegrees}°" +
                                            "；ML Kit base=${normalizeCameraRotationDegrees(rotationDegrees)}°" +
                                            "；recovery=${detection.recoveryRotationDegrees}°；combined=${normalizeCameraRotationDegrees(proxy.imageInfo.rotationDegrees + detection.recoveryRotationDegrees)}°" +
                                            "\n检测坐标帧：${frameWidth}×${frameHeight}" +
                                            "\n人脸坐标（显示帧像素）：\n" +
                                            (faces.mapIndexed { index, face ->
                                                val eyes = face.keypoints.take(2).mapIndexed { eyeIndex, point ->
                                                    "${if (eyeIndex == 0) "R" else "L"}=(${point.x.toInt()},${point.y.toInt()})"
                                                }.joinToString(" ")
                                                "F${index + 1} box=(${face.left.toInt()},${face.top.toInt()},${face.right.toInt()},${face.bottom.toInt()})；${eyes}"
                                            }.ifEmpty { listOf("无") }.joinToString("\n")) +
                                            "\n人脸校验：\n${validationDetails}" +
                                            (detection.errorMessage?.let { "\n检测异常：$it" } ?: "") +
                                            (recognizedFrame.validationErrorMessage?.let { "\n校验异常：$it" } ?: "") +
                                            "\n本页只映像正式识别结果，不执行睡眠判定"

                                        ContextCompat.getMainExecutor(activity).execute {
                                            if (disposed.get() || frameOrientationGeneration != previewOrientationGeneration.get()) return@execute
                                            val targetTransform = previewView.outputTransform
                                            if (targetTransform == null) {
                                                liveOverlays = emptyList()
                                                liveDiagnostic = diagnostic + "\n预览坐标映射：等待 PreviewView 变换信息"
                                                return@execute
                                            }
                                            try {
                                                val transform = CoordinateTransform(sourceTransform, targetTransform)
                                                liveOverlays = displayOverlays.map { face ->
                                                    val rect = RectF(face.left, face.top, face.right, face.bottom)
                                                    transform.mapRect(rect)
                                                    fun mapEye(point: Pair<Float, Float>?): Pair<Float, Float>? {
                                                        if (point == null) return null
                                                        val xy = floatArrayOf(point.first, point.second)
                                                        transform.mapPoints(xy)
                                                        return xy[0] to xy[1]
                                                    }
                                                    face.copy(left = rect.left, top = rect.top, right = rect.right, bottom = rect.bottom,
                                                        leftEye = mapEye(face.leftEye), rightEye = mapEye(face.rightEye))
                                                }
                                                val now = android.os.SystemClock.elapsedRealtime()
                                                if (now - lastPreviewUpdate.get() >= 250L) {
                                                    lastPreviewUpdate.set(now)
                                                    liveDiagnostic = diagnostic + "\n预览坐标映射：CameraX CoordinateTransform"
                                                }
                                            } catch (mappingError: Throwable) {
                                                liveOverlays = emptyList()
                                                liveDiagnostic = diagnostic + "\n预览坐标映射失败：" + mappingError.javaClass.simpleName
                                            }
                                        }
                                    } catch (error: Throwable) {
                                        // A stale task failure must not clear the no-face streak
                                        // belonging to a newer physical-orientation epoch.
                                        val failureStateCurrent = synchronized(frameAdmissionLock) {
                                            if (disposed.get() ||
                                                frameOrientationGeneration != previewOrientationGeneration.get()
                                            ) {
                                                false
                                            } else {
                                                consecutiveNoFaceFrames.set(0)
                                                true
                                            }
                                        }
                                        if (failureStateCurrent) {
                                            ContextCompat.getMainExecutor(activity).execute {
                                                if (!disposed.get() &&
                                                    frameOrientationGeneration == previewOrientationGeneration.get()
                                                ) {
                                                    liveOverlays = emptyList()
                                                    liveDiagnostic = "正式识别失败：${error.javaClass.simpleName}：${error.message ?: "未知错误"}"
                                                }
                                            }
                                        }
                                        if (error is Error) throw error
                                    } finally {
                                        finishFrame()
                                    }
                                }
                            } catch (error: Throwable) {
                                consecutiveNoFaceFrames.set(0)
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) {
                                        liveOverlays = emptyList()
                                        liveDiagnostic = "正式识别帧处理失败：${error.javaClass.simpleName}：${error.message ?: "未知错误"}"
                                    }
                                }
                                val submittedTask = submittedMlKitTask
                                if (submittedTask == null) {
                                    // No ML Kit Task owns the MediaImage; release normally.
                                    finishFrame()
                                    if (error is Error) throw error
                                } else {
                                    // Submission already transferred input ownership to ML Kit.
                                    // The regular completion callback may already be registered;
                                    // finishFrame() is idempotent, so this is also a safe fallback
                                    // for wrapper-allocation or listener-registration failures.
                                    try {
                                        submittedTask.addOnCompleteListener(
                                            java.util.concurrent.Executor { command -> command.run() }
                                        ) {
                                            finishFrame()
                                        }
                                    } catch (_: Throwable) {
                                        // Retain the frame and in-flight barrier rather than
                                        // closing a MediaImage whose ML Kit task may still run.
                                    }
                                    // Do not throw through CameraX after submission: CameraX
                                    // could close the proxy before ML Kit reaches terminal state.
                                }
                            }
                        }
                        // Publish use-case ownership before binding: if CameraX
                        // throws after partially attaching a use case, onDispose still
                        // has the exact instances needed for targeted cleanup.
                        boundPreview = preview
                        boundAnalysis = analysis
                        analyzerDetached.set(false)
                        val boundCamera = if (viewPort != null) {
                            val group = UseCaseGroup.Builder()
                                .setViewPort(viewPort)
                                .addUseCase(preview)
                                .addUseCase(analysis)
                                .build()
                            provider!!.bindToLifecycle(activity, CameraSelector.DEFAULT_FRONT_CAMERA, group)
                        } else {
                            provider!!.bindToLifecycle(
                                activity,
                                CameraSelector.DEFAULT_FRONT_CAMERA,
                                preview,
                                analysis
                            )
                        }
                        exposureController = CameraExposureController(boundCamera) { message ->
                            ContextCompat.getMainExecutor(activity).execute {
                                if (!disposed.get()) exposureDiagnostic = message
                            }
                        }
                        // Keep the experiment page's input orientation identical to formal
                        // monitoring, including reverse portrait when display rotation is locked.
                        val orientationListener = object : android.view.OrientationEventListener(activity) {
                            override fun onOrientationChanged(orientation: Int) {
                                val updatedRotation = FaceOrientationRecoveryPolicy
                                    .cameraTargetRotationForDeviceOrientation(orientation, requestedPreviewRotation.get()) ?: return
                                val orientationChanged = synchronized(frameAdmissionLock) {
                                    val previousRequestedRotation = requestedPreviewRotation.getAndSet(updatedRotation)
                                    val changed = previousRequestedRotation != updatedRotation
                                    if (changed) {
                                        // Close shared admission in the sensor callback before
                                        // Preview/Analysis target updates are dispatched.
                                        orientationAdmission.requestRotation(updatedRotation)
                                        previewOrientationGeneration.incrementAndGet()
                                        // A direction transition starts a new fallback-evidence
                                        // coordinate space. Reset under the same lock used by
                                        // frame-result accounting so an old completion cannot
                                        // repopulate the streak after this boundary.
                                        consecutiveNoFaceFrames.set(0)
                                        lastNoFaceCoordinateSpace.set(null)
                                    }
                                    changed
                                }

                                // Preview is a UI-facing use case. Update it on the main executor
                                // immediately instead of queueing behind image analysis, whose
                                // detector work can delay physical-orientation presentation.
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (disposed.get() || boundPreview !== preview) return@execute
                                    if (orientationChanged) liveOverlays = emptyList()
                                    val latestRotation = requestedPreviewRotation.get()
                                    if (preview.targetRotation != latestRotation) {
                                        preview.targetRotation = latestRotation
                                    }
                                }

                                try {
                                    analysisExecutor.execute {
                                        if (disposed.get() || boundAnalysis !== analysis) return@execute
                                        // Sensor callbacks may have queued several rotations.
                                        // Apply only the newest request to avoid stale intermediate resets.
                                        val latestRotation = requestedPreviewRotation.get()
                                        val analysisRotationChanged =
                                            analysis.targetRotation != latestRotation
                                        // A→B→A can return to the currently applied target before
                                        // this executor drains the intermediate request. The session
                                        // is still unhealthy even when the final target equals the old one.
                                        val resetRequired =
                                            analysisRotationChanged || !orientationAdmission.isHealthy()

                                        if (resetRequired) {
                                            // Capture the request generation. Rotation values can
                                            // cycle A→B→A, so comparing targetRotation alone cannot
                                            // distinguish an obsolete reset callback (the ABA case).
                                            val resetGeneration = previewOrientationGeneration.get()
                                            val resetTicket = orientationAdmission.beginReset(latestRotation)
                                                ?: return@execute
                                            // Publish the newest coordinate space before resetting
                                            // detector state; no admitted frame may use the old target.
                                            if (analysisRotationChanged) {
                                                analysis.targetRotation = latestRotation
                                            }
                                            val resetCompletionHandled = AtomicBoolean(false)
                                            val resetTimeout = Runnable {
                                                val timedOutCurrentReset = synchronized(frameAdmissionLock) {
                                                    val stillCurrent = !disposed.get() &&
                                                        previewOrientationGeneration.get() == resetGeneration &&
                                                        requestedPreviewRotation.get() == latestRotation &&
                                                        analysis.targetRotation == latestRotation
                                                    if (stillCurrent &&
                                                        resetCompletionHandled.compareAndSet(false, true)
                                                    ) {
                                                        orientationAdmission.completeReset(resetTicket, false)
                                                        true
                                                    } else false
                                                }
                                                if (timedOutCurrentReset) {
                                                    cameraReady = false
                                                    liveOverlays = emptyList()
                                                    status = "方向切换后检测状态重置超时，已暂停实验识别"
                                                    liveDiagnostic = status
                                                }
                                            }
                                            mainHandler.postDelayed(resetTimeout, 5_000L)
                                            try {
                                                activeCore.resetSessionAsync()
                                                    .addOnCompleteListener { task ->
                                                    if (!resetCompletionHandled.compareAndSet(false, true)) {
                                                        mainHandler.removeCallbacks(resetTimeout)
                                                        return@addOnCompleteListener
                                                    }
                                                    mainHandler.removeCallbacks(resetTimeout)
                                                    val resetIsCurrent = synchronized(frameAdmissionLock) {
                                                        !disposed.get() &&
                                                            previewOrientationGeneration.get() == resetGeneration &&
                                                            requestedPreviewRotation.get() == latestRotation &&
                                                            analysis.targetRotation == latestRotation
                                                    }
                                                    if (!resetIsCurrent) return@addOnCompleteListener
                                                    if (task.isSuccessful) {
                                                        val reopened = synchronized(frameAdmissionLock) {
                                                            if (!disposed.get() &&
                                                                previewOrientationGeneration.get() == resetGeneration &&
                                                                requestedPreviewRotation.get() == latestRotation &&
                                                                analysis.targetRotation == latestRotation
                                                            ) {
                                                                orientationAdmission.completeReset(resetTicket, true) ==
                                                                    OrientationFrameAdmission.ResetResult.REOPENED
                                                            } else {
                                                                false
                                                            }
                                                        }
                                                        if (!reopened) return@addOnCompleteListener
                                                        ContextCompat.getMainExecutor(activity).execute {
                                                            if (!disposed.get() &&
                                                                previewOrientationGeneration.get() == resetGeneration &&
                                                                analysis.targetRotation == requestedPreviewRotation.get() &&
                                                                analysis.targetRotation == latestRotation
                                                            ) {
                                                                liveDiagnostic =
                                                                    "方向重置完成；设备物理方向=$orientation°；Preview targetRotation=" +
                                                                        preview.targetRotation + "；Analysis targetRotation=" +
                                                                        analysis.targetRotation + "；共享检测状态已重置"
                                                            }
                                                        }
                                                    } else {
                                                        orientationAdmission.completeReset(resetTicket, false)
                                                        val error = task.exception
                                                        ContextCompat.getMainExecutor(activity).execute {
                                                            val stillCurrent = synchronized(frameAdmissionLock) {
                                                                !disposed.get() &&
                                                                    previewOrientationGeneration.get() == resetGeneration &&
                                                                    requestedPreviewRotation.get() == latestRotation &&
                                                                    analysis.targetRotation == latestRotation
                                                            }
                                                            if (stillCurrent) {
                                                                cameraReady = false
                                                                liveOverlays = emptyList()
                                                                status = "方向切换后检测状态重置失败，已暂停实验识别：" +
                                                                    (error?.javaClass?.simpleName ?: "未知错误")
                                                                liveDiagnostic = status
                                                            }
                                                        }
                                                    }
                                                }
                                            } catch (resetError: Throwable) {
                                                mainHandler.removeCallbacks(resetTimeout)
                                                resetCompletionHandled.compareAndSet(false, true)
                                                orientationAdmission.completeReset(resetTicket, false)
                                                val resetIsCurrent = synchronized(frameAdmissionLock) {
                                                    !disposed.get() &&
                                                        previewOrientationGeneration.get() == resetGeneration &&
                                                        requestedPreviewRotation.get() == latestRotation &&
                                                        analysis.targetRotation == latestRotation
                                                }
                                                if (resetIsCurrent) {
                                                    ContextCompat.getMainExecutor(activity).execute {
                                                        val stillCurrent = synchronized(frameAdmissionLock) {
                                                            !disposed.get() &&
                                                                previewOrientationGeneration.get() == resetGeneration &&
                                                                requestedPreviewRotation.get() == latestRotation &&
                                                                analysis.targetRotation == latestRotation
                                                        }
                                                        if (stillCurrent) {
                                                            cameraReady = false
                                                            liveOverlays = emptyList()
                                                            status = "方向切换后检测状态重置无法启动，已暂停实验识别：" +
                                                                resetError.javaClass.simpleName
                                                            liveDiagnostic = status
                                                        }
                                                    }
                                                }
                                            }
                                            consecutiveNoFaceFrames.set(0)
                                            lastNoFaceCoordinateSpace.set(null)
                                        }

                                        if (orientationChanged || analysisRotationChanged) {
                                            ContextCompat.getMainExecutor(activity).execute {
                                                if (!disposed.get()) {
                                                    liveDiagnostic =
                                                        "设备物理方向=$orientation°；Preview targetRotation=" + preview.targetRotation +
                                                            "；Analysis targetRotation=" + analysis.targetRotation +
                                                            if (analysisRotationChanged) "；共享检测状态重置中" else "；检测状态保持不变"
                                                }
                                            }
                                        }
                                    }
                                } catch (_: java.util.concurrent.RejectedExecutionException) {
                                    // The analyzer is already shutting down with this effect.
                                }
                            }
                        }
                        if (orientationListener.canDetectOrientation()) {
                            orientationListener.enable()
                            orientationEventListener = orientationListener
                        }
                        cameraReady = true
                        status = "映像已就绪：共用正式识别链路（仅展示）"
                    } catch (error: Exception) {
                        status = "摄像头启动失败：" + error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
                        liveDiagnostic = status
                    }
                        }
                    }
                    try {
                        future.addListener({
                            providerInitCallbackRef.getAndSet(null)?.invoke()
                        }, ContextCompat.getMainExecutor(activity))
                    } catch (error: Throwable) {
                        providerInitCallbackRef.set(null)
                        throw error
                    }
                } catch (error: Exception) {
                    status = "摄像头服务初始化请求失败：" +
                        error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
                    liveDiagnostic = status
                }
            }
        }

        onDispose {
            // Prevent any callback from registering new work after disposal
            // has committed. Already admitted frames remain counted until their
            // completion callbacks release their resources.
            synchronized(frameAdmissionLock) {
                disposed.set(true)
                orientationAdmission.close()
            }
            providerInitCallbackRef.set(null)
            runCatching { orientationEventListener?.disable() }
            orientationEventListener = null
            runCatching { previewView.removeOnLayoutChangeListener(previewLayoutChangeListener) }
            runCatching { exposureController?.close() }
            exposureController = null
            // Analyzer detachment and provider unbinding are independent cleanup
            // steps. A failed clearAnalyzer must never skip unbind or executor drain.
            val analyzerClearSucceeded = if (boundAnalysis == null) {
                true
            } else {
                runCatching { boundAnalysis?.clearAnalyzer() }.isSuccess
            }
            if (analyzerClearSucceeded) analyzerDetached.set(true)

            val useCases = listOfNotNull(boundPreview, boundAnalysis)
            var unbindSucceeded = useCases.isEmpty()
            if (useCases.isNotEmpty()) {
                unbindSucceeded = runCatching {
                    val activeProvider = provider
                        ?: throw IllegalStateException("Camera provider reference is unavailable during experiment disposal")
                    activeProvider.unbind(*useCases.toTypedArray())
                }.isSuccess
            }
            if (!unbindSucceeded && provider != null) {
                // A failed targeted unbind must not leave the preview/use cases
                // attached to the Activity while the experiment page is gone.
                unbindSucceeded = runCatching { provider?.unbindAll() }.isSuccess
            }
            if (unbindSucceeded) analyzerDetached.set(true)

            if (!unbindSucceeded) {
                // If CameraX rejects both detach attempts, keep the analyzer executor
                // alive until Activity destruction so late ImageProxy callbacks can close.
                lateinit var cleanupObserver: LifecycleEventObserver
                cleanupObserver = LifecycleEventObserver { owner, event ->
                    if (event == Lifecycle.Event.ON_DESTROY) {
                        owner.lifecycle.removeObserver(cleanupObserver)
                        handleActivityDestroyedAfterDispatch()
                    }
                }
                val observerRegistered = runCatching {
                    activity.lifecycle.addObserver(cleanupObserver)
                }.isSuccess
                if (!observerRegistered) {
                    // Independent fallback when Lifecycle observer registration fails.
                    val callbacks = object : Application.ActivityLifecycleCallbacks {
                        override fun onActivityCreated(activity: Activity, savedInstanceState: Bundle?) = Unit
                        override fun onActivityStarted(activity: Activity) = Unit
                        override fun onActivityResumed(activity: Activity) = Unit
                        override fun onActivityPaused(activity: Activity) = Unit
                        override fun onActivityStopped(activity: Activity) = Unit
                        override fun onActivitySaveInstanceState(activity: Activity, outState: Bundle) = Unit
                        override fun onActivityDestroyed(destroyedActivity: Activity) {
                            if (destroyedActivity === activity) {
                                handleActivityDestroyedAfterDispatch()
                            }
                        }
                    }
                    val callbacksRegistered = runCatching {
                        activity.application.registerActivityLifecycleCallbacks(callbacks)
                    }.isSuccess
                    if (callbacksRegistered) {
                        applicationLifecycleCallbacks = callbacks
                    }
                }
                if (activity.lifecycle.currentState == Lifecycle.State.DESTROYED) {
                    activity.lifecycle.removeObserver(cleanupObserver)
                    handleActivityDestroyedAfterDispatch()
                }
            }
            boundPreview = null
            boundAnalysis = null
            liveOverlays = emptyList()
            cameraReady = false
            finishIfDrained()
        }
    }
    Column(
        Modifier.fillMaxSize().verticalScroll(experimentPageScrollState).padding(16.dp),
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
                    !cameraGranted -> {
                        Text("需要摄像头权限才能运行实时识别。")
                        Button(onClick = onRequestCamera) { Text("授权摄像头") }
                    }
                    else -> {
                        Text("正式检测画面（实时）", style = MaterialTheme.typography.labelMedium)
                        Box(Modifier.fillMaxWidth().height(280.dp)) {
                            AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize().onSizeChanged { previewViewSize = it })
                            LiveFaceOverlayCanvas(faces = liveOverlays, modifier = Modifier.fillMaxSize())
                            if (!cameraReady) Text("等待摄像头预览启动……", modifier = Modifier.align(Alignment.TopCenter).padding(8.dp))
                            else if (liveOverlays.isEmpty()) Text("当前分析帧未检测到人脸", modifier = Modifier.align(Alignment.TopCenter).padding(8.dp), color = MaterialTheme.colorScheme.error)
                        }
                        Text("黄：跟踪目标 · 绿：校验通过 · 红：未通过", modifier = Modifier.fillMaxWidth(), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        Text("眼标记：位置 · 双眼概率：下方参数", modifier = Modifier.fillMaxWidth(), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        // Frame diagnostics change frequently and can vary in line count. Keep them in a
                        // bounded, independently scrollable viewport so they cannot resize the page and
                        // pull the outer parameter/page scroll position upward on every camera update.
                        Column(
                            Modifier.fillMaxWidth().height(220.dp)
                                .verticalScroll(liveDiagnosticVerticalScrollState),
                            verticalArrangement = Arrangement.spacedBy(3.dp)
                        ) {
                            FlowRow(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                                verticalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                liveDiagnostic.lineSequence().filter { it.isNotBlank() }.forEach { line ->
                                    val separator = line.indexOf('：')
                                    val isCompactParameter = separator > 0 && line.length <= 34
                                    if (isCompactParameter) {
                                        Row(
                                            modifier = Modifier.widthIn(max = 360.dp),
                                            verticalAlignment = Alignment.CenterVertically
                                        ) {
                                            Text(
                                                line.substring(0, separator + 1),
                                                style = MaterialTheme.typography.bodySmall,
                                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                                softWrap = false
                                            )
                                            Text(
                                                line.substring(separator + 1).trimStart(),
                                                style = MaterialTheme.typography.bodySmall,
                                                fontFamily = FontFamily.Monospace,
                                                softWrap = true
                                            )
                                        }
                                    } else if (separator > 0) {
                                        Row(
                                            Modifier.fillMaxWidth(),
                                            verticalAlignment = Alignment.Top
                                        ) {
                                            Text(
                                                line.substring(0, separator + 1),
                                                modifier = Modifier.width(120.dp),
                                                style = MaterialTheme.typography.bodySmall,
                                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                                softWrap = false
                                            )
                                            Text(
                                                line.substring(separator + 1).trimStart(),
                                                modifier = Modifier.weight(1f),
                                                style = MaterialTheme.typography.bodySmall,
                                                fontFamily = FontFamily.Monospace,
                                                softWrap = true
                                            )
                                        }
                                    } else {
                                        Text(
                                            line,
                                            modifier = Modifier.fillMaxWidth(),
                                            style = MaterialTheme.typography.bodySmall,
                                            fontFamily = FontFamily.Monospace,
                                            softWrap = true
                                        )
                                    }
                                }
                            }
                        }
                        Row(
                            Modifier.fillMaxWidth().heightIn(min = 64.dp),
                            verticalAlignment = Alignment.Top
                        ) {
                            Text(
                                "曝光：",
                                modifier = Modifier.width(96.dp),
                                maxLines = 1,
                                softWrap = false,
                                style = MaterialTheme.typography.bodySmall
                            )
                            Text(
                                exposureDiagnostic,
                                modifier = Modifier.weight(1f),
                                maxLines = 3,
                                softWrap = true,
                                overflow = TextOverflow.Ellipsis,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        Text(
                            status,
                            modifier = Modifier.fillMaxWidth().height(24.dp),
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Ellipsis,
                            style = MaterialTheme.typography.bodySmall
                        )
                    }
                }
            }
        }

    }

}

internal data class EyeOutlineSize(val halfWidth: Float, val halfHeight: Float)

internal fun estimateEyeOutlineSize(interocularDistance: Float): EyeOutlineSize? {
    if (!interocularDistance.isFinite() || interocularDistance <= 0f) return null
    // A restrained geometric cue, not a measured eyelid boundary.
    return EyeOutlineSize(
        halfWidth = interocularDistance * 0.18f,
        halfHeight = interocularDistance * 0.065f
    )
}

@Composable
private fun LiveFaceOverlayCanvas(faces: List<LiveFaceOverlay>, modifier: Modifier = Modifier) {
    Canvas(modifier) {
        if (faces.isEmpty() || size.width <= 0f || size.height <= 0f) return@Canvas
        val canvas = drawContext.canvas.nativeCanvas
        val save = canvas.save()

        val facePaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            style = android.graphics.Paint.Style.STROKE
            strokeWidth = 2.5f
        }
        val eyeOutlinePaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            style = android.graphics.Paint.Style.STROKE
            strokeWidth = 2.5f
            strokeCap = android.graphics.Paint.Cap.ROUND
            strokeJoin = android.graphics.Paint.Join.ROUND
        }
        val eyeOutlinePath = android.graphics.Path()
        val labelPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            style = android.graphics.Paint.Style.FILL
            textSize = 34f
            typeface = android.graphics.Typeface.create(
                android.graphics.Typeface.DEFAULT, android.graphics.Typeface.BOLD
            )
        }
        faces.forEach { face ->
            val alpha = 255
            facePaint.color = when {
                face.isTarget -> android.graphics.Color.YELLOW
                face.accepted -> android.graphics.Color.GREEN
                else -> android.graphics.Color.RED
            }
            facePaint.alpha = alpha
            val left = face.left
            val top = face.top
            val right = face.right
            val bottom = face.bottom
            canvas.drawRect(left, top, right, bottom, facePaint)
            labelPaint.color = facePaint.color
            labelPaint.alpha = alpha
            val label = when {
                face.isTarget -> "F${face.faceNumber} · 目标"
                face.accepted -> "F${face.faceNumber} · 合格"
                else -> "F${face.faceNumber} · 未通过"
            }
            canvas.drawText(label, left, (top - 10f).coerceAtLeast(34f), labelPaint)
            val leftEye = face.leftEye?.let { it.first to it.second }
            val rightEye = face.rightEye?.let { it.first to it.second }
            if (leftEye != null && rightEye != null) {
                val dx = rightEye.first - leftEye.first
                val dy = rightEye.second - leftEye.second
                val interocularDistance = kotlin.math.hypot(dx.toDouble(), dy.toDouble()).toFloat()
                val outlineSize = estimateEyeOutlineSize(interocularDistance)
                if (outlineSize != null) {
                    val rotationDegrees = Math.toDegrees(kotlin.math.atan2(dy.toDouble(), dx.toDouble())).toFloat()
                    eyeOutlinePaint.color = android.graphics.Color.WHITE
                    eyeOutlinePaint.alpha = alpha
                    listOf(leftEye, rightEye).forEach { eye ->
                        val eyeSave = canvas.save()
                        canvas.rotate(rotationDegrees, eye.first, eye.second)
                        val rx = outlineSize.halfWidth
                        val ry = outlineSize.halfHeight
                        eyeOutlinePath.reset()
                        eyeOutlinePath.moveTo(eye.first - rx, eye.second)
                        eyeOutlinePath.cubicTo(
                            eye.first - rx * 0.45f, eye.second - ry * 1.15f,
                            eye.first + rx * 0.45f, eye.second - ry * 1.15f,
                            eye.first + rx, eye.second
                        )
                        eyeOutlinePath.cubicTo(
                            eye.first + rx * 0.45f, eye.second + ry * 1.15f,
                            eye.first - rx * 0.45f, eye.second + ry * 1.15f,
                            eye.first - rx, eye.second
                        )
                        eyeOutlinePath.close()
                        canvas.drawPath(eyeOutlinePath, eyeOutlinePaint)
                        canvas.restoreToCount(eyeSave)
                    }

                    // Diagnostic anchors expose the exact ML Kit eye-center coordinates
                    // used by the illustrative outlines. They let us distinguish a bad
                    // landmark from a preview/overlay transform mismatch.
                    val anchorPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
                        style = android.graphics.Paint.Style.FILL
                        color = android.graphics.Color.CYAN
                        this.alpha = alpha
                    }
                    val anchorRadius = maxOf(4f, interocularDistance * 0.025f)
                    canvas.drawCircle(leftEye.first, leftEye.second, anchorRadius, anchorPaint)
                    canvas.drawCircle(rightEye.first, rightEye.second, anchorRadius, anchorPaint)
                }
            }
            labelPaint.textAlign = android.graphics.Paint.Align.LEFT
        }
        canvas.restoreToCount(save)
    }
}
