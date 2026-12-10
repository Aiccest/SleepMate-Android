package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Rect
import android.graphics.Matrix
import android.graphics.RectF
import android.graphics.Paint
import android.view.OrientationEventListener
import android.view.Surface
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import androidx.camera.lifecycle.ProcessCameraProvider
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
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.activity.ComponentActivity
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicInteger

private data class LiveEyeOverlay(
    val left: Float, val top: Float, val right: Float, val bottom: Float,
    val contour: List<Pair<Float, Float>> = emptyList()
)
private data class LiveFaceOverlay(
    val left: Float, val top: Float, val right: Float, val bottom: Float,
    val rotationDegrees: Float, val accepted: Boolean,
    val leftEye: LiveEyeOverlay?, val rightEye: LiveEyeOverlay?,
    val leftEyeTrackedBox: LiveEyeOverlay? = null,
    val rightEyeTrackedBox: LiveEyeOverlay? = null,
    val leftEyePoseRegion: LiveEyeOverlay? = null,
    val rightEyePoseRegion: LiveEyeOverlay? = null,
    val bilateralEyePoseRegion: LiveEyeOverlay? = null
)
private data class TrackedEyeBox(
    val centerX: Float,
    val centerY: Float,
    val halfWidth: Float,
    val halfHeight: Float
)

/**
 * Temporal eye-center stabilizer. The ML Kit contour is the hard tracking boundary:
 * every accepted center and all four display-box corners must remain inside it.
 * A missing/incomplete contour or implausible jump drops the track instead of searching elsewhere.
 */
private class ContourBoundEyeTracker {
    private var previousCenter: Pair<Float, Float>? = null

    fun update(points: List<MlKitFacePoint>): TrackedEyeBox? {
        if (points.size < LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS ||
            points.any { !it.x.isFinite() || !it.y.isFinite() }
        ) {
            previousCenter = null
            return null
        }
        val minX = points.minOf { it.x }
        val maxX = points.maxOf { it.x }
        val minY = points.minOf { it.y }
        val maxY = points.maxOf { it.y }
        val width = maxX - minX
        val height = maxY - minY
        if (width < 4f || height < 2f) {
            previousCenter = null
            return null
        }
        fun inside(x: Float, y: Float): Boolean {
            var inside = false
            var j = points.lastIndex
            for (i in points.indices) {
                val a = points[i]
                val b = points[j]
                if ((a.y > y) != (b.y > y) &&
                    x < (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x
                ) inside = !inside
                j = i
            }
            return inside
        }
        val rawX = points.map { it.x }.average().toFloat()
        val rawY = points.map { it.y }.average().toFloat()
        val previous = previousCenter
        if (previous != null) {
            val dx = rawX - previous.first
            val dy = rawY - previous.second
            if (kotlin.math.sqrt(dx * dx + dy * dy) > maxOf(width, height) * 0.45f) {
                previousCenter = null
                return null
            }
        }
        var centerX = if (previous == null) rawX else previous.first * 0.65f + rawX * 0.35f
        var centerY = if (previous == null) rawY else previous.second * 0.65f + rawY * 0.35f
        if (!inside(centerX, centerY)) {
            centerX = rawX
            centerY = rawY
        }
        if (!inside(centerX, centerY)) {
            previousCenter = null
            return null
        }
        val halfWidth = width * 0.22f
        val halfHeight = height * 0.22f
        val corners = listOf(
            centerX - halfWidth to centerY - halfHeight,
            centerX + halfWidth to centerY - halfHeight,
            centerX + halfWidth to centerY + halfHeight,
            centerX - halfWidth to centerY + halfHeight
        )
        if (corners.any { !inside(it.first, it.second) }) {
            previousCenter = null
            return null
        }
        previousCenter = centerX to centerY
        return TrackedEyeBox(centerX, centerY, halfWidth, halfHeight)
    }

    fun reset() { previousCenter = null }
}


private const val LIVE_ROLL_RECOVERY_THRESHOLD_DEGREES = 35f
private const val LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS = 6

private data class LiveDetectionCandidate(
    val faces: List<Face>,
    val rotationDegrees: Int,
    val sourceWidth: Int,
    val sourceHeight: Int,
    val validation: FaceFrameValidation,
    val mappedBoxes: List<Rect>,
    val eligibleCompletePairCount: Int,
    val minimumEligibleRoll: Float,
    val qualityScore: Long
) {
    val hasEligibleCompletePair: Boolean get() = eligibleCompletePairCount > 0
    val isRecovered: Boolean get() =
        hasEligibleCompletePair && minimumEligibleRoll < LIVE_ROLL_RECOVERY_THRESHOLD_DEGREES
}

private fun normalizeLiveRoll(degrees: Float): Float {
    val normalized = ((degrees % 360f) + 540f) % 360f - 180f
    return normalized
}

private fun mapLivePointToOriginal(
    x: Float,
    y: Float,
    rotationDegrees: Int,
    sourceWidth: Int,
    sourceHeight: Int
): Pair<Float, Float> = when (((rotationDegrees % 360) + 360) % 360) {
    90 -> y to (sourceHeight - x)
    180 -> (sourceWidth - x) to (sourceHeight - y)
    270 -> (sourceWidth - y) to x
    else -> x to y
}

private fun mapLiveRectToOriginal(
    rect: android.graphics.Rect,
    rotationDegrees: Int,
    sourceWidth: Int,
    sourceHeight: Int
): Rect {
    val corners = listOf(
        rect.left.toFloat() to rect.top.toFloat(),
        rect.right.toFloat() to rect.top.toFloat(),
        rect.left.toFloat() to rect.bottom.toFloat(),
        rect.right.toFloat() to rect.bottom.toFloat()
    ).map { mapLivePointToOriginal(it.first, it.second, rotationDegrees, sourceWidth, sourceHeight) }
    return Rect(
        corners.minOf { it.first }.toInt().coerceIn(0, sourceWidth),
        corners.minOf { it.second }.toInt().coerceIn(0, sourceHeight),
        corners.maxOf { it.first }.toInt().coerceIn(0, sourceWidth),
        corners.maxOf { it.second }.toInt().coerceIn(0, sourceHeight)
    )
}

private fun createLiveDetectionCandidate(
    faces: List<Face>,
    rotationDegrees: Int,
    sourceWidth: Int,
    sourceHeight: Int,
    validationEngine: FaceValidationEngine
): LiveDetectionCandidate {
    val normalizedRotation = ((rotationDegrees % 360) + 360) % 360
    val frameWidth = if (normalizedRotation == 90 || normalizedRotation == 270) sourceHeight else sourceWidth
    val frameHeight = if (normalizedRotation == 90 || normalizedRotation == 270) sourceWidth else sourceHeight
    val validation = validationEngine.validateFrameDetailed(faces, frameWidth, frameHeight)
    val eligibleComplete = validation.acceptedIndexes.count { index ->
        val face = faces[index]
        face.getContour(com.google.mlkit.vision.face.FaceContour.LEFT_EYE)?.points.orEmpty().size >= LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            face.getContour(com.google.mlkit.vision.face.FaceContour.RIGHT_EYE)?.points.orEmpty().size >= LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS
    }
    val completePairCount = faces.count { face ->
        face.getContour(com.google.mlkit.vision.face.FaceContour.LEFT_EYE)?.points.orEmpty().size >= LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            face.getContour(com.google.mlkit.vision.face.FaceContour.RIGHT_EYE)?.points.orEmpty().size >= LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS
    }
    val eligibleRolls = validation.acceptedIndexes.mapNotNull { index ->
        val face = faces[index]
        val hasPair =
            face.getContour(com.google.mlkit.vision.face.FaceContour.LEFT_EYE)?.points.orEmpty().size >= LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            face.getContour(com.google.mlkit.vision.face.FaceContour.RIGHT_EYE)?.points.orEmpty().size >= LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS
        if (hasPair) kotlin.math.abs(normalizeLiveRoll(face.headEulerAngleZ)) else null
    }
    val minimumRoll = eligibleRolls.minOrNull() ?: Float.POSITIVE_INFINITY
    val contourPoints = faces.sumOf { face ->
        face.getContour(com.google.mlkit.vision.face.FaceContour.LEFT_EYE)?.points.orEmpty().size +
            face.getContour(com.google.mlkit.vision.face.FaceContour.RIGHT_EYE)?.points.orEmpty().size
    }
    val uprightScore = if (minimumRoll.isFinite()) ((180f - minimumRoll).coerceAtLeast(0f) * 1000f).toLong() else 0L
    val score = eligibleComplete * 1_000_000L +
        validation.acceptedIndexes.size * 100_000L +
        completePairCount * 10_000L +
        faces.size * 1_000L + uprightScore + contourPoints
    val mappedBoxes = faces.map { face ->
        mapLiveRectToOriginal(face.boundingBox, normalizedRotation, sourceWidth, sourceHeight)
    }
    return LiveDetectionCandidate(
        faces, normalizedRotation, sourceWidth, sourceHeight, validation,
        mappedBoxes, eligibleComplete, minimumRoll, score
    )
}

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
    var lightingCondition by rememberSaveable { mutableStateOf(SampleLightingCondition.OTHER) }
    var captureLightingCondition by rememberSaveable { mutableStateOf(SampleLightingCondition.OTHER) }
    val captureRequested = remember { AtomicBoolean(false) }
    val requestedLighting = remember { AtomicReference(SampleLightingCondition.OTHER) }
    var liveFrame by remember { mutableStateOf<Bitmap?>(null) }
    var liveFaceOverlays by remember { mutableStateOf(emptyList<LiveFaceOverlay>()) }
    var liveEyeCrops by remember { mutableStateOf<Pair<Bitmap?, Bitmap?>?>(null) }
    var liveDiagnostic by remember { mutableStateOf("等待实验页摄像头分析帧与 ML Kit 结果……") }
    var cameraReady by remember { mutableStateOf(false) }
    var capturing by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("") }
    var confirmClear by remember { mutableStateOf(false) }
    var confirmDeleteSample by remember { mutableStateOf(false) }
    var comparing by remember { mutableStateOf(false) }
    var comparisonResult by remember { mutableStateOf<RecognitionExperimentRun?>(null) }
    val scope = rememberCoroutineScope()
    val selectedSample = samples.firstOrNull { it.id == selectedId } ?: samples.firstOrNull()
    var samplePreview by remember { mutableStateOf<Bitmap?>(null) }
    var showComparisonDetails by rememberSaveable { mutableStateOf(false) }
    var showEnhancementComparison by rememberSaveable { mutableStateOf(false) }
    var showLiveDiagnostics by rememberSaveable { mutableStateOf(false) }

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
        // Slight edge tolerance is limited to the experiment page; production keeps the default strict validation.
        val faceValidationEngine = FaceValidationEngine(minimumVisibleAreaRatio = 0.45f)
        // Separate temporal tracks; each is re-anchored only by its own ML Kit eye contour.
        val leftEyeTracker = ContourBoundEyeTracker()
        val rightEyeTracker = ContourBoundEyeTracker()
        var previousTargetIndex: Int? = null
        val lastPreviewUpdate = AtomicLong(0L)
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

        if (cameraGranted && !protectionRunning) {
            // Only initialize ML Kit when camera use is actually permitted.
            // A detector initialization failure must be shown in the page, not crash navigation.
            detector = try {
                FaceDetection.getClient(
                    FaceDetectorOptions.Builder()
                        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                        .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                        .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                        .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                        .build()
                )
            } catch (error: Exception) {
                status = "人脸识别器初始化失败：" + error.javaClass.simpleName + "：" +
                    (error.message ?: "未知错误")
                liveDiagnostic = status
                null
            }
            val activeDetector = detector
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
                        val now = android.os.SystemClock.elapsedRealtime()
                        val shouldCreateBitmap = captureRequested.get() || now - lastPreviewUpdate.get() >= 500L
                        val shouldUpdateOverlay = shouldCreateBitmap
                        var frameBitmap: Bitmap? = null
                        var savedSample: RecognitionExperimentSample? = null
                        var bitmapError: String? = null

                        if (shouldCreateBitmap) {
                            try {
                                val rawBitmap = proxy.toBitmap()
                                val orientedBitmap = rotateAnalysisFrame(rawBitmap, proxy.imageInfo.rotationDegrees)
                                if (orientedBitmap !== rawBitmap) rawBitmap.recycle()
                                lastPreviewUpdate.set(now)
                                if (captureRequested.compareAndSet(true, false)) {
                                    savedSample = store.registerAnalysisFrame(orientedBitmap, 0, requestedLighting.get())
                                }
                                frameBitmap = scaleExperimentPreview(orientedBitmap, 960)
                                if (frameBitmap !== orientedBitmap) orientedBitmap.recycle()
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
                            proxy.close()
                            ContextCompat.getMainExecutor(activity).execute {
                                if (!disposed.get()) liveDiagnostic = "ImageProxy.image=null；本帧未送入 ML Kit"
                            }
                            return@setAnalyzer
                        }

                        inFlight.incrementAndGet()
                        try {
                            val task = activeDetector.process(InputImage.fromMediaImage(mediaImage, proxy.imageInfo.rotationDegrees))
                            val frameFinished = AtomicBoolean(false)
                            fun finishFrame() {
                                if (frameFinished.compareAndSet(false, true)) {
                                    proxy.close()
                                    inFlight.decrementAndGet()
                                    finishIfDrained()
                                }
                            }
                            fun publishCandidate(candidate: LiveDetectionCandidate, recoveryInfo: String) {
                                val validation = candidate.validation
                                val mappedBoxes = candidate.mappedBoxes
                                val candidateWidth = if (candidate.rotationDegrees == 90 || candidate.rotationDegrees == 270) candidate.sourceHeight else candidate.sourceWidth
                                val candidateHeight = if (candidate.rotationDegrees == 90 || candidate.rotationDegrees == 270) candidate.sourceWidth else candidate.sourceHeight
                                // Establish one shared pose frame from both complete eye contours first.
                                // Each local eye ROI is then projected using that common bilateral axis.
                                val bilateralRegions = candidate.faces.map { face ->
                                    val leftPoints = face.getContour(com.google.mlkit.vision.face.FaceContour.LEFT_EYE)
                                        ?.points.orEmpty().map { MlKitFacePoint(it.x, it.y) }
                                    val rightPoints = face.getContour(com.google.mlkit.vision.face.FaceContour.RIGHT_EYE)
                                        ?.points.orEmpty().map { MlKitFacePoint(it.x, it.y) }
                                    bilateralEyePoseRegion(
                                        candidateWidth, candidateHeight, leftPoints, rightPoints,
                                        face.headEulerAngleZ
                                    )
                                }
                                val eyeRegions = candidate.faces.mapIndexed { index, face ->
                                    fun region(type: Int): OrientedRegion? {
                                        val points = face.getContour(type)?.points.orEmpty().map { MlKitFacePoint(it.x, it.y) }
                                        return eyeContourRegion(
                                            candidateWidth, candidateHeight, points,
                                            face.headEulerAngleX, face.headEulerAngleY, face.headEulerAngleZ
                                        )
                                    }
                                    val bilateral = bilateralRegions[index]
                                    val left = region(com.google.mlkit.vision.face.FaceContour.LEFT_EYE)
                                    val right = region(com.google.mlkit.vision.face.FaceContour.RIGHT_EYE)
                                    (left.takeIf { isEyeRegionConsistentWithBilateralPose(it, bilateral) }) to
                                        (right.takeIf { isEyeRegionConsistentWithBilateralPose(it, bilateral) })
                                }
                                // Show only the selected, validated face and that face's two eye contours.
                                val targetIndex = faceValidationEngine.targetIndexForFrameBoxes(
                                    mappedBoxes, validation.acceptedIndexes
                                )
                                val target = targetIndex?.let { candidate.faces.getOrNull(it) }
                                if (targetIndex != previousTargetIndex) {
                                    leftEyeTracker.reset()
                                    rightEyeTracker.reset()
                                    previousTargetIndex = targetIndex
                                }
                                val overlayFaces = candidate.faces.mapIndexedNotNull { index, face ->
                                    if (index != targetIndex) return@mapIndexedNotNull null
                                    fun mapPointsToOverlay(points: List<Pair<Float, Float>>): LiveEyeOverlay? {
                                        if (points.size < 4) return null
                                        val mapped = points.map { point ->
                                            mapLivePointToOriginal(point.first, point.second, candidate.rotationDegrees, candidate.sourceWidth, candidate.sourceHeight)
                                        }
                                        val minX = mapped.minOf { it.first }.coerceIn(0f, candidate.sourceWidth.toFloat())
                                        val maxX = mapped.maxOf { it.first }.coerceIn(0f, candidate.sourceWidth.toFloat())
                                        val minY = mapped.minOf { it.second }.coerceIn(0f, candidate.sourceHeight.toFloat())
                                        val maxY = mapped.maxOf { it.second }.coerceIn(0f, candidate.sourceHeight.toFloat())
                                        if (maxX - minX < 2f || maxY - minY < 2f) return null
                                        return LiveEyeOverlay(
                                            minX / candidate.sourceWidth, minY / candidate.sourceHeight,
                                            maxX / candidate.sourceWidth, maxY / candidate.sourceHeight,
                                            mapped.map { (x, y) -> x / candidate.sourceWidth to y / candidate.sourceHeight }
                                        )
                                    }
                                    fun eyeBounds(type: Int): LiveEyeOverlay? {
                                        val points = face.getContour(type)?.points.orEmpty()
                                        if (points.size < LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS) return null
                                        return mapPointsToOverlay(points.map { it.x to it.y })
                                    }
                                    fun trackedEyeBox(points: List<android.graphics.PointF>, tracker: ContourBoundEyeTracker): LiveEyeOverlay? {
                                        val tracked = tracker.update(points.map { MlKitFacePoint(it.x, it.y) }) ?: return null
                                        val corners = listOf(
                                            tracked.centerX - tracked.halfWidth to tracked.centerY - tracked.halfHeight,
                                            tracked.centerX + tracked.halfWidth to tracked.centerY - tracked.halfHeight,
                                            tracked.centerX + tracked.halfWidth to tracked.centerY + tracked.halfHeight,
                                            tracked.centerX - tracked.halfWidth to tracked.centerY + tracked.halfHeight
                                        )
                                        return mapPointsToOverlay(corners)
                                    }
                                    fun poseEyeRegion(region: OrientedRegion?): LiveEyeOverlay? =
                                        region?.let { mapPointsToOverlay(it.corners.map { p -> p.x to p.y }) }
                                    val box = mappedBoxes[index]
                                    LiveFaceOverlay(
                                        box.left.toFloat() / candidate.sourceWidth,
                                        box.top.toFloat() / candidate.sourceHeight,
                                        box.right.toFloat() / candidate.sourceWidth,
                                        box.bottom.toFloat() / candidate.sourceHeight,
                                        normalizeLiveRoll(face.headEulerAngleZ + candidate.rotationDegrees.toFloat()),
                                        index in validation.acceptedIndexes,
                                        eyeBounds(com.google.mlkit.vision.face.FaceContour.LEFT_EYE),
                                        eyeBounds(com.google.mlkit.vision.face.FaceContour.RIGHT_EYE),
                                        if (index == targetIndex) trackedEyeBox(
                                            face.getContour(com.google.mlkit.vision.face.FaceContour.LEFT_EYE)?.points.orEmpty(),
                                            leftEyeTracker
                                        ) else null,
                                        if (index == targetIndex) trackedEyeBox(
                                            face.getContour(com.google.mlkit.vision.face.FaceContour.RIGHT_EYE)?.points.orEmpty(),
                                            rightEyeTracker
                                        ) else null,
                                        poseEyeRegion(eyeRegions[index].first),
                                        poseEyeRegion(eyeRegions[index].second),
                                        poseEyeRegion(bilateralRegions[index])
                                    )
                                }
                                // Build 1002's independent per-eye pose crops from this exact preview frame.
                                // This is experiment-only; no sleep/production decision path is changed.
                                var leftEyeCrop: Bitmap? = null
                                var rightEyeCrop: Bitmap? = null
                                var cropGeometryDiagnostic = "无当前帧预览图或未锁定目标"
                                val previewFrame = frameBitmap
                                if (previewFrame != null && target != null && targetIndex != null) {
                                    val candidatePreview = rotateAnalysisFrame(previewFrame, candidate.rotationDegrees)
                                    try {
                                        val scaleX = candidatePreview.width / candidateWidth.toFloat()
                                        val scaleY = candidatePreview.height / candidateHeight.toFloat()
                                        fun scaleRegion(region: OrientedRegion?): OrientedRegion? {
                                            if (region == null) return null
                                            return region.copy(
                                                centerX = region.centerX * scaleX,
                                                centerY = region.centerY * scaleY,
                                                width = region.width * scaleX,
                                                height = region.height * scaleY,
                                                corners = region.corners.map { p -> android.graphics.PointF(p.x * scaleX, p.y * scaleY) }
                                            )
                                        }
                                        val regions = eyeRegions[targetIndex]
                                        val leftRegion = scaleRegion(regions.first)
                                        val rightRegion = scaleRegion(regions.second)
                                        leftEyeCrop = leftRegion?.let { cropOrientedRegion(candidatePreview, it) }
                                        rightEyeCrop = rightRegion?.let { cropOrientedRegion(candidatePreview, it) }
                                        fun describe(label: String, region: OrientedRegion?, crop: Bitmap?): String {
                                            if (region == null) return "${label}: ROI无效"
                                            val detectorX = region.centerX / scaleX
                                            val detectorY = region.centerY / scaleY
                                            val original = mapLivePointToOriginal(detectorX, detectorY, candidate.rotationDegrees, candidate.sourceWidth, candidate.sourceHeight)
                                            return "${label}: 检测中心=(${String.format(Locale.US, "%.1f", detectorX)},${String.format(Locale.US, "%.1f", detectorY)})" +
                                                "；原图中心=(${String.format(Locale.US, "%.1f", original.first)},${String.format(Locale.US, "%.1f", original.second)})" +
                                                "；裁剪=${crop?.width ?: 0}×${crop?.height ?: 0}"
                                        }
                                        cropGeometryDiagnostic = describe("左眼", leftRegion, leftEyeCrop) + "；" + describe("右眼", rightRegion, rightEyeCrop)
                                    } finally {
                                        if (candidatePreview !== previewFrame && !candidatePreview.isRecycled) candidatePreview.recycle()
                                    }
                                }
                                val left = target?.leftEyeOpenProbability?.let {
                                    String.format(Locale.US, "%.2f", it)
                                } ?: "无法判断"
                                val right = target?.rightEyeOpenProbability?.let {
                                    String.format(Locale.US, "%.2f", it)
                                } ?: "无法判断"
                                val validationDetails = if (validation.candidates.isEmpty()) {
                                    "无检测人脸"
                                } else {
                                    validation.candidates.joinToString("\n") { item ->
                                        val faceName = "Face ${item.index + 1}"
                                        if (item.accepted) faceName + "：通过"
                                        else {
                                            val reason = when (item.rejectionReason) {
                                                "face_too_small" -> "人脸框宽度不足"
                                                "face_bounds_outside_image", "face_bounds_exceed_image" -> "可见面积不足45%或超出边界"
                                                "invalid_face_bounds" -> "人脸框尺寸无效"
                                                "invalid_frame_dimensions" -> "图像尺寸无效"
                                                else -> item.rejectionReason ?: "未通过校验"
                                            }
                                            faceName + "：未通过（" + reason + "）"
                                        }
                                    }
                                }
                                val rejectedCount = validation.candidates.size - validation.acceptedIndexes.size
                                val diagnostic = "实验页实时 ML Kit 输入：ImageProxy.mediaImage（首轮同一帧）" +
                                    "\n屏幕方向配置值：" + deviceOrientation + "；方向传感器角度：" + sensorOrientation +
                                    "°；CameraX targetRotation：" + targetRotation +
                                    "\n原始帧：" + proxy.width + "×" + proxy.height +
                                    "；rotationDegrees：" + proxy.imageInfo.rotationDegrees + "°；原始正向尺寸：" +
                                    candidate.sourceWidth + "×" + candidate.sourceHeight +
                                    "\n恢复评估：" + recoveryInfo +
                                    "\n当前采用旋转：" + candidate.rotationDegrees + "°；候选质量分：" +
                                    candidate.qualityScore + "；合格完整双眼人脸：" +
                                    candidate.eligibleCompletePairCount +
                                    "\nML Kit 人脸：" + candidate.faces.size +
                                    "；通过5%宽度/45%可见面积校验：" + validation.acceptedIndexes.size +
                                    "；未通过：" + rejectedCount +
                                    "\n人脸框校验明细：\n" + validationDetails +
                                    "\n稳定目标脸：" + (if (target != null) "已锁定（Face " + (targetIndex!! + 1) + "）" else "尚未锁定/无法唯一确定") +
                                    "\n目标左眼概率：" + left + "；右眼概率：" + right +
                                    "\n眼部坐标/裁剪核对：" + cropGeometryDiagnostic +
                                    "\n睁眼阈值：0.25；本改动仅影响实验页实时检测与显示"
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) {
                                        liveDiagnostic = diagnostic
                                        liveFaceOverlays = overlayFaces
                                        // Keep both crop slots present even when one or both eyes are temporarily unavailable.
                                        liveEyeCrops = leftEyeCrop to rightEyeCrop
                                    }
                                }
                                finishFrame()
                            }

                            task.addOnSuccessListener(analysisExecutor!!) { faces ->
                                val rotation = proxy.imageInfo.rotationDegrees
                                val sourceWidth = if (rotation == 90 || rotation == 270) proxy.height else proxy.width
                                val sourceHeight = if (rotation == 90 || rotation == 270) proxy.width else proxy.height
                                try {
                                    val first = createLiveDetectionCandidate(
                                        faces, 0, sourceWidth, sourceHeight, faceValidationEngine
                                    )
                                    val needsRecovery = !first.hasEligibleCompletePair ||
                                        first.minimumEligibleRoll >= LIVE_ROLL_RECOVERY_THRESHOLD_DEGREES
                                    if (!needsRecovery) {
                                        publishCandidate(first, "首轮已有合格双眼轮廓且 roll < 35°，不启动旋转恢复")
                                    } else {
                                        val rawBitmap = proxy.toBitmap()
                                        val uprightBitmap = rotateAnalysisFrame(rawBitmap, rotation)
                                        if (uprightBitmap !== rawBitmap) rawBitmap.recycle()
                                        val rotations = listOf(90, 270, 180)
                                        var best = first
                                        var rotationIndex = 0
                                        val recoveryErrors = mutableListOf<String>()
                                        lateinit var tryNextRotation: () -> Unit
                                        tryNextRotation = {
                                            if (rotationIndex >= rotations.size || best.isRecovered) {
                                                val reason = if (best.isRecovered) {
                                                    "首轮未满足双眼/姿态条件；旋转尝试后找到合格双眼且 roll < 35°"
                                                } else {
                                                    "已尝试90°/270°/180°；未找到 roll < 35° 的合格完整双眼结果，采用质量评分最高候选"
                                                }
                                                val details = reason + "；恢复异常：" +
                                                    if (recoveryErrors.isEmpty()) "无" else recoveryErrors.joinToString()
                                                if (!uprightBitmap.isRecycled) uprightBitmap.recycle()
                                                publishCandidate(best, details)
                                            } else {
                                                val degrees = rotations[rotationIndex++]
                                                val rotatedBitmap = rotateAnalysisFrame(uprightBitmap, degrees)
                                                val rotatedTask = activeDetector.process(InputImage.fromBitmap(rotatedBitmap, 0))
                                                rotatedTask.addOnSuccessListener(analysisExecutor!!) { rotatedFaces ->
                                                    try {
                                                        val candidate = createLiveDetectionCandidate(
                                                            rotatedFaces, degrees, sourceWidth, sourceHeight,
                                                            faceValidationEngine
                                                        )
                                                        if (candidate.qualityScore > best.qualityScore) best = candidate
                                                        if (candidate.isRecovered) best = candidate
                                                    } catch (error: Exception) {
                                                        recoveryErrors += "${degrees}°评分失败：${error.javaClass.simpleName}"
                                                    } finally {
                                                        if (rotatedBitmap !== uprightBitmap && !rotatedBitmap.isRecycled) {
                                                            rotatedBitmap.recycle()
                                                        }
                                                    }
                                                    tryNextRotation()
                                                }.addOnFailureListener(analysisExecutor!!) { error ->
                                                    recoveryErrors += "${degrees}°：${error.javaClass.simpleName}"
                                                    if (rotatedBitmap !== uprightBitmap && !rotatedBitmap.isRecycled) {
                                                        rotatedBitmap.recycle()
                                                    }
                                                    tryNextRotation()
                                                }
                                            }
                                        }
                                        tryNextRotation()
                                    }
                                } catch (error: Exception) {
                                    ContextCompat.getMainExecutor(activity).execute {
                                        if (!disposed.get()) liveDiagnostic =
                                            "ML Kit 旋转恢复失败，保留首轮结果：" +
                                            error.javaClass.simpleName + "：" + (error.message ?: "未知错误")
                                    }
                                    finishFrame()
                                }
                            }.addOnFailureListener(analysisExecutor!!) { error ->
                                val message = "ML Kit 检测失败：" + error.javaClass.simpleName +
                                    ": " + (error.message ?: "未知错误")
                                ContextCompat.getMainExecutor(activity).execute {
                                    if (!disposed.get()) liveDiagnostic = message
                                }
                                finishFrame()
                            }
                        } catch (error: Exception) {
                            proxy.close()
                            inFlight.decrementAndGet()
                            val message = "ML Kit 输入失败：" + error.javaClass.simpleName + ": " + (error.message ?: "未知错误")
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
            liveFaceOverlays = emptyList()
            liveEyeCrops = null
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
                        if (currentFrame != null) {
                            Box(Modifier.fillMaxWidth().height(300.dp)) {
                                Image(
                                    bitmap = currentFrame.asImageBitmap(),
                                    contentDescription = "摄像头实时分析帧预览",
                                    contentScale = ContentScale.Fit,
                                    modifier = Modifier.fillMaxSize()
                                )
                                LiveFaceOverlayCanvas(liveFaceOverlays, currentFrame.width, currentFrame.height, Modifier.fillMaxSize())
                            }
                        } else {
                            Box(
                                Modifier.fillMaxWidth().height(300.dp),
                                contentAlignment = Alignment.Center
                            ) { Text("正在获取摄像头分析帧……") }
                        }
                        Text("当前目标左右眼独立姿态裁剪（实际裁剪图）", style = MaterialTheme.typography.labelMedium)
                        val (leftCrop, rightCrop) = liveEyeCrops ?: (null to null)
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
                                Box(Modifier.fillMaxWidth().height(76.dp), contentAlignment = Alignment.Center) {
                                    if (leftCrop != null) Image(leftCrop.asImageBitmap(), contentDescription = "左眼姿态裁剪", contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
                                    else Text("等待左眼轮廓/裁剪", style = MaterialTheme.typography.bodySmall)
                                }
                                Text("左眼", style = MaterialTheme.typography.labelSmall)
                            }
                            Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
                                Box(Modifier.fillMaxWidth().height(76.dp), contentAlignment = Alignment.Center) {
                                    if (rightCrop != null) Image(rightCrop.asImageBitmap(), contentDescription = "右眼姿态裁剪", contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
                                    else Text("等待右眼轮廓/裁剪", style = MaterialTheme.typography.bodySmall)
                                }
                                Text("右眼", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                        TextButton(onClick = { showLiveDiagnostics = !showLiveDiagnostics }) { Text(if (showLiveDiagnostics) "收起实时诊断" else "查看实时诊断") }
                        if (showLiveDiagnostics) Text(liveDiagnostic, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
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
                    Text("${samples.size}/${RecognitionExperimentStore.MAX_SAMPLE_COUNT} 张", style = MaterialTheme.typography.labelLarge)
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
                    Text("核对光照环境，并按照片中的真实状态填写双眼；左右眼按被拍摄者自身左右区分，不按屏幕左右判断。不要按算法结果填写。")
                    LightingConditionPicker(lightingCondition) { lightingCondition = it }
                    EyeLabelPicker("左眼", leftLabel) { leftLabel = it }
                    EyeLabelPicker("右眼", rightLabel) { rightLabel = it }
                    Button(
                        onClick = {
                            runCatching {
                                store.saveLabels(selectedSample.id, leftLabel, rightLabel, lightingCondition)
                                scope.launch {
                                    samples = withContext(Dispatchers.IO) { store.listSamples() }
                                }
                                status = "人工标注已保存在本机。"
                            }.onFailure { status = "保存标注失败：${it.message}" }
                        },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("保存人工标注") }
                    Text("样本：${selectedSample.id}", style = MaterialTheme.typography.labelSmall)
                    OutlinedButton(
                        onClick = { confirmDeleteSample = true },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("删除当前样本") }
                    Button(
                        onClick = {
                            if (comparing) return@Button
                            comparing = true
                            comparisonResult = null
                            status = "正在对当前样本运行识别对比……"
                            scope.launch {
                                try {
                                    val result = withContext(Dispatchers.Default) {
                                        RecognitionExperimentRunner.run(activity.applicationContext, selectedSample)
                                    }
                                    comparisonResult = result
                                    status = "识别对照完成。结果仅供实验分析，不作为睡眠判断。"
                                } catch (cancelled: CancellationException) {
                                    throw cancelled
                                } catch (error: Exception) {
                                    status = "识别对照失败：${error.message ?: error.javaClass.simpleName}"
                                } finally {
                                    comparing = false
                                }
                            }
                        },
                        enabled = selectedSample.annotated && !comparing,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        if (comparing) CircularProgressIndicator(Modifier.size(18.dp))
                        else Text("开始识别对比")
                    }
                    if (!selectedSample.annotated) {
                        Text(
                            "请先保存左右眼人工标注，才能运行准确率对照。",
                            color = MaterialTheme.colorScheme.error,
                            style = MaterialTheme.typography.bodySmall
                        )
                    }

                    comparisonResult?.let { result ->
                        val primary = result.paths.firstOrNull()
                        Card(Modifier.fillMaxWidth()) {
                            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                                Text("识别对比", style = MaterialTheme.typography.titleMedium)
                                Text("样本 ${result.sampleId} · ${result.lightingCondition.displayName}")
                                if (primary == null) Text("没有可显示的识别结果。", color = MaterialTheme.colorScheme.error)
                                else {
                                    Text("原始样本", style = MaterialTheme.typography.titleSmall)
                                    Image(bitmap = primary.visualizationBitmap.asImageBitmap(), contentDescription = "原始样本人脸与双眼区域", contentScale = ContentScale.Fit, modifier = Modifier.fillMaxWidth().height(210.dp))
                                    if (primary.detectionError != null) Text("检测失败：${primary.detectionError}", color = MaterialTheme.colorScheme.error)
                                    primary.detectionWarning?.let { Text("恢复过程提示：$it", color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall) }
                                    if (primary.detectionError == null && primary.faceObservations.isEmpty()) Text("没有检测到可处理的人脸。")
                                    else primary.faceObservations.forEach { face ->
                                        Text("人脸 #${face.faceIndex}：左眼 ${eyeStateText(face.leftEye?.state)} · 右眼 ${eyeStateText(face.rightEye?.state)}")
                                        EyeModelInputComparison("左眼模型输入", face.leftEye)
                                        EyeModelInputComparison("右眼模型输入", face.rightEye)
                                        if (primary.faceObservations.size == 1) Text("与人工标注对照：左眼 ${accuracyText(primary.leftEyeCorrect)} · 右眼 ${accuracyText(primary.rightEyeCorrect)}", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                                    }
                                    TextButton(onClick = { showComparisonDetails = !showComparisonDetails }) { Text(if (showComparisonDetails) "收起技术详情" else "查看技术详情") }
                                    if (showComparisonDetails) primary.faceObservations.forEach { face ->
                                        Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                                            Text("人脸 #${face.faceIndex} · Euler X/Y/Z：${String.format(Locale.US, "%.1f/%.1f/%.1f°", face.eulerX, face.eulerY, face.eulerZ)}")
                                            Text("左眼 OCEC-S：原始 ${probabilityText(face.leftEye?.rawOpenProbability)} · Z ${probabilityText(face.leftEye?.rollCorrectedOpenProbability)} · XYZ ${probabilityText(face.leftEye?.poseCorrectedOpenProbability)}")
                                            Text("右眼 OCEC-S：原始 ${probabilityText(face.rightEye?.rawOpenProbability)} · Z ${probabilityText(face.rightEye?.rollCorrectedOpenProbability)} · XYZ ${probabilityText(face.rightEye?.poseCorrectedOpenProbability)}")
                                            Text("ML Kit：左眼 ${nativeMlKitEyeState(face.leftEye?.mlKitOpenProbability)} · 右眼 ${nativeMlKitEyeState(face.rightEye?.mlKitOpenProbability)}")
                                            Text("左眼 ROI：${face.leftEyeRegion?.let { String.format(Locale.US, "%.3f,%.3f–%.3f,%.3f", it.left, it.top, it.right, it.bottom) } ?: "不可用"}；右眼 ROI：${face.rightEyeRegion?.let { String.format(Locale.US, "%.3f,%.3f–%.3f,%.3f", it.left, it.top, it.right, it.bottom) } ?: "不可用"}")
                                            Text(face.postureCorrection)
                                        }
                                    }
                                    if (showComparisonDetails) {
                                        Text("检测人脸：${primary.faceCount ?: 0} · 达到5%尺寸：${primary.eligibleFaceCount ?: 0}")
                                        Text("处理耗时：${primary.inferenceNanos / 1_000_000} ms")
                                    }
                                }
                                if (result.paths.size > 1) {
                                    TextButton(onClick = { showEnhancementComparison = !showEnhancementComparison }) { Text(if (showEnhancementComparison) "收起图像增强对照" else "展开图像增强对照（Gamma/CLAHE、软件 EV）") }
                                    if (showEnhancementComparison) result.paths.drop(1).forEach { path ->
                                        Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                                            Text(path.pathName, style = MaterialTheme.typography.titleSmall)
                                            Image(bitmap = path.visualizationBitmap.asImageBitmap(), contentDescription = path.pathName, contentScale = ContentScale.Fit, modifier = Modifier.fillMaxWidth().height(170.dp))
                                            if (path.detectionError != null) Text("检测失败：${path.detectionError}", color = MaterialTheme.colorScheme.error)
                                            path.detectionWarning?.let { Text("恢复过程提示：$it", color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall) }
                                            if (path.detectionError == null) {
                                                path.faceObservations.forEach { face -> Text("人脸 #${face.faceIndex}：左眼 ${eyeStateText(face.leftEye?.state)} · 右眼 ${eyeStateText(face.rightEye?.state)}") }
                                                if (path.faceObservations.size == 1) Text("人工标注对照：左眼 ${accuracyText(path.leftEyeCorrect)} · 右眼 ${accuracyText(path.rightEyeCorrect)}")
                                            }
                                        }
                                    }
                                }
                                Text("说明：主区域只看原始样本的眼部判断；图像增强路径单独折叠。UNKNOWN 不计为正确或错误，ML Kit 概率仅作辅助对照，不替代 OCEC-S。", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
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
            "实验仅在本机运行。主结果展示 OCEC-S 三种实际模型输入图及对应判断；ML Kit 仅作辅助对照，图像增强实验另行折叠，不进入正式睡眠判断。",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
    }

    if (confirmDeleteSample && selectedSample != null) {
        AlertDialog(
            onDismissRequest = { confirmDeleteSample = false },
            title = { Text("删除当前实验样本？") },
            text = { Text("只删除这张照片及其人工标注，不影响其他样本。") },
            confirmButton = {
                TextButton(onClick = {
                    val deleted = store.deleteSample(selectedSample.id)
                    if (deleted) {
                        comparisonResult = null
                        samplePreview = null
                        selectedId = null
                        samples = store.listSamples()
                        status = "已删除样本：${selectedSample.id}"
                    } else {
                        status = "删除失败：样本文件无法删除。"
                    }
                    confirmDeleteSample = false
                }) { Text("删除") }
            },
            dismissButton = {
                TextButton(onClick = { confirmDeleteSample = false }) { Text("取消") }
            }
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

private fun modelInputResultText(probability: Float?): String = when {
    probability == null || !probability.isFinite() -> "无结果"
    probability >= 0.18f -> "睁眼 · ${String.format(Locale.US, "%.2f", probability)}"
    else -> "闭眼 · ${String.format(Locale.US, "%.2f", probability)}"
}

@Composable
private fun EyeModelInputComparison(title: String, eye: PairedEyeObservation?) {
    if (eye == null) return
    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        Text(title + "（实际送入模型的 40×24 图像）", style = MaterialTheme.typography.labelSmall)
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            listOf(
                Triple("原始", eye.rawModelInput, eye.rawOpenProbability),
                Triple("仅 Z", eye.rollModelInput, eye.rollCorrectedOpenProbability),
                Triple("XYZ", eye.poseModelInput, eye.poseCorrectedOpenProbability)
            ).forEach { (label, bitmap, probability) ->
                Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
                    if (bitmap != null) {
                        Image(bitmap = bitmap.asImageBitmap(), contentDescription = "$title $label", contentScale = ContentScale.FillBounds, modifier = Modifier.fillMaxWidth().height(42.dp))
                    } else {
                        Box(Modifier.fillMaxWidth().height(42.dp), contentAlignment = Alignment.Center) {
                            Text("无图", style = MaterialTheme.typography.labelSmall)
                        }
                    }
                    Text(label, style = MaterialTheme.typography.labelSmall)
                    Text(modelInputResultText(probability), style = MaterialTheme.typography.labelSmall)
                }
            }
        }
    }
}

private fun nativeMlKitEyeState(probability: Float?): String = when {
    probability == null || !probability.isFinite() || probability !in 0f..1f -> "UNKNOWN（未提供概率）"
    probability >= 0.65f -> "OPEN（睁开）"
    probability <= 0.35f -> "CLOSED（闭合）"
    else -> "UNKNOWN（中间区间）"
}

private fun eyeStateText(value: PairedEyeState?): String = when (value) {
    PairedEyeState.OPEN -> "睁开"
    PairedEyeState.CLOSED -> "闭合"
    PairedEyeState.UNKNOWN, null -> "无法判断"
}

private fun probabilityText(value: Float?): String = value?.let { String.format(Locale.US, "%.3f", it) } ?: "无结果"

private fun accuracyText(value: Boolean?): String = when (value) {
    true -> "正确"
    false -> "错误"
    null -> "未判定"
}



@Composable
private fun LiveFaceOverlayCanvas(faces: List<LiveFaceOverlay>, frameWidth: Int, frameHeight: Int, modifier: Modifier = Modifier) {
    Canvas(modifier) {
        if (faces.isEmpty() || size.width <= 0f || size.height <= 0f) return@Canvas
        if (frameWidth <= 0 || frameHeight <= 0) return@Canvas
        val canvas = drawContext.canvas.nativeCanvas
        val fitScale = minOf(size.width / frameWidth, size.height / frameHeight)
        val offsetX = (size.width - frameWidth * fitScale) * 0.5f
        val offsetY = (size.height - frameHeight * fitScale) * 0.5f
        val viewportSave = canvas.save()
        canvas.translate(offsetX, offsetY)
        canvas.scale(fitScale, fitScale)
        val facePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 2.5f }
        val eyePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 2f }
        faces.forEach { face ->
            val rect = RectF(face.left * frameWidth, face.top * frameHeight, face.right * frameWidth, face.bottom * frameHeight)
            facePaint.color = if (face.accepted) android.graphics.Color.GREEN else android.graphics.Color.RED
            canvas.save()
            canvas.rotate(face.rotationDegrees, rect.centerX(), rect.centerY())
            canvas.drawRect(rect, facePaint)
            canvas.restore()
            fun eye(roi: LiveEyeOverlay?, color: Int) {
                if (roi == null) return
                eyePaint.color = color
                val eyeRect = RectF(roi.left * frameWidth, roi.top * frameHeight, roi.right * frameWidth, roi.bottom * frameHeight)
                canvas.drawRect(eyeRect, eyePaint)
                if (roi.contour.size >= 3) {
                    val path = android.graphics.Path().apply {
                        moveTo(roi.contour.first().first * frameWidth, roi.contour.first().second * frameHeight)
                        roi.contour.drop(1).forEach { point -> lineTo(point.first * frameWidth, point.second * frameHeight) }
                        close()
                    }
                    canvas.drawPath(path, eyePaint)
                }
            }
            eye(face.leftEye, android.graphics.Color.CYAN)
            eye(face.rightEye, android.graphics.Color.YELLOW)
            fun poseRegion(roi: LiveEyeOverlay?, color: Int, width: Float = 2f) {
                if (roi == null || roi.contour.size != 4) return
                eyePaint.color = color
                eyePaint.strokeWidth = width
                val path = android.graphics.Path().apply {
                    moveTo(roi.contour.first().first * frameWidth, roi.contour.first().second * frameHeight)
                    roi.contour.drop(1).forEach { point -> lineTo(point.first * frameWidth, point.second * frameHeight) }
                    close()
                }
                canvas.drawPath(path, eyePaint)
            }
            // Cyan outline shows the shared bilateral pose frame used by both local eye ROIs.
            poseRegion(face.bilateralEyePoseRegion, android.graphics.Color.CYAN, 3f)
            // Inner magenta boxes visualize the independently tracked eye areas, strictly inside contours.
            poseRegion(face.leftEyePoseRegion, android.graphics.Color.GREEN)
            poseRegion(face.rightEyePoseRegion, android.graphics.Color.RED)
            poseRegion(face.leftEyeTrackedBox, android.graphics.Color.MAGENTA, 3f)
            poseRegion(face.rightEyeTrackedBox, android.graphics.Color.MAGENTA, 3f)
        }
        canvas.restoreToCount(viewportSave)
    }
}

private fun scaleExperimentPreview(source: Bitmap, maxDimension: Int): Bitmap {
    val largest = maxOf(source.width, source.height)
    if (largest <= maxDimension) return source
    val scale = maxDimension.toFloat() / largest
    val width = (source.width * scale).toInt().coerceAtLeast(1)
    val height = (source.height * scale).toInt().coerceAtLeast(1)
    return Bitmap.createScaledBitmap(source, width, height, true)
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
