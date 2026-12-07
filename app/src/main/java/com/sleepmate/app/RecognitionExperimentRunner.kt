package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.sqrt
import kotlin.math.roundToInt

internal enum class PairedEyeState { OPEN, CLOSED, UNKNOWN }

internal data class PairedEyeObservation(
    val state: PairedEyeState,
    val openProbability: Float? = null
)

internal data class NormalizedFaceBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
)

internal data class PairedFaceObservation(
    val frameId: Long,
    val faceDetected: Boolean,
    val faceBox: NormalizedFaceBox?,
    val leftEye: PairedEyeObservation?,
    val rightEye: PairedEyeObservation?,
    val valid: Boolean,
    val leftEyeRegion: NormalizedFaceBox? = null,
    val rightEyeRegion: NormalizedFaceBox? = null,
    val postureCorrection: String = "未校正"
)

internal data class RecognitionPathResult(
    val pathName: String,
    val bitmap: Bitmap,
    val observation: PairedFaceObservation,
    val faceCount: Int?,
    val eligibleFaceCount: Int?,
    val detectionError: String?,
    val enhancementNanos: Long,
    val inferenceNanos: Long,
    val meanLuma: Float,
    val standardDeviation: Float,
    val highlightClipRatio: Float,
    val leftEyeCorrect: Boolean?,
    val rightEyeCorrect: Boolean?,
    val postureCorrection: String
)

internal data class RecognitionExperimentRun(
    val sampleId: String,
    val lightingCondition: SampleLightingCondition,
    val paths: List<RecognitionPathResult>
)

private data class FaceDetectionRun(
    val observation: PairedFaceObservation,
    val elapsedNanos: Long,
    val detectedFaceCount: Int?,
    val eligibleFaceCount: Int?,
    val errorMessage: String? = null,
    val postureCorrection: String = "未校正"
)

private data class PreparedPath(
    val name: String,
    val bitmap: Bitmap,
    val lumaPixels: ByteArray,
    val enhancementNanos: Long
)

private data class PixelStatistics(
    val mean: Float,
    val standardDeviation: Float,
    val highlightClipRatio: Float
)

internal object RecognitionExperimentRunner {
    private const val EYE_OPEN_THRESHOLD = 0.25f
    private const val MAX_ANALYSIS_DIMENSION = 1280
    private const val SOFTWARE_EV_STOPS = 1.0

    private val detectorOptions by lazy {
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .build()
    }

    suspend fun run(sample: RecognitionExperimentSample): RecognitionExperimentRun {
        require(sample.annotated) { "请先保存左右眼人工标注，再运行识别对照。" }
        val decoded = BitmapFactory.decodeFile(sample.imageFile.absolutePath)
            ?: throw IllegalStateException("无法解码样本照片")
        val oriented = rotateBitmap(decoded, sample.rotationDegrees)
        if (oriented !== decoded) decoded.recycle()

        val analysisBitmap = scaleForAnalysis(oriented, MAX_ANALYSIS_DIMENSION)
        val outputBitmaps = mutableListOf<Bitmap>()
        try {
            val width = analysisBitmap.width
            val height = analysisBitmap.height
            val frameId = sample.capturedAtMillis
            val config = LowLightEnhancementConfig(
                enableClahe = true,
                enableBilateral = false,
                enableTemporalDenoise = false
            )

            val paths = mutableListOf<PreparedPath>()
            paths += PreparedPath(
                "A 原始彩色图",
                requireNotNull(analysisBitmap.copy(Bitmap.Config.ARGB_8888, false)),
                toLumaPixels(analysisBitmap),
                0L
            )
            outputBitmaps += paths.last().bitmap

            run {
                val started = System.nanoTime()
                val enhanced = enhanceColorLuma(analysisBitmap, frameId, config)
                paths += PreparedPath(
                    "B Gamma + CLAHE",
                    enhanced,
                    toLumaPixels(enhanced),
                    System.nanoTime() - started
                )
                outputBitmaps += enhanced
            }

            run {
                val started = System.nanoTime()
                val evBitmap = applySoftwareEvColor(analysisBitmap, SOFTWARE_EV_STOPS)
                paths += PreparedPath(
                    "C 软件 EV +1",
                    evBitmap,
                    toLumaPixels(evBitmap),
                    System.nanoTime() - started
                )
                outputBitmaps += evBitmap
            }

            run {
                val started = System.nanoTime()
                val evBitmap = applySoftwareEvColor(analysisBitmap, SOFTWARE_EV_STOPS)
                val enhanced = try {
                    enhanceColorLuma(evBitmap, frameId, config)
                } finally {
                    evBitmap.recycle()
                }
                paths += PreparedPath(
                    "D 软件 EV +1 → Gamma + CLAHE",
                    enhanced,
                    toLumaPixels(enhanced),
                    System.nanoTime() - started
                )
                outputBitmaps += enhanced
            }

            val results = mutableListOf<RecognitionPathResult>()
            for (path in paths) {
                val detection = detect(path.bitmap, frameId)
                val stats = statistics(path.lumaPixels)
                results += RecognitionPathResult(
                    pathName = path.name,
                    bitmap = path.bitmap,
                    observation = detection.observation,
                    faceCount = detection.detectedFaceCount,
                    eligibleFaceCount = detection.eligibleFaceCount,
                    detectionError = detection.errorMessage,
                    enhancementNanos = path.enhancementNanos,
                    inferenceNanos = detection.elapsedNanos,
                    meanLuma = stats.mean,
                    standardDeviation = stats.standardDeviation,
                    highlightClipRatio = stats.highlightClipRatio,
                    leftEyeCorrect = correctness(detection.observation.leftEye, sample.leftEye),
                    rightEyeCorrect = correctness(detection.observation.rightEye, sample.rightEye),
                    postureCorrection = detection.postureCorrection
                )
            }
            return RecognitionExperimentRun(sample.id, sample.lightingCondition, results)
        } catch (error: Exception) {
            outputBitmaps.forEach { runCatching { it.recycle() } }
            throw error
        } finally {
            if (analysisBitmap !== oriented) analysisBitmap.recycle()
            oriented.recycle()
        }
    }

    private fun applySoftwareEvColor(source: Bitmap, stops: Double): Bitmap {
        val multiplier = Math.pow(2.0, stops.coerceIn(-2.0, 2.0)).toFloat()
        val width = source.width
        val height = source.height
        val input = IntArray(width * height)
        val output = IntArray(input.size)
        source.getPixels(input, 0, width, 0, 0, width, height)
        for (index in input.indices) {
            val color = input[index]
            val alpha = (color ushr 24) and 0xff
            val red = (((color shr 16) and 0xff) * multiplier).roundToInt().coerceIn(0, 255)
            val green = (((color shr 8) and 0xff) * multiplier).roundToInt().coerceIn(0, 255)
            val blue = ((color and 0xff) * multiplier).roundToInt().coerceIn(0, 255)
            output[index] = (alpha shl 24) or (red shl 16) or (green shl 8) or blue
        }
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
            it.setPixels(output, 0, width, 0, 0, width, height)
        }
    }

    private fun toLumaPixels(source: Bitmap): ByteArray {
        val width = source.width
        val height = source.height
        val argb = IntArray(width * height)
        source.getPixels(argb, 0, width, 0, 0, width, height)
        return ByteArray(argb.size) { index ->
            val color = argb[index]
            val red = (color shr 16) and 0xff
            val green = (color shr 8) and 0xff
            val blue = color and 0xff
            (red * 0.299f + green * 0.587f + blue * 0.114f).roundToInt()
                .coerceIn(0, 255).toByte()
        }
    }

    /**
     * Reuses the experiment's existing adaptive-Gamma + CLAHE pipeline on
     * luminance only, then reconstructs RGB while retaining the source chroma.
     */
    private fun enhanceColorLuma(
        source: Bitmap,
        frameId: Long,
        config: LowLightEnhancementConfig
    ): Bitmap {
        val width = source.width
        val height = source.height
        val inputPixels = IntArray(width * height)
        source.getPixels(inputPixels, 0, width, 0, 0, width, height)
        val luma = ByteArray(inputPixels.size) { index ->
            val color = inputPixels[index]
            val red = (color shr 16) and 0xff
            val green = (color shr 8) and 0xff
            val blue = color and 0xff
            (red * 0.299f + green * 0.587f + blue * 0.114f).roundToInt()
                .coerceIn(0, 255).toByte()
        }
        val enhancedLuma = LowLightEnhancementLab.enhance(
            GrayFrame(frameId, width, height, luma), config
        ).frame.pixels
        val outputPixels = IntArray(inputPixels.size)
        for (index in inputPixels.indices) {
            val color = inputPixels[index]
            val alpha = (color ushr 24) and 0xff
            val red = ((color shr 16) and 0xff).toFloat()
            val green = ((color shr 8) and 0xff).toFloat()
            val blue = (color and 0xff).toFloat()
            val oldY = red * 0.299f + green * 0.587f + blue * 0.114f
            val cb = (blue - oldY) / 1.772f
            val cr = (red - oldY) / 1.402f
            val newY = enhancedLuma[index].toInt() and 0xff
            val outRed = (newY + 1.402f * cr).roundToInt().coerceIn(0, 255)
            val outGreen = (newY - 0.344136f * cb - 0.714136f * cr)
                .roundToInt().coerceIn(0, 255)
            val outBlue = (newY + 1.772f * cb).roundToInt().coerceIn(0, 255)
            outputPixels[index] = (alpha shl 24) or (outRed shl 16) or
                (outGreen shl 8) or outBlue
        }
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
            it.setPixels(outputPixels, 0, width, 0, 0, width, height)
        }
    }

    private fun statistics(pixels: ByteArray): PixelStatistics {
        if (pixels.isEmpty()) return PixelStatistics(0f, 0f, 0f)
        var sum = 0.0
        var clipped = 0
        for (pixel in pixels) {
            val value = pixel.toInt() and 0xff
            sum += value
            if (value >= 250) clipped++
        }
        val mean = sum / pixels.size
        var variance = 0.0
        for (pixel in pixels) {
            val delta = (pixel.toInt() and 0xff) - mean
            variance += delta * delta
        }
        return PixelStatistics(
            mean.toFloat(),
            sqrt(variance / pixels.size).toFloat(),
            clipped.toFloat() / pixels.size
        )
    }

    private fun scaleForAnalysis(source: Bitmap, maxDimension: Int): Bitmap {
        val largest = maxOf(source.width, source.height)
        if (largest <= maxDimension) return source
        val scale = maxDimension.toFloat() / largest
        val width = (source.width * scale).toInt().coerceAtLeast(1)
        val height = (source.height * scale).toInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(source, width, height, true)
    }

    private fun correctness(observation: PairedEyeObservation?, groundTruth: SampleEyeLabel): Boolean? {
        val expected = when (groundTruth) {
            SampleEyeLabel.OPEN -> PairedEyeState.OPEN
            SampleEyeLabel.CLOSED -> PairedEyeState.CLOSED
            SampleEyeLabel.UNCERTAIN -> return null
        }
        val actual = observation?.state ?: PairedEyeState.UNKNOWN
        return if (actual == PairedEyeState.UNKNOWN) null else actual == expected
    }

    private fun rotateBitmap(source: Bitmap, degrees: Int): Bitmap {
        val normalized = ((degrees % 360) + 360) % 360
        if (normalized == 0) return source
        val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
    }

    /**
     * Experimental posture-aware detector. It first tries the original pixels.
     * If no face is found, it independently retries 90/270/180-degree pixel
     * rotations. A detected face's Roll is then normalized and re-detected.
     * Euler X/Y/Z are all used when projecting the complete eye contours into
     * pose-aware eye ROIs. This is an approximate 2-D projection, not a full
     * 3-D facial reconstruction.
     */
    private suspend fun detect(bitmap: Bitmap, frameId: Long): FaceDetectionRun {
        val detector = FaceDetection.getClient(detectorOptions)
        val started = System.nanoTime()
        var working: Bitmap = bitmap
        var ownedWorking: Bitmap? = null
        var recoveryRotation = 0
        var rollApplied = 0f
        try {
            var faces = detector.process(InputImage.fromBitmap(working, 0)).awaitResult()
            if (faces.isEmpty()) {
                for (rotation in listOf(90, 270, 180)) {
                    val candidate = rotateBitmap(bitmap, rotation)
                    val candidateFaces = try {
                        detector.process(InputImage.fromBitmap(candidate, 0)).awaitResult()
                    } catch (error: Exception) {
                        if (candidate !== bitmap) candidate.recycle()
                        throw error
                    }
                    if (candidateFaces.isNotEmpty()) {
                        ownedWorking?.recycle()
                        working = candidate
                        ownedWorking = candidate
                        recoveryRotation = rotation
                        faces = candidateFaces
                        break
                    }
                    candidate.recycle()
                }
            }

            if (faces.isEmpty()) {
                val elapsed = System.nanoTime() - started
                return FaceDetectionRun(
                    PairedFaceObservation(frameId, false, null, null, null, valid = true,
                        postureCorrection = "原图及 +90°/+270°/+180° 独立恢复均未检测到人脸"),
                    elapsed, 0, 0, null,
                    "原图与三种像素旋转方向均未检测到人脸"
                )
            }

            val selected = faces.maxByOrNull { it.boundingBox.width().toLong() * it.boundingBox.height().toLong() }!!
            val initialRoll = selected.headEulerAngleZ
            if (kotlin.math.abs(initialRoll) >= 8f) {
                val correction = -initialRoll
                val normalized = rotateBitmap(working, correction.roundToInt())
                val normalizedFaces = try {
                    detector.process(InputImage.fromBitmap(normalized, 0)).awaitResult()
                } catch (error: Exception) {
                    if (normalized !== working) normalized.recycle()
                    throw error
                }
                if (normalizedFaces.isNotEmpty()) {
                    ownedWorking?.let { if (it !== bitmap) it.recycle() }
                    working = normalized
                    ownedWorking = normalized
                    faces = normalizedFaces
                    rollApplied = correction
                } else if (normalized !== working) {
                    normalized.recycle()
                }
            }

            val eligible = faces.filter {
                it.boundingBox.width().toFloat() / working.width >= 0.05f &&
                    it.boundingBox.width() > 0 && it.boundingBox.height() > 0
            }
            val target = eligible.maxByOrNull { it.boundingBox.width().toLong() * it.boundingBox.height().toLong() }
            val elapsed = System.nanoTime() - started
            val posture = if (target == null) {
                "检测到人脸但未通过宽度/尺寸校验"
            } else {
                "恢复旋转=" + recoveryRotation + "°；Roll=" + fmt(target.headEulerAngleZ) +
                    "°，已应用Roll校正=" + fmt(rollApplied) + "°；Euler X/Y/Z=" +
                    fmt(target.headEulerAngleX) + "/" + fmt(target.headEulerAngleY) + "/" +
                    fmt(target.headEulerAngleZ) + "°；左右眼使用完整轮廓点及三轴姿态投影"
            }
            val observation = if (target == null) {
                PairedFaceObservation(frameId, false, null, null, null, valid = true, postureCorrection = posture)
            } else {
                target.toObservation(frameId, working.width, working.height, posture)
            }
            return FaceDetectionRun(observation, elapsed, faces.size, eligible.size, null, posture)
        } catch (error: Exception) {
            return FaceDetectionRun(
                PairedFaceObservation(frameId, false, null, null, null, valid = false,
                    postureCorrection = "检测异常，姿态恢复未完成"),
                System.nanoTime() - started, null, null,
                error.javaClass.simpleName + ": " + (error.message ?: "未知错误"),
                "检测异常"
            )
        } finally {
            ownedWorking?.let { if (it !== bitmap && !it.isRecycled) it.recycle() }
            detector.close()
        }
    }

    private fun Face.toObservation(
        frameId: Long,
        imageWidth: Int,
        imageHeight: Int,
        posture: String
    ): PairedFaceObservation {
        val box = boundingBox
        fun eye(probability: Float?): PairedEyeObservation {
            val state = when {
                probability == null -> PairedEyeState.UNKNOWN
                probability >= EYE_OPEN_THRESHOLD -> PairedEyeState.OPEN
                else -> PairedEyeState.CLOSED
            }
            return PairedEyeObservation(state, probability)
        }
        val leftContour = getContour(FaceContour.LEFT_EYE)?.points.orEmpty()
        val rightContour = getContour(FaceContour.RIGHT_EYE)?.points.orEmpty()
        val leftRegion = poseProjectedEyeRegion(leftContour, box, headEulerAngleX, headEulerAngleY, headEulerAngleZ, imageWidth, imageHeight)
        val rightRegion = poseProjectedEyeRegion(rightContour, box, headEulerAngleX, headEulerAngleY, headEulerAngleZ, imageWidth, imageHeight)
        return PairedFaceObservation(
            frameId = frameId,
            faceDetected = true,
            faceBox = NormalizedFaceBox(
                box.left.toFloat() / imageWidth,
                box.top.toFloat() / imageHeight,
                box.right.toFloat() / imageWidth,
                box.bottom.toFloat() / imageHeight
            ),
            leftEye = eye(leftEyeOpenProbability),
            rightEye = eye(rightEyeOpenProbability),
            valid = true,
            leftEyeRegion = leftRegion,
            rightEyeRegion = rightRegion,
            postureCorrection = posture + "；左右眼轮廓点=" + leftContour.size + "/" + rightContour.size
        )
    }

    /**
     * Projects every ML Kit eye-contour point with the full X/Y/Z Euler
     * rotation matrix, then forms a padded eye ROI. X/Y affect ROI geometry.
     */
    private fun poseProjectedEyeRegion(
        points: List<android.graphics.PointF>,
        faceBox: android.graphics.Rect,
        eulerX: Float,
        eulerY: Float,
        eulerZ: Float,
        imageWidth: Int,
        imageHeight: Int
    ): NormalizedFaceBox? {
        if (points.size < 4 || imageWidth <= 0 || imageHeight <= 0) return null
        val rx = Math.toRadians(eulerX.toDouble())
        val ry = Math.toRadians(eulerY.toDouble())
        val rz = Math.toRadians(eulerZ.toDouble())
        val sx = kotlin.math.sin(rx); val cx = kotlin.math.cos(rx)
        val sy = kotlin.math.sin(ry); val cy = kotlin.math.cos(ry)
        val sz = kotlin.math.sin(rz); val cz = kotlin.math.cos(rz)
        val centerX = (faceBox.left + faceBox.right) / 2f
        val centerY = (faceBox.top + faceBox.bottom) / 2f
        val projected = points.map { point ->
            val x = point.x - centerX
            val y = point.y - centerY
            val px = cy * cz * x + (sx * sy * cz - cx * sz) * y
            val py = cy * sz * x + (sx * sy * sz + cx * cz) * y
            (centerX + px.toFloat()) to (centerY + py.toFloat())
        }
        val posePadX = faceBox.width() * (0.025f + kotlin.math.abs(eulerY).coerceIn(0f, 90f) / 90f * 0.075f)
        val posePadY = faceBox.height() * (0.02f + kotlin.math.abs(eulerX).coerceIn(0f, 90f) / 90f * 0.06f)
        val left = (projected.minOf { it.first } - posePadX).coerceIn(0f, imageWidth.toFloat())
        val right = (projected.maxOf { it.first } + posePadX).coerceIn(0f, imageWidth.toFloat())
        val top = (projected.minOf { it.second } - posePadY).coerceIn(0f, imageHeight.toFloat())
        val bottom = (projected.maxOf { it.second } + posePadY).coerceIn(0f, imageHeight.toFloat())
        if (right <= left || bottom <= top) return null
        return NormalizedFaceBox(left / imageWidth, top / imageHeight, right / imageWidth, bottom / imageHeight)
    }

    private fun fmt(value: Float): String = String.format(java.util.Locale.US, "%.1f", value)

    private suspend fun com.google.android.gms.tasks.Task<List<Face>>.awaitResult(): List<Face> =
        suspendCancellableCoroutine { continuation ->
            addOnSuccessListener { value ->
                if (continuation.isActive) continuation.resume(value)
            }
            addOnFailureListener { error ->
                if (continuation.isActive) continuation.resumeWithException(error)
            }
            addOnCanceledListener { continuation.cancel() }
        }
}
