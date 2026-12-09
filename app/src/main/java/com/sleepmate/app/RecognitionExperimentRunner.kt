package com.sleepmate.app

import android.graphics.Bitmap
import android.content.Context
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Matrix
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlin.coroutines.suspendCoroutine
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.sqrt
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

internal enum class PairedEyeState { OPEN, CLOSED, UNKNOWN }

internal data class PairedEyeObservation(
    val state: PairedEyeState,
    val openProbability: Float? = null,
    val mlKitOpenProbability: Float? = null,
    val rawOpenProbability: Float? = null,
    val rollCorrectedOpenProbability: Float? = null,
    val poseCorrectedOpenProbability: Float? = null,
    val rawModelInput: Bitmap? = null,
    val rollModelInput: Bitmap? = null,
    val poseModelInput: Bitmap? = null
)

internal data class NormalizedFaceBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val rotationDegrees: Float = 0f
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
    val postureCorrection: String = "未校正",
    val faceIndex: Int = 0,
    val eulerX: Float = 0f,
    val eulerY: Float = 0f,
    val eulerZ: Float = 0f
)

internal data class RecognitionPathResult(
    val pathName: String,
    val bitmap: Bitmap,
    val observation: PairedFaceObservation,
    val faceCount: Int?,
    val eligibleFaceCount: Int?,
    val detectionError: String?,
    val detectionWarning: String?,
    val enhancementNanos: Long,
    val inferenceNanos: Long,
    val meanLuma: Float,
    val standardDeviation: Float,
    val highlightClipRatio: Float,
    val leftEyeCorrect: Boolean?,
    val rightEyeCorrect: Boolean?,
    val postureCorrection: String,
    val faceObservations: List<PairedFaceObservation>,
    val visualizationBitmap: Bitmap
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
    val postureCorrection: String = "未校正",
    val faceObservations: List<PairedFaceObservation> = listOf(observation),
    val visualizationBitmap: Bitmap? = null,
    val warningMessage: String? = null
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
    private const val MAX_ANALYSIS_DIMENSION = 1280
    private const val SOFTWARE_EV_STOPS = 1.0
    private const val MIN_FACE_WIDTH_RATIO = 0.05f
    private const val MIN_VISIBLE_FACE_AREA_RATIO = 0.45f
    private const val MIN_COMPLETE_EYE_CONTOUR_POINTS = 6
    private const val ROLL_RECOVERY_THRESHOLD_DEGREES = 35f

    private val detectorOptions by lazy {
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .build()
    }

    suspend fun run(context: Context, sample: RecognitionExperimentSample): RecognitionExperimentRun {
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
            OcecContourEyeClassifier(context.applicationContext).use { classifier ->
                for ((pathIndex, path) in paths.withIndex()) {
                    val detection = detect(path.bitmap, frameId, classifier, captureModelInputs = pathIndex == 0)
                    val visual = detection.visualizationBitmap ?: path.bitmap.copy(Bitmap.Config.ARGB_8888, false)
                    outputBitmaps += visual
                    val stats = statistics(path.lumaPixels)
                    val singleFace = detection.faceObservations.singleOrNull()
                    results += RecognitionPathResult(
                        pathName = path.name,
                        bitmap = path.bitmap,
                        observation = detection.observation,
                        faceCount = detection.detectedFaceCount,
                        eligibleFaceCount = detection.eligibleFaceCount,
                        detectionError = detection.errorMessage,
                        detectionWarning = detection.warningMessage,
                        enhancementNanos = path.enhancementNanos,
                        inferenceNanos = detection.elapsedNanos,
                        meanLuma = stats.mean,
                        standardDeviation = stats.standardDeviation,
                        highlightClipRatio = stats.highlightClipRatio,
                        leftEyeCorrect = singleFace?.let { correctness(it.leftEye, sample.leftEye) },
                        rightEyeCorrect = singleFace?.let { correctness(it.rightEye, sample.rightEye) },
                        postureCorrection = detection.postureCorrection,
                        faceObservations = detection.faceObservations,
                        visualizationBitmap = visual
                    )
                }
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
     * Side-lying recovery detector. Each ML Kit face is processed independently.
     * If the original orientation yields no face, all other right-angle pixel
     * orientations are tried independently. The returned preview is the exact
     * working coordinate space used for face boxes, eye crops and classification.
     */
    private suspend fun detect(
        bitmap: Bitmap,
        frameId: Long,
        classifier: OcecContourEyeClassifier,
        captureModelInputs: Boolean
    ): FaceDetectionRun {
        val detector = FaceDetection.getClient(detectorOptions)
        val started = System.nanoTime()
        var working: Bitmap = bitmap
        var ownedWorking: Bitmap? = null
        val recoveryErrors = mutableListOf<String>()
        try {
            var faces = try {
                detector.process(InputImage.fromBitmap(bitmap, 0)).awaitResult()
            } catch (cancelled: kotlinx.coroutines.CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                recoveryErrors += "0°: ${error.javaClass.simpleName}"
                emptyList()
            }
            var bestScore = scoreFaceSet(faces, bitmap)
            val initialHasUsableEyes = faces.any { hasUsableEyePair(it, bitmap) }
            val initialMinimumRoll = minimumEligibleCompleteContourRoll(faces, bitmap)
            val firstNeedsRollRecovery = initialHasUsableEyes &&
                initialMinimumRoll >= ROLL_RECOVERY_THRESHOLD_DEGREES
            var recoveryRotation = 0
            if (!initialHasUsableEyes || firstNeedsRollRecovery) {
                for (rotation in listOf(90, 270, 180)) {
                    val candidate = rotateBitmap(bitmap, rotation)
                    val candidateFaces = try {
                        detector.process(InputImage.fromBitmap(candidate, 0)).awaitResult()
                    } catch (cancelled: kotlinx.coroutines.CancellationException) {
                        candidate.recycle()
                        throw cancelled
                    } catch (error: Exception) {
                        recoveryErrors += "${rotation}°: ${error.javaClass.simpleName}"
                        candidate.recycle()
                        continue
                    }
                    val candidateScore = scoreFaceSet(candidateFaces, candidate)
                    val candidateHasRecoveredPair = candidateFaces.any { hasUsableEyePair(it, candidate) } &&
                        minimumEligibleCompleteContourRoll(candidateFaces, candidate) <
                            ROLL_RECOVERY_THRESHOLD_DEGREES
                    if (candidateScore > bestScore || candidateHasRecoveredPair) {
                        ownedWorking?.let { if (!it.isRecycled) it.recycle() }
                        working = candidate
                        ownedWorking = candidate
                        faces = candidateFaces
                        bestScore = candidateScore
                        recoveryRotation = rotation
                    } else candidate.recycle()
                    // Stop only when an eligible bilateral pair has actually recovered
                    // to a near-upright orientation, not merely when any face/contour exists.
                    if (candidateHasRecoveredPair) break
                }
            }
            if (faces.isEmpty()) {
                val elapsed = System.nanoTime() - started
                val message = if (recoveryErrors.isEmpty()) {
                    "原图及 +90°/+180°/+270° 独立恢复均未检测到人脸"
                } else "所有方向均未检测到人脸；恢复异常：${recoveryErrors.joinToString()}"
                val visual = working.copy(Bitmap.Config.ARGB_8888, false)
                val recoveryError = recoveryErrors.takeIf { it.isNotEmpty() }?.joinToString()
                return FaceDetectionRun(
                    PairedFaceObservation(frameId, false, null, null, null,
                        valid = recoveryError == null, postureCorrection = message),
                    elapsed, 0, 0, recoveryError, message, emptyList(), visual
                )
            }
            val observations = faces.mapIndexed { index, face ->
                face.toObservation(frameId, working, classifier, index, recoveryRotation, captureModelInputs)
            }
            val eligibleCount = faces.count {
                it.boundingBox.width().toFloat() / working.width >= MIN_FACE_WIDTH_RATIO
            }
            val usablePairs = observations.count {
                eyeCropBounds(working, it.leftEyeRegion) != null &&
                    eyeCropBounds(working, it.rightEyeRegion) != null
            }
            val posture = "恢复旋转=${recoveryRotation}°；检测人脸=${observations.size}；达到5%尺寸=${eligibleCount}；" +
                "有效双眼模型输入尺寸=${usablePairs}；候选质量分=${bestScore}；所有人脸框均保留"
            val visual = drawDetectionOverlay(working, observations)
            return FaceDetectionRun(
                observations.first(), System.nanoTime() - started, faces.size, eligibleCount,
                null,
                posture, observations, visual,
                recoveryErrors.takeIf { it.isNotEmpty() }?.joinToString()
            )
        } catch (cancelled: kotlinx.coroutines.CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            val visual = bitmap.copy(Bitmap.Config.ARGB_8888, false)
            return FaceDetectionRun(
                PairedFaceObservation(frameId, false, null, null, null, valid = false,
                    postureCorrection = "检测异常：姿态恢复或眼部分类未完成"),
                System.nanoTime() - started, null, null,
                error.javaClass.simpleName + ": " + (error.message ?: "未知错误"),
                "检测异常", emptyList(), visual
            )
        } finally {
            ownedWorking?.let { if (!it.isRecycled) it.recycle() }
            detector.close()
        }
    }

    private fun faceVisibleAreaRatio(face: Face, source: Bitmap): Float {
        val box = face.boundingBox
        val area = box.width().toLong() * box.height().toLong()
        if (area <= 0L) return 0f
        val visibleWidth = max(0, min(source.width, box.right) - max(0, box.left))
        val visibleHeight = max(0, min(source.height, box.bottom) - max(0, box.top))
        return (visibleWidth.toLong() * visibleHeight.toLong()).toFloat() / area.toFloat()
    }

    private fun isEligibleFace(face: Face, source: Bitmap): Boolean =
        face.boundingBox.width().toFloat() / source.width >= MIN_FACE_WIDTH_RATIO &&
            faceVisibleAreaRatio(face, source) >= MIN_VISIBLE_FACE_AREA_RATIO

    private fun minimumEligibleCompleteContourRoll(faces: List<Face>, source: Bitmap): Float {
        val rolls = faces.filter { face ->
            isEligibleFace(face, source) &&
                face.getContour(FaceContour.LEFT_EYE)?.points.orEmpty().size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
                face.getContour(FaceContour.RIGHT_EYE)?.points.orEmpty().size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
        }.map { abs(((it.headEulerAngleZ % 360f) + 540f) % 360f - 180f) }
        return rolls.minOrNull() ?: Float.POSITIVE_INFINITY
    }

    private fun hasUsableEyePair(face: Face, source: Bitmap): Boolean {
        val box = face.boundingBox
        if (!isEligibleFace(face, source)) return false
        val left = face.getContour(FaceContour.LEFT_EYE)?.points.orEmpty()
        val right = face.getContour(FaceContour.RIGHT_EYE)?.points.orEmpty()
        if (left.size < MIN_COMPLETE_EYE_CONTOUR_POINTS ||
            right.size < MIN_COMPLETE_EYE_CONTOUR_POINTS) return false
        val leftRegion = poseAwareEyeRegion(left, box, face.headEulerAngleX, face.headEulerAngleY,
            face.headEulerAngleZ, source.width, source.height)
        val rightRegion = poseAwareEyeRegion(right, box, face.headEulerAngleX, face.headEulerAngleY,
            face.headEulerAngleZ, source.width, source.height)
        return eyeCropBounds(source, leftRegion) != null && eyeCropBounds(source, rightRegion) != null
    }

    private fun eyeCropBounds(source: Bitmap, region: NormalizedFaceBox?): android.graphics.Rect? {
        if (region == null || source.isRecycled || source.width <= 0 || source.height <= 0) return null
        val centerX = (region.left + region.right) * 0.5f * source.width
        val centerY = (region.top + region.bottom) * 0.5f * source.height
        val halfWidth = (region.right - region.left) * 0.5f * source.width
        val halfHeight = (region.bottom - region.top) * 0.5f * source.height
        val radians = Math.toRadians(region.rotationDegrees.toDouble())
        val cos = kotlin.math.cos(radians).toFloat()
        val sin = kotlin.math.sin(radians).toFloat()
        val extentX = kotlin.math.abs(halfWidth * cos) + kotlin.math.abs(halfHeight * sin)
        val extentY = kotlin.math.abs(halfWidth * sin) + kotlin.math.abs(halfHeight * cos)
        val left = (centerX - extentX).roundToInt().coerceIn(0, source.width)
        val top = (centerY - extentY).roundToInt().coerceIn(0, source.height)
        val right = (centerX + extentX).roundToInt().coerceIn(0, source.width)
        val bottom = (centerY + extentY).roundToInt().coerceIn(0, source.height)
        if (right - left < 10 || bottom - top < 5) return null
        return android.graphics.Rect(left, top, right, bottom)
    }

    private fun scoreFaceSet(faces: List<Face>, source: Bitmap): Int {
        // Prioritize eligible complete bilateral contours, then eligible faces,
        // bilateral crop quality and finally a roll angle close to upright.
        var score = faces.size * 10
        for (face in faces) {
            if (!isEligibleFace(face, source)) continue
            score += 100_000
            val leftPoints = face.getContour(FaceContour.LEFT_EYE)?.points.orEmpty()
            val rightPoints = face.getContour(FaceContour.RIGHT_EYE)?.points.orEmpty()
            val completePair = leftPoints.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
                rightPoints.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
            if (completePair) score += 1_000_000
            val leftRegion = poseAwareEyeRegion(leftPoints, face.boundingBox,
                face.headEulerAngleX, face.headEulerAngleY, face.headEulerAngleZ,
                source.width, source.height)
            val rightRegion = poseAwareEyeRegion(rightPoints, face.boundingBox,
                face.headEulerAngleX, face.headEulerAngleY, face.headEulerAngleZ,
                source.width, source.height)
            val leftCrop = eyeCropBounds(source, leftRegion)
            val rightCrop = eyeCropBounds(source, rightRegion)
            if (leftCrop != null) score += 400 + leftPoints.size.coerceAtMost(32)
            if (rightCrop != null) score += 400 + rightPoints.size.coerceAtMost(32)
            if (leftCrop != null && rightCrop != null) score += 2500
            if (completePair) {
                val roll = abs(((face.headEulerAngleZ % 360f) + 540f) % 360f - 180f)
                score += ((180f - roll).coerceAtLeast(0f) * 100).toInt()
            }
            score += eyeCropQuality(source, leftCrop)
            score += eyeCropQuality(source, rightCrop)
        }
        return score
    }

    private fun eyeCropQuality(source: Bitmap, bounds: android.graphics.Rect?): Int {
        if (bounds == null) return 0
        val left = bounds.left
        val top = bounds.top
        val width = bounds.width()
        val height = bounds.height()
        val pixels = IntArray(width * height)
        source.getPixels(pixels, 0, width, left, top, width, height)
        var sum = 0.0
        for (pixel in pixels) {
            val y = (((pixel shr 16) and 0xff) * 0.299 +
                ((pixel shr 8) and 0xff) * 0.587 + (pixel and 0xff) * 0.114)
            sum += y
        }
        val mean = sum / pixels.size
        var variance = 0.0
        for (pixel in pixels) {
            val y = (((pixel shr 16) and 0xff) * 0.299 +
                ((pixel shr 8) and 0xff) * 0.587 + (pixel and 0xff) * 0.114)
            val delta = y - mean
            variance += delta * delta
        }
        val contrast = sqrt(variance / pixels.size).toInt().coerceIn(0, 80)
        return 20 + minOf(width, 100) + minOf(height, 50) + contrast
    }

    private fun Face.toObservation(
        frameId: Long,
        source: Bitmap,
        classifier: OcecContourEyeClassifier,
        faceIndex: Int,
        recoveryRotation: Int,
        captureModelInputs: Boolean
    ): PairedFaceObservation {
        val box = android.graphics.Rect(
            boundingBox.left.coerceIn(0, source.width),
            boundingBox.top.coerceIn(0, source.height),
            boundingBox.right.coerceIn(0, source.width),
            boundingBox.bottom.coerceIn(0, source.height)
        )
        val eligibleBySize = box.width().toFloat() / source.width >= MIN_FACE_WIDTH_RATIO
        val leftContour = getContour(FaceContour.LEFT_EYE)?.points.orEmpty()
        val rightContour = getContour(FaceContour.RIGHT_EYE)?.points.orEmpty()
        val leftRegion = if (eligibleBySize) poseAwareEyeRegion(
            leftContour, box, headEulerAngleX, headEulerAngleY, headEulerAngleZ,
            source.width, source.height
        ) else null
        val rightRegion = if (eligibleBySize) poseAwareEyeRegion(
            rightContour, box, headEulerAngleX, headEulerAngleY, headEulerAngleZ,
            source.width, source.height
        ) else null

        fun classify(region: NormalizedFaceBox?): PairedEyeObservation {
            if (region == null) return PairedEyeObservation(PairedEyeState.UNKNOWN)
            val crop = eyeCropBounds(source, region)
                ?: return PairedEyeObservation(PairedEyeState.UNKNOWN)
            val left = crop.left
            val top = crop.top
            val right = crop.right
            val bottom = crop.bottom
            var rawInput: Bitmap? = null
            var rollInput: Bitmap? = null
            var poseInput: Bitmap? = null
            val raw = runCatching {
                classifier.classify(source, left, top, right, bottom, 0f,
                    onModelInputReady = if (captureModelInputs) ({ rawInput = it }) else null)
            }.getOrNull()
            val rollCorrected = runCatching {
                classifier.classify(source, left, top, right, bottom, headEulerAngleZ,
                    onModelInputReady = if (captureModelInputs) ({ rollInput = it }) else null)
            }.getOrNull()
            val poseCorrected = runCatching {
                classifier.classify(source, left, top, right, bottom,
                    headEulerAngleZ, headEulerAngleX, headEulerAngleY,
                    onModelInputReady = if (captureModelInputs) ({ poseInput = it }) else null)
            }.getOrNull()
            fun toState(probability: Float?): PairedEyeState? = probability?.let {
                if (classifier.isOpen(it) == true) PairedEyeState.OPEN else PairedEyeState.CLOSED
            }
            val rawState = toState(raw)
            val rollState = toState(rollCorrected)
            val poseState = toState(poseCorrected)
            val knownStates = listOfNotNull(rawState, rollState, poseState)
            val state = when {
                knownStates.isEmpty() -> PairedEyeState.UNKNOWN
                knownStates.distinct().size == 1 -> knownStates.first()
                else -> PairedEyeState.UNKNOWN
            }
            return PairedEyeObservation(
                state = state,
                openProbability = poseCorrected ?: rollCorrected ?: raw,
                rawOpenProbability = raw,
                rollCorrectedOpenProbability = rollCorrected,
                poseCorrectedOpenProbability = poseCorrected,
                rawModelInput = rawInput,
                rollModelInput = rollInput,
                poseModelInput = poseInput
            )
        }

        val posture = "恢复旋转=${recoveryRotation}°；尺寸=${if (eligibleBySize) "≥5%" else "＜5%跳过眼部识别"}；" +
            "Euler X/Y/Z=${fmt(headEulerAngleX)}/${fmt(headEulerAngleY)}/${fmt(headEulerAngleZ)}°；" +
            "眼轮廓点=${leftContour.size}/${rightContour.size}；原始与姿态校正结果一致才输出确定状态"
        return PairedFaceObservation(
            frameId = frameId,
            faceDetected = true,
            faceBox = NormalizedFaceBox(
                box.left.toFloat() / source.width,
                box.top.toFloat() / source.height,
                box.right.toFloat() / source.width,
                box.bottom.toFloat() / source.height,
                headEulerAngleZ
            ),
            leftEye = classify(leftRegion).copy(mlKitOpenProbability = leftEyeOpenProbability),
            rightEye = classify(rightRegion).copy(mlKitOpenProbability = rightEyeOpenProbability),
            valid = eligibleBySize && eyeCropBounds(source, leftRegion) != null &&
                eyeCropBounds(source, rightRegion) != null,
            leftEyeRegion = leftRegion,
            rightEyeRegion = rightRegion,
            postureCorrection = posture,
            faceIndex = faceIndex + 1,
            eulerX = headEulerAngleX,
            eulerY = headEulerAngleY,
            eulerZ = headEulerAngleZ
        )
    }

    /**
     * The full ML Kit eye contour determines the crop bounds. Pitch (Euler X)
     * and yaw (Euler Y) expand the crop to compensate for foreshortening;
     * roll (Euler Z) is applied to the actual cropped pixels before CNN input.
     * This is a practical 2-D crop correction, not claimed as 3-D reconstruction.
     */
    /**
     * Builds an oriented eye region in the head-roll coordinate system.
     * The contour points are projected onto axes aligned with Euler Z, so
     * both the crop geometry and its overlay follow the detected eye direction.
     * Pitch/yaw continue to expand and shift the region for foreshortening.
     */
    private fun poseAwareEyeRegion(
        points: List<android.graphics.PointF>,
        faceBox: android.graphics.Rect,
        eulerX: Float,
        eulerY: Float,
        eulerZ: Float,
        imageWidth: Int,
        imageHeight: Int
    ): NormalizedFaceBox? {
        if (points.size < 4 || imageWidth <= 0 || imageHeight <= 0) return null
        val pitchFactor = kotlin.math.abs(kotlin.math.sin(Math.toRadians(eulerX.toDouble()))).toFloat()
        val yawFactor = kotlin.math.abs(kotlin.math.sin(Math.toRadians(eulerY.toDouble()))).toFloat()
        val rollFactor = kotlin.math.abs(kotlin.math.sin(Math.toRadians(eulerZ.toDouble()))).toFloat()
        val padX = faceBox.width() * (0.025f + yawFactor * 0.075f + rollFactor * 0.02f)
        val padY = faceBox.height() * (0.02f + pitchFactor * 0.075f + rollFactor * 0.02f)
        val shiftX = faceBox.width() * (eulerY.coerceIn(-45f, 45f) / 45f) * 0.015f
        val shiftY = faceBox.height() * (eulerX.coerceIn(-45f, 45f) / 45f) * 0.012f
        val radians = Math.toRadians(eulerZ.toDouble())
        val cos = kotlin.math.cos(radians).toFloat()
        val sin = kotlin.math.sin(radians).toFloat()
        val originX = points.sumOf { it.x.toDouble() }.toFloat() / points.size + shiftX
        val originY = points.sumOf { it.y.toDouble() }.toFloat() / points.size + shiftY
        val projectedU = points.map { (it.x - originX) * cos + (it.y - originY) * sin }
        val projectedV = points.map { -(it.x - originX) * sin + (it.y - originY) * cos }
        val minU = projectedU.minOrNull() ?: return null
        val maxU = projectedU.maxOrNull() ?: return null
        val minV = projectedV.minOrNull() ?: return null
        val maxV = projectedV.maxOrNull() ?: return null
        val halfWidth = (maxU - minU) * 0.5f + padX
        val halfHeight = (maxV - minV) * 0.5f + padY
        if (halfWidth < 1f || halfHeight < 1f) return null
        val centerU = (maxU + minU) * 0.5f
        val centerV = (maxV + minV) * 0.5f
        val centerX = originX + centerU * cos - centerV * sin
        val centerY = originY + centerU * sin + centerV * cos
        val left = centerX - halfWidth
        val right = centerX + halfWidth
        val top = centerY - halfHeight
        val bottom = centerY + halfHeight
        val radiansForBounds = radians
        val boundHalfX = kotlin.math.abs(halfWidth * kotlin.math.cos(radiansForBounds).toFloat()) +
            kotlin.math.abs(halfHeight * kotlin.math.sin(radiansForBounds).toFloat())
        val boundHalfY = kotlin.math.abs(halfWidth * kotlin.math.sin(radiansForBounds).toFloat()) +
            kotlin.math.abs(halfHeight * kotlin.math.cos(radiansForBounds).toFloat())
        if (centerX - boundHalfX < 0f || centerY - boundHalfY < 0f ||
            centerX + boundHalfX > imageWidth || centerY + boundHalfY > imageHeight) return null
        return NormalizedFaceBox(
            left / imageWidth, top / imageHeight, right / imageWidth, bottom / imageHeight, eulerZ
        )
    }

    private fun drawDetectionOverlay(
        source: Bitmap,
        observations: List<PairedFaceObservation>
    ): Bitmap {
        val output = source.copy(Bitmap.Config.ARGB_8888, false)
        val canvas = Canvas(output)
        val facePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.GREEN
            style = Paint.Style.STROKE
            strokeWidth = (source.width / 320f).coerceAtLeast(2f)
        }
        val leftPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.CYAN
            style = Paint.Style.STROKE
            strokeWidth = (source.width / 480f).coerceAtLeast(2f)
        }
        val rightPaint = Paint(leftPaint).apply { color = Color.YELLOW }
        fun drawOriented(region: NormalizedFaceBox, paint: Paint) {
            val rect = toRect(region, source)
            val save = canvas.save()
            canvas.rotate(region.rotationDegrees, rect.centerX(), rect.centerY())
            canvas.drawRect(rect, paint)
            canvas.restoreToCount(save)
        }
        observations.forEach { face ->
            face.faceBox?.let { drawOriented(it, facePaint) }
            face.leftEyeRegion?.let { drawOriented(it, leftPaint) }
            face.rightEyeRegion?.let { drawOriented(it, rightPaint) }
        }
        return output
    }

    private fun toRect(box: NormalizedFaceBox, bitmap: Bitmap) = RectF(
        box.left * bitmap.width,
        box.top * bitmap.height,
        box.right * bitmap.width,
        box.bottom * bitmap.height
    )

    private fun fmt(value: Float): String = String.format(java.util.Locale.US, "%.1f", value)

    private suspend fun com.google.android.gms.tasks.Task<List<Face>>.awaitResult(): List<Face> {
        // ML Kit Task has no cancellation handle. Wait until it settles before detect()
        // closes the detector, then immediately re-check coroutine cancellation.
        val result = suspendCoroutine<List<Face>> { continuation ->
            addOnSuccessListener { value -> continuation.resume(value) }
            addOnFailureListener { error -> continuation.resumeWithException(error) }
            addOnCanceledListener {
                continuation.resumeWithException(IllegalStateException("ML Kit task cancelled"))
            }
        }
        currentCoroutineContext().ensureActive()
        return result
    }
}
