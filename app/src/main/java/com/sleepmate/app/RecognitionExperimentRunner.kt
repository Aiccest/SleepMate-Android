package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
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
    val valid: Boolean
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
    val rightEyeCorrect: Boolean?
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
    val errorMessage: String? = null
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
            val basePixels = toGrayPixels(analysisBitmap)
            val config = LowLightEnhancementConfig(
                enableClahe = true,
                enableBilateral = false,
                enableTemporalDenoise = false
            )

            data class PreparedPath(val name: String, val pixels: ByteArray, val enhancementNanos: Long)
            fun prepare(name: String, transform: () -> ByteArray): PreparedPath {
                val started = System.nanoTime()
                val pixels = transform()
                return PreparedPath(name, pixels, System.nanoTime() - started)
            }

            val paths = listOf(
                PreparedPath("A 原图基准（统一灰度）", basePixels.copyOf(), 0L),
                prepare("B Gamma + CLAHE") {
                    LowLightEnhancementLab.enhance(
                        GrayFrame(frameId, width, height, basePixels.copyOf()), config
                    ).frame.pixels
                },
                prepare("C 软件 EV +1") {
                    applySoftwareEv(basePixels, SOFTWARE_EV_STOPS)
                },
                prepare("D 软件 EV +1 → Gamma + CLAHE") {
                    LowLightEnhancementLab.enhance(
                        GrayFrame(
                            frameId, width, height,
                            applySoftwareEv(basePixels, SOFTWARE_EV_STOPS)
                        ),
                        config
                    ).frame.pixels
                }
            )

            val results = mutableListOf<RecognitionPathResult>()
            for (path in paths) {
                val bitmap = grayBitmap(path.pixels, width, height)
                outputBitmaps += bitmap
                val detection = detect(bitmap, frameId)
                val stats = statistics(path.pixels)
                results += RecognitionPathResult(
                    pathName = path.name,
                    bitmap = bitmap,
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
                    rightEyeCorrect = correctness(detection.observation.rightEye, sample.rightEye)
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

    private fun applySoftwareEv(input: ByteArray, stops: Double): ByteArray {
        val multiplier = Math.pow(2.0, stops.coerceIn(-2.0, 2.0))
        return ByteArray(input.size) { index ->
            val value = input[index].toInt() and 0xff
            (value * multiplier).roundToInt().coerceIn(0, 255).toByte()
        }
    }

    private fun toGrayPixels(source: Bitmap): ByteArray {
        val width = source.width
        val height = source.height
        val argb = IntArray(width * height)
        source.getPixels(argb, 0, width, 0, 0, width, height)
        return ByteArray(argb.size) { index ->
            val color = argb[index]
            val red = (color shr 16) and 0xff
            val green = (color shr 8) and 0xff
            val blue = color and 0xff
            ((red * 299 + green * 587 + blue * 114) / 1000).toByte()
        }
    }

    private fun grayBitmap(pixels: ByteArray, width: Int, height: Int): Bitmap {
        val output = IntArray(pixels.size) { index ->
            val value = pixels[index].toInt() and 0xff
            (0xff shl 24) or (value shl 16) or (value shl 8) or value
        }
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
            it.setPixels(output, 0, width, 0, 0, width, height)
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

    private suspend fun detect(bitmap: Bitmap, frameId: Long): FaceDetectionRun {
        val detector = FaceDetection.getClient(detectorOptions)
        val started = System.nanoTime()
        return try {
            val faces = detector.process(InputImage.fromBitmap(bitmap, 0)).awaitResult()
            val elapsed = System.nanoTime() - started
            val eligible = faces.filter {
                it.boundingBox.width().toFloat() / bitmap.width >= 0.05f &&
                    it.boundingBox.width() > 0 && it.boundingBox.height() > 0
            }
            val observation = when {
                eligible.isEmpty() -> PairedFaceObservation(frameId, false, null, null, null, valid = true)
                eligible.size > 1 -> PairedFaceObservation(frameId, false, null, null, null, valid = false)
                else -> eligible.single().toObservation(frameId, bitmap.width, bitmap.height)
            }
            FaceDetectionRun(observation, elapsed, faces.size, eligible.size)
        } catch (error: Exception) {
            FaceDetectionRun(
                PairedFaceObservation(frameId, false, null, null, null, valid = false),
                System.nanoTime() - started,
                null,
                null,
                error.javaClass.simpleName + ": " + (error.message ?: "未知错误")
            )
        } finally {
            detector.close()
        }
    }

    private fun Face.toObservation(frameId: Long, imageWidth: Int, imageHeight: Int): PairedFaceObservation {
        val box = boundingBox
        fun eye(probability: Float?): PairedEyeObservation {
            val state = when {
                probability == null -> PairedEyeState.UNKNOWN
                probability >= EYE_OPEN_THRESHOLD -> PairedEyeState.OPEN
                else -> PairedEyeState.CLOSED
            }
            return PairedEyeObservation(state, probability)
        }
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
            valid = true
        )
    }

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
