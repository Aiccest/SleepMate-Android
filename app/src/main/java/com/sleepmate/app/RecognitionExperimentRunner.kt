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

internal data class RecognitionVariantResult(
    val variantName: String,
    val report: EnhancementConsistencyReport,
    val originalLeftCorrect: Boolean?,
    val enhancedLeftCorrect: Boolean?,
    val originalRightCorrect: Boolean?,
    val enhancedRightCorrect: Boolean?,
    val processingNanos: Long,
    val enhancedFaceCount: Int? = null,
    val enhancedEligibleFaceCount: Int? = null,
    val enhancedDetectionError: String? = null,
    val enhancedDetectionNanos: Long = 0L
)


internal data class RecognitionExperimentRun(
    val sampleId: String,
    val lightingCondition: SampleLightingCondition,
    val results: List<RecognitionVariantResult>,
    val originalObservation: PairedFaceObservation,
    val originalFaceCount: Int?,
    val originalEligibleFaceCount: Int?,
    val originalDetectionError: String?,
    val originalDetectionNanos: Long
)

private data class FaceDetectionRun(
    val observation: PairedFaceObservation,
    val elapsedNanos: Long,
    val detectedFaceCount: Int?,
    val eligibleFaceCount: Int?,
    val errorMessage: String? = null
)

internal object RecognitionExperimentRunner {
    private const val EYE_OPEN_THRESHOLD = 0.25f
    private const val MAX_ANALYSIS_DIMENSION = 1280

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
        try {
            val frameId = sample.capturedAtMillis
            val originalDetection = detect(analysisBitmap, frameId)
            val originalObservation = originalDetection.observation
            val gammaConfig = LowLightEnhancementConfig(
                enableClahe = true,
                enableBilateral = false,
                enableTemporalDenoise = false
            )
            val results = mutableListOf<RecognitionVariantResult>()
            run {
                val started = System.nanoTime()
                val enhanced = enhanceBitmap(analysisBitmap, frameId, gammaConfig)
                val enhancedDetection = detect(enhanced, frameId)
                val enhancedObservation = enhancedDetection.observation
                val elapsed = System.nanoTime() - started
                val report = EnhancementConsistencyChecker.compare(
                    originalObservation,
                    enhancedObservation
                )
                results += RecognitionVariantResult(
                    variantName = "Gamma + CLAHE",
                    report = report,
                    originalLeftCorrect = correctness(originalObservation.leftEye, sample.leftEye),
                    enhancedLeftCorrect = correctness(enhancedObservation.leftEye, sample.leftEye),
                    originalRightCorrect = correctness(originalObservation.rightEye, sample.rightEye),
                    enhancedRightCorrect = correctness(enhancedObservation.rightEye, sample.rightEye),
                    processingNanos = elapsed,
                    enhancedFaceCount = enhancedDetection.detectedFaceCount,
                    enhancedEligibleFaceCount = enhancedDetection.eligibleFaceCount,
                    enhancedDetectionError = enhancedDetection.errorMessage,
                    enhancedDetectionNanos = enhancedDetection.elapsedNanos
                )
                enhanced.recycle()
            }
            return RecognitionExperimentRun(
                sampleId = sample.id,
                lightingCondition = sample.lightingCondition,
                results = results,
                originalObservation = originalObservation,
                originalFaceCount = originalDetection.detectedFaceCount,
                originalEligibleFaceCount = originalDetection.eligibleFaceCount,
                originalDetectionError = originalDetection.errorMessage,
                originalDetectionNanos = originalDetection.elapsedNanos
            )
        } finally {
            if (analysisBitmap !== oriented) analysisBitmap.recycle()
            oriented.recycle()
        }
    }


    private fun scaleForAnalysis(source: Bitmap, maxDimension: Int): Bitmap {
        val largest = maxOf(source.width, source.height)
        if (largest <= maxDimension) return source
        val scale = maxDimension.toFloat() / largest
        val width = (source.width * scale).toInt().coerceAtLeast(1)
        val height = (source.height * scale).toInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(source, width, height, true)
    }

    private fun correctness(
        observation: PairedEyeObservation?,
        groundTruth: SampleEyeLabel
    ): Boolean? {
        val expected = when (groundTruth) {
            SampleEyeLabel.OPEN -> PairedEyeState.OPEN
            SampleEyeLabel.CLOSED -> PairedEyeState.CLOSED
            SampleEyeLabel.UNCERTAIN -> return null
        }
        val actual = observation?.state ?: PairedEyeState.UNKNOWN
        return if (actual == PairedEyeState.UNKNOWN) null else actual == expected
    }

    internal fun enhanceLivePreview(source: Bitmap, frameId: Long): Bitmap =
        enhanceBitmap(
            source,
            frameId,
            LowLightEnhancementConfig(
                enableClahe = true,
                enableBilateral = false,
                enableTemporalDenoise = false
            )
        )

    private fun enhanceBitmap(
        source: Bitmap,
        frameId: Long,
        config: LowLightEnhancementConfig
    ): Bitmap {
        val width = source.width
        val height = source.height
        val argb = IntArray(width * height)
        source.getPixels(argb, 0, width, 0, 0, width, height)
        val gray = ByteArray(argb.size) { index ->
            val color = argb[index]
            val red = (color shr 16) and 0xff
            val green = (color shr 8) and 0xff
            val blue = color and 0xff
            ((red * 299 + green * 587 + blue * 114) / 1000).toByte()
        }
        val enhanced = LowLightEnhancementLab.enhance(
            GrayFrame(frameId, width, height, gray),
            config
        ).frame.pixels

        // Apply the enhanced luminance as a per-pixel brightness delta.
        // Keeping the original RGB channel differences preserves the source colors
        // instead of turning the preview into a grayscale image.
        val output = IntArray(enhanced.size) { index ->
            val color = argb[index]
            val originalLuma = gray[index].toInt() and 0xff
            val enhancedLuma = enhanced[index].toInt() and 0xff
            val delta = enhancedLuma - originalLuma
            val alpha = (color ushr 24) and 0xff
            val red = (((color shr 16) and 0xff) + delta).coerceIn(0, 255)
            val green = (((color shr 8) and 0xff) + delta).coerceIn(0, 255)
            val blue = ((color and 0xff) + delta).coerceIn(0, 255)
            (alpha shl 24) or (red shl 16) or (green shl 8) or blue
        }
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
            it.setPixels(output, 0, width, 0, 0, width, height)
        }
    }

    private fun rotateBitmap(source: Bitmap, degrees: Int): Bitmap {
        val normalized = ((degrees % 360) + 360) % 360
        if (normalized == 0) return source
        val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
    }

    private suspend fun detect(
        bitmap: Bitmap,
        frameId: Long
    ): FaceDetectionRun {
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
                eligible.isEmpty() -> PairedFaceObservation(
                    frameId, false, null, null, null, valid = true
                )
                eligible.size > 1 -> PairedFaceObservation(
                    frameId, false, null, null, null, valid = false
                )
                else -> eligible.single().toObservation(frameId, bitmap.width, bitmap.height)
            }
            FaceDetectionRun(
                observation = observation,
                elapsedNanos = elapsed,
                detectedFaceCount = faces.size,
                eligibleFaceCount = eligible.size
            )
        } catch (error: Exception) {
            FaceDetectionRun(
                observation = PairedFaceObservation(frameId, false, null, null, null, valid = false),
                elapsedNanos = System.nanoTime() - started,
                detectedFaceCount = null,
                eligibleFaceCount = null,
                errorMessage = "${error.javaClass.simpleName}: ${error.message ?: "未知错误"}"
            )
        } finally {
            detector.close()
        }
    }

    private fun Face.toObservation(
        frameId: Long,
        imageWidth: Int,
        imageHeight: Int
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
        return PairedFaceObservation(
            frameId = frameId,
            faceDetected = true,
            faceBox = NormalizedFaceBox(
                left = box.left.toFloat() / imageWidth,
                top = box.top.toFloat() / imageHeight,
                right = box.right.toFloat() / imageWidth,
                bottom = box.bottom.toFloat() / imageHeight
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
            addOnCanceledListener {
                continuation.cancel()
            }
        }
}
