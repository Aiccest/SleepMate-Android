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
    val processingNanos: Long
)


internal data class OriginalFaceDetectionTestResult(
    val detectedFaceCount: Int?,
    val eligibleFaceCount: Int?,
    val faceBox: NormalizedFaceBox?,
    val elapsedNanos: Long,
    val errorMessage: String? = null
)

internal data class RecognitionExperimentRun(
    val sampleId: String,
    val lightingCondition: SampleLightingCondition,
    val results: List<RecognitionVariantResult>,
    val originalDetectionNanos: Long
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
            val (originalObservation, originalNanos) = detect(analysisBitmap, frameId)
            val variants = listOf(
                "Gamma + CLAHE" to LowLightEnhancementConfig(
                    illuminationCorrection = IlluminationCorrection.ADAPTIVE_GAMMA,
                    enableClahe = true,
                    enableBilateral = false,
                    enableTemporalDenoise = false
                ),
                "Retinex + CLAHE" to LowLightEnhancementConfig(
                    illuminationCorrection = IlluminationCorrection.RETINEX,
                    enableClahe = true,
                    enableBilateral = false,
                    enableTemporalDenoise = false
                )
            )
            val results = mutableListOf<RecognitionVariantResult>()
            for ((name, config) in variants) {
                val started = System.nanoTime()
                val enhanced = enhanceBitmap(analysisBitmap, frameId, config)
                val (enhancedObservation, _) = detect(enhanced, frameId)
                val elapsed = System.nanoTime() - started
                val report = EnhancementConsistencyChecker.compare(
                    originalObservation,
                    enhancedObservation
                )
                results += RecognitionVariantResult(
                    variantName = name,
                    report = report,
                    originalLeftCorrect = correctness(originalObservation.leftEye, sample.leftEye),
                    enhancedLeftCorrect = correctness(enhancedObservation.leftEye, sample.leftEye),
                    originalRightCorrect = correctness(originalObservation.rightEye, sample.rightEye),
                    enhancedRightCorrect = correctness(enhancedObservation.rightEye, sample.rightEye),
                    processingNanos = elapsed
                )
                enhanced.recycle()
            }
            return RecognitionExperimentRun(
                sampleId = sample.id,
                lightingCondition = sample.lightingCondition,
                results = results,
                originalDetectionNanos = originalNanos
            )
        } finally {
            if (analysisBitmap !== oriented) analysisBitmap.recycle()
            oriented.recycle()
        }
    }


    /**
     * Runs face detection on the unmodified source photo only.
     * This test is independent of eye labels and enhancement comparisons.
     */
    suspend fun runOriginalFaceDetection(sample: RecognitionExperimentSample): OriginalFaceDetectionTestResult {
        val decoded = BitmapFactory.decodeFile(sample.imageFile.absolutePath)
            ?: throw IllegalStateException("无法解码样本照片")
        val oriented = rotateBitmap(decoded, sample.rotationDegrees)
        if (oriented !== decoded) decoded.recycle()
        val analysisBitmap = scaleForAnalysis(oriented, MAX_ANALYSIS_DIMENSION)
        val detector = FaceDetection.getClient(detectorOptions)
        val started = System.nanoTime()
        try {
            val faces = detector.process(InputImage.fromBitmap(analysisBitmap, 0)).awaitResult()
            val elapsed = System.nanoTime() - started
            val eligible = faces.filter {
                it.boundingBox.width().toFloat() / analysisBitmap.width >= 0.05f &&
                    it.boundingBox.width() > 0 && it.boundingBox.height() > 0
            }
            val box = eligible.singleOrNull()?.boundingBox?.let {
                NormalizedFaceBox(
                    left = it.left.toFloat() / analysisBitmap.width,
                    top = it.top.toFloat() / analysisBitmap.height,
                    right = it.right.toFloat() / analysisBitmap.width,
                    bottom = it.bottom.toFloat() / analysisBitmap.height
                )
            }
            return OriginalFaceDetectionTestResult(
                detectedFaceCount = faces.size,
                eligibleFaceCount = eligible.size,
                faceBox = box,
                elapsedNanos = elapsed
            )
        } catch (error: Exception) {
            return OriginalFaceDetectionTestResult(
                detectedFaceCount = null,
                eligibleFaceCount = null,
                faceBox = null,
                elapsedNanos = System.nanoTime() - started,
                errorMessage = "${error.javaClass.simpleName}: ${error.message ?: "未知错误"}"
            )
        } finally {
            detector.close()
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
        val output = IntArray(enhanced.size) { index ->
            val value = enhanced[index].toInt() and 0xff
            (0xff shl 24) or (value shl 16) or (value shl 8) or value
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
    ): Pair<PairedFaceObservation, Long> {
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
            observation to elapsed
        } catch (error: Exception) {
            PairedFaceObservation(frameId, false, null, null, null, valid = false) to
                (System.nanoTime() - started)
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
