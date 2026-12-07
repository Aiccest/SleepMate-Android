package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import kotlin.math.sqrt
import kotlin.math.atan2
import kotlin.math.abs
import kotlin.math.roundToInt

internal enum class PairedEyeState { OPEN, CLOSED, UNKNOWN }

internal data class PairedEyeObservation(
    val state: PairedEyeState,
    val openProbability: Float? = null,
    val landmarkDetected: Boolean = false,
    val contourPointCount: Int = 0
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
    val yawDegrees: Float? = null,
    val pitchDegrees: Float? = null,
    val rollEulerDegrees: Float? = null,
    val eyeLineRollDegrees: Float? = null,
    val rollCorrectionDegrees: Float? = null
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
    val faceBoxes: List<NormalizedFaceBox> = emptyList()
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
    val faceBoxes: List<NormalizedFaceBox> = emptyList()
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


    suspend fun run(sample: RecognitionExperimentSample, context: Context): RecognitionExperimentRun {
        require(sample.annotated) { "请先保存左右眼人工标注，再运行识别对照。" }
        val decoded = BitmapFactory.decodeFile(sample.imageFile.absolutePath)
            ?: throw IllegalStateException("无法解码样本照片")
        val oriented = rotateBitmap(decoded, sample.rotationDegrees.toFloat())
        if (oriented !== decoded) decoded.recycle()

        val analysisBitmap = scaleForAnalysis(oriented, MAX_ANALYSIS_DIMENSION)
        val outputBitmaps = mutableListOf<Bitmap>()
        var faceDetector: MediaPipeBlazeFaceDetector? = null
        var mlKitFaceDetector: MlKitFaceDetector? = null
        var eyeClassifier: OcecEyeClassifier? = null
        try {
            faceDetector = MediaPipeBlazeFaceDetector(context.applicationContext)
            mlKitFaceDetector = MlKitFaceDetector(context.applicationContext)
            eyeClassifier = OcecEyeClassifier(context.applicationContext)
            val activeFaceDetector = requireNotNull(faceDetector)
            val activeMlKitFaceDetector = requireNotNull(mlKitFaceDetector)
            val activeEyeClassifier = requireNotNull(eyeClassifier)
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
                val stats = statistics(path.lumaPixels)
                val blazeDetection = detect(path.bitmap, frameId, activeFaceDetector, activeEyeClassifier)
                results += RecognitionPathResult(
                    pathName = path.name + " | BlazeFace + OCEC-S",
                    bitmap = path.bitmap,
                    observation = blazeDetection.observation,
                    faceCount = blazeDetection.detectedFaceCount,
                    eligibleFaceCount = blazeDetection.eligibleFaceCount,
                    detectionError = blazeDetection.errorMessage,
                    enhancementNanos = path.enhancementNanos,
                    inferenceNanos = blazeDetection.elapsedNanos,
                    meanLuma = stats.mean,
                    standardDeviation = stats.standardDeviation,
                    highlightClipRatio = stats.highlightClipRatio,
                    leftEyeCorrect = correctness(blazeDetection.observation.leftEye, sample.leftEye, sample.leftEyeVisibility),
                    rightEyeCorrect = correctness(blazeDetection.observation.rightEye, sample.rightEye, sample.rightEyeVisibility),
                    faceBoxes = blazeDetection.faceBoxes
                )

                // Same saved pixels and same OCEC-S classifier, but ML Kit alone
                // supplies the face box, Euler pose and both complete eye contours.
                val mlKitDetection = detectMlKit(
                    path.bitmap, frameId, activeMlKitFaceDetector, activeEyeClassifier
                )
                results += RecognitionPathResult(
                    pathName = path.name + " | ML Kit + OCEC-S",
                    bitmap = path.bitmap,
                    observation = mlKitDetection.observation,
                    faceCount = mlKitDetection.detectedFaceCount,
                    eligibleFaceCount = mlKitDetection.eligibleFaceCount,
                    detectionError = mlKitDetection.errorMessage,
                    enhancementNanos = path.enhancementNanos,
                    inferenceNanos = mlKitDetection.elapsedNanos,
                    meanLuma = stats.mean,
                    standardDeviation = stats.standardDeviation,
                    highlightClipRatio = stats.highlightClipRatio,
                    leftEyeCorrect = correctness(mlKitDetection.observation.leftEye, sample.leftEye, sample.leftEyeVisibility),
                    rightEyeCorrect = correctness(mlKitDetection.observation.rightEye, sample.rightEye, sample.rightEyeVisibility),
                    faceBoxes = mlKitDetection.faceBoxes
                )
            }
            val eyeLineAngle = results.firstOrNull()?.observation?.eyeLineRollDegrees
            if (eyeLineAngle != null && eyeLineAngle.isFinite() && abs(eyeLineAngle) >= 2f && abs(eyeLineAngle) <= 45f) {
                val correction = -eyeLineAngle
                val corrected = rotateBitmap(analysisBitmap, correction)
                try {
                    val detection = detect(corrected, frameId, activeFaceDetector, activeEyeClassifier)
                    val stats = statistics(toLumaPixels(corrected))
                    results += RecognitionPathResult(
                        pathName = "E 原图 + 动态 Roll 校正（${String.format(java.util.Locale.US, "%.1f", correction)}°）",
                        bitmap = corrected,
                        observation = detection.observation.copy(rollCorrectionDegrees = correction),
                        faceCount = detection.detectedFaceCount,
                        eligibleFaceCount = detection.eligibleFaceCount,
                        detectionError = detection.errorMessage,
                        enhancementNanos = 0L,
                        inferenceNanos = detection.elapsedNanos,
                        meanLuma = stats.mean,
                        standardDeviation = stats.standardDeviation,
                        highlightClipRatio = stats.highlightClipRatio,
                        leftEyeCorrect = correctness(detection.observation.leftEye, sample.leftEye, sample.leftEyeVisibility),
                        rightEyeCorrect = correctness(detection.observation.rightEye, sample.rightEye, sample.rightEyeVisibility),
                        faceBoxes = detection.faceBoxes
                    )
                    outputBitmaps += corrected
                } catch (error: Exception) {
                    corrected.recycle()
                    throw error
                }
            }
            return RecognitionExperimentRun(sample.id, sample.lightingCondition, results)
        } catch (error: Exception) {
            outputBitmaps.forEach { runCatching { it.recycle() } }
            throw error
        } finally {
            runCatching { eyeClassifier?.close() }
            runCatching { mlKitFaceDetector?.close() }
            runCatching { faceDetector?.close() }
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

    /**
     * Saved-image ML Kit path. Face bounds, eye contours and pose all come from
     * ML Kit independently; OCEC-S is deliberately shared with BlazeFace so
     * this experiment compares localization/cropping rather than two classifiers.
     */
    private fun detectMlKit(
        bitmap: Bitmap,
        frameId: Long,
        faceDetector: MlKitFaceDetector,
        eyeClassifier: OcecEyeClassifier
    ): FaceDetectionRun {
        val started = System.nanoTime()
        val detection = faceDetector.detect(bitmap, forceRecovery = true)
        if (detection.errorMessage != null) {
            return FaceDetectionRun(
                PairedFaceObservation(frameId, false, null, null, null, valid = false),
                System.nanoTime() - started,
                detection.faceCount,
                detection.eligibleFaceCount,
                "ML Kit 检测异常：" + detection.errorMessage
            )
        }

        val faceBoxes = detection.faces.map { face ->
            NormalizedFaceBox(
                face.left / bitmap.width.toFloat(),
                face.top / bitmap.height.toFloat(),
                face.right / bitmap.width.toFloat(),
                face.bottom / bitmap.height.toFloat()
            )
        }
        val eligible = detection.faces.filter { face ->
            face.left.isFinite() && face.top.isFinite() &&
                face.right.isFinite() && face.bottom.isFinite() &&
                face.right > face.left && face.bottom > face.top &&
                (face.right - face.left) / bitmap.width.toFloat() >= 0.05f &&
                faceVisibleAreaRatio(face, bitmap.width, bitmap.height) >= MIN_VISIBLE_FACE_AREA_RATIO
        }
        if (eligible.isEmpty()) {
            return FaceDetectionRun(
                PairedFaceObservation(frameId, false, null, null, null, valid = true),
                System.nanoTime() - started,
                detection.faceCount,
                0,
                if (detection.faceCount > 0) "ML Kit 检测到人脸，但没有人脸框满足宽度≥5%、可见面积≥45%。" else null,
                faceBoxes = faceBoxes
            )
        }

        val face = eligible.maxByOrNull { candidate ->
            val index = detection.faces.indexOf(candidate)
            val pose = detection.poseData.getOrNull(index)
            val contourBonus = if (pose != null &&
                pose.leftEyeContour.size >= 6 && pose.rightEyeContour.size >= 6
            ) 1_000_000f else 0f
            contourBonus + (candidate.right - candidate.left) * (candidate.bottom - candidate.top)
        }!!
        val pose = detection.poseData.getOrNull(detection.faces.indexOf(face))
        val faceBox = NormalizedFaceBox(
            face.left / bitmap.width.toFloat(),
            face.top / bitmap.height.toFloat(),
            face.right / bitmap.width.toFloat(),
            face.bottom / bitmap.height.toFloat()
        )
        val rightEye = face.keypoints.getOrNull(0)
        val leftEye = face.keypoints.getOrNull(1)
        val eyeLineRoll = if (rightEye != null && leftEye != null &&
            rightEye.x.isFinite() && rightEye.y.isFinite() &&
            leftEye.x.isFinite() && leftEye.y.isFinite()
        ) {
            var angle = Math.toDegrees(
                atan2((leftEye.y - rightEye.y).toDouble(), (leftEye.x - rightEye.x).toDouble())
            ).toFloat()
            if (angle > 90f) angle -= 180f
            if (angle < -90f) angle += 180f
            angle
        } else null

        if (pose == null || pose.leftEyeContour.size < 6 || pose.rightEyeContour.size < 6) {
            val unknown = PairedEyeObservation(PairedEyeState.UNKNOWN)
            return FaceDetectionRun(
                PairedFaceObservation(
                    frameId, true, faceBox, unknown, unknown, valid = false,
                    yawDegrees = pose?.eulerYDegrees,
                    pitchDegrees = pose?.eulerXDegrees,
                    rollEulerDegrees = pose?.eulerZDegrees,
                    eyeLineRollDegrees = eyeLineRoll
                ),
                System.nanoTime() - started,
                detection.faceCount,
                eligible.size,
                "ML Kit 已检测到人脸，但左右眼完整轮廓不足；独立旋转恢复后仍无法形成双眼裁剪。",
                faceBoxes = faceBoxes
            )
        }

        return try {
            val eyes = eyeClassifier.classifyContours(
                bitmap,
                pose.leftEyeContour,
                pose.rightEyeContour,
                pose.eulerXDegrees,
                pose.eulerYDegrees,
                pose.eulerZDegrees
            )
            val left = eyes.leftEye.observation
            val right = eyes.rightEye.observation
            // Saved-image result rows need the predictions, not the live preview bitmap.
            eyes.contourCropPreview?.recycle()
            val cropErrors = listOfNotNull(
                eyes.leftEye.errorMessage?.let { "左眼：" + it },
                eyes.rightEye.errorMessage?.let { "右眼：" + it }
            )
            FaceDetectionRun(
                PairedFaceObservation(
                    frameId = frameId,
                    faceDetected = true,
                    faceBox = faceBox,
                    leftEye = left,
                    rightEye = right,
                    valid = left.state != PairedEyeState.UNKNOWN &&
                        right.state != PairedEyeState.UNKNOWN,
                    yawDegrees = pose.eulerYDegrees,
                    pitchDegrees = pose.eulerXDegrees,
                    rollEulerDegrees = pose.eulerZDegrees,
                    eyeLineRollDegrees = eyeLineRoll
                ),
                System.nanoTime() - started,
                detection.faceCount,
                eligible.size,
                cropErrors.takeIf { it.isNotEmpty() }?.joinToString("；"),
                faceBoxes = faceBoxes
            )
        } catch (error: Exception) {
            FaceDetectionRun(
                PairedFaceObservation(frameId, true, faceBox, null, null, valid = false),
                System.nanoTime() - started,
                detection.faceCount,
                eligible.size,
                "ML Kit 眼轮廓 OCEC-S 分析异常：" + error.javaClass.simpleName +
                    ": " + (error.message ?: "未知错误"),
                faceBoxes = faceBoxes
            )
        }
    }

    private fun correctness(
        observation: PairedEyeObservation?,
        groundTruth: SampleEyeLabel,
        visibility: SampleEyeVisibility
    ): Boolean? {
        if (visibility != SampleEyeVisibility.VISIBLE) return null
        val expected = when (groundTruth) {
            SampleEyeLabel.OPEN -> PairedEyeState.OPEN
            SampleEyeLabel.CLOSED -> PairedEyeState.CLOSED
            SampleEyeLabel.UNCERTAIN -> return null
        }
        val actual = observation?.state ?: PairedEyeState.UNKNOWN
        return if (actual == PairedEyeState.UNKNOWN) null else actual == expected
    }

    private fun rotateBitmap(source: Bitmap, degrees: Float): Bitmap {
        val normalized = ((degrees % 360f) + 360f) % 360f
        if (normalized == 0f) return source
        val matrix = Matrix().apply { postRotate(normalized) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
    }

    /**
     * BlazeFace and ML Kit run independently on the same saved pixels.
     * Both use OCEC-S for eye-state classification so the comparison isolates
     * face/eye localization and crop geometry rather than classifier differences.
     */
    private fun detect(
        bitmap: Bitmap,
        frameId: Long,
        faceDetector: MediaPipeBlazeFaceDetector,
        eyeClassifier: OcecEyeClassifier
    ): FaceDetectionRun {
        val started = System.nanoTime()
        val detection = faceDetector.detect(bitmap)
        if (detection.errorMessage != null) {
            return FaceDetectionRun(
                PairedFaceObservation(frameId, false, null, null, null, valid = false),
                System.nanoTime() - started,
                detection.faceCount,
                detection.eligibleFaceCount,
                "BlazeFace 检测异常：" + detection.errorMessage
            )
        }

        val faceBoxes = detection.faces.map { face ->
            NormalizedFaceBox(
                face.left / bitmap.width.toFloat(),
                face.top / bitmap.height.toFloat(),
                face.right / bitmap.width.toFloat(),
                face.bottom / bitmap.height.toFloat()
            )
        }
        val eligibleFaces = detection.faces.filter { face ->
            face.left.isFinite() && face.top.isFinite() &&
                face.right.isFinite() && face.bottom.isFinite() &&
                face.right > face.left && face.bottom > face.top &&
                (face.right - face.left) / bitmap.width.toFloat() >= 0.05f &&
                faceVisibleAreaRatio(face, bitmap.width, bitmap.height) >= MIN_VISIBLE_FACE_AREA_RATIO
        }
        if (eligibleFaces.isEmpty()) {
            return FaceDetectionRun(
                PairedFaceObservation(frameId, false, null, null, null, valid = true),
                System.nanoTime() - started,
                detection.faceCount,
                0,
                faceBoxes = faceBoxes
            )
        }
        return try {
            // Do not fail a frame just because more than one face passes size checks.
            // Choose the largest eligible face, consistent with prominent-face selection. 
            val face = eligibleFaces.maxByOrNull {
                (it.right - it.left) * (it.bottom - it.top)
            }!!
            val eyes = eyeClassifier.classify(bitmap, face)
            val rightPoint = face.keypoints.getOrNull(0)
            val leftPoint = face.keypoints.getOrNull(1)
            val eyeLineAngle = if (leftPoint != null && rightPoint != null) {
                val dx = leftPoint.x - rightPoint.x
                val dy = leftPoint.y - rightPoint.y
                if (dx.isFinite() && dy.isFinite() &&
                    kotlin.math.hypot(dx.toDouble(), dy.toDouble()) >= 4.0
                ) {
                    var angle = Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat()
                    if (angle > 90f) angle -= 180f
                    if (angle < -90f) angle += 180f
                    angle
                } else null
            } else null

            FaceDetectionRun(
                observation = PairedFaceObservation(
                    frameId = frameId,
                    faceDetected = true,
                    faceBox = NormalizedFaceBox(
                        face.left / bitmap.width.toFloat(),
                        face.top / bitmap.height.toFloat(),
                        face.right / bitmap.width.toFloat(),
                        face.bottom / bitmap.height.toFloat()
                    ),
                    leftEye = eyes.leftEye.observation,
                    rightEye = eyes.rightEye.observation,
                    valid = true,
                    eyeLineRollDegrees = eyeLineAngle
                ),
                elapsedNanos = System.nanoTime() - started,
                detectedFaceCount = detection.faceCount,
                eligibleFaceCount = eligibleFaces.size,
                faceBoxes = faceBoxes
            )
        } catch (error: Exception) {
            FaceDetectionRun(
                PairedFaceObservation(frameId, true, null, null, null, valid = false),
                System.nanoTime() - started,
                detection.faceCount,
                eligibleFaces.size,
                "OCEC-S 双眼分析异常：" + error.javaClass.simpleName +
                    ": " + (error.message ?: "未知错误"),
                faceBoxes = faceBoxes
            )
        }
    }
}
