package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt

internal data class OcecEyePrediction(
    val observation: PairedEyeObservation,
    val cropBounds: Rect?,
    val errorMessage: String? = null
)

internal data class OcecFaceEyePrediction(
    val leftEye: OcecEyePrediction,
    val rightEye: OcecEyePrediction,
    val elapsedNanos: Long,
    /** Exact two contour-derived crops used by the ML Kit path, side by side. */
    val contourCropPreview: Bitmap? = null
)

/**
 * OCEC-S open/closed eye classifier.
 *
 * The model is a 24x40 RGB classifier exported to Float32 TFLite. It uses the
 * application's existing TensorFlow Lite runtime; ONNX Runtime is not used
 * on Android. BlazeFace keypoints provide eye centers only, so conservative
 * complete ML Kit eye contours define both model crops; invalid crops stay UNKNOWN.
 */
internal class OcecEyeClassifier(context: Context) : Closeable {
    companion object {
        private const val MODEL_ASSET = "ocec_s_float32.tflite"
        private const val INPUT_WIDTH = 40
        private const val INPUT_HEIGHT = 24
        private const val RIGHT_EYE_KEYPOINT_INDEX = 0
        private const val LEFT_EYE_KEYPOINT_INDEX = 1

        // Single experiment threshold:  >= 0.18 is OPEN; < 0.18 is CLOSED.
        // Technical failures and invalid crops/outputs remain UNKNOWN.
        private const val OPEN_THRESHOLD = 0.18f

        // OCEC training crops are commonly about 21x11 pixels before resize.
        private const val EYE_CROP_WIDTH_FACE_RATIO = 0.105f
        private const val EYE_CROP_HEIGHT_TO_WIDTH = 0.60f
        private const val MIN_SOURCE_CROP_WIDTH = 10
        private const val MIN_SOURCE_CROP_HEIGHT = 5
        private const val MAX_SOURCE_CROP_WIDTH = 80
        private const val MAX_SOURCE_CROP_HEIGHT = 50
    }

    private val lock = Any()
    private val interpreter: Interpreter
    private val inputBuffer = ByteBuffer
        .allocateDirect(INPUT_WIDTH * INPUT_HEIGHT * 3 * 4)
        .order(ByteOrder.nativeOrder())
    private val output = FloatArray(1)
    private val resizedEye = Bitmap.createBitmap(INPUT_WIDTH, INPUT_HEIGHT, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(resizedEye)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)

    init {
        val modelBytes = context.applicationContext.assets.open(MODEL_ASSET).use { it.readBytes() }
        val modelBuffer = ByteBuffer.allocateDirect(modelBytes.size).order(ByteOrder.nativeOrder())
        modelBuffer.put(modelBytes)
        modelBuffer.rewind()
        interpreter = Interpreter(
            modelBuffer,
            Interpreter.Options().setNumThreads(2).setUseXNNPACK(true)
        )
        val inputShape = interpreter.getInputTensor(0).shape()
        require(inputShape.contentEquals(intArrayOf(1, INPUT_HEIGHT, INPUT_WIDTH, 3))) {
            "Unexpected OCEC-S input shape: ${inputShape.contentToString()}"
        }
        val outputShape = interpreter.getOutputTensor(0).shape()
        require(outputShape.contentEquals(intArrayOf(1))) {
            "Unexpected OCEC-S output shape: ${outputShape.contentToString()}"
        }
    }

    @Deprecated("Only ML Kit full-contour classification is supported")
    fun classify(bitmap: Bitmap, face: FaceBox): OcecFaceEyePrediction = synchronized(lock) {
        val started = System.nanoTime()
        val right = classifyEye(
            bitmap = bitmap,
            face = face,
            keypointIndex = RIGHT_EYE_KEYPOINT_INDEX
        )
        val left = classifyEye(
            bitmap = bitmap,
            face = face,
            keypointIndex = LEFT_EYE_KEYPOINT_INDEX
        )
        OcecFaceEyePrediction(
            leftEye = left,
            rightEye = right,
            elapsedNanos = System.nanoTime() - started
        )
    }

    /**
     * Classify ML Kit's complete eye contours directly. Unlike the BlazeFace path,
     * the crop geometry comes from every contour point, not just an eye-center point.
     * Euler X/Y enlarge the crop for pitch/yaw foreshortening; Euler Z is checked
     * against the contour principal axis before it is used as the roll reference.
     */
    fun classifyContours(
        bitmap: Bitmap,
        leftContour: List<FaceKeypoint>,
        rightContour: List<FaceKeypoint>,
        eulerXDegrees: Float,
        eulerYDegrees: Float,
        eulerZDegrees: Float
    ): OcecFaceEyePrediction = synchronized(lock) {
        val started = System.nanoTime()
        val leftCrop = createContourEyeCrop(bitmap, leftContour, eulerXDegrees, eulerYDegrees, eulerZDegrees)
        val rightCrop = createContourEyeCrop(bitmap, rightContour, eulerXDegrees, eulerYDegrees, eulerZDegrees)
        val left = leftCrop?.let { classifyPreparedCrop(it.first, it.second) }
            ?: unknown("ML Kit 左眼轮廓不足或无法形成有效裁剪")
        val right = rightCrop?.let { classifyPreparedCrop(it.first, it.second) }
            ?: unknown("ML Kit 右眼轮廓不足或无法形成有效裁剪")
        val preview = if (leftCrop != null && rightCrop != null) {
            runCatching {
                val h = maxOf(leftCrop.first.height, rightCrop.first.height)
                val w = maxOf(leftCrop.first.width, rightCrop.first.width)
                Bitmap.createBitmap(w * 2, h, Bitmap.Config.ARGB_8888).also { combined ->
                    val c = Canvas(combined)
                    val p = Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)
                    c.drawBitmap(leftCrop.first, null, Rect(0, 0, w, h), p)
                    c.drawBitmap(rightCrop.first, null, Rect(w, 0, w * 2, h), p)
                }
            }.getOrNull()
        } else null
        leftCrop?.first?.recycle()
        rightCrop?.first?.recycle()
        OcecFaceEyePrediction(left, right, System.nanoTime() - started, preview)
    }

    private fun createContourEyeCrop(
        source: Bitmap,
        contour: List<FaceKeypoint>,
        eulerXDegrees: Float,
        eulerYDegrees: Float,
        eulerZDegrees: Float
    ): Pair<Bitmap, Rect>? {
        if (source.isRecycled || contour.size < 6 ||
            contour.any { !it.x.isFinite() || !it.y.isFinite() }
        ) return null
        val cx = contour.map { it.x }.average().toFloat()
        val cy = contour.map { it.y }.average().toFloat()
        var xx = 0.0
        var yy = 0.0
        var xy = 0.0
        contour.forEach {
            val dx = (it.x - cx).toDouble()
            val dy = (it.y - cy).toDouble()
            xx += dx * dx
            yy += dy * dy
            xy += dx * dy
        }
        val contourAngle = (0.5 * kotlin.math.atan2(2.0 * xy, xx - yy)).toFloat()
        val contourDegrees = Math.toDegrees(contourAngle.toDouble()).toFloat()
        fun angleDelta(a: Float, b: Float): Float {
            val d = (a - b + 540f) % 360f - 180f
            return kotlin.math.abs(d)
        }
        // ML Kit Euler Z is a cross-check/reference, while the contour remains the
        // geometric source of truth when pose and contour disagree.
        val poseRoll = -eulerZDegrees
        val selectedAngle = if (poseRoll.isFinite() &&
            angleDelta(contourDegrees, poseRoll) <= 30f
        ) Math.toRadians(poseRoll.toDouble()).toFloat() else contourAngle
        val ux = kotlin.math.cos(selectedAngle)
        val uy = kotlin.math.sin(selectedAngle)
        val vx = -uy
        val vy = ux
        val projected = contour.map {
            val dx = it.x - cx
            val dy = it.y - cy
            (dx * ux + dy * uy) to (dx * vx + dy * vy)
        }
        val minU = projected.minOf { it.first }
        val maxU = projected.maxOf { it.first }
        val minV = projected.minOf { it.second }
        val maxV = projected.maxOf { it.second }
        val yaw = kotlin.math.abs(eulerYDegrees).coerceIn(0f, 65f)
        val pitch = kotlin.math.abs(eulerXDegrees).coerceIn(0f, 65f)
        val yawExpansion = (1f / kotlin.math.cos(Math.toRadians(yaw.toDouble())).toFloat())
            .coerceIn(1f, 2.37f)
        val pitchExpansion = (1f / kotlin.math.cos(Math.toRadians(pitch.toDouble())).toFloat())
            .coerceIn(1f, 2.37f)
        val cropWidth = (maxU - minU).coerceAtLeast(1f) * 1.35f * (1f + (yawExpansion - 1f) * 0.65f)
        val cropHeight = (maxV - minV).coerceAtLeast(1f) * 1.75f * (1f + (pitchExpansion - 1f) * 0.65f)
        if (cropWidth < 6f || cropHeight < 4f ||
            cropWidth > source.width * 0.45f || cropHeight > source.height * 0.35f
        ) return null
        val halfW = cropWidth / 2f
        val halfH = cropHeight / 2f
        fun point(u: Float, v: Float) = android.graphics.PointF(
            cx + ux * u + vx * v,
            cy + uy * u + vy * v
        )
        val corners = listOf(
            point(-halfW, -halfH), point(halfW, -halfH),
            point(halfW, halfH), point(-halfW, halfH)
        )
        if (corners.any { it.x < 0f || it.y < 0f || it.x > source.width || it.y > source.height }) return null
        val region = OrientedRegion(
            cx, cy, cropWidth, cropHeight,
            Math.toDegrees(selectedAngle.toDouble()).toFloat(), corners
        )
        val crop = cropOrientedRegion(source, region) ?: return null
        val bounds = Rect(
            corners.minOf { it.x }.toInt().coerceAtLeast(0),
            corners.minOf { it.y }.toInt().coerceAtLeast(0),
            corners.maxOf { it.x }.toInt().coerceAtMost(source.width),
            corners.maxOf { it.y }.toInt().coerceAtMost(source.height)
        )
        return crop to bounds
    }

    private fun classifyPreparedCrop(crop: Bitmap, bounds: Rect): OcecEyePrediction {
        if (crop.isRecycled || crop.width < 4 || crop.height < 3) return unknown("轮廓裁剪图无效", bounds)
        return try {
            canvas.drawColor(android.graphics.Color.BLACK)
            canvas.drawBitmap(
                crop, null, RectF(0f, 0f, INPUT_WIDTH.toFloat(), INPUT_HEIGHT.toFloat()), paint
            )
            val pixels = IntArray(INPUT_WIDTH * INPUT_HEIGHT)
            resizedEye.getPixels(pixels, 0, INPUT_WIDTH, 0, 0, INPUT_WIDTH, INPUT_HEIGHT)
            inputBuffer.clear()
            for (pixel in pixels) {
                inputBuffer.putFloat(((pixel shr 16) and 0xff) / 255f)
                inputBuffer.putFloat(((pixel shr 8) and 0xff) / 255f)
                inputBuffer.putFloat((pixel and 0xff) / 255f)
            }
            inputBuffer.rewind()
            output[0] = Float.NaN
            interpreter.run(inputBuffer, output)
            val probability = output[0]
            if (!probability.isFinite() || probability !in 0f..1f) {
                unknown("OCEC 输出概率无效", bounds)
            } else {
                OcecEyePrediction(
                    PairedEyeObservation(
                        if (probability >= OPEN_THRESHOLD) PairedEyeState.OPEN else PairedEyeState.CLOSED,
                        openProbability = probability,
                        landmarkDetected = true,
                        contourPointCount = 0
                    ),
                    bounds
                )
            }
        } catch (error: Exception) {
            unknown("OCEC 轮廓裁剪推理异常：${error.javaClass.simpleName}: ${error.message ?: "未知错误"}", bounds)
        }
    }

    private fun classifyEye(
        bitmap: Bitmap,
        face: FaceBox,
        keypointIndex: Int
    ): OcecEyePrediction {
        if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) {
            return unknown("输入图像无效")
        }
        val faceWidth = face.right - face.left
        val faceHeight = face.bottom - face.top
        if (!faceWidth.isFinite() || !faceHeight.isFinite() ||
            faceWidth <= 0f || faceHeight <= 0f
        ) {
            return unknown("人脸框无效")
        }
        if (keypointIndex !in face.keypoints.indices) {
            return unknown("缺少眼部关键点")
        }
        val eye = face.keypoints[keypointIndex]
        if (!eye.x.isFinite() || !eye.y.isFinite() ||
            eye.x < face.left || eye.x > face.right ||
            eye.y < face.top || eye.y > face.bottom
        ) {
            return unknown("眼部关键点无效或超出人脸框")
        }

        val rawWidth = faceWidth * EYE_CROP_WIDTH_FACE_RATIO
        val cropWidth = rawWidth.roundToInt()
            .coerceAtMost(MAX_SOURCE_CROP_WIDTH)
        val cropHeight = (cropWidth * EYE_CROP_HEIGHT_TO_WIDTH).roundToInt()
            .coerceAtMost(MAX_SOURCE_CROP_HEIGHT)
        if (cropWidth < MIN_SOURCE_CROP_WIDTH || cropHeight < MIN_SOURCE_CROP_HEIGHT) {
            return unknown("眼部原始像素不足")
        }

        val halfWidth = cropWidth / 2f
        val halfHeight = cropHeight / 2f
        val left = (eye.x - halfWidth).roundToInt()
        val top = (eye.y - halfHeight).roundToInt()
        val right = left + cropWidth
        val bottom = top + cropHeight
        if (left < 0 || top < 0 || right > bitmap.width || bottom > bitmap.height) {
            return unknown("眼部区域超出图像边界")
        }
        if (left < face.left || top < face.top ||
            right > face.right || bottom > face.bottom
        ) {
            return unknown("眼部裁剪区域不完整")
        }

        val bounds = Rect(left, top, right, bottom)
        return try {
            canvas.drawColor(android.graphics.Color.BLACK)
            canvas.drawBitmap(
                bitmap,
                bounds,
                RectF(0f, 0f, INPUT_WIDTH.toFloat(), INPUT_HEIGHT.toFloat()),
                paint
            )
            val pixels = IntArray(INPUT_WIDTH * INPUT_HEIGHT)
            resizedEye.getPixels(pixels, 0, INPUT_WIDTH, 0, 0, INPUT_WIDTH, INPUT_HEIGHT)
            inputBuffer.clear()
            for (pixel in pixels) {
                // OCEC training preprocessing: RGB ToTensor(), range [0, 1],
                // with mean=[0,0,0] and std=[1,1,1].
                inputBuffer.putFloat(((pixel shr 16) and 0xff) / 255f)
                inputBuffer.putFloat(((pixel shr 8) and 0xff) / 255f)
                inputBuffer.putFloat((pixel and 0xff) / 255f)
            }
            inputBuffer.rewind()
            output[0] = Float.NaN
            interpreter.run(inputBuffer, output)
            val probability = output[0]
            if (!probability.isFinite() || probability < 0f || probability > 1f) {
                unknown("OCEC 输出概率无效", bounds)
            } else {
                val state = if (probability >= OPEN_THRESHOLD) {
                    PairedEyeState.OPEN
                } else {
                    PairedEyeState.CLOSED
                }
                OcecEyePrediction(
                    observation = PairedEyeObservation(
                        state = state,
                        openProbability = probability,
                        landmarkDetected = true,
                        contourPointCount = 0
                    ),
                    cropBounds = bounds
                )
            }
        } catch (error: Exception) {
            unknown(
                "OCEC 推理异常：${error.javaClass.simpleName}: ${error.message ?: "未知错误"}",
                bounds
            )
        }
    }

    private fun unknown(message: String, bounds: Rect? = null) = OcecEyePrediction(
        observation = PairedEyeObservation(
            state = PairedEyeState.UNKNOWN,
            openProbability = null,
            landmarkDetected = false,
            contourPointCount = 0
        ),
        cropBounds = bounds,
        errorMessage = message
    )

    override fun close() = synchronized(lock) {
        interpreter.close()
        resizedEye.recycle()
    }
}
