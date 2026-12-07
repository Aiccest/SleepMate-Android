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
    val elapsedNanos: Long
)

/**
 * OCEC-S open/closed eye classifier.
 *
 * The model is a 24x40 RGB classifier exported to Float32 TFLite. It uses the
 * application's existing TensorFlow Lite runtime; ONNX Runtime is not used
 * on Android. BlazeFace keypoints provide eye centers only, so conservative
 * face-relative crops are used and undersized/out-of-frame crops stay UNKNOWN.
 */
internal class OcecEyeClassifier(context: Context) : Closeable {
    companion object {
        private const val MODEL_ASSET = "ocec_s_float32.tflite"
        private const val INPUT_WIDTH = 40
        private const val INPUT_HEIGHT = 24
        private const val RIGHT_EYE_KEYPOINT_INDEX = 0
        private const val LEFT_EYE_KEYPOINT_INDEX = 1

        // Keep an uncertainty band rather than forcing borderline outputs
        // into OPEN/CLOSED. These are experiment thresholds, not sleep rules.
        private const val OPEN_THRESHOLD = 0.65f
        private const val CLOSED_THRESHOLD = 0.35f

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

    fun classify(bitmap: Bitmap, face: MediaPipeFaceBox): OcecFaceEyePrediction = synchronized(lock) {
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

    private fun classifyEye(
        bitmap: Bitmap,
        face: MediaPipeFaceBox,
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
                val state = when {
                    probability >= OPEN_THRESHOLD -> PairedEyeState.OPEN
                    probability <= CLOSED_THRESHOLD -> PairedEyeState.CLOSED
                    else -> PairedEyeState.UNKNOWN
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
