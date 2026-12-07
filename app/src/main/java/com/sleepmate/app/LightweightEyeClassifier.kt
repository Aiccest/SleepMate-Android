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

internal data class LightweightEyePrediction(
    val observation: PairedEyeObservation,
    val cropBounds: Rect?,
    val errorMessage: String? = null
)

internal data class LightweightFaceEyePrediction(
    val leftEye: LightweightEyePrediction,
    val rightEye: LightweightEyePrediction,
    val elapsedNanos: Long
)

/**
 * OpenVINO Model Zoo open-closed-eye-0001, converted from ONNX to TFLite.
 * Input: 32x32 BGR, normalized as (pixel - 127) / 255.
 * Output classes are [open, closed]. BlazeFace keypoints provide crop centers only.
 */
internal class LightweightEyeClassifier(context: Context) : Closeable {
    companion object {
        private const val MODEL_ASSET = "open_closed_eye.tflite"
        private const val INPUT_WIDTH = 32
        private const val INPUT_HEIGHT = 32
        private const val RIGHT_EYE_KEYPOINT_INDEX = 0
        private const val LEFT_EYE_KEYPOINT_INDEX = 1
        private const val OPEN_THRESHOLD = 0.5f
        private const val EYE_CROP_SIZE_FACE_RATIO = 0.20f
        private const val MIN_SOURCE_CROP_SIZE = 12
        private const val MAX_SOURCE_CROP_SIZE = 120
    }

    private val lock = Any()
    private val interpreter: Interpreter
    private val inputBuffer = ByteBuffer
        .allocateDirect(INPUT_WIDTH * INPUT_HEIGHT * 3 * 4)
        .order(ByteOrder.nativeOrder())
    private val outputBuffer: ByteBuffer
    private val inputShape: IntArray
    private val inputIsNhwc: Boolean

    init {
        val modelBytes = context.applicationContext.assets.open(MODEL_ASSET).use { it.readBytes() }
        val modelBuffer = ByteBuffer.allocateDirect(modelBytes.size).order(ByteOrder.nativeOrder())
        modelBuffer.put(modelBytes)
        modelBuffer.rewind()
        interpreter = Interpreter(
            modelBuffer,
            Interpreter.Options().setNumThreads(2).setUseXNNPACK(true)
        )
        val inputTensor = interpreter.getInputTensor(0)
        inputShape = inputTensor.shape()
        require(inputShape.contentEquals(intArrayOf(1, INPUT_HEIGHT, INPUT_WIDTH, 3)) ||
            inputShape.contentEquals(intArrayOf(1, 3, INPUT_HEIGHT, INPUT_WIDTH))
        ) { "Unexpected eye CNN input shape: ${inputShape.contentToString()}" }
        require(inputTensor.dataType() == org.tensorflow.lite.DataType.FLOAT32) {
            "Unexpected eye CNN input type"
        }
        inputIsNhwc = inputShape[1] == INPUT_HEIGHT
        val outputTensor = interpreter.getOutputTensor(0)
        require(outputTensor.numElements() == 2 &&
            outputTensor.dataType() == org.tensorflow.lite.DataType.FLOAT32
        ) { "Unexpected eye CNN output tensor" }
        outputBuffer = ByteBuffer.allocateDirect(outputTensor.numElements() * 4)
            .order(ByteOrder.nativeOrder())
    }

    private val resizedEye = Bitmap.createBitmap(INPUT_WIDTH, INPUT_HEIGHT, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(resizedEye)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)

    fun classify(bitmap: Bitmap, face: MediaPipeFaceBox): LightweightFaceEyePrediction = synchronized(lock) {
        val started = System.nanoTime()
        val right = classifyEye(bitmap, face, RIGHT_EYE_KEYPOINT_INDEX)
        val left = classifyEye(bitmap, face, LEFT_EYE_KEYPOINT_INDEX)
        LightweightFaceEyePrediction(leftEye = left, rightEye = right, elapsedNanos = System.nanoTime() - started)
    }

    private fun classifyEye(bitmap: Bitmap, face: MediaPipeFaceBox, keypointIndex: Int): LightweightEyePrediction {
        if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) return unknown("输入图像无效")
        val faceWidth = face.right - face.left
        val faceHeight = face.bottom - face.top
        if (!faceWidth.isFinite() || !faceHeight.isFinite() || faceWidth <= 0f || faceHeight <= 0f) {
            return unknown("人脸框无效")
        }
        if (keypointIndex !in face.keypoints.indices) return unknown("缺少眼部关键点")
        val eye = face.keypoints[keypointIndex]
        if (!eye.x.isFinite() || !eye.y.isFinite() ||
            eye.x < face.left || eye.x > face.right || eye.y < face.top || eye.y > face.bottom
        ) return unknown("眼部关键点无效或超出人脸框")

        val cropSize = (faceWidth * EYE_CROP_SIZE_FACE_RATIO).roundToInt().coerceAtMost(MAX_SOURCE_CROP_SIZE)
        if (cropSize < MIN_SOURCE_CROP_SIZE) return unknown("眼部原始像素不足")
        val half = cropSize / 2f
        val left = (eye.x - half).roundToInt()
        val top = (eye.y - half).roundToInt()
        val right = left + cropSize
        val bottom = top + cropSize
        if (left < 0 || top < 0 || right > bitmap.width || bottom > bitmap.height) {
            return unknown("眼部区域超出图像边界")
        }
        if (left < face.left || top < face.top || right > face.right || bottom > face.bottom) {
            return unknown("眼部裁剪区域不完整")
        }

        val bounds = Rect(left, top, right, bottom)
        return try {
            canvas.drawColor(android.graphics.Color.BLACK)
            canvas.drawBitmap(bitmap, bounds, RectF(0f, 0f, INPUT_WIDTH.toFloat(), INPUT_HEIGHT.toFloat()), paint)
            val pixels = IntArray(INPUT_WIDTH * INPUT_HEIGHT)
            resizedEye.getPixels(pixels, 0, INPUT_WIDTH, 0, 0, INPUT_WIDTH, INPUT_HEIGHT)
            val bgr = FloatArray(INPUT_WIDTH * INPUT_HEIGHT * 3)
            for (i in pixels.indices) {
                val pixel = pixels[i]
                val red = (pixel shr 16) and 0xff
                val green = (pixel shr 8) and 0xff
                val blue = pixel and 0xff
                bgr[i * 3] = (blue - 127f) / 255f
                bgr[i * 3 + 1] = (green - 127f) / 255f
                bgr[i * 3 + 2] = (red - 127f) / 255f
            }
            inputBuffer.clear()
            if (inputIsNhwc) {
                for (value in bgr) inputBuffer.putFloat(value)
            } else {
                val planeSize = INPUT_WIDTH * INPUT_HEIGHT
                for (channel in 0..2) {
                    for (pixel in 0 until planeSize) inputBuffer.putFloat(bgr[pixel * 3 + channel])
                }
            }
            inputBuffer.rewind()
            outputBuffer.clear()
            interpreter.run(inputBuffer, outputBuffer)
            outputBuffer.rewind()
            val probabilities = FloatArray(2) { outputBuffer.float }
            val openProbability = probabilities[0]
            val closedProbability = probabilities[1]
            if (!openProbability.isFinite() || !closedProbability.isFinite() ||
                openProbability !in 0f..1f || closedProbability !in 0f..1f
            ) {
                unknown("轻量 CNN 输出概率无效", bounds)
            } else {
                val state = if (openProbability >= OPEN_THRESHOLD) PairedEyeState.OPEN else PairedEyeState.CLOSED
                LightweightEyePrediction(
                    observation = PairedEyeObservation(
                        state = state,
                        openProbability = openProbability,
                        landmarkDetected = true,
                        contourPointCount = 0
                    ),
                    cropBounds = bounds
                )
            }
        } catch (error: Exception) {
            unknown("轻量 CNN 推理异常：${error.javaClass.simpleName}: ${error.message ?: "未知错误"}", bounds)
        }
    }

    private fun unknown(message: String, bounds: Rect? = null) = LightweightEyePrediction(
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
