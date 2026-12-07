package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.Tensor
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.roundToInt

internal data class EyeModelProbability(
    val open: Float? = null,
    val closed: Float? = null,
    val state: String = "无法判断",
    val reason: String? = null
)

internal data class FaceEyeModelResult(
    val rightEye: EyeModelProbability,
    val leftEye: EyeModelProbability,
    val elapsedMs: Long
)

/**
 * Experimental eye-state classifier based on Open Model Zoo open-closed-eye-0001.
 *
 * This class is only used by the recognition experiment screen. It does not
 * participate in ProtectionService or any production sleep decision.
 */
internal class OpenClosedEyeClassifier(context: Context) : Closeable {
    private val interpreter: Interpreter
    private val inputTensor: Tensor
    private val outputTensor: Tensor
    private val inputShape: IntArray
    private val channelsFirst: Boolean
    private val inputType: DataType
    private val outputType: DataType
    private val inputQuantization: Tensor.QuantizationParams
    private val outputQuantization: Tensor.QuantizationParams

    init {
        val modelBytes = context.assets.open(MODEL_ASSET).use { it.readBytes() }
        val modelBuffer = ByteBuffer.allocateDirect(modelBytes.size)
            .order(ByteOrder.nativeOrder())
            .apply {
                put(modelBytes)
                rewind()
            }
        interpreter = Interpreter(modelBuffer, Interpreter.Options().setNumThreads(2))
        inputTensor = interpreter.getInputTensor(0)
        outputTensor = interpreter.getOutputTensor(0)
        inputShape = inputTensor.shape()
        require(inputShape.size == 4 && inputShape[0] == 1) {
            "Unsupported eye model input shape: ${inputShape.contentToString()}"
        }
        channelsFirst = inputShape[1] == 3
        require(channelsFirst || inputShape[3] == 3) {
            "Eye model input must have 3 color channels: ${inputShape.contentToString()}"
        }
        inputType = inputTensor.dataType()
        outputType = outputTensor.dataType()
        inputQuantization = inputTensor.quantizationParams()
        outputQuantization = outputTensor.quantizationParams()
    }

    fun classify(bitmap: Bitmap, face: NativeFaceBox): FaceEyeModelResult {
        val started = System.nanoTime()
        val unknown = EyeModelProbability(reason = "关键点不足或眼部区域不可用")
        if (face.landmarks.size < 2) {
            return FaceEyeModelResult(unknown, unknown, (System.nanoTime() - started) / 1_000_000L)
        }

        // libfacedetection's five-point order is subject-right eye, subject-left eye,
        // nose tip, and the two mouth corners.
        val right = face.landmarks[0]
        val left = face.landmarks[1]
        if (!right.x.isFinite() || !right.y.isFinite() || !left.x.isFinite() || !left.y.isFinite()) {
            return FaceEyeModelResult(
                EyeModelProbability(reason = "眼部关键点坐标无效"),
                EyeModelProbability(reason = "眼部关键点坐标无效"),
                (System.nanoTime() - started) / 1_000_000L
            )
        }

        val eyeDistance = hypot((left.x - right.x).toDouble(), (left.y - right.y).toDouble()).toFloat()
        val faceWidth = face.right - face.left
        if (!eyeDistance.isFinite() || faceWidth <= 0f ||
            eyeDistance < faceWidth * 0.10f || eyeDistance > faceWidth * 0.80f
        ) {
            return FaceEyeModelResult(
                EyeModelProbability(reason = "双眼关键点间距异常"),
                EyeModelProbability(reason = "双眼关键点间距异常"),
                (System.nanoTime() - started) / 1_000_000L
            )
        }

        val cropSize = (eyeDistance * 0.55f).roundToInt().coerceIn(14, 128)
        val rollDegrees = Math.toDegrees(
            atan2((left.y - right.y).toDouble(), (left.x - right.x).toDouble())
        ).toFloat()

        val rightResult = classifyEye(bitmap, right.x, right.y, cropSize, rollDegrees)
        val leftResult = classifyEye(bitmap, left.x, left.y, cropSize, rollDegrees)
        return FaceEyeModelResult(
            rightResult,
            leftResult,
            (System.nanoTime() - started) / 1_000_000L
        )
    }

    private fun classifyEye(
        source: Bitmap,
        centerX: Float,
        centerY: Float,
        cropSize: Int,
        rollDegrees: Float
    ): EyeModelProbability {
        val left = (centerX - cropSize / 2f).roundToInt()
        val top = (centerY - cropSize / 2f).roundToInt()
        if (left < 0 || top < 0 || left + cropSize > source.width || top + cropSize > source.height) {
            return EyeModelProbability(reason = "眼部裁剪超出图像边界")
        }

        var crop: Bitmap? = null
        var rotated: Bitmap? = null
        var resized: Bitmap? = null
        return try {
            crop = Bitmap.createBitmap(source, left, top, cropSize, cropSize)
            val absRoll = abs(rollDegrees)
            val modelInput = if (absRoll >= 1f && absRoll <= 60f) {
                val matrix = Matrix().apply { postRotate(-rollDegrees) }
                Bitmap.createBitmap(crop, 0, 0, crop.width, crop.height, matrix, true).also { rotated = it }
            } else {
                crop
            }
            resized = if (modelInput.width == INPUT_SIZE && modelInput.height == INPUT_SIZE) {
                modelInput
            } else {
                Bitmap.createScaledBitmap(modelInput, INPUT_SIZE, INPUT_SIZE, true)
            }
            val probabilities = runInference(resized!!)
            val open = probabilities.first
            val closed = probabilities.second
            val confidence = maxOf(open, closed)
            val state = when {
                confidence < MIN_CONFIDENCE -> "无法判断"
                open >= closed -> "睁开"
                else -> "闭合"
            }
            EyeModelProbability(open, closed, state)
        } catch (error: Exception) {
            EyeModelProbability(reason = error.javaClass.simpleName + ": " + (error.message ?: "推理失败"))
        } finally {
            if (resized != null && resized !== crop && resized !== rotated) runCatching { resized?.recycle() }
            if (rotated != null && rotated !== crop && rotated !== resized) runCatching { rotated?.recycle() }
            if (crop != null) runCatching { crop?.recycle() }
        }
    }

    private fun runInference(bitmap: Bitmap): Pair<Float, Float> {
        val input = ByteBuffer.allocateDirect(inputTensor.numBytes()).order(ByteOrder.nativeOrder())
        val width = inputShape[if (channelsFirst) 3 else 2]
        val height = inputShape[if (channelsFirst) 2 else 1]
        require(width == INPUT_SIZE && height == INPUT_SIZE) {
            "Unsupported eye model resolution: ${width}x${height}"
        }

        fun normalized(channel: Int, x: Int, y: Int): Float {
            val pixel = bitmap.getPixel(x, y)
            val value = when (channel) {
                0 -> pixel and 0xff       // B
                1 -> (pixel ushr 8) and 0xff
                else -> (pixel ushr 16) and 0xff
            }
            return (value - 127f) / 255f
        }

        fun putValue(value: Float) {
            when (inputType) {
                DataType.FLOAT32 -> input.putFloat(value)
                DataType.UINT8, DataType.INT8 -> {
                    val scale = inputQuantization.scale
                    require(scale > 0f) { "Quantized model input has no valid scale" }
                    val quantized = (value / scale + inputQuantization.zeroPoint).roundToInt()
                    if (inputType == DataType.UINT8) {
                        input.put(quantized.coerceIn(0, 255).toByte())
                    } else {
                        input.put(quantized.coerceIn(-128, 127).toByte())
                    }
                }
                else -> error("Unsupported eye model input type: $inputType")
            }
        }

        if (channelsFirst) {
            for (channel in 0..2) {
                for (y in 0 until height) for (x in 0 until width) putValue(normalized(channel, x, y))
            }
        } else {
            for (y in 0 until height) {
                for (x in 0 until width) {
                    for (channel in 0..2) putValue(normalized(channel, x, y))
                }
            }
        }
        input.rewind()

        val output = ByteBuffer.allocateDirect(outputTensor.numBytes()).order(ByteOrder.nativeOrder())
        interpreter.run(input, output)
        output.rewind()
        val outputCount = outputTensor.shape().fold(1) { acc, value -> acc * value }
        require(outputCount >= 2) { "Eye model output must contain open/closed scores" }
        val values = FloatArray(outputCount)
        when (outputType) {
            DataType.FLOAT32 -> output.asFloatBuffer().get(values)
            DataType.UINT8, DataType.INT8 -> {
                val scale = outputQuantization.scale
                require(scale > 0f) { "Quantized model output has no valid scale" }
                for (index in values.indices) {
                    val raw = if (outputType == DataType.UINT8) output.get().toInt() and 0xff else output.get().toInt()
                    values[index] = (raw - outputQuantization.zeroPoint) * scale
                }
            }
            else -> error("Unsupported eye model output type: $outputType")
        }

        var open = values[0]
        var closed = values[1]
        if (!open.isFinite() || !closed.isFinite()) error("Eye model returned non-finite scores")
        if (open !in 0f..1f || closed !in 0f..1f || abs(open + closed - 1f) > 0.15f) {
            val maxValue = maxOf(open, closed)
            val expOpen = kotlin.math.exp((open - maxValue).toDouble()).toFloat()
            val expClosed = kotlin.math.exp((closed - maxValue).toDouble()).toFloat()
            val total = expOpen + expClosed
            open = expOpen / total
            closed = expClosed / total
        }
        return open.coerceIn(0f, 1f) to closed.coerceIn(0f, 1f)
    }

    override fun close() {
        interpreter.close()
    }

    companion object {
        private const val MODEL_ASSET = "open_closed_eye.tflite"
        private const val INPUT_SIZE = 32
        private const val MIN_CONFIDENCE = 0.70f
    }
}
