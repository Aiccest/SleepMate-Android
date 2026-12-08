package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * OCEC-S open/closed eye classifier adapted to consume ML Kit's full-contour ROI.
 * Input: 40x24 RGB Float32 [0,1]. Output: P(open). Threshold follows the
 * experiment's previously selected OCEC-S setting (0.18).
 * Model source and MIT terms: assets/licenses/OCEC_LICENSE.txt.
 */
internal class OcecContourEyeClassifier(context: Context) : Closeable {
    companion object {
        private const val MODEL_ASSET = "ocec_s_float32.tflite"
        private const val INPUT_WIDTH = 40
        private const val INPUT_HEIGHT = 24
        private const val MIN_CROP_WIDTH = 10
        private const val MIN_CROP_HEIGHT = 5
        private const val OPEN_THRESHOLD = 0.18f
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
            "OCEC-S 输入尺寸不匹配：${inputShape.contentToString()}"
        }
        require(interpreter.getInputTensor(0).dataType() == org.tensorflow.lite.DataType.FLOAT32) {
            "OCEC-S 输入类型不是 FLOAT32"
        }
        val outputShape = interpreter.getOutputTensor(0).shape()
        require(outputShape.contentEquals(intArrayOf(1))) {
            "OCEC-S 输出尺寸不匹配：${outputShape.contentToString()}"
        }
    }

    fun isOpen(probability: Float?): Boolean? = probability?.takeIf {
        it.isFinite() && it in 0f..1f
    }?.let { it >= OPEN_THRESHOLD }

    fun classify(
        source: Bitmap,
        left: Int,
        top: Int,
        right: Int,
        bottom: Int,
        rollDegrees: Float,
        pitchDegrees: Float = 0f,
        yawDegrees: Float = 0f,
        onModelInputReady: ((Bitmap) -> Unit)? = null
    ): Float? = synchronized(lock) {
        if (source.isRecycled || source.width <= 0 || source.height <= 0) return@synchronized null
        val x0 = left.coerceIn(0, source.width)
        val y0 = top.coerceIn(0, source.height)
        val x1 = right.coerceIn(0, source.width)
        val y1 = bottom.coerceIn(0, source.height)
        if (x1 - x0 < MIN_CROP_WIDTH || y1 - y0 < MIN_CROP_HEIGHT) return@synchronized null

        var rotated: Bitmap? = null
        var sourceCrop: Bitmap? = null
        try {
            val crop = Bitmap.createBitmap(source, x0, y0, x1 - x0, y1 - y0)
            sourceCrop = crop
            val rolled = if (kotlin.math.abs(rollDegrees) >= 1f) {
                val matrix = Matrix().apply { postRotate(-rollDegrees) }
                Bitmap.createBitmap(crop, 0, 0, crop.width, crop.height, matrix, true)
                    .also { rotated = it }
            } else crop
            val yawStrength = kotlin.math.sin(Math.toRadians(yawDegrees.toDouble()))
                .toFloat().coerceIn(-0.75f, 0.75f)
            val pitchStrength = kotlin.math.sin(Math.toRadians(pitchDegrees.toDouble()))
                .toFloat().coerceIn(-0.75f, 0.75f)
            // Bounded affine shear: X/Y affect the actual model input without
            // pretending that 2-D pixels can reconstruct hidden 3-D anatomy.
            val poseMatrix = Matrix().apply {
                setSkew(-yawStrength * 0.06f, pitchStrength * 0.05f,
                    rolled.width / 2f, rolled.height / 2f)
            }
            val poseCorrected = Bitmap.createBitmap(
                rolled, 0, 0, rolled.width, rolled.height, poseMatrix, true
            )
            if (poseCorrected !== rolled) {
                rotated?.let { if (!it.isRecycled) it.recycle() }
                rotated = poseCorrected
            }
            canvas.drawColor(Color.BLACK)
            canvas.drawBitmap(poseCorrected, null, Rect(0, 0, INPUT_WIDTH, INPUT_HEIGHT), paint)
            runCatching { onModelInputReady?.invoke(resizedEye.copy(Bitmap.Config.ARGB_8888, false)) }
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
            output[0].takeIf { it.isFinite() && it in 0f..1f }
        } finally {
            rotated?.let { if (!it.isRecycled) it.recycle() }
            sourceCrop?.let { if (!it.isRecycled) it.recycle() }
        }
    }

    override fun close() = synchronized(lock) {
        interpreter.close()
        resizedEye.recycle()
    }
}
