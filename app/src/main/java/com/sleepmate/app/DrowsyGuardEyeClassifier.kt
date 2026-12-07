package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

internal data class DrowsyGuardEyePairPrediction(
    val leftEye: PairedEyeObservation,
    val rightEye: PairedEyeObservation,
    val elapsedNanos: Long
)

/**
 * DrowsyGuard's 64x64 grayscale eye CNN.
 *
 * It deliberately consumes the exact crop rectangles already produced by
 * OcecEyeClassifier from BlazeFace keypoints. It does not detect a face,
 * locate eyes, or choose different crop coordinates.
 */
internal class DrowsyGuardEyeClassifier(context: Context) : Closeable {
    companion object {
        private const val MODEL_ASSET = "drowsyguard_eye_state.tflite"
        private const val INPUT_WIDTH = 64
        private const val INPUT_HEIGHT = 64
        private const val OPEN_THRESHOLD = 0.5f
    }

    private val lock = Any()
    private val interpreter: Interpreter
    private val inputBuffer = ByteBuffer
        .allocateDirect(INPUT_WIDTH * INPUT_HEIGHT * 4)
        .order(ByteOrder.nativeOrder())
    private val output = Array(1) { FloatArray(1) }

    init {
        val modelBytes = context.applicationContext.assets.open(MODEL_ASSET).use { it.readBytes() }
        val modelBuffer = ByteBuffer.allocateDirect(modelBytes.size).order(ByteOrder.nativeOrder())
        modelBuffer.put(modelBytes)
        modelBuffer.rewind()
        interpreter = Interpreter(
            modelBuffer,
            Interpreter.Options().setNumThreads(2).setUseXNNPACK(true)
        )
        val input = interpreter.getInputTensor(0)
        require(input.shape().contentEquals(intArrayOf(1, INPUT_HEIGHT, INPUT_WIDTH, 1))) {
            "Unexpected DrowsyGuard input shape: ${input.shape().contentToString()}"
        }
        require(input.dataType() == DataType.FLOAT32) {
            "Unexpected DrowsyGuard input type: ${input.dataType()}"
        }
        val result = interpreter.getOutputTensor(0)
        require(result.shape().contentEquals(intArrayOf(1, 1))) {
            "Unexpected DrowsyGuard output shape: ${result.shape().contentToString()}"
        }
        require(result.dataType() == DataType.FLOAT32) {
            "Unexpected DrowsyGuard output type: ${result.dataType()}"
        }
    }

    fun classify(
        bitmap: Bitmap,
        leftCrop: Rect?,
        rightCrop: Rect?
    ): DrowsyGuardEyePairPrediction = synchronized(lock) {
        val started = System.nanoTime()
        val left = classifyEye(bitmap, leftCrop)
        val right = classifyEye(bitmap, rightCrop)
        DrowsyGuardEyePairPrediction(left, right, System.nanoTime() - started)
    }

    private fun classifyEye(bitmap: Bitmap, crop: Rect?): PairedEyeObservation {
        if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) {
            return unknown()
        }
        if (crop == null || crop.width() <= 0 || crop.height() <= 0 ||
            crop.left < 0 || crop.top < 0 ||
            crop.right > bitmap.width || crop.bottom > bitmap.height
        ) {
            return unknown()
        }

        return try {
            val source = Bitmap.createBitmap(
                bitmap,
                crop.left,
                crop.top,
                crop.width(),
                crop.height()
            )
            val resized = Bitmap.createScaledBitmap(source, INPUT_WIDTH, INPUT_HEIGHT, true)
            if (resized !== source) source.recycle()
            try {
                val pixels = IntArray(INPUT_WIDTH * INPUT_HEIGHT)
                resized.getPixels(pixels, 0, INPUT_WIDTH, 0, 0, INPUT_WIDTH, INPUT_HEIGHT)
                inputBuffer.clear()
                for (pixel in pixels) {
                    val red = (pixel shr 16) and 0xff
                    val green = (pixel shr 8) and 0xff
                    val blue = pixel and 0xff
                    val gray = (red * 0.299f + green * 0.587f + blue * 0.114f) / 255f
                    inputBuffer.putFloat(gray)
                }
                inputBuffer.rewind()
                output[0][0] = Float.NaN
                interpreter.run(inputBuffer, output)
                val probability = output[0][0]
                if (!probability.isFinite() || probability !in 0f..1f) {
                    unknown()
                } else {
                    PairedEyeObservation(
                        state = if (probability >= OPEN_THRESHOLD) PairedEyeState.OPEN else PairedEyeState.CLOSED,
                        openProbability = probability,
                        landmarkDetected = true,
                        contourPointCount = 0
                    )
                }
            } finally {
                resized.recycle()
            }
        } catch (_: Exception) {
            unknown()
        }
    }

    private fun unknown() = PairedEyeObservation(
        state = PairedEyeState.UNKNOWN,
        openProbability = null,
        landmarkDetected = false,
        contourPointCount = 0
    )

    override fun close() = synchronized(lock) {
        interpreter.close()
    }
}
