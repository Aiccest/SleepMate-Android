package com.sleepmate.app

import android.graphics.Bitmap
import kotlin.math.roundToInt

internal data class CameraFrameCompensationResult(
    val bitmap: Bitmap,
    val processingNanos: Long,
    val inputMeanLuma: Float,
    val outputMeanLuma: Float,
    val inputStdDev: Float,
    val outputStdDev: Float
)

/**
 * Production camera compensation: adaptive Gamma followed by CLAHE on luminance.
 * Chroma is retained; this returns an owned bitmap and never mutates the camera frame.
 */
internal object CameraFrameCompensation {
    private val config = LowLightEnhancementConfig(
        illuminationCorrection = IlluminationCorrection.ADAPTIVE_GAMMA,
        enableClahe = true,
        enableBilateral = false,
        enableTemporalDenoise = false,
        claheTileSize = 32,
        claheClipLimit = 2.0f
    )

    fun apply(source: Bitmap, frameId: Long): CameraFrameCompensationResult {
        require(!source.isRecycled && source.width > 0 && source.height > 0)
        val started = System.nanoTime()
        val width = source.width
        val height = source.height
        val inputPixels = IntArray(width * height)
        source.getPixels(inputPixels, 0, width, 0, 0, width, height)
        val luma = ByteArray(inputPixels.size) { index ->
            val color = inputPixels[index]
            val red = (color ushr 16) and 0xff
            val green = (color ushr 8) and 0xff
            val blue = color and 0xff
            (red * 0.299f + green * 0.587f + blue * 0.114f)
                .roundToInt().coerceIn(0, 255).toByte()
        }
        val enhanced = LowLightEnhancementLab.enhance(
            GrayFrame(frameId, width, height, luma), config
        )
        val enhancedLuma = enhanced.frame.pixels
        val outputPixels = IntArray(inputPixels.size)
        for (index in inputPixels.indices) {
            val color = inputPixels[index]
            val alpha = (color ushr 24) and 0xff
            val red = ((color ushr 16) and 0xff).toFloat()
            val green = ((color ushr 8) and 0xff).toFloat()
            val blue = (color and 0xff).toFloat()
            val oldY = red * 0.299f + green * 0.587f + blue * 0.114f
            val cb = (blue - oldY) / 1.772f
            val cr = (red - oldY) / 1.402f
            val newY = (enhancedLuma[index].toInt() and 0xff).toFloat()
            val outRed = (newY + 1.402f * cr).roundToInt().coerceIn(0, 255)
            val outGreen = (newY - 0.344136f * cb - 0.714136f * cr)
                .roundToInt().coerceIn(0, 255)
            val outBlue = (newY + 1.772f * cb).roundToInt().coerceIn(0, 255)
            outputPixels[index] = (alpha shl 24) or (outRed shl 16) or
                (outGreen shl 8) or outBlue
        }
        val output = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        try {
            output.setPixels(outputPixels, 0, width, 0, 0, width, height)
        } catch (error: Throwable) {
            output.recycle()
            throw error
        }
        return CameraFrameCompensationResult(
            bitmap = output,
            processingNanos = System.nanoTime() - started,
            inputMeanLuma = enhanced.diagnostics.inputMean,
            outputMeanLuma = enhanced.diagnostics.outputMean,
            inputStdDev = enhanced.diagnostics.inputStdDev,
            outputStdDev = enhanced.diagnostics.outputStdDev
        )
    }
}
