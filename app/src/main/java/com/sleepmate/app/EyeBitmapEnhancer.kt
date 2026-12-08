package com.sleepmate.app

import android.graphics.Bitmap
import kotlin.math.roundToInt

/**
 * Applies the existing adaptive-Gamma + CLAHE luminance pipeline to one eye crop.
 * The returned bitmap is a new image; the caller owns it. Chroma is retained
 * from the source crop so the OpenVINO input remains RGB.
 */
internal object EyeBitmapEnhancer {
    fun enhanceGammaClahe(source: Bitmap, frameId: Long): Bitmap {
        require(!source.isRecycled && source.width > 0 && source.height > 0) {
            "眼部裁剪图无效"
        }
        val width = source.width
        val height = source.height
        val inputPixels = IntArray(width * height)
        source.getPixels(inputPixels, 0, width, 0, 0, width, height)
        val luma = ByteArray(inputPixels.size) { index ->
            val color = inputPixels[index]
            val red = (color shr 16) and 0xff
            val green = (color shr 8) and 0xff
            val blue = color and 0xff
            (red * 0.299f + green * 0.587f + blue * 0.114f)
                .roundToInt().coerceIn(0, 255).toByte()
        }
        val config = LowLightEnhancementConfig(
            illuminationCorrection = IlluminationCorrection.ADAPTIVE_GAMMA,
            enableClahe = true,
            enableBilateral = false,
            enableTemporalDenoise = false
        )
        val enhancedLuma = LowLightEnhancementLab.enhance(
            GrayFrame(frameId, width, height, luma),
            config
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
}
