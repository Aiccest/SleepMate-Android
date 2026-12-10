package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.ImageFormat
import androidx.camera.core.ImageProxy
import kotlin.math.ln

/**
 * Camera-frame adapter for the same adaptive Gamma + CLAHE engine used by
 * RecognitionExperimentRunner. Reads only the Y plane and never mutates ImageProxy.
 */
internal object AdaptiveFrameEnhancer {
    data class Result(
        val bitmap: Bitmap,
        val rawMeanLuma: Double,
        val gamma: Double,
        val claheClipLimit: Double,
        val methodsApplied: List<String>
    ) {
        fun diagnostic(): String =
            "rawMean=${"%.1f".format(java.util.Locale.US, rawMeanLuma)} " +
                "gamma=${"%.3f".format(java.util.Locale.US, gamma)} " +
                "claheClip=$claheClipLimit methods=${methodsApplied.joinToString("+")}"
    }

    /** Builds a grayscale baseline from the exact same untouched Y plane, without enhancement. */
    fun rawBitmap(proxy: ImageProxy): Bitmap? {
        if (proxy.format != ImageFormat.YUV_420_888) return null
        val plane = proxy.planes.firstOrNull() ?: return null
        val width = proxy.width
        val height = proxy.height
        if (width <= 0 || height <= 0) return null
        val buffer = plane.buffer.duplicate()
        val argb = IntArray(width * height)
        var count = 0
        for (y in 0 until height) {
            val rowOffset = y * plane.rowStride
            for (x in 0 until width) {
                val offset = rowOffset + x * plane.pixelStride
                if (offset !in 0 until buffer.limit()) continue
                val value = buffer.get(offset).toInt() and 0xff
                argb[y * width + x] =
                    (0xff shl 24) or (value shl 16) or (value shl 8) or value
                count++
            }
        }
        if (count == 0) return null
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
            it.setPixels(argb, 0, width, 0, 0, width, height)
        }
    }

    fun enhance(proxy: ImageProxy): Result? {
        if (proxy.format != ImageFormat.YUV_420_888) return null
        val plane = proxy.planes.firstOrNull() ?: return null
        val width = proxy.width
        val height = proxy.height
        if (width <= 0 || height <= 0) return null

        val buffer = plane.buffer.duplicate()
        val luma = ByteArray(width * height)
        var sum = 0.0
        var count = 0
        for (y in 0 until height) {
            val rowOffset = y * plane.rowStride
            for (x in 0 until width) {
                val offset = rowOffset + x * plane.pixelStride
                if (offset !in 0 until buffer.limit()) continue
                val value = buffer.get(offset)
                luma[y * width + x] = value
                sum += value.toInt() and 0xff
                count++
            }
        }
        if (count == 0) return null

        val config = LowLightEnhancementConfig(
            enableClahe = true,
            enableBilateral = false,
            enableTemporalDenoise = false,
            claheTileSize = 32,
            claheClipLimit = 2.0f
        )
        val enhanced = LowLightEnhancementLab.enhance(
            GrayFrame(
                frameId = proxy.imageInfo.timestamp,
                width = width,
                height = height,
                pixels = luma
            ),
            config
        )
        val output = enhanced.frame.pixels
        val argb = IntArray(output.size) { index ->
            val value = output[index].toInt() and 0xff
            (0xff shl 24) or (value shl 16) or (value shl 8) or value
        }
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        bitmap.setPixels(argb, 0, width, 0, 0, width, height)

        val mean = sum / count
        val normalizedMean = (mean / 255.0).coerceIn(0.02, 0.98)
        val gamma = (ln(0.46) / ln(normalizedMean)).coerceIn(0.55, 1.65)
        return Result(
            bitmap = bitmap,
            rawMeanLuma = mean,
            gamma = gamma,
            claheClipLimit = config.claheClipLimit.toDouble(),
            methodsApplied = enhanced.diagnostics.methodsApplied
        )
    }
}
