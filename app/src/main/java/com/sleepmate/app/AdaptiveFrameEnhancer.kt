package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.ImageFormat
import androidx.camera.core.ImageProxy
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

/** Non-destructive grayscale Gamma + CLAHE preprocessing for ML Kit. */
internal object AdaptiveFrameEnhancer {
    data class Result(val bitmap: Bitmap, val rawMeanLuma: Double, val gamma: Double, val claheClipLimit: Double) {
        fun diagnostic(): String =
            "rawMean=${"%.1f".format(java.util.Locale.US, rawMeanLuma)} gamma=$gamma claheClip=$claheClipLimit"
    }

    fun enhance(proxy: ImageProxy): Result? {
        if (proxy.format != ImageFormat.YUV_420_888) return null
        val plane = proxy.planes.firstOrNull() ?: return null
        val width = proxy.width
        val height = proxy.height
        if (width <= 0 || height <= 0) return null
        val buffer = plane.buffer.duplicate()
        val pixels = IntArray(width * height)
        var sum = 0L
        var count = 0
        for (y in 0 until height) {
            val rowOffset = y * plane.rowStride
            for (x in 0 until width) {
                val offset = rowOffset + x * plane.pixelStride
                if (offset !in 0 until buffer.limit()) continue
                val value = buffer.get(offset).toInt() and 0xFF
                pixels[y * width + x] = value
                sum += value
                count++
            }
        }
        if (count == 0) return null
        val mean = sum.toDouble() / count
        val gamma = when {
            mean < 65.0 -> 0.62
            mean < 85.0 -> 0.70
            mean < 105.0 -> 0.80
            mean < 125.0 -> 0.90
            else -> 1.0
        }
        val clipLimit = when {
            mean < 85.0 -> 2.0
            mean < 125.0 -> 1.8
            mean < 155.0 -> 1.5
            else -> 1.2
        }
        val gammaLut = IntArray(256) { value ->
            (255.0 * (value / 255.0).pow(gamma)).roundToInt().coerceIn(0, 255)
        }
        for (i in pixels.indices) pixels[i] = gammaLut[pixels[i]]
        applyClahe(pixels, width, height, TILES_X, TILES_Y, clipLimit)
        val argb = IntArray(pixels.size) { index ->
            val value = pixels[index]
            (0xFF shl 24) or (value shl 16) or (value shl 8) or value
        }
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        bitmap.setPixels(argb, 0, width, 0, 0, width, height)
        return Result(bitmap, mean, gamma, clipLimit)
    }

    private fun applyClahe(pixels: IntArray, width: Int, height: Int, tilesX: Int, tilesY: Int, clipLimit: Double) {
        val tileWidth = (width + tilesX - 1) / tilesX
        val tileHeight = (height + tilesY - 1) / tilesY
        val luts = Array(tilesY) { ty ->
            Array(tilesX) { tx ->
                val x0 = tx * tileWidth
                val y0 = ty * tileHeight
                val x1 = min(width, x0 + tileWidth)
                val y1 = min(height, y0 + tileHeight)
                val histogram = IntArray(256)
                var total = 0
                for (y in y0 until y1) for (x in x0 until x1) {
                    histogram[pixels[y * width + x]]++
                    total++
                }
                if (total == 0) return@Array IntArray(256) { it }
                val limit = max(1, (clipLimit * total / 256.0).roundToInt())
                var excess = 0
                for (i in histogram.indices) {
                    if (histogram[i] > limit) {
                        excess += histogram[i] - limit
                        histogram[i] = limit
                    }
                }
                val batch = excess / 256
                val remainder = excess % 256
                for (i in histogram.indices) histogram[i] += batch + if (i < remainder) 1 else 0
                val lut = IntArray(256)
                var cumulative = 0
                for (i in histogram.indices) {
                    cumulative += histogram[i]
                    lut[i] = ((cumulative * 255.0) / total).roundToInt().coerceIn(0, 255)
                }
                lut
            }
        }
        val source = pixels.copyOf()
        for (y in 0 until height) {
            val gy = ((y + 0.5) / tileHeight - 0.5).coerceIn(0.0, (tilesY - 1).toDouble())
            val y0 = gy.toInt()
            val y1 = min(tilesY - 1, y0 + 1)
            val fy = gy - y0
            for (x in 0 until width) {
                val gx = ((x + 0.5) / tileWidth - 0.5).coerceIn(0.0, (tilesX - 1).toDouble())
                val x0 = gx.toInt()
                val x1 = min(tilesX - 1, x0 + 1)
                val fx = gx - x0
                val value = source[y * width + x]
                val top = luts[y0][x0][value] * (1.0 - fx) + luts[y0][x1][value] * fx
                val bottom = luts[y1][x0][value] * (1.0 - fx) + luts[y1][x1][value] * fx
                pixels[y * width + x] = (top * (1.0 - fy) + bottom * fy).roundToInt().coerceIn(0, 255)
            }
        }
    }

    private const val TILES_X = 8
    private const val TILES_Y = 8
}
