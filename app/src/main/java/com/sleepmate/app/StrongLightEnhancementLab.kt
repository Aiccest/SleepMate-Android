package com.sleepmate.app

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Experimental highlight-handling path for grayscale/luma frames.
 *
 * It is deliberately isolated from ProtectionService, CameraExposureController,
 * FaceValidationEngine and ML Kit. Input is copied; the caller's frame is untouched.
 * This is tone compression, not recovery of detail already clipped by the sensor.
 */
internal data class HighlightRegion(
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int
)

internal data class StrongLightConfig(
    /** Start the soft highlight shoulder at this normalized luminance. */
    val shoulderStart: Float = 0.72f,
    /** Strength of the highlight roll-off. */
    val shoulderStrength: Float = 0.72f,
    /** Preserve a bounded amount of local detail after tone compression. */
    val detailPreservation: Float = 0.35f,
    /** Values at or above this are counted as clipped/saturated. */
    val clippingThreshold: Int = 250
)

internal data class StrongLightQuality(
    val meanLuma: Float,
    val p95Luma: Int,
    val p99Luma: Int,
    val clippedRatio: Float,
    val regionClippedRatio: Float?,
    val likelyHighlightDamage: Boolean
)

internal data class StrongLightResult(
    val frame: GrayFrame,
    val before: StrongLightQuality,
    val after: StrongLightQuality,
    val processingNanos: Long
)

internal object StrongLightEnhancementLab {
    fun assess(
        frame: GrayFrame,
        region: HighlightRegion? = null,
        config: StrongLightConfig = StrongLightConfig()
    ): StrongLightQuality {
        val global = quality(frame.pixels, config.clippingThreshold)
        val local = region?.let {
            val crop = cropPixels(frame, it)
            if (crop.isEmpty()) null else quality(crop, config.clippingThreshold).clippedRatio
        }
        val relevantClip = local ?: global.clippedRatio
        return global.copy(
            regionClippedRatio = local,
            likelyHighlightDamage = relevantClip >= 0.08f || global.p99Luma >= 254
        )
    }

    fun compressHighlights(
        input: GrayFrame,
        region: HighlightRegion? = null,
        config: StrongLightConfig = StrongLightConfig()
    ): StrongLightResult {
        val started = System.nanoTime()
        val before = assess(input, region, config)
        val shoulder = config.shoulderStart.coerceIn(0.45f, 0.92f)
        val strength = config.shoulderStrength.coerceIn(0.1f, 0.95f)
        val detailAmount = config.detailPreservation.coerceIn(0f, 0.6f)

        // Preserve the low/mid range and apply a smooth, bounded shoulder only to highlights.
        val normalized = FloatArray(input.pixels.size) { i ->
            (input.pixels[i].toInt() and 0xff) / 255f
        }
        val blurred = boxBlur3x3(normalized, input.width, input.height)
        val output = ByteArray(input.pixels.size)
        val denominator = (1f - exp(-strength)).coerceAtLeast(1e-4f)

        for (i in normalized.indices) {
            val value = normalized[i]
            val base = if (value <= shoulder) {
                value
            } else {
                val excess = (value - shoulder) / (1f - shoulder)
                shoulder + (1f - shoulder) *
                    ((1f - exp(-strength * excess)) / denominator)
            }
            // Add back only a restrained local detail residual; avoid sharpening noise aggressively.
            val detail = (value - blurred[i]).coerceIn(-0.08f, 0.08f)
            val restored = (base + detail * detailAmount).coerceIn(0f, 1f)
            output[i] = (restored * 255f).roundToInt().coerceIn(0, 255).toByte()
        }

        val outFrame = GrayFrame(input.frameId, input.width, input.height, output)
        val after = assess(outFrame, region, config)
        return StrongLightResult(
            frame = outFrame,
            before = before,
            after = after,
            processingNanos = System.nanoTime() - started
        )
    }

    private fun quality(pixels: ByteArray, clippingThreshold: Int): StrongLightQuality {
        if (pixels.isEmpty()) {
            return StrongLightQuality(0f, 0, 0, 0f, null, false)
        }
        val histogram = IntArray(256)
        var sum = 0L
        var clipped = 0
        val threshold = clippingThreshold.coerceIn(220, 255)
        for (byte in pixels) {
            val value = byte.toInt() and 0xff
            histogram[value]++
            sum += value
            if (value >= threshold) clipped++
        }
        fun percentile(fraction: Float): Int {
            val target = (pixels.size * fraction).roundToInt().coerceIn(1, pixels.size)
            var cumulative = 0
            for (value in histogram.indices) {
                cumulative += histogram[value]
                if (cumulative >= target) return value
            }
            return 255
        }
        val clippedRatio = clipped.toFloat() / pixels.size
        val p99 = percentile(0.99f)
        return StrongLightQuality(
            meanLuma = sum.toFloat() / pixels.size,
            p95Luma = percentile(0.95f),
            p99Luma = p99,
            clippedRatio = clippedRatio,
            regionClippedRatio = null,
            likelyHighlightDamage = clippedRatio >= 0.08f || p99 >= 254
        )
    }

    private fun cropPixels(frame: GrayFrame, requested: HighlightRegion): ByteArray {
        val left = requested.left.coerceIn(0, frame.width)
        val top = requested.top.coerceIn(0, frame.height)
        val right = requested.right.coerceIn(0, frame.width)
        val bottom = requested.bottom.coerceIn(0, frame.height)
        if (right <= left || bottom <= top) return ByteArray(0)
        val result = ByteArray((right - left) * (bottom - top))
        var out = 0
        for (y in top until bottom) {
            val start = y * frame.width + left
            val length = right - left
            frame.pixels.copyInto(result, out, start, start + length)
            out += length
        }
        return result
    }

    private fun boxBlur3x3(input: FloatArray, width: Int, height: Int): FloatArray {
        val output = FloatArray(input.size)
        for (y in 0 until height) {
            for (x in 0 until width) {
                var sum = 0f
                var count = 0
                for (dy in -1..1) for (dx in -1..1) {
                    val sx = (x + dx).coerceIn(0, width - 1)
                    val sy = (y + dy).coerceIn(0, height - 1)
                    sum += input[sy * width + sx]
                    count++
                }
                output[y * width + x] = sum / max(1, count)
            }
        }
        return output
    }
}
