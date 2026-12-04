package com.sleepmate.app

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Isolated Durand-Dorsey-inspired local tone-mapping experiment for the luma plane.
 *
 * It estimates an edge-preserving base at reduced resolution, compresses only that
 * illumination/base layer, then adds back a bounded detail residual. This is a
 * CPU prototype, not a full HDR pipeline and not connected to runtime detection.
 */
internal data class BilateralToneMappingConfig(
    val downsampleFactor: Int = 4,
    val bilateralRadius: Int = 2,
    val spatialSigma: Float = 2.0f,
    val rangeSigma: Float = 16.0f,
    val knee: Float = 0.72f,
    val compression: Float = 0.72f,
    val detailRetention: Float = 0.85f,
    val maxDetailResidual: Float = 28f
)

internal data class BilateralToneMappingDiagnostics(
    val inputMean: Float,
    val outputMean: Float,
    val inputP95: Int,
    val outputP95: Int,
    val clippedInputRatio: Float,
    val clippedOutputRatio: Float,
    val processingNanos: Long
)

internal data class BilateralToneMappingResult(
    val frame: GrayFrame,
    val diagnostics: BilateralToneMappingDiagnostics
)

internal object BilateralToneMappingLab {
    fun enhance(
        input: GrayFrame,
        config: BilateralToneMappingConfig = BilateralToneMappingConfig()
    ): BilateralToneMappingResult {
        val started = System.nanoTime()
        val factor = config.downsampleFactor.coerceIn(2, 8)
        val smallWidth = max(1, (input.width + factor - 1) / factor)
        val smallHeight = max(1, (input.height + factor - 1) / factor)
        val small = downsample(input.pixels, input.width, input.height, smallWidth, smallHeight, factor)
        val baseSmall = bilateral(
            small, smallWidth, smallHeight,
            config.bilateralRadius.coerceIn(1, 3),
            config.spatialSigma.coerceAtLeast(0.5f),
            config.rangeSigma.coerceAtLeast(2f)
        )
        val base = upsample(baseSmall, smallWidth, smallHeight, input.width, input.height)
        val knee = config.knee.coerceIn(0.45f, 0.92f) * 255f
        val compression = config.compression.coerceIn(0.1f, 0.95f)
        val detailRetention = config.detailRetention.coerceIn(0f, 1f)
        val maxDetail = config.maxDetailResidual.coerceIn(0f, 48f)
        val output = ByteArray(input.pixels.size)

        for (i in input.pixels.indices) {
            val original = input.pixels[i].toInt() and 0xff
            val illumination = base[i].coerceIn(0f, 255f)
            val mappedBase = compressBase(illumination, knee, compression)
            val detail = (original - illumination).coerceIn(-maxDetail, maxDetail)
            // Do not amplify the detail layer; this is deliberately conservative near edges.
            val result = (mappedBase + detail * detailRetention).coerceIn(0f, 255f)
            output[i] = result.roundToInt().toByte()
        }

        val outputFrame = GrayFrame(input.frameId, input.width, input.height, output)
        val before = stats(input.pixels)
        val after = stats(output)
        return BilateralToneMappingResult(
            outputFrame,
            BilateralToneMappingDiagnostics(
                inputMean = before.mean,
                outputMean = after.mean,
                inputP95 = before.p95,
                outputP95 = after.p95,
                clippedInputRatio = before.clipped,
                clippedOutputRatio = after.clipped,
                processingNanos = System.nanoTime() - started
            )
        )
    }

    private fun compressBase(value: Float, knee: Float, strength: Float): Float {
        if (value <= knee) return value
        val normalized = ((value - knee) / (255f - knee)).coerceIn(0f, 1f)
        val denominator = (1f - exp(-strength)).coerceAtLeast(1e-4f)
        val rolled = (1f - exp(-strength * normalized)) / denominator
        return knee + (255f - knee) * rolled
    }

    private fun downsample(
        source: ByteArray, width: Int, height: Int,
        outWidth: Int, outHeight: Int, factor: Int
    ): FloatArray {
        val output = FloatArray(outWidth * outHeight)
        for (oy in 0 until outHeight) for (ox in 0 until outWidth) {
            val x0 = ox * factor
            val y0 = oy * factor
            val x1 = min(width, x0 + factor)
            val y1 = min(height, y0 + factor)
            var sum = 0L
            var count = 0
            for (y in y0 until y1) for (x in x0 until x1) {
                sum += source[y * width + x].toInt() and 0xff
                count++
            }
            output[oy * outWidth + ox] = sum.toFloat() / max(1, count)
        }
        return output
    }

    private fun bilateral(
        input: FloatArray, width: Int, height: Int,
        radius: Int, spatialSigma: Float, rangeSigma: Float
    ): FloatArray {
        val output = FloatArray(input.size)
        val spatialDenominator = 2f * spatialSigma * spatialSigma
        val rangeDenominator = 2f * rangeSigma * rangeSigma
        for (y in 0 until height) for (x in 0 until width) {
            val center = input[y * width + x]
            var weighted = 0f
            var totalWeight = 0f
            for (dy in -radius..radius) for (dx in -radius..radius) {
                val sx = (x + dx).coerceIn(0, width - 1)
                val sy = (y + dy).coerceIn(0, height - 1)
                val neighbor = input[sy * width + sx]
                val spatial = exp(-(dx * dx + dy * dy) / spatialDenominator)
                val delta = neighbor - center
                val range = exp(-(delta * delta) / rangeDenominator)
                val weight = spatial * range
                weighted += neighbor * weight
                totalWeight += weight
            }
            output[y * width + x] = weighted / totalWeight.coerceAtLeast(1e-6f)
        }
        return output
    }

    private fun upsample(
        source: FloatArray, sourceWidth: Int, sourceHeight: Int,
        width: Int, height: Int
    ): FloatArray {
        val output = FloatArray(width * height)
        for (y in 0 until height) for (x in 0 until width) {
            val fx = ((x + 0.5f) * sourceWidth / width - 0.5f).coerceIn(0f, (sourceWidth - 1).toFloat())
            val fy = ((y + 0.5f) * sourceHeight / height - 0.5f).coerceIn(0f, (sourceHeight - 1).toFloat())
            val x0 = fx.toInt()
            val y0 = fy.toInt()
            val x1 = min(sourceWidth - 1, x0 + 1)
            val y1 = min(sourceHeight - 1, y0 + 1)
            val dx = fx - x0
            val dy = fy - y0
            val top = source[y0 * sourceWidth + x0] * (1f - dx) +
                source[y0 * sourceWidth + x1] * dx
            val bottom = source[y1 * sourceWidth + x0] * (1f - dx) +
                source[y1 * sourceWidth + x1] * dx
            output[y * width + x] = top * (1f - dy) + bottom * dy
        }
        return output
    }

    private data class Stats(val mean: Float, val p95: Int, val clipped: Float)

    private fun stats(pixels: ByteArray): Stats {
        if (pixels.isEmpty()) return Stats(0f, 0, 0f)
        val histogram = IntArray(256)
        var sum = 0L
        var clipped = 0
        for (pixel in pixels) {
            val value = pixel.toInt() and 0xff
            histogram[value]++
            sum += value
            if (value >= 250) clipped++
        }
        val target = (pixels.size * 0.95f).roundToInt().coerceIn(1, pixels.size)
        var cumulative = 0
        var p95 = 255
        for (value in histogram.indices) {
            cumulative += histogram[value]
            if (cumulative >= target) { p95 = value; break }
        }
        return Stats(sum.toFloat() / pixels.size, p95, clipped.toFloat() / pixels.size)
    }
}
