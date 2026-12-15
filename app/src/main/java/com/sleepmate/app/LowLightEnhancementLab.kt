package com.sleepmate.app

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Camera-independent grayscale enhancement algorithms.
 *
 * The algorithm object operates only on owned byte arrays and never mutates an
 * ImageProxy. Nv21LowLightFrame uses adaptive Gamma + CLAHE from this
 * engine for the bounded formal low-light fallback. Bilateral filtering and
 * temporal denoising remain disabled on that path; the separate
 * tone-mapping and highlight experiments remain offline-only.
 */
internal data class GrayFrame(
    val frameId: Long,
    val width: Int,
    val height: Int,
    val pixels: ByteArray
) {
    init {
        require(width > 0 && height > 0)
        require(width.toLong() * height.toLong() == pixels.size.toLong())
    }

    fun deepCopy(): GrayFrame = copy(pixels = pixels.copyOf())
}

internal enum class IlluminationCorrection {
    ADAPTIVE_GAMMA
}

internal data class LowLightEnhancementConfig(
    val illuminationCorrection: IlluminationCorrection = IlluminationCorrection.ADAPTIVE_GAMMA,
    val enableClahe: Boolean = true,
    val enableBilateral: Boolean = false,
    val enableTemporalDenoise: Boolean = false,
    val claheTileSize: Int = 32,
    val claheClipLimit: Float = 2.0f,
    val bilateralRadius: Int = 2,
    val bilateralSpatialSigma: Float = 2.0f,
    val bilateralRangeSigma: Float = 18.0f,
    val temporalMaxMeanDifference: Float = 14.0f,
    val temporalBlend: Float = 0.20f
)

internal data class EnhancementDiagnostics(
    val inputMean: Float,
    val outputMean: Float,
    val inputStdDev: Float,
    val outputStdDev: Float,
    val methodsApplied: List<String>,
    val temporalUsed: Boolean,
    val temporalMeanDifference: Float?,
    val processingNanos: Long
)

internal data class LowLightEnhancementResult(
    val frame: GrayFrame,
    val diagnostics: EnhancementDiagnostics
)

internal object LowLightEnhancementLab {
    fun enhance(
        input: GrayFrame,
        config: LowLightEnhancementConfig = LowLightEnhancementConfig(),
        previousEnhancedFrame: GrayFrame? = null
    ): LowLightEnhancementResult {
        val started = System.nanoTime()
        val source = input.pixels
        val inputStats = statistics(source)
        var working = source
        val methods = mutableListOf<String>()

        when (config.illuminationCorrection) {
            IlluminationCorrection.ADAPTIVE_GAMMA -> {
                working = adaptiveGamma(working, inputStats.first)
                methods += "adaptive_gamma"
            }
        }

        if (config.enableClahe) {
            working = clahe(
                working,
                input.width,
                input.height,
                config.claheTileSize.coerceIn(8, 128),
                config.claheClipLimit.coerceIn(1.0f, 4.0f)
            )
            methods += "clahe"
        }

        if (config.enableBilateral) {
            working = bilateralFilter(
                working,
                input.width,
                input.height,
                config.bilateralRadius.coerceIn(1, 3),
                config.bilateralSpatialSigma.coerceAtLeast(0.5f),
                config.bilateralRangeSigma.coerceAtLeast(1.0f)
            )
            methods += "bilateral"
        }

        var temporalUsed = false
        var temporalDifference: Float? = null
        if (config.enableTemporalDenoise && previousEnhancedFrame != null &&
            previousEnhancedFrame.width == input.width &&
            previousEnhancedFrame.height == input.height &&
            previousEnhancedFrame.frameId < input.frameId
        ) {
            val temporal = alignAndDenoise(
                working,
                previousEnhancedFrame.pixels,
                input.width,
                input.height,
                config.temporalMaxMeanDifference.coerceIn(1.0f, 40.0f),
                config.temporalBlend.coerceIn(0.0f, 0.30f)
            )
            temporalDifference = temporal.meanDifference
            if (temporal.accepted) {
                working = temporal.pixels
                temporalUsed = true
                methods += "temporal_denoise_translation_aligned"
            }
        }

        val outputStats = statistics(working)
        val output = GrayFrame(input.frameId, input.width, input.height, working)
        return LowLightEnhancementResult(
            output,
            EnhancementDiagnostics(
                inputMean = inputStats.first,
                outputMean = outputStats.first,
                inputStdDev = inputStats.second,
                outputStdDev = outputStats.second,
                methodsApplied = methods,
                temporalUsed = temporalUsed,
                temporalMeanDifference = temporalDifference,
                processingNanos = System.nanoTime() - started
            )
        )
    }

    /**
     * Enhances the luma prefix of an exclusively owned packed frame in place.
     * This entry point intentionally supports only the formal Gamma + CLAHE
     * pipeline; chroma bytes after width * height are never read or modified.
     */
    fun enhanceOwnedLumaInPlace(
        frameId: Long,
        width: Int,
        height: Int,
        packedPixels: ByteArray,
        config: LowLightEnhancementConfig
    ): EnhancementDiagnostics {
        require(width > 0 && height > 0)
        val lumaSize = width.toLong() * height.toLong()
        require(lumaSize <= packedPixels.size.toLong())
        require(!config.enableBilateral && !config.enableTemporalDenoise) {
            "Owned luma enhancement supports only Gamma + CLAHE"
        }
        val started = System.nanoTime()
        val inputStats = statistics(packedPixels, 0, lumaSize.toInt())
        val methods = mutableListOf<String>()

        when (config.illuminationCorrection) {
            IlluminationCorrection.ADAPTIVE_GAMMA -> {
                adaptiveGammaInPlace(packedPixels, 0, lumaSize.toInt(), inputStats.first)
                methods += "adaptive_gamma"
            }
        }

        if (config.enableClahe) {
            clahe(
                packedPixels,
                width,
                height,
                config.claheTileSize.coerceIn(8, 128),
                config.claheClipLimit.coerceIn(1.0f, 4.0f),
                offset = 0
            )
            methods += "clahe"
        }

        val outputStats = statistics(packedPixels, 0, lumaSize.toInt())
        return EnhancementDiagnostics(
            inputMean = inputStats.first,
            outputMean = outputStats.first,
            inputStdDev = inputStats.second,
            outputStdDev = outputStats.second,
            methodsApplied = methods,
            temporalUsed = false,
            temporalMeanDifference = null,
            processingNanos = System.nanoTime() - started
        )
    }

    private fun adaptiveGammaInPlace(
        input: ByteArray,
        offset: Int,
        length: Int,
        inputMean: Float
    ) {
        val mean = inputMean.coerceIn(1.0f, 254.0f)
        val gamma = (ln(0.46) / ln((mean / 255.0).coerceIn(0.02, 0.98)))
            .coerceIn(0.55, 1.65)
        val lut = IntArray(256) { value ->
            (255.0 * Math.pow(value / 255.0, gamma)).roundToInt().coerceIn(0, 255)
        }
        for (index in offset until offset + length) {
            input[index] = lut[input[index].toInt() and 0xff].toByte()
        }
    }

    private fun adaptiveGamma(input: ByteArray, inputMean: Float): ByteArray {
        val mean = inputMean.coerceIn(1.0f, 254.0f)
        // Target a moderate mid-tone level; avoid aggressive brightening.
        val gamma = (ln(0.46) / ln((mean / 255.0).coerceIn(0.02, 0.98)))
            .coerceIn(0.55, 1.65)
        val lut = IntArray(256) { value ->
            (255.0 * Math.pow(value / 255.0, gamma)).roundToInt().coerceIn(0, 255)
        }
        return ByteArray(input.size) { index -> lut[input[index].toInt() and 0xff].toByte() }
    }

    /** CLAHE with per-tile clipping and bilinear interpolation between tile maps. */
    private fun clahe(
        input: ByteArray,
        width: Int,
        height: Int,
        tileSize: Int,
        clipLimit: Float,
        offset: Int = 0
    ): ByteArray {
        val tilesX = (width - 1) / tileSize + 1
        val tilesY = (height - 1) / tileSize + 1
        val maps = Array(tilesY) { Array(tilesX) { IntArray(256) } }
        // Reuse one histogram for every tile instead of allocating 256 bins
        // per tile; each tile starts from a fully cleared histogram.
        val histogram = IntArray(256)

        for (ty in 0 until tilesY) {
            for (tx in 0 until tilesX) {
                val x0 = tx * tileSize
                val y0 = ty * tileSize
                val x1 = min(width, x0 + tileSize)
                val y1 = min(height, y0 + tileSize)
                histogram.fill(0)
                var count = 0
                for (y in y0 until y1) for (x in x0 until x1) {
                    histogram[input[offset + y * width + x].toInt() and 0xff]++
                    count++
                }
                val limit = max(1, (clipLimit * count / 256.0f).roundToInt())
                var excess = 0
                for (i in histogram.indices) {
                    if (histogram[i] > limit) {
                        excess += histogram[i] - limit
                        histogram[i] = limit
                    }
                }
                val each = excess / 256
                val remainder = excess % 256
                for (i in histogram.indices) histogram[i] += each + if (i < remainder) 1 else 0
                var cumulative = 0
                val map = maps[ty][tx]
                for (i in histogram.indices) {
                    cumulative += histogram[i]
                    map[i] = ((cumulative * 255L) / max(1, count)).toInt().coerceIn(0, 255)
                }
            }
        }

        // All tile maps are complete before pixel processing. Each output
        // depends only on the original value at the same index, so the
        // Gamma-owned working buffer can safely be updated in place.
        val output = input
        for (y in 0 until height) {
            val gy = (y + 0.5f) / tileSize - 0.5f
            val ty0 = gy.toInt().coerceIn(0, tilesY - 1)
            val ty1 = min(tilesY - 1, ty0 + 1)
            val fy = (gy - ty0).coerceIn(0f, 1f)
            for (x in 0 until width) {
                val gx = (x + 0.5f) / tileSize - 0.5f
                val tx0 = gx.toInt().coerceIn(0, tilesX - 1)
                val tx1 = min(tilesX - 1, tx0 + 1)
                val fx = (gx - tx0).coerceIn(0f, 1f)
                val value = input[offset + y * width + x].toInt() and 0xff
                val top = maps[ty0][tx0][value] * (1f - fx) + maps[ty0][tx1][value] * fx
                val bottom = maps[ty1][tx0][value] * (1f - fx) + maps[ty1][tx1][value] * fx
                output[offset + y * width + x] = (top * (1f - fy) + bottom * fy).roundToInt()
                    .coerceIn(0, 255).toByte()
            }
        }
        return output
    }

    private fun bilateralFilter(
        input: ByteArray,
        width: Int,
        height: Int,
        radius: Int,
        spatialSigma: Float,
        rangeSigma: Float
    ): ByteArray {
        val output = ByteArray(input.size)
        val spatialDenominator = 2f * spatialSigma * spatialSigma
        val rangeDenominator = 2f * rangeSigma * rangeSigma
        for (y in 0 until height) for (x in 0 until width) {
            val center = input[y * width + x].toInt() and 0xff
            var weighted = 0f
            var weights = 0f
            for (dy in -radius..radius) for (dx in -radius..radius) {
                val sx = (x + dx).coerceIn(0, width - 1)
                val sy = (y + dy).coerceIn(0, height - 1)
                val neighbor = input[sy * width + sx].toInt() and 0xff
                val spatial = exp(-(dx * dx + dy * dy) / spatialDenominator)
                val difference = (neighbor - center).toFloat()
                val range = exp(-(difference * difference) / rangeDenominator)
                val weight = spatial * range
                weighted += neighbor * weight
                weights += weight
            }
            output[y * width + x] = (weighted / weights.coerceAtLeast(1e-6f))
                .roundToInt().coerceIn(0, 255).toByte()
        }
        return output
    }

    private data class TemporalResult(
        val pixels: ByteArray,
        val accepted: Boolean,
        val meanDifference: Float
    )

    /**
     * Searches only small integer translations. If alignment is poor, the old frame is rejected.
     * This is intentionally conservative and is not optical-flow registration.
     */
    private fun alignAndDenoise(
        current: ByteArray,
        previous: ByteArray,
        width: Int,
        height: Int,
        maxMeanDifference: Float,
        blend: Float
    ): TemporalResult {
        if (blend <= 0f || width < 8 || height < 8) {
            return TemporalResult(current, false, Float.POSITIVE_INFINITY)
        }
        var bestDx = 0
        var bestDy = 0
        var bestError = Float.POSITIVE_INFINITY
        val stepX = max(1, width / 32)
        val stepY = max(1, height / 32)
        for (dy in -2..2) for (dx in -2..2) {
            var total = 0L
            var samples = 0
            for (y in 2 until height - 2 step stepY) for (x in 2 until width - 2 step stepX) {
                val px = x + dx
                val py = y + dy
                if (px !in 0 until width || py !in 0 until height) continue
                total += abs(
                    (current[y * width + x].toInt() and 0xff) -
                        (previous[py * width + px].toInt() and 0xff)
                )
                samples++
            }
            val error = if (samples == 0) Float.POSITIVE_INFINITY else total.toFloat() / samples
            if (error < bestError) {
                bestError = error
                bestDx = dx
                bestDy = dy
            }
        }
        if (bestError > maxMeanDifference) {
            return TemporalResult(current, false, bestError)
        }
        val output = current.copyOf()
        for (y in 2 until height - 2) for (x in 2 until width - 2) {
            val px = x + bestDx
            val py = y + bestDy
            val index = y * width + x
            val old = previous[py * width + px].toInt() and 0xff
            val now = current[index].toInt() and 0xff
            output[index] = (now * (1f - blend) + old * blend).roundToInt()
                .coerceIn(0, 255).toByte()
        }
        return TemporalResult(output, true, bestError)
    }

    private fun statistics(
        pixels: ByteArray,
        offset: Int = 0,
        length: Int = pixels.size
    ): Pair<Float, Float> {
        if (length <= 0) return 0f to 0f
        var sum = 0.0
        for (index in offset until offset + length) sum += pixels[index].toInt() and 0xff
        val mean = sum / length
        var variance = 0.0
        for (index in offset until offset + length) {
            val delta = (pixels[index].toInt() and 0xff) - mean
            variance += delta * delta
        }
        return mean.toFloat() to sqrt(variance / length).toFloat()
    }
}
