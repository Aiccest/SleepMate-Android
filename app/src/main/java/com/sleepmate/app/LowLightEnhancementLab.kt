package com.sleepmate.app

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Offline/experimental grayscale enhancement lab.
 *
 * This class is deliberately NOT connected to ProtectionService or ML Kit.
 * It operates on an owned byte-array copy and never mutates an ImageProxy.
 * Its output is for controlled experiments and paired-result diagnostics only.
 */
internal data class GrayFrame(
    val frameId: Long,
    val width: Int,
    val height: Int,
    val pixels: ByteArray
) {
    init {
        require(width > 0 && height > 0)
        require(pixels.size == width * height)
    }

    fun deepCopy(): GrayFrame = copy(pixels = pixels.copyOf())
}

internal enum class IlluminationCorrection {
    ADAPTIVE_GAMMA,
    RETINEX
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
        var working = source.copyOf()
        val methods = mutableListOf<String>()

        when (config.illuminationCorrection) {
            IlluminationCorrection.ADAPTIVE_GAMMA -> {
                working = adaptiveGamma(working)
                methods += "adaptive_gamma"
            }
            IlluminationCorrection.RETINEX -> {
                working = singleScaleRetinex(working, input.width, input.height)
                methods += "retinex_single_scale"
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

        val inputStats = statistics(source)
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

    private fun adaptiveGamma(input: ByteArray): ByteArray {
        val mean = statistics(input).first.coerceIn(1.0f, 254.0f)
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
        clipLimit: Float
    ): ByteArray {
        val tilesX = (width + tileSize - 1) / tileSize
        val tilesY = (height + tileSize - 1) / tileSize
        val maps = Array(tilesY) { Array(tilesX) { IntArray(256) } }

        for (ty in 0 until tilesY) {
            for (tx in 0 until tilesX) {
                val x0 = tx * tileSize
                val y0 = ty * tileSize
                val x1 = min(width, x0 + tileSize)
                val y1 = min(height, y0 + tileSize)
                val histogram = IntArray(256)
                var count = 0
                for (y in y0 until y1) for (x in x0 until x1) {
                    histogram[input[y * width + x].toInt() and 0xff]++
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

        val output = ByteArray(input.size)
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
                val value = input[y * width + x].toInt() and 0xff
                val top = maps[ty0][tx0][value] * (1f - fx) + maps[ty0][tx1][value] * fx
                val bottom = maps[ty1][tx0][value] * (1f - fx) + maps[ty1][tx1][value] * fx
                output[y * width + x] = (top * (1f - fy) + bottom * fy).roundToInt()
                    .coerceIn(0, 255).toByte()
            }
        }
        return output
    }

    /**
     * Single-scale Retinex approximation: log reflectance = log(image)-log(blurred illumination).
     * A bounded percentile stretch prevents unbounded amplification of dark noise.
     */
    private fun singleScaleRetinex(input: ByteArray, width: Int, height: Int): ByteArray {
        val illumination = gaussianBlur(input, width, height, radius = 5, sigma = 2.2f)
        val response = FloatArray(input.size)
        for (i in input.indices) {
            val pixel = (input[i].toInt() and 0xff) + 1f
            val light = (illumination[i].toInt() and 0xff) + 1f
            response[i] = ln(pixel) - ln(light)
        }
        val sorted = response.copyOf().apply { sort() }
        val low = sorted[(sorted.size * 0.02f).toInt().coerceIn(0, sorted.lastIndex)]
        val high = sorted[(sorted.size * 0.98f).toInt().coerceIn(0, sorted.lastIndex)]
        val span = (high - low).coerceAtLeast(0.08f)
        return ByteArray(input.size) { i ->
            (((response[i] - low) / span).coerceIn(0f, 1f) * 255f).roundToInt().toByte()
        }
    }

    private fun gaussianBlur(
        input: ByteArray,
        width: Int,
        height: Int,
        radius: Int,
        sigma: Float
    ): ByteArray {
        val kernel = FloatArray(radius * 2 + 1) { index ->
            val x = (index - radius).toFloat()
            exp(-(x * x) / (2f * sigma * sigma))
        }
        val sum = kernel.sum()
        for (i in kernel.indices) kernel[i] /= sum
        val temp = FloatArray(input.size)
        for (y in 0 until height) for (x in 0 until width) {
            var value = 0f
            for (k in -radius..radius) {
                val sx = (x + k).coerceIn(0, width - 1)
                value += (input[y * width + sx].toInt() and 0xff) * kernel[k + radius]
            }
            temp[y * width + x] = value
        }
        return ByteArray(input.size) { index ->
            val x = index % width
            val y = index / width
            var value = 0f
            for (k in -radius..radius) {
                val sy = (y + k).coerceIn(0, height - 1)
                value += temp[sy * width + x] * kernel[k + radius]
            }
            value.roundToInt().coerceIn(0, 255).toByte()
        }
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

    private fun statistics(pixels: ByteArray): Pair<Float, Float> {
        if (pixels.isEmpty()) return 0f to 0f
        var sum = 0.0
        for (pixel in pixels) sum += pixel.toInt() and 0xff
        val mean = sum / pixels.size
        var variance = 0.0
        for (pixel in pixels) {
            val delta = (pixel.toInt() and 0xff) - mean
            variance += delta * delta
        }
        return mean.toFloat() to sqrt(variance / pixels.size).toFloat()
    }
}

internal enum class PairedEyeState { OPEN, CLOSED, UNKNOWN }

internal data class PairedEyeObservation(
    val state: PairedEyeState,
    /** ML Kit eye-open probability; null means the classifier supplied no probability. */
    val openProbability: Float? = null
) {
    init {
        require(openProbability == null || (openProbability.isFinite() && openProbability in 0f..1f)) {
            "Eye-open probability must be null or within 0..1"
        }
    }
}

internal data class NormalizedFaceBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
)

internal data class PairedFaceObservation(
    val frameId: Long,
    val faceDetected: Boolean,
    val faceBox: NormalizedFaceBox?,
    val leftEye: PairedEyeObservation?,
    val rightEye: PairedEyeObservation?,
    val valid: Boolean
)

internal enum class EnhancementConsistency {
    CONSISTENT,
    BOTH_FACE_MISSING,
    FACE_MISSING_IN_ENHANCED,
    FACE_ONLY_IN_ENHANCED,
    FACE_IDENTITY_MISMATCH,
    LEFT_EYE_STATE_DISAGREEMENT,
    RIGHT_EYE_STATE_DISAGREEMENT,
    BOTH_EYE_STATE_DISAGREEMENT,
    EYE_STATE_UNKNOWN,
    ORIGINAL_INVALID,
    ENHANCED_INVALID,
    FRAME_MISMATCH
}

internal data class EyeStateComparison(
    val originalState: PairedEyeState?,
    val enhancedState: PairedEyeState?,
    val originalOpenProbability: Float?,
    val enhancedOpenProbability: Float?,
    /** null means one or both paths did not provide a decisive eye state. */
    val agrees: Boolean?
)

internal data class EnhancementConsistencyReport(
    val result: EnhancementConsistency,
    val faceIou: Float?,
    val faceDetectionAgreement: Boolean?,
    val leftEye: EyeStateComparison?,
    val rightEye: EyeStateComparison?,
    /** False for both-face-missing and all cases where recognition cannot be compared. */
    val recognitionComparable: Boolean,
    val diagnostic: String
)

/**
 * Compares two detector outputs from the exact same source frame.
 * This reports detector/eye-state agreement only; it never creates sleep/awake evidence.
 */
internal object EnhancementConsistencyChecker {
    fun compare(
        original: PairedFaceObservation,
        enhanced: PairedFaceObservation,
        minimumFaceIou: Float = 0.50f
    ): EnhancementConsistencyReport {
        fun report(
            result: EnhancementConsistency,
            iou: Float? = null,
            faceAgreement: Boolean? = null,
            left: EyeStateComparison? = null,
            right: EyeStateComparison? = null,
            comparable: Boolean = false
        ) = EnhancementConsistencyReport(
            result = result,
            faceIou = iou,
            faceDetectionAgreement = faceAgreement,
            leftEye = left,
            rightEye = right,
            recognitionComparable = comparable,
            diagnostic = buildString {
                append("frame=").append(original.frameId)
                append(",result=").append(result)
                append(",faceAgreement=").append(faceAgreement ?: "n/a")
                append(",iou=").append(iou ?: "n/a")
                append(",left=").append(left?.let { "${it.originalState}/${it.enhancedState},p=${it.originalOpenProbability}/${it.enhancedOpenProbability},agree=${it.agrees}" } ?: "n/a")
                append(",right=").append(right?.let { "${it.originalState}/${it.enhancedState},p=${it.originalOpenProbability}/${it.enhancedOpenProbability},agree=${it.agrees}" } ?: "n/a")
                append(",comparable=").append(comparable)
            }
        )

        if (original.frameId != enhanced.frameId) return report(EnhancementConsistency.FRAME_MISMATCH)
        if (!original.valid) return report(EnhancementConsistency.ORIGINAL_INVALID)
        if (!enhanced.valid) return report(EnhancementConsistency.ENHANCED_INVALID)

        if (!original.faceDetected && !enhanced.faceDetected) {
            // Agreement that both detectors missed a face is NOT successful recognition.
            return report(
                EnhancementConsistency.BOTH_FACE_MISSING,
                faceAgreement = true,
                comparable = false
            )
        }
        if (original.faceDetected && !enhanced.faceDetected) {
            return report(EnhancementConsistency.FACE_MISSING_IN_ENHANCED, faceAgreement = false)
        }
        if (!original.faceDetected && enhanced.faceDetected) {
            return report(EnhancementConsistency.FACE_ONLY_IN_ENHANCED, faceAgreement = false)
        }

        val a = original.faceBox ?: return report(EnhancementConsistency.ORIGINAL_INVALID, faceAgreement = true)
        val b = enhanced.faceBox ?: return report(EnhancementConsistency.ENHANCED_INVALID, faceAgreement = true)
        val iou = intersectionOverUnion(a, b)
        if (iou < minimumFaceIou.coerceIn(0.1f, 0.95f)) {
            return report(
                EnhancementConsistency.FACE_IDENTITY_MISMATCH,
                iou = iou,
                faceAgreement = true
            )
        }

        fun compareEye(a: PairedEyeObservation?, b: PairedEyeObservation?): EyeStateComparison =
            EyeStateComparison(
                originalState = a?.state,
                enhancedState = b?.state,
                originalOpenProbability = a?.openProbability,
                enhancedOpenProbability = b?.openProbability,
                agrees = if (a == null || b == null ||
                    a.state == PairedEyeState.UNKNOWN || b.state == PairedEyeState.UNKNOWN
                ) null else a.state == b.state
            )

        val left = compareEye(original.leftEye, enhanced.leftEye)
        val right = compareEye(original.rightEye, enhanced.rightEye)
        val leftMismatch = left.agrees == false
        val rightMismatch = right.agrees == false
        val hasUnknown = left.agrees == null || right.agrees == null

        val result = when {
            leftMismatch && rightMismatch -> EnhancementConsistency.BOTH_EYE_STATE_DISAGREEMENT
            leftMismatch -> EnhancementConsistency.LEFT_EYE_STATE_DISAGREEMENT
            rightMismatch -> EnhancementConsistency.RIGHT_EYE_STATE_DISAGREEMENT
            hasUnknown -> EnhancementConsistency.EYE_STATE_UNKNOWN
            else -> EnhancementConsistency.CONSISTENT
        }
        return report(
            result = result,
            iou = iou,
            faceAgreement = true,
            left = left,
            right = right,
            comparable = !hasUnknown
        )
    }

    private fun intersectionOverUnion(a: NormalizedFaceBox, b: NormalizedFaceBox): Float {
        val left = max(a.left, b.left)
        val top = max(a.top, b.top)
        val right = min(a.right, b.right)
        val bottom = min(a.bottom, b.bottom)
        val intersection = max(0f, right - left) * max(0f, bottom - top)
        val areaA = max(0f, a.right - a.left) * max(0f, a.bottom - a.top)
        val areaB = max(0f, b.right - b.left) * max(0f, b.bottom - b.top)
        val union = areaA + areaB - intersection
        return if (union > 0f) intersection / union else 0f
    }
}
