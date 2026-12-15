package com.sleepmate.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.ln
import kotlin.math.roundToInt

class ImageEnhancementLabTest {

    @Test
    fun lowLightEnhancementPreservesSourceAndDimensionsForSmallFrames() {
        val pixels = ByteArray(16) { (it * 13).toByte() }
        val original = pixels.copyOf()
        val frame = GrayFrame(frameId = 10L, width = 4, height = 4, pixels = pixels)

        val result = LowLightEnhancementLab.enhance(
            frame,
            LowLightEnhancementConfig(
                enableClahe = true,
                enableBilateral = false,
                enableTemporalDenoise = false,
                claheTileSize = 8
            )
        )

        assertArrayEquals(original, frame.pixels)
        assertEquals(4, result.frame.width)
        assertEquals(4, result.frame.height)
        assertEquals(16, result.frame.pixels.size)
        assertTrue(result.diagnostics.methodsApplied.contains("adaptive_gamma"))
        assertTrue(result.diagnostics.methodsApplied.contains("clahe"))
    }

    @Test
    fun adaptiveGammaReusesInputMeanAndPreservesExactPixelMapping() {
        val pixels = ByteArray(64) { index -> ((index * 37 + 11) % 180).toByte() }
        val original = pixels.copyOf()
        val mean = pixels.sumOf { it.toInt() and 0xff }.toFloat() / pixels.size
        val gamma = (ln(0.46) / ln((mean / 255.0).coerceIn(0.02, 0.98)))
            .coerceIn(0.55, 1.65)
        val expected = ByteArray(pixels.size) { index ->
            (255.0 * Math.pow(
                (pixels[index].toInt() and 0xff) / 255.0,
                gamma
            )).roundToInt().coerceIn(0, 255).toByte()
        }

        val result = LowLightEnhancementLab.enhance(
            GrayFrame(11L, 8, 8, pixels),
            LowLightEnhancementConfig(
                enableClahe = false,
                enableBilateral = false,
                enableTemporalDenoise = false
            )
        )

        assertArrayEquals(expected, result.frame.pixels)
        assertArrayEquals(original, pixels)
        assertEquals(mean, result.diagnostics.inputMean, 0f)
    }

    @Test
    fun claheInPlaceMatchesThePreviousOutOfPlacePixelMappingExactly() {
        val width = 37
        val height = 29
        val pixels = ByteArray(width * height) { index ->
            ((index * 73 + index / 7 * 19 + 23) % 256).toByte()
        }
        val original = pixels.copyOf()
        val gammaOnly = LowLightEnhancementLab.enhance(
            GrayFrame(12L, width, height, pixels.copyOf()),
            LowLightEnhancementConfig(enableClahe = false)
        ).frame.pixels
        val expected = referenceClahe(gammaOnly.copyOf(), width, height, 16, 2.0f)

        val actual = LowLightEnhancementLab.enhance(
            GrayFrame(12L, width, height, pixels),
            LowLightEnhancementConfig(
                enableClahe = true,
                claheTileSize = 16,
                claheClipLimit = 2.0f,
                enableBilateral = false,
                enableTemporalDenoise = false
            )
        )

        assertArrayEquals(expected, actual.frame.pixels)
        assertArrayEquals(original, pixels)
    }

    private fun referenceClahe(
        input: ByteArray,
        width: Int,
        height: Int,
        tileSize: Int,
        clipLimit: Float
    ): ByteArray {
        val tilesX = (width - 1) / tileSize + 1
        val tilesY = (height - 1) / tileSize + 1
        val maps = Array(tilesY) { Array(tilesX) { IntArray(256) } }

        for (ty in 0 until tilesY) for (tx in 0 until tilesX) {
            val x0 = tx * tileSize
            val y0 = ty * tileSize
            val x1 = kotlin.math.min(width, x0 + tileSize)
            val y1 = kotlin.math.min(height, y0 + tileSize)
            val histogram = IntArray(256)
            var count = 0
            for (y in y0 until y1) for (x in x0 until x1) {
                histogram[input[y * width + x].toInt() and 0xff]++
                count++
            }
            val limit = kotlin.math.max(1, (clipLimit * count / 256.0f).roundToInt())
            var excess = 0
            for (i in histogram.indices) if (histogram[i] > limit) {
                excess += histogram[i] - limit
                histogram[i] = limit
            }
            val each = excess / 256
            val remainder = excess % 256
            for (i in histogram.indices) histogram[i] += each + if (i < remainder) 1 else 0
            var cumulative = 0
            val map = maps[ty][tx]
            for (i in histogram.indices) {
                cumulative += histogram[i]
                map[i] = ((cumulative * 255L) / kotlin.math.max(1, count))
                    .toInt().coerceIn(0, 255)
            }
        }

        val output = ByteArray(input.size)
        for (y in 0 until height) {
            val gy = (y + 0.5f) / tileSize - 0.5f
            val ty0 = gy.toInt().coerceIn(0, tilesY - 1)
            val ty1 = kotlin.math.min(tilesY - 1, ty0 + 1)
            val fy = (gy - ty0).coerceIn(0f, 1f)
            for (x in 0 until width) {
                val gx = (x + 0.5f) / tileSize - 0.5f
                val tx0 = gx.toInt().coerceIn(0, tilesX - 1)
                val tx1 = kotlin.math.min(tilesX - 1, tx0 + 1)
                val fx = (gx - tx0).coerceIn(0f, 1f)
                val value = input[y * width + x].toInt() and 0xff
                val top = maps[ty0][tx0][value] * (1f - fx) + maps[ty0][tx1][value] * fx
                val bottom = maps[ty1][tx0][value] * (1f - fx) + maps[ty1][tx1][value] * fx
                output[y * width + x] = (top * (1f - fy) + bottom * fy)
                    .roundToInt().coerceIn(0, 255).toByte()
            }
        }
        return output
    }

    @Test
    fun lowLightTemporalDenoiseAcceptsAnEarlierAlignedEnhancedFrame() {
        val source = ByteArray(16 * 16) { index -> ((index * 17) % 220).toByte() }
        val config = LowLightEnhancementConfig(
            enableClahe = true,
            enableBilateral = false,
            enableTemporalDenoise = true,
            temporalMaxMeanDifference = 40f,
            temporalBlend = 0.2f
        )
        val previousEnhanced = LowLightEnhancementLab.enhance(
            GrayFrame(1L, 16, 16, source.copyOf()),
            config.copy(enableTemporalDenoise = false)
        ).frame
        val current = GrayFrame(2L, 16, 16, source.copyOf())

        val result = LowLightEnhancementLab.enhance(
            current,
            config,
            previousEnhanced.deepCopy()
        )

        assertTrue(result.diagnostics.temporalUsed)
        assertTrue(result.diagnostics.methodsApplied.contains("temporal_denoise_translation_aligned"))
        assertEquals(16 * 16, result.frame.pixels.size)
    }

    @Test
    fun bilateralToneMappingPreservesSourceAndFrameShape() {
        val pixels = ByteArray(64) { index -> (40 + index * 3).toByte() }
        val original = pixels.copyOf()
        val frame = GrayFrame(20L, 8, 8, pixels)

        val result = BilateralToneMappingLab.enhance(frame)

        assertArrayEquals(original, frame.pixels)
        assertEquals(8, result.frame.width)
        assertEquals(8, result.frame.height)
        assertEquals(64, result.frame.pixels.size)
    }

    @Test
    fun strongLightAssessmentAndCompressionRespectRegionAndSourceOwnership() {
        val pixels = ByteArray(16) { index ->
            if (index / 4 < 2 && index % 4 < 2) 255.toByte() else 80.toByte()
        }
        val original = pixels.copyOf()
        val frame = GrayFrame(30L, 4, 4, pixels)
        val region = HighlightRegion(left = 0, top = 0, right = 2, bottom = 2)

        val assessed = StrongLightEnhancementLab.assess(frame, region)
        val compressed = StrongLightEnhancementLab.compressHighlights(frame, region)

        assertArrayEquals(original, frame.pixels)
        assertEquals(1f, assessed.regionClippedRatio!!, 0f)
        assertTrue(assessed.likelyHighlightDamage)
        assertEquals(4, compressed.frame.width)
        assertEquals(4, compressed.frame.height)
        assertEquals(16, compressed.frame.pixels.size)
    }
}
