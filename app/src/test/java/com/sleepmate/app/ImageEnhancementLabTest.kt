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
