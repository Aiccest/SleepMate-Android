package com.sleepmate.app

import java.nio.ByteBuffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class Nv21LowLightFrameTest {
    @Test
    fun packsPaddedPlanesIntoTightNv21AndPreservesVuOrder() {
        val y = ByteBuffer.wrap(byteArrayOf(
            10, 11, 99, 99,
            12, 13, 99, 99
        ))
        val u = ByteBuffer.wrap(byteArrayOf(21, 99, 22, 99))
        val v = ByteBuffer.wrap(byteArrayOf(31, 99, 32, 99))

        val result = Nv21LowLightFrame.build(
            width = 2,
            height = 2,
            yBuffer = y,
            yRowStride = 4,
            yPixelStride = 1,
            uBuffer = u,
            uRowStride = 4,
            uPixelStride = 2,
            vBuffer = v,
            vRowStride = 4,
            vPixelStride = 2,
            enableEnhancement = false
        )

        assertNotNull(result)
        val bytes = ByteArray(6)
        result!!.buffer.get(bytes)
        assertArrayEquals(byteArrayOf(10, 11, 12, 13, 31, 21), bytes)
        assertEquals(2, result.width)
        assertEquals(2, result.height)
    }

    @Test
    fun supportsNonUnitLumaPixelStrideWithoutMutatingSource() {
        val y = ByteBuffer.wrap(byteArrayOf(10, 0, 20, 0, 99, 30, 0, 40, 0))
        val original = y.array().copyOf()
        val chromaU = ByteBuffer.wrap(byteArrayOf(50))
        val chromaV = ByteBuffer.wrap(byteArrayOf(60))

        val result = Nv21LowLightFrame.build(
            width = 2,
            height = 2,
            yBuffer = y,
            yRowStride = 5,
            yPixelStride = 2,
            uBuffer = chromaU,
            uRowStride = 2,
            uPixelStride = 1,
            vBuffer = chromaV,
            vRowStride = 2,
            vPixelStride = 1,
            enableEnhancement = false
        )

        assertNotNull(result)
        val bytes = ByteArray(6)
        result!!.buffer.get(bytes)
        assertArrayEquals(byteArrayOf(10, 20, 30, 40, 60, 50), bytes)
        assertArrayEquals(original, y.array())
    }

    @Test
    fun enhancementChangesOnlyLumaAndReturnsNv21SizedBuffer() {
        val y = ByteBuffer.wrap(ByteArray(16) { 20 })
        val u = ByteBuffer.wrap(byteArrayOf(70, 99, 71, 99, 72, 99, 73, 99))
        val v = ByteBuffer.wrap(byteArrayOf(80, 99, 81, 99, 82, 99, 83, 99))
        val originalY = y.array().copyOf()
        val originalU = u.array().copyOf()
        val originalV = v.array().copyOf()

        val result = Nv21LowLightFrame.build(
            width = 4,
            height = 4,
            yBuffer = y,
            yRowStride = 4,
            yPixelStride = 1,
            uBuffer = u,
            uRowStride = 4,
            uPixelStride = 2,
            vBuffer = v,
            vRowStride = 4,
            vPixelStride = 2,
            enableEnhancement = true
        )

        assertNotNull(result)
        assertTrue(result!!.methodsApplied.contains("adaptive_gamma"))
        assertTrue(result.methodsApplied.contains("clahe"))
        assertEquals(24, result.buffer.remaining())
        val bytes = ByteArray(24)
        result.buffer.get(bytes)
        val expectedLuma = LowLightEnhancementLab.enhance(
            GrayFrame(3L, 4, 4, ByteArray(16) { 20 }),
            LowLightEnhancementConfig(
                enableClahe = true,
                enableBilateral = false,
                enableTemporalDenoise = false,
                claheTileSize = 32,
                claheClipLimit = 2.0f
            )
        ).frame.pixels
        assertArrayEquals(expectedLuma, bytes.copyOfRange(0, 16))
        assertArrayEquals(
            byteArrayOf(80, 70, 81, 71, 82, 72, 83, 73),
            bytes.copyOfRange(16, 24)
        )
        assertArrayEquals(originalY, y.array())
        assertArrayEquals(originalU, u.array())
        assertArrayEquals(originalV, v.array())
    }

    @Test
    fun respectsNonZeroPlaneBufferPositions() {
        val y = ByteBuffer.wrap(byteArrayOf(99, 10, 11, 99, 12, 13, 99))
            .apply { position(1) }
        val u = ByteBuffer.wrap(byteArrayOf(99, 21, 99)).apply { position(1) }
        val v = ByteBuffer.wrap(byteArrayOf(99, 31, 99)).apply { position(1) }

        val result = Nv21LowLightFrame.build(
            width = 2,
            height = 2,
            yBuffer = y,
            yRowStride = 3,
            yPixelStride = 1,
            uBuffer = u,
            uRowStride = 2,
            uPixelStride = 1,
            vBuffer = v,
            vRowStride = 2,
            vPixelStride = 1,
            enableEnhancement = false
        )

        assertNotNull(result)
        val bytes = ByteArray(6)
        result!!.buffer.get(bytes)
        assertArrayEquals(byteArrayOf(10, 11, 12, 13, 31, 21), bytes)
    }

    @Test
    fun acceptsPaddedChromaRowsWithNonUnitPixelStride() {
        val y = ByteBuffer.wrap(byteArrayOf(1, 2, 3, 4, 5, 6, 7, 8))
        val u = ByteBuffer.wrap(byteArrayOf(10, 99, 11, 99))
        val v = ByteBuffer.wrap(byteArrayOf(20, 99, 21, 99))

        val result = Nv21LowLightFrame.build(
            width = 4,
            height = 2,
            yBuffer = y,
            yRowStride = 4,
            yPixelStride = 1,
            uBuffer = u,
            uRowStride = 4,
            uPixelStride = 2,
            vBuffer = v,
            vRowStride = 4,
            vPixelStride = 2,
            enableEnhancement = false
        )

        assertNotNull(result)
        val bytes = ByteArray(12)
        result!!.buffer.get(bytes)
        assertArrayEquals(
            byteArrayOf(1, 2, 3, 4, 5, 6, 7, 8, 20, 10, 21, 11),
            bytes
        )
    }

    @Test
    fun rejectsRowsThatOverlapWhenPixelStrideExceedsOne() {
        val y = ByteBuffer.wrap(ByteArray(20) { 10 })
        val u = ByteBuffer.wrap(ByteArray(8) { 20 })
        val v = ByteBuffer.wrap(ByteArray(8) { 30 })

        assertNull(Nv21LowLightFrame.build(
            width = 4,
            height = 4,
            yBuffer = y,
            yRowStride = 4,
            yPixelStride = 2,
            uBuffer = u,
            uRowStride = 4,
            uPixelStride = 2,
            vBuffer = v,
            vRowStride = 4,
            vPixelStride = 2,
            enableEnhancement = false
        ))
        assertNull(Nv21LowLightFrame.build(
            width = 4,
            height = 4,
            yBuffer = y,
            yRowStride = 4,
            yPixelStride = 1,
            uBuffer = u,
            uRowStride = 2,
            uPixelStride = 2,
            vBuffer = v,
            vRowStride = 4,
            vPixelStride = 2,
            enableEnhancement = false
        ))
        assertNull(Nv21LowLightFrame.build(
            width = 4,
            height = 4,
            yBuffer = y,
            yRowStride = 4,
            yPixelStride = 1,
            uBuffer = u,
            uRowStride = 4,
            uPixelStride = 2,
            vBuffer = v,
            vRowStride = 2,
            vPixelStride = 2,
            enableEnhancement = false
        ))
    }

    @Test
    fun rejectsOddDimensionsAndTruncatedPlaneBuffers() {
        val one = ByteBuffer.wrap(byteArrayOf(1))
        assertNull(Nv21LowLightFrame.build(
            3, 2, one, 3, 1, one, 2, 1, one, 2, 1, false
        ))
        assertNull(Nv21LowLightFrame.build(
            2, 2, one, 2, 1, one, 2, 1, one, 2, 1, false
        ))
    }
}
