package com.sleepmate.app

import java.nio.ByteBuffer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class LumaPlaneSamplerTest {
    @Test
    fun samplesFromCurrentBufferPositionAndPreservesOriginalPosition() {
        val buffer = ByteBuffer.wrap(byteArrayOf(99, 98, 10, 20, 0, 30, 40, 97))
        buffer.position(2)
        buffer.limit(7)

        val sample = sampleLumaPlane(
            source = buffer,
            width = 2,
            height = 2,
            rowStride = 3,
            pixelStride = 1
        )

        assertEquals(25.0, sample!!.mean, 0.0)
        assertEquals(10, sample.minimum)
        assertEquals(40, sample.maximum)
        assertEquals(2, buffer.position())
        assertEquals(7, buffer.limit())
    }

    @Test
    fun rejectsTruncatedPlaneInsteadOfReturningBiasedPartialSample() {
        val buffer = ByteBuffer.wrap(byteArrayOf(10, 20, 0, 30))
        buffer.position(1)

        assertNull(
            sampleLumaPlane(
                source = buffer,
                width = 2,
                height = 2,
                rowStride = 3,
                pixelStride = 1
            )
        )
    }

    @Test
    fun rejectsRowStrideThatCannotContainTheLastPixel() {
        val buffer = ByteBuffer.wrap(byteArrayOf(10, 20, 30, 40, 50, 60))

        assertNull(
            sampleLumaPlane(
                source = buffer,
                width = 3,
                height = 2,
                rowStride = 2,
                pixelStride = 1
            )
        )
    }

    @Test
    fun acceptsPixelStrideWithSufficientRowPadding() {
        val buffer = ByteBuffer.wrap(byteArrayOf(10, 0, 20, 0, 30, 99, 40, 0, 50, 0, 60))

        val sample = sampleLumaPlane(
            source = buffer,
            width = 3,
            height = 2,
            rowStride = 6,
            pixelStride = 2
        )

        assertEquals(35.0, sample!!.mean, 0.0)
    }

    @Test
    fun rejectsInvalidDimensionsAndStrides() {
        val buffer = ByteBuffer.wrap(byteArrayOf(10))
        assertNull(sampleLumaPlane(buffer, 0, 1, 1, 1))
        assertNull(sampleLumaPlane(buffer, 1, 1, 0, 1))
        assertNull(sampleLumaPlane(buffer, 1, 1, 1, 0))
    }
}
