package com.sleepmate.app

import java.nio.ByteBuffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class YuvPreviewConversionTest {

    private fun paddedPlane(
        values: ByteArray,
        rowStride: Int,
        pixelStride: Int
    ) = PreviewYuvPlane(
        buffer = ByteBuffer.wrap(values).apply { position(1) },
        rowStride = rowStride,
        pixelStride = pixelStride
    )

    private fun convert(rotation: Int) = downsampleYuv420ToNv21(
        sourceWidth = 4,
        sourceHeight = 2,
        rotationDegrees = rotation,
        yPlane = paddedPlane(
            byteArrayOf(99, 1, 2, 3, 4, 99, 99, 5, 6, 7, 8, 99, 99),
            rowStride = 6,
            pixelStride = 1
        ),
        uPlane = paddedPlane(
            byteArrayOf(99, 10, 99, 20, 99),
            rowStride = 4,
            pixelStride = 2
        ),
        vPlane = paddedPlane(
            byteArrayOf(99, 30, 99, 40, 99),
            rowStride = 4,
            pixelStride = 2
        )
    )

    @Test
    fun samplesPaddedPlanesAndRotatesLumaAndChromaTogether() {
        val expected = mapOf(
            0 to byteArrayOf(1, 2, 3, 4, 5, 6, 7, 8, 30, 10, 40, 20),
            90 to byteArrayOf(5, 1, 6, 2, 7, 3, 8, 4, 30, 10, 40, 20),
            180 to byteArrayOf(8, 7, 6, 5, 4, 3, 2, 1, 40, 20, 30, 10),
            270 to byteArrayOf(4, 8, 3, 7, 2, 6, 1, 5, 40, 20, 30, 10)
        )

        expected.forEach { (rotation, expectedBytes) ->
            val converted = requireNotNull(convert(rotation))
            val expectedWidth = if (rotation == 90 || rotation == 270) 2 else 4
            val expectedHeight = if (rotation == 90 || rotation == 270) 4 else 2

            assertEquals(expectedWidth, converted.width)
            assertEquals(expectedHeight, converted.height)
            assertArrayEquals(expectedBytes, converted.bytes)
        }
    }

    @Test
    fun rejectsUnsupportedRotationAndOutOfBoundsPlaneReads() {
        val unsupported = downsampleYuv420ToNv21(
            sourceWidth = 4,
            sourceHeight = 2,
            rotationDegrees = 45,
            yPlane = paddedPlane(byteArrayOf(99, 1, 2, 3, 4, 99, 99, 5, 6, 7, 8), 6, 1),
            uPlane = paddedPlane(byteArrayOf(99, 10, 99, 20), 4, 2),
            vPlane = paddedPlane(byteArrayOf(99, 30, 99, 40), 4, 2)
        )
        assertNull(unsupported)

        val truncated = downsampleYuv420ToNv21(
            sourceWidth = 4,
            sourceHeight = 2,
            rotationDegrees = 0,
            yPlane = PreviewYuvPlane(ByteBuffer.wrap(byteArrayOf(1, 2)), 4, 1),
            uPlane = paddedPlane(byteArrayOf(99, 10, 99, 20), 4, 2),
            vPlane = paddedPlane(byteArrayOf(99, 30, 99, 40), 4, 2)
        )
        assertNull(truncated)
    }
}
