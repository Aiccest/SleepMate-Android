package com.sleepmate.app

import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.min

internal data class LumaPlaneSample(
    val mean: Double,
    val minimum: Int,
    val maximum: Int
)

/**
 * Samples the visible luma plane without changing the caller's buffer state.
 * Plane row offsets are relative to the buffer's current position, not index zero.
 */
internal fun sampleLumaPlane(
    source: ByteBuffer,
    width: Int,
    height: Int,
    rowStride: Int,
    pixelStride: Int
): LumaPlaneSample? {
    if (width <= 0 || height <= 0 || rowStride <= 0 || pixelStride <= 0) return null
    // A row must contain every addressed sample; otherwise offsets can spill into
    // the next row while still remaining inside the buffer limit.
    val minimumRowBytes = (width - 1).toLong() * pixelStride.toLong() + 1L
    if (rowStride.toLong() < minimumRowBytes) return null

    val buffer = source.duplicate()
    val base = buffer.position().toLong()
    val limit = buffer.limit().toLong()
    if (base < 0L || base > limit) return null

    val xStep = max(1, width / 16)
    val yStep = max(1, height / 12)
    val expectedColumns = (width - 1) / xStep + 1
    val expectedRows = (height - 1) / yStep + 1
    val expectedSamples = expectedColumns.toLong() * expectedRows.toLong()
    var minimum = 255
    var maximum = 0
    var sum = 0L
    var count = 0L

    for (y in 0 until height step yStep) {
        for (x in 0 until width step xStep) {
            val offset = base + y.toLong() * rowStride.toLong() +
                x.toLong() * pixelStride.toLong()
            if (offset < base || offset >= limit) return null
            val value = buffer.get(offset.toInt()).toInt() and 0xFF
            minimum = min(minimum, value)
            maximum = max(maximum, value)
            sum += value.toLong()
            count++
        }
    }
    if (count != expectedSamples || count == 0L) return null
    return LumaPlaneSample(sum.toDouble() / count.toDouble(), minimum, maximum)
}
