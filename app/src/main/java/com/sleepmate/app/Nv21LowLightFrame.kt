package com.sleepmate.app

import java.nio.ByteBuffer

/**
 * Builds an owned, tightly packed NV21 frame from CameraX YUV_420_888 planes.
 * Only the luma plane is enhanced; chroma is copied unchanged in NV21 VU order.
 * The source buffers are duplicated and never modified.
 */
internal object Nv21LowLightFrame {
    data class Result(
        val buffer: ByteBuffer,
        val width: Int,
        val height: Int,
        val rawMeanLuma: Float,
        val enhancedMeanLuma: Float,
        val methodsApplied: List<String>,
        val conversionNanos: Long,
        val enhancementNanos: Long,
        val packingNanos: Long
    ) {
        val diagnostic: String
            get() = "Ymean=${"%.1f".format(java.util.Locale.US, rawMeanLuma)}->" +
                "${"%.1f".format(java.util.Locale.US, enhancedMeanLuma)} " +
                "methods=${methodsApplied.joinToString("+")}"
    }

    fun build(
        width: Int,
        height: Int,
        yBuffer: ByteBuffer,
        yRowStride: Int,
        yPixelStride: Int,
        uBuffer: ByteBuffer,
        uRowStride: Int,
        uPixelStride: Int,
        vBuffer: ByteBuffer,
        vRowStride: Int,
        vPixelStride: Int,
        enableEnhancement: Boolean
    ): Result? {
        if (width <= 0 || height <= 0 || width % 2 != 0 || height % 2 != 0) return null
        if (yPixelStride <= 0 || uPixelStride <= 0 || vPixelStride <= 0) return null
        // A row must span the last sampled pixel, not merely the pixel count.
        // Use Long arithmetic so malformed large strides cannot overflow.
        val minimumYRowStride = (width.toLong() - 1L) * yPixelStride + 1L
        val chromaWidth = width / 2
        val minimumURowStride = (chromaWidth.toLong() - 1L) * uPixelStride + 1L
        val minimumVRowStride = (chromaWidth.toLong() - 1L) * vPixelStride + 1L
        if (yRowStride.toLong() < minimumYRowStride ||
            uRowStride.toLong() < minimumURowStride ||
            vRowStride.toLong() < minimumVRowStride
        ) return null

        val started = System.nanoTime()
        val y = yBuffer.duplicate()
        val u = uBuffer.duplicate()
        val v = vBuffer.duplicate()
        val lumaSize = width.toLong() * height
        val chromaSize = lumaSize / 2L
        val totalSize = lumaSize + chromaSize
        if (totalSize > Int.MAX_VALUE) return null

        val yBase = y.position()
        val uBase = u.position()
        val vBase = v.position()
        // The final NV21 array owns its luma prefix; write CameraX Y samples
        // directly into it instead of allocating a second full-size Y array.
        val output = ByteArray(totalSize.toInt())
        var sum = 0L
        for (row in 0 until height) {
            val rowStart = yBase.toLong() + row.toLong() * yRowStride
            for (column in 0 until width) {
                val offset = rowStart + column.toLong() * yPixelStride
                if (offset < yBase.toLong() || offset >= y.limit().toLong()) return null
                val value = y.get(offset.toInt())
                output[row * width + column] = value
                sum += value.toInt() and 0xff
            }
        }

        val conversionNanos = System.nanoTime() - started
        val rawMean = sum.toFloat() / lumaSize
        var enhancedMean = rawMean
        var methods = emptyList<String>()
        var enhancementNanos = 0L
        if (enableEnhancement) {
            val enhancementStarted = System.nanoTime()
            val diagnostics = LowLightEnhancementLab.enhanceOwnedLumaInPlace(
                width = width,
                height = height,
                packedPixels = output,
                config = LowLightEnhancementConfig(
                    enableClahe = true,
                    enableBilateral = false,
                    enableTemporalDenoise = false,
                    claheTileSize = 32,
                    claheClipLimit = 2.0f
                )
            )
            enhancedMean = diagnostics.outputMean
            methods = diagnostics.methodsApplied
            enhancementNanos = System.nanoTime() - enhancementStarted
        }

        val packingStarted = System.nanoTime()
        var chromaOffset = lumaSize.toInt()
        for (row in 0 until height / 2) {
            val uRowStart = uBase.toLong() + row.toLong() * uRowStride
            val vRowStart = vBase.toLong() + row.toLong() * vRowStride
            for (column in 0 until width / 2) {
                val uOffset = uRowStart + column.toLong() * uPixelStride
                val vOffset = vRowStart + column.toLong() * vPixelStride
                if (uOffset < uBase.toLong() || uOffset >= u.limit().toLong() ||
                    vOffset < vBase.toLong() || vOffset >= v.limit().toLong()
                ) return null
                // NV21 stores each chroma pair as V then U.
                output[chromaOffset++] = v.get(vOffset.toInt())
                output[chromaOffset++] = u.get(uOffset.toInt())
            }
        }

        val packedBuffer = ByteBuffer.wrap(output)
        val packingNanos = System.nanoTime() - packingStarted

        return Result(
            buffer = packedBuffer,
            width = width,
            height = height,
            rawMeanLuma = rawMean,
            enhancedMeanLuma = enhancedMean,
            methodsApplied = methods,
            conversionNanos = conversionNanos,
            enhancementNanos = enhancementNanos,
            packingNanos = packingNanos
        )
    }
}
