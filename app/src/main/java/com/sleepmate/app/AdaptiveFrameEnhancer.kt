package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.ImageFormat
import androidx.camera.core.ImageProxy
import kotlin.math.ln

/**
 * Camera-frame adapter for LowLightEnhancementLab's adaptive Gamma + CLAHE path.
 * This adapter is shared by formal monitoring and the recognition experiment.
 * It reads only the Y plane and never mutates ImageProxy.
 */
internal object AdaptiveFrameEnhancer {
    private const val MAX_DETECTION_DIMENSION = 640

    data class Result(
        val bitmap: Bitmap,
        val rawMeanLuma: Double,
        val gamma: Double,
        val claheClipLimit: Double,
        val methodsApplied: List<String>,
        val samplingNanos: Long,
        val enhancementNanos: Long,
        val bitmapNanos: Long
    ) {
        fun diagnostic(): String =
            "rawMean=${"%.1f".format(java.util.Locale.US, rawMeanLuma)} " +
                "gamma=${"%.3f".format(java.util.Locale.US, gamma)} " +
                "claheClip=$claheClipLimit methods=${methodsApplied.joinToString("+")}"
    }

    fun enhance(proxy: ImageProxy): Result? {
        val samplingStarted = System.nanoTime()
        if (proxy.format != ImageFormat.YUV_420_888) return null
        val plane = proxy.planes.firstOrNull() ?: return null
        val sourceWidth = proxy.width
        val sourceHeight = proxy.height
        if (sourceWidth <= 0 || sourceHeight <= 0) return null

        // Downsample the Y plane before Gamma/CLAHE so the expensive CPU work
        // scales with the detector input, not the camera's full sensor frame.
        // Coordinates remain internally consistent because ML Kit, validation
        // and overlays all consume this same prepared bitmap.
        val scale = minOf(1.0, MAX_DETECTION_DIMENSION.toDouble() /
            maxOf(sourceWidth, sourceHeight).toDouble())
        val width = (sourceWidth * scale).toInt().coerceAtLeast(1)
        val height = (sourceHeight * scale).toInt().coerceAtLeast(1)

        val buffer = plane.buffer.duplicate()
        val luma = ByteArray(width * height)
        var sum = 0.0
        var count = 0
        for (y in 0 until height) {
            val sourceY = (((y + 0.5) * sourceHeight / height).toInt())
                .coerceIn(0, sourceHeight - 1)
            val rowOffset = sourceY * plane.rowStride
            for (x in 0 until width) {
                val sourceX = (((x + 0.5) * sourceWidth / width).toInt())
                    .coerceIn(0, sourceWidth - 1)
                val offset = rowOffset + sourceX * plane.pixelStride
                if (offset !in 0 until buffer.limit()) continue
                val value = buffer.get(offset)
                luma[y * width + x] = value
                sum += value.toInt() and 0xff
                count++
            }
        }
        // Missing plane samples must not silently become zero-valued pixels:
        // that would fabricate a dark frame and could contaminate formal recognition.
        if (count != luma.size) return null
        val samplingNanos = System.nanoTime() - samplingStarted

        val enhancementStarted = System.nanoTime()
        val config = LowLightEnhancementConfig(
            enableClahe = true,
            enableBilateral = false,
            enableTemporalDenoise = false,
            claheTileSize = 32,
            claheClipLimit = 2.0f
        )
        val enhanced = LowLightEnhancementLab.enhance(
            GrayFrame(
                frameId = proxy.imageInfo.timestamp,
                width = width,
                height = height,
                pixels = luma
            ),
            config
        )
        val enhancementNanos = System.nanoTime() - enhancementStarted
        val bitmapStarted = System.nanoTime()
        val output = enhanced.frame.pixels
        val argb = IntArray(output.size) { index ->
            val value = output[index].toInt() and 0xff
            (0xff shl 24) or (value shl 16) or (value shl 8) or value
        }
        val mean = sum / count
        val normalizedMean = (mean / 255.0).coerceIn(0.02, 0.98)
        val gamma = (ln(0.46) / ln(normalizedMean)).coerceIn(0.55, 1.65)

        // Keep ownership local until the complete Result has been constructed.
        // If setPixels() or any later result preparation fails, do not leak the
        // newly allocated bitmap before it can be handed to the caller.
        var ownedBitmap: Bitmap? = null
        try {
            val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            ownedBitmap = bitmap
            bitmap.setPixels(argb, 0, width, 0, 0, width, height)
            val bitmapNanos = System.nanoTime() - bitmapStarted
            val result = Result(
                bitmap = bitmap,
                rawMeanLuma = mean,
                gamma = gamma,
                claheClipLimit = config.claheClipLimit.toDouble(),
                methodsApplied = enhanced.diagnostics.methodsApplied,
                samplingNanos = samplingNanos,
                enhancementNanos = enhancementNanos,
                bitmapNanos = bitmapNanos
            )
            ownedBitmap = null
            return result
        } finally {
            ownedBitmap?.takeIf { !it.isRecycled }?.recycle()
        }
    }
}
