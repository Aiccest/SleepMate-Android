package com.sleepmate.app

import android.graphics.Bitmap

internal data class NativeFacePoint(val x: Float, val y: Float)

internal data class NativeFaceBox(
    val score: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val landmarks: List<NativeFacePoint>
)

internal data class NativeFaceDetectionResult(
    val faceCount: Int,
    val eligibleFaceCount: Int,
    val elapsedNanos: Long,
    val faces: List<NativeFaceBox>,
    val errorMessage: String? = null
)

/** Isolated native YuNet experiment; ProtectionService never calls this class. */
internal object YuNetNative {
    private val loadError: String? = try {
        System.loadLibrary("sleepmate_yunet")
        null
    } catch (error: LinkageError) {
        error.javaClass.simpleName + ": " + (error.message ?: "native library load failed")
    }

    private external fun nativeDetect(argbPixels: IntArray, width: Int, height: Int): FloatArray

    fun detect(bitmap: Bitmap): NativeFaceDetectionResult {
        if (loadError != null) return NativeFaceDetectionResult(0, 0, 0L, emptyList(), loadError)
        val started = System.nanoTime()
        return try {
            val width = bitmap.width
            val height = bitmap.height
            val pixels = IntArray(width * height)
            bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
            val raw = nativeDetect(pixels, width, height)
            if (raw.isEmpty()) {
                return NativeFaceDetectionResult(0, 0, System.nanoTime() - started, emptyList(), "native detector returned no data")
            }
            val count = raw[0].toInt().coerceIn(0, 1024)
            if (raw.size < 1 + count * 15) {
                return NativeFaceDetectionResult(0, 0, System.nanoTime() - started, emptyList(), "native detector returned truncated data")
            }
            val faces = ArrayList<NativeFaceBox>(count)
            for (index in 0 until count) {
                val offset = 1 + index * 15
                val left = raw[offset + 1]
                val top = raw[offset + 2]
                val boxWidth = raw[offset + 3]
                val boxHeight = raw[offset + 4]
                val landmarks = ArrayList<NativeFacePoint>(5)
                for (point in 0 until 5) {
                    landmarks += NativeFacePoint(raw[offset + 5 + point * 2], raw[offset + 6 + point * 2])
                }
                faces += NativeFaceBox(
                    score = raw[offset],
                    left = left,
                    top = top,
                    right = left + boxWidth,
                    bottom = top + boxHeight,
                    landmarks = landmarks
                )
            }
            val eligible = faces.count { (it.right - it.left) / width.toFloat() >= 0.05f }
            NativeFaceDetectionResult(count, eligible, System.nanoTime() - started, faces)
        } catch (error: Exception) {
            NativeFaceDetectionResult(0, 0, System.nanoTime() - started, emptyList(),
                error.javaClass.simpleName + ": " + (error.message ?: "native detection failed"))
        } catch (error: LinkageError) {
            NativeFaceDetectionResult(0, 0, System.nanoTime() - started, emptyList(),
                error.javaClass.simpleName + ": " + (error.message ?: "native detection failed"))
        }
    }
}
