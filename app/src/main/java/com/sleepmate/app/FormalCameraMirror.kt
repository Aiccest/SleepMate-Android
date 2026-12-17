package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.ImageProxy
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.min

/**
 * Read-only, optional UI mirror of the formal camera pipeline.
 *
 * The service remains the only CameraX owner and the only ML Kit caller.
 * A subscriber receives a throttled, downsampled copy of an admitted formal
 * frame plus the result produced for that same ImageProxy. Preview work is
 * best-effort and never owns or closes the ImageProxy.
 */
internal object FormalCameraMirror {
    data class FaceOverlay(
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float,
        val leftEye: Pair<Float, Float>?,
        val rightEye: Pair<Float, Float>?
    )

    data class FrameResult(
        val timestampNs: Long,
        val frameWidth: Int,
        val frameHeight: Int,
        val faceCount: Int,
        val acceptedFaceCount: Int,
        val targetIndex: Int?,
        val leftEyeProbability: Float?,
        val rightEyeProbability: Float?,
        val frameState: String,
        val unknownCause: String?,
        val recoveryRotationDegrees: Int,
        val recoveryAttempts: Int,
        val elapsedMs: Double,
        val overlay: FaceOverlay?
    )

    data class Snapshot(
        val active: Boolean = false,
        val windowId: Long = -1L,
        val status: String = "等待正式摄像头窗口",
        val bitmap: Bitmap? = null,
        val bitmapTimestampNs: Long = -1L,
        val result: FrameResult? = null
    )

    private data class PreviewInput(
        val windowId: Long,
        val timestampNs: Long,
        val frameWidth: Int,
        val frameHeight: Int,
        val width: Int,
        val height: Int,
        val nv21: ByteArray
    )

    private val mutableSnapshot = MutableStateFlow(Snapshot())
    val snapshot: StateFlow<Snapshot> = mutableSnapshot.asStateFlow()

    private val subscribers = AtomicInteger(0)
    val hasSubscribers: Boolean get() = subscribers.get() > 0
    private val lastCopyAtMs = AtomicLong(0L)
    private val pendingInput = AtomicReference<PreviewInput?>(null)
    private val conversionScheduled = AtomicBoolean(false)
    private val conversionExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "SleepMate-Preview-Mirror").apply { isDaemon = true }
    }

    fun subscribe(): Closeable {
        subscribers.incrementAndGet()
        val closed = AtomicBoolean(false)
        return Closeable {
            if (closed.compareAndSet(false, true) && subscribers.decrementAndGet() == 0) {
                pendingInput.set(null)
                mutableSnapshot.value = mutableSnapshot.value.copy(
                    bitmap = null,
                    bitmapTimestampNs = -1L,
                    result = null,
                    status = if (mutableSnapshot.value.active) "正式摄像头运行中；等待实验页订阅" else "等待正式摄像头窗口"
                )
            }
        }
    }

    fun beginWindow(windowId: Long) {
        mutableSnapshot.value = Snapshot(
            active = true,
            windowId = windowId,
            status = "正式摄像头窗口已启动；等待首帧"
        )
        lastCopyAtMs.set(0L)
        pendingInput.set(null)
    }

    fun clearFrame(windowId: Long, reason: String) {
        val current = mutableSnapshot.value
        if (!current.active || current.windowId != windowId) return
        pendingInput.set(null)
        mutableSnapshot.value = current.copy(
            status = reason,
            bitmap = null,
            bitmapTimestampNs = -1L,
            result = null
        )
    }

    fun endWindow(windowId: Long, reason: String = "正式摄像头窗口已结束") {
        val current = mutableSnapshot.value
        if (current.windowId != windowId) return
        pendingInput.set(null)
        mutableSnapshot.value = Snapshot(
            active = false,
            windowId = windowId,
            status = reason
        )
    }

    fun stopAll(reason: String = "正式摄像头服务已停止") {
        pendingInput.set(null)
        mutableSnapshot.value = Snapshot(active = false, status = reason)
    }

    /**
     * Called only for a frame already admitted to formal ML Kit inference.
     * Sampling is throttled and bounded to a 320 px long edge. The proxy is
     * read synchronously only long enough to copy a small NV21 preview buffer.
     */
    fun offerFrame(windowId: Long, proxy: ImageProxy) {
        if (subscribers.get() <= 0) return
        val now = android.os.SystemClock.elapsedRealtime()
        val previous = lastCopyAtMs.get()
        if (now - previous < PREVIEW_INTERVAL_MS || !lastCopyAtMs.compareAndSet(previous, now)) return
        try {
            val input = copyPreviewInput(windowId, proxy) ?: return
            val current = mutableSnapshot.value
            if (!current.active || current.windowId != windowId || subscribers.get() <= 0) return
            mutableSnapshot.value = current.copy(
                status = "正式识别帧已接收",
                bitmap = null,
                bitmapTimestampNs = input.timestampNs,
                result = current.result?.takeIf { it.timestampNs == input.timestampNs }
            )
            pendingInput.set(input)
            scheduleConversion()
        } catch (_: Throwable) {
            // Preview is an optional side channel. Never fail or close the formal frame here.
        }
    }

    fun publishResult(windowId: Long, result: FrameResult) {
        if (subscribers.get() <= 0) return
        val current = mutableSnapshot.value
        if (!current.active || current.windowId != windowId) return
        mutableSnapshot.value = current.copy(
            status = "正式 ML Kit 结果已更新",
            result = result
        )
    }

    fun publishFailure(windowId: Long, timestampNs: Long, reason: String) {
        if (subscribers.get() <= 0) return
        val current = mutableSnapshot.value
        if (!current.active || current.windowId != windowId) return
        mutableSnapshot.value = current.copy(
            status = reason,
            result = FrameResult(
                timestampNs = timestampNs,
                frameWidth = 0,
                frameHeight = 0,
                faceCount = 0,
                acceptedFaceCount = 0,
                targetIndex = null,
                leftEyeProbability = null,
                rightEyeProbability = null,
                frameState = "UNKNOWN",
                unknownCause = "DETECTION_FAILURE",
                recoveryRotationDegrees = 0,
                recoveryAttempts = 0,
                elapsedMs = 0.0,
                overlay = null
            )
        )
    }

    private fun scheduleConversion() {
        if (!conversionScheduled.compareAndSet(false, true)) return
        try {
            conversionExecutor.execute {
                try {
                    while (true) {
                        val input = pendingInput.getAndSet(null) ?: break
                        if (subscribers.get() <= 0) continue
                        val bitmap = decodePreview(input) ?: continue
                        val current = mutableSnapshot.value
                        if (subscribers.get() > 0 &&
                            current.active &&
                            current.windowId == input.windowId &&
                            current.bitmapTimestampNs == input.timestampNs
                        ) {
                            mutableSnapshot.value = current.copy(bitmap = bitmap)
                        }
                    }
                } finally {
                    conversionScheduled.set(false)
                    if (pendingInput.get() != null && subscribers.get() > 0) scheduleConversion()
                }
            }
        } catch (_: Throwable) {
            conversionScheduled.set(false)
            pendingInput.set(null)
        }
    }

    private fun copyPreviewInput(windowId: Long, proxy: ImageProxy): PreviewInput? {
        if (proxy.format != ImageFormat.YUV_420_888 || proxy.planes.size < 3) return null
        val sourceWidth = proxy.width
        val sourceHeight = proxy.height
        if (sourceWidth < 2 || sourceHeight < 2) return null
        val rotation = normalizeCameraRotationDegrees(proxy.imageInfo.rotationDegrees)
        val frameWidth = if (rotation == 90 || rotation == 270) sourceHeight else sourceWidth
        val frameHeight = if (rotation == 90 || rotation == 270) sourceWidth else sourceHeight
        val scale = min(1.0, PREVIEW_MAX_EDGE.toDouble() / maxOf(frameWidth, frameHeight))
        val outWidth = ((frameWidth * scale).toInt().coerceAtLeast(2) / 2) * 2
        val outHeight = ((frameHeight * scale).toInt().coerceAtLeast(2) / 2) * 2
        val yPlane = proxy.planes[0]
        val uPlane = proxy.planes[1]
        val vPlane = proxy.planes[2]
        val yBuffer = yPlane.buffer.duplicate()
        val uBuffer = uPlane.buffer.duplicate()
        val vBuffer = vPlane.buffer.duplicate()
        val yBase = yBuffer.position()
        val uBase = uBuffer.position()
        val vBase = vBuffer.position()
        val output = ByteArray(outWidth * outHeight * 3 / 2)

        fun orientedX(outputX: Int): Int =
            ((outputX.toDouble() + 0.5) * frameWidth / outWidth).toInt().coerceIn(0, frameWidth - 1)
        fun orientedY(outputY: Int): Int =
            ((outputY.toDouble() + 0.5) * frameHeight / outHeight).toInt().coerceIn(0, frameHeight - 1)
        fun sourceX(outputX: Int, outputY: Int): Int {
            val x = orientedX(outputX)
            val y = orientedY(outputY)
            return when (rotation) {
                90 -> y
                180 -> sourceWidth - 1 - x
                270 -> sourceWidth - 1 - y
                else -> x
            }
        }
        fun sourceY(outputX: Int, outputY: Int): Int {
            val x = orientedX(outputX)
            val y = orientedY(outputY)
            return when (rotation) {
                90 -> sourceHeight - 1 - x
                180 -> sourceHeight - 1 - y
                270 -> x
                else -> y
            }
        }

        fun readSample(buffer: java.nio.ByteBuffer, base: Int, rowStride: Int, pixelStride: Int, x: Int, y: Int): Int {
            val offset = base.toLong() + y.toLong() * rowStride + x.toLong() * pixelStride
            if (offset < base.toLong() || offset >= buffer.limit().toLong()) return -1
            return buffer.get(offset.toInt()).toInt() and 0xff
        }

        var outputOffset = 0
        for (row in 0 until outHeight) {
            for (column in 0 until outWidth) {
                val sx = sourceX(column, row)
                val sy = sourceY(column, row)
                val sample = readSample(yBuffer, yBase, yPlane.rowStride, yPlane.pixelStride, sx, sy)
                if (sample < 0) return null
                output[outputOffset++] = sample.toByte()
            }
        }

        // NV21 chroma is VU-interleaved. Sample each output 2x2 block from
        // its corresponding source chroma location, respecting plane strides.
        for (row in 0 until outHeight step 2) {
            for (column in 0 until outWidth step 2) {
                val sx = sourceX(column, row)
                val sy = sourceY(column, row)
                val chromaX = sx / 2
                val chromaY = sy / 2
                val v = readSample(vBuffer, vBase, vPlane.rowStride, vPlane.pixelStride, chromaX, chromaY)
                val u = readSample(uBuffer, uBase, uPlane.rowStride, uPlane.pixelStride, chromaX, chromaY)
                if (v < 0 || u < 0) return null
                output[outputOffset++] = v.toByte()
                output[outputOffset++] = u.toByte()
            }
        }

        return PreviewInput(
            windowId = windowId,
            timestampNs = proxy.imageInfo.timestamp,
            frameWidth = frameWidth,
            frameHeight = frameHeight,
            width = outWidth,
            height = outHeight,
            nv21 = output
        )
    }

    private fun decodePreview(input: PreviewInput): Bitmap? {
        return try {
            val stream = ByteArrayOutputStream()
            val image = YuvImage(input.nv21, ImageFormat.NV21, input.width, input.height, null)
            if (!image.compressToJpeg(Rect(0, 0, input.width, input.height), 68, stream)) return null
            val bytes = stream.toByteArray()
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        } catch (_: Exception) {
            null
        }
    }

    private const val PREVIEW_INTERVAL_MS = 450L
    private const val PREVIEW_MAX_EDGE = 320
}
