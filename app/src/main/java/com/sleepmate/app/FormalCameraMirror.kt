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
import kotlinx.coroutines.flow.update
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.nio.ByteBuffer
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ThreadFactory
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.min

internal data class PreviewYuvPlane(
    val buffer: ByteBuffer,
    val rowStride: Int,
    val pixelStride: Int
)

internal data class Nv21PreviewBuffer(
    val width: Int,
    val height: Int,
    val bytes: ByteArray
)

/**
 * Pure YUV_420_888 sampler. Kept independent of ImageProxy so rotation and
 * row/pixel-stride handling can be verified with ordinary JVM tests.
 */
internal fun downsampleYuv420ToNv21(
    sourceWidth: Int,
    sourceHeight: Int,
    rotationDegrees: Int,
    yPlane: PreviewYuvPlane,
    uPlane: PreviewYuvPlane,
    vPlane: PreviewYuvPlane,
    maxEdge: Int = 320
): Nv21PreviewBuffer? {
    if (sourceWidth < 2 || sourceHeight < 2 || maxEdge < 2) return null
    if (yPlane.rowStride <= 0 || yPlane.pixelStride <= 0 ||
        uPlane.rowStride <= 0 || uPlane.pixelStride <= 0 ||
        vPlane.rowStride <= 0 || vPlane.pixelStride <= 0
    ) return null

    val rotation = normalizeCameraRotationDegrees(rotationDegrees)
    if (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270) return null
    val frameWidth = if (rotation == 90 || rotation == 270) sourceHeight else sourceWidth
    val frameHeight = if (rotation == 90 || rotation == 270) sourceWidth else sourceHeight
    val scale = min(1.0, maxEdge.toDouble() / maxOf(frameWidth, frameHeight))
    val outWidth = ((frameWidth * scale).toInt().coerceAtLeast(2) / 2) * 2
    val outHeight = ((frameHeight * scale).toInt().coerceAtLeast(2) / 2) * 2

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

    fun readSample(planeBuffer: ByteBuffer, base: Int, rowStride: Int, pixelStride: Int, x: Int, y: Int): Int {
        val offset = base.toLong() + y.toLong() * rowStride + x.toLong() * pixelStride
        if (offset < base.toLong() || offset >= planeBuffer.limit().toLong()) return -1
        return planeBuffer.get(offset.toInt()).toInt() and 0xff
    }

    var outputOffset = 0
    for (row in 0 until outHeight) {
        for (column in 0 until outWidth) {
            val sx = sourceX(column, row)
            val sy = sourceY(column, row)
            val sample = readSample(
                yBuffer, yBase, yPlane.rowStride, yPlane.pixelStride, sx, sy
            )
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
            val v = readSample(
                vBuffer, vBase, vPlane.rowStride, vPlane.pixelStride, chromaX, chromaY
            )
            val u = readSample(
                uBuffer, uBase, uPlane.rowStride, uPlane.pixelStride, chromaX, chromaY
            )
            if (v < 0 || u < 0) return null
            output[outputOffset++] = v.toByte()
            output[outputOffset++] = u.toByte()
        }
    }

    return Nv21PreviewBuffer(outWidth, outHeight, output)
}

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
        val cameraRotationDegrees: Int,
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
        val exposureDiagnostic: String = "等待正式曝光反馈",
        val bitmap: Bitmap? = null,
        val bitmapTimestampNs: Long = -1L,
        val result: FrameResult? = null,
        val displayResult: FrameResult? = null
    )

    private data class PreviewInput(
        val windowId: Long,
        val timestampNs: Long,
        val width: Int,
        val height: Int,
        val nv21: ByteArray
    )

    private val mutableSnapshot = MutableStateFlow(Snapshot())
    val snapshot: StateFlow<Snapshot> = mutableSnapshot.asStateFlow()

    private val subscribers = AtomicInteger(0)
    private val subscriberLock = Any()
    val hasSubscribers: Boolean get() = subscribers.get() > 0
    private val lastCopyAtMs = AtomicLong(0L)
    private val pendingInput = AtomicReference<PreviewInput?>(null)
    private val conversionScheduled = AtomicBoolean(false)
    private val conversionExecutor = ThreadPoolExecutor(
        0,
        1,
        2L,
        TimeUnit.SECONDS,
        LinkedBlockingQueue(),
        ThreadFactory { runnable ->
            Thread(runnable, "SleepMate-Preview-Mirror").apply { isDaemon = true }
        }
    )

    private inline fun safely(block: () -> Unit) {
        try {
            block()
        } catch (_: OutOfMemoryError) {
            // A failed optional mirror allocation must not strand formal frame cleanup.
        } catch (_: Exception) {
            // The mirror is optional; its failures must never escape into formal monitoring.
        }
    }

    fun subscribe(): Closeable {
        val closed = AtomicBoolean(false)
        val subscription = Closeable {
            safely {
                synchronized(subscriberLock) {
                    if (closed.compareAndSet(false, true) && subscribers.decrementAndGet() == 0) {
                        pendingInput.set(null)
                        mutableSnapshot.update { current ->
                            current.copy(
                                bitmap = null,
                                bitmapTimestampNs = -1L,
                                result = null,
                                displayResult = null,
                                status = if (current.active) "正式摄像头运行中；等待实验页订阅" else "等待正式摄像头窗口"
                            )
                        }
                    }
                }
            }
        }
        synchronized(subscriberLock) {
            subscribers.incrementAndGet()
        }
        return subscription
    }

    fun beginWindow(windowId: Long) = safely {
        mutableSnapshot.value = Snapshot(
            active = true,
            windowId = windowId,
            status = "正式摄像头窗口已启动；等待首帧",
            exposureDiagnostic = "曝光反馈初始化中"
        )
        lastCopyAtMs.set(0L)
        pendingInput.set(null)
    }

    private fun clearPendingInput(windowId: Long) {
        while (true) {
            val pending = pendingInput.get() ?: return
            if (pending.windowId != windowId) return
            if (pendingInput.compareAndSet(pending, null)) return
        }
    }

    fun clearFrame(windowId: Long, reason: String) = safely {
        clearPendingInput(windowId)
        mutableSnapshot.update { current ->
            if (!current.active || current.windowId != windowId) current
            else {
                lastCopyAtMs.set(0L)
                current.copy(
                    status = reason,
                    bitmap = null,
                    bitmapTimestampNs = -1L,
                    result = null,
                    displayResult = null
                )
            }
        }
    }

    fun endWindow(windowId: Long, reason: String = "正式摄像头窗口已结束") = safely {
        clearPendingInput(windowId)
        mutableSnapshot.update { current ->
            if (current.windowId != windowId) current
            else Snapshot(
                active = false,
                windowId = windowId,
                status = reason,
                exposureDiagnostic = current.exposureDiagnostic
            )
        }
    }

    fun publishExposure(windowId: Long, message: String) = safely {
        if (subscribers.get() <= 0) return@safely
        mutableSnapshot.update { current ->
            if (subscribers.get() <= 0 || !current.active || current.windowId != windowId) current
            else current.copy(exposureDiagnostic = message)
        }
    }

    fun publishExposureSummary(windowId: Long, message: String) = safely {
        if (subscribers.get() <= 0) return@safely
        mutableSnapshot.update { current ->
            if (subscribers.get() <= 0 || current.windowId != windowId) current
            else current.copy(exposureDiagnostic = message)
        }
    }

    fun stopAll(reason: String = "正式摄像头服务已停止") = safely {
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
        val current = mutableSnapshot.value
        if (!current.active || current.windowId != windowId) return
        val now = android.os.SystemClock.elapsedRealtime()
        val previous = lastCopyAtMs.get()
        if (now - previous < PREVIEW_INTERVAL_MS || !lastCopyAtMs.compareAndSet(previous, now)) return
        try {
            val input = copyPreviewInput(windowId, proxy) ?: return
            mutableSnapshot.update { current ->
                if (!current.active || current.windowId != windowId || subscribers.get() <= 0) current
                else current.copy(
                    status = "正式识别帧已接收",
                    bitmap = null,
                    bitmapTimestampNs = input.timestampNs,
                    displayResult = current.result?.takeIf { it.timestampNs == input.timestampNs }
                )
            }
            val updated = mutableSnapshot.value
            if (!updated.active || updated.windowId != windowId ||
                updated.bitmapTimestampNs != input.timestampNs || subscribers.get() <= 0
            ) return
            pendingInput.set(input)
            val latest = mutableSnapshot.value
            if (!latest.active || latest.windowId != windowId ||
                latest.bitmapTimestampNs != input.timestampNs || subscribers.get() <= 0
            ) {
                pendingInput.compareAndSet(input, null)
                return
            }
            scheduleConversion()
        } catch (_: OutOfMemoryError) {
            // Keep an optional preview allocation failure from escaping after ML Kit submission.
        } catch (_: Exception) {
            // Preview is an optional side channel. Never fail or close the formal frame here.
        }
    }

    fun publishResult(windowId: Long, result: FrameResult) = safely {
        if (subscribers.get() <= 0) return@safely
        mutableSnapshot.update { current ->
            if (subscribers.get() <= 0 || !current.active || current.windowId != windowId) current
            else {
                val sameFrame = current.bitmapTimestampNs == result.timestampNs
                current.copy(
                    status = if (sameFrame) "正式 ML Kit 同帧结果已更新" else current.status,
                    result = result,
                    displayResult = if (sameFrame) result else current.displayResult
                )
            }
        }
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
                        mutableSnapshot.update { current ->
                            if (subscribers.get() > 0 &&
                                current.active &&
                                current.windowId == input.windowId &&
                                current.bitmapTimestampNs == input.timestampNs
                            ) current.copy(bitmap = bitmap) else current
                        }
                    }
                } catch (_: OutOfMemoryError) {
                    pendingInput.set(null)
                } finally {
                    conversionScheduled.set(false)
                    if (pendingInput.get() != null && subscribers.get() > 0) scheduleConversion()
                }
            }
        } catch (_: OutOfMemoryError) {
            conversionScheduled.set(false)
            pendingInput.set(null)
        } catch (_: Exception) {
            conversionScheduled.set(false)
            pendingInput.set(null)
        }
    }

    private fun copyPreviewInput(windowId: Long, proxy: ImageProxy): PreviewInput? {
        if (proxy.format != ImageFormat.YUV_420_888 || proxy.planes.size < 3) return null
        val preview = downsampleYuv420ToNv21(
            sourceWidth = proxy.width,
            sourceHeight = proxy.height,
            rotationDegrees = proxy.imageInfo.rotationDegrees,
            yPlane = PreviewYuvPlane(
                proxy.planes[0].buffer,
                proxy.planes[0].rowStride,
                proxy.planes[0].pixelStride
            ),
            uPlane = PreviewYuvPlane(
                proxy.planes[1].buffer,
                proxy.planes[1].rowStride,
                proxy.planes[1].pixelStride
            ),
            vPlane = PreviewYuvPlane(
                proxy.planes[2].buffer,
                proxy.planes[2].rowStride,
                proxy.planes[2].pixelStride
            ),
            maxEdge = PREVIEW_MAX_EDGE
        ) ?: return null

        return PreviewInput(
            windowId = windowId,
            timestampNs = proxy.imageInfo.timestamp,
            width = preview.width,
            height = preview.height,
            nv21 = preview.bytes
        )
    }

    private fun decodePreview(input: PreviewInput): Bitmap? {
        return try {
            val stream = ByteArrayOutputStream()
            val image = YuvImage(input.nv21, ImageFormat.NV21, input.width, input.height, null)
            if (!image.compressToJpeg(Rect(0, 0, input.width, input.height), 68, stream)) return null
            val bytes = stream.toByteArray()
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        } catch (_: OutOfMemoryError) {
            null
        } catch (_: Exception) {
            null
        }
    }

    private const val PREVIEW_INTERVAL_MS = 450L
    private const val PREVIEW_MAX_EDGE = 320
}
