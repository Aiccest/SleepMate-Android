package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

internal data class YuNetFace(
    val bounds: Rect,
    val confidence: Float
)

internal data class YuNetDetectionResult(
    val faces: List<YuNetFace>,
    val elapsedNanos: Long,
    val errorMessage: String? = null
)

/**
 * YuNet is an independent face locator for the recognition experiment page.
 * It is not used by ProtectionService and its landmarks are never eye-state evidence.
 */
internal object YuNetFaceDetector {
    private const val MODEL_NAME = "face_detection_yunet_2026may.onnx"
    private const val INPUT_SIZE = 640
    private const val SCORE_THRESHOLD = 0.70f
    private const val NMS_THRESHOLD = 0.30f

    private val environment: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    @Volatile private var cachedSession: OrtSession? = null
    private val sessionLock = Any()

    fun detect(context: Context, bitmap: Bitmap): YuNetDetectionResult {
        val started = System.nanoTime()
        return try {
            require(bitmap.width > 0 && bitmap.height > 0) { "图像尺寸无效" }
            val session = getSession(context.applicationContext)
            val scale = min(
                INPUT_SIZE.toFloat() / bitmap.width,
                INPUT_SIZE.toFloat() / bitmap.height
            )
            val resizedWidth = (bitmap.width * scale).roundToInt().coerceIn(1, INPUT_SIZE)
            val resizedHeight = (bitmap.height * scale).roundToInt().coerceIn(1, INPUT_SIZE)
            val offsetX = (INPUT_SIZE - resizedWidth) / 2
            val offsetY = (INPUT_SIZE - resizedHeight) / 2
            val resized = Bitmap.createScaledBitmap(bitmap, resizedWidth, resizedHeight, true)
            val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
            try {
                val resizedPixels = IntArray(resizedWidth * resizedHeight)
                resized.getPixels(resizedPixels, 0, resizedWidth, 0, 0, resizedWidth, resizedHeight)
                for (y in 0 until resizedHeight) {
                    System.arraycopy(
                        resizedPixels, y * resizedWidth,
                        pixels, (y + offsetY) * INPUT_SIZE + offsetX,
                        resizedWidth
                    )
                }
            } finally {
                if (resized !== bitmap) resized.recycle()
            }

            val input = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3 * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer()
            val planeSize = INPUT_SIZE * INPUT_SIZE
            for (index in pixels.indices) {
                val color = pixels[index]
                input.put(index, (color and 0xff).toFloat())
                input.put(planeSize + index, ((color ushr 8) and 0xff).toFloat())
                input.put(planeSize * 2 + index, ((color ushr 16) and 0xff).toFloat())
            }
            input.rewind()
            val inputName = session.inputNames.firstOrNull()
                ?: throw IllegalStateException("YuNet 模型没有输入节点")
            val tensor = OnnxTensor.createTensor(
                environment, input, longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
            )
            val candidates = try {
                session.run(mapOf(inputName to tensor)).use { outputs ->
                    decodeOutputs(
                        outputs, bitmap.width, bitmap.height, scale, offsetX.toFloat(), offsetY.toFloat()
                    )
                }
            } finally {
                tensor.close()
            }
            YuNetDetectionResult(
                suppressOverlaps(candidates).take(10),
                System.nanoTime() - started
            )
        } catch (error: Exception) {
            YuNetDetectionResult(
                emptyList(),
                System.nanoTime() - started,
                error.javaClass.simpleName + ": " + (error.message ?: "未知错误")
            )
        }
    }

    private fun getSession(context: Context): OrtSession {
        cachedSession?.let { return it }
        synchronized(sessionLock) {
            cachedSession?.let { return it }
            val modelFile = File(context.cacheDir, MODEL_NAME)
            if (!modelFile.isFile || modelFile.length() != 229738L) {
                context.assets.open(MODEL_NAME).use { input ->
                    modelFile.outputStream().use { output -> input.copyTo(output) }
                }
            }
            val options = OrtSession.SessionOptions()
            try {
                options.setIntraOpNumThreads(2)
                options.setInterOpNumThreads(1)
                return environment.createSession(modelFile.absolutePath, options).also {
                    cachedSession = it
                }
            } finally {
                options.close()
            }
        }
    }

    private fun decodeOutputs(
        outputs: OrtSession.Result,
        imageWidth: Int,
        imageHeight: Int,
        scale: Float,
        offsetX: Float,
        offsetY: Float
    ): List<YuNetFace> {
        val candidates = ArrayList<YuNetFace>()
        for (stride in intArrayOf(8, 16, 32)) {
            val cls = outputBuffer(outputs, "cls_$stride")
            val obj = outputBuffer(outputs, "obj_$stride")
            val box = outputBuffer(outputs, "bbox_$stride")
            val gridWidth = INPUT_SIZE / stride
            val gridHeight = INPUT_SIZE / stride
            val count = gridWidth * gridHeight
            require(cls.capacity() >= count && obj.capacity() >= count && box.capacity() >= count * 4) {
                "YuNet 输出张量尺寸不符合 stride=$stride"
            }
            for (index in 0 until count) {
                val classScore = cls.get(index).coerceIn(0f, 1f)
                val objectScore = obj.get(index).coerceIn(0f, 1f)
                val confidence = kotlin.math.sqrt(classScore * objectScore)
                if (!confidence.isFinite() || confidence < SCORE_THRESHOLD) continue
                val gridX = index % gridWidth
                val gridY = index / gridWidth
                val centerX = (box.get(index * 4) + gridX) * stride
                val centerY = (box.get(index * 4 + 1) + gridY) * stride
                val width = exp(box.get(index * 4 + 2).toDouble()).toFloat() * stride
                val height = exp(box.get(index * 4 + 3).toDouble()).toFloat() * stride
                if (!width.isFinite() || !height.isFinite() || width <= 0f || height <= 0f) continue
                val left = ((centerX - width / 2f - offsetX) / scale).roundToInt().coerceIn(0, imageWidth)
                val top = ((centerY - height / 2f - offsetY) / scale).roundToInt().coerceIn(0, imageHeight)
                val right = ((centerX + width / 2f - offsetX) / scale).roundToInt().coerceIn(0, imageWidth)
                val bottom = ((centerY + height / 2f - offsetY) / scale).roundToInt().coerceIn(0, imageHeight)
                if (right <= left || bottom <= top) continue
                if ((right - left).toFloat() / imageWidth < 0.05f) continue
                candidates += YuNetFace(Rect(left, top, right, bottom), confidence)
            }
        }
        return candidates
    }

    private fun outputBuffer(outputs: OrtSession.Result, name: String): FloatBuffer {
        val value = outputs.get(name).orElseThrow {
            IllegalStateException("YuNet 缺少输出节点：$name")
        } as? OnnxTensor ?: throw IllegalStateException("YuNet 输出节点类型错误：$name")
        return value.floatBuffer ?: throw IllegalStateException("YuNet 输出不是 float 张量：$name")
    }

    private fun suppressOverlaps(faces: List<YuNetFace>): List<YuNetFace> {
        val sorted = faces.sortedByDescending { it.confidence }
        val kept = ArrayList<YuNetFace>()
        for (candidate in sorted) {
            if (kept.none { intersectionOverUnion(it.bounds, candidate.bounds) > NMS_THRESHOLD }) {
                kept += candidate
            }
        }
        return kept
    }

    private fun intersectionOverUnion(a: Rect, b: Rect): Float {
        val left = max(a.left, b.left)
        val top = max(a.top, b.top)
        val right = min(a.right, b.right)
        val bottom = min(a.bottom, b.bottom)
        val intersection = max(0, right - left) * max(0, bottom - top)
        if (intersection == 0) return 0f
        val union = a.width() * a.height() + b.width() * b.height() - intersection
        return if (union <= 0) 0f else intersection.toFloat() / union
    }
}
