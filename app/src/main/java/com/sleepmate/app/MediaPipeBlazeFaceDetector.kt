package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

internal data class MediaPipeFaceKeypoint(val x: Float, val y: Float)

internal data class MediaPipeFaceBox(
    val score: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val keypoints: List<MediaPipeFaceKeypoint>
)


internal const val MIN_VISIBLE_FACE_AREA_RATIO = 0.45f

/** Fraction of the original face box that remains inside the image frame. */
internal fun faceVisibleAreaRatio(face: MediaPipeFaceBox, frameWidth: Int, frameHeight: Int): Float {
    val boxWidth = face.right - face.left
    val boxHeight = face.bottom - face.top
    if (!boxWidth.isFinite() || !boxHeight.isFinite() || boxWidth <= 0f || boxHeight <= 0f ||
        frameWidth <= 0 || frameHeight <= 0
    ) return 0f
    val visibleWidth = (min(frameWidth.toFloat(), face.right) - max(0f, face.left)).coerceAtLeast(0f)
    val visibleHeight = (min(frameHeight.toFloat(), face.bottom) - max(0f, face.top)).coerceAtLeast(0f)
    return ((visibleWidth * visibleHeight) / (boxWidth * boxHeight)).coerceIn(0f, 1f)
}

internal data class MediaPipeFaceDetectionResult(
    val faceCount: Int,
    val eligibleFaceCount: Int,
    val elapsedNanos: Long,
    val faces: List<MediaPipeFaceBox>,
    val errorMessage: String? = null
)

/**
 * Lightweight MediaPipe BlazeFace short-range detector.
 *
 * This uses the official 128x128 MediaPipe face detector model directly through
 * TensorFlow Lite. It returns a face box and six approximate facial keypoints;
 * it does not classify eye openness. It is used only by the recognition
 * experiment screen and is never called by ProtectionService.
 */
internal class MediaPipeBlazeFaceDetector(context: Context) : Closeable {
    private data class Anchor(val x: Float, val y: Float)

    private data class Candidate(
        val score: Float,
        val centerX: Float,
        val centerY: Float,
        val width: Float,
        val height: Float,
        val keypoints: FloatArray
    )

    private data class PreparedInput(
        val buffer: ByteBuffer,
        val scale: Float,
        val padX: Float,
        val padY: Float
    )

    companion object {
        private const val INPUT_SIZE = 128
        private const val ANCHOR_COUNT = 896
        private const val SCORE_THRESHOLD = 0.50f
        private const val NMS_IOU_THRESHOLD = 0.30f
        private const val MAX_FACES = 20
    }

    private val anchors = generateAnchors()
    private val interpreter: Interpreter
    private val regressorOutputIndex: Int
    private val scoreOutputIndex: Int
    private val lock = Any()

    init {
        val modelBytes = context.assets.open("blaze_face_short_range.tflite").use { it.readBytes() }
        val modelBuffer = ByteBuffer.allocateDirect(modelBytes.size).order(ByteOrder.nativeOrder())
        modelBuffer.put(modelBytes)
        modelBuffer.rewind()

        interpreter = Interpreter(
            modelBuffer,
            Interpreter.Options().setNumThreads(2).setUseXNNPACK(true)
        )

        val inputShape = interpreter.getInputTensor(0).shape()
        require(inputShape.contentEquals(intArrayOf(1, INPUT_SIZE, INPUT_SIZE, 3))) {
            "Unexpected MediaPipe input tensor shape: ${inputShape.contentToString()}"
        }

        var regressorIndex = -1
        var scoreIndex = -1
        for (index in 0 until interpreter.getOutputTensorCount()) {
            val shape = interpreter.getOutputTensor(index).shape()
            when {
                shape.contentEquals(intArrayOf(1, ANCHOR_COUNT, 16)) -> regressorIndex = index
                shape.contentEquals(intArrayOf(1, ANCHOR_COUNT, 1)) -> scoreIndex = index
            }
        }
        require(regressorIndex >= 0 && scoreIndex >= 0) {
            "Unexpected MediaPipe output tensor shapes: " +
                (0 until interpreter.getOutputTensorCount()).joinToString { interpreter.getOutputTensor(it).shape().contentToString() }
        }
        regressorOutputIndex = regressorIndex
        scoreOutputIndex = scoreIndex
    }

    fun detect(bitmap: Bitmap): MediaPipeFaceDetectionResult = synchronized(lock) {
        val started = System.nanoTime()
        try {
            require(!bitmap.isRecycled && bitmap.width > 0 && bitmap.height > 0) {
                "Invalid input bitmap"
            }

            val prepared = prepareInput(bitmap)
            val regressors = Array(1) { Array(ANCHOR_COUNT) { FloatArray(16) } }
            val scores = Array(1) { Array(ANCHOR_COUNT) { FloatArray(1) } }
            val outputs = HashMap<Int, Any>(2).apply {
                put(regressorOutputIndex, regressors)
                put(scoreOutputIndex, scores)
            }
            interpreter.runForMultipleInputsOutputs(arrayOf(prepared.buffer), outputs)

            val candidates = ArrayList<Candidate>()
            for (index in 0 until ANCHOR_COUNT) {
                val logit = scores[0][index][0].coerceIn(-100f, 100f)
                val score = (1.0 / (1.0 + exp(-logit.toDouble()))).toFloat()
                if (!score.isFinite() || score < SCORE_THRESHOLD) continue

                val raw = regressors[0][index]
                val anchor = anchors[index]
                val centerX = raw[0] / INPUT_SIZE + anchor.x
                val centerY = raw[1] / INPUT_SIZE + anchor.y
                val width = raw[2] / INPUT_SIZE
                val height = raw[3] / INPUT_SIZE
                if (!centerX.isFinite() || !centerY.isFinite() ||
                    !width.isFinite() || !height.isFinite() || width <= 0f || height <= 0f
                ) continue

                val points = FloatArray(12)
                for (point in 0 until 6) {
                    points[point * 2] = raw[4 + point * 2] / INPUT_SIZE + anchor.x
                    points[point * 2 + 1] = raw[5 + point * 2] / INPUT_SIZE + anchor.y
                }
                candidates += Candidate(score, centerX, centerY, width, height, points)
            }

            val selected = weightedNms(candidates)
            val faces = selected.mapNotNull { candidate ->
                val centerX = unletterbox(candidate.centerX, prepared.padX, prepared.scale)
                val centerY = unletterbox(candidate.centerY, prepared.padY, prepared.scale)
                val width = candidate.width * INPUT_SIZE / prepared.scale
                val height = candidate.height * INPUT_SIZE / prepared.scale
                // Preserve the original detector bounds, including portions outside the frame.
                // Eligibility is decided downstream using the 45% visible-area rule.
                val left = centerX - width / 2f
                val top = centerY - height / 2f
                val right = centerX + width / 2f
                val bottom = centerY + height / 2f
                if (right <= left || bottom <= top) return@mapNotNull null

                val keypoints = (0 until 6).map { point ->
                    MediaPipeFaceKeypoint(
                        unletterbox(candidate.keypoints[point * 2], prepared.padX, prepared.scale),
                        unletterbox(candidate.keypoints[point * 2 + 1], prepared.padY, prepared.scale)
                    )
                }
                MediaPipeFaceBox(candidate.score, left, top, right, bottom, keypoints)
            }.sortedByDescending { it.score }.take(MAX_FACES)

            MediaPipeFaceDetectionResult(
                faceCount = faces.size,
                eligibleFaceCount = faces.count {
                    (it.right - it.left) / bitmap.width.toFloat() >= 0.05f &&
                        faceVisibleAreaRatio(it, bitmap.width, bitmap.height) >= MIN_VISIBLE_FACE_AREA_RATIO
                },
                elapsedNanos = System.nanoTime() - started,
                faces = faces
            )
        } catch (error: Exception) {
            MediaPipeFaceDetectionResult(
                0, 0, System.nanoTime() - started, emptyList(),
                error.javaClass.simpleName + ": " + (error.message ?: "MediaPipe detection failed")
            )
        } catch (error: OutOfMemoryError) {
            MediaPipeFaceDetectionResult(
                0, 0, System.nanoTime() - started, emptyList(),
                "OutOfMemoryError: " + (error.message ?: "MediaPipe detection ran out of memory")
            )
        }
    }

    private fun prepareInput(source: Bitmap): PreparedInput {
        val scale = INPUT_SIZE.toFloat() / max(source.width, source.height).toFloat()
        val padX = (INPUT_SIZE - source.width * scale) / 2f
        val padY = (INPUT_SIZE - source.height * scale) / 2f
        val square = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
        try {
            val canvas = Canvas(square)
            canvas.drawColor(Color.BLACK)
            val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)
            canvas.drawBitmap(
                source,
                null,
                RectF(
                    padX,
                    padY,
                    padX + source.width * scale,
                    padY + source.height * scale
                ),
                paint
            )

            val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
            square.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
            val input = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3 * 4)
                .order(ByteOrder.nativeOrder())
            for (pixel in pixels) {
                input.putFloat((((pixel shr 16) and 0xff) - 127.5f) / 127.5f)
                input.putFloat((((pixel shr 8) and 0xff) - 127.5f) / 127.5f)
                input.putFloat(((pixel and 0xff) - 127.5f) / 127.5f)
            }
            input.rewind()
            return PreparedInput(input, scale, padX, padY)
        } finally {
            square.recycle()
        }
    }

    private fun unletterbox(value: Float, padding: Float, scale: Float): Float =
        (value * INPUT_SIZE - padding) / scale

    private fun weightedNms(input: List<Candidate>): List<Candidate> {
        val remaining = input.sortedByDescending { it.score }.toMutableList()
        val selected = ArrayList<Candidate>()
        while (remaining.isNotEmpty() && selected.size < MAX_FACES) {
            val top = remaining.first()
            val overlapping = remaining.filter { intersectionOverUnion(top, it) > NMS_IOU_THRESHOLD }
            val totalWeight = overlapping.sumOf { it.score.toDouble() }.toFloat().coerceAtLeast(1e-9f)
            var centerX = 0f
            var centerY = 0f
            var width = 0f
            var height = 0f
            val points = FloatArray(12)
            for (candidate in overlapping) {
                val weight = candidate.score / totalWeight
                centerX += candidate.centerX * weight
                centerY += candidate.centerY * weight
                width += candidate.width * weight
                height += candidate.height * weight
                for (i in points.indices) points[i] += candidate.keypoints[i] * weight
            }
            selected += Candidate(top.score, centerX, centerY, width, height, points)
            val overlappingSet = overlapping.toHashSet()
            remaining.removeAll(overlappingSet)
        }
        return selected
    }

    private fun intersectionOverUnion(a: Candidate, b: Candidate): Float {
        val left = max(a.centerX - a.width / 2f, b.centerX - b.width / 2f)
        val top = max(a.centerY - a.height / 2f, b.centerY - b.height / 2f)
        val right = min(a.centerX + a.width / 2f, b.centerX + b.width / 2f)
        val bottom = min(a.centerY + a.height / 2f, b.centerY + b.height / 2f)
        val intersection = max(0f, right - left) * max(0f, bottom - top)
        val union = a.width * a.height + b.width * b.height - intersection
        return if (union > 1e-9f) intersection / union else 0f
    }

    override fun close() = synchronized(lock) {
        interpreter.close()
    }

    private fun generateAnchors(): List<Anchor> {
        val result = ArrayList<Anchor>(ANCHOR_COUNT)
        val strides = intArrayOf(8, 16, 16, 16)
        var index = 0
        while (index < strides.size) {
            var last = index
            while (last < strides.size && strides[last] == strides[index]) last++
            val repeats = 2 * (last - index)
            val cells = INPUT_SIZE / strides[index]
            for (y in 0 until cells) {
                for (x in 0 until cells) {
                    repeat(repeats) {
                        result += Anchor((x + 0.5f) / cells, (y + 0.5f) / cells)
                    }
                }
            }
            index = last
        }
        check(result.size == ANCHOR_COUNT) { "MediaPipe anchor count mismatch: ${result.size}" }
        return result
    }
}
