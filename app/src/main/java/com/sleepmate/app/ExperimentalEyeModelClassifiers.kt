package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Independent contour crop and OpenVINO open-closed-eye-0001 inference. */
internal class OpenVinoEyeClassifier(context: Context) : Closeable {
    private val interpreter: Interpreter
    private val input = ByteBuffer.allocateDirect(32 * 32 * 3 * 4).order(ByteOrder.nativeOrder())
    private val inputIsNhwc: Boolean
    private val outputBuffer: ByteBuffer
    private val resized = Bitmap.createBitmap(32, 32, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(resized)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)
    @Volatile var lastError: String = "模型已加载，等待推理"
        private set

    init {
        val bytes = context.applicationContext.assets.open("open_closed_eye.tflite").use { it.readBytes() }
        val model = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply { put(bytes); rewind() }
        interpreter = Interpreter(model, Interpreter.Options().setNumThreads(2).setUseXNNPACK(true))
        val inputShape = interpreter.getInputTensor(0).shape()
        require(inputShape.contentEquals(intArrayOf(1, 32, 32, 3)) || inputShape.contentEquals(intArrayOf(1, 3, 32, 32))) {
            "OpenVINO 输入形状不匹配：" + inputShape.contentToString()
        }
        val inputTensor = interpreter.getInputTensor(0)
        val outputTensor = interpreter.getOutputTensor(0)
        require(inputTensor.dataType().toString() == "FLOAT32") {
            "OpenVINO 输入类型不是 FLOAT32：" + inputTensor.dataType()
        }
        inputIsNhwc = inputShape[1] == 32
        require(outputTensor.numElements() == 2) { "OpenVINO 输出元素数量不匹配" }
        require(outputTensor.dataType().toString() == "FLOAT32" && outputTensor.numBytes() == 8) {
            "OpenVINO 输出类型/字节数异常：" + outputTensor.dataType() + "/" + outputTensor.numBytes()
        }
        outputBuffer = ByteBuffer.allocateDirect(outputTensor.numBytes()).order(ByteOrder.nativeOrder())
        lastError = "模型已加载；输入=" + inputShape.contentToString() + "/" + inputTensor.dataType() +
            "；输出=" + outputTensor.shape().contentToString() + "/" + outputTensor.dataType() +
            "；输出字节=" + outputTensor.numBytes()
    }

    fun classify(bitmap: Bitmap, contour: List<FaceKeypoint>): PairedEyeObservation { return try {
        val crop = cropOpenVino(bitmap, contour) ?: return unknown(contour.size)
        try {
            canvas.drawColor(android.graphics.Color.BLACK)
            canvas.drawBitmap(crop, null, Rect(0, 0, 32, 32), paint)
            val pixels = IntArray(1024)
            resized.getPixels(pixels, 0, 32, 0, 0, 32, 32)
            input.clear()
            val bgr = FloatArray(1024 * 3)
            pixels.forEachIndexed { i, px ->
                val r=(px shr 16) and 255; val g=(px shr 8) and 255; val blue=px and 255
                bgr[i*3]=(blue-127f)/255f; bgr[i*3+1]=(g-127f)/255f; bgr[i*3+2]=(r-127f)/255f
            }
            input.clear()
            if (inputIsNhwc) bgr.forEach { input.putFloat(it) }
            else for (channel in 0..2) for (pixel in 0 until 1024) input.putFloat(bgr[pixel*3+channel])
            input.rewind()
            outputBuffer.clear()
            interpreter.run(input, outputBuffer)
            outputBuffer.rewind()
            val values = FloatArray(2) { outputBuffer.float }
            val sum = values[0] + values[1]
            if (!sum.isFinite() || sum <= 0f) unknown(contour.size) else {
                val open = (values[0] / sum).coerceIn(0f, 1f)
                PairedEyeObservation(if (open >= .5f) PairedEyeState.OPEN else PairedEyeState.CLOSED,
                    open, true, contour.size)
            }
        } finally { crop.recycle() }
    } catch (_: Exception) { unknown(contour.size) } }

    /** Uses the shared ML Kit contour crop without generating a second crop. */
    fun classifyCrop(crop: Bitmap, contourPointCount: Int): PairedEyeObservation {
        if (crop.isRecycled || crop.width < 4 || crop.height < 3) {
            lastError = "共享眼部裁剪图无效"
            return unknown(contourPointCount)
        }
        return try {
            canvas.drawColor(android.graphics.Color.BLACK)
            canvas.drawBitmap(crop, null, Rect(0, 0, 32, 32), paint)
            val pixels = IntArray(1024)
            resized.getPixels(pixels, 0, 32, 0, 0, 32, 32)
            input.clear()
            val values = FloatArray(1024 * 3)
            pixels.forEachIndexed { i, px ->
                val r=(px shr 16) and 255; val g=(px shr 8) and 255; val b=px and 255
                values[i*3]=(b-127f)/255f; values[i*3+1]=(g-127f)/255f; values[i*3+2]=(r-127f)/255f
            }
            if (inputIsNhwc) values.forEach { input.putFloat(it) }
            else for (channel in 0..2) for (pixel in 0 until 1024) input.putFloat(values[pixel*3+channel])
            input.rewind(); outputBuffer.clear()
            interpreter.run(input, outputBuffer)
            outputBuffer.rewind()
            val raw = FloatArray(2) { outputBuffer.float }
            val sum = raw[0] + raw[1]
            if (!sum.isFinite() || sum <= 0f) {
                lastError = "模型输出无效；raw[0]=" + raw[0] + "；raw[1]=" + raw[1] +
                    "；输出张量=" + interpreter.getOutputTensor(0).shape().contentToString()
                unknown(contourPointCount)
            } else {
                val open = (raw[0] / sum).coerceIn(0f, 1f)
                val closed = (raw[1] / sum).coerceIn(0f, 1f)

                // Diagnostic-only comparison: preserve the crop aspect ratio and pad with black.
                // The production result above remains the original stretch-to-square inference.
                val scale = minOf(32f / crop.width, 32f / crop.height)
                val drawWidth = (crop.width * scale).toInt().coerceAtLeast(1)
                val drawHeight = (crop.height * scale).toInt().coerceAtLeast(1)
                canvas.drawColor(android.graphics.Color.BLACK)
                canvas.drawBitmap(crop, null, Rect(
                    (32 - drawWidth) / 2, (32 - drawHeight) / 2,
                    (32 - drawWidth) / 2 + drawWidth, (32 - drawHeight) / 2 + drawHeight
                ), paint)
                val letterboxRaw = runCatching {
                    val letterboxPixels = IntArray(1024)
                    resized.getPixels(letterboxPixels, 0, 32, 0, 0, 32, 32)
                    input.clear()
                    val letterboxValues = FloatArray(1024 * 3)
                    letterboxPixels.forEachIndexed { i, px ->
                        val r=(px shr 16) and 255; val g=(px shr 8) and 255; val b=px and 255
                        letterboxValues[i*3]=(b-127f)/255f
                        letterboxValues[i*3+1]=(g-127f)/255f
                        letterboxValues[i*3+2]=(r-127f)/255f
                    }
                    if (inputIsNhwc) letterboxValues.forEach { input.putFloat(it) }
                    else for (channel in 0..2) for (pixel in 0 until 1024) input.putFloat(letterboxValues[pixel*3+channel])
                    input.rewind(); outputBuffer.clear()
                    interpreter.run(input, outputBuffer)
                    outputBuffer.rewind()
                    FloatArray(2) { outputBuffer.float }
                }.getOrElse { floatArrayOf(Float.NaN, Float.NaN) }
                val letterboxSum = letterboxRaw[0] + letterboxRaw[1]
                val letterboxOpen = if (letterboxSum.isFinite() && letterboxSum > 0f)
                    letterboxRaw[0] / letterboxSum else Float.NaN

                lastError = "推理成功；原始拉伸 raw[0]=" + raw[0] + "（OPEN候选）; raw[1]=" + raw[1] +
                    "（CLOSED候选）；归一化 OPEN=" + String.format(java.util.Locale.US, "%.4f", open) +
                    "；CLOSED=" + String.format(java.util.Locale.US, "%.4f", closed) +
                    "；等比例补边对照 OPEN=" + String.format(java.util.Locale.US, "%.4f", letterboxOpen) +
                    "（raw[0]=" + letterboxRaw[0] + "；raw[1]=" + letterboxRaw[1] + "）" +
                    "；原始裁剪=" + crop.width + "x" + crop.height +
                    "；补边输入内容=" + drawWidth + "x" + drawHeight + "/32x32"
                PairedEyeObservation(if (open >= .5f) PairedEyeState.OPEN else PairedEyeState.CLOSED, open, true, contourPointCount)
            }
        } catch (error: Exception) {
            lastError = "推理异常 " + error.javaClass.simpleName + ": " + (error.message ?: "未知错误")
            unknown(contourPointCount)
        }
    }

    /** Own bbox/margin crop; deliberately does not call OCEC-S crop helpers. */
    private fun cropOpenVino(source: Bitmap, points: List<FaceKeypoint>): Bitmap? {
        if (points.size < 6 || points.any { !it.x.isFinite() || !it.y.isFinite() }) return null
        val minX = points.minOf { it.x }; val maxX = points.maxOf { it.x }
        val minY = points.minOf { it.y }; val maxY = points.maxOf { it.y }
        val w = (maxX - minX).coerceAtLeast(1f); val h = (maxY - minY).coerceAtLeast(1f)
        val left = (minX - w * .40f).toInt().coerceAtLeast(0)
        val top = (minY - h * .60f).toInt().coerceAtLeast(0)
        val right = (maxX + w * .40f).toInt().coerceAtMost(source.width)
        val bottom = (maxY + h * .60f).toInt().coerceAtMost(source.height)
        if (right-left < 4 || bottom-top < 3 || right-left > source.width/2 || bottom-top > source.height/3) return null
        return Bitmap.createBitmap(source, left, top, right-left, bottom-top)
    }

    private fun unknown(count: Int) = PairedEyeObservation(PairedEyeState.UNKNOWN, null, false, count)
    override fun close() { interpreter.close(); resized.recycle() }
}

/** Independent contour crop and DrowsyGuard eye_state_cnn inference. */
internal class DrowsyGuardEyeClassifier(context: Context) : Closeable {
    private val interpreter: Interpreter
    private val input = ByteBuffer.allocateDirect(64 * 64 * 4).order(ByteOrder.nativeOrder())
    private val output = Array(1) { FloatArray(1) }
    private val resized = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(resized)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)
    @Volatile var lastError: String = "模型已加载，等待推理"
        private set

    init {
        val bytes = context.applicationContext.assets.open("drowsyguard_eye_state.tflite").use { it.readBytes() }
        val model = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply { put(bytes); rewind() }
        interpreter = Interpreter(model, Interpreter.Options().setNumThreads(2).setUseXNNPACK(true))
        require(interpreter.getInputTensor(0).shape().contentEquals(intArrayOf(1, 64, 64, 1))) {
            "DrowsyGuard 输入形状不匹配：" + interpreter.getInputTensor(0).shape().contentToString()
        }
        require(interpreter.getOutputTensor(0).shape().contentEquals(intArrayOf(1, 1))) {
            "DrowsyGuard 输出形状不匹配：" + interpreter.getOutputTensor(0).shape().contentToString()
        }
        lastError = "模型已加载；输入=" + interpreter.getInputTensor(0).shape().contentToString() + "；输出=" + interpreter.getOutputTensor(0).shape().contentToString()
    }

    fun classify(bitmap: Bitmap, contour: List<FaceKeypoint>): PairedEyeObservation { return try {
        val crop = cropDrowsyGuard(bitmap, contour) ?: return unknown(contour.size)
        try {
            canvas.drawColor(android.graphics.Color.BLACK)
            canvas.drawBitmap(crop, null, Rect(0, 0, 64, 64), paint)
            val pixels = IntArray(4096)
            resized.getPixels(pixels, 0, 64, 0, 0, 64, 64)
            input.clear()
            pixels.forEach { px ->
                val r = (px shr 16) and 255; val g = (px shr 8) and 255; val b = px and 255
                input.putFloat((r * .299f + g * .587f + b * .114f) / 255f)
            }
            input.rewind()
            output[0][0] = Float.NaN
            interpreter.run(input, output)
            val p = output[0][0]
            if (!p.isFinite() || p !in 0f..1f) unknown(contour.size) else
                PairedEyeObservation(if (p >= .5f) PairedEyeState.OPEN else PairedEyeState.CLOSED, p, true, contour.size)
        } finally { crop.recycle() }
    } catch (_: Exception) { unknown(contour.size) } }

    /** Uses the shared ML Kit contour crop without generating a second crop. */
    fun classifyCrop(crop: Bitmap, contourPointCount: Int): PairedEyeObservation {
        if (crop.isRecycled || crop.width < 4 || crop.height < 3) {
            lastError = "共享眼部裁剪图无效"
            return unknown(contourPointCount)
        }
        return try {
            canvas.drawColor(android.graphics.Color.BLACK)
            canvas.drawBitmap(crop, null, Rect(0, 0, 64, 64), paint)
            val pixels = IntArray(4096)
            resized.getPixels(pixels, 0, 64, 0, 0, 64, 64)
            input.clear()
            pixels.forEach { px ->
                val r=(px shr 16) and 255; val g=(px shr 8) and 255; val b=px and 255
                input.putFloat((r*.299f + g*.587f + b*.114f)/255f)
            }
            input.rewind(); output[0][0] = Float.NaN
            interpreter.run(input, output)
            val p=output[0][0]
            if (!p.isFinite() || p !in 0f..1f) {
                lastError = "模型输出概率无效：" + p
                unknown(contourPointCount)
            } else {
                // Diagnostic-only aspect-preserving comparison. Keep the original stretched
                // inference as the displayed classifier result until model preprocessing is verified.
                val scale = minOf(64f / crop.width, 64f / crop.height)
                val drawWidth = (crop.width * scale).toInt().coerceAtLeast(1)
                val drawHeight = (crop.height * scale).toInt().coerceAtLeast(1)
                canvas.drawColor(android.graphics.Color.BLACK)
                canvas.drawBitmap(crop, null, Rect(
                    (64 - drawWidth) / 2, (64 - drawHeight) / 2,
                    (64 - drawWidth) / 2 + drawWidth, (64 - drawHeight) / 2 + drawHeight
                ), paint)
                val letterboxOutput = runCatching {
                    val letterboxPixels = IntArray(4096)
                    resized.getPixels(letterboxPixels, 0, 64, 0, 0, 64, 64)
                    input.clear()
                    letterboxPixels.forEach { px ->
                        val r=(px shr 16) and 255; val g=(px shr 8) and 255; val b=px and 255
                        input.putFloat((r*.299f + g*.587f + b*.114f)/255f)
                    }
                    input.rewind(); output[0][0] = Float.NaN
                    interpreter.run(input, output)
                    output[0][0]
                }.getOrElse { Float.NaN }
                lastError = "推理成功；原始拉伸输出=" + p +
                    "；等比例补边原始输出=" + letterboxOutput +
                    "（尚未确认输出标签语义）" +
                    "；原始裁剪=" + crop.width + "x" + crop.height +
                    "；补边输入内容=" + drawWidth + "x" + drawHeight + "/64x64"
                PairedEyeObservation(if (p >= .5f) PairedEyeState.OPEN else PairedEyeState.CLOSED, p, true, contourPointCount)
            }
        } catch (error: Exception) {
            lastError = "推理异常 " + error.javaClass.simpleName + ": " + (error.message ?: "未知错误")
            unknown(contourPointCount)
        }
    }

    /** Separate, wider crop geometry for this model; no OCEC-S shared crop. */
    private fun cropDrowsyGuard(source: Bitmap, points: List<FaceKeypoint>): Bitmap? {
        if (points.size < 6 || points.any { !it.x.isFinite() || !it.y.isFinite() }) return null
        val minX=points.minOf { it.x }; val maxX=points.maxOf { it.x }
        val minY=points.minOf { it.y }; val maxY=points.maxOf { it.y }
        val w=(maxX-minX).coerceAtLeast(1f); val h=(maxY-minY).coerceAtLeast(1f)
        val left=(minX-w*.55f).toInt().coerceAtLeast(0)
        val top=(minY-h*.85f).toInt().coerceAtLeast(0)
        val right=(maxX+w*.55f).toInt().coerceAtMost(source.width)
        val bottom=(maxY+h*.85f).toInt().coerceAtMost(source.height)
        if (right-left<4 || bottom-top<3 || right-left>source.width*.6f || bottom-top>source.height*.45f) return null
        return Bitmap.createBitmap(source,left,top,right-left,bottom-top)
    }

    private fun unknown(count: Int) = PairedEyeObservation(PairedEyeState.UNKNOWN, null, false, count)
    override fun close() { interpreter.close(); resized.recycle() }
}
