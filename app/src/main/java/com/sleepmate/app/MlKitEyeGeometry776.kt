package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.Rect
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.sin

/**
 * Build 776 contour geometry, detached from its historical OCEC-S classifier.
 * The bilateral region is a shared pose reference; each eye crop keeps its own
 * contour-derived PCA axis and is never forced to use the bilateral angle.
 */
internal data class MlKitOrientedRegion(
    val centerX: Float,
    val centerY: Float,
    val width: Float,
    val height: Float,
    val angleDegrees: Float,
    val corners: List<PointF>
)

internal data class MlKitEyeCrop(
    val bitmap: Bitmap,
    val bounds: Rect,
    val angleDegrees: Float
)

internal fun bilateralContourEyeRegion776(
    leftContour: List<MlKitFacePoint>,
    rightContour: List<MlKitFacePoint>,
    frameWidth: Int,
    frameHeight: Int,
    eulerZDegrees: Float
): MlKitOrientedRegion? {
    val points = leftContour + rightContour
    if (frameWidth <= 0 || frameHeight <= 0 || leftContour.size < 6 ||
        rightContour.size < 6 || points.any { !it.x.isFinite() || !it.y.isFinite() }
    ) return null

    val cx = points.map { it.x }.average().toFloat()
    val cy = points.map { it.y }.average().toFloat()
    var xx = 0.0
    var yy = 0.0
    var xy = 0.0
    points.forEach {
        val dx = (it.x - cx).toDouble()
        val dy = (it.y - cy).toDouble()
        xx += dx * dx
        yy += dy * dy
        xy += dx * dy
    }
    val contourAngle = (0.5 * atan2(2.0 * xy, xx - yy)).toFloat()
    val contourDegrees = Math.toDegrees(contourAngle.toDouble()).toFloat()
    val poseRoll = -eulerZDegrees
    val delta = if (poseRoll.isFinite()) {
        kotlin.math.abs((contourDegrees - poseRoll + 540f) % 360f - 180f)
    } else Float.POSITIVE_INFINITY
    val angle = if (delta <= 30f) Math.toRadians(poseRoll.toDouble()).toFloat() else contourAngle
    val ux = cos(angle)
    val uy = sin(angle)
    val vx = -uy
    val vy = ux
    val projected = points.map {
        val dx = it.x - cx
        val dy = it.y - cy
        (dx * ux + dy * uy) to (dx * vx + dy * vy)
    }
    val width = (projected.maxOf { it.first } - projected.minOf { it.first }).coerceAtLeast(1f) * 1.25f
    val height = (projected.maxOf { it.second } - projected.minOf { it.second }).coerceAtLeast(1f) * 1.65f
    val corners = mlKitOrientedCorners(cx, cy, width, height, ux, uy, vx, vy)
    if (corners.any { it.x < 0f || it.y < 0f || it.x > frameWidth || it.y > frameHeight }) return null
    return MlKitOrientedRegion(cx, cy, width, height,
        Math.toDegrees(angle.toDouble()).toFloat(), corners)
}

/** Exact Build 776 single-eye contour-PCA crop geometry, without invoking OCEC-S. */
internal fun createMlKitEyeContourCrop776(
    source: Bitmap,
    contour: List<MlKitFacePoint>,
    eulerXDegrees: Float,
    eulerYDegrees: Float,
    eulerZDegrees: Float
): MlKitEyeCrop? {
    if (source.isRecycled || contour.size < 6 ||
        contour.any { !it.x.isFinite() || !it.y.isFinite() }
    ) return null
    val cx = contour.map { it.x }.average().toFloat()
    val cy = contour.map { it.y }.average().toFloat()
    var xx = 0.0
    var yy = 0.0
    var xy = 0.0
    contour.forEach {
        val dx = (it.x - cx).toDouble()
        val dy = (it.y - cy).toDouble()
        xx += dx * dx
        yy += dy * dy
        xy += dx * dy
    }
    val contourAngle = (0.5 * atan2(2.0 * xy, xx - yy)).toFloat()
    val contourDegrees = Math.toDegrees(contourAngle.toDouble()).toFloat()
    fun angleDelta(a: Float, b: Float): Float {
        val d = (a - b + 540f) % 360f - 180f
        return kotlin.math.abs(d)
    }
    val poseRoll = -eulerZDegrees
    val selectedAngle = if (poseRoll.isFinite() && angleDelta(contourDegrees, poseRoll) <= 30f) {
        Math.toRadians(poseRoll.toDouble()).toFloat()
    } else contourAngle
    val ux = cos(selectedAngle)
    val uy = sin(selectedAngle)
    val vx = -uy
    val vy = ux
    val projected = contour.map {
        val dx = it.x - cx
        val dy = it.y - cy
        (dx * ux + dy * uy) to (dx * vx + dy * vy)
    }
    val minU = projected.minOf { it.first }
    val maxU = projected.maxOf { it.first }
    val minV = projected.minOf { it.second }
    val maxV = projected.maxOf { it.second }
    val yaw = kotlin.math.abs(eulerYDegrees).coerceIn(0f, 65f)
    val pitch = kotlin.math.abs(eulerXDegrees).coerceIn(0f, 65f)
    val yawExpansion = (1f / cos(Math.toRadians(yaw.toDouble())).toFloat()).coerceIn(1f, 2.37f)
    val pitchExpansion = (1f / cos(Math.toRadians(pitch.toDouble())).toFloat()).coerceIn(1f, 2.37f)
    val cropWidth = (maxU - minU).coerceAtLeast(1f) * 1.35f * (1f + (yawExpansion - 1f) * 0.65f)
    val cropHeight = (maxV - minV).coerceAtLeast(1f) * 1.75f * (1f + (pitchExpansion - 1f) * 0.65f)
    if (cropWidth < 6f || cropHeight < 4f ||
        cropWidth > source.width * 0.45f || cropHeight > source.height * 0.35f
    ) return null
    val halfW = cropWidth / 2f
    val halfH = cropHeight / 2f
    fun point(u: Float, v: Float) = PointF(cx + ux * u + vx * v, cy + uy * u + vy * v)
    val corners = listOf(
        point(-halfW, -halfH), point(halfW, -halfH),
        point(halfW, halfH), point(-halfW, halfH)
    )
    if (corners.any { it.x < 0f || it.y < 0f || it.x > source.width || it.y > source.height }) return null
    val region = MlKitOrientedRegion(cx, cy, cropWidth, cropHeight,
        Math.toDegrees(selectedAngle.toDouble()).toFloat(), corners)
    val crop = cropMlKitOrientedRegion776(source, region) ?: return null
    val bounds = Rect(
        corners.minOf { it.x }.toInt().coerceAtLeast(0),
        corners.minOf { it.y }.toInt().coerceAtLeast(0),
        corners.maxOf { it.x }.toInt().coerceAtMost(source.width),
        corners.maxOf { it.y }.toInt().coerceAtMost(source.height)
    )
    return MlKitEyeCrop(crop, bounds, region.angleDegrees)
}

private fun mlKitOrientedCorners(
    cx: Float, cy: Float, width: Float, height: Float,
    ux: Float, uy: Float, vx: Float, vy: Float
): List<PointF> {
    val hw = width / 2f
    val hh = height / 2f
    fun point(u: Float, v: Float) = PointF(cx + ux * u + vx * v, cy + uy * u + vy * v)
    return listOf(point(-hw, -hh), point(hw, -hh), point(hw, hh), point(-hw, hh))
}

private fun cropMlKitOrientedRegion776(source: Bitmap, region: MlKitOrientedRegion): Bitmap? {
    if (source.isRecycled || region.width <= 0f || region.height <= 0f) return null
    val width = ceil(region.width).toInt().coerceAtLeast(1)
    val height = ceil(region.height).toInt().coerceAtLeast(1)
    if (width > source.width * 2 || height > source.height * 2) return null
    return try {
        Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also { output ->
            val canvas = Canvas(output)
            canvas.drawColor(android.graphics.Color.BLACK)
            canvas.translate(width / 2f, height / 2f)
            canvas.rotate(-region.angleDegrees)
            canvas.drawBitmap(source, -region.centerX, -region.centerY,
                Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG))
        }
    } catch (_: Exception) {
        null
    } catch (_: OutOfMemoryError) {
        null
    }
}
