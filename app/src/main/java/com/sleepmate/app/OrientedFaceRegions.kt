package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.PointF
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/** A face/eye-aligned rectangle; corners are ordered clockwise. */
internal data class OrientedRegion(
    val centerX: Float,
    val centerY: Float,
    val width: Float,
    val height: Float,
    val angleDegrees: Float,
    val corners: List<PointF>
)

/** ML Kit face box with optional contour-derived eye centers for roll alignment. */
internal fun orientedFaceRegion(face: FaceBox): OrientedRegion? {
    if (!face.left.isFinite() || !face.top.isFinite() ||
        !face.right.isFinite() || !face.bottom.isFinite() ||
        face.right <= face.left || face.bottom <= face.top
    ) return null
    val eyePoints = face.keypoints.filter { it.x.isFinite() && it.y.isFinite() }
    val angle = if (eyePoints.size >= 2) {
        atan2(
            (eyePoints[1].y - eyePoints[0].y).toDouble(),
            (eyePoints[1].x - eyePoints[0].x).toDouble()
        ).toFloat()
    } else 0f
    val ux = cos(angle.toDouble()).toFloat()
    val uy = sin(angle.toDouble()).toFloat()
    val vx = -uy
    val vy = ux
    val sourceCorners = listOf(
        PointF(face.left, face.top), PointF(face.right, face.top),
        PointF(face.right, face.bottom), PointF(face.left, face.bottom)
    )
    val projected = sourceCorners.map { p ->
        (p.x * ux + p.y * uy) to (p.x * vx + p.y * vy)
    }
    val minU = projected.minOf { it.first }
    val maxU = projected.maxOf { it.first }
    val minV = projected.minOf { it.second }
    val maxV = projected.maxOf { it.second }
    val centerU = (minU + maxU) / 2f
    val centerV = (minV + maxV) / 2f
    val centerX = centerU * ux + centerV * vx
    val centerY = centerU * uy + centerV * vy
    val width = maxU - minU
    val height = maxV - minV
    if (width <= 0f || height <= 0f) return null
    return OrientedRegion(
        centerX, centerY, width, height,
        Math.toDegrees(angle.toDouble()).toFloat(),
        orientedCorners(centerX, centerY, width, height, ux, uy, vx, vy)
    )
}

/** Crop bounds derived from every point in both ML Kit eye contours. */
internal fun bilateralContourEyeRegion(
    leftContour: List<FaceKeypoint>,
    rightContour: List<FaceKeypoint>,
    frameWidth: Int,
    frameHeight: Int,
    eulerZDegrees: Float
): OrientedRegion? {
    val points = leftContour + rightContour
    if (frameWidth <= 0 || frameHeight <= 0 || leftContour.size < 6 ||
        rightContour.size < 6 || points.any { !it.x.isFinite() || !it.y.isFinite() }
    ) return null
    val centerX = points.map { it.x }.average().toFloat()
    val centerY = points.map { it.y }.average().toFloat()
    var xx = 0.0
    var yy = 0.0
    var xy = 0.0
    points.forEach {
        val dx = it.x.toDouble() - centerX
        val dy = it.y.toDouble() - centerY
        xx += dx * dx
        yy += dy * dy
        xy += dx * dy
    }
    val contourAngle = (0.5 * atan2(2.0 * xy, xx - yy)).toFloat()
    val contourDegrees = Math.toDegrees(contourAngle.toDouble()).toFloat()
    val poseAngle = -eulerZDegrees
    val delta = if (poseAngle.isFinite()) {
        kotlin.math.abs((contourDegrees - poseAngle + 540f) % 360f - 180f)
    } else Float.POSITIVE_INFINITY
    val angle = if (delta <= 30f) {
        Math.toRadians(poseAngle.toDouble()).toFloat()
    } else contourAngle
    val ux = cos(angle.toDouble()).toFloat()
    val uy = sin(angle.toDouble()).toFloat()
    val vx = -uy
    val vy = ux
    val projected = points.map {
        val dx = it.x - centerX
        val dy = it.y - centerY
        (dx * ux + dy * uy) to (dx * vx + dy * vy)
    }
    val minU = projected.minOf { it.first }
    val maxU = projected.maxOf { it.first }
    val minV = projected.minOf { it.second }
    val maxV = projected.maxOf { it.second }
    val width = (maxU - minU).coerceAtLeast(1f) * 1.25f
    val height = (maxV - minV).coerceAtLeast(1f) * 1.65f
    val corners = orientedCorners(centerX, centerY, width, height, ux, uy, vx, vy)
    if (corners.any { it.x < 0f || it.y < 0f || it.x > frameWidth || it.y > frameHeight }) return null
    return OrientedRegion(
        centerX, centerY, width, height,
        Math.toDegrees(angle.toDouble()).toFloat(), corners
    )
}

private fun orientedCorners(
    centerX: Float, centerY: Float, width: Float, height: Float,
    ux: Float, uy: Float, vx: Float, vy: Float
): List<PointF> {
    val halfW = width / 2f
    val halfH = height / 2f
    fun point(u: Float, v: Float) = PointF(
        centerX + ux * u + vx * v,
        centerY + uy * u + vy * v
    )
    return listOf(
        point(-halfW, -halfH), point(halfW, -halfH),
        point(halfW, halfH), point(-halfW, halfH)
    )
}

/** Extract the exact oriented rectangle for the sample diagnostic preview. */
internal fun cropOrientedRegion(source: Bitmap, region: OrientedRegion): Bitmap? {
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
            canvas.drawBitmap(
                source, -region.centerX, -region.centerY,
                Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)
            )
        }
    } catch (_: IllegalArgumentException) {
        null
    } catch (_: OutOfMemoryError) {
        null
    }
}
