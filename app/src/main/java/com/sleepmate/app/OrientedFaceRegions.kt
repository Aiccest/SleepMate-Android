package com.sleepmate.app

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.PointF
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.sin

/** Eye-contour-aligned region in the coordinate space of the supplied frame. */
internal data class OrientedRegion(
    val centerX: Float,
    val centerY: Float,
    val width: Float,
    val height: Float,
    val angleDegrees: Float,
    val corners: List<PointF>
)

/** ML Kit contour point in the exact coordinate space of its detector input. */
internal data class MlKitFacePoint(val x: Float, val y: Float)

/**
 * Shared pose geometry from both complete ML Kit eye contours.
 * The contours remain individually identifiable; their combined point cloud
 * supplies one common center and principal axis for both downstream eye ROIs.
 */
internal fun bilateralEyePoseRegion(
    sourceWidth: Int,
    sourceHeight: Int,
    leftContour: List<MlKitFacePoint>,
    rightContour: List<MlKitFacePoint>,
    eulerZDegrees: Float
): OrientedRegion? {
    val points = leftContour + rightContour
    if (sourceWidth <= 0 || sourceHeight <= 0 || leftContour.size < 6 ||
        rightContour.size < 6 || points.any { !it.x.isFinite() || !it.y.isFinite() }
    ) return null
    val centerX = points.map { it.x }.average().toFloat()
    val centerY = points.map { it.y }.average().toFloat()
    var xx = 0.0
    var yy = 0.0
    var xy = 0.0
    points.forEach {
        val dx = (it.x - centerX).toDouble()
        val dy = (it.y - centerY).toDouble()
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
    // This region is the bilateral pose reference only. Never feed its angle
    // back into either single-eye crop: each eye must retain its own contour axis.
    val angle = if (delta <= 30f) Math.toRadians(poseRoll.toDouble()).toFloat() else contourAngle
    val ux = cos(angle)
    val uy = sin(angle)
    val vx = -uy
    val vy = ux
    val projected = points.map {
        val dx = it.x - centerX
        val dy = it.y - centerY
        (dx * ux + dy * uy) to (dx * vx + dy * vy)
    }
    val width = (projected.maxOf { it.first } - projected.minOf { it.first }).coerceAtLeast(1f) * 1.25f
    val height = (projected.maxOf { it.second } - projected.minOf { it.second }).coerceAtLeast(1f) * 1.65f
    if (width < 6f || height < 4f || width > sourceWidth * 0.80f ||
        height > sourceHeight * 0.45f
    ) return null
    val halfW = width / 2f
    val halfH = height / 2f
    fun point(u: Float, v: Float) = PointF(
        centerX + ux * u + vx * v,
        centerY + uy * u + vy * v
    )
    val corners = listOf(
        point(-halfW, -halfH), point(halfW, -halfH),
        point(halfW, halfH), point(-halfW, halfH)
    )
    if (corners.any { it.x < 0f || it.y < 0f || it.x > sourceWidth || it.y > sourceHeight }) return null
    return OrientedRegion(centerX, centerY, width, height,
        Math.toDegrees(angle.toDouble()).toFloat(), corners)
}

/**
 * A local eye ROI is usable only when its center remains inside the shared
 * bilateral pose envelope. The local ROI keeps its own center and axis;
 * this check only rejects geometrically inconsistent eye/pose combinations.
 */
internal fun isEyeRegionConsistentWithBilateralPose(
    eyeRegion: OrientedRegion?,
    bilateralRegion: OrientedRegion?
): Boolean {
    if (eyeRegion == null || bilateralRegion == null) return false
    val angle = Math.toRadians(bilateralRegion.angleDegrees.toDouble())
    val ux = kotlin.math.cos(angle).toFloat()
    val uy = kotlin.math.sin(angle).toFloat()
    val vx = -uy
    val vy = ux
    val dx = eyeRegion.centerX - bilateralRegion.centerX
    val dy = eyeRegion.centerY - bilateralRegion.centerY
    val along = dx * ux + dy * uy
    val across = dx * vx + dy * vy
    return kotlin.math.abs(along) <= bilateralRegion.width * 0.5f &&
        kotlin.math.abs(across) <= bilateralRegion.height * 0.5f
}

/**
 * Build 776/1002 single-eye ROI geometry:
 * - PCA of each eye contour determines its own axis.
 * - Euler Z is used only when it agrees with that measured axis.
 * - Euler Y expands width for yaw; Euler X expands height for pitch.
 *
 * This function is experiment-only and does not affect formal sleep decisions.
 */
internal fun eyeContourRegion(
    sourceWidth: Int,
    sourceHeight: Int,
    contour: List<MlKitFacePoint>,
    eulerXDegrees: Float,
    eulerYDegrees: Float,
    eulerZDegrees: Float,
    sharedBilateralAngleDegrees: Float? = null
): OrientedRegion? {
    if (sourceWidth <= 0 || sourceHeight <= 0 || contour.size < 6 ||
        contour.any { !it.x.isFinite() || !it.y.isFinite() }
    ) return null

    val centerX = contour.map { it.x }.average().toFloat()
    val centerY = contour.map { it.y }.average().toFloat()
    var xx = 0.0
    var yy = 0.0
    var xy = 0.0
    contour.forEach {
        val dx = (it.x - centerX).toDouble()
        val dy = (it.y - centerY).toDouble()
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
    // Keep each eye's measured contour axis independent. The bilateral
    // pose region is a reference/overlay, not a replacement crop orientation.
    val angle = if (delta <= 30f) {
        Math.toRadians(poseRoll.toDouble()).toFloat()
    } else contourAngle

    val ux = cos(angle)
    val uy = sin(angle)
    val vx = -uy
    val vy = ux
    val projected = contour.map {
        val dx = it.x - centerX
        val dy = it.y - centerY
        (dx * ux + dy * uy) to (dx * vx + dy * vy)
    }
    val minU = projected.minOf { it.first }
    val maxU = projected.maxOf { it.first }
    val minV = projected.minOf { it.second }
    val maxV = projected.maxOf { it.second }

    val yaw = kotlin.math.abs(eulerYDegrees).coerceIn(0f, 65f)
    val pitch = kotlin.math.abs(eulerXDegrees).coerceIn(0f, 65f)
    val yawExpansion = (1f / kotlin.math.cos(Math.toRadians(yaw.toDouble())).toFloat())
        .coerceIn(1f, 2.37f)
    val pitchExpansion = (1f / kotlin.math.cos(Math.toRadians(pitch.toDouble())).toFloat())
        .coerceIn(1f, 2.37f)
    val width = (maxU - minU).coerceAtLeast(1f) * 1.35f *
        (1f + (yawExpansion - 1f) * 0.65f)
    val height = (maxV - minV).coerceAtLeast(1f) * 1.75f *
        (1f + (pitchExpansion - 1f) * 0.65f)
    if (width < 6f || height < 4f ||
        width > sourceWidth * 0.45f || height > sourceHeight * 0.35f
    ) return null

    val halfW = width / 2f
    val halfH = height / 2f
    fun point(u: Float, v: Float) = PointF(
        centerX + ux * u + vx * v,
        centerY + uy * u + vy * v
    )
    val corners = listOf(
        point(-halfW, -halfH),
        point(halfW, -halfH),
        point(halfW, halfH),
        point(-halfW, halfH)
    )
    if (corners.any {
        it.x < 0f || it.y < 0f || it.x > sourceWidth || it.y > sourceHeight
    }) return null

    return OrientedRegion(
        centerX, centerY, width, height,
        Math.toDegrees(angle.toDouble()).toFloat(),
        corners
    )
}

/** Extract the oriented eye ROI and rotate its contour axis to horizontal. */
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
