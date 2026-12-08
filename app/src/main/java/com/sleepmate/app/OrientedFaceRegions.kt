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
import kotlin.math.sqrt

/**
 * A rectangle defined in the face/eye-aligned coordinate system.
 * corners are ordered clockwise in source-frame coordinates.
 */
internal data class OrientedRegion(
    val centerX: Float,
    val centerY: Float,
    val width: Float,
    val height: Float,
    val angleDegrees: Float,
    val corners: List<PointF>
)

/**
 * Dampens frame-to-frame detector jitter without changing the detector output
 * or eye-classifier inputs. A brief miss is held for at most 450 ms; sustained
 * misses clear the overlay instead of leaving a stale face on screen.
 *
 * This instance is used only on the single CameraX analysis executor.
 */
internal class LiveRegionStabilizer(
    private val smoothing: Float = 0.38f,
    private val holdMissingMillis: Long = 450L,
    private val resetAfterMillis: Long = 900L
) {
    private var previous: OrientedRegion? = null
    private var lastSeenMillis: Long = 0L

    fun update(current: OrientedRegion?, nowMillis: Long): OrientedRegion? {
        val old = previous
        if (current == null) {
            if (old != null && nowMillis - lastSeenMillis <= holdMissingMillis) return old
            previous = null
            return null
        }

        val result = if (old == null || nowMillis - lastSeenMillis > resetAfterMillis ||
            old.corners.size != current.corners.size
        ) {
            current
        } else {
            fun blend(a: Float, b: Float) = a + (b - a) * smoothing
            val angleDelta = (current.angleDegrees - old.angleDegrees + 540f) % 360f - 180f
            OrientedRegion(
                centerX = blend(old.centerX, current.centerX),
                centerY = blend(old.centerY, current.centerY),
                width = blend(old.width, current.width),
                height = blend(old.height, current.height),
                angleDegrees = old.angleDegrees + angleDelta * smoothing,
                corners = old.corners.zip(current.corners).map { (a, b) ->
                    PointF(blend(a.x, b.x), blend(a.y, b.y))
                }
            )
        }
        previous = result
        lastSeenMillis = nowMillis
        return result
    }

    fun reset() {
        previous = null
        lastSeenMillis = 0L
    }
}

/**
 * Estimate the face orientation from the two BlazeFace eye-center points,
 * then project the detector's face box onto that orientation.
 *
 * BlazeFace's six keypoints are approximate points, not face-contour landmarks.
 * The resulting quadrilateral is an oriented estimate of the detected face box.
 */
internal fun orientedFaceRegion(face: MediaPipeFaceBox): OrientedRegion? {
    val rightEye = face.keypoints.getOrNull(0) ?: return null
    val leftEye = face.keypoints.getOrNull(1) ?: return null
    val values = listOf(
        rightEye.x, rightEye.y, leftEye.x, leftEye.y,
        face.left, face.top, face.right, face.bottom
    )
    if (values.any { !it.isFinite() } || face.right <= face.left || face.bottom <= face.top) return null

    val dx = leftEye.x - rightEye.x
    val dy = leftEye.y - rightEye.y
    val distance = sqrt(dx * dx + dy * dy)
    if (!distance.isFinite() || distance < 4f) return null

    val angle = atan2(dy, dx)
    val ux = cos(angle)
    val uy = sin(angle)
    val vx = -uy
    val vy = ux
    val sourceCorners = listOf(
        PointF(face.left, face.top),
        PointF(face.right, face.top),
        PointF(face.right, face.bottom),
        PointF(face.left, face.bottom)
    )
    val projected = sourceCorners.map { point ->
        (point.x * ux + point.y * uy) to (point.x * vx + point.y * vy)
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

/**
 * One combined bilateral periocular region. Its long axis follows the line
 * between BlazeFace eye centers, so it follows head roll instead of assuming
 * that both eyes lie on the screen's horizontal axis.
 */
internal fun bilateralEyeRegion(
    face: MediaPipeFaceBox,
    frameWidth: Int,
    frameHeight: Int
): OrientedRegion? {
    if (frameWidth <= 0 || frameHeight <= 0) return null
    val rightEye = face.keypoints.getOrNull(0) ?: return null
    val leftEye = face.keypoints.getOrNull(1) ?: return null
    val values = listOf(
        rightEye.x, rightEye.y, leftEye.x, leftEye.y,
        face.left, face.top, face.right, face.bottom
    )
    if (values.any { !it.isFinite() }) return null

    val faceWidth = face.right - face.left
    val faceHeight = face.bottom - face.top
    if (faceWidth <= 0f || faceHeight <= 0f) return null

    val dx = leftEye.x - rightEye.x
    val dy = leftEye.y - rightEye.y
    val eyeDistance = sqrt(dx * dx + dy * dy)
    if (!eyeDistance.isFinite() || eyeDistance < faceWidth * 0.12f ||
        eyeDistance > faceWidth * 0.80f
    ) return null

    if (listOf(rightEye, leftEye).any {
        it.x < face.left - faceWidth * 0.08f || it.x > face.right + faceWidth * 0.08f ||
            it.y < face.top - faceHeight * 0.08f || it.y > face.bottom + faceHeight * 0.35f
    }) return null

    val angle = atan2(dy, dx)
    val ux = cos(angle)
    val uy = sin(angle)
    val vx = -uy
    val vy = ux
    val centerX = (rightEye.x + leftEye.x) / 2f
    val centerY = (rightEye.y + leftEye.y) / 2f
    val width = eyeDistance * 1.96f
    val height = eyeDistance * 0.96f
    val corners = orientedCorners(centerX, centerY, width, height, ux, uy, vx, vy)

    // Reject the crop if it would be clipped by the source frame. The displayed
    // cyan polygon and the extracted pixels must always describe the same region.
    if (corners.any { it.x < 0f || it.y < 0f || it.x > frameWidth || it.y > frameHeight }) {
        return null
    }

    return OrientedRegion(
        centerX, centerY, width, height,
        Math.toDegrees(angle.toDouble()).toFloat(),
        corners
    )
}

/**
 * Combined bilateral eye region derived from every point in both ML Kit eye
 * contours. The principal axis follows the eyes in roll/side-lying poses.
 */
internal fun bilateralContourEyeRegion(
    leftContour: List<MediaPipeFaceKeypoint>,
    rightContour: List<MediaPipeFaceKeypoint>,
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
        val dx = (it.x - centerX).toDouble()
        val dy = (it.y - centerY).toDouble()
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
    val angle = if (delta <= 30f) Math.toRadians(poseAngle.toDouble()).toFloat() else contourAngle
    val ux = cos(angle)
    val uy = sin(angle)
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
    if (corners.any {
        it.x < 0f || it.y < 0f || it.x > frameWidth || it.y > frameHeight
    }) return null
    return OrientedRegion(
        centerX, centerY, width, height,
        Math.toDegrees(angle.toDouble()).toFloat(), corners
    )
}

private fun orientedCorners(
    centerX: Float,
    centerY: Float,
    width: Float,
    height: Float,
    ux: Float,
    uy: Float,
    vx: Float,
    vy: Float
): List<PointF> {
    val halfW = width / 2f
    val halfH = height / 2f
    fun point(u: Float, v: Float) = PointF(
        centerX + ux * u + vx * v,
        centerY + uy * u + vy * v
    )
    return listOf(
        point(-halfW, -halfH),
        point(halfW, -halfH),
        point(halfW, halfH),
        point(-halfW, halfH)
    )
}

/**
 * Extract exactly the oriented rectangle represented by [region], rotating its
 * pixels into a canonical horizontal-eye orientation for downstream review.
 */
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
            val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)
            canvas.drawBitmap(source, -region.centerX, -region.centerY, paint)
        }
    } catch (_: IllegalArgumentException) {
        null
    } catch (_: OutOfMemoryError) {
        null
    }
}

internal data class PoseNormalizedFaceFrame(
    val bitmap: Bitmap,
    val face: MediaPipeFaceBox,
    val ownsBitmap: Boolean
)

/**
 * Rotate the whole frame so the eye-center line is horizontal, and transform
 * the face box/keypoints into the same output coordinate system. This lets
 * the existing single-eye classifier see a consistent orientation while
 * preserving its original trained input shape and crop proportions.
 */
internal fun normalizeFaceToEyeLine(
    source: Bitmap,
    face: MediaPipeFaceBox,
    rollCorrectionDegrees: Float? = null
): PoseNormalizedFaceFrame? {
    if (source.isRecycled || source.width <= 0 || source.height <= 0) return null
    val rightEye = face.keypoints.getOrNull(0) ?: return null
    val leftEye = face.keypoints.getOrNull(1) ?: return null
    val dx = leftEye.x - rightEye.x
    val dy = leftEye.y - rightEye.y
    if (!dx.isFinite() || !dy.isFinite() || kotlin.math.hypot(dx.toDouble(), dy.toDouble()) < 4.0) {
        return null
    }
    val eyeLineAngleDegrees = Math.toDegrees(atan2(dy, dx).toDouble()).toFloat()
    if (!eyeLineAngleDegrees.isFinite()) return null
    // ML Kit Euler Z can be supplied by the caller after checking its sign against
    // the contour-derived eye-line angle. Existing BlazeFace calls retain the
    // original eye-line-only correction.
    val rotationDegrees = rollCorrectionDegrees ?: -eyeLineAngleDegrees
    if (!rotationDegrees.isFinite()) return null
    if (kotlin.math.abs(rotationDegrees) < 0.5f) {
        return PoseNormalizedFaceFrame(source, face, ownsBitmap = false)
    }

    val radians = Math.toRadians(rotationDegrees.toDouble())
    val cosAngle = kotlin.math.cos(radians).toFloat()
    val sinAngle = kotlin.math.sin(radians).toFloat()
    val outputWidth = ceil(
        kotlin.math.abs(source.width * cosAngle) + kotlin.math.abs(source.height * sinAngle)
    ).toInt().coerceAtLeast(1)
    val outputHeight = ceil(
        kotlin.math.abs(source.height * cosAngle) + kotlin.math.abs(source.width * sinAngle)
    ).toInt().coerceAtLeast(1)

    fun transform(x: Float, y: Float): PointF {
        val relativeX = x - source.width / 2f
        val relativeY = y - source.height / 2f
        return PointF(
            cosAngle * relativeX - sinAngle * relativeY + outputWidth / 2f,
            sinAngle * relativeX + cosAngle * relativeY + outputHeight / 2f
        )
    }

    val transformedFaceCorners = listOf(
        transform(face.left, face.top),
        transform(face.right, face.top),
        transform(face.right, face.bottom),
        transform(face.left, face.bottom)
    )
    val transformedKeypoints = face.keypoints.map { transform(it.x, it.y) }
    val normalizedFace = MediaPipeFaceBox(
        score = face.score,
        left = transformedFaceCorners.minOf { it.x },
        top = transformedFaceCorners.minOf { it.y },
        right = transformedFaceCorners.maxOf { it.x },
        bottom = transformedFaceCorners.maxOf { it.y },
        keypoints = transformedKeypoints.map { MediaPipeFaceKeypoint(it.x, it.y) }
    )

    return try {
        val output = Bitmap.createBitmap(outputWidth, outputHeight, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        canvas.drawColor(android.graphics.Color.BLACK)
        canvas.translate(outputWidth / 2f, outputHeight / 2f)
        canvas.rotate(rotationDegrees)
        canvas.drawBitmap(
            source,
            -source.width / 2f,
            -source.height / 2f,
            Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)
        )
        PoseNormalizedFaceFrame(output, normalizedFace, ownsBitmap = true)
    } catch (_: OutOfMemoryError) {
        null
    } catch (_: IllegalArgumentException) {
        null
    }
}
