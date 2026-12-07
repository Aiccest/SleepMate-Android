package com.sleepmate.app

import android.graphics.Rect
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * One estimated bilateral periocular crop from BlazeFace eye-center keypoints.
 * BlazeFace does not provide eyelid contours; padding is deliberately generous.
 */
internal fun bilateralEyeRegionBounds(
    face: MediaPipeFaceBox,
    frameWidth: Int,
    frameHeight: Int
): Rect? {
    if (frameWidth <= 0 || frameHeight <= 0) return null
    val rightEye = face.keypoints.getOrNull(0) ?: return null
    val leftEye = face.keypoints.getOrNull(1) ?: return null
    val values = listOf(rightEye.x, rightEye.y, leftEye.x, leftEye.y,
        face.left, face.top, face.right, face.bottom)
    if (values.any { !it.isFinite() }) return null
    val faceWidth = face.right - face.left
    val faceHeight = face.bottom - face.top
    if (faceWidth <= 0f || faceHeight <= 0f) return null
    val dx = leftEye.x - rightEye.x
    val dy = leftEye.y - rightEye.y
    val eyeDistance = hypot(dx.toDouble(), dy.toDouble()).toFloat()
    if (!eyeDistance.isFinite() || eyeDistance < faceWidth * 0.12f ||
        eyeDistance > faceWidth * 0.80f
    ) return null
    if (listOf(rightEye, leftEye).any {
        it.x < face.left - faceWidth * 0.08f || it.x > face.right + faceWidth * 0.08f ||
            it.y < face.top - faceHeight * 0.08f || it.y > face.bottom + faceHeight * 0.35f
    }) return null

    // Expand around both eye centers to include eyelids, corners and surrounding skin.
    val horizontalPadding = eyeDistance * 0.48f
    val verticalPadding = eyeDistance * 0.48f
    val centerY = (rightEye.y + leftEye.y) / 2f
    val rawLeft = min(rightEye.x, leftEye.x) - horizontalPadding
    val rawRight = max(rightEye.x, leftEye.x) + horizontalPadding
    val rawTop = centerY - verticalPadding
    val rawBottom = centerY + verticalPadding
    val left = rawLeft.roundToInt().coerceIn(0, frameWidth)
    val top = rawTop.roundToInt().coerceIn(0, frameHeight)
    val right = rawRight.roundToInt().coerceIn(0, frameWidth)
    val bottom = rawBottom.roundToInt().coerceIn(0, frameHeight)
    if (right <= left || bottom <= top) return null
    // Reject substantially truncated crops rather than showing a misleading region.
    if (left.toFloat() > rawLeft + eyeDistance * 0.20f ||
        top.toFloat() > rawTop + eyeDistance * 0.20f ||
        right.toFloat() < rawRight - eyeDistance * 0.20f ||
        bottom.toFloat() < rawBottom - eyeDistance * 0.20f
    ) return null
    return Rect(left, top, right, bottom)
}
