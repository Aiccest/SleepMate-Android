package com.sleepmate.app

import kotlin.math.max
import kotlin.math.min

/** Detector-neutral geometry shared by ML Kit face and eye-contour processing. */
internal data class FaceKeypoint(val x: Float, val y: Float)

internal data class FaceBox(
    val score: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val keypoints: List<FaceKeypoint>
)

internal const val MIN_VISIBLE_FACE_AREA_RATIO = 0.45f

/** Fraction of the original face box that remains inside the image frame. */
internal fun faceVisibleAreaRatio(face: FaceBox, frameWidth: Int, frameHeight: Int): Float {
    val boxWidth = face.right - face.left
    val boxHeight = face.bottom - face.top
    if (!boxWidth.isFinite() || !boxHeight.isFinite() || boxWidth <= 0f || boxHeight <= 0f ||
        frameWidth <= 0 || frameHeight <= 0
    ) return 0f
    val visibleWidth = (min(frameWidth.toFloat(), face.right) - max(0f, face.left)).coerceAtLeast(0f)
    val visibleHeight = (min(frameHeight.toFloat(), face.bottom) - max(0f, face.top)).coerceAtLeast(0f)
    return ((visibleWidth * visibleHeight) / (boxWidth * boxHeight)).coerceIn(0f, 1f)
}
