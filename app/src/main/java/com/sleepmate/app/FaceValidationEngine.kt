package com.sleepmate.app

import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceLandmark
import kotlin.math.abs
import kotlin.math.hypot

internal data class FaceCandidateValidation(
    val index: Int,
    val accepted: Boolean,
    val rejectionReason: String?,
    val leftEar: Float?,
    val rightEar: Float?,
    val earDifference: Float?,
    val faceWidthRatio: Float?,
    val faceBoxRatio: Float?,
    val eyeSpanRatio: Float?,
    val eyeLevelDifferenceRatio: Float?,
    val lowerAnchorType: String?
)

internal data class FaceFrameValidation(
    val acceptedIndexes: Set<Int>,
    val candidates: List<FaceCandidateValidation>
)

/**
 * ML Kit-only second-stage face validation.
 *
 * Uses ML Kit's 16-point eye contours for an EAR-style geometric check.
 * This is a face/eye geometry quality gate, not a presentation-attack or
 * biometric liveness detector. Thresholds require calibration on real devices.
 * Both eye contours are required; profile views or eye occlusion that hide either
 * contour are intentionally rejected by this second-stage check.
 */
internal class FaceValidationEngine {

    /**
     * Diagnostic-only snapshot. It never participates in acceptance decisions.
     * Coordinates are kept in ML Kit's input-image coordinate space.
     */
    fun diagnosticSnapshot(candidates: List<Face>, frameWidth: Int, frameHeight: Int): String {
        if (candidates.isEmpty()) return "[EAR_TEST] candidates=0"
        return candidates.take(2).mapIndexed { index, face ->
            val left = face.getContour(FaceContour.LEFT_EYE)?.points
            val right = face.getContour(FaceContour.RIGHT_EYE)?.points
            fun describe(points: List<android.graphics.PointF>?): String {
                if (points == null) return "missing"
                val rawEar = if (points.size == EYE_CONTOUR_POINT_COUNT) {
                    val width = distance(points[0], points[8])
                    if (width > MIN_EYE_WIDTH_PX) {
                        val v1 = distance(points[2], points[14])
                        val v2 = distance(points[3], points[13])
                        "%.3f".format(java.util.Locale.US, (v1 + v2) / (2f * width))
                    } else "bad_width"
                } else "n/a"
                val coords = points.mapIndexed { i, point ->
                    "$i:${point.x.toInt()},${point.y.toInt()}"
                }.joinToString("|")
                return "count=${points.size},rawEAR=$rawEar,points=[$coords]"
            }
            val box = face.boundingBox
            val faceWidthPx = box.width()
            val faceWidthRatio = if (frameWidth > 0) faceWidthPx.toFloat() / frameWidth else null
            val faceWidthPercent = faceWidthRatio?.let {
                "%.2f%%".format(java.util.Locale.US, it * 100f)
            } ?: "n/a"
            val minWidthPx = frameWidth.takeIf { it > 0 }?.let {
                kotlin.math.ceil(it * MIN_FACE_WIDTH_RATIO).toInt()
            }
            val sizeGate = when {
                faceWidthRatio == null -> "unknown_frame_width"
                faceWidthRatio < MIN_FACE_WIDTH_RATIO -> "rejected_face_too_small"
                else -> "passed"
            }
            "face${index + 1}{box=${box.left},${box.top},${box.right},${box.bottom};faceWidthPx=$faceWidthPx;frameWidthPx=$frameWidth;faceWidthRatio=$faceWidthPercent;minFaceWidthPx=$minWidthPx;sizeGate=$sizeGate;left={${describe(left)}};right={${describe(right)}}}"
        }.joinToString(";")
    }

    fun validateFrame(candidates: List<Face>, frameWidth: Int, frameHeight: Int): Set<Int> =
        validateFrameDetailed(candidates, frameWidth, frameHeight).acceptedIndexes

    fun validateFrameDetailed(
        candidates: List<Face>,
        frameWidth: Int,
        frameHeight: Int
    ): FaceFrameValidation {
        if (candidates.isEmpty()) return FaceFrameValidation(emptySet(), emptyList())
        if (frameWidth <= 0 || frameHeight <= 0) {
            return FaceFrameValidation(
                emptySet(),
                candidates.indices.map { index ->
                    FaceCandidateValidation(index, false, "invalid_frame_dimensions", null, null, null, null, null, null, null, null)
                }
            )
        }

        val accepted = linkedSetOf<Int>()
        val reports = mutableListOf<FaceCandidateValidation>()

        candidates.forEachIndexed { index, face ->
            val box = face.boundingBox
            var leftEar: Float? = null
            var rightEar: Float? = null
            var earDifference: Float? = null
            var faceWidthRatio: Float? = null
            var faceBoxRatio: Float? = null
            var eyeSpanRatio: Float? = null
            var eyeLevelDifferenceRatio: Float? = null
            var lowerAnchorType: String? = null

            fun reject(reason: String) {
                reports += FaceCandidateValidation(
                    index, false, reason, leftEar, rightEar, earDifference,
                    faceWidthRatio, faceBoxRatio, eyeSpanRatio,
                    eyeLevelDifferenceRatio, lowerAnchorType
                )
            }

            if (box.width() <= 0 || box.height() <= 0) {
                reject("invalid_face_bounds")
                return@forEachIndexed
            }

            // Keep image-bound sanity checks in the single validation entry point.
            if (box.width() > frameWidth * 1.05f || box.height() > frameHeight * 1.05f) {
                reject("face_bounds_exceed_image")
                return@forEachIndexed
            }

            val computedFaceWidthRatio = box.width().toFloat() / frameWidth
            faceWidthRatio = computedFaceWidthRatio
            if (computedFaceWidthRatio < MIN_FACE_WIDTH_RATIO) {
                reject("face_too_small")
                return@forEachIndexed
            }

            val computedFaceBoxRatio = box.width().toFloat() / box.height()
            faceBoxRatio = computedFaceBoxRatio
            if (computedFaceBoxRatio !in MIN_FACE_BOX_RATIO..MAX_FACE_BOX_RATIO) {
                reject("face_box_ratio_out_of_range")
                return@forEachIndexed
            }

            val leftEye = face.getContour(FaceContour.LEFT_EYE)?.points
            val rightEye = face.getContour(FaceContour.RIGHT_EYE)?.points
            if (leftEye == null) {
                reject("missing_left_eye_contour")
                return@forEachIndexed
            }
            if (rightEye == null) {
                reject("missing_right_eye_contour")
                return@forEachIndexed
            }

            val leftEarResult = calculateEar(leftEye)
            leftEar = leftEarResult.value
            if (leftEarResult.rejectionReason != null) {
                reject("left_${leftEarResult.rejectionReason}")
                return@forEachIndexed
            }

            val rightEarResult = calculateEar(rightEye)
            rightEar = rightEarResult.value
            if (rightEarResult.rejectionReason != null) {
                reject("right_${rightEarResult.rejectionReason}")
                return@forEachIndexed
            }

            earDifference = abs(leftEar!! - rightEar!!)
            if (earDifference > MAX_BILATERAL_EAR_DIFFERENCE) {
                reject("bilateral_ear_difference_exceeded")
                return@forEachIndexed
            }

            val leftCenterX = leftEye.map { it.x }.average().toFloat()
            val leftCenterY = leftEye.map { it.y }.average().toFloat()
            val rightCenterX = rightEye.map { it.x }.average().toFloat()
            val rightCenterY = rightEye.map { it.y }.average().toFloat()
            val computedEyeSpanRatio = abs(leftCenterX - rightCenterX) / box.width().toFloat()
            eyeSpanRatio = computedEyeSpanRatio
            if (computedEyeSpanRatio !in MIN_EYE_SPAN_RATIO..MAX_EYE_SPAN_RATIO) {
                reject("eye_span_ratio_out_of_range")
                return@forEachIndexed
            }

            val computedEyeLevelDifferenceRatio = abs(leftCenterY - rightCenterY) / box.height().toFloat()
            eyeLevelDifferenceRatio = computedEyeLevelDifferenceRatio
            if (computedEyeLevelDifferenceRatio > MAX_EYE_LEVEL_DIFFERENCE) {
                reject("eye_level_difference_exceeded")
                return@forEachIndexed
            }

            val leftEyeLandmark = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
            val rightEyeLandmark = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position
            if (leftEyeLandmark == null && rightEyeLandmark == null) {
                reject("missing_eye_landmarks")
                return@forEachIndexed
            }

            val nose = face.getLandmark(FaceLandmark.NOSE_BASE)?.position
            val mouth = face.getLandmark(FaceLandmark.MOUTH_BOTTOM)?.position
            val eyeLine = (leftCenterY + rightCenterY) / 2f
            val lowerAnchor = nose ?: mouth
            lowerAnchorType = when {
                nose != null -> "nose"
                mouth != null -> "mouth"
                else -> null
            }
            if (lowerAnchor == null) {
                reject("missing_lower_face_anchor")
                return@forEachIndexed
            }
            if (lowerAnchor.y <= eyeLine - box.height() * MIN_LOWER_FACE_OFFSET) {
                reject("lower_face_anchor_too_high")
                return@forEachIndexed
            }

            val marginX = box.width() * LANDMARK_MARGIN
            val marginY = box.height() * LANDMARK_MARGIN
            val landmarks = listOfNotNull(leftEyeLandmark, rightEyeLandmark, nose, mouth)
            if (landmarks.any {
                    it.x < box.left - marginX || it.x > box.right + marginX ||
                    it.y < box.top - marginY || it.y > box.bottom + marginY
                }) {
                reject("lower_face_landmark_outside_face_bounds")
                return@forEachIndexed
            }

            accepted += index
            reports += FaceCandidateValidation(
                index, true, null, leftEar, rightEar, earDifference,
                faceWidthRatio, faceBoxRatio, eyeSpanRatio,
                eyeLevelDifferenceRatio, lowerAnchorType
            )
        }

        return FaceFrameValidation(accepted, reports)
    }

    private data class EarResult(val value: Float?, val rejectionReason: String?)

    /**
     * ML Kit eye contours contain 16 ordered points. The contour traverses
     * one eyelid arc from one eye corner to the other, then returns along the
     * opposite arc. Use two interior vertical spans and the corner-to-corner
     * width, matching the conventional EAR geometry as closely as this
     * contour representation permits.
     */
    private fun calculateEar(points: List<android.graphics.PointF>): EarResult {
        if (points.size != EYE_CONTOUR_POINT_COUNT) {
            return EarResult(null, "eye_contour_point_count_invalid_${points.size}")
        }
        val width = distance(points[0], points[8])
        if (width <= MIN_EYE_WIDTH_PX) return EarResult(null, "eye_contour_width_too_small")
        val verticalOne = distance(points[2], points[14])
        val verticalTwo = distance(points[3], points[13])
        val ear = (verticalOne + verticalTwo) / (2f * width)
        if (!ear.isFinite()) return EarResult(null, "ear_not_finite")
        if (ear !in MIN_EAR..MAX_EAR) return EarResult(ear, "ear_out_of_range")
        return EarResult(ear, null)
    }

    private fun distance(a: android.graphics.PointF, b: android.graphics.PointF): Float =
        hypot(a.x - b.x, a.y - b.y)

    companion object {
        private const val MIN_FACE_WIDTH_RATIO = 0.05f
        private const val MIN_FACE_BOX_RATIO = 0.35f
        private const val MAX_FACE_BOX_RATIO = 2.2f
        private const val EYE_CONTOUR_POINT_COUNT = 16
        private const val MIN_EYE_WIDTH_PX = 1f
        private const val MIN_EAR = 0f
        private const val MAX_EAR = 0.8f
        private const val MAX_BILATERAL_EAR_DIFFERENCE = 0.45f
        private const val MIN_EYE_SPAN_RATIO = 0.12f
        private const val MAX_EYE_SPAN_RATIO = 0.75f
        private const val MAX_EYE_LEVEL_DIFFERENCE = 0.25f
        private const val MIN_LOWER_FACE_OFFSET = 0.08f
        private const val LANDMARK_MARGIN = 0.18f
    }
}
