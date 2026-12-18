package com.sleepmate.app

import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

internal data class FaceCandidateValidation(
    val index: Int,
    val accepted: Boolean,
    val rejectionReason: String?,
    val faceWidthRatio: Float?
)

internal data class FaceFrameValidation(
    val acceptedIndexes: Set<Int>,
    val candidates: List<FaceCandidateValidation>
)

/**
 * Applies geometric face admission and keeps a lightweight center-based lock
 * on the selected face across frames. No IoU matrix or multi-track manager is
 * needed for the single protected target.
 *
 * One missing frame is tolerated. After the second consecutive miss, the next
 * usable frame may acquire the largest eligible face again.
 */
internal class FaceValidationEngine(
    private val minimumVisibleAreaRatio: Float = PRODUCTION_MINIMUM_VISIBLE_AREA_RATIO
) {
    init {
        require(minimumVisibleAreaRatio in PRODUCTION_MINIMUM_VISIBLE_AREA_RATIO..1f) {
            "minimumVisibleAreaRatio must be between 0.45 and 1"
        }
    }

    private var hasCurrentTarget = false
    private var consecutiveUnusableFrames = 0
    private var previousTargetCenterX = Float.NaN
    private var previousTargetCenterY = Float.NaN
    private var targetEvidenceGeneration = 0L
    fun evidenceGeneration(): Long = targetEvidenceGeneration

    /** A technical failure breaks continuity but is not counted as a missing-face frame. */
    fun onTechnicalFailure() {
        endCurrentEvidenceEpoch()
    }

    fun resetEvidenceState() {
        if (hasCurrentTarget) {
            endCurrentEvidenceEpoch()
        } else {
            consecutiveUnusableFrames = 0
            clearPreviousTargetCenter()
            targetEvidenceGeneration++
        }
    }

    /**
     * Select the largest eligible face on acquisition, then prefer the face
     * nearest the prior target center. This keeps the same person selected when
     * another person enters the frame or becomes larger.
     */
    fun targetMlKitIndexForFrame(
        candidates: List<MlKitFaceBox>,
        acceptedIndexes: Set<Int>,
        frameWidth: Int = 640,
        frameHeight: Int = 480
    ): Int? {
        if (frameWidth <= 0 || frameHeight <= 0) {
            recordUnusableFrame()
            return null
        }
        val eligibleIndexes = acceptedIndexes.filter { index ->
            candidates.getOrNull(index)?.let { face ->
                face.left.isFinite() && face.top.isFinite() &&
                    face.right.isFinite() && face.bottom.isFinite() &&
                    face.right > face.left && face.bottom > face.top
            } == true
        }
        if (eligibleIndexes.isEmpty()) {
            recordUnusableFrame()
            return null
        }

        val targetIndex = if (hasCurrentTarget &&
            previousTargetCenterX.isFinite() && previousTargetCenterY.isFinite()
        ) {
            val nearestIndex = eligibleIndexes.minByOrNull { index ->
                val face = candidates[index]
                val dx = (face.left + face.right) / (2f * frameWidth) - previousTargetCenterX
                val dy = (face.top + face.bottom) / (2f * frameHeight) - previousTargetCenterY
                dx * dx + dy * dy
            }
            nearestIndex?.takeIf { index ->
                val face = candidates[index]
                val dx = (face.left + face.right) / (2f * frameWidth) - previousTargetCenterX
                val dy = (face.top + face.bottom) / (2f * frameHeight) - previousTargetCenterY
                dx * dx + dy * dy <= MAX_TARGET_CENTER_DISTANCE_RATIO * MAX_TARGET_CENTER_DISTANCE_RATIO
            } ?: run {
                recordUnusableFrame()
                return null
            }
        } else {
            eligibleIndexes.maxByOrNull { index ->
                val face = candidates[index]
                (face.right - face.left).toDouble() * (face.bottom - face.top).toDouble()
            } ?: run {
                recordUnusableFrame()
                return null
            }
        }

        if (!hasCurrentTarget) {
            targetEvidenceGeneration++
            hasCurrentTarget = true
        }
        consecutiveUnusableFrames = 0
        val selectedFace = candidates[targetIndex]
        previousTargetCenterX = (selectedFace.left + selectedFace.right) / (2f * frameWidth)
        previousTargetCenterY = (selectedFace.top + selectedFace.bottom) / (2f * frameHeight)
        return targetIndex
    }

    private fun recordUnusableFrame() {
        if (hasCurrentTarget) {
            consecutiveUnusableFrames++
            if (consecutiveUnusableFrames > MAX_UNUSABLE_FRAMES) endCurrentEvidenceEpoch()
        }
    }

    private fun clearPreviousTargetCenter() {
        previousTargetCenterX = Float.NaN
        previousTargetCenterY = Float.NaN
    }

    private fun endCurrentEvidenceEpoch() {
        if (hasCurrentTarget) {
            hasCurrentTarget = false
            consecutiveUnusableFrames = 0
            clearPreviousTargetCenter()
            targetEvidenceGeneration++
        }
    }

    /** Apply the configured face-width and visible-area acceptance gates to ML Kit boxes. */
    fun validateMlKitFrameDetailed(
        candidates: List<MlKitFaceBox>,
        frameWidth: Int,
        frameHeight: Int
    ): FaceFrameValidation {
        if (candidates.isEmpty()) return FaceFrameValidation(emptySet(), emptyList())
        val accepted = linkedSetOf<Int>()
        val reports = candidates.mapIndexed { index, face ->
            val width = face.right - face.left
            val height = face.bottom - face.top
            val ratio = if (frameWidth > 0) width / frameWidth.toFloat() else null
            val boxArea = width * height
            val visibleWidth = (min(frameWidth.toFloat(), face.right) - max(0f, face.left)).coerceAtLeast(0f)
            val visibleHeight = (min(frameHeight.toFloat(), face.bottom) - max(0f, face.top)).coerceAtLeast(0f)
            val visibleArea = visibleWidth * visibleHeight
            val visibleRatio = if (boxArea > 0f) visibleArea / boxArea else 0f
            val boundaryAccepted = if (minimumVisibleAreaRatio >= 1f) {
                face.left >= -1f && face.top >= -1f &&
                    face.right <= frameWidth + 1f && face.bottom <= frameHeight + 1f
            } else {
                visibleRatio >= minimumVisibleAreaRatio
            }
            val reason = when {
                frameWidth <= 0 || frameHeight <= 0 -> "invalid_frame_dimensions"
                !width.isFinite() || !height.isFinite() || width <= 0f || height <= 0f -> "invalid_face_bounds"
                face.right <= 0f || face.bottom <= 0f || face.left >= frameWidth || face.top >= frameHeight -> "face_bounds_outside_image"
                !boundaryAccepted -> "face_bounds_exceed_image"
                ratio == null || ratio < MIN_FACE_WIDTH_RATIO -> "face_too_small"
                else -> null
            }
            if (reason == null) accepted += index
            FaceCandidateValidation(index, reason == null, reason, ratio)
        }
        return FaceFrameValidation(accepted, reports)
    }

    fun diagnosticSnapshot(candidates: List<MlKitFaceBox>, frameWidth: Int, frameHeight: Int): String {
        if (candidates.isEmpty()) return "candidates=0"
        return candidates.take(4).mapIndexed { index, face ->
            val width = (face.right - face.left).toInt()
            val height = (face.bottom - face.top).toInt()
            val ratio = if (frameWidth > 0) width.toFloat() / frameWidth else null
            "face$index{box=[${face.left.toInt()},${face.top.toInt()},${face.right.toInt()},${face.bottom.toInt()}]," +
                "size=${width}x${height},widthPct=${ratio?.let { String.format(java.util.Locale.US, "%.2f", it * 100f) } ?: "n/a"}}"
        }.joinToString(";")
    }

    companion object {
        const val MIN_FACE_WIDTH_RATIO = 0.05f
        const val PRODUCTION_MINIMUM_VISIBLE_AREA_RATIO = 0.45f
        private const val MAX_UNUSABLE_FRAMES = 1
        private const val MAX_TARGET_CENTER_DISTANCE_RATIO = 0.25f
    }
}
