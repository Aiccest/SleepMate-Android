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
 * Applies geometric face admission and selects the only eligible face in the
 * current frame. Identity tracking is deliberately omitted: the sleep monitor
 * needs one usable face, not a multi-person tracker.
 *
 * Evidence generations separate usable single-face observations. One
 * missing/ambiguous frame is tolerated; a second consecutive unusable frame or
 * any technical failure ends the current evidence epoch.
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
    private var targetEvidenceGeneration = 0L
    private var lastSelectionDiagnostic: String = "尚无目标选择帧"

    fun selectionDiagnostic(): String = lastSelectionDiagnostic

    fun evidenceGeneration(): Long = targetEvidenceGeneration

    /** A technical failure breaks continuity but is not counted as a missing-face frame. */
    fun onTechnicalFailure() {
        endCurrentEvidenceEpoch()
        lastSelectionDiagnostic = "检测技术失败；结束当前目标证据段，等待下一张唯一合格人脸"
    }

    fun resetEvidenceState() {
        if (hasCurrentTarget) {
            endCurrentEvidenceEpoch()
        } else {
            consecutiveUnusableFrames = 0
            targetEvidenceGeneration++
        }
        lastSelectionDiagnostic = "目标证据状态已重置"
    }

    /**
     * Use a target only when exactly one accepted, finite, non-degenerate face
     * exists in this frame. No IoU matching, candidate-order tracking, or
     * multi-face identity arbitration is performed.
     */
    fun targetMlKitIndexForFrame(
        candidates: List<MlKitFaceBox>,
        acceptedIndexes: Set<Int>
    ): Int? {
        val eligibleIndexes = acceptedIndexes.filter { index ->
            candidates.getOrNull(index)?.let { face ->
                face.left.isFinite() && face.top.isFinite() &&
                    face.right.isFinite() && face.bottom.isFinite() &&
                    face.right > face.left && face.bottom > face.top
            } == true
        }
        val targetIndex = eligibleIndexes.singleOrNull()
        if (targetIndex == null) {
            if (hasCurrentTarget) {
                consecutiveUnusableFrames++
                if (consecutiveUnusableFrames > MAX_UNUSABLE_FRAMES) endCurrentEvidenceEpoch()
            }
            lastSelectionDiagnostic = if (eligibleIndexes.size > 1) {
                "当前帧存在多张合格人脸；不选择目标"
            } else {
                "当前帧没有合格人脸"
            }
            return null
        }

        if (!hasCurrentTarget) {
            targetEvidenceGeneration++
            hasCurrentTarget = true
        }
        consecutiveUnusableFrames = 0
        lastSelectionDiagnostic = "当前帧唯一合格人脸（Face ${targetIndex + 1}）"
        return targetIndex
    }

    private fun endCurrentEvidenceEpoch() {
        if (hasCurrentTarget) {
            hasCurrentTarget = false
            consecutiveUnusableFrames = 0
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
    }
}
