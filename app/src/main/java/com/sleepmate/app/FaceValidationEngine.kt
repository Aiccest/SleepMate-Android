package com.sleepmate.app

import com.google.mlkit.vision.face.Face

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
 * Minimal ML Kit face-box validation. Eye state is evaluated separately from
 * the same Face instance by ProtectionService.
 */
internal class FaceValidationEngine {

    fun diagnosticSnapshot(candidates: List<Face>, frameWidth: Int, frameHeight: Int): String {
        if (candidates.isEmpty()) return "candidates=0"
        return candidates.take(4).mapIndexed { index, face ->
            val box = face.boundingBox
            val ratio = if (frameWidth > 0) box.width().toFloat() / frameWidth else null
            "face$index{box=[${box.left},${box.top},${box.right},${box.bottom}]," +
                "size=${box.width()}x${box.height()},widthPct=${ratio?.let { String.format(java.util.Locale.US, "%.2f", it * 100f) } ?: "n/a"}}"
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
        val accepted = linkedSetOf<Int>()
        val reports = candidates.mapIndexed { index, face ->
            val box = face.boundingBox
            val width = box.width()
            val height = box.height()
            val ratio = if (frameWidth > 0) width.toFloat() / frameWidth else null
            val reason = when {
                frameWidth <= 0 || frameHeight <= 0 -> "invalid_frame_dimensions"
                width <= 0 || height <= 0 -> "invalid_face_bounds"
                // Reject boxes substantially outside the ML Kit input-image coordinate space.
                box.right <= 0 || box.bottom <= 0 || box.left >= frameWidth || box.top >= frameHeight ->
                    "face_bounds_outside_image"
                box.left < -1 || box.top < -1 || box.right > frameWidth + 1 || box.bottom > frameHeight + 1 ->
                    "face_bounds_exceed_image"
                ratio == null || ratio < MIN_FACE_WIDTH_RATIO -> "face_too_small"
                else -> null
            }
            if (reason == null) accepted += index
            FaceCandidateValidation(index, reason == null, reason, ratio)
        }
        return FaceFrameValidation(accepted, reports)
    }

    companion object {
        private const val MIN_FACE_WIDTH_RATIO = 0.05f
    }
}
