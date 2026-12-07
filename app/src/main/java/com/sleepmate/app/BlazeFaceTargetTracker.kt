package com.sleepmate.app

import kotlin.math.max
import kotlin.math.min

internal data class BlazeFaceCandidateValidation(
    val index: Int,
    val accepted: Boolean,
    val rejectionReason: String?
)

/** ML Kit-style frame validation and stable-face tracking for BlazeFace boxes. */
internal class BlazeFaceTargetTracker {
    private data class Box(val left: Float, val top: Float, val right: Float, val bottom: Float)
    private data class Track(
        val id: Int, var box: Box, var hits: Int, var missed: Int, var lastIndex: Int
    )
    private val tracks = mutableListOf<Track>()
    private var nextTrackId = 1
    private var targetTrackId: Int? = null

    fun validateFrame(faces: List<MediaPipeFaceBox>, frameWidth: Int, frameHeight: Int) =
        faces.mapIndexed { index, face ->
            val width = face.right - face.left
            val height = face.bottom - face.top
            val widthRatio = if (frameWidth > 0) width / frameWidth.toFloat() else 0f
            val visibleRatio = faceVisibleAreaRatio(face, frameWidth, frameHeight)
            val reason = when {
                frameWidth <= 0 || frameHeight <= 0 -> "画面尺寸无效"
                !face.left.isFinite() || !face.top.isFinite() ||
                    !face.right.isFinite() || !face.bottom.isFinite() ||
                    width <= 0f || height <= 0f -> "人脸框无效"
                face.right <= 0f || face.bottom <= 0f ||
                    face.left >= frameWidth || face.top >= frameHeight -> "人脸框完全位于画面外"
                widthRatio < MIN_FACE_WIDTH_RATIO -> "人脸框宽度不足5%"
                visibleRatio < MIN_VISIBLE_AREA_RATIO -> "画面内可见面积不足45%"
                else -> null
            }
            BlazeFaceCandidateValidation(index, reason == null, reason)
        }

    fun targetIndexForFrame(candidates: List<MediaPipeFaceBox>, acceptedIndexes: Set<Int>): Int? {
        val eligible = acceptedIndexes.mapNotNull { index ->
            candidates.getOrNull(index)?.let { index to Box(it.left, it.top, it.right, it.bottom) }
        }
        val used = mutableSetOf<Int>()
        for (track in tracks) {
            val options = eligible.filter { it.first !in used }
                .map { it.first to overlap(track.box, it.second) }
                .filter { it.second >= MIN_TRACK_IOU }
                .sortedByDescending { it.second }
            if (options.isNotEmpty() &&
                (options.size == 1 || options[0].second - options[1].second >= AMBIGUITY_MARGIN)
            ) {
                val index = options[0].first
                track.box = eligible.first { it.first == index }.second
                track.hits++
                track.missed = 0
                track.lastIndex = index
                used += index
            } else {
                track.missed++
                track.lastIndex = -1
            }
        }
        tracks.removeAll { it.missed > MAX_MISSED_FRAMES }
        for ((index, box) in eligible) {
            if (index !in used) tracks += Track(nextTrackId++, box, 1, 0, index)
        }

        val lockedId = targetTrackId
        if (lockedId != null) {
            val target = tracks.firstOrNull { it.id == lockedId } ?: run {
                targetTrackId = null
                return null
            }
            if (target.missed != 0 || target.lastIndex < 0) return null
            val competitors = eligible.filter { it.first != target.lastIndex }
                .map { overlap(target.box, it.second) }
                .filter { it >= COMPETING_IOU }
            if (competitors.isNotEmpty()) return null
            return target.lastIndex
        }

        val stable = tracks.filter { it.hits >= REQUIRED_STABLE_HITS && it.missed == 0 }
            .sortedByDescending { it.hits }
        if (stable.isEmpty()) return null
        if (stable.size > 1 && stable[0].hits - stable[1].hits < STABLE_TRACK_MARGIN) return null
        targetTrackId = stable[0].id
        return stable[0].lastIndex.takeIf { it >= 0 }
    }

    private fun overlap(a: Box, b: Box): Float {
        val left = max(a.left, b.left)
        val top = max(a.top, b.top)
        val right = min(a.right, b.right)
        val bottom = min(a.bottom, b.bottom)
        val intersection = max(0f, right - left) * max(0f, bottom - top)
        val areaA = max(0f, a.right - a.left) * max(0f, a.bottom - a.top)
        val areaB = max(0f, b.right - b.left) * max(0f, b.bottom - b.top)
        val union = areaA + areaB - intersection
        return if (union > 1e-6f) intersection / union else 0f
    }

    companion object {
        private const val MIN_FACE_WIDTH_RATIO = 0.05f
        private const val MIN_VISIBLE_AREA_RATIO = 0.45f
        private const val MIN_TRACK_IOU = 0.20f
        private const val COMPETING_IOU = 0.35f
        private const val AMBIGUITY_MARGIN = 0.10f
        private const val REQUIRED_STABLE_HITS = 3
        private const val STABLE_TRACK_MARGIN = 2
        private const val MAX_MISSED_FRAMES = 1
    }
}
