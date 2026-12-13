package com.sleepmate.app

import android.graphics.Rect
import com.google.mlkit.vision.face.Face
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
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
 * Validates face boxes and tracks one stable face for a single camera window.
 * A target is selected only after it has appeared consistently; ambiguity or
 * a missed target frame produces UNKNOWN rather than switching to another face.
 */
internal class FaceValidationEngine(
    private val minimumVisibleAreaRatio: Float = 1f
) {
    init {
        require(minimumVisibleAreaRatio in 0.45f..1f) {
            "minimumVisibleAreaRatio must be between 0.45 and 1"
        }
    }
    private data class TrackBox(val left: Int, val top: Int, val right: Int, val bottom: Int) {
        val width: Int get() = right - left
        val height: Int get() = bottom - top
    }

    private data class Track(
        val id: Int,
        var box: TrackBox,
        var hits: Int,
        var missed: Int,
        var lastIndex: Int
    )

    private val tracks = mutableListOf<Track>()
    private var nextTrackId = 1
    private var targetTrackId: Int? = null
    // Once a target has been locked, loss of that track must not silently
    // promote a different person during the same camera session.
    private var targetLockLost = false
    private var lastTrackingDiagnostic: String = "尚无跟踪帧"

    fun trackingDiagnostic(): String = lastTrackingDiagnostic

    fun resetTracking() {
        tracks.clear()
        nextTrackId = 1
        targetTrackId = null
        targetLockLost = false
        lastTrackingDiagnostic = "跟踪状态已重置"
    }

    fun targetIndexForFrame(candidates: List<Face>, acceptedIndexes: Set<Int>): Int? =
        targetIndexForBoxes(candidates.map {
            val box = it.boundingBox
            TrackBox(box.left, box.top, box.right, box.bottom)
        }, acceptedIndexes)

    /**
     * Prefer a face with complete bilateral ML Kit eye contours. If the previously
     * locked face is still detected but temporarily loses complete contours or valid
     * facial order, retain its identity and return no target for that frame. A
     * different complete face must never inherit the existing target lock. When no
     * target is locked, complete-contour candidates take priority over the fallback.
     */
    fun targetMlKitIndexForFrame(
        candidates: List<MlKitFaceBox>,
        acceptedIndexes: Set<Int>,
        poseData: List<MlKitFacePose>,
        requireCompleteContours: Boolean = false
    ): Int? {
        val completeContourIndexes = acceptedIndexes.filterTo(linkedSetOf()) { index ->
            val pose = poseData.getOrNull(index)
            pose != null && pose.leftEyeContour.size >= 6 && pose.rightEyeContour.size >= 6 &&
                pose.uprightOrderValid
        }
        // The experiment may display incomplete faces for diagnosis, but must
        // not create a stable tracking target until both eye contours are present.
        // Keep the default fallback for any existing non-experiment caller.
        val preferredIndexes = when {
            completeContourIndexes.isNotEmpty() -> completeContourIndexes
            requireCompleteContours -> emptySet()
            else -> acceptedIndexes
        }

        val lockedTrack = targetTrackId?.let { id -> tracks.firstOrNull { it.id == id } }
        var lockedTrackNotObserved = false
        if (lockedTrack != null) {
            // Candidate ordering is not identity. Find the locked face again by
            // geometry instead of assuming its previous frame index is unchanged.
            val matchingAccepted = acceptedIndexes.mapNotNull { index ->
                candidates.getOrNull(index)?.let { face ->
                    val box = TrackBox(
                        (if (face.left.isFinite()) face.left else 0f).roundToInt(),
                        (if (face.top.isFinite()) face.top else 0f).roundToInt(),
                        (if (face.right.isFinite()) face.right else 0f).roundToInt(),
                        (if (face.bottom.isFinite()) face.bottom else 0f).roundToInt()
                    )
                    index to overlap(lockedTrack.box, box)
                }
            }.filter { it.second >= MIN_TRACK_IOU }.sortedByDescending { it.second }
            val lockedMatch = matchingAccepted.firstOrNull()?.takeIf {
                matchingAccepted.size == 1 ||
                    it.second - matchingAccepted[1].second >= AMBIGUITY_MARGIN
            }
            if (matchingAccepted.isEmpty()) {
                // A genuinely absent/rejected target is a missed frame. Without
                // advancing this state, an old lock could survive indefinitely and
                // be inherited by a different face appearing later in the same box.
                lockedTrackNotObserved = true
            }
            if (matchingAccepted.size > 1 && lockedMatch == null) {
                // Two current faces are similarly plausible continuations of the
                // locked target. Do not pass this frame into general assignment:
                // that could let a complete-contour competitor inherit the lock.
                lastTrackingDiagnostic = "已锁定目标与多个候选人脸身份不明确；保留原轨迹，本帧拒绝匹配"
                return null
            }
            if (lockedMatch != null && lockedMatch.first !in preferredIndexes) {
                val pose = poseData.getOrNull(lockedMatch.first)
                val contoursIncomplete = pose == null ||
                    pose.leftEyeContour.size < 6 || pose.rightEyeContour.size < 6
                // The same accepted face is still present, but its eye geometry
                // is temporarily unusable. Do not age the track or switch identity.
                lastTrackingDiagnostic = if (contoursIncomplete) {
                    "已锁定目标双眼轮廓暂不完整；保留原轨迹，本帧不推进跟踪"
                } else {
                    "已锁定目标五官方向暂不合格；保留原轨迹，本帧不推进跟踪"
                }
                return null
            }
        }

        val boxes = candidates.map {
            TrackBox(
                (if (it.left.isFinite()) it.left else 0f).roundToInt(),
                (if (it.top.isFinite()) it.top else 0f).roundToInt(),
                (if (it.right.isFinite()) it.right else 0f).roundToInt(),
                (if (it.bottom.isFinite()) it.bottom else 0f).roundToInt()
            )
        }
        if (preferredIndexes.isEmpty()) {
            if (lockedTrack != null && lockedTrackNotObserved) {
                // Advance the locked track's miss counter. Two consecutive
                // absent/rejected frames permanently invalidate this session lock.
                return targetIndexForBoxes(boxes, emptySet())
            }
            lastTrackingDiagnostic = if (acceptedIndexes.isEmpty()) "无合格人脸" else "无完整双眼轮廓"
            return null
        }
        return targetIndexForBoxes(boxes, preferredIndexes)
    }

    private fun targetIndexForBoxes(boxes: List<TrackBox>, acceptedIndexes: Set<Int>): Int? {
        val eligible = acceptedIndexes.mapNotNull { index ->
            boxes.getOrNull(index)?.let { index to it }
        }
        // Snapshot every old box before changing tracks. All assignment and
        // ambiguity decisions in this frame must use the same prior-frame state.
        val previousBoxes = tracks.associate { it.id to it.box }
        val lockedIdBeforeFrame = targetTrackId
        val previousLockedBox = lockedIdBeforeFrame?.let { previousBoxes[it] }

        // Propose globally, without allowing an early track to consume a face.
        val proposals = tracks.map { track ->
            val options = eligible
                .map { it.first to overlap(previousBoxes.getValue(track.id), it.second) }
                .filter { it.second >= MIN_TRACK_IOU }
                .sortedByDescending { it.second }
            val unambiguous = options.isNotEmpty() &&
                (options.size == 1 || options[0].second - options[1].second >= AMBIGUITY_MARGIN)
            track to options.takeIf { unambiguous }?.firstOrNull()?.first
        }
        val claimsByFace = proposals.mapNotNull { (track, index) ->
            index?.let { it to track }
        }.groupBy({ it.first }, { it.second })
        val conflictedFaces = claimsByFace.filterValues { it.size > 1 }.keys

        // Also reject pairwise crossing/overlapping assignments: two tracks must
        // not exchange identities merely because each independently prefers the
        // other track's former location.
        val proposedAssignments = proposals.mapNotNull { (track, index) ->
            index?.takeUnless { it in conflictedFaces }?.let {
                Triple(track, it, previousBoxes.getValue(track.id))
            }
        }
        val crossingTrackIds = mutableSetOf<Int>()
        for (i in proposedAssignments.indices) {
            for (j in i + 1 until proposedAssignments.size) {
                val first = proposedAssignments[i]
                val second = proposedAssignments[j]
                val oldOverlap = overlap(first.third, second.third)
                val newOverlap = overlap(boxes[first.second], boxes[second.second])
                val swapped = overlap(first.third, boxes[second.second]) >= MIN_TRACK_IOU &&
                    overlap(second.third, boxes[first.second]) >= MIN_TRACK_IOU
                if (swapped || (oldOverlap < COMPETING_IOU && newOverlap >= COMPETING_IOU)) {
                    crossingTrackIds += first.first.id
                    crossingTrackIds += second.first.id
                }
            }
        }

        val used = mutableSetOf<Int>()
        for ((track, proposedIndex) in proposals) {
            val index = proposedIndex?.takeUnless {
                it in conflictedFaces || track.id in crossingTrackIds
            }
            if (index != null) {
                track.box = boxes[index]
                track.hits++
                track.missed = 0
                track.lastIndex = index
                used += index
            } else {
                // Stable acquisition requires consecutive usable matches. Keep the
                // geometric track briefly for identity continuity, but never let a
                // pre-miss hit count combine with post-miss frames to acquire a lock.
                track.missed++
                track.hits = 0
                track.lastIndex = -1
            }
        }

        // Unmatched candidates near any prior track remain ambiguous. Do not
        // spawn duplicate identities from them, even if the old track is now
        // one miss older or its current box has already moved.
        val claimedByExistingTrack = eligible
            .filter { (index, box) ->
                index !in used && previousBoxes.values.any { oldBox ->
                    overlap(oldBox, box) >= MIN_TRACK_IOU
                }
            }
            .mapTo(mutableSetOf()) { it.first }
        tracks.removeAll { it.missed > MAX_MISSED_FRAMES }
        for ((index, box) in eligible) {
            if (index in used || index in claimedByExistingTrack) continue
            tracks += Track(nextTrackId++, box, 1, 0, index)
        }

        val lockedId = targetTrackId
        if (lockedId != null) {
            val target = tracks.firstOrNull { it.id == lockedId } ?: return null.also {
                targetTrackId = null
                targetLockLost = true
                lastTrackingDiagnostic = "原锁定目标轨迹已丢失；等待当前监测窗口重置"
            }
            if (target.missed != 0 || target.lastIndex < 0) {
                lastTrackingDiagnostic = "已锁定轨迹本帧未匹配（missed=${target.missed}）"
                return null
            }
            val comparisonBox = previousLockedBox ?: target.box
            val competitors = eligible.filter { it.first != target.lastIndex }
                .map { overlap(comparisonBox, it.second) }
                .filter { it >= COMPETING_IOU }
            if (competitors.isNotEmpty()) {
                lastTrackingDiagnostic = "目标框存在竞争候选（IoU≥${COMPETING_IOU}）"
                return null
            }
            lastTrackingDiagnostic = "已锁定轨迹命中（Face ${target.lastIndex + 1}，hits=${target.hits}）"
            return target.lastIndex
        }

        if (targetLockLost) {
            lastTrackingDiagnostic = "原锁定目标已丢失；禁止自动切换到其他人脸"
            return null
        }

        val stable = tracks.filter { it.hits >= REQUIRED_STABLE_HITS && it.missed == 0 }
            .sortedByDescending { it.hits }
        if (stable.isEmpty()) {
            val best = tracks.filter { it.missed == 0 }.maxOfOrNull { it.hits } ?: 0
            lastTrackingDiagnostic = "连续命中不足：当前最高 $best/$REQUIRED_STABLE_HITS；需连续稳定命中"
            return null
        }
        if (stable.size > 1 && stable[0].hits - stable[1].hits < STABLE_TRACK_MARGIN) {
            lastTrackingDiagnostic = "多个稳定轨迹竞争：第一/第二命中差=${stable[0].hits - stable[1].hits}，要求≥$STABLE_TRACK_MARGIN"
            return null
        }
        targetTrackId = stable[0].id
        lastTrackingDiagnostic = "达到稳定锁定条件（hits=${stable[0].hits}）"
        return stable[0].lastIndex.takeIf { it >= 0 }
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

    fun validateFrameDetailed(candidates: List<Face>, frameWidth: Int, frameHeight: Int): FaceFrameValidation {
        if (candidates.isEmpty()) return FaceFrameValidation(emptySet(), emptyList())
        val accepted = linkedSetOf<Int>()
        val reports = candidates.mapIndexed { index, face ->
            val box = face.boundingBox
            val width = box.width()
            val height = box.height()
            val ratio = if (frameWidth > 0) width.toFloat() / frameWidth else null
            val centerX = (box.left.toLong() + box.right.toLong()) / 2L
            val centerY = (box.top.toLong() + box.bottom.toLong()) / 2L
            val centerInside = centerX >= 0L && centerX < frameWidth.toLong() &&
                centerY >= 0L && centerY < frameHeight.toLong()
            val boxArea = width.toLong() * height.toLong()
            val visibleWidth = max(0, min(frameWidth, box.right) - max(0, box.left))
            val visibleHeight = max(0, min(frameHeight, box.bottom) - max(0, box.top))
            val visibleArea = visibleWidth.toLong() * visibleHeight.toLong()
            val visibleRatio = if (boxArea > 0L) visibleArea.toFloat() / boxArea.toFloat() else 0f
            // The default 100% requirement preserves production's strict boundary behavior
            // (including its original 1px allowance). The experiment can accept partial crops.
            val boundaryAccepted = if (minimumVisibleAreaRatio >= 1f) {
                box.left >= -1 && box.top >= -1 &&
                    box.right <= frameWidth + 1 && box.bottom <= frameHeight + 1
            } else {
                visibleRatio >= minimumVisibleAreaRatio
            }
            val reason = when {
                frameWidth <= 0 || frameHeight <= 0 -> "invalid_frame_dimensions"
                width <= 0 || height <= 0 -> "invalid_face_bounds"
                box.right <= 0 || box.bottom <= 0 || box.left >= frameWidth || box.top >= frameHeight -> "face_bounds_outside_image"
                !boundaryAccepted -> "face_bounds_exceed_image"
                ratio == null || ratio < MIN_FACE_WIDTH_RATIO -> "face_too_small"
                else -> null
            }
            if (reason == null) accepted += index
            FaceCandidateValidation(index, reason == null, reason, ratio)
        }
        return FaceFrameValidation(accepted, reports)
    }

    private fun overlap(a: TrackBox, b: TrackBox): Float {
        val left = max(a.left, b.left)
        val top = max(a.top, b.top)
        val right = min(a.right, b.right)
        val bottom = min(a.bottom, b.bottom)
        val intersection = max(0, right - left) * max(0, bottom - top)
        val union = a.width * a.height + b.width * b.height - intersection
        return if (union > 0) intersection.toFloat() / union else 0f
    }

    companion object {
        private const val MIN_FACE_WIDTH_RATIO = 0.05f
        private const val MIN_TRACK_IOU = 0.20f
        private const val COMPETING_IOU = 0.35f
        private const val AMBIGUITY_MARGIN = 0.10f
        private const val REQUIRED_STABLE_HITS = 3
        private const val STABLE_TRACK_MARGIN = 2
        private const val MAX_MISSED_FRAMES = 1
    }
}
