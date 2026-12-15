package com.sleepmate.app

import com.google.mlkit.vision.face.Face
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

    // Sleep monitoring needs one stable subject, not a general multi-person tracker.
    // Keep only one pending candidate before lock and one locked bounding box afterward.
    private var pendingBox: TrackBox? = null
    private var pendingHits = 0
    private var lockedBox: TrackBox? = null
    private var lockedMisses = 0
    private var targetLockLost = false
    // Remains true throughout the three-frame reacquisition gate, so rejected
    // but visible competing faces are checked on every candidate frame.
    private var targetReacquisitionInProgress = false
    private var targetTrackingGeneration = 0L
    private var lastTrackingDiagnostic: String = "尚无跟踪帧"

    fun trackingDiagnostic(): String = lastTrackingDiagnostic

    fun isTargetLockLost(): Boolean = targetLockLost

    fun trackingGeneration(): Long = targetTrackingGeneration

    /**
     * A technical failure is not a NO_FACE frame, but it breaks any pending
     * consecutive-hit sequence. Keep an already locked target and its miss
     * tolerance intact; only an unconfirmed initial/reacquisition candidate
     * must start its stability gate again.
     */
    fun onTechnicalFailure() {
        if (lockedBox == null) {
            pendingBox = null
            pendingHits = 0
            lastTrackingDiagnostic = if (targetReacquisitionInProgress || targetLockLost) {
                "目标重新获取被技术失败中断；等待重新开始连续稳定确认"
            } else {
                "初始目标确认被技术失败中断；等待重新开始连续稳定确认"
            }
        } else {
            // A failed frame is an observation gap, not evidence that the
            // locked target is still absent. Break the consecutive-miss run
            // without changing the target or its evidence generation.
            lockedMisses = 0
            lastTrackingDiagnostic = "已锁定目标跟踪被技术失败中断；保留目标并重新观察"
        }
    }

    fun resetTracking() {
        targetTrackingGeneration++
        pendingBox = null
        pendingHits = 0
        lockedBox = null
        lockedMisses = 0
        targetLockLost = false
        targetReacquisitionInProgress = false
        lastTrackingDiagnostic = "跟踪状态已重置"
    }

    fun targetIndexForFrame(candidates: List<Face>, acceptedIndexes: Set<Int>): Int? =
        targetIndexForBoxes(candidates.map {
            val box = it.boundingBox
            TrackBox(box.left, box.top, box.right, box.bottom)
        }, acceptedIndexes)

    /**
     * Select one validated face by bounding-box continuity. Eye contours and
     * landmark order are deliberately excluded from identity selection; missing
     * eye probabilities are classified as UNKNOWN by the shared core.
     */
    @Suppress("UNUSED_PARAMETER")
    fun targetMlKitIndexForFrame(
        candidates: List<MlKitFaceBox>,
        acceptedIndexes: Set<Int>,
        poseData: List<MlKitFacePose>,
        requireCompleteContours: Boolean = false,
        reacquisitionAmbiguousIndexes: Set<Int> = emptySet()
    ): Int? {
        val finiteAcceptedIndexes = acceptedIndexes.filter { index ->
            candidates.getOrNull(index)?.let { face ->
                face.left.isFinite() && face.top.isFinite() &&
                    face.right.isFinite() && face.bottom.isFinite()
            } == true
        }.toSet()
        val boxes = candidates.map {
            TrackBox(
                (if (it.left.isFinite()) it.left else 0f).roundToInt(),
                (if (it.top.isFinite()) it.top else 0f).roundToInt(),
                (if (it.right.isFinite()) it.right else 0f).roundToInt(),
                (if (it.bottom.isFinite()) it.bottom else 0f).roundToInt()
            )
        }
        return targetIndexForBoxes(
            boxes,
            finiteAcceptedIndexes,
            reacquisitionAmbiguousIndexes
        )
    }

    private fun targetIndexForBoxes(
        boxes: List<TrackBox>,
        acceptedIndexes: Set<Int>,
        reacquisitionAmbiguousIndexes: Set<Int> = emptySet()
    ): Int? {
        val eligible = acceptedIndexes.mapNotNull { index ->
            boxes.getOrNull(index)?.takeIf {
                it.width > 0 && it.height > 0
            }?.let { index to it }
        }

        if (targetLockLost) {
            // Losing the old box must not permanently disable recognition. A new
            // target may be acquired only from a single accepted face, and it must
            // pass the same three-consecutive-frame stability gate as initial lock.
            // Multi-face scenes remain ambiguous and cannot trigger reacquisition.
            if (eligible.size != 1 || reacquisitionAmbiguousIndexes.isNotEmpty()) {
                lastTrackingDiagnostic = when {
                    eligible.size > 1 -> "原锁定目标已丢失；当前存在多张合格人脸，拒绝重新锁定"
                    reacquisitionAmbiguousIndexes.isNotEmpty() ->
                        "原锁定目标已丢失；画面仍有未通过门槛但几何有效的人脸，暂缓重新锁定"
                    else -> "原锁定目标已丢失；等待单一合格人脸重新出现"
                }
                return null
            }
            targetLockLost = false
            targetReacquisitionInProgress = true
            lockedBox = null
            lockedMisses = 0
            pendingBox = null
            pendingHits = 0
            lastTrackingDiagnostic = "原锁定目标已丢失；单一人脸重新获取中"
        }

        val currentLockedBox = lockedBox
        if (currentLockedBox != null) {
            // Keep the stronger threshold for selecting a continuation, but
            // use the more tolerant acquisition threshold to detect plausible
            // competing boxes. A second face just below 0.35 must not be ignored
            // when another face barely clears 0.35.
            val plausibleMatches = eligible
                .map { it.first to overlap(currentLockedBox, it.second) }
                .filter { it.second >= MIN_TRACK_IOU }
                .sortedByDescending { it.second }
            val matches = plausibleMatches.filter { it.second >= MIN_LOCKED_TRACK_IOU }

            // A rejected-but-visible face can also be a plausible competitor.
            // Distant rejected detections remain irrelevant; near-threshold
            // overlaps are enough to make an otherwise unique strong match
            // ambiguous.
            val rejectedCompetitors = reacquisitionAmbiguousIndexes.mapNotNull { index ->
                boxes.getOrNull(index)?.takeIf { box ->
                    box.width > 0 && box.height > 0 &&
                        overlap(currentLockedBox, box) >= MIN_TRACK_IOU
                }
            }

            // A single-subject monitor must not guess when multiple accepted
            // faces match the locked box, or when a rejected visible face could
            // be the old target competing with the sole accepted match.
            // Treat the frame like a miss and emit UNKNOWN.
            if (plausibleMatches.size > 1 || (matches.size == 1 && rejectedCompetitors.isNotEmpty())) {
                lockedMisses++
                if (lockedMisses > MAX_LOCKED_MISSES) {
                    lockedBox = null
                    targetLockLost = true
                    targetTrackingGeneration++
                    lastTrackingDiagnostic = "原锁定目标连续丢失或匹配存在歧义；等待单一合格人脸稳定重新获取"
                } else {
                    lastTrackingDiagnostic = "已锁定目标匹配存在歧义；本帧不选择人脸（missed=$lockedMisses）"
                }
                return null
            }

            val best = matches.singleOrNull()
            if (best == null) {
                lockedMisses++
                if (lockedMisses > MAX_LOCKED_MISSES) {
                    lockedBox = null
                    targetLockLost = true
                    targetTrackingGeneration++
                    lastTrackingDiagnostic = "原锁定目标连续丢失；等待单一合格人脸稳定重新获取"
                } else {
                    lastTrackingDiagnostic = "已锁定目标本帧未能匹配（missed=$lockedMisses）"
                }
                return null
            }

            lockedBox = boxes[best.first]
            lockedMisses = 0
            lastTrackingDiagnostic = "单目标轨迹命中（Face ${best.first + 1}）"
            return best.first
        }

        // During reacquisition, keep checking rejected-but-visible competitors
        // until the returning target has passed all three stable-hit frames.
        // The ambiguity gate must not disappear after the first candidate frame.
        if (targetReacquisitionInProgress && reacquisitionAmbiguousIndexes.isNotEmpty()) {
            pendingBox = null
            pendingHits = 0
            lastTrackingDiagnostic = "目标重新获取中出现未通过门槛但仍可见的竞争人脸；重新开始稳定确认"
            return null
        }

        // Before lock, refuse multi-face scenes rather than maintaining several
        // competing tracks and trying to infer which person should win.
        if (eligible.size != 1) {
            pendingBox = null
            pendingHits = 0
            lastTrackingDiagnostic = if (eligible.isEmpty()) {
                "无合格人脸"
            } else {
                "初始锁定阶段检测到多张人脸；等待单一目标"
            }
            return null
        }

        val (index, candidateBox) = eligible.single()
        val previousPending = pendingBox
        if (previousPending != null && overlap(previousPending, candidateBox) >= MIN_TRACK_IOU) {
            pendingHits++
        } else {
            pendingBox = candidateBox
            pendingHits = 1
        }
        pendingBox = candidateBox

        if (pendingHits < REQUIRED_STABLE_HITS) {
            lastTrackingDiagnostic = "单一目标连续命中不足：$pendingHits/$REQUIRED_STABLE_HITS"
            return null
        }

        // Start a fresh evidence epoch only when a subject is actually locked.
        // Pre-lock UNKNOWN frames must not affect this subject's awake ratio.
        targetTrackingGeneration++
        targetReacquisitionInProgress = false
        lockedBox = candidateBox
        lockedMisses = 0
        pendingBox = null
        pendingHits = 0
        lastTrackingDiagnostic = "单一目标连续命中，已锁定（Face ${index + 1}）"
        return index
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

    /**
     * During reacquisition, visible detections rejected only by target-size or strict
     * frame-boundary gates still indicate a possible competing person. Ignore invalid
     * geometry and boxes wholly outside the image; they cannot establish competition.
     */
    fun reacquisitionAmbiguousIndexes(
        candidates: List<MlKitFaceBox>,
        validation: FaceFrameValidation,
        frameWidth: Int,
        frameHeight: Int
    ): Set<Int> = validation.candidates.asSequence()
        .filter { report ->
            if (report.accepted) return@filter false
            val isPlausibleRejection = when (report.rejectionReason) {
                "face_too_small", "face_bounds_exceed_image" -> true
                else -> false
            }
            if (!isPlausibleRejection) return@filter false
            candidates.getOrNull(report.index)?.let { face ->
                face.left.isFinite() && face.top.isFinite() &&
                    face.right.isFinite() && face.bottom.isFinite() &&
                    face.right > face.left && face.bottom > face.top &&
                    face.right > 0f && face.bottom > 0f &&
                    face.left < frameWidth && face.top < frameHeight
            } == true
        }
        .map { it.index }
        .toSet()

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
        // A locked target is identity-sensitive: reject weak overlaps that
        // could let a differently scaled nearby face inherit the old track.
        // Pending acquisition remains more tolerant of initial box jitter.
        private const val MIN_LOCKED_TRACK_IOU = 0.35f
        private const val MIN_TRACK_IOU = 0.20f
        private const val REQUIRED_STABLE_HITS = 3
        private const val MAX_LOCKED_MISSES = 1
    }
}
