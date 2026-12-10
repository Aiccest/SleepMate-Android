package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.RectF
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.io.Closeable
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs

internal const val LIVE_ROLL_RECOVERY_THRESHOLD_DEGREES = 35f
internal const val LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS = 6

internal data class LiveDetectionCandidate(
    val faces: List<Face>,
    val rotationDegrees: Int,
    val sourceWidth: Int,
    val sourceHeight: Int,
    val validation: FaceFrameValidation,
    val mappedBoxes: List<Rect>,
    val eligibleCompletePairCount: Int,
    val minimumEligibleRoll: Float,
    val qualityScore: Long
) {
    val hasEligibleCompletePair: Boolean get() = eligibleCompletePairCount > 0
    val isRecovered: Boolean get() =
        hasEligibleCompletePair && minimumEligibleRoll < LIVE_ROLL_RECOVERY_THRESHOLD_DEGREES
}

internal fun normalizeLiveRoll(degrees: Float): Float {
    val normalized = ((degrees % 360f) + 540f) % 360f - 180f
    return normalized
}

internal fun mapLivePointToOriginal(
    x: Float,
    y: Float,
    rotationDegrees: Int,
    sourceWidth: Int,
    sourceHeight: Int
): Pair<Float, Float> = when (((rotationDegrees % 360) + 360) % 360) {
    90 -> y to (sourceHeight - x)
    180 -> (sourceWidth - x) to (sourceHeight - y)
    270 -> (sourceWidth - y) to x
    else -> x to y
}

internal fun mapLiveRectToOriginal(
    rect: android.graphics.Rect,
    rotationDegrees: Int,
    sourceWidth: Int,
    sourceHeight: Int
): Rect {
    val corners = listOf(
        rect.left.toFloat() to rect.top.toFloat(),
        rect.right.toFloat() to rect.top.toFloat(),
        rect.left.toFloat() to rect.bottom.toFloat(),
        rect.right.toFloat() to rect.bottom.toFloat()
    ).map { mapLivePointToOriginal(it.first, it.second, rotationDegrees, sourceWidth, sourceHeight) }
    return Rect(
        corners.minOf { it.first }.toInt().coerceIn(0, sourceWidth),
        corners.minOf { it.second }.toInt().coerceIn(0, sourceHeight),
        corners.maxOf { it.first }.toInt().coerceIn(0, sourceWidth),
        corners.maxOf { it.second }.toInt().coerceIn(0, sourceHeight)
    )
}

internal fun createLiveDetectionCandidate(
    faces: List<Face>,
    rotationDegrees: Int,
    sourceWidth: Int,
    sourceHeight: Int,
    validationEngine: FaceValidationEngine
): LiveDetectionCandidate {
    val normalizedRotation = ((rotationDegrees % 360) + 360) % 360
    val frameWidth = if (normalizedRotation == 90 || normalizedRotation == 270) sourceHeight else sourceWidth
    val frameHeight = if (normalizedRotation == 90 || normalizedRotation == 270) sourceWidth else sourceHeight
    val validation = validationEngine.validateFrameDetailed(faces, frameWidth, frameHeight)
    val eligibleComplete = validation.acceptedIndexes.count { index ->
        val face = faces[index]
        face.getContour(com.google.mlkit.vision.face.FaceContour.LEFT_EYE)?.points.orEmpty().size >= LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            face.getContour(com.google.mlkit.vision.face.FaceContour.RIGHT_EYE)?.points.orEmpty().size >= LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS
    }
    val completePairCount = faces.count { face ->
        face.getContour(com.google.mlkit.vision.face.FaceContour.LEFT_EYE)?.points.orEmpty().size >= LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            face.getContour(com.google.mlkit.vision.face.FaceContour.RIGHT_EYE)?.points.orEmpty().size >= LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS
    }
    val eligibleRolls = validation.acceptedIndexes.mapNotNull { index ->
        val face = faces[index]
        val hasPair =
            face.getContour(com.google.mlkit.vision.face.FaceContour.LEFT_EYE)?.points.orEmpty().size >= LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            face.getContour(com.google.mlkit.vision.face.FaceContour.RIGHT_EYE)?.points.orEmpty().size >= LIVE_MIN_COMPLETE_EYE_CONTOUR_POINTS
        if (hasPair) kotlin.math.abs(normalizeLiveRoll(face.headEulerAngleZ)) else null
    }
    val minimumRoll = eligibleRolls.minOrNull() ?: Float.POSITIVE_INFINITY
    val contourPoints = faces.sumOf { face ->
        face.getContour(com.google.mlkit.vision.face.FaceContour.LEFT_EYE)?.points.orEmpty().size +
            face.getContour(com.google.mlkit.vision.face.FaceContour.RIGHT_EYE)?.points.orEmpty().size
    }
    val uprightScore = if (minimumRoll.isFinite()) ((180f - minimumRoll).coerceAtLeast(0f) * 1000f).toLong() else 0L
    val score = eligibleComplete * 1_000_000L +
        validation.acceptedIndexes.size * 100_000L +
        completePairCount * 10_000L +
        faces.size * 1_000L + uprightScore + contourPoints
    val mappedBoxes = faces.map { face ->
        mapLiveRectToOriginal(face.boundingBox, normalizedRotation, sourceWidth, sourceHeight)
    }
    return LiveDetectionCandidate(
        faces, normalizedRotation, sourceWidth, sourceHeight, validation,
        mappedBoxes, eligibleComplete, minimumRoll, score
    )
}



/**
 * ML Kit live detector used by the recognition experiment.
 *
 * The first pass consumes the original ImageProxy.mediaImage with CameraX's
 * rotationDegrees. Only when the first pass lacks an eligible complete
 * bilateral eye-contour pair, or has a strong in-frame roll, does it request
 * an upright bitmap and retry 90/270/180-degree pixel rotations.
 *
 * Recovered Face objects remain in their detector-input coordinates. The
 * candidate carries the selected rotation and maps its boxes back to the
 * upright source frame; eye contours are transformed by the same mapping
 * when rendered or cropped.
 */
internal data class MlKitDetectionRun(
    val candidate: LiveDetectionCandidate,
    val recoveryInfo: String,
    val initialFaceCount: Int,
    val recoveryAttempts: Int,
    val elapsedNanos: Long
)

internal class MlKitFaceDetector(context: Context) : Closeable {
    private val detector: FaceDetector
    private val lastRecoveryNanos = AtomicLong(0L)

    init {
        detector = FaceDetection.getClient(
            FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                .build()
        )
    }

    /**
     * Build-776 input path: convert the CameraX frame to an upright Bitmap first,
     * then give that exact pixel orientation to ML Kit. If the first pass lacks
     * a validated bilateral contour pair or reports a large roll, retry rotated
     * copies of the same upright frame in 90/270/180 order.
     */
    fun detect(
        sourceWidth: Int,
        sourceHeight: Int,
        validationEngine: FaceValidationEngine,
        createUprightBitmap: () -> Bitmap
    ): MlKitDetectionRun {
        val started = System.nanoTime()
        val errors = mutableListOf<String>()
        var uprightBitmap: Bitmap? = null
        var firstFaces: List<Face> = emptyList()
        try {
            uprightBitmap = createUprightBitmap()
            firstFaces = try {
                Tasks.await(
                    detector.process(InputImage.fromBitmap(uprightBitmap, 0)),
                    3,
                    TimeUnit.SECONDS
                )
            } catch (error: Exception) {
                errors += "正向Bitmap首轮：${error.javaClass.simpleName}"
                emptyList()
            }

            val first = createLiveDetectionCandidate(
                firstFaces, 0, sourceWidth, sourceHeight, validationEngine
            )
            val needsRecovery = !first.hasEligibleCompletePair ||
                first.minimumEligibleRoll >= LIVE_ROLL_RECOVERY_THRESHOLD_DEGREES
            if (!needsRecovery) {
                return MlKitDetectionRun(
                    first,
                    "正向Bitmap首轮已有合格双眼轮廓且 roll < 35°，不启动旋转恢复",
                    firstFaces.size,
                    0,
                    System.nanoTime() - started
                )
            }

            val now = System.nanoTime()
            val previous = lastRecoveryNanos.get()
            if (now - previous < 700_000_000L ||
                !lastRecoveryNanos.compareAndSet(previous, now)
            ) {
                return MlKitDetectionRun(
                    first,
                    "正向Bitmap首轮未满足双眼/姿态条件；旋转恢复限频中，保留首轮结果",
                    firstFaces.size,
                    0,
                    System.nanoTime() - started
                )
            }

            var best = first
            var attempts = 0
            for (degrees in intArrayOf(90, 270, 180)) {
                var rotated: Bitmap? = null
                try {
                    val matrix = Matrix().apply { setRotate(degrees.toFloat()) }
                    val bounds = RectF(
                        0f, 0f,
                        uprightBitmap.width.toFloat(),
                        uprightBitmap.height.toFloat()
                    )
                    matrix.mapRect(bounds)
                    matrix.postTranslate(-bounds.left, -bounds.top)
                    rotated = Bitmap.createBitmap(
                        uprightBitmap, 0, 0, uprightBitmap.width, uprightBitmap.height,
                        matrix, true
                    )
                    attempts++
                    val faces = Tasks.await(
                        detector.process(InputImage.fromBitmap(rotated, 0)),
                        3,
                        TimeUnit.SECONDS
                    )
                    val candidate = createLiveDetectionCandidate(
                        faces, degrees, sourceWidth, sourceHeight, validationEngine
                    )
                    if (candidate.qualityScore > best.qualityScore) best = candidate
                    if (candidate.isRecovered) {
                        best = candidate
                        break
                    }
                } catch (error: Exception) {
                    errors += "${degrees}°：${error.javaClass.simpleName}"
                } catch (_: OutOfMemoryError) {
                    errors += "${degrees}°恢复帧内存不足"
                    break
                } finally {
                    rotated?.takeIf { it !== uprightBitmap && !it.isRecycled }?.recycle()
                }
            }

            val reason = if (best.isRecovered) {
                "正向Bitmap首轮未满足双眼/姿态条件；旋转尝试后找到合格双眼且 roll < 35°"
            } else {
                "已按90°/270°/180°尝试恢复；未找到 roll < 35° 的合格完整双眼结果，采用质量评分最高候选"
            }
            return MlKitDetectionRun(
                best,
                reason + "；恢复异常：" + if (errors.isEmpty()) "无" else errors.joinToString(),
                firstFaces.size,
                attempts,
                System.nanoTime() - started
            )
        } catch (error: Exception) {
            errors += "正向分析帧准备失败：${error.javaClass.simpleName}"
            val empty = createLiveDetectionCandidate(
                emptyList(), 0, sourceWidth, sourceHeight, validationEngine
            )
            return MlKitDetectionRun(
                empty, errors.joinToString(), 0, 0, System.nanoTime() - started
            )
        } catch (_: OutOfMemoryError) {
            errors += "正向分析帧内存不足"
            val empty = createLiveDetectionCandidate(
                emptyList(), 0, sourceWidth, sourceHeight, validationEngine
            )
            return MlKitDetectionRun(
                empty, errors.joinToString(), 0, 0, System.nanoTime() - started
            )
        } finally {
            uprightBitmap?.takeIf { !it.isRecycled }?.recycle()
        }
    }

    override fun close() {
        detector.close()
    }
}
