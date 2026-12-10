package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.RectF
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import java.io.Closeable
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

private const val MLKIT_MIN_VISIBLE_FACE_AREA_RATIO = 0.45f
private const val MIN_COMPLETE_EYE_CONTOUR_POINTS = 6
private const val ROLL_RECOVERY_THRESHOLD_DEGREES = 35f

private fun faceVisibleAreaRatio(face: MlKitFaceBox, frameWidth: Int, frameHeight: Int): Float {
    val boxWidth = face.right - face.left
    val boxHeight = face.bottom - face.top
    if (!boxWidth.isFinite() || !boxHeight.isFinite() || boxWidth <= 0f || boxHeight <= 0f ||
        frameWidth <= 0 || frameHeight <= 0
    ) return 0f
    val visibleWidth = (min(frameWidth.toFloat(), face.right) - max(0f, face.left)).coerceAtLeast(0f)
    val visibleHeight = (min(frameHeight.toFloat(), face.bottom) - max(0f, face.top)).coerceAtLeast(0f)
    return ((visibleWidth * visibleHeight) / (boxWidth * boxHeight)).coerceIn(0f, 1f)
}

internal data class MlKitFacePoint(val x: Float, val y: Float)

internal data class MlKitFaceBox(
    val score: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val keypoints: List<MlKitFacePoint>,
    val leftEyeOpenProbability: Float? = null,
    val rightEyeOpenProbability: Float? = null
)

/**
 * Per-face ML Kit pose and complete eye-contour data, in the exact input bitmap
 * coordinates. Contour centroids are retained for overlays and face alignment.
 */
internal data class MlKitFacePose(
    val eulerXDegrees: Float,
    val eulerYDegrees: Float,
    val eulerZDegrees: Float,
    val leftEyeContour: List<MlKitFacePoint>,
    val rightEyeContour: List<MlKitFacePoint>,
    val leftEyeCenterFromContour: Boolean,
    val rightEyeCenterFromContour: Boolean
)

internal data class MlKitFaceDetectionResult(
    val faceCount: Int,
    val eligibleFaceCount: Int,
    val elapsedNanos: Long,
    val faces: List<MlKitFaceBox>,
    val poseData: List<MlKitFacePose>,
    val errorMessage: String? = null,
    val recoveryRotationDegrees: Int = 0,
    val recoveryAttempts: Int = 0
)

/**
 * ML Kit adapter for the side-by-side posture experiment.
 *
 * ML Kit receives the source bitmap independently of BlazeFace.
 * Contour mode exposes full eye contours; contours are only returned for the
 * most prominent face, so tracking is intentionally disabled.
 */
internal class MlKitFaceDetector(context: Context) : Closeable {
    private val detector: FaceDetector
    private val lastRecoveryNanos = AtomicLong(0L)

    init {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            .build()
        detector = FaceDetection.getClient(options)
    }

    /**
     * Independent recovery path: if the first ML Kit pass misses the face, or
     * detects a face without usable eye contours, retry rotated copies of the
     * same source frame. All recovered coordinates are mapped back to the
     * original frame so overlays and crops still reference the exact camera pixels.
     * Recovery is throttled to avoid multiplying work on every failed video frame.
     */
    fun detect(bitmap: Bitmap, forceRecovery: Boolean = false): MlKitFaceDetectionResult {
        val started = System.nanoTime()
        val first = detectOnce(bitmap)
        val hasBothEyeContours = hasCompleteBilateralContours(first)
        // Do not stop at a merely detected face: the initial discovery pass is
        // complete only when an eligible face has both eye contours. A face box
        // without a usable bilateral contour pair must keep searching rotations.
        // A complete pair at a strong in-frame roll also needs recovery.
        val hasEligibleCompletePair = hasEligibleCompleteBilateralContours(
            first, bitmap.width, bitmap.height
        )
        val firstNeedsRollRecovery = hasBothEyeContours &&
            minimumEligibleCompleteContourRoll(first, bitmap.width, bitmap.height) >=
                ROLL_RECOVERY_THRESHOLD_DEGREES
        if (hasEligibleCompletePair && !firstNeedsRollRecovery) {
            return first.copy(elapsedNanos = System.nanoTime() - started)
        }

        val now = System.nanoTime()
        val previous = lastRecoveryNanos.get()
        if (!forceRecovery && (now - previous < 700_000_000L ||
            !lastRecoveryNanos.compareAndSet(previous, now))
        ) return first.copy(elapsedNanos = System.nanoTime() - started)
        if (forceRecovery) lastRecoveryNanos.set(now)

        var best = first
        var bestScore = detectionQuality(first, bitmap.width, bitmap.height)
        var attempts = 0
        // First use the face's measured roll to try a small, targeted set of
        // non-cardinal rotations. The camera frame has already been physically
        // oriented with ImageProxy.rotationDegrees; phone/gravity orientation
        // must not be applied again here or the image and mapped coordinates
        // would be rotated twice. Euler Z describes the face within that frame.
        val recoveryAngles = adaptiveRecoveryRotationCandidates(first, bitmap.width, bitmap.height)
        for (degrees in recoveryAngles) {
            var rotated: Bitmap? = null
            try {
                val matrix = Matrix().apply { setRotate(degrees.toFloat()) }
                val bounds = RectF(0f, 0f, bitmap.width.toFloat(), bitmap.height.toFloat())
                matrix.mapRect(bounds)
                matrix.postTranslate(-bounds.left, -bounds.top)
                rotated = Bitmap.createBitmap(
                    bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true
                )
                attempts++
                val candidate = detectOnce(rotated)
                val mapped = mapResultToOriginal(candidate, matrix, bitmap.width, bitmap.height)
                val score = detectionQuality(mapped, bitmap.width, bitmap.height)
                if (score > bestScore) {
                    best = mapped.copy(recoveryRotationDegrees = degrees)
                    bestScore = score
                }
                // Stop early only after a rotated candidate has a complete pair
                // and its roll is no longer in the side-lying recovery range.
                if (hasEligibleCompleteBilateralContours(best, bitmap.width, bitmap.height) &&
                    minimumEligibleCompleteContourRoll(best, bitmap.width, bitmap.height) <
                        ROLL_RECOVERY_THRESHOLD_DEGREES
                ) break
            } catch (_: Exception) {
                // A failed rotated candidate must not invalidate the original result.
            } catch (_: OutOfMemoryError) {
                break
            } finally {
                rotated?.takeIf { it !== bitmap && !it.isRecycled }?.recycle()
            }
        }
        return best.copy(
            elapsedNanos = System.nanoTime() - started,
            recoveryAttempts = attempts
        )
    }

    private fun hasCompleteBilateralContours(result: MlKitFaceDetectionResult): Boolean =
        result.poseData.any {
            it.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
                it.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
        }

    private fun minimumCompleteContourRoll(result: MlKitFaceDetectionResult): Float =
        result.poseData.asSequence()
            .filter {
                it.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
                    it.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
            }
            .map { pose ->
                if (pose.eulerZDegrees.isFinite()) abs(pose.eulerZDegrees) else 180f
            }
            .minOrNull() ?: 180f

    private fun hasEligibleCompleteBilateralContours(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Boolean = result.faces.indices.any { index ->
        val face = result.faces[index]
        val pose = result.poseData.getOrNull(index) ?: return@any false
        val widthRatio = (face.right - face.left) / frameWidth.toFloat()
        widthRatio >= 0.05f &&
            faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
            pose.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
            pose.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
    }

    private fun minimumEligibleCompleteContourRoll(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Float = result.faces.indices.asSequence()
        .filter { index ->
            val face = result.faces[index]
            val pose = result.poseData.getOrNull(index)
            (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
                faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
                pose != null &&
                pose.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
                pose.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
        }
        .map { index ->
            val roll = result.poseData[index].eulerZDegrees
            if (roll.isFinite()) abs(roll) else 180f
        }
        .minOrNull() ?: 180f

    /**
     * Build a bounded recovery search from ML Kit's face roll. A 10-degree
     * quantized estimate plus nearby offsets handles oblique side-lying poses
     * without exhaustively rotating every frame. The established cardinal
     * retries remain as fallback when the face is missing or its pose is invalid.
     */
    private fun adaptiveRecoveryRotationCandidates(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): List<Int> {
        // Horizontal-in-frame faces must be discovered before relying on
        // Euler Z: when ML Kit misses a sideways face, there is no pose angle
        // to read. Rotate the whole frame by +/-90 degrees first so a
        // landscape-oriented face is presented upright to ML Kit.
        val angles = linkedSetOf<Int>()
        angles += 90
        angles += 270

        val largestEligibleIndex = result.faces.indices
            .filter { index ->
                val face = result.faces[index]
                (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
                    faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
                    result.poseData.getOrNull(index)?.eulerZDegrees?.isFinite() == true
            }
            .maxByOrNull { index ->
                val face = result.faces[index]
                (face.right - face.left) * (face.bottom - face.top)
            }

        if (largestEligibleIndex != null) {
            val roll = result.poseData[largestEligibleIndex].eulerZDegrees
            if (abs(roll) >= 15f) {
                // Rotating the bitmap by the negative measured face roll should
                // bring its eye axis closer to horizontal. Try neighboring
                // angles because Euler Z is an estimate, not a pixel-perfect axis.
                val correction = -roll
                val quantized = (correction / 10f).roundToInt() * 10
                for (offset in intArrayOf(0, -10, 10, -20, 20)) {
                    val normalized = ((quantized + offset) % 360 + 360) % 360
                    if (normalized != 0 && normalized != 90 &&
                        normalized != 180 && normalized != 270
                    ) {
                        angles += normalized
                    }
                }
            }
        }

        // If a face is diagonal rather than exactly sideways, test the
        // quarter-turn midpoints as a bounded second discovery tier. 180
        // remains the final cardinal fallback. Every candidate is detected
        // in its rotated (upright-oriented) bitmap and mapped back afterwards.
        angles += listOf(45, 135, 225, 315, 180)
        return angles.toList()
    }

    private fun detectionQuality(
        result: MlKitFaceDetectionResult,
        frameWidth: Int,
        frameHeight: Int
    ): Int {
        if (result.errorMessage != null) return -1_000_000
        val completePairs = result.poseData.count {
            it.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
                it.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
        }
        val eligibleCompletePairs = result.faces.indices.count { index ->
            val face = result.faces[index]
            val pose = result.poseData.getOrNull(index)
            (face.right - face.left) / frameWidth.toFloat() >= 0.05f &&
                faceVisibleAreaRatio(face, frameWidth, frameHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO &&
                pose != null &&
                pose.leftEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS &&
                pose.rightEyeContour.size >= MIN_COMPLETE_EYE_CONTOUR_POINTS
        }
        val contourPoints = result.poseData.sumOf {
            it.leftEyeContour.size + it.rightEyeContour.size
        }
        val roll = minimumEligibleCompleteContourRoll(result, frameWidth, frameHeight)
        // Prefer an eligible face with both contours. If none is available,
        // keep the best face/contour evidence so the experiment can diagnose it.
        val uprightScore = ((180f - roll.coerceIn(0f, 180f)) * 100f).toInt()
        return eligibleCompletePairs * 1_000_000 +
            result.eligibleFaceCount * 100_000 +
            completePairs * 10_000 +
            result.faces.size * 1_000 +
            uprightScore +
            contourPoints
    }

    private fun mapResultToOriginal(
        result: MlKitFaceDetectionResult,
        sourceToRotated: Matrix,
        sourceWidth: Int,
        sourceHeight: Int
    ): MlKitFaceDetectionResult {
        val inverse = Matrix()
        if (!sourceToRotated.invert(inverse)) return result
        fun mapPoint(x: Float, y: Float): MlKitFacePoint {
            val pts = floatArrayOf(x, y)
            inverse.mapPoints(pts)
            return MlKitFacePoint(pts[0], pts[1])
        }
        val mappedFaces = result.faces.map { face ->
            val corners = floatArrayOf(
                face.left, face.top, face.right, face.top,
                face.right, face.bottom, face.left, face.bottom
            )
            inverse.mapPoints(corners)
            val xs = listOf(corners[0], corners[2], corners[4], corners[6])
            val ys = listOf(corners[1], corners[3], corners[5], corners[7])
            MlKitFaceBox(
                score = face.score,
                left = xs.minOrNull()!!.coerceIn(-sourceWidth.toFloat(), sourceWidth * 2f),
                top = ys.minOrNull()!!.coerceIn(-sourceHeight.toFloat(), sourceHeight * 2f),
                right = xs.maxOrNull()!!.coerceIn(-sourceWidth.toFloat(), sourceWidth * 2f),
                bottom = ys.maxOrNull()!!.coerceIn(-sourceHeight.toFloat(), sourceHeight * 2f),
                keypoints = face.keypoints.map { mapPoint(it.x, it.y) },
                leftEyeOpenProbability = face.leftEyeOpenProbability,
                rightEyeOpenProbability = face.rightEyeOpenProbability
            )
        }
        val mappedPoses = result.poseData.map { pose ->
            pose.copy(
                leftEyeContour = pose.leftEyeContour.map { mapPoint(it.x, it.y) },
                rightEyeContour = pose.rightEyeContour.map { mapPoint(it.x, it.y) }
            )
        }
        return result.copy(
            faces = mappedFaces,
            poseData = mappedPoses,
            eligibleFaceCount = mappedFaces.count {
                (it.right - it.left) / sourceWidth.toFloat() >= 0.05f &&
                    faceVisibleAreaRatio(it, sourceWidth, sourceHeight) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO
            }
        )
    }

    private fun detectOnce(bitmap: Bitmap): MlKitFaceDetectionResult {
        val started = System.nanoTime()
        return try {
            val detected = Tasks.await(
                detector.process(InputImage.fromBitmap(bitmap, 0)),
                3,
                TimeUnit.SECONDS
            )
            val mapped = detected.mapNotNull { face ->
                val bounds = face.boundingBox
                if (bounds.width() <= 0 || bounds.height() <= 0) return@mapNotNull null

                val leftContour = face.getContour(FaceContour.LEFT_EYE)?.points.orEmpty()
                    .map { MlKitFacePoint(it.x, it.y) }
                val rightContour = face.getContour(FaceContour.RIGHT_EYE)?.points.orEmpty()
                    .map { MlKitFacePoint(it.x, it.y) }

                fun center(points: List<MlKitFacePoint>): MlKitFacePoint? {
                    if (points.size < 4 || points.any { !it.x.isFinite() || !it.y.isFinite() }) return null
                    return MlKitFacePoint(
                        points.sumOf { it.x.toDouble() }.toFloat() / points.size,
                        points.sumOf { it.y.toDouble() }.toFloat() / points.size
                    )
                }

                val leftContourCenter = center(leftContour)
                val rightContourCenter = center(rightContour)
                val leftLandmark = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
                val rightLandmark = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position
                val leftCenter = leftContourCenter ?: leftLandmark?.let {
                    MlKitFacePoint(it.x, it.y)
                } ?: MlKitFacePoint(Float.NaN, Float.NaN)
                val rightCenter = rightContourCenter ?: rightLandmark?.let {
                    MlKitFacePoint(it.x, it.y)
                } ?: MlKitFacePoint(Float.NaN, Float.NaN)

                val box = MlKitFaceBox(
                    score = 1f,
                    left = bounds.left.toFloat(),
                    top = bounds.top.toFloat(),
                    right = bounds.right.toFloat(),
                    bottom = bounds.bottom.toFloat(),
                    // Keep the same right-eye / left-eye ordering as the BlazeFace adapter.
                    keypoints = listOf(rightCenter, leftCenter),
                    leftEyeOpenProbability = face.leftEyeOpenProbability,
                    rightEyeOpenProbability = face.rightEyeOpenProbability
                )
                val pose = MlKitFacePose(
                    eulerXDegrees = face.headEulerAngleX,
                    eulerYDegrees = face.headEulerAngleY,
                    eulerZDegrees = face.headEulerAngleZ,
                    leftEyeContour = leftContour,
                    rightEyeContour = rightContour,
                    leftEyeCenterFromContour = leftContourCenter != null,
                    rightEyeCenterFromContour = rightContourCenter != null
                )
                box to pose
            }

            val faces = mapped.map { it.first }
            val poseData = mapped.map { it.second }
            MlKitFaceDetectionResult(
                faceCount = faces.size,
                eligibleFaceCount = faces.count {
                    (it.right - it.left) / bitmap.width.toFloat() >= 0.05f &&
                        faceVisibleAreaRatio(it, bitmap.width, bitmap.height) >= MLKIT_MIN_VISIBLE_FACE_AREA_RATIO
                },
                elapsedNanos = System.nanoTime() - started,
                faces = faces,
                poseData = poseData
            )
        } catch (error: Exception) {
            MlKitFaceDetectionResult(
                0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                error.javaClass.simpleName + ": " + (error.message ?: "ML Kit detection failed")
            )
        } catch (error: OutOfMemoryError) {
            MlKitFaceDetectionResult(
                0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                "OutOfMemoryError: " + (error.message ?: "ML Kit detection ran out of memory")
            )
        }
    }

    override fun close() {
        detector.close()
    }
}
