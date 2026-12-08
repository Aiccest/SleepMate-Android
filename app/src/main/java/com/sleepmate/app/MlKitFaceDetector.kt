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

/**
 * Per-face ML Kit pose and complete eye-contour data, in the exact input bitmap
 * coordinates. Contour centroids are retained for overlays/face alignment;
 * the OpenVINO path crops each eye from its complete contour independently.
 */
internal data class MlKitFacePose(
    val eulerXDegrees: Float,
    val eulerYDegrees: Float,
    val eulerZDegrees: Float,
    val leftEyeContour: List<FaceKeypoint>,
    val rightEyeContour: List<FaceKeypoint>,
    val leftEyeCenterFromContour: Boolean,
    val rightEyeCenterFromContour: Boolean,
    val leftEyeOpenProbability: Float? = null,
    val rightEyeOpenProbability: Float? = null
)

internal data class MlKitFaceDetectionResult(
    val faceCount: Int,
    val eligibleFaceCount: Int,
    val elapsedNanos: Long,
    val faces: List<FaceBox>,
    val poseData: List<MlKitFacePose>,
    val errorMessage: String? = null,
    val recoveryRotationDegrees: Int = 0,
    val recoveryAttempts: Int = 0
)

/**
 * Independent ML Kit face detection with complete eye contours and pose data.
 * Complete contours and pose data are returned for each detected face. The caller
 * applies the same face validation/selection policy used by its monitoring flow.
 */
internal class MlKitFaceDetector(context: Context, private val includeEyeClassification: Boolean = false) : Closeable {
    private val detector: FaceDetector
    private val lastRecoveryNanos = AtomicLong(0L)
    // Keep the successful recovery orientation fixed for this camera session.
    // Alternating raw/recovered orientations can make face and eye regions jump.
    private val preferredRecoveryRotation = java.util.concurrent.atomic.AtomicInteger(0)

    init {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .setClassificationMode(if (includeEyeClassification) FaceDetectorOptions.CLASSIFICATION_MODE_ALL else FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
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
        val preferredRotation = preferredRecoveryRotation.get()
        if (preferredRotation != 0) {
            var rotated: Bitmap? = null
            return try {
                val matrix = Matrix().apply { setRotate(preferredRotation.toFloat()) }
                val bounds = RectF(0f, 0f, bitmap.width.toFloat(), bitmap.height.toFloat())
                matrix.mapRect(bounds)
                matrix.postTranslate(-bounds.left, -bounds.top)
                rotated = Bitmap.createBitmap(
                    bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true
                )
                val candidate = detectOnce(rotated)
                mapResultToOriginal(candidate, matrix, bitmap.width, bitmap.height).copy(
                    elapsedNanos = System.nanoTime() - started,
                    recoveryRotationDegrees = preferredRotation,
                    recoveryAttempts = 1
                )
            } catch (error: Exception) {
                MlKitFaceDetectionResult(
                    0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                    "固定旋转恢复失败（" + preferredRotation + "°）：" +
                        (error.message ?: error.javaClass.simpleName),
                    recoveryRotationDegrees = preferredRotation,
                    recoveryAttempts = 1
                )
            } catch (error: OutOfMemoryError) {
                MlKitFaceDetectionResult(
                    0, 0, System.nanoTime() - started, emptyList(), emptyList(),
                    "固定旋转恢复内存不足（" + preferredRotation + "°）",
                    recoveryRotationDegrees = preferredRotation,
                    recoveryAttempts = 1
                )
            } finally {
                rotated?.takeIf { it !== bitmap && !it.isRecycled }?.recycle()
            }
        }

        val first = detectOnce(bitmap)
        val hasBothEyeContours = first.poseData.any {
            it.leftEyeContour.size >= 6 && it.rightEyeContour.size >= 6
        }
        if (first.faces.isNotEmpty() && hasBothEyeContours) {
            return first.copy(elapsedNanos = System.nanoTime() - started)
        }

        val now = System.nanoTime()
        val previous = lastRecoveryNanos.get()
        if (!forceRecovery && (now - previous < 1_200_000_000L ||
            !lastRecoveryNanos.compareAndSet(previous, now))
        ) return first.copy(elapsedNanos = System.nanoTime() - started)
        if (forceRecovery) lastRecoveryNanos.set(now)

        var best = first
        var bestScore = detectionQuality(first)
        var attempts = 0
        for (degrees in intArrayOf(90, 270, 180)) {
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
                val score = detectionQuality(mapped)
                if (score > bestScore) {
                    best = mapped.copy(recoveryRotationDegrees = degrees)
                    bestScore = score
                }
                if (best.recoveryRotationDegrees == degrees && best.poseData.any {
                    it.leftEyeContour.size >= 6 && it.rightEyeContour.size >= 6
                }) {
                    preferredRecoveryRotation.compareAndSet(0, degrees)
                    break
                }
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

    private fun detectionQuality(result: MlKitFaceDetectionResult): Int {
        if (result.errorMessage != null) return -10_000
        val contourPoints = result.poseData.sumOf {
            it.leftEyeContour.size + it.rightEyeContour.size
        }
        return result.eligibleFaceCount * 1000 + result.faces.size * 10 + contourPoints
    }

    private fun mapResultToOriginal(
        result: MlKitFaceDetectionResult,
        sourceToRotated: Matrix,
        sourceWidth: Int,
        sourceHeight: Int
    ): MlKitFaceDetectionResult {
        val inverse = Matrix()
        if (!sourceToRotated.invert(inverse)) return result
        fun mapPoint(x: Float, y: Float): FaceKeypoint {
            val pts = floatArrayOf(x, y)
            inverse.mapPoints(pts)
            return FaceKeypoint(pts[0], pts[1])
        }
        val mappedFaces = result.faces.map { face ->
            val corners = floatArrayOf(
                face.left, face.top, face.right, face.top,
                face.right, face.bottom, face.left, face.bottom
            )
            inverse.mapPoints(corners)
            val xs = listOf(corners[0], corners[2], corners[4], corners[6])
            val ys = listOf(corners[1], corners[3], corners[5], corners[7])
            FaceBox(
                score = face.score,
                left = xs.minOrNull()!!.coerceIn(-sourceWidth.toFloat(), sourceWidth * 2f),
                top = ys.minOrNull()!!.coerceIn(-sourceHeight.toFloat(), sourceHeight * 2f),
                right = xs.maxOrNull()!!.coerceIn(-sourceWidth.toFloat(), sourceWidth * 2f),
                bottom = ys.maxOrNull()!!.coerceIn(-sourceHeight.toFloat(), sourceHeight * 2f),
                keypoints = face.keypoints.map { mapPoint(it.x, it.y) }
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
                    faceVisibleAreaRatio(it, sourceWidth, sourceHeight) >= MIN_VISIBLE_FACE_AREA_RATIO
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
                    .map { FaceKeypoint(it.x, it.y) }
                val rightContour = face.getContour(FaceContour.RIGHT_EYE)?.points.orEmpty()
                    .map { FaceKeypoint(it.x, it.y) }

                fun center(points: List<FaceKeypoint>): FaceKeypoint? {
                    if (points.size < 4 || points.any { !it.x.isFinite() || !it.y.isFinite() }) return null
                    return FaceKeypoint(
                        points.sumOf { it.x.toDouble() }.toFloat() / points.size,
                        points.sumOf { it.y.toDouble() }.toFloat() / points.size
                    )
                }

                val leftContourCenter = center(leftContour)
                val rightContourCenter = center(rightContour)
                val leftLandmark = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
                val rightLandmark = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position
                val leftCenter = leftContourCenter ?: leftLandmark?.let {
                    FaceKeypoint(it.x, it.y)
                } ?: FaceKeypoint(Float.NaN, Float.NaN)
                val rightCenter = rightContourCenter ?: rightLandmark?.let {
                    FaceKeypoint(it.x, it.y)
                } ?: FaceKeypoint(Float.NaN, Float.NaN)

                val box = FaceBox(
                    score = 1f,
                    left = bounds.left.toFloat(),
                    top = bounds.top.toFloat(),
                    right = bounds.right.toFloat(),
                    bottom = bounds.bottom.toFloat(),
                    // Keep the same right-eye / left-eye ordering as the ML Kit face adapter.
                    keypoints = listOf(rightCenter, leftCenter)
                )
                val pose = MlKitFacePose(
                    eulerXDegrees = face.headEulerAngleX,
                    eulerYDegrees = face.headEulerAngleY,
                    eulerZDegrees = face.headEulerAngleZ,
                    leftEyeContour = leftContour,
                    rightEyeContour = rightContour,
                    leftEyeCenterFromContour = leftContourCenter != null,
                    rightEyeCenterFromContour = rightContourCenter != null,
                    leftEyeOpenProbability = face.leftEyeOpenProbability?.takeIf { includeEyeClassification && it.isFinite() && it in 0f..1f },
                    rightEyeOpenProbability = face.rightEyeOpenProbability?.takeIf { includeEyeClassification && it.isFinite() && it in 0f..1f }
                )
                box to pose
            }

            val faces = mapped.map { it.first }
            val poseData = mapped.map { it.second }
            MlKitFaceDetectionResult(
                faceCount = faces.size,
                eligibleFaceCount = faces.count {
                    (it.right - it.left) / bitmap.width.toFloat() >= 0.05f &&
                        faceVisibleAreaRatio(it, bitmap.width, bitmap.height) >= MIN_VISIBLE_FACE_AREA_RATIO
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
