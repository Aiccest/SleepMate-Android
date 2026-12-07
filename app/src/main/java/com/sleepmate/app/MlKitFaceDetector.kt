package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import java.io.Closeable
import java.util.concurrent.TimeUnit

/**
 * Per-face ML Kit pose and eye-contour data, in the exact input bitmap coordinates.
 * Contour centroids are used as the eye centers for the shared OCEC-S crop geometry.
 */
internal data class MlKitFacePose(
    val eulerXDegrees: Float,
    val eulerYDegrees: Float,
    val eulerZDegrees: Float,
    val leftEyeContour: List<MediaPipeFaceKeypoint>,
    val rightEyeContour: List<MediaPipeFaceKeypoint>,
    val leftEyeCenterFromContour: Boolean,
    val rightEyeCenterFromContour: Boolean
)

internal data class MlKitFaceDetectionResult(
    val faceCount: Int,
    val eligibleFaceCount: Int,
    val elapsedNanos: Long,
    val faces: List<MediaPipeFaceBox>,
    val poseData: List<MlKitFacePose>,
    val errorMessage: String? = null
)

/**
 * ML Kit adapter for the side-by-side posture experiment.
 *
 * The same already-oriented bitmap is supplied to BlazeFace and ML Kit.
 * Contour mode is enabled to expose eye contours; ML Kit contour mode reports
 * contours for the most prominent face, so tracking is intentionally disabled.
 */
internal class MlKitFaceDetector(context: Context) : Closeable {
    private val detector: FaceDetector

    init {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .build()
        detector = FaceDetection.getClient(options)
    }

    fun detect(bitmap: Bitmap): MlKitFaceDetectionResult {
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
                    .map { MediaPipeFaceKeypoint(it.x, it.y) }
                val rightContour = face.getContour(FaceContour.RIGHT_EYE)?.points.orEmpty()
                    .map { MediaPipeFaceKeypoint(it.x, it.y) }

                fun center(points: List<MediaPipeFaceKeypoint>): MediaPipeFaceKeypoint? {
                    if (points.size < 4 || points.any { !it.x.isFinite() || !it.y.isFinite() }) return null
                    return MediaPipeFaceKeypoint(
                        points.sumOf { it.x.toDouble() }.toFloat() / points.size,
                        points.sumOf { it.y.toDouble() }.toFloat() / points.size
                    )
                }

                val leftContourCenter = center(leftContour)
                val rightContourCenter = center(rightContour)
                val leftLandmark = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
                val rightLandmark = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position
                val leftCenter = leftContourCenter ?: leftLandmark?.let {
                    MediaPipeFaceKeypoint(it.x, it.y)
                } ?: MediaPipeFaceKeypoint(Float.NaN, Float.NaN)
                val rightCenter = rightContourCenter ?: rightLandmark?.let {
                    MediaPipeFaceKeypoint(it.x, it.y)
                } ?: MediaPipeFaceKeypoint(Float.NaN, Float.NaN)

                val box = MediaPipeFaceBox(
                    score = 1f,
                    left = bounds.left.toFloat(),
                    top = bounds.top.toFloat(),
                    right = bounds.right.toFloat(),
                    bottom = bounds.bottom.toFloat(),
                    // Keep the same right-eye / left-eye ordering as the BlazeFace adapter.
                    keypoints = listOf(rightCenter, leftCenter)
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
