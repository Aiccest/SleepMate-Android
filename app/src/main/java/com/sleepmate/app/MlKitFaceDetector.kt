package com.sleepmate.app

import android.content.Context
import android.graphics.Bitmap
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import java.io.Closeable
import java.util.concurrent.TimeUnit

/**
 * ML Kit face detector adapter for the side-by-side posture experiment.
 * Input is the exact same already-oriented bitmap supplied to BlazeFace.
 */
internal class MlKitFaceDetector(context: Context) : Closeable {
    private val detector: FaceDetector

    init {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .enableTracking()
            .build()
        detector = FaceDetection.getClient(options)
    }

    fun detect(bitmap: Bitmap): MediaPipeFaceDetectionResult {
        val started = System.nanoTime()
        return try {
            val faces = Tasks.await(
                detector.process(InputImage.fromBitmap(bitmap, 0)),
                3,
                TimeUnit.SECONDS
            ).mapNotNull { face ->
                val bounds = face.boundingBox
                if (bounds.width() <= 0 || bounds.height() <= 0) return@mapNotNull null
                val rightEye = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position
                val leftEye = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
                val keypoints = listOf(
                    MediaPipeFaceKeypoint(rightEye?.x ?: Float.NaN, rightEye?.y ?: Float.NaN),
                    MediaPipeFaceKeypoint(leftEye?.x ?: Float.NaN, leftEye?.y ?: Float.NaN)
                )
                MediaPipeFaceBox(
                    score = 1f,
                    left = bounds.left.toFloat(),
                    top = bounds.top.toFloat(),
                    right = bounds.right.toFloat(),
                    bottom = bounds.bottom.toFloat(),
                    keypoints = keypoints
                )
            }
            MediaPipeFaceDetectionResult(
                faceCount = faces.size,
                eligibleFaceCount = faces.count {
                    (it.right - it.left) / bitmap.width.toFloat() >= 0.05f &&
                        faceVisibleAreaRatio(it, bitmap.width, bitmap.height) >= MIN_VISIBLE_FACE_AREA_RATIO
                },
                elapsedNanos = System.nanoTime() - started,
                faces = faces
            )
        } catch (error: Exception) {
            MediaPipeFaceDetectionResult(
                0, 0, System.nanoTime() - started, emptyList(),
                error.javaClass.simpleName + ": " + (error.message ?: "ML Kit detection failed")
            )
        }
    }

    override fun close() {
        detector.close()
    }
}
