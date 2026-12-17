package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class MlKitFrameQualityTest {

    private fun quality(left: Float?, right: Float?): MlKitFrameQuality {
        val face = MlKitFaceBox(
            score = 1f,
            left = 100f,
            top = 100f,
            right = 220f,
            bottom = 220f,
            keypoints = emptyList(),
            leftEyeOpenProbability = left,
            rightEyeOpenProbability = right
        )
        val detection = MlKitFaceDetectionResult(
            faceCount = 1,
            eligibleFaceCount = 1,
            elapsedNanos = 0L,
            faces = listOf(face),
            poseData = emptyList()
        )
        val recognized = MlKitRecognizedFrame(
            orientedFrame = MlKitOrientedFrame(
                bitmap = null,
                detection = detection,
                frameWidth = 640,
                frameHeight = 480
            ),
            validation = FaceFrameValidation(
                acceptedIndexes = setOf(0),
                candidates = listOf(FaceCandidateValidation(0, true, null, 0.1875f))
            ),
            targetIndex = 0,
            targetFace = face
        )
        return recognized.quality
    }

    @Test
    fun bothEyeProbabilitiesAtThresholdAreOpen() {
        val result = quality(0.25f, 0.25f)

        assertEquals("OPEN", result.frameState)
        assertEquals(true, result.probabilitiesValid)
        assertNull(result.unknownCause)
    }

    @Test
    fun eitherEyeBelowThresholdIsNotBothOpen() {
        assertEquals("NOT_BOTH_OPEN", quality(0.249f, 0.9f).frameState)
        assertEquals("NOT_BOTH_OPEN", quality(0.9f, 0.249f).frameState)
    }

    @Test
    fun missingNonFiniteAndOutOfRangeProbabilitiesAreUnknown() {
        val invalidPairs = listOf(
            null to 0.8f,
            0.8f to null,
            Float.NaN to 0.8f,
            0.8f to Float.NaN,
            Float.POSITIVE_INFINITY to 0.8f,
            0.8f to Float.NEGATIVE_INFINITY,
            -0.001f to 0.8f,
            0.8f to 1.001f
        )

        invalidPairs.forEach { (left, right) ->
            val result = quality(left, right)
            assertEquals("UNKNOWN", result.frameState)
            assertEquals(false, result.probabilitiesValid)
            assertEquals("EYE_PROBABILITY_INVALID", result.unknownCause)
        }
    }

    @Test
    fun bothEyesBelowOpenThresholdAreClosed() {
        val result = quality(0.10f, 0.20f)

        assertEquals("CLOSED", result.frameState)
        assertEquals(true, result.bothEyesClosed)
    }

    @Test
    fun oneEyeBelowOpenThresholdIsNotBilateralClosedEvidence() {
        val result = quality(0.10f, 0.90f)

        assertEquals("NOT_BOTH_OPEN", result.frameState)
        assertEquals(false, result.bothEyesClosed)
    }
}
