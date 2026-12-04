package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class EnhancementConsistencyCheckerTest {
    private val box = NormalizedFaceBox(0.1f, 0.1f, 0.9f, 0.9f)

    private fun observation(
        frameId: Long = 1L,
        faceDetected: Boolean = true,
        left: PairedEyeObservation? = PairedEyeObservation(PairedEyeState.OPEN, 0.91f),
        right: PairedEyeObservation? = PairedEyeObservation(PairedEyeState.CLOSED, 0.08f),
        valid: Boolean = true
    ) = PairedFaceObservation(
        frameId = frameId,
        faceDetected = faceDetected,
        faceBox = if (faceDetected) box else null,
        leftEye = left,
        rightEye = right,
        valid = valid
    )

    @Test
    fun bothPathsMissingFaceIsNotSuccessfulRecognition() {
        val result = EnhancementConsistencyChecker.compare(
            observation(faceDetected = false),
            observation(faceDetected = false)
        )
        assertEquals(EnhancementConsistency.BOTH_FACE_MISSING, result.result)
        assertEquals(true, result.faceDetectionAgreement)
        assertFalse(result.recognitionComparable)
    }

    @Test
    fun leftEyeDisagreementIsIdentifiedIndependently() {
        val original = observation(left = PairedEyeObservation(PairedEyeState.OPEN, 0.8f))
        val enhanced = observation(left = PairedEyeObservation(PairedEyeState.CLOSED, 0.2f))
        val result = EnhancementConsistencyChecker.compare(original, enhanced)
        assertEquals(EnhancementConsistency.LEFT_EYE_STATE_DISAGREEMENT, result.result)
        assertEquals(false, result.leftEye?.agrees)
        assertEquals(true, result.rightEye?.agrees)
        assertTrue(result.recognitionComparable)
    }

    @Test
    fun unknownEyeStateIsNotCountedAsAgreement() {
        val original = observation(left = PairedEyeObservation(PairedEyeState.UNKNOWN, null))
        val enhanced = observation(left = PairedEyeObservation(PairedEyeState.OPEN, 0.9f))
        val result = EnhancementConsistencyChecker.compare(original, enhanced)
        assertEquals(EnhancementConsistency.EYE_STATE_UNKNOWN, result.result)
        assertEquals(null, result.leftEye?.agrees)
        assertFalse(result.recognitionComparable)
    }

    @Test
    fun differentFramesCannotBeCompared() {
        val result = EnhancementConsistencyChecker.compare(
            observation(frameId = 1L),
            observation(frameId = 2L)
        )
        assertEquals(EnhancementConsistency.FRAME_MISMATCH, result.result)
        assertFalse(result.recognitionComparable)
    }
}
