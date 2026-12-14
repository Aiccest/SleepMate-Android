package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class FaceOrientationRecoveryPolicyTest {
    @Test
    fun positiveSidewaysEyeLineRequestsOneCounterClockwiseQuarterTurn() {
        assertEquals(-90, FaceOrientationRecoveryPolicy.quarterTurnForSideLying(88f))
    }

    @Test
    fun negativeSidewaysEyeLineRequestsOneClockwiseQuarterTurn() {
        assertEquals(90, FaceOrientationRecoveryPolicy.quarterTurnForSideLying(-72f))
    }

    @Test
    fun weakOrNonSidewaysEyeLineDoesNotRequestRecovery() {
        assertNull(FaceOrientationRecoveryPolicy.quarterTurnForSideLying(0f))
        assertNull(FaceOrientationRecoveryPolicy.quarterTurnForSideLying(59.9f))
        assertNull(FaceOrientationRecoveryPolicy.quarterTurnForSideLying(-59.9f))
    }

    @Test
    fun missingOrInvalidEyeLineDoesNotRequestBlindRecovery() {
        assertNull(FaceOrientationRecoveryPolicy.quarterTurnForSideLying(null))
        assertNull(FaceOrientationRecoveryPolicy.quarterTurnForSideLying(Float.NaN))
        assertNull(FaceOrientationRecoveryPolicy.quarterTurnForSideLying(Float.POSITIVE_INFINITY))
        assertNull(FaceOrientationRecoveryPolicy.quarterTurnForSideLying(91f))
    }

    @Test
    fun exactSidewaysBoundaryAllowsOnlyQuarterTurns() {
        assertEquals(-90, FaceOrientationRecoveryPolicy.quarterTurnForSideLying(60f))
        assertEquals(90, FaceOrientationRecoveryPolicy.quarterTurnForSideLying(-90f))
    }

    @Test
    fun accelerometerPostureProducesCorrectionRelativeToDisplayRotation() {
        assertEquals(90, accelerometerPostureCorrectionDegrees(-9.8f, 0f, 0f, 0))
        assertEquals(0, accelerometerPostureCorrectionDegrees(-9.8f, 0f, 0f, 90))
        assertEquals(270, accelerometerPostureCorrectionDegrees(9.8f, 0f, 0f, 0))
    }

    @Test
    fun accelerometerPostureRejectsFlatAndAmbiguousSamples() {
        assertNull(accelerometerPostureCorrectionDegrees(0f, 0f, 9.8f, 0))
        assertNull(accelerometerPostureCorrectionDegrees(5f, 5f, 6f, 0))
        assertNull(accelerometerPostureCorrectionDegrees(Float.NaN, 0f, 9.8f, 0))
    }

    @Test
    fun upsideDownPostureUsesTheSameCanonicalZeroDegreeBaseline() {
        assertEquals(0, accelerometerPostureCorrectionDegrees(0f, -9.8f, 0f, 0))
        assertEquals(0, accelerometerPostureCorrectionDegrees(0f, 9.8f, 0f, 180))
        assertEquals(0, accelerometerPostureCorrectionDegrees(0f, -9.8f, 0f, 180))
    }

    @Test
    fun gravityPostureCorrectionOnlyUsesZeroOrQuarterTurns() {
        val corrections = listOf(
            accelerometerPostureCorrectionDegrees(-9.8f, 0f, 0f, 0),
            accelerometerPostureCorrectionDegrees(9.8f, 0f, 0f, 0),
            accelerometerPostureCorrectionDegrees(0f, 9.8f, 0f, 0),
            accelerometerPostureCorrectionDegrees(0f, -9.8f, 0f, 0)
        )
        assertEquals(listOf(90, 270, 0, 0), corrections)
        assertEquals(false, corrections.contains(180))
    }
}
