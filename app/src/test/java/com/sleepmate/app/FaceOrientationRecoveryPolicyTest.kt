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
    fun cameraXRotationIsUsedAsTheOnlyBaseOrientation() {
        assertEquals(0, normalizeCameraRotationDegrees(0))
        assertEquals(90, normalizeCameraRotationDegrees(90))
        assertEquals(270, normalizeCameraRotationDegrees(-90))
        assertEquals(180, normalizeCameraRotationDegrees(180))
        assertEquals(0, normalizeCameraRotationDegrees(360))
    }
}
