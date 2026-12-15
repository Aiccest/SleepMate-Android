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

    @Test
    fun noFaceRecoveryUsesOneQuarterTurnPerCycleAndAlternatesDirections() {
        assertEquals(listOf(270), FaceOrientationRecoveryPolicy.recoveryRotations(0, null))
        assertEquals(listOf(90), FaceOrientationRecoveryPolicy.recoveryRotations(0, null, 90))
        assertEquals(emptyList<Int>(), FaceOrientationRecoveryPolicy.recoveryRotations(0, null, 180))
        assertEquals(90, FaceOrientationRecoveryPolicy.nextNoFaceRecoveryRotation(270))
        assertEquals(270, FaceOrientationRecoveryPolicy.nextNoFaceRecoveryRotation(90))
        assertEquals(270, FaceOrientationRecoveryPolicy.nextNoFaceRecoveryRotation(180))
    }

    @Test
    fun detectedFaceUsesOnlyItsEvidenceBasedPostureCorrection() {
        assertEquals(listOf(270), FaceOrientationRecoveryPolicy.recoveryRotations(1, -90))
        assertEquals(listOf(90), FaceOrientationRecoveryPolicy.recoveryRotations(1, 90))
        assertEquals(listOf(180), FaceOrientationRecoveryPolicy.recoveryRotations(1, 180))
        assertEquals(emptyList<Int>(), FaceOrientationRecoveryPolicy.recoveryRotations(1, null))
        assertEquals(emptyList<Int>(), FaceOrientationRecoveryPolicy.recoveryRotations(2, 45))
    }

    @Test
    fun reversedEyeNoseMouthOrderRequestsHalfTurnOnlyWithStrongGeometry() {
        assertEquals(180, FaceOrientationRecoveryPolicy.halfTurnForUpsideDown(60f, 40f, 20f, 100f, 0f))
        assertNull(FaceOrientationRecoveryPolicy.halfTurnForUpsideDown(40f, 60f, 80f, 100f, 0f))
        assertNull(FaceOrientationRecoveryPolicy.halfTurnForUpsideDown(50f, 48f, 40f, 100f, 0f))
        assertNull(FaceOrientationRecoveryPolicy.halfTurnForUpsideDown(null, 40f, 20f, 100f, 0f))
        assertNull(FaceOrientationRecoveryPolicy.halfTurnForUpsideDown(60f, Float.NaN, 20f, 100f, 0f))
        assertNull(FaceOrientationRecoveryPolicy.halfTurnForUpsideDown(60f, 40f, 20f, 0f, 0f))
        assertNull(FaceOrientationRecoveryPolicy.halfTurnForUpsideDown(60f, 40f, 20f, 100f, 30f))
        assertNull(FaceOrientationRecoveryPolicy.halfTurnForUpsideDown(60f, 40f, 20f, 100f, null))
    }

    @Test
    fun onlyOneSuccessfulDirectionCanBeLocked() {
        assertEquals(270, FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(listOf(270)))
        assertEquals(180, FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(listOf(180)))
        assertNull(FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(emptyList()))
        assertNull(FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(listOf(270, 90)))
        assertNull(FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(listOf(90, 90)))
        assertNull(FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(listOf(0)))
        assertNull(FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(listOf(45)))
    }

    @Test
    fun dualSuccessfulDirectionsSelectOnlyTheUniquelyUprightMappedCandidate() {
        assertEquals(
            270,
            FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(
                listOf(270, 90),
                listOf(true, false)
            )
        )
        assertEquals(
            90,
            FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(
                listOf(270, 90),
                listOf(false, true)
            )
        )
        assertNull(
            FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(
                listOf(270, 90),
                listOf(true, true)
            )
        )
        assertNull(
            FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(
                listOf(270, 90),
                listOf(false, false)
            )
        )
        assertNull(
            FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(
                listOf(270, 90),
                listOf(true)
            )
        )
    }

    @Test
    fun cameraBaseRotationChangeInvalidatesPreviousRecoveryLock() {
        assertEquals(false, FaceOrientationRecoveryPolicy.shouldResetLockedRotation(0, 0))
        assertEquals(false, FaceOrientationRecoveryPolicy.shouldResetLockedRotation(180, 540))
        assertEquals(true, FaceOrientationRecoveryPolicy.shouldResetLockedRotation(0, 180))
        assertEquals(true, FaceOrientationRecoveryPolicy.shouldResetLockedRotation(-1, 90))
    }

    @Test
    fun directionLockMissingFaceCounterReleasesOnlyAfterThreeConsecutiveMisses() {
        var missing = 0
        missing = FaceOrientationRecoveryPolicy.nextMissingFaceFrameCount(missing, false)
        assertEquals(1, missing)
        missing = FaceOrientationRecoveryPolicy.nextMissingFaceFrameCount(missing, false)
        assertEquals(2, missing)
        missing = FaceOrientationRecoveryPolicy.nextMissingFaceFrameCount(missing, true)
        assertEquals(0, missing)
        missing = FaceOrientationRecoveryPolicy.nextMissingFaceFrameCount(missing, false)
        assertEquals(1, missing)
        missing = FaceOrientationRecoveryPolicy.nextMissingFaceFrameCount(missing, false)
        assertEquals(2, missing)
        missing = FaceOrientationRecoveryPolicy.nextMissingFaceFrameCount(missing, false)
        assertEquals(3, missing)
        assertEquals(true, FaceOrientationRecoveryPolicy.shouldReleaseLockedRotation(missing))
        assertEquals(false, FaceOrientationRecoveryPolicy.shouldReleaseLockedRotation(2))
        missing = if (FaceOrientationRecoveryPolicy.shouldReleaseLockedRotation(missing)) 0 else missing
        assertEquals(0, missing)
    }

    @Test
    fun recoveredQuarterTurnPointsMapBackToCameraXCoordinates() {
        val width = 640
        val height = 480
        val original = MlKitFacePoint(120f, 90f)

        // A clockwise 90-degree recovery frame has dimensions height x width.
        val clockwise = MlKitFacePoint(height - original.y, original.x)
        assertEquals(original, mapRecoveredPointToCameraX(clockwise, width, height, 90))

        // A counter-clockwise 90-degree recovery frame has dimensions height x width.
        val counterClockwise = MlKitFacePoint(original.y, width - original.x)
        assertEquals(original, mapRecoveredPointToCameraX(counterClockwise, width, height, 270))
    }

    @Test
    fun recoveredHalfTurnPointsMapBackToCameraXCoordinates() {
        val width = 640
        val height = 480
        val original = MlKitFacePoint(120f, 90f)
        val rotated = MlKitFacePoint(width - original.x, height - original.y)

        assertEquals(original, mapRecoveredPointToCameraX(rotated, width, height, 180))
    }

    @Test
    fun recoveredPointMappingRejectsInvalidDimensionsAndCoordinates() {
        assertNull(mapRecoveredPointToCameraX(MlKitFacePoint(1f, 2f), 0, 480, 90))
        assertNull(mapRecoveredPointToCameraX(MlKitFacePoint(Float.NaN, 2f), 640, 480, 90))
        assertNull(mapRecoveredPointToCameraX(MlKitFacePoint(1f, 2f), 640, 480, 45))
    }

}