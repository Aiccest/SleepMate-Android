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
    fun orientationEventDegreesMapToCameraXTargetRotation() {
        assertEquals(0, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(0))
        assertEquals(3, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(90))
        assertEquals(2, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(180))
        assertEquals(1, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(270))
        assertEquals(0, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(44))
        assertEquals(3, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(45))
        assertEquals(3, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(134))
        assertEquals(2, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(135))
        assertEquals(2, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(224))
        assertEquals(1, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(225))
        assertEquals(1, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(314))
        assertEquals(0, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(315))
        assertEquals(0, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(359))
        assertNull(FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(-1))
        assertNull(FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(360))
    }

    @Test
    fun orientationMappingUsesHysteresisAtQuadrantBoundaries() {
        // A current portrait orientation remains stable through small sensor jitter.
        assertEquals(0, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(44, 0))
        assertEquals(0, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(46, 0))
        assertEquals(0, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(53, 0))
        assertEquals(3, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(54, 0))

        // The reverse transition has the same margin.
        assertEquals(3, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(37, 3))
        assertEquals(3, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(44, 3))
        assertEquals(0, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(35, 3))

        // Wraparound at 0/360 and all four quadrants are handled consistently.
        assertEquals(0, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(307, 0))
        assertEquals(1, FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(306, 0))
        assertNull(FaceOrientationRecoveryPolicy.cameraTargetRotationForDeviceOrientation(360, 0))
    }

    @Test
    fun quarterTurnDimensionsSwapForCameraXAndNv21CoordinateSpaces() {
        assertEquals(640 to 480, orientedFrameDimensions(640, 480, 0))
        assertEquals(480 to 640, orientedFrameDimensions(640, 480, 90))
        assertEquals(640 to 480, orientedFrameDimensions(640, 480, 180))
        assertEquals(480 to 640, orientedFrameDimensions(640, 480, 270))
        assertNull(orientedFrameDimensions(0, 480, 90))
        assertNull(orientedFrameDimensions(640, 480, 45))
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
    fun noEligibleFaceRecoveryChecksBothQuarterTurnsInOneCycle() {
        assertEquals(listOf(270, 90), FaceOrientationRecoveryPolicy.recoveryRotations(0, null))
        // With no eligible face, image-space posture evidence is unavailable.
        // Preserve the existing bidirectional quarter-turn recovery unchanged.
        assertEquals(listOf(270, 90), FaceOrientationRecoveryPolicy.recoveryRotations(0, 180))
    }

    @Test
    fun detectedFaceUsesOnlyItsEvidenceBasedPostureCorrection() {
        assertEquals(listOf(270), FaceOrientationRecoveryPolicy.recoveryRotations(1, -90))
        assertEquals(listOf(90), FaceOrientationRecoveryPolicy.recoveryRotations(1, 90))
        assertEquals(listOf(180), FaceOrientationRecoveryPolicy.recoveryRotations(1, 180))
        assertEquals(emptyList<Int>(), FaceOrientationRecoveryPolicy.recoveryRotations(1, null))
        assertEquals(emptyList<Int>(), FaceOrientationRecoveryPolicy.recoveryRotations(2, 45))
        assertEquals(emptyList<Int>(), FaceOrientationRecoveryPolicy.recoveryRotations(2, 180))
        assertEquals(emptyList<Int>(), FaceOrientationRecoveryPolicy.recoveryRotations(-1, 180))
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
    fun twoSuccessfulDirectionsRemainAmbiguousAndAreNotLocked() {
        assertNull(FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(listOf(270, 90)))
        assertNull(FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(listOf(90, 90)))
    }

    @Test
    fun multipleFacesInEitherDirectionPreventAnOtherwiseUniqueLock() {
        assertNull(
            FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(
                listOf(270),
                hasAmbiguousResult = true
            )
        )
    }

    @Test
    fun technicalFailureInEitherDirectionPreventsLockingTheOtherDirection() {
        assertNull(
            FaceOrientationRecoveryPolicy.uniqueSuccessfulRotation(
                listOf(270),
                hasTechnicalError = true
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
    fun recoveredBoxesAndPoseMapBackToOneCameraXSpaceForAllRecoveryTurns() {
        val width = 640
        val height = 480
        val canonicalFace = MlKitFaceBox(
            score = 1f,
            left = 100f,
            top = 80f,
            right = 300f,
            bottom = 380f,
            keypoints = listOf(
                MlKitFacePoint(230f, 150f), // right eye, shared index 0
                MlKitFacePoint(170f, 150f)  // left eye, shared index 1
            )
        )
        val canonicalPose = MlKitFacePose(
            eulerXDegrees = 0f,
            eulerYDegrees = 0f,
            eulerZDegrees = 0f,
            leftEyeContour = listOf(MlKitFacePoint(160f, 145f), MlKitFacePoint(180f, 155f)),
            rightEyeContour = listOf(MlKitFacePoint(220f, 145f), MlKitFacePoint(240f, 155f)),
            leftEyeCenterFromContour = false,
            rightEyeCenterFromContour = false,
            noseCenter = MlKitFacePoint(200f, 220f),
            mouthCenter = MlKitFacePoint(200f, 280f),
            eyeLineAngleDegrees = 0f
        )

        fun rotate(point: MlKitFacePoint, degrees: Int): MlKitFacePoint = when (degrees) {
            90 -> MlKitFacePoint(height - point.y, point.x)
            180 -> MlKitFacePoint(width - point.x, height - point.y)
            270 -> MlKitFacePoint(point.y, width - point.x)
            else -> error("Unsupported test rotation")
        }

        for (rotation in listOf(90, 180, 270)) {
            val rotatedCorners = listOf(
                MlKitFacePoint(canonicalFace.left, canonicalFace.top),
                MlKitFacePoint(canonicalFace.right, canonicalFace.top),
                MlKitFacePoint(canonicalFace.left, canonicalFace.bottom),
                MlKitFacePoint(canonicalFace.right, canonicalFace.bottom)
            ).map { rotate(it, rotation) }
            val rotatedFace = canonicalFace.copy(
                left = rotatedCorners.minOf { it.x },
                top = rotatedCorners.minOf { it.y },
                right = rotatedCorners.maxOf { it.x },
                bottom = rotatedCorners.maxOf { it.y },
                keypoints = canonicalFace.keypoints.map { rotate(it, rotation) }
            )
            val rotatedPose = canonicalPose.copy(
                leftEyeContour = canonicalPose.leftEyeContour.map { rotate(it, rotation) },
                rightEyeContour = canonicalPose.rightEyeContour.map { rotate(it, rotation) },
                noseCenter = rotate(requireNotNull(canonicalPose.noseCenter), rotation),
                mouthCenter = rotate(requireNotNull(canonicalPose.mouthCenter), rotation)
            )
            val mapped = requireNotNull(
                mapRecoveryDetection(
                    MlKitFaceDetectionResult(
                        faceCount = 1,
                        eligibleFaceCount = 1,
                        elapsedNanos = 0L,
                        faces = listOf(rotatedFace),
                        poseData = listOf(rotatedPose)
                    ),
                    width,
                    height,
                    rotation
                )
            )

            assertEquals("face box rotation=$rotation", canonicalFace.left, mapped.faces.single().left)
            assertEquals("face box rotation=$rotation", canonicalFace.top, mapped.faces.single().top)
            assertEquals("face box rotation=$rotation", canonicalFace.right, mapped.faces.single().right)
            assertEquals("face box rotation=$rotation", canonicalFace.bottom, mapped.faces.single().bottom)
            assertEquals("keypoints rotation=$rotation", canonicalFace.keypoints, mapped.faces.single().keypoints)
            assertEquals("left contour rotation=$rotation", canonicalPose.leftEyeContour, mapped.poseData.single().leftEyeContour)
            assertEquals("right contour rotation=$rotation", canonicalPose.rightEyeContour, mapped.poseData.single().rightEyeContour)
            assertEquals("nose rotation=$rotation", canonicalPose.noseCenter, mapped.poseData.single().noseCenter)
            assertEquals("mouth rotation=$rotation", canonicalPose.mouthCenter, mapped.poseData.single().mouthCenter)
            assertEquals("upright order rotation=$rotation", true, mapped.poseData.single().uprightOrderValid)
            assertEquals(
                "eye angle rotation=$rotation",
                0f,
                requireNotNull(mapped.poseData.single().eyeLineAngleDegrees),
                0.001f
            )
        }
    }

    @Test
    fun missingEyeLandmarkDoesNotInvalidateRecoveredFaceMapping() {
        val missingEye = MlKitFacePoint(Float.NaN, Float.NaN)
        val face = MlKitFaceBox(
            score = 1f,
            left = 100f,
            top = 80f,
            right = 300f,
            bottom = 380f,
            keypoints = listOf(MlKitFacePoint(230f, 150f), missingEye)
        )
        val pose = MlKitFacePose(
            eulerXDegrees = 0f,
            eulerYDegrees = 0f,
            eulerZDegrees = 0f,
            leftEyeContour = emptyList(),
            rightEyeContour = emptyList(),
            leftEyeCenterFromContour = false,
            rightEyeCenterFromContour = false
        )

        val mapped = requireNotNull(
            mapRecoveryDetection(
                MlKitFaceDetectionResult(
                    faceCount = 1,
                    eligibleFaceCount = 1,
                    elapsedNanos = 0L,
                    faces = listOf(face),
                    poseData = listOf(pose)
                ),
                640,
                480,
                90
            )
        )

        assertEquals(1, mapped.faces.size)
        assertEquals(missingEye, mapped.faces.single().keypoints[1])
        assertNull(mapped.poseData.single().eyeLineAngleDegrees)
        assertEquals(false, mapped.poseData.single().uprightOrderValid)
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