package com.sleepmate.app

import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class CameraFrameRotationGeometryTest {
    @Test
    fun negativeAndOverflowRotationsNormalizeToCameraXRange() {
        assertTrue(normalizeCameraRotationDegrees(-90) == 270)
        assertTrue(normalizeCameraRotationDegrees(450) == 90)
        assertTrue(normalizeCameraRotationDegrees(720) == 0)
    }

    @Test
    fun bitmapFreeFrameDimensionsMatchCameraXRotationMetadata() {
        assertTrue(orientedFrameDimensions(640, 480, 0) == (640 to 480))
        assertTrue(orientedFrameDimensions(640, 480, 90) == (480 to 640))
        assertTrue(orientedFrameDimensions(640, 480, 180) == (640 to 480))
        assertTrue(orientedFrameDimensions(640, 480, 270) == (480 to 640))
    }

    @Test
    fun bitmapFreeFrameDimensionsRejectInvalidInputs() {
        assertTrue(orientedFrameDimensions(640, 480, 45) == null)
        assertTrue(orientedFrameDimensions(0, 480, 0) == null)
        assertTrue(orientedFrameDimensions(640, -1, 90) == null)
    }
    @Test
    fun recoveredQuarterTurnPointsMapBackToCameraXCoordinates() {
        val point = MlKitFacePoint(20f, 30f)
        assertTrue(mapRecoveredPointToCameraX(point, 100, 80, 0) == point)
        assertTrue(mapRecoveredPointToCameraX(MlKitFacePoint(50f, 20f), 100, 80, 90) == MlKitFacePoint(20f, 30f))
        assertTrue(mapRecoveredPointToCameraX(MlKitFacePoint(80f, 50f), 100, 80, 180) == MlKitFacePoint(20f, 30f))
        assertTrue(mapRecoveredPointToCameraX(MlKitFacePoint(30f, 20f), 100, 80, 270) == MlKitFacePoint(80f, 30f))
    }

    @Test
    fun recoveredFaceBoxMapsAllCornersAndEyeLandmarks() {
        val face = MlKitFaceBox(
            score = 1f,
            left = 10f,
            top = 20f,
            right = 40f,
            bottom = 60f,
            keypoints = listOf(MlKitFacePoint(20f, 30f))
        )
        val mapped = requireNotNull(mapRecoveredFaceBoxToCameraX(face, 100, 80, 90))
        assertTrue(mapped.left == 20f && mapped.right == 60f)
        assertTrue(mapped.top == 40f && mapped.bottom == 70f)
        assertTrue(mapped.keypoints.single() == MlKitFacePoint(30f, 60f))
    }

    @Test
    fun recoveredPoseMapsContoursNoseMouthAndRecomputesFacialOrder() {
        val face = MlKitFaceBox(
            score = 1f,
            left = 20f, top = 10f, right = 80f, bottom = 90f,
            keypoints = listOf(MlKitFacePoint(60f, 30f), MlKitFacePoint(40f, 30f))
        )
        val pose = MlKitFacePose(
            eulerXDegrees = 1f,
            eulerYDegrees = 2f,
            eulerZDegrees = 90f,
            leftEyeContour = listOf(MlKitFacePoint(40f, 30f)),
            rightEyeContour = listOf(MlKitFacePoint(60f, 30f)),
            leftEyeCenterFromContour = true,
            rightEyeCenterFromContour = true,
            noseCenter = MlKitFacePoint(50f, 50f),
            mouthCenter = MlKitFacePoint(50f, 70f)
        )
        val mappedFace = requireNotNull(mapRecoveredFaceBoxToCameraX(face, 100, 100, 180))
        val mapped = requireNotNull(mapRecoveredFacePoseToCameraX(pose, mappedFace, 100, 100, 180))
        assertTrue(mapped.leftEyeContour.single() == MlKitFacePoint(60f, 70f))
        assertTrue(mapped.rightEyeContour.single() == MlKitFacePoint(40f, 70f))
        assertTrue(mapped.noseCenter == MlKitFacePoint(50f, 50f))
        assertTrue(mapped.mouthCenter == MlKitFacePoint(50f, 30f))
        assertTrue(mapped.eulerXDegrees == 1f && mapped.eulerYDegrees == 2f && mapped.eulerZDegrees == 90f)
        assertTrue(mapped.eyeLineAngleDegrees == 0f)
        assertTrue(!mapped.uprightOrderValid)
        assertTrue(mapped.uprightOrderReason == "鼻部未位于双眼下方")
    }

    @Test
    fun recoveredQuarterTurnPoseGeometryMapsBackForBothDirections() {
        val face = MlKitFaceBox(
            score = 1f,
            left = 10f, top = 10f, right = 70f, bottom = 90f,
            keypoints = listOf(MlKitFacePoint(50f, 30f), MlKitFacePoint(30f, 30f))
        )
        val pose = MlKitFacePose(
            eulerXDegrees = 3f,
            eulerYDegrees = 4f,
            eulerZDegrees = 35f,
            leftEyeContour = listOf(MlKitFacePoint(30f, 30f)),
            rightEyeContour = listOf(MlKitFacePoint(50f, 30f)),
            leftEyeCenterFromContour = false,
            rightEyeCenterFromContour = false,
            noseCenter = MlKitFacePoint(40f, 50f),
            mouthCenter = MlKitFacePoint(40f, 70f)
        )

        val clockwiseFace = requireNotNull(mapRecoveredFaceBoxToCameraX(face, 100, 80, 90))
        val clockwisePose = requireNotNull(
            mapRecoveredFacePoseToCameraX(pose, clockwiseFace, 100, 80, 90)
        )
        assertTrue(clockwiseFace.left == 10f && clockwiseFace.right == 90f)
        assertTrue(clockwiseFace.top == 10f && clockwiseFace.bottom == 70f)
        assertTrue(clockwisePose.leftEyeContour.single() == MlKitFacePoint(30f, 50f))
        assertTrue(clockwisePose.rightEyeContour.single() == MlKitFacePoint(30f, 30f))
        assertTrue(clockwisePose.noseCenter == MlKitFacePoint(50f, 40f))
        assertTrue(clockwisePose.mouthCenter == MlKitFacePoint(70f, 40f))
        assertTrue(clockwisePose.eulerZDegrees == 35f)

        val counterClockwiseFace = requireNotNull(mapRecoveredFaceBoxToCameraX(face, 100, 80, 270))
        val counterClockwisePose = requireNotNull(
            mapRecoveredFacePoseToCameraX(pose, counterClockwiseFace, 100, 80, 270)
        )
        assertTrue(counterClockwiseFace.left == 10f && counterClockwiseFace.right == 90f)
        assertTrue(counterClockwiseFace.top == 10f && counterClockwiseFace.bottom == 70f)
        assertTrue(counterClockwisePose.leftEyeContour.single() == MlKitFacePoint(70f, 30f))
        assertTrue(counterClockwisePose.rightEyeContour.single() == MlKitFacePoint(70f, 50f))
        assertTrue(counterClockwisePose.noseCenter == MlKitFacePoint(50f, 40f))
        assertTrue(counterClockwisePose.mouthCenter == MlKitFacePoint(30f, 40f))
        assertTrue(counterClockwisePose.eulerZDegrees == 35f)
    }

    @Test
    fun recoveredCoordinateMappingRejectsInvalidRotationAndDimensions() {
        val point = MlKitFacePoint(1f, 2f)
        assertTrue(mapRecoveredPointToCameraX(point, 100, 80, 45) == null)
        assertTrue(mapRecoveredPointToCameraX(point, 0, 80, 90) == null)
    }


    @Test
    fun baseCameraRotationAndAdditionalRecoveryKeepOneCoordinateSpace() {
        val sourceWidth = 640
        val sourceHeight = 480
        for (baseRotation in listOf(0, 90, 180, 270)) {
            val baseDimensions = requireNotNull(
                orientedFrameDimensions(sourceWidth, sourceHeight, baseRotation)
            )
            for (recoveryRotation in listOf(-90, 90)) {
                val combinedRotation = normalizeCameraRotationDegrees(
                    baseRotation + recoveryRotation
                )
                val combinedDimensions = requireNotNull(
                    orientedFrameDimensions(sourceWidth, sourceHeight, combinedRotation)
                )
                val pointInCombinedFrame = MlKitFacePoint(
                    combinedDimensions.first * 0.25f,
                    combinedDimensions.second * 0.25f
                )
                val mappedToBase = requireNotNull(
                    mapRecoveredPointToCameraX(
                        pointInCombinedFrame,
                        baseDimensions.first,
                        baseDimensions.second,
                        recoveryRotation
                    )
                )

                val expectedMappedPoint = when (normalizeCameraRotationDegrees(recoveryRotation)) {
                    90 -> MlKitFacePoint(
                        pointInCombinedFrame.y,
                        baseDimensions.second - pointInCombinedFrame.x
                    )
                    270 -> MlKitFacePoint(
                        baseDimensions.first - pointInCombinedFrame.y,
                        pointInCombinedFrame.x
                    )
                    else -> error("Quarter-turn recovery expected")
                }
                assertTrue(
                    "base=$baseRotation recovery=$recoveryRotation expected=$expectedMappedPoint actual=$mappedToBase",
                    mappedToBase == expectedMappedPoint
                )
                assertTrue(
                    "base=$baseRotation recovery=$recoveryRotation dimensions=$combinedDimensions",
                    combinedDimensions.first == baseDimensions.second &&
                        combinedDimensions.second == baseDimensions.first
                )
            }
        }
    }

    @Test
    fun completeRecoveryDetectionMapsBoxLandmarksAndPoseToOneBaseSpaceForBothQuarterTurns() {
        for (baseRotation in listOf(0, 90, 180, 270)) {
            val (baseWidth, baseHeight) = requireNotNull(
                orientedFrameDimensions(640, 480, baseRotation)
            )
            val baseBox = listOf(
                MlKitFacePoint(baseWidth * 0.2f, baseHeight * 0.15f),
                MlKitFacePoint(baseWidth * 0.8f, baseHeight * 0.15f),
                MlKitFacePoint(baseWidth * 0.2f, baseHeight * 0.85f),
                MlKitFacePoint(baseWidth * 0.8f, baseHeight * 0.85f)
            )
            val baseEyes = listOf(
                MlKitFacePoint(baseWidth * 0.38f, baseHeight * 0.35f),
                MlKitFacePoint(baseWidth * 0.62f, baseHeight * 0.35f)
            )
            val baseNose = MlKitFacePoint(baseWidth * 0.5f, baseHeight * 0.5f)
            val baseMouth = MlKitFacePoint(baseWidth * 0.5f, baseHeight * 0.65f)
            val baseLeftContour = listOf(
                MlKitFacePoint(baseWidth * 0.34f, baseHeight * 0.35f),
                MlKitFacePoint(baseWidth * 0.42f, baseHeight * 0.35f)
            )
            val baseRightContour = listOf(
                MlKitFacePoint(baseWidth * 0.58f, baseHeight * 0.35f),
                MlKitFacePoint(baseWidth * 0.66f, baseHeight * 0.35f)
            )
            for (rotation in listOf(90, 180, 270)) {
                fun toRecovered(point: MlKitFacePoint): MlKitFacePoint = when (rotation) {
                    90 -> MlKitFacePoint(baseHeight - point.y, point.x)
                    180 -> MlKitFacePoint(baseWidth - point.x, baseHeight - point.y)
                    else -> MlKitFacePoint(point.y, baseWidth - point.x)
                }

                val recoveredCorners = baseBox.map(::toRecovered)
                val recoveredFace = MlKitFaceBox(
                    score = 0.99f,
                    left = recoveredCorners.minOf { it.x },
                    top = recoveredCorners.minOf { it.y },
                    right = recoveredCorners.maxOf { it.x },
                    bottom = recoveredCorners.maxOf { it.y },
                    keypoints = baseEyes.map(::toRecovered)
                )
                val recoveredPose = MlKitFacePose(
                    eulerXDegrees = 2f,
                    eulerYDegrees = -3f,
                    eulerZDegrees = 42f,
                    leftEyeContour = baseLeftContour.map(::toRecovered),
                    rightEyeContour = baseRightContour.map(::toRecovered),
                    leftEyeCenterFromContour = true,
                    rightEyeCenterFromContour = true,
                    noseCenter = toRecovered(baseNose),
                    mouthCenter = toRecovered(baseMouth)
                )
                val recovered = MlKitFaceDetectionResult(
                    faceCount = 1,
                    eligibleFaceCount = 1,
                    elapsedNanos = 123L,
                    faces = listOf(recoveredFace),
                    poseData = listOf(recoveredPose)
                )

                val mapped = requireNotNull(
                    mapRecoveryDetection(recovered, baseWidth, baseHeight, rotation)
                )
                val face = mapped.faces.single()
                val pose = mapped.poseData.single()

                // Inverse quarter-turn transforms can differ by a few ULPs.
                fun near(actual: Float, expected: Float) = abs(actual - expected) < 0.001f
                fun pointsNear(actual: List<MlKitFacePoint>, expected: List<MlKitFacePoint>) =
                    actual.size == expected.size && actual.zip(expected).all { (a, e) ->
                        near(a.x, e.x) && near(a.y, e.y)
                    }

                assertTrue(near(face.left, baseBox.minOf { it.x }))
                assertTrue(near(face.top, baseBox.minOf { it.y }))
                assertTrue(near(face.right, baseBox.maxOf { it.x }))
                assertTrue(near(face.bottom, baseBox.maxOf { it.y }))
                assertTrue(near(face.right - face.left, baseWidth * 0.6f))
                assertTrue(near(face.bottom - face.top, baseHeight * 0.7f))
                assertTrue(pointsNear(face.keypoints, baseEyes))
                assertTrue(pointsNear(pose.leftEyeContour, baseLeftContour))
                assertTrue(pointsNear(pose.rightEyeContour, baseRightContour))
                assertTrue(pointsNear(listOf(requireNotNull(pose.noseCenter)), listOf(baseNose)))
                assertTrue(pointsNear(listOf(requireNotNull(pose.mouthCenter)), listOf(baseMouth)))
                assertTrue(pose.uprightOrderValid)
                assertTrue(near(requireNotNull(pose.eyeLineAngleDegrees), 0f))
                assertTrue(mapped.eligibleFaceCount == 1)
                assertTrue(mapped.recoveryRotationDegrees == rotation)
                assertTrue(mapped.elapsedNanos == 123L)
            }
        }
    }

    @Test
    fun completeRecoveryDetectionRejectsPoseFaceCountMismatch() {
        val pose = MlKitFacePose(
            eulerXDegrees = 0f,
            eulerYDegrees = 0f,
            eulerZDegrees = 0f,
            leftEyeContour = emptyList(),
            rightEyeContour = emptyList(),
            leftEyeCenterFromContour = false,
            rightEyeCenterFromContour = false
        )
        val mismatched = MlKitFaceDetectionResult(
            faceCount = 1,
            eligibleFaceCount = 1,
            elapsedNanos = 0L,
            faces = emptyList(),
            poseData = listOf(pose)
        )
        assertTrue(mapRecoveryDetection(mismatched, 100, 100, 90) == null)

        val faceWithoutPose = MlKitFaceBox(
            score = 1f,
            left = 10f,
            top = 10f,
            right = 60f,
            bottom = 70f,
            keypoints = listOf(MlKitFacePoint(25f, 30f), MlKitFacePoint(45f, 30f))
        )
        val missingPose = mismatched.copy(
            faceCount = 1,
            faces = listOf(faceWithoutPose),
            poseData = emptyList()
        )
        assertTrue(mapRecoveryDetection(missingPose, 100, 100, 90) == null)
    }


}
