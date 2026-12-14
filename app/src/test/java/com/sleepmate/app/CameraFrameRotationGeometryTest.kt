package com.sleepmate.app

import org.junit.Assert.assertTrue
import org.junit.Test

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
    fun recoveredCoordinateMappingRejectsInvalidRotationAndDimensions() {
        val point = MlKitFacePoint(1f, 2f)
        assertTrue(mapRecoveredPointToCameraX(point, 100, 80, 45) == null)
        assertTrue(mapRecoveredPointToCameraX(point, 0, 80, 90) == null)
    }

}
