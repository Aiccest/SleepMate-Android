package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CameraFrameRotationGeometryTest {
    @Test
    fun zeroAndHalfTurnKeepFrameDimensions() {
        assertTrue(hasExpectedOrientedFrameDimensions(640, 480, 0, 640, 480))
        assertTrue(hasExpectedOrientedFrameDimensions(640, 480, 180, 640, 480))
    }

    @Test
    fun quarterTurnsSwapFrameDimensions() {
        assertTrue(hasExpectedOrientedFrameDimensions(640, 480, 90, 480, 640))
        assertTrue(hasExpectedOrientedFrameDimensions(640, 480, 270, 480, 640))
    }

    @Test
    fun mismatchedDimensionsAreRejected() {
        assertFalse(hasExpectedOrientedFrameDimensions(640, 480, 90, 640, 480))
        assertFalse(hasExpectedOrientedFrameDimensions(640, 480, 0, 480, 640))
    }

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
    fun unsupportedRotationAndInvalidDimensionsAreRejected() {
        assertFalse(hasExpectedOrientedFrameDimensions(640, 480, 45, 640, 480))
        assertFalse(hasExpectedOrientedFrameDimensions(0, 480, 0, 0, 480))
        assertFalse(hasExpectedOrientedFrameDimensions(640, 480, 90, 480, 0))
    }
}
