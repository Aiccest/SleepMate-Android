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
    fun unsupportedRotationAndInvalidDimensionsAreRejected() {
        assertFalse(hasExpectedOrientedFrameDimensions(640, 480, 45, 640, 480))
        assertFalse(hasExpectedOrientedFrameDimensions(0, 480, 0, 0, 480))
        assertFalse(hasExpectedOrientedFrameDimensions(640, 480, 90, 480, 0))
    }
}
