package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class EyeLandmarkGeometryTest {
    @Test
    fun horizontalEyeLineHasZeroRoll() {
        assertEquals(0f, eyeLineAngleDegrees(MlKitFacePoint(10f, 20f), MlKitFacePoint(30f, 20f))!!, 0.001f)
    }

    @Test
    fun diagonalEyeLinePreservesSignedRoll() {
        assertEquals(45f, eyeLineAngleDegrees(MlKitFacePoint(0f, 0f), MlKitFacePoint(10f, 10f))!!, 0.001f)
        assertEquals(-45f, eyeLineAngleDegrees(MlKitFacePoint(0f, 10f), MlKitFacePoint(10f, 0f))!!, 0.001f)
    }

    @Test
    fun reversedEyeOrderIsNormalizedToNinetyDegreeRange() {
        assertEquals(45f, eyeLineAngleDegrees(MlKitFacePoint(10f, 10f), MlKitFacePoint(0f, 0f))!!, 0.001f)
        assertEquals(-45f, eyeLineAngleDegrees(MlKitFacePoint(10f, 0f), MlKitFacePoint(0f, 10f))!!, 0.001f)
    }

    @Test
    fun invalidOrCoincidentEyePointsDoNotProduceRoll() {
        assertNull(eyeLineAngleDegrees(MlKitFacePoint(Float.NaN, 0f), MlKitFacePoint(1f, 1f)))
        assertNull(eyeLineAngleDegrees(MlKitFacePoint(1f, 1f), MlKitFacePoint(1f, 1f)))
    }

}
