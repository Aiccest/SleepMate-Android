package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AccelerometerMotionPolicyTest {
    private val gravity = 9.80665f

    @Test
    fun detectsRotationEvenWhenGravityMagnitudeDoesNotChange() {
        val baseline = AccelerometerReference(0f, 0f, gravity)

        assertFalse(
            isAccelerometerMotion(
                magnitude = gravity,
                x = 0f,
                y = 0f,
                z = gravity,
                reference = baseline,
                gravityMagnitude = gravity,
                magnitudeThreshold = 1.0f,
                orientationDeltaThreshold = 1.5f
            )
        )
        assertTrue(
            isAccelerometerMotion(
                magnitude = gravity,
                x = gravity,
                y = 0f,
                z = 0f,
                reference = baseline,
                gravityMagnitude = gravity,
                magnitudeThreshold = 1.0f,
                orientationDeltaThreshold = 1.5f
            )
        )
    }

    @Test
    fun detectsLinearAccelerationUsingExistingMagnitudeThreshold() {
        assertTrue(
            isAccelerometerMotion(
                magnitude = gravity + 1.1f,
                x = 0f,
                y = 0f,
                z = gravity + 1.1f,
                reference = AccelerometerReference(0f, 0f, gravity),
                gravityMagnitude = gravity,
                magnitudeThreshold = 1.0f,
                orientationDeltaThreshold = 1.5f
            )
        )
    }

    @Test
    fun acceptsStableGravityVectorAndSmallSensorNoise() {
        assertFalse(
            isAccelerometerMotion(
                magnitude = gravity,
                x = 0.2f,
                y = 0f,
                z = gravity,
                reference = AccelerometerReference(0f, 0f, gravity),
                gravityMagnitude = gravity,
                magnitudeThreshold = 1.0f,
                orientationDeltaThreshold = 1.5f
            )
        )
    }

    @Test
    fun firstSampleEstablishesBaselineWithoutInventingRotation() {
        assertFalse(
            isAccelerometerMotion(
                magnitude = gravity,
                x = 0f,
                y = gravity,
                z = 0f,
                reference = null,
                gravityMagnitude = gravity,
                magnitudeThreshold = 1.0f,
                orientationDeltaThreshold = 1.5f
            )
        )
    }
}
