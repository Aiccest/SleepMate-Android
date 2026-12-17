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
    fun tiltThresholdRejectsSmallAngleButDetectsAboutTenDegrees() {
        val baseline = AccelerometerReference(0f, 0f, gravity)
        fun rotated(angleDegrees: Double): Triple<Float, Float, Float> {
            val radians = Math.toRadians(angleDegrees)
            val x = (gravity * kotlin.math.sin(radians)).toFloat()
            val z = (gravity * kotlin.math.cos(radians)).toFloat()
            return Triple(x, 0f, z)
        }

        val eightDegrees = rotated(8.0)
        assertFalse(
            isAccelerometerMotion(
                magnitude = gravity,
                x = eightDegrees.first,
                y = eightDegrees.second,
                z = eightDegrees.third,
                reference = baseline,
                gravityMagnitude = gravity,
                magnitudeThreshold = 1.0f,
                orientationDeltaThreshold = 1.5f
            )
        )

        val tenDegrees = rotated(10.0)
        assertTrue(
            isAccelerometerMotion(
                magnitude = gravity,
                x = tenDegrees.first,
                y = tenDegrees.second,
                z = tenDegrees.third,
                reference = baseline,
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
