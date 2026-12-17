package com.sleepmate.app

import android.hardware.SensorManager
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MotionSensorAccuracyPolicyTest {
    @Test
    fun unreliableAccelerometerAccuracyCannotSupportStillness() {
        assertFalse(isMotionSensorAccuracyReliable(SensorManager.SENSOR_STATUS_UNRELIABLE))
    }

    @Test
    fun unknownAccuracyStatesCannotSupportStillness() {
        assertFalse(isMotionSensorAccuracyReliable(-1))
        assertFalse(isMotionSensorAccuracyReliable(SensorManager.SENSOR_STATUS_UNRELIABLE))
        assertFalse(isMotionSensorAccuracyReliable(SensorManager.SENSOR_STATUS_ACCURACY_HIGH + 1))
    }

    @Test
    fun lowMediumAndHighAccuracyRemainUsable() {
        assertTrue(isMotionSensorAccuracyReliable(SensorManager.SENSOR_STATUS_ACCURACY_LOW))
        assertTrue(isMotionSensorAccuracyReliable(SensorManager.SENSOR_STATUS_ACCURACY_MEDIUM))
        assertTrue(isMotionSensorAccuracyReliable(SensorManager.SENSOR_STATUS_ACCURACY_HIGH))
    }
}
