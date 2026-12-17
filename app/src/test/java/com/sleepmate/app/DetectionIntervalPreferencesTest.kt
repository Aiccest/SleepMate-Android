package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Test

class DetectionIntervalPreferencesTest {
    @Test
    fun keepsEveryAllowedIntervalUnchanged() {
        listOf(5, 10, 15, 20, 25, 30).forEach { minutes ->
            assertEquals(minutes, DetectionIntervalPreferences.normalizeMinutes(minutes))
        }
    }

    @Test
    fun normalizesValuesToTheNearestSupportedInterval() {
        assertEquals(5, DetectionIntervalPreferences.normalizeMinutes(7))
        assertEquals(10, DetectionIntervalPreferences.normalizeMinutes(8))
        assertEquals(10, DetectionIntervalPreferences.normalizeMinutes(12))
        assertEquals(15, DetectionIntervalPreferences.normalizeMinutes(13))
        assertEquals(25, DetectionIntervalPreferences.normalizeMinutes(27))
        assertEquals(30, DetectionIntervalPreferences.normalizeMinutes(28))
    }

    @Test
    fun normalizesExtremeIntegersWithoutOverflow() {
        assertEquals(5, DetectionIntervalPreferences.normalizeMinutes(Int.MIN_VALUE))
        assertEquals(30, DetectionIntervalPreferences.normalizeMinutes(Int.MAX_VALUE))
    }
}
