package com.sleepmate.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CameraExecutorShutdownPolicyTest {
    @Test
    fun executorRemainsAliveUntilCameraAnalysisIsDetached() {
        assertFalse(
            shouldShutdownCameraExecutor(
                detectorClosing = true,
                inFlightDetectorTasks = 0,
                cameraAnalysisDetached = false
            )
        )
    }

    @Test
    fun executorRemainsAliveWhileDetectorTasksAreInFlight() {
        assertFalse(
            shouldShutdownCameraExecutor(
                detectorClosing = true,
                inFlightDetectorTasks = 1,
                cameraAnalysisDetached = true
            )
        )
    }

    @Test
    fun executorRemainsAliveUntilDetectorClosingBegins() {
        assertFalse(
            shouldShutdownCameraExecutor(
                detectorClosing = false,
                inFlightDetectorTasks = 0,
                cameraAnalysisDetached = true
            )
        )
    }

    @Test
    fun executorShutsDownOnlyAfterDetachAndTaskDrain() {
        assertTrue(
            shouldShutdownCameraExecutor(
                detectorClosing = true,
                inFlightDetectorTasks = 0,
                cameraAnalysisDetached = true
            )
        )
    }
}
