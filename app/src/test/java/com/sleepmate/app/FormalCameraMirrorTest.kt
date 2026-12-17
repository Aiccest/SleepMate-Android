package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FormalCameraMirrorTest {

    private fun result(timestampNs: Long = 123L) = FormalCameraMirror.FrameResult(
        timestampNs = timestampNs,
        cameraRotationDegrees = 0,
        frameWidth = 640,
        frameHeight = 480,
        faceCount = 1,
        acceptedFaceCount = 1,
        targetIndex = 0,
        leftEyeProbability = 0.9f,
        rightEyeProbability = 0.8f,
        frameState = "OPEN",
        unknownCause = null,
        recoveryRotationDegrees = 0,
        recoveryAttempts = 0,
        elapsedMs = 12.5,
        overlay = FormalCameraMirror.FaceOverlay(
            left = 100f,
            top = 80f,
            right = 260f,
            bottom = 300f,
            leftEye = 150f to 160f,
            rightEye = 210f to 160f
        )
    )

    @Test
    fun onlyCurrentWindowResultsArePublishedAndWindowEndClearsActiveState() {
        FormalCameraMirror.stopAll()
        val subscription = FormalCameraMirror.subscribe()
        try {
            FormalCameraMirror.beginWindow(42L)

            FormalCameraMirror.publishResult(41L, result())
            assertNull(FormalCameraMirror.snapshot.value.result)

            FormalCameraMirror.publishResult(42L, result())
            assertTrue(FormalCameraMirror.snapshot.value.active)
            assertEquals(42L, FormalCameraMirror.snapshot.value.windowId)
            assertEquals(123L, FormalCameraMirror.snapshot.value.result?.timestampNs)
            assertEquals("OPEN", FormalCameraMirror.snapshot.value.result?.frameState)

            FormalCameraMirror.publishExposure(42L, "曝光反馈测试")
            subscription.close()
            assertTrue(FormalCameraMirror.snapshot.value.active)
            assertNull(FormalCameraMirror.snapshot.value.result)
            assertEquals("曝光反馈测试", FormalCameraMirror.snapshot.value.exposureDiagnostic)

            // A stale completion from a previous window cannot close the current one.
            FormalCameraMirror.endWindow(41L)
            assertTrue(FormalCameraMirror.snapshot.value.active)

            FormalCameraMirror.endWindow(42L)
            assertFalse(FormalCameraMirror.snapshot.value.active)
            assertNull(FormalCameraMirror.snapshot.value.result)
        } finally {
            subscription.close()
            FormalCameraMirror.stopAll()
        }
    }

    @Test
    fun finalExposureSummaryCanUpdateAfterCameraWindowHasClosed() {
        FormalCameraMirror.stopAll()
        val subscription = FormalCameraMirror.subscribe()
        try {
            FormalCameraMirror.beginWindow(88L)
            FormalCameraMirror.endWindow(88L)

            FormalCameraMirror.publishExposureSummary(88L, "本窗口曝光总结")

            assertFalse(FormalCameraMirror.snapshot.value.active)
            assertEquals("本窗口曝光总结", FormalCameraMirror.snapshot.value.exposureDiagnostic)

            // A late live callback from the ended window must not overwrite its summary.
            FormalCameraMirror.publishExposure(88L, "迟到的曝光反馈")
            assertEquals("本窗口曝光总结", FormalCameraMirror.snapshot.value.exposureDiagnostic)
        } finally {
            subscription.close()
            FormalCameraMirror.stopAll()
        }
    }

    @Test
    fun resultsAreNotRetainedWhenThereIsNoExperimentSubscriber() {
        FormalCameraMirror.stopAll()
        FormalCameraMirror.beginWindow(77L)

        FormalCameraMirror.publishResult(77L, result(777L))

        assertTrue(FormalCameraMirror.snapshot.value.active)
        assertNull(FormalCameraMirror.snapshot.value.result)
        FormalCameraMirror.endWindow(77L)
    }

    @Test
    fun closingOneOfMultipleSubscribersKeepsMirrorStateForRemainingSubscriber() {
        FormalCameraMirror.stopAll()
        val first = FormalCameraMirror.subscribe()
        val second = FormalCameraMirror.subscribe()
        try {
            FormalCameraMirror.beginWindow(99L)
            FormalCameraMirror.publishResult(99L, result(999L))

            first.close()

            assertTrue(FormalCameraMirror.snapshot.value.active)
            assertEquals(999L, FormalCameraMirror.snapshot.value.result?.timestampNs)

            second.close()

            assertTrue(FormalCameraMirror.snapshot.value.active)
            assertNull(FormalCameraMirror.snapshot.value.result)
        } finally {
            first.close()
            second.close()
            FormalCameraMirror.stopAll()
        }
    }
}
