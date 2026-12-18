package com.sleepmate.app

import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.yield
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CameraSessionGateTest {
    @Test
    fun manualPreviewLeaseExcludesFormalCameraUntilReleased() = runBlocking {
        val lease = CameraSessionGate.tryAcquireManual()
        assertNotNull(lease)
        var formalEntered = false
        val formal = launch {
            CameraSessionGate.withFormalOwner {
                formalEntered = true
            }
        }

        yield()
        assertFalse(formalEntered)
        lease!!.close()
        formal.join()
        assertTrue(formalEntered)
    }

    @Test
    fun formalCameraOwnershipRejectsManualPreview() = runBlocking {
        CameraSessionGate.withFormalOwner {
            assertNull(CameraSessionGate.tryAcquireManual())
        }
    }
}
