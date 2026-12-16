package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OrientationFrameAdmissionTest {
    @Test
    fun rotationChangeClosesAdmissionBeforeTargetIsUpdated() {
        val gate = OrientationFrameAdmission(0)
        gate.requestRotation(1)
        assertNull(gate.tryBeginFrame(0))
        assertNull(gate.tryBeginFrame(1))
        val ticket = gate.beginReset(1)
        assertNotNull(ticket)
        assertEquals(OrientationFrameAdmission.ResetResult.REOPENED, gate.completeReset(ticket!!, true))
        // The matching frame observed before reset already consumed the drain barrier.
        assertNotNull(gate.tryBeginFrame(1))
    }

    @Test
    fun abaDoesNotAllowObsoleteResetToReopenAdmission() {
        val gate = OrientationFrameAdmission(0)
        gate.requestRotation(1)
        val obsolete = gate.beginReset(1)!!
        gate.requestRotation(0)
        val current = gate.beginReset(0)!!
        assertEquals(OrientationFrameAdmission.ResetResult.STALE, gate.completeReset(obsolete, true))
        assertNull(gate.tryBeginFrame(0))
        assertEquals(OrientationFrameAdmission.ResetResult.REOPENED, gate.completeReset(current, true))
        assertNotNull(gate.tryBeginFrame(0))
    }

    @Test
    fun repeatedSameRotationDoesNotAdvanceGenerationOrCloseHealthySession() {
        val gate = OrientationFrameAdmission(2)
        val before = gate.tryBeginFrame(2)
        gate.requestRotation(2)
        assertEquals(before, gate.tryBeginFrame(2))
    }

    @Test
    fun failedResetKeepsAdmissionClosed() {
        val gate = OrientationFrameAdmission(0)
        gate.requestRotation(3)
        val ticket = gate.beginReset(3)!!
        assertEquals(OrientationFrameAdmission.ResetResult.FAILED, gate.completeReset(ticket, false))
        assertFalse(gate.isHealthy())
        assertNull(gate.tryBeginFrame(3))
    }

    @Test
    fun closedGateRejectsFramesAndResetCompletion() {
        val gate = OrientationFrameAdmission(0)
        gate.requestRotation(1)
        val ticket = gate.beginReset(1)!!
        gate.close()
        assertNull(gate.tryBeginFrame(1))
        assertEquals(OrientationFrameAdmission.ResetResult.CLOSED, gate.completeReset(ticket, true))
        assertFalse(gate.isHealthy())
    }

    @Test
    fun targetMismatchCannotStartResetOrAdmitFrame() {
        val gate = OrientationFrameAdmission(0)
        gate.requestRotation(1)
        assertNull(gate.beginReset(0))
        assertNull(gate.tryBeginFrame(0))
    }
    @Test
    fun onlyOneResetAttemptCanBeInFlightAndCompletionIsSingleUse() {
        val gate = OrientationFrameAdmission(0)
        gate.requestRotation(1)
        val first = gate.beginReset(1)!!
        assertNull(gate.beginReset(1))
        assertEquals(OrientationFrameAdmission.ResetResult.REOPENED, gate.completeReset(first, true))
        assertEquals(OrientationFrameAdmission.ResetResult.STALE, gate.completeReset(first, true))
        assertNull(gate.tryBeginFrame(1))
        assertNotNull(gate.tryBeginFrame(1))
    }

    @Test
    fun rapidAbaWithCoalescedApplyKeepsOnlyLatestRotationAdmissible() {
        val gate = OrientationFrameAdmission(0)
        gate.requestRotation(1)
        val obsolete = gate.beginReset(1)!!
        // The sensor observes the return to A before the queued camera update runs.
        gate.requestRotation(0)
        assertNull(gate.tryBeginFrame(0))
        // The coalesced executor applies only the latest target, A.
        val current = gate.beginReset(0)!!
        assertEquals(OrientationFrameAdmission.ResetResult.STALE, gate.completeReset(obsolete, true))
        assertEquals(OrientationFrameAdmission.ResetResult.REOPENED, gate.completeReset(current, true))
        assertNotNull(gate.tryBeginFrame(0))
        assertNull(gate.tryBeginFrame(1))
    }

    @Test
    fun supersededResetIsNotCurrentBeforeCoalescedApplyStartsReplacement() {
        val gate = OrientationFrameAdmission(0)
        gate.requestRotation(1)
        val obsolete = gate.beginReset(1)!!
        assertTrue(gate.isResetCurrent(obsolete))

        // The sensor observes the return to A synchronously, before the queued
        // CameraExecutor applies the coalesced A target and creates its ticket.
        gate.requestRotation(0)
        assertFalse(gate.isResetCurrent(obsolete))
        assertEquals(OrientationFrameAdmission.ResetResult.STALE, gate.completeReset(obsolete, false))
        assertNull(gate.tryBeginFrame(0))

        val current = gate.beginReset(0)!!
        assertTrue(gate.isResetCurrent(current))
        assertEquals(OrientationFrameAdmission.ResetResult.REOPENED, gate.completeReset(current, true))
        assertFalse(gate.isResetCurrent(current))
    }

    @Test
    fun staleFailedResetCannotPoisonCurrentAbaTicket() {
        val gate = OrientationFrameAdmission(0)
        gate.requestRotation(1)
        val obsolete = gate.beginReset(1)!!
        gate.requestRotation(0)
        val current = gate.beginReset(0)!!
        assertEquals(OrientationFrameAdmission.ResetResult.STALE, gate.completeReset(obsolete, false))
        assertNull(gate.tryBeginFrame(0))
        assertEquals(OrientationFrameAdmission.ResetResult.REOPENED, gate.completeReset(current, true))
        assertNotNull(gate.tryBeginFrame(0))
    }

    @Test
    fun admittedFrameEpochBecomesStaleImmediatelyOnPhysicalRotationRequest() {
        val gate = OrientationFrameAdmission(0)
        val frameEpoch = gate.tryBeginFrame(0)!!
        gate.requestRotation(1)
        assertFalse(gate.isGenerationCurrent(frameEpoch))
        assertNull(gate.tryBeginFrame(0))
    }

    @Test
    fun admittedFrameEpochRemainsCurrentUntilOrientationRequestChangesIt() {
        val gate = OrientationFrameAdmission(3)
        val frameEpoch = gate.tryBeginFrame(3)!!
        assertTrue(gate.isGenerationCurrent(frameEpoch))
        gate.requestRotation(3)
        assertTrue(gate.isGenerationCurrent(frameEpoch))
        gate.requestRotation(2)
        assertFalse(gate.isGenerationCurrent(frameEpoch))
    }

    @Test
    fun failedResetCanBeRetriedButOldTicketCannotCompleteRetry() {
        val gate = OrientationFrameAdmission(0)
        gate.requestRotation(1)
        val failed = gate.beginReset(1)!!
        assertEquals(OrientationFrameAdmission.ResetResult.FAILED, gate.completeReset(failed, false))
        val retry = gate.beginReset(1)!!
        assertEquals(OrientationFrameAdmission.ResetResult.STALE, gate.completeReset(failed, true))
        assertNull(gate.tryBeginFrame(1))
        assertEquals(OrientationFrameAdmission.ResetResult.REOPENED, gate.completeReset(retry, true))
    }

    @Test
    fun firstFrameDuringResetConsumesDrainBarrier() {
        val gate = OrientationFrameAdmission(0)
        gate.requestRotation(2)
        assertNull(gate.tryBeginFrame(2)) // Buffered frame is discarded before reset.
        val ticket = gate.beginReset(2)!!
        assertEquals(OrientationFrameAdmission.ResetResult.REOPENED, gate.completeReset(ticket, true))
        assertNotNull(gate.tryBeginFrame(2))
    }

    @Test
    fun secondRotationRearmsDrainBarrier() {
        val gate = OrientationFrameAdmission(0)
        gate.requestRotation(1)
        assertNull(gate.tryBeginFrame(1))
        val first = gate.beginReset(1)!!
        assertEquals(OrientationFrameAdmission.ResetResult.REOPENED, gate.completeReset(first, true))
        assertNotNull(gate.tryBeginFrame(1))

        gate.requestRotation(2)
        val second = gate.beginReset(2)!!
        assertEquals(OrientationFrameAdmission.ResetResult.REOPENED, gate.completeReset(second, true))
        assertNull(gate.tryBeginFrame(2))
        assertNotNull(gate.tryBeginFrame(2))
    }

}

