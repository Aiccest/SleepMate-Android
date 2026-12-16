package com.sleepmate.app

/**
 * UI- and camera-window-independent admission barrier for orientation changes.
 *
 * Call requestRotation from the physical-orientation callback, before dispatching
 * any Preview/Analysis target updates. Frame admission and reset completion use
 * the same monitor so a frame cannot enter an obsolete coordinate space.
 *
 * Camera window ownership, ImageProxy lifetime and in-flight draining deliberately
 * remain with the caller.
 */
internal class OrientationFrameAdmission(initialRotation: Int) {
    data class ResetTicket internal constructor(
        val generation: Long,
        val rotation: Int,
        internal val attemptId: Long
    )

    enum class ResetResult {
        REOPENED,
        FAILED,
        STALE,
        CLOSED
    }

    private val lock = Any()
    private var requestedRotation = initialRotation
    private var generation = 0L
    private var healthy = true
    private var closed = false
    private var nextResetAttemptId = 0L
    private var activeResetTicket: ResetTicket? = null
    // KEEP_ONLY_LATEST can deliver one frame buffered before the rotation request
    // after the detector reset has already completed. Drop the first matching frame.
    private var discardNextFrameAfterRotation = false

    /** Returns the current generation; changed rotations close admission immediately. */
    fun requestRotation(rotation: Int): Long = synchronized(lock) {
        if (!closed && requestedRotation != rotation) {
            requestedRotation = rotation
            generation++
            healthy = false
            activeResetTicket = null
            discardNextFrameAfterRotation = true
        }
        generation
    }

    /** Atomically reserves a frame in the currently requested coordinate space. */
    fun tryBeginFrame(actualTargetRotation: Int): Long? = synchronized(lock) {
        if (closed || actualTargetRotation != requestedRotation) {
            null
        } else if (discardNextFrameAfterRotation) {
            // Consume this barrier even while reset is pending. If no buffered frame
            // arrives until after reset, the first post-reset frame is discarded instead.
            discardNextFrameAfterRotation = false
            null
        } else if (!healthy) {
            null
        } else {
            generation
        }
    }

    /** Captures the exact reset request that may later reopen admission. */
    fun beginReset(actualTargetRotation: Int): ResetTicket? = synchronized(lock) {
        if (closed || healthy || activeResetTicket != null ||
            actualTargetRotation != requestedRotation
        ) {
            null
        } else {
            ResetTicket(generation, requestedRotation, ++nextResetAttemptId).also {
                activeResetTicket = it
            }
        }
    }

    /** True only while this exact reset ticket still owns the current orientation. */
    fun isResetCurrent(ticket: ResetTicket): Boolean = synchronized(lock) {
        !closed && !healthy &&
            ticket.generation == generation &&
            ticket.rotation == requestedRotation &&
            activeResetTicket == ticket
    }

    /**
     * A stale completion can never reopen a newer orientation. Failure leaves
     * admission closed until the owner invalidates/recreates its camera session.
     */
    fun completeReset(ticket: ResetTicket, succeeded: Boolean): ResetResult =
        synchronized(lock) {
            if (closed) return@synchronized ResetResult.CLOSED
            if (ticket.generation != generation ||
                ticket.rotation != requestedRotation ||
                activeResetTicket != ticket
            ) return@synchronized ResetResult.STALE
            activeResetTicket = null
            if (!succeeded) return@synchronized ResetResult.FAILED
            healthy = true
            ResetResult.REOPENED
        }

    fun close() = synchronized(lock) {
        closed = true
        healthy = false
        activeResetTicket = null
        generation++
    }

    /** True only while a frame's captured orientation epoch is still current. */
    fun isGenerationCurrent(frameGeneration: Long): Boolean = synchronized(lock) {
        !closed && healthy && generation == frameGeneration
    }

    fun isHealthy(): Boolean = synchronized(lock) { !closed && healthy }
}
