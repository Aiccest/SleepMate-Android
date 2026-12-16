package com.sleepmate.app

internal object MotionSampleContinuityPolicy {
    fun shouldResetStillness(
        previousSampleAtElapsedMs: Long,
        currentSampleAtElapsedMs: Long,
        staleTimeoutMs: Long
    ): Boolean = previousSampleAtElapsedMs > 0L &&
        currentSampleAtElapsedMs - previousSampleAtElapsedMs > staleTimeoutMs
}
