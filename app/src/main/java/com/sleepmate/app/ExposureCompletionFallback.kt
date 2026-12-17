package com.sleepmate.app

/**
 * Waits for rare CameraX completion-listener registration failures without occupying
 * the single-thread camera executor that must continue draining Analyzer callbacks.
 */
internal object ExposureCompletionFallback {
    fun dispatch(task: Runnable): Boolean {
        return try {
            Thread(task, "SleepMate-exposure-completion-fallback").apply {
                isDaemon = true
                start()
            }
            true
        } catch (_: Throwable) {
            // Never run a potentially unbounded hardware wait on the caller (often Main).
            // The request remains reserved; camera teardown will detach the use case.
            false
        }
    }
}
