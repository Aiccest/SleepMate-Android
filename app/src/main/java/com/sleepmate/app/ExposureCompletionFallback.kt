package com.sleepmate.app

/**
 * Waits for rare CameraX completion-listener registration failures without occupying
 * the single-thread camera executor that must continue draining Analyzer callbacks.
 */
internal object ExposureCompletionFallback {
    fun dispatch(
        task: Runnable,
        startWorker: (Runnable) -> Unit = { command ->
            Thread(command, "SleepMate-exposure-completion-fallback").apply {
                isDaemon = true
                start()
            }
        }
    ): Boolean {
        return try {
            startWorker(task)
            true
        } catch (_: Exception) {
            // Never run a potentially unbounded hardware wait on the caller (often Main).
            // The request remains reserved. The controller's close path separately
            // clears submitted Camera2 interop options if no waiter can drain it.
            false
        }
    }
}
