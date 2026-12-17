package com.sleepmate.app

/**
 * Waits for rare CameraX completion-listener registration failures without occupying
 * the single-thread camera executor that must continue draining Analyzer callbacks.
 */
internal object ExposureCompletionFallback {
    fun dispatch(task: Runnable) {
        try {
            Thread(task, "SleepMate-exposure-completion-fallback").apply {
                isDaemon = true
                start()
            }
        } catch (_: Throwable) {
            // Thread creation can fail under severe resource pressure. In that
            // last-resort case, retain request ownership rather than dropping cleanup.
            task.run()
        }
    }
}
