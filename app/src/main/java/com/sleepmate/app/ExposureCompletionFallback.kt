package com.sleepmate.app

import java.util.concurrent.Executor

/**
 * Dispatches rare CameraX completion-drain fallbacks without blocking the caller
 * when the owning executor has already been shut down.
 */
internal object ExposureCompletionFallback {
    fun dispatch(executor: Executor, task: Runnable) {
        try {
            executor.execute(task)
        } catch (_: Throwable) {
            try {
                Thread(task, "SleepMate-exposure-completion-fallback").apply {
                    isDaemon = true
                    start()
                }
            } catch (_: Throwable) {
                // Thread creation can fail under severe resource pressure. In that
                // last-resort case, retain the original safety guarantee rather
                // than releasing a request that may still be applied by CameraX.
                task.run()
            }
        }
    }
}
