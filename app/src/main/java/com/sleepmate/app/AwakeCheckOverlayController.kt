package com.sleepmate.app

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.View
import android.view.WindowManager

/**
 * Owns the WindowManager attachment and timeout lifecycle for the awake prompt.
 *
 * View construction and product decisions remain with ProtectionService; this
 * controller owns only the platform window, its deadline, and deterministic teardown.
 */
internal class AwakeCheckOverlayController(context: Context) {
    private val windowManager =
        context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private val mainHandler = Handler(Looper.getMainLooper())

    @Volatile private var attachedView: View? = null
    private var ticker: Runnable? = null

    val isShowing: Boolean
        get() = attachedView != null

    /**
     * Must be called on the main thread. The deadline uses elapsedRealtime so
     * main-thread delays cannot extend the configured confirmation window.
     */
    fun show(
        root: View,
        params: WindowManager.LayoutParams,
        onProgress: (Float) -> Unit,
        onTimeout: () -> Unit,
        onFailure: (Exception) -> Unit
    ): Boolean {
        check(Looper.myLooper() == Looper.getMainLooper()) {
            "Awake confirmation overlay must be shown on the main thread"
        }
        dismissOnMainThread()
        try {
            windowManager.addView(root, params)
            attachedView = root
        } catch (error: Exception) {
            onFailure(error)
            return false
        }

        val startedAt = SystemClock.elapsedRealtime()
        val deadline = startedAt + CONFIRMATION_TIMEOUT_MS
        val attachmentDeadline = startedAt + ATTACHMENT_GRACE_PERIOD_MS
        var attachedOnce = false
        val task = object : Runnable {
            override fun run() {
                if (attachedView !== root) return
                if (root.isAttachedToWindow) {
                    attachedOnce = true
                } else if (attachedOnce || SystemClock.elapsedRealtime() >= attachmentDeadline) {
                    ticker = null
                    removeAttachedView(root)
                    onFailure(IllegalStateException("Awake confirmation overlay was detached before timeout"))
                    return
                } else {
                    // WindowManager attachment is completed by the next view traversal.
                    // Allow that initial traversal before treating a missing attachment
                    // as a real system detach.
                    mainHandler.postDelayed(this, TICK_INTERVAL_MS)
                    return
                }

                val remainingMs =
                    (deadline - SystemClock.elapsedRealtime()).coerceAtLeast(0L)
                onProgress(remainingMs / CONFIRMATION_TIMEOUT_MS.toFloat())
                if (remainingMs == 0L) {
                    ticker = null
                    removeAttachedView(root)
                    onTimeout()
                } else {
                    mainHandler.postDelayed(this, minOf(TICK_INTERVAL_MS, remainingMs))
                }
            }
        }
        ticker = task
        mainHandler.post(task)
        return true
    }

    fun dismiss() {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            dismissOnMainThread()
        } else {
            // A delayed background dismissal must not remove a newer prompt
            // that was shown after this request was queued.
            val expectedView = attachedView
            mainHandler.post {
                if (attachedView === expectedView) dismissOnMainThread()
            }
        }
    }

    private fun dismissOnMainThread() {
        ticker?.let(mainHandler::removeCallbacks)
        ticker = null
        attachedView?.let(::removeAttachedView)
    }

    private fun removeAttachedView(view: View) {
        if (attachedView !== view) return
        attachedView = null
        try {
            windowManager.removeView(view)
        } catch (_: Exception) {
            // The window may already have been detached by the system.
        }
    }

    private companion object {
        const val CONFIRMATION_TIMEOUT_MS = 10_000L
        const val TICK_INTERVAL_MS = 50L
        const val ATTACHMENT_GRACE_PERIOD_MS = 1_000L
    }
}
