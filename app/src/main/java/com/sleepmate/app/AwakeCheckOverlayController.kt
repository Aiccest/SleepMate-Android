package com.sleepmate.app

import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.util.TypedValue
import android.view.Gravity
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume

/**
 * Plan A no-camera awake confirmation: system overlay countdown + "I'm awake".
 * Replaces the formal camera window for the no-camera product path.
 */
internal enum class AwakeCheckOutcome {
    CONFIRMED_AWAKE,
    TIMED_OUT,
    UNAVAILABLE,
    CANCELLED
}

internal class AwakeCheckOverlayController(
    private val appContext: Context
) {
    private val mainHandler = Handler(Looper.getMainLooper())

    fun canDrawOverlays(): Boolean =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            Settings.canDrawOverlays(appContext)
        } else {
            true
        }

    suspend fun awaitConfirmation(countdownSeconds: Int): AwakeCheckOutcome {
        if (!canDrawOverlays()) return AwakeCheckOutcome.UNAVAILABLE
        val seconds = countdownSeconds.coerceIn(5, 120)
        return suspendCancellableCoroutine { continuation ->
            mainHandler.post {
                val wm = appContext.getSystemService(Context.WINDOW_SERVICE) as WindowManager
                var finished = false
                var tickRunnable: Runnable? = null
                var remaining = seconds
                lateinit var root: FrameLayout

                fun finish(outcome: AwakeCheckOutcome) {
                    if (finished) return
                    finished = true
                    tickRunnable?.let { mainHandler.removeCallbacks(it) }
                    runCatching {
                        if (root.parent != null) wm.removeView(root)
                    }
                    if (continuation.isActive) continuation.resume(outcome)
                }

                root = FrameLayout(appContext).apply {
                    setBackgroundColor(0xCC000000.toInt())
                    isClickable = true
                    isFocusable = true
                }

                val card = LinearLayout(appContext).apply {
                    orientation = LinearLayout.VERTICAL
                    setBackgroundColor(0xFF1B2438.toInt())
                    setPadding(dp(20), dp(20), dp(20), dp(20))
                    elevation = dp(8).toFloat()
                }

                val titleView = TextView(appContext).apply {
                    text = "还醒着吗？"
                    setTextColor(Color.WHITE)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 22f)
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                }
                val body = TextView(appContext).apply {
                    text = "点下面按钮继续；倒计时结束将锁定屏幕。"
                    setTextColor(0xFFD0D7E2.toInt())
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
                    gravity = Gravity.CENTER
                    setPadding(0, dp(10), 0, dp(6))
                }
                val countdownView = TextView(appContext).apply {
                    text = remaining.toString()
                    setTextColor(0xFF7EE0D3.toInt())
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 40f)
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                    setPadding(0, dp(8), 0, dp(16))
                }
                val awakeButton = Button(appContext).apply {
                    text = "我醒着"
                    isAllCaps = false
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f)
                    setOnClickListener { finish(AwakeCheckOutcome.CONFIRMED_AWAKE) }
                }

                card.addView(titleView)
                card.addView(body)
                card.addView(countdownView)
                card.addView(
                    awakeButton,
                    LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT,
                        LinearLayout.LayoutParams.WRAP_CONTENT
                    )
                )
                root.addView(
                    card,
                    FrameLayout.LayoutParams(
                        FrameLayout.LayoutParams.MATCH_PARENT,
                        FrameLayout.LayoutParams.WRAP_CONTENT,
                        Gravity.CENTER
                    ).apply {
                        marginStart = dp(24)
                        marginEnd = dp(24)
                    }
                )

                val type = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
                } else {
                    @Suppress("DEPRECATION")
                    WindowManager.LayoutParams.TYPE_PHONE
                }
                val params = WindowManager.LayoutParams(
                    WindowManager.LayoutParams.MATCH_PARENT,
                    WindowManager.LayoutParams.MATCH_PARENT,
                    type,
                    WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                        WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON or
                        WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL,
                    PixelFormat.TRANSLUCENT
                ).apply {
                    gravity = Gravity.CENTER
                    title = "SleepMate awake check"
                }

                try {
                    wm.addView(root, params)
                } catch (error: Exception) {
                    SleepMateLog.record(
                        appContext,
                        "awake overlay unavailable: ${error.javaClass.simpleName}: ${error.message}"
                    )
                    if (continuation.isActive) continuation.resume(AwakeCheckOutcome.UNAVAILABLE)
                    return@post
                }

                tickRunnable = object : Runnable {
                    override fun run() {
                        if (finished) return
                        remaining -= 1
                        if (remaining <= 0) {
                            finish(AwakeCheckOutcome.TIMED_OUT)
                            return
                        }
                        countdownView.text = remaining.toString()
                        mainHandler.postDelayed(this, 1000L)
                    }
                }
                mainHandler.postDelayed(tickRunnable!!, 1000L)

                continuation.invokeOnCancellation {
                    mainHandler.post { finish(AwakeCheckOutcome.CANCELLED) }
                }
            }
        }
    }

    private fun dp(value: Int): Int =
        TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP,
            value.toFloat(),
            appContext.resources.displayMetrics
        ).toInt()
}
