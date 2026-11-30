package com.sleepmate.app

import android.content.Context
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

object SleepMateLog {
    private const val PREFS = "sleepmate_diagnostic_logs"
    private const val KEY_ENTRIES = "entries"
    private const val MAX_ENTRIES = 300
    private const val PROTECTION_PREFS = "sleepmate_protection_state"
    private const val KEY_PROTECTION_ENABLED = "protection_enabled"
    private const val DIAGNOSTIC_PREFS = "sleepmate_diagnostic_settings"
    private const val KEY_VERBOSE_CAMERA_DIAGNOSTICS = "verbose_camera_diagnostics"
    private const val KEY_VERBOSE_RUNTIME_DIAGNOSTICS = "verbose_runtime_diagnostics"

    @Synchronized
    fun add(context: Context, message: String) {
        // Diagnostic logging is subordinate to the user-enabled protection switch.
        // Do not create ordinary background/service logs while protection is disabled.
        val protectionEnabled = context.getSharedPreferences(PROTECTION_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_PROTECTION_ENABLED, false)
        if (!protectionEnabled) return
        appendEntry(context, message)
    }

    // Critical lifecycle records must remain available when the user turns protection off.
    // Keep this entry point limited to low-frequency stop/destroy diagnostics.
    @Synchronized
    fun addCritical(context: Context, message: String) {
        appendEntry(context, message)
    }

    private fun appendEntry(context: Context, message: String) {
        val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val time = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()).format(Date())
        val entries = prefs.getString(KEY_ENTRIES, "").orEmpty().lines().filter { it.isNotBlank() }.toMutableList()
        entries.add("$time  $message")
        prefs.edit().putString(KEY_ENTRIES, entries.takeLast(MAX_ENTRIES).joinToString("\n")).apply()
    }

    // Explicit opt-in for verbose per-frame camera diagnostics. Off by default.
    fun isVerboseCameraDiagnosticsEnabled(context: Context): Boolean =
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_VERBOSE_CAMERA_DIAGNOSTICS, false)

    fun setVerboseCameraDiagnosticsEnabled(context: Context, enabled: Boolean) {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .edit()
            .putBoolean(KEY_VERBOSE_CAMERA_DIAGNOSTICS, enabled)
            .apply()
    }

    // High-volume runtime details are opt-in; important anomaly summaries use add().
    fun isVerboseRuntimeDiagnosticsEnabled(context: Context): Boolean =
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_VERBOSE_RUNTIME_DIAGNOSTICS, false)

    fun setVerboseRuntimeDiagnosticsEnabled(context: Context, enabled: Boolean) {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .edit()
            .putBoolean(KEY_VERBOSE_RUNTIME_DIAGNOSTICS, enabled)
            .apply()
    }

    @Synchronized
    fun addVerbose(context: Context, message: String) {
        if (!isVerboseRuntimeDiagnosticsEnabled(context)) return
        add(context, message)
    }

    // Compatibility with the build 307 UI and detection pipeline.
    fun record(context: Context, message: String) = add(context, message)

    fun read(context: Context): List<String> =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY_ENTRIES, "").orEmpty().lines().filter { it.isNotBlank() }

    fun clear(context: Context) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().remove(KEY_ENTRIES).apply()
    }
}
