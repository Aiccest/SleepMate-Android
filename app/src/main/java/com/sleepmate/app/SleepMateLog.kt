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
    private const val KEY_LOGGING_ENABLED = "logging_enabled"
    private const val KEY_KEY_LOGS_ENABLED = "key_logs_enabled"
    private const val KEY_VERBOSE_CAMERA_DIAGNOSTICS = "verbose_camera_diagnostics"
    private const val KEY_VERBOSE_RUNTIME_DIAGNOSTICS = "verbose_runtime_diagnostics"

    fun isLoggingEnabled(context: Context): Boolean =
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_LOGGING_ENABLED, true)

    fun setLoggingEnabled(context: Context, enabled: Boolean) {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .edit().putBoolean(KEY_LOGGING_ENABLED, enabled).apply()
    }

    fun isKeyLogsEnabled(context: Context): Boolean =
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_KEY_LOGS_ENABLED, true)

    fun setKeyLogsEnabled(context: Context, enabled: Boolean) {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .edit().putBoolean(KEY_KEY_LOGS_ENABLED, enabled).apply()
    }

    private fun isAnomalyRecord(message: String): Boolean {
        val value = message.lowercase(Locale.ROOT)
        return listOf("异常", "failed", "exception", "timeout", "失败", "error=", "错误", "无效")
            .any { value.contains(it.lowercase(Locale.ROOT)) }
    }

    @Synchronized
    fun add(context: Context, message: String) {
        // Keep anomaly summaries even when ordinary logging is disabled.
        if (!isAnomalyRecord(message)) {
            if (!isLoggingEnabled(context) || !isKeyLogsEnabled(context)) return
        }
        val protectionEnabled = context.getSharedPreferences(PROTECTION_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_PROTECTION_ENABLED, false)
        if (!protectionEnabled && !isAnomalyRecord(message)) return
        appendEntry(context, message)
    }

    // Critical lifecycle records and automatically retained anomaly summaries survive the master switch.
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

    fun isVerboseCameraDiagnosticsEnabled(context: Context): Boolean =
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_VERBOSE_CAMERA_DIAGNOSTICS, false)

    fun setVerboseCameraDiagnosticsEnabled(context: Context, enabled: Boolean) {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .edit().putBoolean(KEY_VERBOSE_CAMERA_DIAGNOSTICS, enabled).apply()
    }

    fun isVerboseRuntimeDiagnosticsEnabled(context: Context): Boolean =
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_VERBOSE_RUNTIME_DIAGNOSTICS, false)

    fun setVerboseRuntimeDiagnosticsEnabled(context: Context, enabled: Boolean) {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .edit().putBoolean(KEY_VERBOSE_RUNTIME_DIAGNOSTICS, enabled).apply()
    }

    @Synchronized
    fun addVerbose(context: Context, message: String) {
        if (!isLoggingEnabled(context) || !isVerboseRuntimeDiagnosticsEnabled(context)) return
        val protectionEnabled = context.getSharedPreferences(PROTECTION_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_PROTECTION_ENABLED, false)
        if (!protectionEnabled) return
        appendEntry(context, message)
    }

    fun record(context: Context, message: String) = add(context, message)

    fun read(context: Context): List<String> =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY_ENTRIES, "").orEmpty().lines().filter { it.isNotBlank() }

    fun clear(context: Context) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().remove(KEY_ENTRIES).apply()
    }
}
