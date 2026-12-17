package com.sleepmate.app

/**
 * Narrow SharedPreferences contract used by the desired-state writer.
 * Keeping commit/rollback policy here lets JVM tests exercise storage failures
 * without requiring an Android runtime.
 */
internal interface ProtectionDesiredStatePreferences {
    fun contains(key: String): Boolean
    fun getBoolean(key: String, defaultValue: Boolean): Boolean
    fun commitBoolean(key: String, value: Boolean): Boolean
    fun restoreBoolean(key: String, hadStoredValue: Boolean, previousValue: Boolean)
}

internal class ProtectionDesiredStateWriter(
    private val preferences: ProtectionDesiredStatePreferences,
    private val key: String
) {
    fun setDesired(enabled: Boolean, onInvalidStoredValue: (Exception) -> Unit = {}) {
        val hadStoredValue = preferences.contains(key)
        val previousValue = try {
            preferences.getBoolean(key, false)
        } catch (error: Exception) {
            // A wrong-typed/corrupt value must not prevent an explicit user action
            // from repairing the stored desired state.
            onInvalidStoredValue(error)
            false
        }

        fun restorePreviousValue() {
            try {
                preferences.restoreBoolean(key, hadStoredValue, previousValue)
            } catch (_: Exception) {
                // Preserve the original persistence failure; fatal Errors still propagate.
            }
        }

        val committed = try {
            preferences.commitBoolean(key, enabled)
        } catch (error: Throwable) {
            restorePreviousValue()
            throw error
        }
        if (!committed) {
            restorePreviousValue()
            throw IllegalStateException("Unable to persist protection desired state")
        }
    }
}
