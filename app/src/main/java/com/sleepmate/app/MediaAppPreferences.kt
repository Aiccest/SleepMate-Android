package com.sleepmate.app

import android.content.Context

/**
 * Stores the package names explicitly selected by the user for SleepMate protection.
 * An empty selection means that no third-party media app is protected.
 */
object MediaAppPreferences {
    private const val PREFS_NAME = "sleepguard_media_apps"
    private const val KEY_SELECTED_PACKAGES = "selected_packages"

    fun getSelectedPackages(context: Context): Set<String> {
        val preferences = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        if (!preferences.contains(KEY_SELECTED_PACKAGES)) return emptySet()
        return preferences.getStringSet(KEY_SELECTED_PACKAGES, null)
            ?.toSet()
            ?: throw IllegalStateException("Saved selected-app preference is null")
    }

    fun saveSelectedPackages(context: Context, packages: Set<String>) {
        val preferences = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val hadStoredValue = preferences.contains(KEY_SELECTED_PACKAGES)
        val previousValue = try {
            preferences.getStringSet(KEY_SELECTED_PACKAGES, null)?.toSet()
        } catch (_: Exception) {
            // A corrupt saved value must not prevent a new explicit selection.
            null
        }
        val committed = try {
            preferences.edit()
                .putStringSet(KEY_SELECTED_PACKAGES, packages.toSet())
                .commit()
        } catch (error: Throwable) {
            restoreSelection(preferences, hadStoredValue, previousValue)
            throw error
        }
        if (!committed) {
            restoreSelection(preferences, hadStoredValue, previousValue)
            throw IllegalStateException("Unable to persist selected media apps")
        }
    }

    private fun restoreSelection(
        preferences: android.content.SharedPreferences,
        hadStoredValue: Boolean,
        previousValue: Set<String>?
    ) {
        try {
            val rollback = preferences.edit()
            if (hadStoredValue && previousValue != null) {
                rollback.putStringSet(KEY_SELECTED_PACKAGES, previousValue)
            } else {
                rollback.remove(KEY_SELECTED_PACKAGES)
            }
            rollback.apply()
        } catch (_: Throwable) {
            // Preserve the original persistence failure.
        }
    }

    /**
     * True once the user has made a selection, including an explicitly empty selection.
     * This prevents a later app refresh from overwriting the user's choices.
     */
    fun hasSavedSelection(context: Context): Boolean =
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .contains(KEY_SELECTED_PACKAGES)

    /**
     * Initializes a first-install selection only when no selection has ever been saved.
     */
    fun initializeDefaultSelection(context: Context, packages: Set<String>): Set<String> {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        if (prefs.contains(KEY_SELECTED_PACKAGES)) {
            return prefs.getStringSet(KEY_SELECTED_PACKAGES, null)
                ?.toSet()
                ?: throw IllegalStateException("Saved selected-app preference is null")
        }
        val defaults = packages.toSet()
        if (!prefs.edit().putStringSet(KEY_SELECTED_PACKAGES, defaults).commit()) {
            try {
                prefs.edit().remove(KEY_SELECTED_PACKAGES).apply()
            } catch (_: Throwable) {
                // Keep the initialization failure as the primary error.
            }
            throw IllegalStateException("Unable to persist default selected media apps")
        }
        return defaults
    }
}
