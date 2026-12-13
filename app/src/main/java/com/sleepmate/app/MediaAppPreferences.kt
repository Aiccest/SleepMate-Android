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
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putStringSet(KEY_SELECTED_PACKAGES, packages.toSet())
            .apply()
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
        prefs.edit().putStringSet(KEY_SELECTED_PACKAGES, defaults).apply()
        return defaults
    }
}
