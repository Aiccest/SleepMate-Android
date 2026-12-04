package com.sleepmate.app

import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.zip.ZipFile

/**
 * Best-effort static detector for app code that directly calls View.setKeepScreenOn(true).
 *
 * Android does not expose a public API for asking whether another app currently uses
 * FLAG_KEEP_SCREEN_ON. This detector only identifies an explicit DEX reference and must
 * therefore be treated as a hint, not a complete or authoritative result.
 */
object KeepScreenOnDetector {
    private val cache = ConcurrentHashMap<String, Boolean>()

    fun mightKeepScreenOn(
        packageManager: PackageManager,
        applicationInfo: ApplicationInfo
    ): Boolean {
        val packageName = applicationInfo.packageName
        cache[packageName]?.let { return it }

        val apkPaths = buildList {
            applicationInfo.sourceDir?.let(::add)
            applicationInfo.splitSourceDirs?.let { addAll(it) }
        }.distinct()

        val detected = apkPaths.any { path ->
            runCatching { apkContainsKeepScreenOnCall(File(path)) }.getOrDefault(false)
        }
        cache[packageName] = detected
        return detected
    }

    private fun apkContainsKeepScreenOnCall(apk: File): Boolean {
        if (!apk.isFile || !apk.canRead()) return false

        var viewTypeFound = false
        var setterFound = false
        var explicitFlagFound = false

        ZipFile(apk).use { zip ->
            val entries = zip.entries()
            while (entries.hasMoreElements()) {
                val entry = entries.nextElement()
                if (!entry.name.matches(Regex("classes(\\d*)\\.dex"))) continue

                zip.getInputStream(entry).use { input ->
                    val buffer = ByteArray(64 * 1024)
                    var tail = ""
                    while (true) {
                        val count = input.read(buffer)
                        if (count <= 0) break

                        val chunk = tail + String(buffer, 0, count, Charsets.ISO_8859_1)
                        if (chunk.contains("Landroid/view/View;")) viewTypeFound = true
                        if (chunk.contains("setKeepScreenOn")) setterFound = true
                        if (chunk.contains("FLAG_KEEP_SCREEN_ON")) explicitFlagFound = true
                        if ((viewTypeFound && setterFound) || explicitFlagFound) return@use
                        tail = chunk.takeLast(64)
                    }
                }
                if ((viewTypeFound && setterFound) || explicitFlagFound) break
            }
        }

        return (viewTypeFound && setterFound) || explicitFlagFound
    }
}
