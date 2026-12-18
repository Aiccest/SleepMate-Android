package com.sleepmate.app

import android.app.AppOpsManager
import android.app.NotificationManager
import android.app.admin.DevicePolicyManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.foundation.shape.RoundedCornerShape
import kotlin.math.roundToInt
import java.text.SimpleDateFormat
import java.util.Locale
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext

data class InstalledMonitorApp(
    val packageName: String,
    val label: String,
    val icon: Bitmap
)

private enum class Screen {
    HOME, SETTINGS, MONITOR_APPS, STRATEGY, ABOUT, LOGS, THEME, RECOGNITION_EXPERIMENT
}

private enum class ThemeMode(val label: String) {
    SYSTEM("跟随系统"),
    LIGHT("浅色"),
    DARK("深色")
}

private object ThemePreferences {
    private const val PREFS = "sleepmate_appearance"
    private const val KEY_THEME_MODE = "theme_mode"

    fun getMode(context: Context): ThemeMode {
        return try {
            val value = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .getString(KEY_THEME_MODE, ThemeMode.SYSTEM.name)
            try {
                ThemeMode.valueOf(value ?: ThemeMode.SYSTEM.name)
            } catch (_: IllegalArgumentException) {
                ThemeMode.SYSTEM
            }
        } catch (error: Exception) {
            android.util.Log.e("SleepMate", "Unable to read theme preference; using system theme", error)
            ThemeMode.SYSTEM
        }
    }

    fun saveMode(context: Context, mode: ThemeMode): Boolean {
        val preferences = try {
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        } catch (error: Exception) {
            android.util.Log.e("SleepMate", "Unable to open theme preferences", error)
            return false
        }
        val hadStoredValue = try {
            preferences.contains(KEY_THEME_MODE)
        } catch (error: Exception) {
            android.util.Log.e("SleepMate", "Unable to inspect theme preference", error)
            return false
        }
        val previousValue = try {
            preferences.getString(KEY_THEME_MODE, ThemeMode.SYSTEM.name)
        } catch (error: Exception) {
            // Permit an explicit theme choice to replace a wrong-typed/corrupt value.
            android.util.Log.w("SleepMate", "Previous theme preference is invalid; rollback baseline uses system theme", error)
            ThemeMode.SYSTEM.name
        }

        fun restorePreviousValue() {
            try {
                val rollback = preferences.edit()
                if (hadStoredValue) rollback.putString(KEY_THEME_MODE, previousValue)
                else rollback.remove(KEY_THEME_MODE)
                rollback.apply()
            } catch (_: Exception) {
                // Preserve the original persistence failure.
            }
        }

        return try {
            val committed = preferences.edit()
                .putString(KEY_THEME_MODE, mode.name)
                .commit()
            if (committed) true else {
                restorePreviousValue()
                android.util.Log.e("SleepMate", "Unable to commit theme preference")
                false
            }
        } catch (error: Exception) {
            restorePreviousValue()
            android.util.Log.e("SleepMate", "Unable to save theme preference", error)
            false
        }
    }
}

class MainActivity : ComponentActivity() {
    var cameraGranted by mutableStateOf(false)
    var adminActive by mutableStateOf(false)
    var usageAccessGranted by mutableStateOf(false)
    var overlayPermissionGranted by mutableStateOf(false)
    var notificationsGranted by mutableStateOf(true)
    var installedMonitorApps by mutableStateOf<List<InstalledMonitorApp>>(emptyList())
    var appsLoading by mutableStateOf(false)
    private var appLoadJob: Job? = null
    private val appListRefreshRequests = AppListRefreshRequests()
    // Icons removed from the published app list stay owned until Activity teardown,
    // avoiding recycling a Bitmap that Compose may still be drawing from the previous frame.
    private val retiredAppIconBitmaps = ArrayList<Bitmap>()
    var onSystemHomePressed: (() -> Unit)? = null

    override fun onUserLeaveHint() {
        super.onUserLeaveHint()
        onSystemHomePressed?.invoke()
    }

    private val cameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) {
        cameraGranted = it
    }
    private val notificationPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        notificationsGranted = granted
        SleepMateLog.record(
            this,
            "notification permission result granted=$granted sdk=${Build.VERSION.SDK_INT} rationale=${shouldShowRequestPermissionRationale(android.Manifest.permission.POST_NOTIFICATIONS)}"
        )
        refreshPermissions()
    }
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        refreshPermissions()
        setContent { SleepMateApp(this) }
        restoreProtectionSafely("Activity创建")
    }

    private fun restoreProtectionSafely(reason: String) {
        try {
            ProtectionService.restoreIfEnabled(this)
        } catch (error: Exception) {
            // Automatic recovery is best-effort. A platform/OEM rejection must
            // not crash the UI or overwrite the user's persisted desired state.
            SleepMateLog.add(
                this,
                "${reason}时自动恢复保护失败；保留原保护开启状态，等待后续重试：" +
                    "${error.javaClass.simpleName}: ${error.message ?: "no_message"}"
            )
            android.util.Log.w("SleepMate", "$reason automatic protection recovery failed", error)
            ProtectionService.notifyRecoveryRequired(this, "等待系统允许恢复")
        }
    }

    override fun onDestroy() {
        appListRefreshRequests.clear()
        appLoadJob?.cancel()
        appLoadJob = null
        try {
            super.onDestroy()
        } finally {
            // Compose has been disposed with the Activity. Release both currently
            // published icons and icons retired by earlier app-list refreshes.
            retiredAppIconBitmaps.forEach { bitmap ->
                try {
                    bitmap.takeIf { !it.isRecycled }?.recycle()
                } catch (_: Exception) {
                    // Continue releasing the remaining launcher icons.
                }
            }
            installedMonitorApps.forEach { app ->
                try {
                    app.icon.takeIf { !it.isRecycled }?.recycle()
                } catch (_: Exception) {
                    // Continue releasing the remaining launcher icons.
                }
            }
            retiredAppIconBitmaps.clear()
            installedMonitorApps = emptyList()
        }
    }

    override fun onResume() {
        super.onResume()
        // Package/icon enumeration is needed on return from external settings,
        // not during the initial permission snapshot or every protection start.
        refreshPermissions(refreshAppList = true)
        restoreProtectionSafely("Activity恢复前台")
    }

    private fun isProtectionNotificationChannelEnabled(): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return true
        return try {
            val channel = getSystemService(NotificationManager::class.java)
                .getNotificationChannel(ProtectionService.PROTECTION_NOTIFICATION_CHANNEL_ID)
            channel == null || channel.importance != NotificationManager.IMPORTANCE_NONE
        } catch (error: Exception) {
            SleepMateLog.record(
                this,
                "notification channel state query FAILED error=${error.javaClass.simpleName}:${error.message ?: "no_message"}"
            )
            false
        }
    }

    fun refreshPermissions(refreshAppList: Boolean = false) {
        cameraGranted = checkSelfPermission(android.Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        val previousNotificationsGranted = notificationsGranted
        val appNotificationsEnabled = try {
            androidx.core.app.NotificationManagerCompat.from(this).areNotificationsEnabled()
        } catch (e: Exception) {
            SleepMateLog.record(this, "notification enabled-state query FAILED error=${e.javaClass.simpleName}:${e.message ?: "no_message"}")
            false
        }
        val postNotificationsPermissionGranted = Build.VERSION.SDK_INT < 33 ||
            checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED
        val protectionChannelEnabled = isProtectionNotificationChannelEnabled()
        notificationsGranted = appNotificationsEnabled &&
            postNotificationsPermissionGranted &&
            protectionChannelEnabled
        if (previousNotificationsGranted != notificationsGranted) {
            SleepMateLog.record(this, "notification availability state changed $previousNotificationsGranted -> $notificationsGranted sdk=${Build.VERSION.SDK_INT}")
        }
        SleepMateLog.record(
            this,
            "permission snapshot notification sdk=${Build.VERSION.SDK_INT} postNotificationsPermission=$postNotificationsPermissionGranted appNotificationsEnabled=$appNotificationsEnabled protectionChannelEnabled=$protectionChannelEnabled displayedGranted=$notificationsGranted"
        )
        val dpm = getSystemService(Context.DEVICE_POLICY_SERVICE) as DevicePolicyManager
        adminActive = dpm.isAdminActive(ComponentName(this, SleepGuardAdminReceiver::class.java))
        val ops = getSystemService(Context.APP_OPS_SERVICE) as AppOpsManager
        usageAccessGranted = try {
            ops.checkOpNoThrow(AppOpsManager.OPSTR_GET_USAGE_STATS, android.os.Process.myUid(), packageName) == AppOpsManager.MODE_ALLOWED
        } catch (_: Exception) { false }
        overlayPermissionGranted = Settings.canDrawOverlays(this)
        if (refreshAppList) loadLaunchableApps()
    }

    @Suppress("DEPRECATION")
    private fun loadLaunchableApps() {
        if (appsLoading) {
            // Preserve refresh requests received during a slow package/icon query.
            // Repeated requests coalesce into one follow-up query after publication.
            appListRefreshRequests.markPending()
            return
        }
        appLoadJob?.cancel()
        appLoadJob = lifecycleScope.launch {
            appsLoading = true
            // Keep ownership until the completed list is published to Activity state.
            // withContext can finish its IO block and still report cancellation before
            // returning the result to this coroutine.
            var pendingApps: List<InstalledMonitorApp>? = null
            try {
                val apps = withContext(Dispatchers.IO) {
                    val ownedApps = ArrayList<InstalledMonitorApp>()
                    try {
                        val launcherIntent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
                        packageManager.queryIntentActivities(launcherIntent, 0)
                            // Keep one launcher Activity per package before allocating native icon bitmaps.
                            .distinctBy { it.activityInfo?.packageName }
                            .forEach { info ->
                                // Package/icon loading is synchronous inside this IO block.
                                // Observe cancellation between packages instead of finishing
                                // an obsolete full scan after Activity recreation.
                                currentCoroutineContext().ensureActive()
                                val appPackage = info.activityInfo?.packageName ?: return@forEach
                                if (appPackage == packageName) return@forEach
                                var ownedBitmap: Bitmap? = null
                                try {
                                    val drawable = info.loadIcon(packageManager)
                                    val width = 96
                                    val bitmap = Bitmap.createBitmap(width, width, Bitmap.Config.ARGB_8888)
                                    ownedBitmap = bitmap
                                    val canvas = Canvas(bitmap)
                                    drawable.setBounds(0, 0, width, width)
                                    drawable.draw(canvas)
                                    val appLabel = info.loadLabel(packageManager)?.toString()?.ifBlank { appPackage } ?: appPackage
                                    ownedApps += InstalledMonitorApp(
                                        packageName = appPackage,
                                        label = appLabel,
                                        icon = bitmap
                                    )
                                    ownedBitmap = null
                                } catch (error: Throwable) {
                                    try {
                                        ownedBitmap?.takeIf { !it.isRecycled }?.recycle()
                                    } catch (_: Exception) {
                                        // Preserve the original icon-loading failure.
                                    }
                                    if (error is CancellationException || error is Error) throw error
                                }
                            }
                        val sortedApps = ownedApps.sortedBy { it.label.lowercase() }
                        pendingApps = sortedApps
                        // Ownership has moved to pendingApps; the outer finally block
                        // now handles cancellation before publication to Compose state.
                        ownedApps.clear()
                        sortedApps
                    } catch (error: Throwable) {
                        ownedApps.forEach { app ->
                            try {
                                app.icon.takeIf { !it.isRecycled }?.recycle()
                            } catch (_: Exception) {
                                // Continue releasing the remaining icons.
                            }
                        }
                        throw error
                    }
                }
                // Reuse existing icons for packages that remain in the list. A refresh
                // must not orphan the previous list's native Bitmaps or replace every
                // icon with a second allocation for the same installed application.
                val previousByPackage = installedMonitorApps.associateBy { it.packageName }.toMutableMap()
                val publishedApps = ArrayList<InstalledMonitorApp>(apps.size)
                apps.forEach { loadedApp ->
                    val previousApp = previousByPackage.remove(loadedApp.packageName)
                    if (previousApp != null) {
                        try {
                            loadedApp.icon.takeIf { !it.isRecycled }?.recycle()
                        } catch (_: Exception) {
                            // Reusing the previous icon is still safe if this redundant
                            // newly loaded bitmap cannot be recycled.
                        }
                        publishedApps += loadedApp.copy(icon = previousApp.icon)
                    } else {
                        publishedApps += loadedApp
                    }
                }
                // Removed-package icons are no longer displayed, but retain ownership
                // until Activity teardown so an already-recorded Compose draw cannot
                // race with Bitmap.recycle().
                previousByPackage.values.forEach { retiredAppIconBitmaps += it.icon }
                installedMonitorApps = publishedApps
                // Transfer Bitmap ownership only after the new list is published.
                // If state publication fails, pendingApps still owns every new icon
                // and the finally block can release them.
                pendingApps = null
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                SleepMateLog.record(this@MainActivity, "launchable app loading FAILED error=${e.javaClass.simpleName}:${e.message ?: "no_message"}")
            } finally {
                pendingApps?.forEach { app ->
                    try {
                        app.icon.takeIf { !it.isRecycled }?.recycle()
                    } catch (_: Exception) {
                        // One failed recycle must not prevent releasing other icons.
                    }
                }
                appsLoading = false
                if (appListRefreshRequests.consumePending() &&
                    !isFinishing && !isDestroyed && !isChangingConfigurations
                ) {
                    loadLaunchableApps()
                }
            }
        }
    }

    fun requestCamera() = cameraPermission.launch(android.Manifest.permission.CAMERA)
    fun requestNotificationsIfNeeded() {
        val runtimePermissionGranted = Build.VERSION.SDK_INT < 33 ||
            checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED
        SleepMateLog.record(
            this,
            "notification settings entry sdk=${Build.VERSION.SDK_INT} runtimePermissionGranted=$runtimePermissionGranted notificationsAvailable=$notificationsGranted"
        )
        if (Build.VERSION.SDK_INT >= 33 && !runtimePermissionGranted) {
            SleepMateLog.record(this, "notification runtime permission request launch")
            try {
                notificationPermission.launch(android.Manifest.permission.POST_NOTIFICATIONS)
            } catch (e: Exception) {
                SleepMateLog.record(this, "notification permission request launch FAILED error=${e.javaClass.simpleName}:${e.message ?: "no_message"}")
                throw e
            }
            return
        }

        // The app-wide notification switch and the protection channel can be
        // disabled independently on Android 8+. Route to the exact setting that
        // is blocking the foreground/recovery notification.
        val appNotificationsEnabled =
            androidx.core.app.NotificationManagerCompat.from(this).areNotificationsEnabled()
        val protectionChannelEnabled = isProtectionNotificationChannelEnabled()
        val notificationSettingsIntent = when {
            !appNotificationsEnabled && Build.VERSION.SDK_INT >= 26 ->
                Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS)
                    .putExtra(Settings.EXTRA_APP_PACKAGE, packageName)
            !appNotificationsEnabled ->
                Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:$packageName"))
            !protectionChannelEnabled && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O ->
                Intent(Settings.ACTION_CHANNEL_NOTIFICATION_SETTINGS)
                    .putExtra(Settings.EXTRA_APP_PACKAGE, packageName)
                    .putExtra(Settings.EXTRA_CHANNEL_ID, ProtectionService.PROTECTION_NOTIFICATION_CHANNEL_ID)
            else -> null
        }
        if (notificationSettingsIntent != null) {
            openSystemSettings(notificationSettingsIntent, "无法打开应用通知设置")
        } else {
            SleepMateLog.record(this, "notification settings request skipped reason=notifications_already_available")
        }
    }
    private fun openSystemSettings(intent: Intent, failureMessage: String) {
        try {
            startActivity(intent)
        } catch (error: Exception) {
            android.widget.Toast.makeText(
                this,
                "$failureMessage：${error.javaClass.simpleName}",
                android.widget.Toast.LENGTH_LONG
            ).show()
        }
    }

    fun openUsageAccess() =
        openSystemSettings(Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS), "无法打开使用情况访问设置")

    fun openOverlayPermission() {
        val intent = Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName"))
        openSystemSettings(intent, "无法打开悬浮窗权限设置")
    }

    fun openAdminActivation() {
        val component = ComponentName(this, SleepGuardAdminReceiver::class.java)
        val intent = Intent(DevicePolicyManager.ACTION_ADD_DEVICE_ADMIN).apply {
            putExtra(DevicePolicyManager.EXTRA_DEVICE_ADMIN, component)
            putExtra(DevicePolicyManager.EXTRA_ADD_EXPLANATION, "允许 SleepMate 在确认符合睡眠条件后锁定屏幕。")
        }
        openSystemSettings(intent, "无法打开设备管理员激活页面")
    }
}

@Composable
private fun SleepMateApp(activity: MainActivity) {
    var screen by rememberSaveable { mutableStateOf(Screen.HOME.name) }
    val currentScreen by rememberUpdatedState(screen)
    fun navigateBackOneLevel() {
        screen = when (Screen.valueOf(screen)) {
            Screen.SETTINGS -> Screen.HOME.name
            else -> Screen.SETTINGS.name
        }
    }
    DisposableEffect(activity) {
        activity.onSystemHomePressed = {
            // Process the same back-stack steps before Android sends the activity to the launcher:
            // tab pages -> Settings -> Home; Settings -> Home; Home -> launcher unchanged.
            var destination = Screen.valueOf(currentScreen)
            while (destination != Screen.HOME) {
                destination = if (destination == Screen.SETTINGS) Screen.HOME else Screen.SETTINGS
                screen = destination.name
            }
        }
        onDispose { activity.onSystemHomePressed = null }
    }
    BackHandler(enabled = Screen.valueOf(screen) != Screen.HOME) {
        navigateBackOneLevel()
    }
    var themeMode by remember { mutableStateOf(ThemePreferences.getMode(activity)) }
    val systemDark = isSystemInDarkTheme()
    val useDarkTheme = when (themeMode) {
        ThemeMode.SYSTEM -> systemDark
        ThemeMode.LIGHT -> false
        ThemeMode.DARK -> true
    }
    val running by ProtectionService.running.collectAsState()
    val protectionEnabled = try {
        activity.getSharedPreferences("sleepmate_protection_state", android.content.Context.MODE_PRIVATE)
            .getBoolean("protection_enabled", false)
    } catch (error: Exception) {
        SleepMateLog.record(activity, "实验页保护状态读取失败；按保护开启处理以避免启动实验摄像头：${error.javaClass.simpleName}")
        true
    }
    var selectedPackages by remember {
        mutableStateOf(
            try {
                MediaAppPreferences.getSelectedPackages(activity)
            } catch (error: Exception) {
                SleepMateLog.add(
                    activity,
                    "监测应用选择配置无法读取；界面暂以空选择显示，正式检测保持暂停，等待用户重新保存选择：${error.javaClass.simpleName}: ${error.message}"
                )
                emptySet()
            }
        )
    }

    fun updateSelection(updated: Set<String>) {
        try {
            MediaAppPreferences.saveSelectedPackages(activity, updated)
        } catch (error: Exception) {
            SleepMateLog.add(
                activity,
                "保存监测应用选择失败；保留界面原有选择，未向保护服务发布未持久化的配置：${error.javaClass.simpleName}: ${error.message}"
            )
            android.util.Log.e("SleepMate", "Unable to save selected media apps", error)
            android.widget.Toast.makeText(
                activity,
                "监测应用选择保存失败，请检查存储状态后重试",
                android.widget.Toast.LENGTH_LONG
            ).show()
            return
        }
        selectedPackages = updated
        if (ProtectionService.running.value) {
            try {
                activity.startService(
                    Intent(activity, ProtectionService::class.java)
                        .setAction(ProtectionService.ACTION_SELECTION_CHANGED)
                )
            } catch (error: Exception) {
                SleepMateLog.add(
                    activity,
                    "监测应用选择已保存，但立即通知保护服务失败；服务后续前台轮询会重新读取配置：${error.javaClass.simpleName}: ${error.message}"
                )
                android.util.Log.w("SleepMate", "Unable to notify protection service about selected apps", error)
            }
        }
    }

    MaterialTheme(colorScheme = if (useDarkTheme) darkColorScheme() else lightColorScheme()) {
        Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
            when (Screen.valueOf(screen)) {
                Screen.HOME -> HomeScreen(
                    activity = activity,
                    running = running,
                    selectedCount = selectedPackages.size,
                    onSettings = { screen = Screen.SETTINGS.name },
                    onStart = {
                        activity.refreshPermissions()
                        if (selectedPackages.isEmpty()) {
                            android.widget.Toast.makeText(
                                activity,
                                "请先选择需要监测的应用。",
                                android.widget.Toast.LENGTH_LONG
                            ).show()
                        } else if (!activity.cameraGranted) activity.requestCamera()
                        else if (!activity.usageAccessGranted) activity.openUsageAccess()
                        else {
                            if (!activity.adminActive) {
                                android.widget.Toast.makeText(
                                    activity,
                                    "监测可以启动，但未激活设备管理员，确认入睡后无法自动锁屏。建议先激活自动锁屏权限。",
                                    android.widget.Toast.LENGTH_LONG
                                ).show()
                            }
                            try {
                                ProtectionService.start(activity)
                            } catch (error: Exception) {
                                SleepMateLog.add(
                                    activity,
                                    "保护启动失败；未确认开启状态已持久化：${error.javaClass.simpleName}: ${error.message}"
                                )
                                android.util.Log.e("SleepMate", "Unable to start protection service", error)
                                // Publish only if the explicit start intent remains
                                // enabled and no service actually reached foreground.
                                ProtectionService.notifyRecoveryRequired(activity, "等待系统允许恢复")
                                android.widget.Toast.makeText(
                                    activity,
                                    "保护启动失败，请检查应用存储状态后重试",
                                    android.widget.Toast.LENGTH_LONG
                                ).show()
                            }
                        }
                    },
                    onStop = {
                        try {
                            val desiredStatePersisted = ProtectionService.stop(activity)
                            if (!desiredStatePersisted) {
                                android.widget.Toast.makeText(
                                    activity,
                                    "当前服务已停止，但关闭状态未能保存；存储恢复前请留意可能自动恢复",
                                    android.widget.Toast.LENGTH_LONG
                                ).show()
                            }
                        } catch (error: Exception) {
                            SleepMateLog.add(
                                activity,
                                "停止保护服务请求失败：${error.javaClass.simpleName}: ${error.message}"
                            )
                            android.util.Log.e("SleepMate", "Unable to stop protection service", error)
                            android.widget.Toast.makeText(
                                activity,
                                "停止保护失败，请稍后重试",
                                android.widget.Toast.LENGTH_LONG
                            ).show()
                        }
                    }
                )
                Screen.SETTINGS -> SettingsScreen(
                    onBack = { screen = Screen.HOME.name },
                    onMonitorApps = { screen = Screen.MONITOR_APPS.name },
                    onStrategy = { screen = Screen.STRATEGY.name },
                    onAbout = { screen = Screen.ABOUT.name },
                    onLogs = { screen = Screen.LOGS.name },
                    onTheme = { screen = Screen.THEME.name },
                    onRecognitionExperiment = { screen = Screen.RECOGNITION_EXPERIMENT.name },
                    onTestLock = {
                        try {
                            activity.refreshPermissions()
                            if (activity.adminActive) {
                                val devicePolicyManager =
                                    activity.getSystemService(Context.DEVICE_POLICY_SERVICE) as? DevicePolicyManager
                                        ?: throw IllegalStateException("设备管理服务不可用")
                                devicePolicyManager.lockNow()
                            } else {
                                activity.openAdminActivation()
                            }
                        } catch (error: Exception) {
                            android.widget.Toast.makeText(
                                activity,
                                "无法执行锁屏测试：${error.javaClass.simpleName}：${error.message ?: "未知错误"}",
                                android.widget.Toast.LENGTH_LONG
                            ).show()
                        }
                    }
                )
                Screen.MONITOR_APPS -> MonitorAppsScreen(
                    activity = activity,
                    selectedPackages = selectedPackages,
                    onBack = { screen = Screen.SETTINGS.name },
                    onSelectionChanged = ::updateSelection
                )
                Screen.STRATEGY -> StrategyScreen(onBack = { screen = Screen.SETTINGS.name })
                Screen.ABOUT -> AboutScreen(activity = activity, onBack = { screen = Screen.SETTINGS.name })
                Screen.LOGS -> LogsScreen(activity = activity, onBack = { screen = Screen.SETTINGS.name })
                Screen.RECOGNITION_EXPERIMENT -> RecognitionExperimentScreen(
                    activity = activity,
                    protectionRunning = running,
                    protectionEnabled = protectionEnabled,
                    cameraGranted = activity.cameraGranted,
                    onRequestCamera = { activity.requestCamera() },
                    onBack = { screen = Screen.SETTINGS.name }
                )
                Screen.THEME -> ThemeScreen(
                    selected = themeMode,
                    onBack = { screen = Screen.SETTINGS.name },
                    onSelect = {
                        if (ThemePreferences.saveMode(activity, it)) {
                            themeMode = it
                        } else {
                            android.widget.Toast.makeText(
                                activity,
                                "主题设置保存失败，请稍后重试",
                                android.widget.Toast.LENGTH_LONG
                            ).show()
                        }
                    }
                )
            }
        }
    }
}

@Composable
private fun PageHeader(title: String, onBack: () -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(title, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
        Spacer(Modifier.weight(1f))
        TextButton(onClick = onBack) { Text("返回 ›") }
    }
}

@Composable
private fun PageContentCard(
    modifier: Modifier = Modifier,
    content: @Composable ColumnScope.() -> Unit
) {
    Card(modifier = modifier.fillMaxWidth()) {
        Column(
            Modifier.fillMaxWidth().padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
            content = content
        )
    }
}

@Composable
private fun HomeScreen(
    activity: MainActivity,
    running: Boolean,
    selectedCount: Int,
    onSettings: () -> Unit,
    onStart: () -> Unit,
    onStop: () -> Unit
) {
    var intervalMinutes by rememberSaveable { mutableStateOf(DetectionIntervalPreferences.getMinutes(activity)) }
    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(18.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Image(
                painter = painterResource(R.drawable.ic_sleepmate_content),
                contentDescription = "SleepMate 正式图标",
                modifier = Modifier.size(52.dp),
                contentScale = ContentScale.Fit
            )
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                Text("SleepMate", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
                Text("让你安心入睡，让手机及时休息。", style = MaterialTheme.typography.bodySmall)
            }
            TextButton(onClick = onSettings) { Text("设置") }
        }

        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(
                    Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Row(
                        Modifier.weight(1f),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Text(
                            "保护状态",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            softWrap = false
                        )
                        Text(
                            "$intervalMinutes 分钟",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            softWrap = false
                        )
                    }
                    Button(
                        onClick = onStart,
                        enabled = !running,
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp)
                    ) {
                        Text("启用保护", maxLines = 1, softWrap = false)
                    }
                }
                Row(
                    Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Text(
                        if (running) "保护服务已启动" else "已停止",
                        modifier = Modifier.weight(1f),
                        style = MaterialTheme.typography.bodyLarge
                    )
                    OutlinedButton(
                        onClick = onStop,
                        enabled = running,
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp)
                    ) {
                        Text("停止保护", maxLines = 1, softWrap = false)
                    }
                }
                Text("已选择 $selectedCount 个应用保护", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                if (running && !activity.usageAccessGranted) {
                    Text(
                        "尚未获得使用情况访问权限，暂时无法识别前台应用。",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.error
                    )
                }
                Slider(
                    value = intervalMinutes.toFloat(),
                    onValueChange = { value ->
                        intervalMinutes = (value / 5f).roundToInt() * 5
                    },
                    valueRange = 5f..30f,
                    steps = 4,
                    enabled = !running,
                    onValueChangeFinished = {
                        if (DetectionIntervalPreferences.saveMinutes(activity, intervalMinutes)) {
                            SleepMateLog.record(activity, "detection interval preference saved minutes=$intervalMinutes")
                        } else {
                            intervalMinutes = DetectionIntervalPreferences.getMinutes(activity)
                            SleepMateLog.add(
                                activity,
                                "检测间隔配置保存失败；界面已恢复为当前可读取的配置值"
                            )
                            android.widget.Toast.makeText(
                                activity,
                                "检测间隔保存失败，请稍后重试",
                                android.widget.Toast.LENGTH_LONG
                            ).show()
                        }
                    }
                )
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    listOf(5, 10, 15, 20, 25, 30).forEach { minute ->
                        Text("$minute", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
                Text(
                    "此间隔同时用于首次等待和每次正常复查。手机连续静止约8秒后启动摄像头；单次检测最多10秒。",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                if (running) {
                    Text(
                        "保护运行中不能修改间隔，请先停止保护后调整。",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.error
                    )
                }
            }
        }

        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("权限状态", style = MaterialTheme.typography.titleMedium)
                PermissionLine(
                    "运行通知",
                    activity.notificationsGranted,
                    // Android 13+ may need the runtime permission; older versions
                    // can still have app notifications disabled in system settings.
                    onClick = if (!activity.notificationsGranted) {
                        { activity.requestNotificationsIfNeeded() }
                    } else null
                )
                PermissionLine("授权摄像头", activity.cameraGranted) {
                    activity.requestCamera()
                }
                PermissionLine("开启使用情况访问", activity.usageAccessGranted) {
                    activity.openUsageAccess()
                }
                PermissionLine("允许显示在其他应用上层", activity.overlayPermissionGranted) {
                    activity.openOverlayPermission()
                }
                PermissionLine("激活自动锁屏权限", activity.adminActive) {
                    activity.openAdminActivation()
                }
                Text(
                    "设备管理员用于确认入睡后直接锁屏。未激活时仍可启动监测，但会尝试返回桌面，效果受系统限制。",
                    style = MaterialTheme.typography.bodySmall,
                    color = if (activity.adminActive) MaterialTheme.colorScheme.onSurfaceVariant else MaterialTheme.colorScheme.error
                )
                Text(
                    "悬浮窗权限用于申请 Android 后台启动桌面的例外；SleepMate 不会创建悬浮按钮或遮挡其他应用。是否生效仍取决于手机系统。",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                TextButton(onClick = { activity.refreshPermissions() }, modifier = Modifier.align(Alignment.End)) { Text("刷新权限状态") }
            }
        }

        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("系统运行提示", style = MaterialTheme.typography.titleMedium)
                Text("小米 / Redmi 等系统建议为 SleepMate 开启自启动、允许后台弹出界面，并将电池策略设为无限制。")
                Text("应用列表只显示具有桌面启动入口的已安装应用；前台识别依赖 Android 使用情况访问权限；部分系统可能延迟更新应用切换状态。", style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}

@Composable
private fun PermissionLine(
    label: String,
    granted: Boolean,
    statusOverride: String? = null,
    onClick: (() -> Unit)? = null
) {
    val rowModifier = Modifier.fillMaxWidth()
        .then(if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier)
        .padding(vertical = 7.dp, horizontal = 2.dp)
    Row(
        rowModifier,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            label,
            modifier = Modifier.weight(1f),
            color = MaterialTheme.colorScheme.primary,
            style = MaterialTheme.typography.bodyLarge
        )
        Text(
            statusOverride ?: if (granted) "已授权" else "未授权",
            color = if (granted) Color(0xFF16845B) else MaterialTheme.colorScheme.error,
            style = MaterialTheme.typography.bodyMedium
        )
    }
}

@Composable
private fun SettingsScreen(
    onBack: () -> Unit,
    onMonitorApps: () -> Unit,
    onStrategy: () -> Unit,
    onAbout: () -> Unit,
    onLogs: () -> Unit,
    onTheme: () -> Unit,
    onRecognitionExperiment: () -> Unit,
    onTestLock: () -> Unit
) {
    Column(Modifier.fillMaxSize()) {
        PageHeader("设置", onBack)
        Column(
            Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            SettingsEntry("监测应用管理", "选择需要纳入睡眠保护的应用", onMonitorApps)
            SettingsEntry("低功耗监测策略", "查看监测流程、权限用途与隐私限制", onStrategy)
            SettingsEntry("外观主题", "跟随系统或手动选择浅色、深色", onTheme)
            SettingsEntry("正式识别监视", "实时画面与识别参数", onRecognitionExperiment)
            SettingsEntry("运行日志", "查看最近运行记录，方便排查问题", onLogs)
            SettingsEntry("关于 SleepMate", "项目用途、版本状态、隐私说明与项目介绍", onAbout)
            Spacer(Modifier.height(8.dp))
            Text("辅助功能", style = MaterialTheme.typography.titleMedium)
            OutlinedButton(onClick = onTestLock, modifier = Modifier.fillMaxWidth()) { Text("测试锁屏") }
            Text("仅在已激活设备管理员权限时执行锁屏测试。", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun SettingsEntry(title: String, subtitle: String, onClick: () -> Unit) {
    Card(onClick = onClick, modifier = Modifier.fillMaxWidth()) {
        Row(Modifier.fillMaxWidth().padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(title, style = MaterialTheme.typography.titleMedium)
                Text(subtitle, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Text("›", style = MaterialTheme.typography.headlineMedium)
        }
    }
}

@Composable
private fun MonitorAppsScreen(
    activity: MainActivity,
    selectedPackages: Set<String>,
    onBack: () -> Unit,
    onSelectionChanged: (Set<String>) -> Unit
) {
    var query by rememberSaveable { mutableStateOf("") }
    val allApps = activity.installedMonitorApps
    val sortedApps = remember(allApps, selectedPackages) {
        allApps.sortedWith(
            compareByDescending<InstalledMonitorApp> { it.packageName in selectedPackages }
                .thenBy { it.label.lowercase() }
        )
    }
    val listState = rememberLazyListState()
    val filteredApps = remember(sortedApps, query) {
        if (query.isBlank()) sortedApps
        else sortedApps.filter {
            it.label.contains(query.trim(), ignoreCase = true) ||
                it.packageName.contains(query.trim(), ignoreCase = true)
        }
    }

    Column(
        Modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 4.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        PageHeader("监测应用管理", onBack)
        PageContentCard {
            OutlinedTextField(
                value = query,
                onValueChange = { query = it },
                modifier = Modifier.fillMaxWidth(),
                label = { Text("搜索应用名称或包名") },
                singleLine = true,
                trailingIcon = {
                    if (query.isNotEmpty()) TextButton(onClick = { query = "" }) { Text("清除") }
                }
            )
            Row(
                Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    "前台使用所选应用时启动监测",
                    modifier = Modifier.weight(1f),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Text("已选 ${selectedPackages.size} 个", style = MaterialTheme.typography.labelLarge)
                TextButton(
                    onClick = { activity.refreshPermissions(refreshAppList = true) },
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp)
                ) { Text("刷新") }
            }
        }

        Card(Modifier.fillMaxWidth().weight(1f)) {
            when {
                activity.appsLoading -> {
                    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                        CircularProgressIndicator()
                    }
                }
                filteredApps.isEmpty() -> {
                    Box(Modifier.fillMaxSize().padding(24.dp), contentAlignment = Alignment.Center) {
                        Text(if (allApps.isEmpty()) "没有读取到可启动的应用，请刷新。" else "没有找到匹配的应用。")
                    }
                }
                else -> {
                    LazyColumn(
                        state = listState,
                        modifier = Modifier.fillMaxSize(),
                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp)
                    ) {
                        items(filteredApps, key = { it.packageName }) { app ->
                            val selected = app.packageName in selectedPackages
                            Row(
                                Modifier.fillMaxWidth()
                                    .clickable {
                                        val viewportIndex = listState.firstVisibleItemIndex
                                        val viewportOffset = listState.firstVisibleItemScrollOffset
                                        val updated = selectedPackages.toMutableSet()
                                        if (selected) updated.remove(app.packageName) else updated.add(app.packageName)
                                        listState.requestScrollToItem(viewportIndex, viewportOffset)
                                        onSelectionChanged(updated)
                                    }
                                    .padding(vertical = 9.dp, horizontal = 4.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Image(
                                    bitmap = app.icon.asImageBitmap(),
                                    contentDescription = app.label + " 图标",
                                    modifier = Modifier.size(42.dp),
                                    contentScale = ContentScale.Fit
                                )
                                Spacer(Modifier.width(12.dp))
                                Column(Modifier.weight(1f)) {
                                    Text(app.label, style = MaterialTheme.typography.bodyLarge)
                                    Text(app.packageName, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                                }
                                Checkbox(checked = selected, onCheckedChange = null)
                            }
                            HorizontalDivider(color = MaterialTheme.colorScheme.surfaceVariant)
                        }
                    }
                }
            }
        }
        if (selectedPackages.isEmpty()) {
            Text(
                "当前没有选择任何应用，不会启动睡眠监测。",
                modifier = Modifier.fillMaxWidth().padding(horizontal = 4.dp),
                color = MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.bodySmall
            )
        }
    }
}

@Composable
private fun StrategyScreen(onBack: () -> Unit) {
    Column(Modifier.fillMaxSize()) {
        PageHeader("低功耗监测策略", onBack)
        Column(
            Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            PageContentCard {
                Text("权限用途说明", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                Text("摄像头：用于在等待间隔和手机静止条件满足后，短暂采集前置画面并在本机判断人脸与双眼状态。")
                Text("使用情况访问：用于识别当前处于前台的应用，以便只在你选择的应用中启动监测。")
                Text("运行通知：用于显示前台服务运行通知。Android 13及以上可能询问通知权限，但它不是启动监测的前置条件；未开启时不主动弹出授权请求。")
                Text("悬浮窗：用于辅助申请返回桌面的后台启动例外，不创建悬浮按钮；属于可选的系统特殊访问权限，不能由应用静默授予。")
                Text("设备管理员：用于在确认符合保护条件后锁定屏幕；属于可选的系统授权，必须由用户在系统界面确认。")
            }
            PageContentCard {
                Text("工作流程", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                Text("1. 只在你选择的应用处于前台时进行睡眠监测；离开所选应用或屏幕熄灭时，暂停睡眠检测。")
                Text("2. 应用进入前台后，先按设定间隔等待，再通过运动传感器判断手机是否静止。满足条件后，短暂启动前置摄像头进行检测。")
                Text("3. 系统根据人脸和双眼状态判断是否有可靠的清醒证据。确认清醒则结束本轮并安排下一次检测；检测技术性无效则不判定入睡，按设定间隔重试。")
                Text("4. 检测窗口有效但未能确认清醒时，进入睡眠候选保护流程：尝试暂停媒体、返回桌面，并在满足设备管理员和屏幕状态等条件时锁定屏幕。")
                Text("5. 每轮检测结束后关闭摄像头和运动传感器，避免它们持续运行。")
            }
            PageContentCard {
                Text("隐私与系统限制", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                Text("摄像头只在满足检测条件时短暂调用，画面设计为在本机处理，不上传。")
                Text("普通应用无法可靠读取其他应用内的全部触摸或按键操作；因此首页选择的首次等待间隔只是等待时长，不代表系统精确识别了这段时间内完全没有触摸。此流程不增加无障碍权限。")
                Text("Android 对后台摄像头访问有严格限制。屏幕关闭或应用处于后台时，系统可能不允许启动摄像头；实际行为受 Android 版本和厂商系统影响。前台应用识别依赖 Android 使用情况访问权限；系统多窗口和厂商后台策略可能影响识别。")
                Text("以上为当前实现策略，不代表睡眠识别准确率、后台准点运行或省电效果已经通过真机验证。")
            }
        }
    }
}

@Composable
private fun LogsScreen(activity: MainActivity, onBack: () -> Unit) {
    var entries by remember { mutableStateOf(SleepMateLog.read(activity)) }
    // Refresh while this screen is composed so records written by the foreground
    // service appear without requiring a filter change or leaving the page.
    LaunchedEffect(activity) {
        activity.lifecycle.repeatOnLifecycle(androidx.lifecycle.Lifecycle.State.STARTED) {
            while (true) {
                delay(1_500L)
                val latestEntries = SleepMateLog.read(activity)
                if (latestEntries != entries) entries = latestEntries
            }
        }
    }
    var category by rememberSaveable { mutableStateOf("全部") }
    var period by rememberSaveable { mutableStateOf("最近15分钟") }
    var periodMenuExpanded by remember { mutableStateOf(false) }
    var loggingEnabled by remember { mutableStateOf(SleepMateLog.isLoggingEnabled(activity)) }
    var keyLogsEnabled by remember { mutableStateOf(SleepMateLog.isKeyLogsEnabled(activity)) }
    var verboseCameraDiagnostics by remember {
        mutableStateOf(SleepMateLog.isVerboseCameraDiagnosticsEnabled(activity))
    }
    var verboseRuntimeDiagnostics by remember {
        mutableStateOf(SleepMateLog.isVerboseRuntimeDiagnosticsEnabled(activity))
    }
    var confirmClear by remember { mutableStateOf(false) }

    val now = System.currentTimeMillis()
    val cutoff = when (period) {
        "最近5分钟" -> now - 5L * 60L * 1000L
        "最近15分钟" -> now - 15L * 60L * 1000L
        "最近30分钟" -> now - 30L * 60L * 1000L
        "最近1小时" -> now - 60L * 60L * 1000L
        else -> Long.MIN_VALUE
    }
    val timeFormat = remember {
        SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()).apply {
            isLenient = false
        }
    }
    val filteredEntries = entries.filter { line ->
        // Pending entries may still be in their original English form; the
        // background writer translates them only when persisting. Recognize the
        // source markers as well so category membership does not change on flush.
        val isEyeDiagnostic = line.contains("确认睁眼比例") ||
            line.contains("本轮检测已确认清醒") ||
            line.contains("双眼同时达到睁眼标准") ||
            line.contains("双眼同时睁开") ||
            line.contains("双眼未同时达到睁眼标准") ||
            line.contains("技术性无效") ||
            line.contains("双眼睁开帧数") ||
            line.contains("awake confirmed in window") ||
            line.contains("openFrames=") ||
            line.contains("validEyeFrames=") ||
            line.contains("unknownEyeFrames=") ||
            line.contains("awakeRatio=") ||
            line.contains("awakePct=") ||
            line.contains("lastLeft=") ||
            line.contains("lastRight=") ||
            Regex("""\bclass=(?:OPEN|NOT_BOTH_OPEN|TECHNICAL_INVALID)\b""").containsMatchIn(line)
        val explicitFailure = listOf("异常", "失败", "错误", "无效", "不可用")
            .any { line.contains(it) }
        val failureCount = Regex("""(?:失败次数|失败数量)\s*[=:：]\s*(?:[1-9]\d*(?:\.\d+)?|是)""")
            .containsMatchIn(line)
        val errorValue = line.contains("错误：") || line.contains("错误=")
        val timeoutValue = line.contains("超时=") || line.contains("超时：")
        // The log translator deliberately preserves exception payloads and markers
        // such as "exception", "error=", and Java/Kotlin exception class names.
        // Keep those records in the failure category instead of misclassifying
        // them as ordinary runtime messages.
        val technicalFailureMarker = Regex(
            """(?i)\b(?:[A-Za-z0-9_]*(?:Exception|Error)|exception|error\s*[:=]|failed|failure|invalid|unavailable|timed\s+out|timeout|OOM)\b"""
        ).containsMatchIn(line)
        val isException = explicitFailure || failureCount || errorValue || timeoutValue ||
            technicalFailureMarker
        val categoryMatches = when (category) {
            "运行" -> !isEyeDiagnostic && !isException
            "眼睛" -> isEyeDiagnostic
            "异常" -> isException
            else -> true
        }
        val timestamp = try {
            val position = java.text.ParsePosition(0)
            val parsed = if (line.length >= 19) timeFormat.parse(line.substring(0, 19), position) else null
            if (parsed != null && position.index == 19) parsed.time else null
        } catch (_: Exception) {
            null
        }
        // A malformed or legacy timestamp must not make a diagnostic record
        // disappear from a bounded time filter. Apply the cutoff only when the
        // timestamp was parsed completely and strictly.
        categoryMatches && (cutoff == Long.MIN_VALUE || timestamp == null || timestamp >= cutoff)
    }

    Column(Modifier.fillMaxSize()) {
        PageHeader("运行日志", onBack)
        PageContentCard(
            modifier = Modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 4.dp)
        ) {
            Column(
                Modifier.fillMaxSize(),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text("日志记录开关", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                    Spacer(Modifier.weight(1f))
                    Text("总开关", color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Switch(
                        checked = loggingEnabled,
                        onCheckedChange = { enabled ->
                            if (SleepMateLog.setLoggingEnabled(activity, enabled)) {
                                loggingEnabled = enabled
                            } else {
                                android.widget.Toast.makeText(activity, "日志总开关保存失败，请重试", android.widget.Toast.LENGTH_LONG).show()
                            }
                        }
                    )
                }
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text("关键日志", modifier = Modifier.weight(1f))
                    Switch(
                        checked = keyLogsEnabled,
                        onCheckedChange = { enabled ->
                            if (SleepMateLog.setKeyLogsEnabled(activity, enabled)) {
                                keyLogsEnabled = enabled
                            } else {
                                android.widget.Toast.makeText(activity, "关键日志设置保存失败，请重试", android.widget.Toast.LENGTH_LONG).show()
                            }
                        }
                    )
                    Spacer(Modifier.width(6.dp))
                    Text("详细诊断")
                    Switch(
                        checked = verboseRuntimeDiagnostics,
                        onCheckedChange = { enabled ->
                            if (SleepMateLog.setVerboseRuntimeDiagnosticsEnabled(activity, enabled)) {
                                verboseRuntimeDiagnostics = enabled
                            } else {
                                android.widget.Toast.makeText(activity, "详细诊断设置保存失败，请重试", android.widget.Toast.LENGTH_LONG).show()
                            }
                        }
                    )
                }
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text("摄像头逐帧诊断", modifier = Modifier.weight(1f))
                    Switch(
                        checked = verboseCameraDiagnostics,
                        onCheckedChange = { enabled ->
                            if (SleepMateLog.setVerboseCameraDiagnosticsEnabled(activity, enabled)) {
                                verboseCameraDiagnostics = enabled
                            } else {
                                android.widget.Toast.makeText(activity, "摄像头诊断设置保存失败，请重试", android.widget.Toast.LENGTH_LONG).show()
                            }
                        }
                    )
                }

                HorizontalDivider(Modifier.padding(vertical = 2.dp))
                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    listOf("全部", "运行", "眼睛", "异常").forEach { item ->
                        FilterChip(
                            selected = category == item,
                            onClick = {
                                category = item
                                entries = SleepMateLog.read(activity)
                            },
                            modifier = Modifier.weight(1f),
                            label = {
                                Text(item, modifier = Modifier.fillMaxWidth(), textAlign = androidx.compose.ui.text.style.TextAlign.Center)
                            }
                        )
                    }
                }
                Row(
                    Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("时间范围", color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Spacer(Modifier.width(12.dp))
                    Box {
                        OutlinedButton(onClick = { periodMenuExpanded = true }) {
                            Text("$period  ▾")
                        }
                        DropdownMenu(
                            expanded = periodMenuExpanded,
                            onDismissRequest = { periodMenuExpanded = false }
                        ) {
                            listOf("全部时间", "最近5分钟", "最近15分钟", "最近30分钟", "最近1小时").forEach { option ->
                                DropdownMenuItem(
                                    text = { Text(option) },
                                    onClick = {
                                        period = option
                                        periodMenuExpanded = false
                                        entries = SleepMateLog.read(activity)
                                    }
                                )
                            }
                        }
                    }
                    Spacer(Modifier.weight(1f))
                }

                OutlinedCard(
                    modifier = Modifier.fillMaxWidth().weight(1f),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(Modifier.fillMaxSize().padding(12.dp)) {
                        Row(
                            Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("日志记录内容", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                            Spacer(Modifier.weight(1f))
                            Text(
                                "${category} · ${period}",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        HorizontalDivider(Modifier.padding(vertical = 10.dp))
                        if (filteredEntries.isEmpty()) {
                            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                                Text(
                                    "当前分类和时间范围内暂无日志",
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        } else {
                            LazyColumn(
                                Modifier.weight(1f).fillMaxWidth(),
                                contentPadding = PaddingValues(vertical = 4.dp)
                            ) {
                                items(filteredEntries.reversed()) { line ->
                                    Text(
                                        line,
                                        Modifier.fillMaxWidth().padding(vertical = 6.dp),
                                        style = MaterialTheme.typography.bodySmall
                                    )
                                    HorizontalDivider(color = MaterialTheme.colorScheme.surfaceVariant)
                                }
                            }
                        }
                    }
                }

                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Button(
                        onClick = {
                            val clipboard = activity.getSystemService(Context.CLIPBOARD_SERVICE) as android.content.ClipboardManager
                            clipboard.setPrimaryClip(
                                android.content.ClipData.newPlainText(
                                    "SleepMate筛选日志",
                                    filteredEntries.asReversed().joinToString("\n")
                                )
                            )
                            android.widget.Toast.makeText(activity, "已复制${filteredEntries.size}条筛选日志", android.widget.Toast.LENGTH_SHORT).show()
                        },
                        modifier = Modifier.weight(1f),
                        enabled = filteredEntries.isNotEmpty()
                    ) { Text("复制当前筛选日志") }
                    OutlinedButton(onClick = { confirmClear = true }) { Text("清空全部") }
                }
            }
        }
    }

    if (confirmClear) {
        AlertDialog(
            onDismissRequest = { confirmClear = false },
            title = { Text("清空全部日志？") },
            text = { Text("这会删除本机保存的全部日志，不受当前分类和时间筛选影响。") },
            confirmButton = {
                TextButton(onClick = {
                    SleepMateLog.clear(activity)
                    entries = emptyList()
                    confirmClear = false
                }) { Text("确认清空") }
            },
            dismissButton = {
                TextButton(onClick = { confirmClear = false }) { Text("取消") }
            }
        )
    }
}

@Composable
private fun ThemeScreen(
    selected: ThemeMode,
    onBack: () -> Unit,
    onSelect: (ThemeMode) -> Unit
) {
    Column(Modifier.fillMaxSize()) {
        PageHeader("外观主题", onBack)
        Column(
            Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            PageContentCard {
                Text(
                    "选择 SleepMate 的显示主题。跟随系统为默认模式，会随手机深色/浅色设置自动切换。",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                ThemeMode.values().forEach { mode ->
                    Row(
                        Modifier.fillMaxWidth().clickable { onSelect(mode) }.padding(vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(Modifier.weight(1f)) {
                            Text(mode.label, style = MaterialTheme.typography.bodyLarge)
                            if (mode == ThemeMode.SYSTEM) {
                                Text("默认", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
                            }
                        }
                        RadioButton(selected = selected == mode, onClick = { onSelect(mode) })
                    }
                    HorizontalDivider(color = MaterialTheme.colorScheme.surfaceVariant)
                }
            }
        }
    }
}

@Composable
private fun AboutScreen(activity: MainActivity, onBack: () -> Unit) {
    val versionName = remember {
        try {
            @Suppress("DEPRECATION")
            activity.packageManager.getPackageInfo(activity.packageName, 0).versionName ?: "未知"
        } catch (_: Exception) { "未知" }
    }
    Column(Modifier.fillMaxSize()) {
        PageHeader("关于 SleepMate", onBack)
        Column(
            Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            PageContentCard {
                Column(
                    Modifier.fillMaxWidth(),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Image(
                        painter = painterResource(R.drawable.ic_sleepmate_content),
                        contentDescription = "SleepMate 正式图标",
                        modifier = Modifier.size(68.dp),
                        contentScale = ContentScale.Fit
                    )
                    Text("SleepMate", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
                    Text("让你安心入睡，让手机及时休息。", style = MaterialTheme.typography.bodyMedium)
                }
                HorizontalDivider()
                AboutLine("项目用途", "适合看手机容易犯困的你。看视频、刷短视频、阅读时，不知不觉就容易睡着？SleepMate 帮助监测你的使用状态，在符合条件时自动采取保护措施，减少手机一直亮屏运行的情况。")
                AboutLine("版本", versionName)
                AboutLine("项目状态", "当前代码已通过自动化单元测试、Android Lint 与 ARM64 Release 构建；尚未完成全面真机验证。")
                AboutLine("隐私原则", "以本机处理为设计目标，不上传摄像头画面或人脸数据。")
                TextButton(
                    onClick = {
                        activity.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("https://aiccest.github.io/SleepMate/")))
                    },
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text(
                        "访问 SleepMate 项目介绍页面 ›",
                        modifier = Modifier.fillMaxWidth(),
                        textAlign = androidx.compose.ui.text.style.TextAlign.Center
                    )
                }
            }
        }
    }
}

@Composable
private fun AboutLine(title: String, value: String) {
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(title, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
        Text(value, style = MaterialTheme.typography.bodyMedium)
    }
}
