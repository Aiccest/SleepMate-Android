package com.sleepmate.app

import android.app.AppOpsManager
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
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class InstalledMonitorApp(
    val packageName: String,
    val label: String,
    val icon: Bitmap
)

private enum class Screen {
    HOME, SETTINGS, MONITOR_APPS, STRATEGY, ABOUT, LOGS, THEME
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
        val value = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getString(KEY_THEME_MODE, ThemeMode.SYSTEM.name)
        return runCatching { ThemeMode.valueOf(value ?: ThemeMode.SYSTEM.name) }
            .getOrDefault(ThemeMode.SYSTEM)
    }

    fun saveMode(context: Context, mode: ThemeMode) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .edit().putString(KEY_THEME_MODE, mode.name).apply()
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
        ProtectionService.restoreIfEnabled(this)
    }

    override fun onResume() {
        super.onResume()
        refreshPermissions()
        ProtectionService.restoreIfEnabled(this)
    }

    fun refreshPermissions() {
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
        notificationsGranted = appNotificationsEnabled && postNotificationsPermissionGranted
        if (previousNotificationsGranted != notificationsGranted) {
            SleepMateLog.record(this, "notification availability state changed $previousNotificationsGranted -> $notificationsGranted sdk=${Build.VERSION.SDK_INT}")
        }
        SleepMateLog.record(
            this,
            "permission snapshot notification sdk=${Build.VERSION.SDK_INT} postNotificationsPermission=$postNotificationsPermissionGranted appNotificationsEnabled=$appNotificationsEnabled displayedGranted=$notificationsGranted"
        )
        val dpm = getSystemService(Context.DEVICE_POLICY_SERVICE) as DevicePolicyManager
        adminActive = dpm.isAdminActive(ComponentName(this, SleepGuardAdminReceiver::class.java))
        val ops = getSystemService(Context.APP_OPS_SERVICE) as AppOpsManager
        usageAccessGranted = try {
            ops.checkOpNoThrow(AppOpsManager.OPSTR_GET_USAGE_STATS, android.os.Process.myUid(), packageName) == AppOpsManager.MODE_ALLOWED
        } catch (_: Exception) { false }
        overlayPermissionGranted = Settings.canDrawOverlays(this)
        loadLaunchableApps()
    }

    @Suppress("DEPRECATION")
    private fun loadLaunchableApps() {
        if (appsLoading) return
        appLoadJob?.cancel()
        appLoadJob = lifecycleScope.launch {
            appsLoading = true
            val apps = withContext(Dispatchers.IO) {
                val launcherIntent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
                packageManager.queryIntentActivities(launcherIntent, 0)
                    .mapNotNull { info ->
                        val appPackage = info.activityInfo?.packageName ?: return@mapNotNull null
                        if (appPackage == packageName) return@mapNotNull null
                        try {
                            val drawable = info.loadIcon(packageManager)
                            val width = 96
                            val bitmap = Bitmap.createBitmap(width, width, Bitmap.Config.ARGB_8888)
                            val canvas = Canvas(bitmap)
                            drawable.setBounds(0, 0, width, width)
                            drawable.draw(canvas)
                            InstalledMonitorApp(
                                packageName = appPackage,
                                label = info.loadLabel(packageManager)?.toString()?.ifBlank { appPackage } ?: appPackage,
                                icon = bitmap
                            )
                        } catch (_: Exception) { null }
                    }
                    .distinctBy { it.packageName }
                    .sortedBy { it.label.lowercase() }
            }
            installedMonitorApps = apps
            appsLoading = false
        }
    }

    fun requestCamera() = cameraPermission.launch(android.Manifest.permission.CAMERA)
    fun requestNotificationsIfNeeded() {
        SleepMateLog.record(this, "notification permission request entry sdk=${Build.VERSION.SDK_INT} currentlyGranted=$notificationsGranted")
        if (Build.VERSION.SDK_INT >= 33 && !notificationsGranted) {
            SleepMateLog.record(this, "notification permission request launch")
            try {
                notificationPermission.launch(android.Manifest.permission.POST_NOTIFICATIONS)
            } catch (e: Exception) {
                SleepMateLog.record(this, "notification permission request launch FAILED error=${e.javaClass.simpleName}:${e.message ?: "no_message"}")
                throw e
            }
        } else {
            SleepMateLog.record(this, "notification permission request skipped reason=${if (Build.VERSION.SDK_INT < 33) "runtime_permission_not_required" else "already_granted"}")
        }
    }
    fun openUsageAccess() = startActivity(Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS))
    fun openOverlayPermission() {
        val intent = Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName"))
        startActivity(intent)
    }

    fun openAdminActivation() {
        val component = ComponentName(this, SleepGuardAdminReceiver::class.java)
        startActivity(Intent(DevicePolicyManager.ACTION_ADD_DEVICE_ADMIN).apply {
            putExtra(DevicePolicyManager.EXTRA_DEVICE_ADMIN, component)
            putExtra(DevicePolicyManager.EXTRA_ADD_EXPLANATION, "允许 SleepMate 在确认符合睡眠条件后锁定屏幕。")
        })
    }
}

@Composable
private fun SleepMateApp(activity: MainActivity) {
    var screen by rememberSaveable { mutableStateOf(Screen.HOME.name) }
    var themeMode by remember { mutableStateOf(ThemePreferences.getMode(activity)) }
    val systemDark = isSystemInDarkTheme()
    val useDarkTheme = when (themeMode) {
        ThemeMode.SYSTEM -> systemDark
        ThemeMode.LIGHT -> false
        ThemeMode.DARK -> true
    }
    val running by ProtectionService.running.collectAsState()
    var selectedPackages by remember {
        mutableStateOf(MediaAppPreferences.getSelectedPackages(activity))
    }

    fun updateSelection(updated: Set<String>) {
        selectedPackages = updated
        MediaAppPreferences.saveSelectedPackages(activity, updated)
        if (ProtectionService.running.value) {
            activity.startService(
                Intent(activity, ProtectionService::class.java)
                    .setAction(ProtectionService.ACTION_SELECTION_CHANGED)
            )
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
                            activity.requestNotificationsIfNeeded()
                            if (!activity.adminActive) {
                                android.widget.Toast.makeText(
                                    activity,
                                    "监测可以启动，但未激活设备管理员，确认入睡后无法自动锁屏。建议先激活自动锁屏权限。",
                                    android.widget.Toast.LENGTH_LONG
                                ).show()
                            }
                            ProtectionService.start(activity)
                        }
                    },
                    onStop = {
                        ProtectionService.stop(activity)
                    }
                )
                Screen.SETTINGS -> SettingsScreen(
                    onBack = { screen = Screen.HOME.name },
                    onMonitorApps = { screen = Screen.MONITOR_APPS.name },
                    onStrategy = { screen = Screen.STRATEGY.name },
                    onAbout = { screen = Screen.ABOUT.name },
                    onLogs = { screen = Screen.LOGS.name },
                    onTheme = { screen = Screen.THEME.name },
                    onTestLock = {
                        activity.refreshPermissions()
                        if (activity.adminActive) {
                            (activity.getSystemService(Context.DEVICE_POLICY_SERVICE) as DevicePolicyManager).lockNow()
                        } else activity.openAdminActivation()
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
                Screen.THEME -> ThemeScreen(
                    selected = themeMode,
                    onBack = { screen = Screen.SETTINGS.name },
                    onSelect = {
                        themeMode = it
                        ThemePreferences.saveMode(activity, it)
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
                painter = painterResource(R.drawable.ic_sleepmate_foreground),
                contentDescription = "SleepMate 正式图标",
                modifier = Modifier.size(62.dp),
                contentScale = ContentScale.Fit
            )
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                Text("SleepMate", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
                Text("让用户安心入睡，让手机及时休息", style = MaterialTheme.typography.bodySmall)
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
                        if (running) "运行中" else "已停止",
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
                Slider(
                    value = intervalMinutes.toFloat(),
                    onValueChange = { value ->
                        intervalMinutes = (value / 5f).roundToInt() * 5
                    },
                    valueRange = 5f..30f,
                    steps = 4,
                    enabled = !running,
                    onValueChangeFinished = {
                        DetectionIntervalPreferences.saveMinutes(activity, intervalMinutes)
                        SleepMateLog.record(activity, "detection interval preference saved minutes=$intervalMinutes")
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
                    onClick = if (android.os.Build.VERSION.SDK_INT >= 33) {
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
    onTestLock: () -> Unit
) {
    Column(Modifier.fillMaxSize()) {
        PageHeader("设置", onBack)
        Column(
            Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            SettingsEntry("监测应用管理", "选择需要纳入睡眠保护的应用", onMonitorApps)
            SettingsEntry("低功耗监测策略", "查看检测流程、触发条件和时间安排", onStrategy)
            SettingsEntry("运行日志", "查看最近运行记录，方便排查问题", onLogs)
            SettingsEntry("外观主题", "跟随系统或手动选择浅色、深色", onTheme)
            SettingsEntry("关于 SleepMate", "项目介绍、版本信息、开源协议", onAbout)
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
                    onClick = { activity.refreshPermissions() },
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
                Text("工作流程", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                Text("1. 仅当你勾选的应用处于前台时，SleepMate 才进行监测；离开全部所选应用后暂停。")
                Text("2. 首页可选择5、10、15、20、25或30分钟检测间隔。所选应用进入前台后先等待该间隔，期间不注册加速度传感器；等待结束后注册传感器。手机连续静止约8秒，才启动前置摄像头。检测到明显移动后，重新等待用户选择的完整间隔，再次满足连续静止约8秒后检测。")
                Text("3. 单次摄像头检测最多持续10秒，从前置摄像头成功绑定、开始图像分析时计时。只有可靠人脸通过验证、左右眼概率均达到各自阈值，并连续满足至少5帧且持续至少1秒，才确认清醒；一旦确认清醒立即结束本轮，不必等满10秒。帧间证据间隔超过1.5秒会重新累计。")
                Text("4. 只有技术检测窗口有效、但窗口结束仍未确认双眼同时可靠睁开时，才进入睡眠候选。没有可靠人脸、眼睛概率缺失、姿态不可靠或验证未通过，都不能提供清醒证据；如果本轮整体技术窗口仍有效，结束时仍按“未确认清醒”处理。摄像头启动或分析异常、有效帧不足、运动传感器缺失或采样无效属于技术性无效，不判睡，按用户设置的检测间隔复查。")
                Text("5. 睡眠候选保护顺序：尽力暂停媒体播放；尝试返回 HOME；最多等待3秒确认返回结果；随后检查设备管理员是否激活；只有管理员已激活且屏幕仍亮时才调用锁屏。媒体暂停失败、HOME失败、异常或超时，都不能阻止后续锁屏条件检查；屏幕已关闭时不重复锁屏。")
                Text("6. 每轮摄像头检测结束后关闭摄像头并注销运动传感器。确认清醒后，按首页选择的固定间隔安排下一轮正常复查，不再递增到15、20、25、30分钟。")
                Text("7. 屏幕熄灭后停止睡眠检测、摄像头和运动传感器；重新亮屏后，仅当所选应用仍在前台时才重新开始等待。")
            }
            PageContentCard {
                Text("眼睛识别参数", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                Text("左右眼睁开概率阈值目前均为0.25；连续确认要求双眼同时达到阈值，至少5帧且持续至少1秒，证据帧间隔超过1.5秒会重新累计。ML Kit候选人脸还需通过FaceValidationEngine的几何验证，其中包括双眼轮廓点与EAR几何检查；EAR参与人脸候选准入，不是独立的睡眠判定阈值。diagnosticSnapshot生成的[EAR_TEST]仅供诊断，不参与正式判断。")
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
    val timeFormat = remember { SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()) }
    val filteredEntries = entries.filter { line ->
        val isEar = line.contains("[EAR_TEST]")
        val lower = line.lowercase(Locale.ROOT)
        val isException = listOf("异常", "failed", "exception", "timeout", "失败", "error=", "错误", "无效")
            .any { lower.contains(it.lowercase(Locale.ROOT)) }
        val categoryMatches = when (category) {
            "运行" -> !isEar && !isException
            "EAR" -> isEar
            "异常" -> isException
            else -> true
        }
        val timestamp = try { timeFormat.parse(line.take(19))?.time ?: 0L } catch (_: Exception) { 0L }
        categoryMatches && (cutoff == Long.MIN_VALUE || timestamp >= cutoff)
    }

    Column(Modifier.fillMaxSize()) {
        PageHeader("运行日志", onBack)
        OutlinedCard(
            modifier = Modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 4.dp),
            shape = RoundedCornerShape(20.dp)
        ) {
            Column(
                Modifier.fillMaxSize().padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text("日志记录开关", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                    Spacer(Modifier.weight(1f))
                    Text("总开关", color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Switch(
                        checked = loggingEnabled,
                        onCheckedChange = {
                            loggingEnabled = it
                            SleepMateLog.setLoggingEnabled(activity, it)
                        }
                    )
                }
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text("关键日志", modifier = Modifier.weight(1f))
                    Switch(
                        checked = keyLogsEnabled,
                        onCheckedChange = {
                            keyLogsEnabled = it
                            SleepMateLog.setKeyLogsEnabled(activity, it)
                        }
                    )
                    Spacer(Modifier.width(6.dp))
                    Text("详细诊断")
                    Switch(
                        checked = verboseRuntimeDiagnostics,
                        onCheckedChange = {
                            verboseRuntimeDiagnostics = it
                            SleepMateLog.setVerboseRuntimeDiagnosticsEnabled(activity, it)
                        }
                    )
                }
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text("摄像头逐帧诊断", modifier = Modifier.weight(1f))
                    Switch(
                        checked = verboseCameraDiagnostics,
                        onCheckedChange = {
                            verboseCameraDiagnostics = it
                            SleepMateLog.setVerboseCameraDiagnosticsEnabled(activity, it)
                        }
                    )
                }

                HorizontalDivider(Modifier.padding(vertical = 2.dp))
                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    listOf("全部", "运行", "EAR", "异常").forEach { item ->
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
                                    filteredEntries.joinToString("\n")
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
                        painter = painterResource(R.drawable.ic_sleepmate_foreground),
                        contentDescription = "SleepMate 正式图标",
                        modifier = Modifier.size(62.dp),
                        contentScale = ContentScale.Fit
                    )
                    Text("SleepMate", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
                    Text("让用户安心入睡，让手机及时休息", style = MaterialTheme.typography.bodyMedium)
                }
                HorizontalDivider()
                AboutLine("项目用途", "在用户使用指定应用时，尝试识别入睡状态，并在符合条件后直接锁定屏幕，减少不必要的亮屏耗电。")
                AboutLine("版本", versionName)
                AboutLine("项目状态", "开发原型，自动睡眠检测链路尚未完成全面构建与真机验证。")
                AboutLine("开源协议", "GNU General Public License v3.0 only（GPL-3.0-only）")
                AboutLine("隐私原则", "以本机处理为设计目标，不上传摄像头画面或人脸数据。")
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
