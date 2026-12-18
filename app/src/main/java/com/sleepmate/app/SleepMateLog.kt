package com.sleepmate.app

import android.content.Context
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.ArrayDeque
import java.util.concurrent.Executors
import java.util.UUID

object SleepMateLog {
    private const val PREFS = "sleepmate_diagnostic_logs"
    private const val KEY_ENTRIES = "entries"
    private const val KEY_CRITICAL_ENTRIES = "critical_entries"
    private const val MAX_ENTRIES = 300
    private const val PERSISTED_ENTRY_ID_MARKER = "\u001Fsm-log-id:"
    private const val PROTECTION_PREFS = "sleepmate_protection_state"
    private const val KEY_PROTECTION_ENABLED = "protection_enabled"
    private const val DIAGNOSTIC_PREFS = "sleepmate_diagnostic_settings"
    private const val KEY_LOGGING_ENABLED = "logging_enabled"
    private const val KEY_KEY_LOGS_ENABLED = "key_logs_enabled"
    private const val KEY_VERBOSE_RUNTIME_DIAGNOSTICS = "verbose_runtime_diagnostics"

    fun isLoggingEnabled(context: Context): Boolean = try {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_LOGGING_ENABLED, false)
    } catch (error: Exception) {
        reportAppendFailure(error)
        false
    }

    fun setLoggingEnabled(context: Context, enabled: Boolean): Boolean =
        setDiagnosticBoolean(context, KEY_LOGGING_ENABLED, enabled, defaultValue = false)

    fun isKeyLogsEnabled(context: Context): Boolean = try {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_KEY_LOGS_ENABLED, true)
    } catch (error: Exception) {
        reportAppendFailure(error)
        false
    }

    fun setKeyLogsEnabled(context: Context, enabled: Boolean): Boolean =
        setDiagnosticBoolean(context, KEY_KEY_LOGS_ENABLED, enabled, defaultValue = true, flushCameraBatch = true)

    fun add(context: Context, message: String) {
        try {
            synchronized(stateLock) {
                val protectionEnabled = context.getSharedPreferences(PROTECTION_PREFS, Context.MODE_PRIVATE)
                    .getBoolean(KEY_PROTECTION_ENABLED, false)
                if (!protectionEnabled || !isLoggingEnabled(context) || !isKeyLogsEnabled(context)) return
                enqueueEntryLocked(context, message, critical = true)
            }
        } catch (error: Exception) {
            reportAppendFailure(error)
        }
    }

    // Lifecycle records remain available when protection is being stopped, but
    // still obey the user's diagnostic logging and key-log switches.
    fun addCritical(context: Context, message: String) {
        try {
            synchronized(stateLock) {
                if (!isLoggingEnabled(context) || !isKeyLogsEnabled(context)) return
                flushCameraBatchLocked(context)
                enqueueEntryLocked(context, message, critical = true)
            }
        } catch (error: Exception) {
            reportAppendFailure(error)
        }
    }

    // Translate SleepMate-owned diagnostic labels at the single logging boundary.
    // Android/ML Kit exception class names, error codes, package names and values remain intact.
    private val diagnosticTranslations = mapOf(
        "camera summary" to "摄像头检测汇总",
        "awake confirmed in window" to "本轮检测已确认清醒",
        "awakePct" to "确认睁眼比例",
        "unknownPct" to "无法判断比例",
        "valid" to "本轮检测有效",
        "frames" to "检测画面数",
        "analyzerCallbacks" to "图像分析回调次数",
        "analyzeEntries" to "进入图像分析次数",
        "stale" to "过期画面",
        "triggered" to "已触发保护流程",
        "screenOff" to "屏幕已关闭",
        "targetBackground" to "目标应用已退到后台",
        "detectorUnavailable" to "人脸检测器不可用",
        "submitted" to "已提交分析",
        "success" to "分析成功",
        "complete" to "分析完成",
        "coverageMs" to "有效检测覆盖时长毫秒",
        "maxGapMs" to "最长检测间隔毫秒",
        "drainTimeout" to "图像分析等待超时",
        "faceMissing" to "未检测到人脸帧数",
        "validationRejected" to "人脸验证未通过帧数",
        "openFrames" to "双眼同时达到睁眼标准帧数",
        "validEyeFrames" to "眼睛数据有效帧数",
        "unknownEyeFrames" to "无法判断眼睛状态帧数",
        "awakeRatio" to "确认睁眼比例",
        "unknownRatio" to "无法判断比例",
        "thresholds" to "判定阈值",
        "faceCandidates" to "人脸候选总数",
        "invalidFrameDimensions" to "图像尺寸无效",
        "invalidFaceBounds" to "人脸框无效",
        "boundsOutside" to "人脸框完全超出图像",
        "boundsExceed" to "人脸框超出图像边界",
        "tooSmall" to "人脸宽度不足5%",
        "left" to "左眼",
        "right" to "右眼",
        "rawEAR" to "原始眼睛纵横比",
        "window" to "检测窗口",
        "rotation" to "图像旋转角度",
        "instance" to "服务实例",
        "pid" to "进程编号",
        "startId" to "启动编号",
        "action" to "启动动作",
        "flags" to "系统标记",
        "running" to "服务运行中",
        "monitoring" to "监测循环运行中",
        "loop" to "监测循环",
        "active" to "活动",
        "screen" to "屏幕",
        "target" to "目标应用",
        "foreground" to "前台",
        "background" to "后台",
        "package" to "应用包名",
        "timestamp" to "事件时间",
        "elapsedRealtime" to "系统运行时长",
        "pidChanged" to "进程是否变化",
        "previousInstance" to "上一个服务实例",
        "previousPid" to "上一个进程编号",
        "previousCreatedElapsed" to "上一个实例创建时长",
        "currentInstance" to "当前服务实例",
        "currentPid" to "当前进程编号",
        "expected-on" to "期望保持开启",
        "intent=null" to "启动指令为空",
        "RESUMED" to "页面已进入前台",
        "PAUSED" to "页面已离开前台",
        "START" to "启动",
        "RECOVER" to "恢复",
        "RECONCILE" to "状态校准",
        "SELECTION_CHANGED" to "所选应用已变更",
        "null intent" to "空启动指令",
        "timeout" to "超时",
        "exception" to "异常",
        "error" to "错误",
        "successfully" to "成功",
        "failed" to "失败",
        "started" to "已启动",
        "stopped" to "已停止",
        "true" to "是",
        "false" to "否"
    )


    private data class QueuedEntry(
        val id: Long,
        val timestampMs: Long,
        val message: String,
        val critical: Boolean = false,
        val persistenceId: String = UUID.randomUUID().toString(),
        @Volatile var translatedMessage: String? = null
    )

    private data class WriteOperation(
        val epoch: Long,
        val entries: MutableList<QueuedEntry> = mutableListOf(),
        val clear: Boolean = false
    )

    // All disk writes share one ordered worker.
    private val writeExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "SleepMateLogWriter").apply { isDaemon = true }
    }
    private val stateLock = Any()
    private val pendingEntries = mutableListOf<QueuedEntry>()
    private val writeOperations = ArrayDeque<WriteOperation>()
    private var writerScheduled = false
    private var nextEntryId = 1L
    private var clearEpoch = 0L
    private var persistedEntriesCache: MutableList<String>? = null
    private var persistedCriticalEntriesCache: MutableList<String>? = null

    private val timestampFormatter = object : ThreadLocal<SimpleDateFormat>() {
        override fun initialValue(): SimpleDateFormat =
            SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.getDefault())
    }

    private fun formatTimestamp(timestampMs: Long): String =
        timestampFormatter.get()!!.format(Date(timestampMs))

    /**
     * Sort all diagnostic classes together using millisecond precision.
     * Older persisted lines without milliseconds remain readable and sort as
     * the start of their recorded second.
     */
    internal fun sortDiagnosticLogEntries(
        entries: List<Pair<String, Boolean>>
    ): List<Pair<String, Boolean>> =
        entries.sortedBy { entry ->
            val timestamp = entry.first
            // Legacy records have no millisecond component. Treat them as the
            // beginning of their second and preserve input order for same-second
            // legacy entries instead of accidentally sorting by message text.
            timestamp.take(19) +
                if (timestamp.getOrNull(19) == '.') timestamp.substring(19, 23) else ""
        }.takeLast(MAX_ENTRIES)

    /** Merge a failed write batch without collapsing legitimate duplicate log lines. */
    internal fun mergeDiagnosticEntriesForRetry(
        persisted: List<Pair<String, Boolean>>,
        additions: List<Pair<String, Boolean>>
    ): List<Pair<String, Boolean>> {
        val merged = persisted.toMutableList()
        val persistedIds = persisted.mapNotNullTo(HashSet()) { persistedEntryId(it.first) }
        additions.forEach { entry ->
            val id = persistedEntryId(entry.first)
            if (id == null || persistedIds.add(id)) merged.add(entry)
        }
        return sortDiagnosticLogEntries(merged)
    }

    private fun persistedEntryId(line: String): String? {
        val markerIndex = line.lastIndexOf(PERSISTED_ENTRY_ID_MARKER)
        if (markerIndex < 0) return null
        return line.substring(markerIndex + PERSISTED_ENTRY_ID_MARKER.length).takeIf { it.isNotBlank() }
    }

    internal fun displayDiagnosticEntry(line: String): String {
        val markerIndex = line.lastIndexOf(PERSISTED_ENTRY_ID_MARKER)
        return if (markerIndex < 0) line else line.substring(0, markerIndex)
    }

    private fun trimPendingEntriesLocked() {
        if (pendingEntries.size <= MAX_ENTRIES) return
        val retained = pendingEntries.sortedBy { it.timestampMs }.takeLast(MAX_ENTRIES)
        pendingEntries.clear()
        pendingEntries.addAll(retained)
        val retainedIds = pendingEntries.mapTo(HashSet()) { it.id }
        pendingCameraEntries.removeAll { it.id !in retainedIds }
        val iterator = writeOperations.iterator()
        while (iterator.hasNext()) {
            val operation = iterator.next()
            if (operation.clear) continue
            operation.entries.removeAll { it.id !in retainedIds }
            if (operation.entries.isEmpty()) iterator.remove()
        }
    }

    private fun enqueueEntryLocked(context: Context, message: String, critical: Boolean = false) {
        val entry = QueuedEntry(
            id = nextEntryId++,
            timestampMs = System.currentTimeMillis(),
            message = message,
            critical = critical
        )
        pendingEntries.add(entry)
        trimPendingEntriesLocked()
        if (pendingEntries.any { it.id == entry.id }) enqueueBatchLocked(context, listOf(entry))
    }

    private fun enqueueBatchLocked(context: Context, batch: List<QueuedEntry>) {
        if (batch.isEmpty()) return
        val last = writeOperations.peekLast()
        if (last != null && !last.clear && last.epoch == clearEpoch) {
            writeOperations.removeLast()
            last.entries.addAll(batch)
            // Reinsert the mutated operation: removeLast() detached the object
            // from the deque, so mutating it alone would silently drop this batch.
            writeOperations.addLast(last)
        } else {
            writeOperations.addLast(WriteOperation(epoch = clearEpoch, entries = batch.toMutableList()))
        }
        scheduleWriterLocked(context)
    }

    private fun scheduleWriterLocked(context: Context) {
        if (writerScheduled) return
        writerScheduled = true
        try {
            writeExecutor.execute { drainWriteOperations(context.applicationContext) }
        } catch (error: Exception) {
            // Ordinary thread creation/queue submission failures leave records queued for retry.
            // Keep the queued records and make a later enqueue able to retry.
            writerScheduled = false
            try {
                android.util.Log.e("SleepMateLog", "Unable to schedule diagnostic log writer", error)
            } catch (_: Exception) {
                // Logging failure must not escape into service callbacks.
            }
        } catch (error: Error) {
            // Keep the scheduler state retryable, but never hide a fatal Error.
            writerScheduled = false
            throw error
        }
    }

    private fun drainWriteOperations(context: Context) {
        while (true) {
            val operation = synchronized(stateLock) {
                val first = writeOperations.pollFirst()
                if (first == null) {
                    writerScheduled = false
                    return
                }
                if (first.clear) {
                    first
                } else {
                    val combined = first.entries
                    while (true) {
                        val next = writeOperations.peekFirst() ?: break
                        if (next.clear || next.epoch != first.epoch) break
                        writeOperations.removeFirst()
                        combined.addAll(next.entries)
                    }
                    first.copy(entries = combined)
                }
            }

            try {
                if (operation.clear) {
                    val cleared = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                        .edit().remove(KEY_ENTRIES).remove(KEY_CRITICAL_ENTRIES).commit()
                    check(cleared) { "Unable to commit diagnostic log clear" }
                } else {
                    persistBatch(context, operation.entries, operation.epoch)
                }
            } catch (error: Throwable) {
                synchronized(stateLock) {
                    var continueWithQueuedWrite = false
                    // A clear may have advanced the epoch while this operation was
                    // in flight. Never put obsolete appends or clear barriers back
                    // ahead of the newer clear operation.
                    if (operation.epoch == clearEpoch) {
                        if (operation.clear) {
                            // Keep the clear barrier ahead of all later appends.
                            // A later enqueue will retry it without reordering data.
                            writeOperations.addFirst(operation)
                        } else {
                            // Capacity trimming may also have removed entries while
                            // this batch was in flight. Retry only entries that are
                            // still present in the bounded pending snapshot.
                            val pendingIds = pendingEntries.mapTo(HashSet()) { it.id }
                            val retainedEntries = operation.entries.filter { it.id in pendingIds }
                            val next = writeOperations.peekFirst()
                            if (next != null && !next.clear && next.epoch == operation.epoch) {
                                // A same-generation batch arrived while this write was
                                // in flight. Merge the failed older entries before it,
                                // then continue once; if that combined write also fails
                                // with no newer work, it remains queued for the next retry.
                                if (retainedEntries.isNotEmpty()) {
                                    next.entries.addAll(0, retainedEntries)
                                }
                                continueWithQueuedWrite = true
                            } else if (retainedEntries.isNotEmpty()) {
                                writeOperations.addFirst(
                                    operation.copy(entries = retainedEntries.toMutableList())
                                )
                            }
                        }
                    }
                    writerScheduled = false
                    // A newer clear generation supersedes this failed operation.
                    // A same-generation append is also allowed to wake the writer,
                    // but only after the failed batch has been merged into it.
                    if (writeOperations.isNotEmpty() &&
                        (operation.epoch != clearEpoch || continueWithQueuedWrite)
                    ) {
                        scheduleWriterLocked(context)
                    }
                }
                try {
                    android.util.Log.e("SleepMateLog", "Diagnostic log persistence failed; queued data retained for retry", error)
                } catch (_: Exception) {
                    // Preserve the writer's queue/epoch recovery even if logging fails.
                }
                if (error is Error) throw error
                return
            }
        }
    }

    private fun persistBatch(context: Context, batch: List<QueuedEntry>, epoch: Long) {
        // Expensive translation and string processing stay on the writer thread.
        val translated = batch.map { entry ->
            entry.translatedMessage ?: translateDiagnosticMessage(entry.message).also {
                entry.translatedMessage = it
            }
        }
        val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val baseVerboseEntries = prefs.getString(KEY_ENTRIES, "").orEmpty()
            .lines().filter { it.isNotBlank() }
        val baseCriticalEntries = prefs.getString(KEY_CRITICAL_ENTRIES, "").orEmpty()
            .lines().filter { it.isNotBlank() }

        // Capture the batch's currently eligible entries, but never hold stateLock
        // while committing disk I/O. A concurrent enqueue may trim this snapshot;
        // the post-commit reconciliation below removes any entries evicted in flight.
        val addedEntries = synchronized(stateLock) {
            if (epoch != clearEpoch) return
            val pendingIds = pendingEntries.mapTo(HashSet()) { it.id }
            batch.mapIndexedNotNull { index, entry ->
                if (entry.id !in pendingIds) null
                else Triple(
                    entry.id,
                    "${formatTimestamp(entry.timestampMs)}  ${translated[index]}$PERSISTED_ENTRY_ID_MARKER${entry.persistenceId}",
                    entry.critical
                )
            }
        }
        var retainedIds = addedEntries.mapTo(HashSet()) { it.first }

        fun buildRetainedEntries(): Pair<List<String>, List<String>> {
            // Match persisted occurrences one-for-one: retries remain idempotent,
            // while legitimate duplicate diagnostic events are never collapsed.
            val persisted = baseVerboseEntries.map { it to false } +
                baseCriticalEntries.map { it to true }
            val additions = addedEntries.filter { it.first in retainedIds }
                .map { it.second to it.third }
            val combined = mergeDiagnosticEntriesForRetry(persisted, additions)
            return Pair(
                combined.filterNot { it.second }.map { it.first },
                combined.filter { it.second }.map { it.first }
            )
        }

        var retained = buildRetainedEntries()
        while (true) {
            // apply() cannot report a disk-write failure. A checked commit lets the
            // outer writer retain/requeue these still-pending entries on failure.
            val committed = prefs.edit()
                .putString(KEY_ENTRIES, retained.first.joinToString("\n"))
                .putString(KEY_CRITICAL_ENTRIES, retained.second.joinToString("\n"))
                .commit()
            check(committed) { "Unable to commit diagnostic log batch" }

            val needsReconcile = synchronized(stateLock) {
                // A clear may have advanced the epoch during commit. Its queued
                // barrier runs next; never repopulate the cleared in-memory caches.
                if (epoch != clearEpoch) return
                val currentlyPendingIds = pendingEntries.mapTo(HashSet()) { it.id }
                val stillRetainedIds = retainedIds.filterTo(HashSet()) {
                    it in currentlyPendingIds
                }
                if (stillRetainedIds == retainedIds) {
                    persistedEntriesCache?.let { cache ->
                        cache.clear()
                        cache.addAll(retained.first)
                    }
                    persistedCriticalEntriesCache?.let { cache ->
                        cache.clear()
                        cache.addAll(retained.second)
                    }
                    pendingEntries.removeAll { it.id in retainedIds }
                    false
                } else {
                    // Some batch entries were evicted while commit() was running.
                    // Rewrite without those entries before acknowledging the batch.
                    retainedIds = stillRetainedIds
                    true
                }
            }
            if (!needsReconcile) return
            retained = buildRetainedEntries()
        }
    }

    fun isVerboseRuntimeDiagnosticsEnabled(context: Context): Boolean = try {
        context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            .getBoolean(KEY_VERBOSE_RUNTIME_DIAGNOSTICS, false)
    } catch (error: Exception) {
        reportAppendFailure(error)
        false
    }

    fun setVerboseRuntimeDiagnosticsEnabled(context: Context, enabled: Boolean): Boolean =
        setDiagnosticBoolean(context, KEY_VERBOSE_RUNTIME_DIAGNOSTICS, enabled, defaultValue = false)

    fun addVerbose(context: Context, message: String) {
        try {
            synchronized(stateLock) {
                if (!isLoggingEnabled(context) || !isVerboseRuntimeDiagnosticsEnabled(context)) return
                val protectionEnabled = context.getSharedPreferences(PROTECTION_PREFS, Context.MODE_PRIVATE)
                    .getBoolean(KEY_PROTECTION_ENABLED, false)
                if (!protectionEnabled) return
                flushCameraBatchLocked(context)
                enqueueEntryLocked(context, message)
            }
        } catch (error: Exception) {
            reportAppendFailure(error)
        }
    }

    // Diagnostic appends are observational: storage/settings failures must not
    // escape into service callbacks, foreground-state transitions, or protection.
    /**
     * Persist diagnostic switches synchronously so the UI only publishes a new
     * checked state after disk commit succeeds. On failure, restore the previous
     * in-memory value; otherwise a later read could observe an uncommitted toggle.
     */
    private fun setDiagnosticBoolean(
        context: Context,
        key: String,
        enabled: Boolean,
        defaultValue: Boolean,
    ): Boolean = synchronized(stateLock) {
        var preferences: android.content.SharedPreferences? = null
        var hadStoredValue = false
        var previousValue = defaultValue
        var previousValueRead = false
        try {
            val prefs = context.getSharedPreferences(DIAGNOSTIC_PREFS, Context.MODE_PRIVATE)
            preferences = prefs
            hadStoredValue = prefs.contains(key)
            previousValue = try {
                prefs.getBoolean(key, defaultValue)
            } catch (error: Exception) {
                // Let an explicit user toggle replace a wrong-typed/corrupt value.
                android.util.Log.w("SleepMateLog", "Previous diagnostic switch value is invalid; using its default", error)
                defaultValue
            }
            previousValueRead = true
            val committed = prefs.edit().putBoolean(key, enabled).commit()
            if (committed) {
                true
            } else {
                restoreDiagnosticBoolean(prefs, key, hadStoredValue, previousValue)
                false
            }
        } catch (error: Exception) {
            if (previousValueRead) {
                preferences?.let {
                    restoreDiagnosticBoolean(it, key, hadStoredValue, previousValue)
                }
            }
            reportAppendFailure(error)
            false
        }
    }

    private fun restoreDiagnosticBoolean(
        preferences: android.content.SharedPreferences,
        key: String,
        hadStoredValue: Boolean,
        previousValue: Boolean
    ) {
        try {
            val rollback = preferences.edit()
            if (hadStoredValue) rollback.putBoolean(key, previousValue) else rollback.remove(key)
            rollback.apply()
        } catch (_: Exception) {
            // Preserve the original preference-write failure; fatal Errors still propagate.
        }
    }

    private fun reportAppendFailure(error: Exception) {
        try {
            android.util.Log.e("SleepMateLog", "Unable to append diagnostic log entry", error)
        } catch (_: Exception) {
            // The diagnostic failure reporter must not become a second failure path.
        }
    }

    fun record(context: Context, message: String) = add(context, message)

    fun read(context: Context): List<String> {
        val snapshot = synchronized(stateLock) {
            // A previous storage failure leaves its operation queued; the UI poll may
            // safely restart the background worker without doing any disk write here.
            if (writeOperations.isNotEmpty()) scheduleWriterLocked(context)
            val prefs = try {
                context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            } catch (error: Exception) {
                android.util.Log.e("SleepMateLog", "Unable to open diagnostic log storage", error)
                null
            }
            val persisted = persistedEntriesCache ?: if (prefs == null) {
                null
            } else try {
                prefs.getString(KEY_ENTRIES, "").orEmpty()
                    .lines().filter { it.isNotBlank() }.toMutableList()
                    .also { persistedEntriesCache = it }
            } catch (error: Exception) {
                android.util.Log.e("SleepMateLog", "Unable to read verbose diagnostic logs", error)
                null
            }
            val critical = persistedCriticalEntriesCache ?: if (prefs == null) {
                null
            } else try {
                prefs.getString(KEY_CRITICAL_ENTRIES, "").orEmpty()
                    .lines().filter { it.isNotBlank() }.toMutableList()
                    .also { persistedCriticalEntriesCache = it }
            } catch (error: Exception) {
                android.util.Log.e("SleepMateLog", "Unable to read critical diagnostic logs", error)
                null
            }
            Triple(
                persisted?.toList().orEmpty(),
                critical?.toList().orEmpty(),
                pendingEntries.toList()
            )
        }

        // Timestamp formatting and display-list assembly do not hold the lock
        // needed by camera callbacks to enqueue their next diagnostic entry.
        val visiblePending = snapshot.third.map { entry ->
            val message = entry.translatedMessage ?: entry.message
            "${formatTimestamp(entry.timestampMs)}  $message"
        }
        // Both persisted classes and pending records share one global 300-entry window.
        return sortDiagnosticLogEntries(
            snapshot.first.map { it to false } +
                snapshot.second.map { it to true } +
                visiblePending.map { it to false }
        ).map { displayDiagnosticEntry(it.first) }
    }

    fun clear(context: Context) {
        synchronized(stateLock) {
            clearEpoch++
            pendingEntries.clear()
            persistedEntriesCache = mutableListOf()
            persistedCriticalEntriesCache = mutableListOf()
            // Discard queued writes from before this clear. An operation already
            // taken by the writer is rejected by its epoch check; this clear
            // remains the barrier before any subsequently enqueued entries.
            writeOperations.clear()
            writeOperations.addLast(WriteOperation(epoch = clearEpoch, clear = true))
            scheduleWriterLocked(context)
        }
    }
}
