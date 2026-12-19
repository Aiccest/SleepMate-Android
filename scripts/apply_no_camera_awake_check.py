#!/usr/bin/env python3
"""Apply no-camera plan A transforms to ProtectionService.kt."""
from pathlib import Path
import re
import sys

TARGET = Path("app/src/main/java/com/sleepmate/app/ProtectionService.kt")

def main() -> int:
    text = TARGET.read_text(encoding="utf-8")
    if (
        "AWAKE_CHECK_COUNTDOWN_SECONDS = 20" in text
        and "AwakeCheckOverlayController" in text
        and "starting no-camera awake-check overlay" in text
    ):
        Path("/tmp/no_camera_already_applied").write_text("1", encoding="utf-8")
        print("Already applied; nothing to do.")
        return 0

    old_start = '''    private fun startCameraCheck() {
        if (cameraJob?.isActive == true || !screenInteractive || !targetAppForeground || triggered.get()) return
        if (isKeyguardLockedSafely()) {
            markForegroundStateUnknown(
                reason = "设备在相机窗口启动前进入锁屏状态",
                resetRecoveryThrottle = true,
                notificationMessage = "等待解锁后恢复前台监测"
            )
            return
        }
        cameraJob = scope.launch {
            if (isKeyguardLockedSafely()) {
                markForegroundStateUnknown(
                    reason = "设备在相机窗口启动前进入锁屏状态",
                    resetRecoveryThrottle = true,
                    notificationMessage = "等待解锁后恢复前台监测"
                )
                return@launch
            }
            updateNotification("正在进行最多10秒双眼睁开确认")
            SleepMateLog.record(this@ProtectionService, "camera round started; maximumAnalysisMs=$CAMERA_WINDOW_MS")
            var roundResult: CameraWindowResult? = null
            var failureReason: String? = null
            try {
                roundResult = runCameraWindow()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                failureReason = e.javaClass.simpleName + ": " + (e.message ?: "no message")
                SleepMateLog.record(
                    this@ProtectionService,
                    "camera round technical failure: $failureReason"
                )
            } finally {
                if (!triggered.get()) unregisterMotionSensor("摄像头检测结束", "根据检测结果安排下一轮")
            }

            if (!isActive || !screenInteractive || !foregroundStateKnown ||
                !targetAppForeground || triggered.get()
            ) {
                return@launch
            }

            val retryIntervalMs = DetectionIntervalPreferences.getIntervalMs(this@ProtectionService)
            val result = roundResult
            when {
                result == null -> {
                    SleepMateLog.record(
                        this@ProtectionService,
                        "camera round invalid; no result; reason=" + (failureReason ?: "unknown")
                    )
                    updateNotification("本轮摄像头检测无效；按设定间隔重新检测")
                    scheduleDetection(retryIntervalMs)
                }

                !result.analysisWindowValid -> {
                    SleepMateLog.record(
                        this@ProtectionService,
                        "camera window technically invalid; no sleep candidate; reason=" +
                            (failureReason ?: "insufficient_valid_analysis")
                    )
                    updateNotification("本轮检测数据不足；按设定间隔重新检测")
                    scheduleDetection(retryIntervalMs)
                }

                result.awakeConfirmed -> {
                    val minutes = DetectionIntervalPreferences.getMinutes(this@ProtectionService)
                    SleepMateLog.record(
                        this@ProtectionService,
                        "awake confirmed; next normal recheck in " + minutes + " minutes"
                    )
                    updateNotification("已连续确认双眼同时睁开；约" + minutes + "分钟后复查")
                    scheduleDetection(retryIntervalMs)
                }

                else -> {
                    enterSleepCandidate(
                        if (result.sleepCandidate) "reliable_bilateral_closed_eye_evidence"
                        else "camera_window_ended_without_awake_confirmation"
                    )
                }
            }
        }
    }
'''

    new_start = '''    private fun startCameraCheck() {
        // No-camera variant (plan A): stillness still gates the check, but the
        // camera window is replaced by an overlay countdown + "I'm awake".
        if (cameraJob?.isActive == true || !screenInteractive || !targetAppForeground || triggered.get()) return
        if (isKeyguardLockedSafely()) {
            markForegroundStateUnknown(
                reason = "设备在清醒确认启动前进入锁屏状态",
                resetRecoveryThrottle = true,
                notificationMessage = "等待解锁后恢复前台监测"
            )
            return
        }
        cameraJob = scope.launch {
            if (isKeyguardLockedSafely()) {
                markForegroundStateUnknown(
                    reason = "设备在清醒确认启动前进入锁屏状态",
                    resetRecoveryThrottle = true,
                    notificationMessage = "等待解锁后恢复前台监测"
                )
                return@launch
            }
            val countdownSeconds = AWAKE_CHECK_COUNTDOWN_SECONDS
            updateNotification("正在进行最多${countdownSeconds}秒清醒确认（无摄像头）")
            SleepMateLog.record(
                this@ProtectionService,
                "awake-check overlay started; countdownSeconds=$countdownSeconds"
            )
            var outcome = AwakeCheckOutcome.CANCELLED
            try {
                outcome = AwakeCheckOverlayController(this@ProtectionService)
                    .awaitConfirmation(countdownSeconds)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                SleepMateLog.record(
                    this@ProtectionService,
                    "awake-check overlay failure: ${e.javaClass.simpleName}: ${e.message ?: "no message"}"
                )
                outcome = AwakeCheckOutcome.UNAVAILABLE
            } finally {
                if (!triggered.get()) unregisterMotionSensor("清醒确认结束", "根据确认结果安排下一轮")
            }

            if (!isActive || !screenInteractive || !foregroundStateKnown ||
                !targetAppForeground || triggered.get()
            ) {
                return@launch
            }

            val retryIntervalMs = DetectionIntervalPreferences.getIntervalMs(this@ProtectionService)
            when (outcome) {
                AwakeCheckOutcome.CONFIRMED_AWAKE -> {
                    val minutes = DetectionIntervalPreferences.getMinutes(this@ProtectionService)
                    SleepMateLog.record(
                        this@ProtectionService,
                        "awake confirmed via overlay tap; next normal recheck in $minutes minutes"
                    )
                    updateNotification("已确认仍醒着；约${minutes}分钟后复查")
                    scheduleDetection(retryIntervalMs)
                }
                AwakeCheckOutcome.TIMED_OUT -> {
                    enterSleepCandidate("awake_check_overlay_timed_out")
                }
                AwakeCheckOutcome.UNAVAILABLE -> {
                    SleepMateLog.record(
                        this@ProtectionService,
                        "awake-check overlay unavailable; require SYSTEM_ALERT_WINDOW; reschedule"
                    )
                    updateNotification("需要悬浮窗权限才能清醒确认；按设定间隔重试")
                    scheduleDetection(retryIntervalMs)
                }
                AwakeCheckOutcome.CANCELLED -> {
                    SleepMateLog.record(this@ProtectionService, "awake-check overlay cancelled")
                    scheduleDetection(retryIntervalMs)
                }
            }
        }
    }
'''

    if old_start not in text:
        print("ERROR: original startCameraCheck block not found", file=sys.stderr)
        # Help diagnose drift
        idx = text.find("private fun startCameraCheck")
        print("startCameraCheck index", idx, file=sys.stderr)
        if idx >= 0:
            print(text[idx:idx + 500], file=sys.stderr)
        return 2

    out = text.replace(old_start, new_start, 1)
    out = out.replace(
        'SleepMateLog.record(this@ProtectionService, "phone still for ${stillFor}ms; starting camera window")',
        'SleepMateLog.record(this@ProtectionService, "phone still for ${stillFor}ms; starting no-camera awake-check overlay")',
        1,
    )
    if "private const val AWAKE_CHECK_COUNTDOWN_SECONDS" not in out:
        out = out.replace(
            "        private const val CAMERA_WINDOW_MS = 10_000L\n",
            "        private const val CAMERA_WINDOW_MS = 10_000L\n"
            "        /** No-camera plan A: overlay reaction window (seconds). */\n"
            "        private const val AWAKE_CHECK_COUNTDOWN_SECONDS = 20\n",
            1,
        )

    # Validations
    if out.count("private fun startCameraCheck()") != 1:
        print("ERROR: unexpected startCameraCheck count", file=sys.stderr)
        return 3
    if "AwakeCheckOverlayController" not in out:
        print("ERROR: overlay marker missing", file=sys.stderr)
        return 4
    if "AWAKE_CHECK_COUNTDOWN_SECONDS = 20" not in out:
        print("ERROR: countdown constant missing", file=sys.stderr)
        return 5
    m = re.search(
        r"private fun startCameraCheck\(\) \{.*?\n    (@androidx|private |internal )",
        out,
        re.S,
    )
    body = m.group(0) if m else ""
    if "runCameraWindow" in body:
        print("ERROR: startCameraCheck still references runCameraWindow", file=sys.stderr)
        return 6

    TARGET.write_text(out, encoding="utf-8")
    print("Applied no-camera transforms to", TARGET)
    print("chars", len(out), "lines", out.count(chr(10)) + 1)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
