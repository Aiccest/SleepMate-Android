# SleepMate 无摄像头版（方案 A）

基于 GitHub Actions **构建 2506**（`700270e0e62c`，`change/system-media-key-dispatch`）。

## 流程

1. 选中应用在前台 + 设定检测间隔 + 约 8 秒静止（与原逻辑相同）。
2. **不再打开摄像头**；弹出系统悬浮层：倒计时 +「我醒着」。
3. 用户在倒计时内点击 → 视为清醒，按间隔安排下次检查。
4. 倒计时结束未点击 → 走现有 `enterSleepCandidate` / 锁屏。
5. 无悬浮窗权限 → 本轮记为不可用并重试，不直接锁屏（避免误锁）。

## 默认参数

- 倒计时：`AWAKE_CHECK_COUNTDOWN_SECONDS = 20`

## 权限

- 需要：`SYSTEM_ALERT_WINDOW`、设备管理员、使用情况访问（若仍用选中应用逻辑）。
- 不需要：`CAMERA`、`FOREGROUND_SERVICE_CAMERA`。
- 前台服务类型：`specialUse`。

## 说明

相机 / ML Kit 代码仍留在仓库中（实验页等），但正式保护路径已改为覆盖层确认。后续可再删除相机依赖以减小 APK。
