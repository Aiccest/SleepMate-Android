# 在手机上通过 GitHub Actions 构建 SleepMate APK

本说明对应当前仓库的 `.github/workflows/build.yml`。它构建签名的 ARM64 Release APK，不是旧版 V1.0 工程的 Debug APK。

## 前提条件

- 你有仓库的 Actions 运行权限。
- 仓库已配置签名 Secrets：
  - `SLEEPMATE_KEYSTORE_BASE64`
  - `SLEEPMATE_STORE_PASSWORD`
  - `SLEEPMATE_KEY_ALIAS`
  - `SLEEPMATE_KEY_PASSWORD`

如果缺少这些 Secrets，工作流会在签名密钥解码或签名构建阶段失败；不要把签名文件、密码或密钥提交到仓库。

## 手机上手动触发

1. 用手机浏览器登录 GitHub，打开 `Aiccest/SleepMate-Android` 仓库。
2. 进入 **Actions**。
3. 选择 **Build and publish SleepMate ARM64 APK** 工作流。
4. 点击 **Run workflow**，选择要验证的分支，再启动工作流。
5. 打开新产生的运行记录，等待 **Run unit tests**、**Run Android lint** 和 **Build signed arm64 release APK** 完成。
6. 工作流成功后，在运行记录的 **Artifacts** 区域下载 `SleepMate-arm64-release`，得到 `SleepMate-arm64-v8a.apk`。当前 Artifact 上传是构建作业的必需步骤；若上传失败，工作流会失败，不会把缺少 Artifact 的运行标记为成功。
7. 在 Android 手机上安装 APK。系统若提示，允许当前浏览器或文件管理器安装未知应用。

## 自动触发范围

当前工作流的 push 触发器监听以下分支：

- `main`
- `experiment/four-path-exposure-enhancement`
- `fix/build617-restore-mlkit-r8-rules`
- `experiment/build645-locked-roll-recovery`
- `experiment/build1115-singleflight-early-stop`
- `repair/build1216-resource-lifecycle`
- `fix/1517-protection-posture-handoff`
- `audit/restart-from-1610`

向 `main` 或其他未列出的分支 push，不会自动触发此工作流；可在工作流允许的情况下通过 **Run workflow** 手动选择分支。

## 发布行为与限制

- 只有工作流中明确配置了发布条件的分支会创建 GitHub Pre-release；手动运行其他分支只构建并上传 Actions Artifact，不会自动发布 Release。
- Actions Artifact 有效期为 30 天；下载后请自行妥善保存。
- 这是开发验证包，不代表已完成目标设备真机验证，也不等同于正式稳定版。
- 当前 CI 使用 JDK 17、Android SDK Platform 37.0、Build Tools 36.0.0、AGP 9.1.1、Kotlin Compose 插件 2.2.10 和 Gradle 9.3.1。
