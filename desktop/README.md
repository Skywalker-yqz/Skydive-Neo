# Skydive-Neo desktop · 桌面客户端

The [Swift macOS app](macos/README.md) and the [Rust Windows app](windows/README.md) connect to either backend. The GPU service runs on a Linux host. Set up a trusted loopback endpoint or SSH tunnel and verify its architecture with `/health`. The desktop controls screen capture, input and local speech processing.

[macOS 的 Swift 应用](macos/README.md)和 [Windows 的 Rust 应用](windows/README.md)均可连接两种后端。模型服务运行在 Linux GPU 主机。请配置可信的回环地址或 SSH 隧道，并用 `/health` 检查服务架构。桌面端负责屏幕采集、输入及本地语音处理。

1. Follow [Desktop setup](../docs/DESKTOP.md) from the code root. `runtime.py` installs the CPU libraries pinned in `runtime.json`. Use `--help` for cache options. Use `--check` to validate an existing installation.
2. Confirm the endpoint and select **Dry-Run** on a clean test desktop. This still sends task inputs to the selected server. For offline tests use the [checks](../docs/CHECKS.md).
3. Verify stop controls before enabling input. Press **Esc twice** to interrupt. Avoid granting access to sensitive applications.

1. 从代码仓库根目录按[桌面部署指南](../docs/DESKTOP.md)操作。`runtime.py` 根据 `runtime.json` 安装固定版本的 CPU 动态库。`--help` 说明缓存选项，`--check` 校验已安装的文件。
2. 核对地址，在干净的测试桌面选择 **Dry-Run**。该模式仍会向选定服务发送任务输入。离线测试见[核验指南](../docs/CHECKS.md)。
3. 允许键鼠控制前先验证停止方式。连续按两次 **Esc** 可中断任务，请避免让应用接触敏感窗口。

[Skydive-Neo](../README.md) · [Related guide · 相关指南](../docs/DESKTOP.md) · [License notices · 许可声明](../LICENSES.md)
