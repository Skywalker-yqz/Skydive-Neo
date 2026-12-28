# Legacy Python client and HUD · 原版 Python 客户端及悬浮窗

This optional Skydive-4T client runs on a Mac. For the shared native desktop application use the [Swift client](../../desktop/macos/README.md). This directory preserves the Python observation, audio and Quartz control loop, the Swift HUD and a local browser test page. The [Open Skydive subset](../open-skydive/README.md) is included.

这是保留的 Skydive-4T Mac 客户端。两架构共用的原生应用见 [Swift 客户端](../../desktop/macos/README.md)。此处包括 Python 观察、语音及 Quartz 执行循环、Swift 悬浮窗和本地浏览器测试页面。代码包含 [Open Skydive 子集](../open-skydive/README.md)。

Use a separate CPython 3.12 virtual environment with the [legacy Mac lock](../../env/README.md). Set up the Internal server on an authorized host and forward its port. The example assumes a local port of 18086. Grant screen and microphone access only on a test desktop. **Pass `--dry-run` explicitly. This Python client allows real actions by default.** Even a preview sends task inputs to the service.

请使用独立的 CPython 3.12 虚拟环境及[旧版 Mac 依赖锁](../../env/README.md)。在已获授权的主机运行 Internal 后端并转发端口。下例假设本地端口为 18086。仅在测试桌面上授予屏幕和麦克风权限。**请明确传入 `--dry-run`，此 Python 客户端默认允许实际执行。** 预览仍会发送任务输入。

```bash
# From Code, in an empty virtual environment
export SKYDIVE_MODEL="$(cd ../Model && pwd -P)"
python env/install.py "macos-$(uname -m)"
python env/check.py "macos-$(uname -m)"
python verify.py --arch desktop
bash internal/mac_client/build_skydive_hud.sh
python internal/mac_client/mac_skydive_4t_voice_agent.py --model-dir "$SKYDIVE_MODEL" \
  --server-url http://127.0.0.1:18086 --mic --start-paused --dry-run
```

`--model-dir` takes a model root. Alternatively, use `--mac-assets "$SKYDIVE_MODEL/desktop"` to select the folder with `silero_vad.onnx` and `asr/` directly. `vad_frontend.py` runs local VAD and optional captions. Start the HUD using the client so a reconnect inherits the interpreter, preview mode, endpoint and asset paths. Quit both before changing execution mode. A HUD opened separately can have different settings.

`--model-dir` 指向模型根目录。也可以改用 `--mac-assets "$SKYDIVE_MODEL/desktop"`，直接指定含 `silero_vad.onnx` 和 `asr/` 的文件夹。`vad_frontend.py` 执行本地语音检测及可选字幕。请通过 Python 客户端打开悬浮窗，让重连继承解释器、预览模式、服务与资源位置。切换执行模式前先退出两者，单独打开的悬浮窗可能采用不同设置。

[Skydive-Neo](../../README.md) · [Related guide · 相关指南](../../docs/DESKTOP.md) · [License notices · 许可声明](../../LICENSES.md)
