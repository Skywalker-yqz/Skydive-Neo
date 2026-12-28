# Windows · Rust and Slint

Build on Windows x64 with an MSVC Rust toolchain, Windows SDK, C++ Build Tools, Python 3.12 and PowerShell. Install matching Windows speech and text-to-speech language packs. [Desktop setup](../../docs/DESKTOP.md) covers Rust installation, the tunnel and the first connection. Keep `Cargo.lock` under version control.

在 Windows x64 使用 MSVC Rust 工具链、Windows SDK、C++ 构建工具、Python 3.12 及 PowerShell 构建。按语言安装 Windows 语音识别和朗读包。[桌面指南](../../docs/DESKTOP.md)介绍 Rust 安装、隧道与首次连接。请保留 `Cargo.lock`。

From the code root, after installing the toolchain / 安装工具链后，在代码根目录执行

```powershell
$env:RUSTUP_TOOLCHAIN = "1.101.0-x86_64-pc-windows-msvc"
py -3.12 desktop/runtime.py --target windows-x64
$env:SKYDIVE_ORT_DLL = (Resolve-Path .\desktop\runtime\windows-x64\onnxruntime.dll).Path
$env:SKYDIVE_SERVER_URL = "http://127.0.0.1:18710"
.\desktop\windows\build.ps1 -Verify
```

The build produces `dist\SkydiveNeo.exe` and `dist\skydiveneo-cli.exe`. Keep the provider library beside `onnxruntime.dll` and launch from the same shell. `-Smoke` optionally opens the GUI briefly. Start in **Dry-Run**. Keep the Slint attribution in the preferences dialog. See [notices](../../LICENSES.md) before distributing binaries.

构建输出 `dist\SkydiveNeo.exe` 和 `dist\skydiveneo-cli.exe`。保持 providers 动态库与 `onnxruntime.dll` 同目录，并从同一终端启动。可选的 `-Smoke` 会短暂打开图形界面。首次使用请选择 **Dry-Run**。请保留偏好设置中的 Slint 署名，分发二进制前查看[许可说明](../../LICENSES.md)。

[Skydive-Neo](../../README.md) · [Related guide · 相关指南](../../docs/DESKTOP.md) · [License notices · 许可声明](../../LICENSES.md)
