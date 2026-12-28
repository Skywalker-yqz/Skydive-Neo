# Desktop setup · 桌面端部署

The Swift macOS client and Rust Windows client use the same duplex service on a Linux GPU host. They accept both Skydive-Neo-OSS and Skydive-Neo-Internal. Only the OSS service has all its inference weights in the public release. The desktop does not need a local copy of the server weights. Run all desktop commands from the `Code` repository root. Paths can be changed.

macOS 的 Swift 客户端和 Windows 的 Rust 客户端共用 Linux GPU 后端，均支持两个架构。公开权重能完整搭建 OSS 服务。桌面电脑无需下载服务端的大权重。以下桌面命令均从 `Code` 仓库根目录执行，路径可以调整。

| Location / 位置 | Required files / 需要的文件 |
| --- | --- |
| GPU host / GPU 主机 | `Code`, `Model/oss` for OSS or `Model/internal` and a separately authorized acoustic bundle for Internal / 代码及所选架构的模型文件，Internal 还需独立授权的声学组件 |
| Mac | `Code` and `Model/desktop`. Copy the whole desktop folder including `manifest.json`. / 代码及完整的桌面模型子目录，包含清单 |
| Windows x64 | `Code` with the bundled VAD. Local speech uses Windows components. / 代码自带 VAD，本地语音使用 Windows 组件 |

## Connect securely · 连接方式

1. Prepare the [Linux environment](ENVIRONMENT.md), check the [model layout](BRIDGE.md), then start the service on the **server**. The example uses OSS. The health endpoint only responds once initialization has completed.

   配好 [Linux 环境](ENVIRONMENT.md)，核对[模型目录](BRIDGE.md)，在**服务端**启动后端。以下为 OSS 示例，初始化完成后健康检查才可用。

```bash
export SKYDIVE_MODEL="$(cd ../Model && pwd -P)"
python serve.py --arch oss --check
python serve.py --arch oss --precompile-only
python serve.py --arch oss --host 127.0.0.1 --port 18710 --tp 2 --quant hybrid
```

2. The API carries screen images, speech, prompts and control commands over plain HTTP. Keep it on loopback. Give one user a dedicated backend, with an SSH tunnel to that machine. In a separate **desktop** terminal, replace `gpu-host` with your own SSH alias or `user@host`. Check the host identity and leave the terminal running. Choose the line for the active service. Both tunnels can run together when they point at separate running services.

   API 用明文 HTTP 传输画面、语音、提示与控制指令。仅绑定回环地址，每位用户独占一个后端。在**桌面端**另开终端，将 `gpu-host` 替换为自己的 SSH 别名或 `user@host`，核对主机身份，并保持终端打开。按后端选择相应命令。两个独立服务也可分别建立隧道。

```bash
# OSS
ssh -N -T -a -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:18710:127.0.0.1:18710 gpu-host
# Internal, only after the authorized server is running
ssh -N -T -a -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:18086:127.0.0.1:18086 gpu-host
```

3. Check `http://127.0.0.1:18710/health` or `http://127.0.0.1:18086/health`. Expect `ready=true` and the correct `architecture`. Set the desktop URL to the **base URL without `/health`**. Use `SKYDIVE_SERVER_URL` or the app's settings. If a port is busy, change the first port in `-L` and the local client URL together. The remote port remains the server's port.

   查询对应端口的 `/health`，确认 `ready=true` 和 `architecture`。客户端通过 `SKYDIVE_SERVER_URL` 或设置页填写**不带 `/health` 的根地址**。端口冲突时同步修改隧道第一个端口和客户端端口。隧道最后的端口仍是服务端实际端口。

## macOS · Swift and C++20

**Prerequisites.** Use macOS 14+ on Apple Silicon or Intel and a native Swift 6 toolchain with the macOS SDK, Swift Testing, C++20, `codesign` and `xcrun`. Xcode 16 or a newer compatible version is a starting point. Select the intended Xcode toolchain and complete its first-run setup. Install Python 3.12 for the resource installer. The app itself uses native libraries. Keep `Code` and `Model` side by side or set `SKYDIVE_MODEL` to the parent of `desktop`.

**准备。** 使用 macOS 14 以上系统、对应架构的 Swift 6 工具链、macOS SDK、Swift Testing、C++20、`codesign` 和 `xcrun`。可从 Xcode 16 或兼容的更新版本开始，选定工具链并完成首次设置。资源安装脚本使用 Python 3.12。应用运行依赖原生库。代码与模型可放在同级目录，也可将 `SKYDIVE_MODEL` 指向 `desktop` 的上一级。

```bash
uname -m
xcode-select -p
xcrun swift --version
xcrun clang++ --version
python3 --version
export SKYDIVE_MODEL="$(cd ../Model && pwd -P)"
python3 verify.py --model-dir "$SKYDIVE_MODEL" --arch desktop
python3 desktop/runtime.py --target "macos-$(uname -m)"
bash desktop/macos/scripts/bundle.sh --model-dir "$SKYDIVE_MODEL" --check
```

`--check` verifies the libraries and checks for required app resources without compiling or launching. The installer extracts `libonnxruntime.dylib` and `libsherpa-onnx-c-api.dylib` from the pinned `sherpa-onnx-core` 2.0.4 wheel. Use the native platform consistently across Python, Swift and the libraries. An Intel terminal running under translation can select the wrong package on Apple Silicon.

`--check` 校验动态库并检查应用资源，不会编译或启动。安装器从指定的 `sherpa-onnx-core` 2.0.4 提取两个动态库。Python、Swift 和动态库应选用一致的原生架构，Apple Silicon 请避免用转译终端误选 Intel 包。

```bash
bash desktop/macos/scripts/bundle.sh --model-dir "$SKYDIVE_MODEL" --test
desktop/macos/build/skydiveneo-cli test-vad
desktop/macos/build/skydiveneo-cli health http://127.0.0.1:18710
open desktop/macos/build/SkydiveNeo.app
```

The build runs tests, bundles the app, signs local artifacts and verifies their signatures. `--sign` accepts a local signing identity. The default is ad hoc signing for local use. Keep the CLI next to the app. It uses the app's bundled libraries and assets. `test-vad` checks for Silero and the bilingual streaming Zipformer. The Mac path retains short single-character speech commands and relative pointer movement for 3D views. Local captions are auxiliary. The audio signal sent to the model is PCM.

构建命令运行测试、生成应用并完成本地签名和检查。默认使用本机临时签名，可通过 `--sign` 指定本地签名身份。请将 CLI 与应用放在一起，CLI 使用应用内的库和资源。`test-vad` 检查 Silero 与中英流式 Zipformer。Mac 保留短单字指令与 3D 场景相对指针移动。字幕用于本地辅助，发送给模型的是 PCM 语音。

- On first launch the menu-bar app requests Screen Recording and Accessibility and starts a local screen capture probe. Grant only the permissions needed on a test desktop. Enable Microphone when you intend to use voice. A global shortcut or physical-input monitor can also require Input Monitoring. If macOS asks for a restart after a permission change, quit and reopen the app. Re-signing or moving it may require granting access again.

  首次打开菜单栏应用会请求屏幕录制及辅助功能权限，并尝试本地截屏。请在测试桌面按需授权。语音功能需麦克风，全局快捷键或物理输入监听可能还需输入监控。权限变更后如系统提示，请退出并重新打开应用。重新签名或移动应用后可能需要再次授权。

- Select the Skydive-Neo duplex harness. The quick selector uses OSS on `18710` and Internal on `18086`. For a custom forwarded port, edit the URL in settings. `open` need not pass shell variables through Launch Services. To pass an explicit URL in the process environment, quit the existing app first and run the executable directly.

  选择 Skydive-Neo 双工连接。快捷选择默认将 OSS 映射至 `18710`、Internal 映射至 `18086`。自定义转发端口请在设置中修改。`open` 启动时不一定继承终端环境变量。如需显式传值，请先退出当前应用，再直接执行下面的命令。

```bash
SKYDIVE_SERVER_URL=http://127.0.0.1:18710 desktop/macos/build/SkydiveNeo.app/Contents/MacOS/SkydiveNeo
```

- **Option–Command–K** toggles the floating composer. **Option–Space** is push-to-talk. The microphone starts disabled. Check the detected display size and choose the microphone in settings. If you see a blank or fallback frame, recheck Screen Recording access for the actual executable.

  **⌥⌘K** 切换悬浮输入框，**⌥ 空格**按住说话。麦克风启动时关闭。请在设置中核对识别的显示尺寸并选择麦克风。遇到空白或兜底画面时，核查当前应用的屏幕录制权限。

## Windows x64 · Rust and Slint

Install [Rust via rustup](https://rustup.rs/), Visual Studio Build Tools with Desktop development with C++ and a current Windows SDK, Python 3.12, PowerShell, and OpenSSH Client if you use a tunnel. Use the 64-bit MSVC toolchain. The cross-target checks used Rust 1.101.0. `Cargo.lock` pins the crates including Slint 1.19.1. The client uses local Windows speech components. Install the speech recognition and text-to-speech voices for your chosen language. Allow desktop apps to use the microphone when needed.

安装 [Rust 与 rustup](https://rustup.rs/)、含 C++ 桌面开发及 Windows SDK 的 Visual Studio Build Tools、Python 3.12、PowerShell，并按需安装 OpenSSH 客户端。选择 64 位 MSVC 工具链。交叉目标检查使用 Rust 1.101.0，`Cargo.lock` 固定 Slint 1.19.1 等依赖。按目标语言安装 Windows 本地语音识别与朗读语音包。按需允许桌面程序访问麦克风。

```powershell
rustup toolchain install 1.101.0-x86_64-pc-windows-msvc --component rustfmt --component clippy
$env:RUSTUP_TOOLCHAIN = "1.101.0-x86_64-pc-windows-msvc"
rustc --version
py -3.12 desktop/runtime.py --target windows-x64
$env:SKYDIVE_ORT_DLL = (Resolve-Path .\desktop\runtime\windows-x64\onnxruntime.dll).Path
$env:SKYDIVE_SERVER_URL = "http://127.0.0.1:18710"
.\desktop\windows\build.ps1 -Verify
.\desktop\windows\dist\skydiveneo-cli.exe capture-check
.\desktop\windows\dist\skydiveneo-cli.exe audio-check "Hello"
.\desktop\windows\dist\skydiveneo-cli.exe health
.\desktop\windows\dist\SkydiveNeo.exe
```

- `-Verify` checks formatting, runs Clippy and tests, and builds release binaries. `-Smoke` optionally opens a short-lived GUI check. Keep the default Cargo output layout for this script. If local policy prevents running scripts, use your approved PowerShell signing procedure or run `cargo build --locked --release --bins` in `desktop/windows` and use the executables in `target/release`.

  `-Verify` 检查格式，运行 Clippy、测试并构建发布版。`-Smoke` 可选，会短暂启动 GUI 进行检查。脚本使用 Cargo 默认的输出布局。若系统限制脚本运行，请按本机策略签名，或在 `desktop/windows` 内运行 `cargo build --locked --release --bins`，使用 `target/release` 中的程序。

- `capture-check` captures a frame locally and reports dimensions. `audio-check` uses local speech synthesis and VAD. `health` contacts the selected server. The optional `desktop-test` sends the real screen and synthetic speech to the backend. Run it only on a screen you can share. The CLI can create the tunnel with `skydiveneo-cli.exe tunnel gpu-host 18710 18710`. Its two numeric parameters are **remote port, then local port**.

  `capture-check` 在本地截帧并报告尺寸。`audio-check` 用本地语音合成和 VAD 检查。`health` 连接所选服务。可选的 `desktop-test` 会将真实桌面和合成语音发给后端，仅在可分享的桌面运行。CLI 可以用 `skydiveneo-cli.exe tunnel gpu-host 18710 18710` 建立隧道，数字顺序为**先远端、后本地**。

- The Rust build embeds the Silero model from `Code/desktop/Resources/models`. Use the absolute path to the verified CPU ONNX Runtime 1.32.0 DLL. Keep the providers DLL alongside it. These shell variables apply to programs launched from that terminal. If launching another way, set the variables for that process. Without the override, the client attempts the Windows System32 copy. User preferences live in `%LOCALAPPDATA%\SkydiveNeo\desktop-profile.json`.

  Rust 构建时嵌入代码仓库中的 Silero。请用已校验的 CPU 版 ONNX Runtime 1.32.0 DLL 绝对路径，将 providers DLL 放在同一目录。上述环境变量只影响该终端启动的进程。其他启动方式需为相应进程设置变量。未指定时客户端尝试 Windows System32 版本。偏好设置保存在 `%LOCALAPPDATA%\SkydiveNeo\desktop-profile.json`。

## First run and privacy · 首次试用与隐私

1. Use a blank test desktop and check the active connection and execution mode, especially after importing settings. Choose **Dry-Run** for the first real request. This prevents simulated input injection while the backend still receives task content. Use the local mock or the offline checks for a disconnected trial.

   请在空白测试桌面上确认连接和执行模式，导入配置后尤其要检查。第一次真实请求选择 **Dry-Run**。该模式不会注入键鼠操作，任务所需的画面或语音仍会发送至后端。完全离线时可使用本地模拟或预检。

2. Ask for a description of a harmless screen. Check the response before trying **Guide** or **Drive**. Drive can issue supported actions directly. Stay present and press **Esc twice** to stop an active task. Use the app's stop or quit controls if the shortcut is unavailable. Close the tunnel when finished.

   先让模型描述无敏感内容的画面，确认回复后再试 **Guide** 或 **Drive**。Drive 可直接执行支持的动作。请全程看管，连续按两次 **Esc** 中止当前任务。若快捷键不可用，请使用停止或退出控件。结束后关闭隧道。

3. The Mac task list is held in memory. The Windows client writes optional local diagnostic events only when `SKYDIVE_TRACE_DIR` is set. Leave it unset for normal use. Treat any server console output, benchmark reports, local profiles and diagnostic files as private.

   Mac 任务列表只保留在内存中。Windows 仅在设置 `SKYDIVE_TRACE_DIR` 时记录可选的本地诊断事件。日常使用请保持未设置。服务端控制台输出、评测报告、本地配置及诊断文件均按私密材料处理。

## Preparing desktop libraries offline · 离线准备桌面库

Use `python3 desktop/runtime.py --target macos-arm64 --cache /path/to/wheels --out /path/to/libs` on a connected machine. Replace the target with `macos-x86_64` or `windows-x64` as needed. Move the cached wheel to the destination. Repeat with the matching `--cache` and `--offline`, omitting `--out` to install under `Code/desktop/runtime/<target>`. `--check` verifies already extracted libraries. For Rust, prepare the target's registry cache with `cargo fetch --locked --target x86_64-pc-windows-msvc` from `desktop/windows` and set `$env:CARGO_NET_OFFLINE = "true"` once the toolchain and crates are present.

在联网机器上使用前述 `--target`、`--cache`、`--out` 命令准备指定平台的 wheel。将缓存复制到目标电脑，通过 `--cache` 和 `--offline` 提取，省略 `--out` 即使用 `Code/desktop/runtime/<target>` 默认目录。`--check` 校验已提取的库。Rust 还需预备工具链，并在 `desktop/windows` 下通过上面的 `cargo fetch` 命令缓存依赖，再开启 Cargo 离线模式。
