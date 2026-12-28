<h1 align="center"><img src="docs/assets/skydive-neo/header.svg" alt="Skydive-Neo" width="420" /></h1>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

<h3 align="center">An Open-Source Native Full-Duplex Voice Computer-Use Agent</h3>

<p align="center">
  <a href="#duplex"><img src="https://img.shields.io/badge/%F0%9F%8E%99%EF%B8%8F%20Full%20Duplex-7050ad?style=for-the-badge" alt="🎙️ Full Duplex" /></a>
  <a href="#desktop"><img src="https://img.shields.io/badge/%F0%9F%96%A5%EF%B8%8F%20Computer%20Use-367ab5?style=for-the-badge" alt="🖥️ Computer Use" /></a>
  <a href="#inference"><img src="https://img.shields.io/badge/%E2%9A%A1%20MTP%20Inference-548c38?style=for-the-badge" alt="⚡ MTP Inference" /></a>
  <a href="#demo"><img src="https://img.shields.io/badge/%F0%9F%8E%A7%20Voice%20Steering-cb8625?style=for-the-badge" alt="🎧 Voice Steering" /></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.36607"><img src="https://img.shields.io/badge/%F0%9F%93%98%20Paper-b53f4c?style=flat-square" alt="📘 Paper" height="23" /></a>
  <a href="https://arxiv.org/pdf/2612.36607"><img src="https://img.shields.io/badge/%F0%9F%93%84%20PDF-b53f4c?style=flat-square" alt="📄 PDF" height="23" /></a>
  <a href="https://huggingface.co/Skywalker0410/Skydive-Neo"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Model-cb8625?style=flat-square" alt="🤗 HF Model" height="23" /></a>
  <a href="https://www.modelscope.ai/models/Skywalker0410/Skydive-Neo"><img src="docs/assets/skydive-neo/modelscope.svg" alt="ModelScope" height="23" /></a>
  <a href="https://skywalker-yqz.github.io/Skydive-Neo/"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Project%20Page-367ab5?style=flat-square" alt="🌐 Project Page" height="23" /></a>
  <a href="https://github.com/Skywalker-yqz/Skydive-Neo"><img src="https://img.shields.io/badge/%F0%9F%92%BB%20GitHub-30363d?style=flat-square" alt="💻 GitHub" height="23" /></a>
  <a href="https://huggingface.co/Skywalker0410/Skydive-Neo-evallog"><img src="https://img.shields.io/badge/%F0%9F%93%8A%20Eval%20Logs-7050ad?style=flat-square" alt="📊 Eval Logs" height="23" /></a>
</p>

<p align="center">
  <a href="#windows"><img src="https://img.shields.io/badge/Windows-367ab5?style=flat-square" alt="Windows" /></a>
  <a href="#macos"><img src="https://img.shields.io/badge/macOS-30363d?style=flat-square" alt="macOS" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/PyTorch-548c38?style=flat-square" alt="PyTorch" /></a>
  <a href="#inference"><img src="https://img.shields.io/badge/CUDA%2012.8-367ab5?style=flat-square" alt="CUDA 12.8" /></a>
  <a href="#architectures"><img src="https://img.shields.io/badge/TP%202%20%C2%B7%204%20%C2%B7%208-7050ad?style=flat-square" alt="TP 2 · 4 · 8" /></a>
  <a href="#highlights"><img src="https://img.shields.io/badge/Open--source%20alternative%20to-OpenAI%20Skydive-16756d?style=flat-square&amp;labelColor=444c56" alt="Open-source alternative to OpenAI Skydive" /></a>
</p>

<p align="center"><a href="#demo">视频演示</a> · <a href="#architectures">架构对比</a> · <a href="#quick-start">快速开始</a> · <a href="#windows">Windows</a> · <a href="#macos">macOS</a> · <a href="#training">训练</a> · <a href="#evaluation">评测</a> · <a href="#citation">引用</a></p>

<p align="center"><img src="docs/assets/skydive-neo/teaser.png" alt="Skydive-Neo 语音桌面控制、因果序列与异步推理" width="100%" /></p>

<a id="news"></a>

## 📰 最新动态

- **2026-12-29** · [代码在 GitHub 开源](https://github.com/Skywalker-yqz/Skydive-Neo)，包含 [Windows](#windows) 和 [macOS](#macos) 客户端。
- **2026-12-29** · 模型权重发布至 [Hugging Face](https://huggingface.co/Skywalker0410/Skydive-Neo) 和 [ModelScope](https://www.modelscope.ai/models/Skywalker0410/Skydive-Neo)。
- **2026-12-29** · [评测日志](https://huggingface.co/Skywalker0410/Skydive-Neo-evallog)发布至 Hugging Face。
- **2026-12-29** · [项目主页](https://skywalker-yqz.github.io/Skydive-Neo/)和[演示视频](#demo)上线。
- **2026-12-22** · [论文提交至 arXiv](https://arxiv.org/abs/2612.36607)。

<a id="contents"></a>

## 🧭 目录

- [研究亮点](#highlights) · [演示视频](#demo) · [OSS 与 Internal](#architectures)
- [快速开始](#quick-start) · [下载权重](#download) · [推理部署](#inference) · [全双工运行机制](#duplex)
- [桌面客户端](#desktop) · [Windows](#windows) · [macOS](#macos) · [首次使用](#first-session)
- [训练](#training) · [评测](#evaluation) · [论文结果](#results)
- [开发指南](#guides) · [引用](#citation) · [许可](#license)

<a id="highlights"></a>

## ✨ 研究亮点

Skydive-Neo 是 **OpenAI Skydive 的开源替代方案**，支持原生全双工语音桌面操作。智能体执行任务时，用户可以随时插话、纠正指令或改变目标。Windows 和 macOS 用户都可以从[完整公开的 OSS 方案](#quick-start)开始。

- **在冻结的 VLM 上桥接语音。** 论文以同一 VLM 读取转写文本时的输出为教师信号，在不引入外部交叉熵损失（zero-CE）的情况下，通过自蒸馏对齐因果音频适配器和仅作用于音频位置的 `CrossLink` 端口。
- **单一因果序列上的全双工运行。** 音频槽位、高分辨率截图和工具动作交错排列，按安全等级调度语音与动作，并折叠较早的截图，让语音与屏幕推理共用一条时间轴。
- **组件的正交组合。** 论文在同一个冻结的 VLM 上验证了 `CrossLink` 音频桥接、可控微推理和多词元预测（MTP）加速可以正交组合。
- **实时全双工评测。** [Skydive-12 和 Skydive-Real-20](#evaluation) 用于评测桌面智能体执行任务时响应用户语音引导的能力。

<p align="center"><img src="docs/assets/skydive-neo/overview.png" alt="语音桥接、全双工运行机制与推理结果" width="100%" /></p>

<a id="demo"></a>

## 🎬 演示视频

<table>
  <thead>
    <tr>
      <th width="50%" align="center"><a href="https://skywalker-yqz.github.io/Skydive-Neo/assets/video/film.mp4">▶ 完整版 · 8:25</a></th>
      <th width="50%" align="center"><a href="https://skywalker-yqz.github.io/Skydive-Neo/assets/video/workflows.mp4">▶ 11 个案例 · 6:14</a></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%" align="center"><a href="https://skywalker-yqz.github.io/Skydive-Neo/assets/video/film.mp4"><img src="docs/assets/skydive-neo/full-cover.jpg" alt="观看 Skydive-Neo 完整视频" width="100%" /></a></td>
      <td width="50%" align="center"><a href="https://skywalker-yqz.github.io/Skydive-Neo/assets/video/workflows.mp4"><img src="docs/assets/skydive-neo/cases-cover.jpg" alt="观看 Skydive-4T 桌面操作合集" width="100%" /></a></td>
    </tr>
  </tbody>
</table>

完整版包含方法、实验结果和实机演示。右侧合集直接展示 **Skydive-4T（Internal）** 在 macOS 上的 11 个操作案例，包括在地图中查找咖啡店、编辑代码和控制 MuJoCo 查看器。

<a id="architectures"></a>

## 🧰 部署选择 · OSS 与 Internal

**服务端架构和桌面系统可以分别选择。** Linux GPU 主机负责模型推理，[Windows](#windows) 或 [macOS](#macos) 客户端负责采集屏幕与语音、显示悬浮面板，并按执行模式操作桌面。

- **[OSS](#oss)** · 只有公开权重时选这一套。使用 `--arch oss` 即可部署完整的语音和视觉推理链路。
- **[Internal](#internal)** · 已有独立授权的 15B 声学包时，可选择 Skydive-4T。仅下载公开部分无法启动语音服务。

| | [Skydive-Neo-OSS](oss/README.md) | [Skydive-Neo-Internal](internal/README.md) |
| --- | --- | --- |
| 公开权重 | **推理所需权重全部公开** | 公开 VLM、桥接模块与 MTP 头。另需单独授权的 **15B 声学主干** |
| 启动参数 | `--arch oss`（默认） | `--arch internal` |
| 视觉语言模型 | Qwen4-35B-A3B | Qwen3.8-27B，Q8 |
| 听觉链路 | 流式 AuT + Qwen3-Omni Thinker 前 24 层 + CAM++ | AuT + 私有 15B 主干 + CAM++ |
| 音频桥接 | 16 个桥接位置，长时 EMA，宽度 2,048 | Skydive-4T，16 个桥接位置，宽度 5,120 |
| 草稿生成 | 原生 MTP | 原生或蒸馏 MTP |
| CUDA 环境 | `linux-oss-cuda` · Transformers 5.27.1 | `linux-cuda` · Transformers 5.8.1 |
| 服务默认值 | TP2 · `127.0.0.1:18710` | TP8 · `127.0.0.1:18086` |

两端共用[全双工协议](shared/README.md)。切换后端时，修改隧道和客户端地址，再新建会话即可。两套 Python 环境和权重独立，OSS 编码器无法替代 Internal 的私有主干。各加载器读取的文件及层号见[权重与层映射](docs/BRIDGE.md)。

<a id="quick-start"></a>

## 🚀 快速开始

在 **Linux GPU 主机和桌面电脑**上分别克隆仓库。后续命令均从代码根目录执行。Linux 上的代码、虚拟环境和 CUDA 编译路径请避免包含空格。

```bash
git clone https://github.com/Skywalker-yqz/Skydive-Neo.git
cd Skydive-Neo
```

1. **GPU 主机** · [下载权重](#download)，[核查 CUDA 环境](#inference)，选择 [OSS](#oss) 或 [Internal](#internal) 启动服务，保持服务运行。
2. **桌面端，第一个终端** · [建立对应的 SSH 隧道](#desktop)并保持连接。
3. **桌面端，第二个终端** · 构建 [Windows](#windows) 或 [macOS](#macos) 客户端，检查服务连接，再用 [Dry-Run](#first-session) 发起首次会话。

<a id="download"></a>

## 🤗 模型与下载

权重可从 [Hugging Face](https://huggingface.co/Skywalker0410/Skydive-Neo) 或 [ModelScope](https://www.modelscope.ai/models/Skywalker0410/Skydive-Neo) 下载。下文使用 `hf` 命令行工具，命令均在代码仓库根目录执行。`SKYDIVE_MODEL` 指向 `oss/`、`internal/` 和 `desktop/` 的**上级目录**。每台机器只需下载对应组件。

- **OSS 服务器** · 使用下方命令下载 `oss/`。
- **Internal 服务器** · 跳过 OSS 下载，按 [Internal 部署步骤](#internal) 准备 `internal/` 和独立的声学包。
- **桌面电脑** · Windows 无需服务器权重。[macOS](#macos) 只需下载 `desktop/` 用于本地语音处理。

<details>
<summary>🧰 尚未安装 hf 命令行时，在独立环境中安装</summary>

```bash
python3.12 -m venv "$HOME/.venvs/skydive-hub"
"$HOME/.venvs/skydive-hub/bin/python" -m pip install huggingface_hub
export PATH="$HOME/.venvs/skydive-hub/bin:$PATH"
hf download --help
hf cache verify --help
```

在当前终端下载文件。服务端使用单独的锁定依赖环境。

</details>

**在 OSS 服务器上执行**

```bash
export SKYDIVE_MODEL="$PWD/../Model"
hf download Skywalker0410/Skydive-Neo --include "oss/*" --local-dir "$SKYDIVE_MODEL"
hf cache verify Skywalker0410/Skydive-Neo --local-dir "$SKYDIVE_MODEL"
```

**按需下载后的校验。** `hf cache verify` 校验已下载文件。使用 `--include` 时，其他组件未下载的提示属于正常情况。遇到校验值不符请先重新下载对应文件，再执行服务端或 Mac 的 `--check` 检查所需文件和依赖。离线指南中的 `verify.py` 要求每个待校验组件都带有配套的 `manifest.json`，当前 Hub 下载包不含这些清单。

<details>
<summary>🧪 可选的 Linux CPU 预检</summary>

可先用独立的 Python 3.12 环境检查 OSS 导入及协议。保持 `SKYDIVE_MODEL` 指向已校验的模型根目录。

```bash
python3.12 -m venv "$HOME/.venvs/skydive-linux-oss-check"
source "$HOME/.venvs/skydive-linux-oss-check/bin/activate"
python env/install.py linux-oss-check
python env/check.py linux-oss-check
python serve.py --arch oss --check
python tests/test_protocol.py --arch oss
deactivate
```

</details>

<a id="inference"></a>

## ⚡ 推理部署

**在 Linux 主机上**准备 x86-64 Linux（glibc 2.32 及以上）、CPython 3.12 及其 `venv`、pip 和开发头文件、C++20 编译器、兼容的 NVIDIA 驱动，以及含 `nvcc` 的 **CUDA 12.8 Update 1 完整工具链**。两个 GPU 环境均使用 PyTorch 2.9.1，安装器按后端读取[固定依赖版本](env/PACKAGES.md)。

建议按支持对等访问的 80 GB 级 SM90 GPU 规划。下面的示例为 **OSS 双卡**和 **Internal 八卡**。OSS 使用 TP2/TP4 时，若需复用主机端嵌入表，请预留至少 46.15 GiB 可用共享内存。详见[内存规划与离线安装](docs/ENVIRONMENT.md)。

<details>
<summary>🔍 启动任一后端前，检查 CUDA 工具链和 GPU 拓扑</summary>

```bash
python3.12 --version
ldd --version
c++ --version
nvidia-smi
nvidia-smi topo -m
nvcc --version
export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=9.0
export MAX_JOBS=2
df -h /dev/shm
ulimit -l
```

</details>

<a id="oss"></a>

### 🟢 Skydive-Neo-OSS · 完整公开权重

使用[模型下载](#download)中已校验的 `oss/` 目录。每一步检查通过后再继续。

```bash
export SKYDIVE_MODEL="$PWD/../Model"
python3.12 -m venv "$HOME/.venvs/skydive-linux-oss-cuda"
source "$HOME/.venvs/skydive-linux-oss-cuda/bin/activate"
python env/install.py linux-oss-cuda
python env/check.py linux-oss-cuda --tp 2
python serve.py --arch oss --tp 2 --quant hybrid --check
python serve.py --arch oss --tp 2 --quant hybrid --host 127.0.0.1 --port 18710
```

最后一行启动服务。可用 `--print-command` 查看实际工作进程的命令，或用 `--precompile-only` 提前编译扩展。OSS 默认使用**原生 MTP，每轮起草 11 个词元**。若要使用论文中 Skydive-Real-20 的草稿长度，在 TP2 启动命令后添加 `--mtp-draft-k 5`。

<a id="internal"></a>

### 🟣 Skydive-Neo-Internal · 需独立授权声学权重

将公开的 `internal/` 目录与已获授权的 15B 声学权重配套使用。Hub 仅校验公开部分。`serve.py --arch internal --check` 还会检查 `SKYDIVE_PRIVATE_AUDIO` 中配套的 AuT、适配器、36 层声学主干和提示映射。若没有这套声学包，请[部署 OSS](#oss)。

<details>
<summary>🔧 下载公开部分并以 TP8 启动 Internal</summary>

在独立终端中确保 `hf` 和 CUDA 工具链已加入 `PATH`，将声学路径替换为本机已授权的目录。

```bash
export SKYDIVE_MODEL="$PWD/../Model"
export SKYDIVE_PRIVATE_AUDIO=/path/to/authorized/audio
hf download Skywalker0410/Skydive-Neo --include "internal/*" --local-dir "$SKYDIVE_MODEL"
hf cache verify Skywalker0410/Skydive-Neo --local-dir "$SKYDIVE_MODEL"
python3.12 -m venv "$HOME/.venvs/skydive-linux-cuda"
source "$HOME/.venvs/skydive-linux-cuda/bin/activate"
python env/install.py linux-cuda
python env/check.py linux-cuda --tp 8
python serve.py --arch internal --tp 8 --mtp native --audio-dir "$SKYDIVE_PRIVATE_AUDIO" --check
python serve.py --arch internal --tp 8 --mtp native --audio-dir "$SKYDIVE_PRIVATE_AUDIO" \
  --host 127.0.0.1 --port 18086
```

如需使用单独蒸馏的预测头，将 `--mtp native` 换成 `--mtp distilled`。加载器会读取模型根目录下的 `internal/Skydive-Neo-Internal-MTP.safetensors`。详见 [Internal 服务指南](internal/README.md)。

</details>

<a id="runtime-options"></a>

### ⚙️ 推理参数

| [推理参数](docs/ARGUMENTS.md) | OSS | Internal |
| --- | --- | --- |
| 张量并行度（`--tp`） | 2、4、8 | 2、4、8 |
| `--mtp-draft-k` | 1–11，默认 11 | 1–7，TP2 默认 3，TP4/8 默认 6 |
| 权重格式 | TP2/4 支持 `hybrid`、`int8`、`int4`、`bf16`。TP8 选择 `int4` 或 `bf16` | Q8 加载器 |
| 屏幕输入 | 可复用上一帧 | 发送新截图 |
| 策略热更新 | [支持](oss/Config/README.md) | 不支持 |

<a id="duplex"></a>

## 🎙️ 全双工运行机制

客户端持续传输麦克风音频，服务端同步预编码屏幕。两套后端都在一条 128K 因果序列中交错处理 240 毫秒的音频槽位、截图、推理与工具调用，并随会话推进折叠较早的截图。

<p align="center"><img src="docs/assets/skydive-neo/architecture.png" alt="流式语音与屏幕输入、CrossLink 端口、因果序列和 MTP 验证" width="100%" /></p>

自定义客户端使用 `/v1/duplex/` 下的[全双工协议](shared/README.md)。将 JPEG 截图和帧编号交给 `pre_encode_screen_bin`，通过 `pre_stream_audio_bin` 传输单声道 16 kHz PCM16 音频，再用 `step_live_bin` 读取动作。增量传输时沿用同一会话和音频流编号，按服务端确认的字节偏移继续发送。

<a id="desktop"></a>

## 🖥️ 桌面客户端

| | [Windows x64](#windows) | [macOS 14+](#macos) |
| --- | --- | --- |
| 原生应用 | Rust + Slint · MSVC | Swift 6 + C++20 · Apple Silicon 或 Intel |
| 本地语音 | Windows 语音包与内置 VAD | `Model/desktop/` 中的本地 Zipformer 资源 |
| 交互方式 | 点击「开始」开启语音会话，或按 Enter 提交文字 | ⌥⌘K 切换悬浮输入框，按住 ⌥Space 说话 |
| 后端 | OSS 或 Internal | OSS 或 Internal |

**终端一 · 转发服务端口。** 在桌面电脑上使用 OpenSSH。服务通过明文 HTTP 传输画面与语音，应只监听回环地址，并为每位在线用户独立分配后端。将 `gpu-host` 替换为 SSH 别名或 `user@host`。下方命令**二选一**，并保持终端开启。

```sh
# Skydive-Neo-OSS
ssh -N -T -a -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:18710:127.0.0.1:18710 gpu-host

# Skydive-Neo-Internal
ssh -N -T -a -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:18086:127.0.0.1:18086 gpu-host
```

**终端二 · 选择服务地址。** 进入本机代码根目录。下方示例连接 OSS，连接 Internal 时将 `SKYDIVE_SERVER_URL` 改为 `http://127.0.0.1:18086`。[健康检查](docs/DESKTOP.md)应返回 `ready: true` 和对应的 `architecture`。应用内填写服务根地址，无需添加 `/health`。

<a id="windows"></a>

### 🪟 Windows x64 · Rust + Slint

**1. 准备 Windows 环境。** 安装 Python 3.12、rustup、Visual Studio Build Tools（勾选「使用 C++ 的桌面开发」）、Windows SDK 和 OpenSSH 客户端。按目标语言安装本地识别与朗读包，并允许桌面应用访问麦克风。

**2. 在 PowerShell 构建。** 保持 [SSH 隧道](#desktop)开启，从代码根目录执行以下命令。安装器会校验 ONNX Runtime 1.32.0，Rust 程序内嵌 Silero VAD 模型。

```powershell
rustup toolchain install 1.101.0-x86_64-pc-windows-msvc --component rustfmt --component clippy
$env:RUSTUP_TOOLCHAIN = "1.101.0-x86_64-pc-windows-msvc"
py -3.12 desktop/runtime.py --target windows-x64
$env:SKYDIVE_ORT_DLL = (Resolve-Path .\desktop\runtime\windows-x64\onnxruntime.dll).Path
.\desktop\windows\build.ps1 -Verify
```

**3. 检查并启动。** 在同一 PowerShell 窗口中执行，保留 `onnxruntime.dll` 同目录下的 provider 动态库。前两项检查本地截图和语音，`health` 检查后端连接。

```powershell
$env:SKYDIVE_SERVER_URL = "http://127.0.0.1:18710"
.\desktop\windows\dist\skydiveneo-cli.exe capture-check
.\desktop\windows\dist\skydiveneo-cli.exe audio-check "Hello"
.\desktop\windows\dist\skydiveneo-cli.exe health
.\desktop\windows\dist\SkydiveNeo.exe
```

**4. 开始会话。** 在偏好设置中选择 `skydive-neo-duplex` 并点击「应用」。将执行模式设为 **Dry-Run**。点击「开始」进入多轮语音会话，或按 **Enter** 发送输入框中的文字。点击「停止」结束收音。[Windows 构建与命令行指南](desktop/windows/README.md)

<a id="macos"></a>

### 🍎 macOS 14+ · Swift + C++

**1. 准备 Mac 环境。** 使用 Apple Silicon 或 Intel 原生终端，准备 Python 3.12、[`hf` 命令行](#download)和 Xcode 16 或兼容的更新版本，包含 Swift 6、Swift Testing、macOS SDK 和 C++20。确认 `uname -m` 在 Apple Silicon 上为 `arm64`，在 Intel 上为 `x86_64`。

**2. 下载桌面资源。** 本地 Zipformer 用于辅助字幕，发往全双工服务的是 PCM 音频。安装器会按本机架构准备 ONNX Runtime 和 sherpa-onnx 动态库。

```bash
uname -m
xcode-select -p
xcrun swift --version
python3 --version
export SKYDIVE_MODEL="$PWD/../Model"
hf download Skywalker0410/Skydive-Neo --include "desktop/*" --local-dir "$SKYDIVE_MODEL"
hf cache verify Skywalker0410/Skydive-Neo --local-dir "$SKYDIVE_MODEL"
python3 desktop/runtime.py --target "macos-$(uname -m)"
bash desktop/macos/scripts/bundle.sh --model-dir "$SKYDIVE_MODEL" --check
```

**3. 构建、测试并启动。** 保持[隧道](#desktop)开启。构建脚本会运行测试并完成本地签名。使用环境变量指定地址前，请先退出已运行的应用实例。

```bash
export SKYDIVE_SERVER_URL=http://127.0.0.1:18710
bash desktop/macos/scripts/bundle.sh --model-dir "$SKYDIVE_MODEL" --test
desktop/macos/build/skydiveneo-cli test-vad
desktop/macos/build/skydiveneo-cli health "$SKYDIVE_SERVER_URL"
desktop/macos/build/SkydiveNeo.app/Contents/MacOS/SkydiveNeo
```

**4. 开始会话。** 在系统设置中按需授予屏幕录制、辅助功能和麦克风权限。通过菜单栏应用选择 Skydive-Neo 双工接口、后端、麦克风和 **Dry-Run** 模式。按 **⌥⌘K** 打开悬浮输入框，按住 **⌥ 空格** 说话。[macOS 签名和权限指南](desktop/macos/README.md)

<a id="first-session"></a>

### 🎛️ 首次使用

1. 在不含敏感内容的测试桌面选择 **Dry-Run**，询问「屏幕上有什么？」并检查动作预览。此模式不会注入键鼠操作，画面与语音仍会发送到所选服务器。
2. 需要操作建议时选择 **Guide**。**Drive** 会直接执行支持的动作。请全程看管，可以在简单任务中途用语音修正指令。
3. 连按两次 **Esc** 或点击「停止」中断任务。会话结束后关闭 SSH 隧道。

<details>
<summary>🩺 连接、屏幕与语音排查</summary>

- OSS 检查 `http://127.0.0.1:18710/health`，Internal 检查 `http://127.0.0.1:18086/health`。等待模型初始化完成，核对 `architecture` 为 `Skydive-Neo-OSS` 或 `Skydive-Neo-Internal`。
- Windows 需从设置了 `SKYDIVE_ORT_DLL` 的终端启动应用。语音检查失败时，请核对系统语言包。
- macOS 出现空白画面时，请检查当前已签名应用的屏幕录制权限，按系统提示重启应用。详见[桌面端排查指南](docs/DESKTOP.md)。

</details>

<p align="center"><img src="docs/assets/skydive-neo/desktop.png" alt="macOS 地图实机操作中的实时语音引导" width="100%" /></p>

<a id="training"></a>

## 🏋️ 训练与适配

使用对应的 CUDA 环境并准备对齐样本。[OSS 训练器](oss/training/README.md)支持两阶段桥接训练和 `eval_only` 验证。[Internal 训练器](internal/training/README.md)支持桥接训练与后续 MTP 蒸馏，需配套已授权的声学权重。

**OSS 数据检查。** 为每个语音轮次提供 16 kHz 单声道 WAV 和对应的 `audio_text`，后续助手轮次提供监督目标 `body`。媒体相对路径以各 JSONL 文件所在目录为准。将 `DATA` 指向数据目录，分布式训练前用 `--check-all` 逐行检查。

```bash
export DATA=/path/to/data
export RUN="$HOME/skydive-runs"
python train.py --arch oss --task bridge --stage stage1 \
  --train-jsonl "$DATA/train.jsonl" --val-jsonl "$DATA/val.jsonl" \
  --out-dir "$RUN/stage1" --check-all
```

<details>
<summary>🌉 OSS · 八卡两阶段训练</summary>

阶段一将 `loss_mode` 设为 `ce` 或 `kl`。阶段二使用配对样本，从阶段一的最终检查点开始。公开训练器的适配默认值包含交叉熵项，与论文中的 zero-CE 实验对比前，请核对[训练脚本](oss/training/train_bridge.py)和[训练指南](oss/training/README.md)。

```bash
torchrun --standalone --nproc-per-node=8 train.py --arch oss --task bridge --stage stage1 \
  --train-jsonl "$DATA/train.jsonl" --val-jsonl "$DATA/val.jsonl" \
  --out-dir "$RUN/stage1" --num-workers 0

torchrun --standalone --nproc-per-node=8 train.py --arch oss --task bridge --stage stage2 \
  --init-ckpt "$RUN/stage1/Skydive-Neo-OSS_stage1_final.safetensors" \
  --train-jsonl "$DATA/train.jsonl" --val-jsonl "$DATA/val.jsonl" \
  --out-dir "$RUN/stage2" --num-workers 0
```

</details>

<details>
<summary>🔧 Internal · 桥接与 MTP 预检</summary>

激活 `linux-cuda` 环境并设置 `SKYDIVE_PRIVATE_AUDIO`。按 [Internal 数据格式](internal/training/README.md)准备 `train.jsonl` 和 `val.jsonl`。

```bash
export DATA=/path/to/internal-data
python train.py --arch internal --task bridge --dataset-dir "$DATA" \
  --val-jsonl "$DATA/val.jsonl" --out-dir "$HOME/skydive-runs/bridge" --check
python train.py --arch internal --task mtp --dataset-dir "$DATA" \
  --val-jsonl "$DATA/val.jsonl" --out-dir "$HOME/skydive-runs/mtp" --check
```

</details>

<a id="evaluation"></a>

## 📈 评测

**[在 Hugging Face 查看 Skydive-Neo 评测日志](https://huggingface.co/Skywalker0410/Skydive-Neo-evallog)**

| 评测集 | 测量内容 | 入口 |
| --- | --- | --- |
| Skydive-12 | 12 个受控场景中的全双工语音引导 | [场景资源](internal/benchmarks/assets/README.md) · [回放](internal/benchmarks/README.md) |
| Skydive-Real-20 | 20 个流式桌面交互场景的任务成功率与延迟 | [OSS 模拟器](oss/benchmarks/README.md) · [Internal 回放](internal/benchmarks/README.md) |
| OSWorld-Verified | 纯 GUI 任务下的语音和文字指令对比 | [OSS 适配器](oss/benchmarks/gui_adapter.py) · [Internal 评测接口](internal/server/duplex_gui_harness.py) |

**OSS 本地检查。** 音频检查使用 `internal/benchmarks/assets/` 下的共享样本，读取 11 段音频并生成模拟屏幕。数值对照预检还会校验 OSS 模型文件。两项检查均无需私有声学主干。

```bash
python oss/benchmarks/audio_desktop.py --check
python oss/benchmarks/parity.py --mode record --check
```

**服务回放。** 回放会改变会话状态，请连接专用的 OSS 测试服务。此命令报告所选案例的模拟检查结果，完整评测结果见[评测日志](https://huggingface.co/Skywalker0410/Skydive-Neo-evallog)。

```bash
mkdir -p runs
python oss/benchmarks/audio_desktop.py --url http://127.0.0.1:18710 \
  --report runs/audio-desktop.json
```

<details>
<summary>🗂️ Skydive-Real-20 · 导出场景与语音清单</summary>

构建脚本会将 20 个场景（中文 14 个，英文 6 个）和 30 个语音轮次的清单写入独立目录。可使用随包录音进行[回放](internal/benchmarks/README.md)。

```bash
python internal/benchmarks/build_skydive_real_20.py --out-dir runs/scenarios
```

</details>

<details>
<summary>🧪 OSWorld-Verified · 检查语音输入</summary>

任务环境、控制器、评分器与语音转换需另行准备。JSONL 中每条记录包含 `task_id` 和 `text`，对应一份单声道 16 kHz 的 `<task_id>.wav`。以下命令检查 OSS 模型路径与语音映射，不执行任务。

```bash
export TASKS=/path/to/osworld
python oss/benchmarks/gui_adapter.py --check --input-mode voice \
  --osworld-manifest "$TASKS/tasks.jsonl" --osworld-wav-dir "$TASKS/wav"
```

文字基线使用 `--input-mode text`。对齐任务编号、步数预算和观察历史，纯 GUI 仅开放 `computer_use`。[示例适配器](oss/benchmarks/README.md)支持 `off`、`low`、`high` 三档推理强度，长上下文评测使用独立的评测程序。

</details>

<a id="results"></a>

## 📊 论文结果

在 OSWorld-Verified 的全部 **361 个纯 GUI 任务**上，Skydive-Neo-OSS 的语音指令得分为 **48.12%**，文字指令得分为 **57.86%**，语音保留了文字得分的 **83.2%**。

| Skydive-Real-20 | OSS | Internal |
| --- | ---: | ---: |
| 张量并行度 | TP2 | TP8 |
| MTP | 原生，k = 5 | 联合蒸馏，k = 6 |
| 成功任务数 | **14/20** | **13/20** |
| 词元/秒 | 402.6 | 662.6 |
| 语音首词元延迟 | 277.0 ms | 312.6 ms |
| 服务端 EOT | 462.6 ms | 500.3 ms |

语音首词元延迟（TTFT）衡量首个词元的生成时间。服务端 EOT 衡量从用户说完到首次工具调用的时间。在 **Skydive-12** 上，Internal 使用 TP2 和 k = 3 时，服务端 EOT 为 **470.2 毫秒**。[macOS 实机测试](https://arxiv.org/pdf/2612.36607)中各语音轮次的平均延迟为 **887.7 毫秒**。

<p align="center"><img src="docs/assets/skydive-neo/latency.png" alt="不同推理配置下的服务端延迟、吞吐量和实机测量" width="100%" /></p>

<a id="guides"></a>

## 📚 开发指南

- **环境** · [配置指南](docs/ENVIRONMENT.md) · [固定依赖版本](env/PACKAGES.md) · [模型文件](docs/BRIDGE.md)
- **推理** · [命令行参数](docs/ARGUMENTS.md) · [OSS](oss/README.md) · [Internal](internal/README.md)
- **桌面** · [SSH 与权限](docs/DESKTOP.md) · [Windows](desktop/windows/README.md) · [macOS](desktop/macos/README.md)
- **验证** · [检查步骤](docs/CHECKS.md) · [测试集](tests/README.md) · [文档索引](docs/README.md)

<a id="citation"></a>

## 📖 引用

```bibtex
@article{yu2026skydive,
  title={{Skydive-Neo}: An Open-Source Native Full-Duplex Voice Computer-Use Agent},
  author={Yu, Qize and Chen, Yue and Chen, Hongming and Cui, Ziteng and He, Minghua and Zhang, Haojun and Lu, Jiarui and Xie, Ji and Wang, Yuran and Song, Wenxuan and others},
  journal={arXiv preprint arXiv:2612.36607},
  year={2026}
}
```

<a id="license"></a>

## 📄 许可

Skydive-Neo 的自有部分以 [CC0 1.0 Universal](LICENSE) 开放，可自由使用、修改、再分发和商用，作者不附加限制。第三方代码、语音资源、模型文件和依赖各自保留原许可。再分发时请保留 [LICENSES.md](LICENSES.md) 中适用的声明与署名。
