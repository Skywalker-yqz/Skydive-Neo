<h1 align="center"><img src="docs/assets/skydive-neo/header.svg" alt="Skydive-Neo" width="420" /></h1>

<p align="center">English | <a href="README.zh-CN.md">简体中文</a></p>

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

<p align="center"><a href="#demo">Demo</a> · <a href="#architectures">OSS&nbsp;vs.&nbsp;Internal</a> · <a href="#quick-start">Quick&nbsp;Start</a> · <a href="#windows">Windows</a> · <a href="#macos">macOS</a> · <a href="#training">Training</a> · <a href="#evaluation">Evaluation</a> · <a href="#citation">Citation</a></p>

<p align="center"><img src="docs/assets/skydive-neo/teaser.png" alt="Skydive-Neo desktop control, a single causal spine and asynchronous inference" width="100%" /></p>

<a id="news"></a>

## 📰 News

- **2026-12-29** · [Code released on GitHub](https://github.com/Skywalker-yqz/Skydive-Neo) with [Windows](#windows) and [macOS](#macos) clients.
- **2026-12-29** · Model weights released on [Hugging Face](https://huggingface.co/Skywalker0410/Skydive-Neo) and [ModelScope](https://www.modelscope.ai/models/Skywalker0410/Skydive-Neo).
- **2026-12-29** · [Evaluation logs](https://huggingface.co/Skywalker0410/Skydive-Neo-evallog) released on Hugging Face.
- **2026-12-29** · [Project webpage](https://skywalker-yqz.github.io/Skydive-Neo/) and [demo videos](#demo) released.
- **2026-12-22** · [Paper submitted to arXiv](https://arxiv.org/abs/2612.36607).

<a id="contents"></a>

## 🧭 Contents

- [Highlights](#highlights) · [Demo Videos](#demo) · [OSS vs. Internal](#architectures)
- [Quick Start](#quick-start) · [Download](#download) · [Inference](#inference) · [Full-Duplex Runtime](#duplex)
- [Desktop Clients](#desktop) · [Windows](#windows) · [macOS](#macos) · [First Session](#first-session)
- [Training](#training) · [Evaluation](#evaluation) · [Paper Results](#results)
- [Developer Guides](#guides) · [Citation](#citation) · [License](#license)

<a id="highlights"></a>

## ✨ Highlights

Skydive-Neo is an **open-source alternative to OpenAI’s Skydive** for full-duplex voice control of a desktop. You can interrupt a task, correct an instruction or change the goal while the agent is working. [Try the complete OSS setup](#quick-start) on Windows or macOS.

- **Voice bridging on frozen VLMs.** In the paper, we align causal audio adapters and slot-selective `CrossLink` ports via zero-CE text-teacher self-distillation. The same VLM reads the transcript to serve as its own teacher.
- **Single-spine full-duplex runtime.** We interleave audio slots, high-resolution screenshots, and tool actions along one causal spine with safety-tiered duplex scheduling and distant screenshot folding, so audio and screen reasoning share one clock.
- **Orthogonal composition.** We validate that `CrossLink` audio bridging, controllable micro-reasoning, and Multi-Token Prediction (MTP) acceleration compose orthogonally on the same frozen VLM.
- **Live full-duplex benchmarks.** We construct [Skydive-12 and Skydive-Real-20](#evaluation) to evaluate live full-duplex voice steering of desktop agents.

<p align="center"><img src="docs/assets/skydive-neo/overview.png" alt="Voice bridging, the full-duplex runtime and inference results" width="100%" /></p>

<a id="demo"></a>

## 🎬 Demo Videos

<table>
  <thead>
    <tr>
      <th width="50%" align="center"><a href="https://skywalker-yqz.github.io/Skydive-Neo/assets/video/film.mp4">▶ Full demo · 8:25</a></th>
      <th width="50%" align="center"><a href="https://skywalker-yqz.github.io/Skydive-Neo/assets/video/workflows.mp4">▶ 11 cases · 6:14</a></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%" align="center"><a href="https://skywalker-yqz.github.io/Skydive-Neo/assets/video/film.mp4"><img src="docs/assets/skydive-neo/full-cover.jpg" alt="Watch the full Skydive-Neo video" width="100%" /></a></td>
      <td width="50%" align="center"><a href="https://skywalker-yqz.github.io/Skydive-Neo/assets/video/workflows.mp4"><img src="docs/assets/skydive-neo/cases-cover.jpg" alt="Watch the Skydive-4T desktop sessions" width="100%" /></a></td>
    </tr>
  </tbody>
</table>

The full video covers the method, results and live sessions. The 11 cases show **Skydive-4T (Internal)** on macOS finding a coffee shop in Maps, editing code and controlling the MuJoCo viewer.

<a id="architectures"></a>

## 🧰 Deployment Options

**Choose a server architecture and a desktop client independently.** The Linux GPU host runs the model. Your [Windows](#windows) or [macOS](#macos) machine captures the screen and microphone, displays the HUD and executes actions according to the selected mode.

- **[OSS](#oss)** · Start here with the public weights. The complete voice and vision stack runs with `--arch oss`.
- **[Internal](#internal)** · Use this path for Skydive-4T only if you already have the authorized 15B acoustic bundle. The public subset alone cannot serve voice requests.

| | [Skydive-Neo-OSS](oss/README.md) | [Skydive-Neo-Internal](internal/README.md) |
| --- | --- | --- |
| Weights | **Complete for inference** | VLM, bridge and MTP heads. Requires a separately authorized **15B acoustic trunk** |
| Launch | `--arch oss` (default) | `--arch internal` |
| Vision and language | Qwen4-35B-A3B | Qwen3.8-27B, Q8 |
| Hearing | Streaming AuT + 24 Qwen3-Omni Thinker layers + CAM++ | AuT + private 15B trunk + CAM++ |
| Audio bridge | 16 long-EMA stations, width 2,048 | Skydive-4T, 16 stations, width 5,120 |
| Drafting | Native MTP | Native or distilled MTP |
| CUDA profile | `linux-oss-cuda` · Transformers 5.27.1 | `linux-cuda` · Transformers 5.8.1 |
| Defaults | TP2 · `127.0.0.1:18710` | TP8 · `127.0.0.1:18086` |

Both clients use the same [duplex protocol](shared/README.md). To switch backends, change the tunnel and server URL and start a new session. Keep the Python environments and checkpoints separate. The OSS encoder cannot replace the private trunk. See the [weight and layer map](docs/BRIDGE.md) for the exact files read by each loader.

<a id="quick-start"></a>

## 🚀 Quick Start

Clone the repository on **both machines**. Use the repository root for all commands below. Keep the Linux checkout, virtual environment and CUDA build paths free of spaces.

```bash
git clone https://github.com/Skywalker-yqz/Skydive-Neo.git
cd Skydive-Neo
```

1. **GPU host** · [Download the weights](#download), [check the CUDA environment](#inference) and launch [OSS](#oss) or [Internal](#internal). Leave the service running.
2. **Desktop, terminal 1** · [Forward one port over SSH](#desktop). Keep this connection open.
3. **Desktop, terminal 2** · Build [Windows](#windows) or [macOS](#macos), run the health check and start a [Dry-Run session](#first-session).

<a id="download"></a>

## 🤗 Models & Download

Download the model from [Hugging Face](https://huggingface.co/Skywalker0410/Skydive-Neo) or [ModelScope](https://www.modelscope.ai/models/Skywalker0410/Skydive-Neo). The examples below use the `hf` CLI. Run commands from the repository root. Point `SKYDIVE_MODEL` at the **parent** of `oss/`, `internal/` and `desktop/`. Each machine only needs the components it uses.

- **OSS server** · Download `oss/` with the commands below.
- **Internal server** · Skip the OSS download. Follow the [Internal instructions](#internal) for `internal/` and the separate acoustic package.
- **Desktop** · Windows needs no server weights. On [macOS](#macos), download only `desktop/` for local speech processing.

<details>
<summary>🧰 Install the hf CLI in a separate environment if needed</summary>

```bash
python3.12 -m venv "$HOME/.venvs/skydive-hub"
"$HOME/.venvs/skydive-hub/bin/python" -m pip install huggingface_hub
export PATH="$HOME/.venvs/skydive-hub/bin:$PATH"
hf download --help
hf cache verify --help
```

Use this shell for the download. Keep the server's pinned Python environment separate.

</details>

**On the OSS server**

```bash
export SKYDIVE_MODEL="$PWD/../Model"
hf download Skywalker0410/Skydive-Neo --include "oss/*" --local-dir "$SKYDIVE_MODEL"
hf cache verify Skywalker0410/Skydive-Neo --local-dir "$SKYDIVE_MODEL"
```

**Checking a partial download.** `hf cache verify` checks the files you downloaded. Warnings about other components are expected when you use `--include`. Resolve any checksum mismatch, then run the `--check` step for your server or Mac to catch missing dependencies and files. The `verify.py` commands in the offline guides require a matching `manifest.json` in each selected component. The Hub downloads above omit those manifests.

<details>
<summary>🧪 Optional CPU preflight on Linux</summary>

Use a separate Python 3.12 environment to check the OSS imports and protocol before provisioning the CUDA host. Keep `SKYDIVE_MODEL` set to the verified model root.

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

## ⚡ Inference

**On the Linux host**, use x86-64 Linux with glibc 2.32+, CPython 3.12 with `venv`, pip and development headers, a C++20 compiler, a compatible NVIDIA driver and the **CUDA 12.8 Update 1 toolkit** including `nvcc`. Both GPU profiles pin PyTorch 2.9.1. The installer reads the [package locks](env/PACKAGES.md) for the selected backend.

Plan for peer-connected SM90 GPUs in the 80 GB class. The examples use **two GPUs for OSS** and **eight for Internal**. For OSS TP2/TP4, reserve at least 46.15 GiB of free shared memory to reuse the host embedding table. See [memory planning and offline installation](docs/ENVIRONMENT.md).

<details>
<summary>🔍 Preflight · Check the toolkit and GPU topology before either launch</summary>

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

### 🟢 Skydive-Neo-OSS · Public weights

Use the verified `oss/` directory from [Models & Download](#download). Run each command only after the preceding check succeeds.

```bash
export SKYDIVE_MODEL="$PWD/../Model"
python3.12 -m venv "$HOME/.venvs/skydive-linux-oss-cuda"
source "$HOME/.venvs/skydive-linux-oss-cuda/bin/activate"
python env/install.py linux-oss-cuda
python env/check.py linux-oss-cuda --tp 2
python serve.py --arch oss --tp 2 --quant hybrid --check
python serve.py --arch oss --tp 2 --quant hybrid --host 127.0.0.1 --port 18710
```

The last command starts the server. Use `--print-command` to inspect the worker command or `--precompile-only` to build the extensions ahead of time. OSS defaults to **native MTP with 11 draft tokens**. To select the paper's Skydive-Real-20 draft length, add `--mtp-draft-k 5` to the TP2 launch command.

<a id="internal"></a>

### 🟣 Skydive-Neo-Internal · Authorized audio required

Use the public `internal/` directory together with an authorized 15B audio bundle. The Hub checksum check covers only the public files. `serve.py --arch internal --check` also needs the matching private bundle in `SKYDIVE_PRIVATE_AUDIO`, including the AuT, adapter, 36-layer acoustic trunk and prompt mapping. If this bundle is unavailable, [run OSS](#oss).

<details>
<summary>🔧 Download the public subset and start Internal on TP8</summary>

Use a separate shell with the `hf` CLI and CUDA toolkit on `PATH`. Replace the audio path with your authorized local directory.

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

To use the separately distilled head, replace `--mtp native` with `--mtp distilled`. The loader reads `internal/Skydive-Neo-Internal-MTP.safetensors` under the model root. See the [Internal service guide](internal/README.md).

</details>

<a id="runtime-options"></a>

### ⚙️ Inference settings

| [Inference settings](docs/ARGUMENTS.md) | OSS | Internal |
| --- | --- | --- |
| Tensor parallelism (`--tp`) | 2, 4, 8 | 2, 4, 8 |
| `--mtp-draft-k` | 1–11, default 11 | 1–7, default 3 on TP2 and 6 on TP4/8 |
| Weight format | TP2/4 support `hybrid`, `int8`, `int4` and `bf16`. TP8 requires `int4` or `bf16` | Q8 loader |
| Screen input | Can reuse the previous frame | Send a fresh frame |
| Policy hot reload | [Supported](oss/Config/README.md) | Unavailable |

<a id="duplex"></a>

## 🎙️ Full-Duplex Runtime

The client streams microphone audio while the server pre-encodes the screen. Both engines interleave 240 ms audio slots, screenshots, reasoning and tool calls in a single 128K causal sequence. Older screenshots are folded as the session grows.

<p align="center"><img src="docs/assets/skydive-neo/architecture.png" alt="Streaming speech and screen inputs, CrossLink ports, the causal sequence and MTP verification" width="100%" /></p>

Custom clients use the [duplex protocol](shared/README.md) under `/v1/duplex/`. Send a JPEG and frame ID to `pre_encode_screen_bin`, stream mono 16 kHz PCM16 to `pre_stream_audio_bin`, then call `step_live_bin` to read the action. Keep the same session and stream IDs and advance by the acknowledged byte offset.

<a id="desktop"></a>

## 🖥️ Desktop Clients

| | [Windows x64](#windows) | [macOS 14+](#macos) |
| --- | --- | --- |
| Native app | Rust + Slint · MSVC | Swift 6 + C++20 · Apple Silicon or Intel |
| Local speech | Windows speech packs and bundled VAD | Local Zipformer assets in `Model/desktop/` |
| Interaction | Start a voice session or submit text with Enter | ⌥⌘K for the composer, hold ⌥Space to talk |
| Server | OSS or Internal | OSS or Internal |

**Terminal 1 · Forward the service port.** Use OpenSSH on the desktop. Keep the plain HTTP server on loopback and dedicate one backend to each active user. Replace `gpu-host` with your SSH alias or `user@host`. Run **one** command and keep that terminal open.

```sh
# Skydive-Neo-OSS
ssh -N -T -a -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:18710:127.0.0.1:18710 gpu-host

# Skydive-Neo-Internal
ssh -N -T -a -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:18086:127.0.0.1:18086 gpu-host
```

**Terminal 2 · Choose your URL.** Run the client commands in the desktop checkout. The examples use OSS. For Internal, set `SKYDIVE_SERVER_URL` to `http://127.0.0.1:18086`. The [health check](docs/DESKTOP.md) should report `ready: true` and the expected `architecture`. Set the app to the base URL without `/health`.

<a id="windows"></a>

### 🪟 Windows x64 · Rust + Slint

**1. Prepare Windows.** Install Python 3.12, rustup, Visual Studio Build Tools with the *Desktop development with C++* workload, the Windows SDK and OpenSSH Client. Install local speech recognition and text-to-speech packs for your language. Allow desktop apps to use the microphone.

**2. Build in PowerShell.** With the [SSH tunnel](#desktop) open, run the following from the repository root. The installer verifies ONNX Runtime 1.32.0. The Rust binary embeds the Silero VAD model.

```powershell
rustup toolchain install 1.101.0-x86_64-pc-windows-msvc --component rustfmt --component clippy
$env:RUSTUP_TOOLCHAIN = "1.101.0-x86_64-pc-windows-msvc"
py -3.12 desktop/runtime.py --target windows-x64
$env:SKYDIVE_ORT_DLL = (Resolve-Path .\desktop\runtime\windows-x64\onnxruntime.dll).Path
.\desktop\windows\build.ps1 -Verify
```

**3. Check and launch.** Use the same PowerShell session. Keep the provider DLL beside `onnxruntime.dll`. The first two checks below exercise local capture and speech. The health command contacts the selected backend.

```powershell
$env:SKYDIVE_SERVER_URL = "http://127.0.0.1:18710"
.\desktop\windows\dist\skydiveneo-cli.exe capture-check
.\desktop\windows\dist\skydiveneo-cli.exe audio-check "Hello"
.\desktop\windows\dist\skydiveneo-cli.exe health
.\desktop\windows\dist\SkydiveNeo.exe
```

**4. Start a session.** In Preferences, select `skydive-neo-duplex` and apply the settings. Choose **Dry-Run**. Click **Start** (开始) for multi-turn speech or press **Enter** to send text. Use **Stop** (停止) to stop listening. [Windows build and CLI guide](desktop/windows/README.md)

<a id="macos"></a>

### 🍎 macOS 14+ · Swift + C++

**1. Prepare the Mac.** Use a native Apple Silicon or Intel terminal with Python 3.12, the [`hf` CLI](#download) and Xcode 16 or a compatible newer toolchain with Swift 6, Swift Testing, the macOS SDK and C++20. Check that `uname -m` returns `arm64` on Apple Silicon or `x86_64` on Intel.

**2. Download the desktop assets.** Local Zipformer provides captions. The duplex service receives PCM audio. The runtime installer selects the matching ONNX Runtime and sherpa-onnx libraries.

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

**3. Build, test and launch.** Keep the [tunnel](#desktop) open. The build runs the tests and signs the app locally. Quit any running copy before starting the executable with an explicit URL.

```bash
export SKYDIVE_SERVER_URL=http://127.0.0.1:18710
bash desktop/macos/scripts/bundle.sh --model-dir "$SKYDIVE_MODEL" --test
desktop/macos/build/skydiveneo-cli test-vad
desktop/macos/build/skydiveneo-cli health "$SKYDIVE_SERVER_URL"
desktop/macos/build/SkydiveNeo.app/Contents/MacOS/SkydiveNeo
```

**4. Start a session.** Allow Screen Recording, Accessibility and Microphone in System Settings. Use the menu-bar app to select the Skydive-Neo duplex harness, server, microphone and **Dry-Run**. Press **⌥⌘K** for the composer or hold **⌥Space** to talk. [macOS signing and permissions](desktop/macos/README.md)

<a id="first-session"></a>

### 🎛️ First Session

1. On a test desktop, select **Dry-Run** and ask “What is on my screen?” Review the proposed action. The server receives the screen and speech even when input injection is off.
2. Choose **Guide** for suggestions. In **Drive**, the client executes supported actions directly. Stay present and try a voice correction during a simple task.
3. Press **Esc twice** or use **Stop** to interrupt the task. Close the tunnel after the session.

<details>
<summary>🩺 Connection, screen and audio checks</summary>

- Open `http://127.0.0.1:18710/health` for OSS or `http://127.0.0.1:18086/health` for Internal. Wait for model initialization. Confirm `architecture` is `Skydive-Neo-OSS` or `Skydive-Neo-Internal`.
- On Windows, start the app in the shell that sets `SKYDIVE_ORT_DLL`. Verify local language packs if the audio check fails.
- On macOS, recheck Screen Recording access for the current signed app if the screen is blank. Reopen the app after permission changes if prompted. See [desktop troubleshooting](docs/DESKTOP.md).

</details>

<p align="center"><img src="docs/assets/skydive-neo/desktop.png" alt="Voice steering during a live Maps session on macOS" width="100%" /></p>

<a id="training"></a>

## 🏋️ Training & Adaptation

Use the matching CUDA environment and provide your own aligned examples. The [OSS trainer](oss/training/README.md) exposes two bridge stages and `eval_only`. The [Internal trainer](internal/training/README.md) supports bridge training and post-hoc MTP distillation with the authorized audio bundle.

**OSS data check.** Pair each spoken turn with a mono 16 kHz WAV and its `audio_text`, followed by a supervised assistant `body`. Relative media paths resolve from each JSONL file. Set `DATA` to the input directory and run `--check-all` before distributed training.

```bash
export DATA=/path/to/data
export RUN="$HOME/skydive-runs"
python train.py --arch oss --task bridge --stage stage1 \
  --train-jsonl "$DATA/train.jsonl" --val-jsonl "$DATA/val.jsonl" \
  --out-dir "$RUN/stage1" --check-all
```

<details>
<summary>🌉 OSS · Two-stage training on eight GPUs</summary>

Set `loss_mode` to `ce` or `kl` for stage 1. Stage 2 uses paired packs and starts from the final stage 1 checkpoint. The adaptation defaults include a cross-entropy term. Read the [trainer](oss/training/train_bridge.py) and [training guide](oss/training/README.md) before comparing with the paper’s zero-CE experiments.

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
<summary>🔧 Internal · Bridge and MTP preflight</summary>

Activate `linux-cuda` and set `SKYDIVE_PRIVATE_AUDIO`. Prepare `train.jsonl` and `val.jsonl` following the [Internal format](internal/training/README.md).

```bash
export DATA=/path/to/internal-data
python train.py --arch internal --task bridge --dataset-dir "$DATA" \
  --val-jsonl "$DATA/val.jsonl" --out-dir "$HOME/skydive-runs/bridge" --check
python train.py --arch internal --task mtp --dataset-dir "$DATA" \
  --val-jsonl "$DATA/val.jsonl" --out-dir "$HOME/skydive-runs/mtp" --check
```

</details>

<a id="evaluation"></a>

## 📈 Evaluation

**[Skydive-Neo evaluation logs on Hugging Face](https://huggingface.co/Skywalker0410/Skydive-Neo-evallog)**

| Benchmark | What it measures | Entry points |
| --- | --- | --- |
| Skydive-12 | Full-duplex voice steering in 12 controlled scenarios | [Scenarios](internal/benchmarks/assets/README.md) · [Replay](internal/benchmarks/README.md) |
| Skydive-Real-20 | Streaming desktop interaction, task success and latency over 20 scenarios | [OSS simulator](oss/benchmarks/README.md) · [Internal replay](internal/benchmarks/README.md) |
| OSWorld-Verified | Spoken vs. written instructions on pure-GUI tasks | [OSS adapter](oss/benchmarks/gui_adapter.py) · [Internal harness](internal/server/duplex_gui_harness.py) |

**OSS checks.** The audio check reads 11 clips and renders a simulated screen using the shared fixtures in `internal/benchmarks/assets/`. The parity check also validates the OSS model files. Neither requires the private acoustic trunk.

```bash
python oss/benchmarks/audio_desktop.py --check
python oss/benchmarks/parity.py --mode record --check
```

**Service replay.** Run the sample interactions on a dedicated OSS server because replay changes session state. This command reports simulator checks for the selected cases. See the [evaluation logs](https://huggingface.co/Skywalker0410/Skydive-Neo-evallog) for the full benchmark results.

```bash
mkdir -p runs
python oss/benchmarks/audio_desktop.py --url http://127.0.0.1:18710 \
  --report runs/audio-desktop.json
```

<details>
<summary>🗂️ Skydive-Real-20 · Export the scenario and speech manifests</summary>

The builder exports 20 scenarios (14 Chinese and 6 English) and a manifest of 30 spoken turns to a separate directory. Use the packaged recordings for [replay](internal/benchmarks/README.md).

```bash
python internal/benchmarks/build_skydive_real_20.py --out-dir runs/scenarios
```

</details>

<details>
<summary>🧪 OSWorld-Verified · Check voice inputs</summary>

Prepare the task environment, controller, scoring harness and speech conversions separately. Each JSONL entry maps `task_id` and `text` to a mono 16 kHz `<task_id>.wav`. The OSS adapter checks the model paths and audio mapping without running the tasks.

```bash
export TASKS=/path/to/osworld
python oss/benchmarks/gui_adapter.py --check --input-mode voice \
  --osworld-manifest "$TASKS/tasks.jsonl" --osworld-wav-dir "$TASKS/wav"
```

For the written baseline, select `--input-mode text`. Keep the task IDs, step budget and observation history fixed and enable only `computer_use` for pure GUI. The [example adapter](oss/benchmarks/README.md) supports `off`, `low` and `high` effort. The long-context evaluation uses a separate harness.

</details>

<a id="results"></a>

## 📊 Paper Results

On all **361 pure-GUI tasks** of OSWorld-Verified, Skydive-Neo-OSS reaches **48.12%** with spoken instructions and **57.86%** with written instructions, retaining **83.2%** of its text score.

| Skydive-Real-20 | OSS | Internal |
| --- | ---: | ---: |
| Tensor parallelism | TP2 | TP8 |
| MTP | Native, k = 5 | Jointly distilled, k = 6 |
| Tasks completed | **14/20** | **13/20** |
| Tokens/s | 402.6 | 662.6 |
| Voice TTFT | 277.0 ms | 312.6 ms |
| Server EOT | 462.6 ms | 500.3 ms |

Voice TTFT measures time to the first token. Server EOT measures time from the end of speech to the first tool call. On **Skydive-12**, Internal reaches **470.2 ms** server EOT with TP2 and k = 3. In the [physical macOS trials](https://arxiv.org/pdf/2612.36607), mean latency across spoken turns is **887.7 ms**.

<p align="center"><img src="docs/assets/skydive-neo/latency.png" alt="Server latency, throughput and physical desktop measurements across inference settings" width="100%" /></p>

<a id="guides"></a>

## 📚 Developer Guides

- **Setup** · [Environment](docs/ENVIRONMENT.md) · [Pinned packages](env/PACKAGES.md) · [Model files](docs/BRIDGE.md)
- **Inference** · [CLI arguments](docs/ARGUMENTS.md) · [OSS](oss/README.md) · [Internal](internal/README.md)
- **Desktop** · [SSH and permissions](docs/DESKTOP.md) · [Windows](desktop/windows/README.md) · [macOS](desktop/macos/README.md)
- **Verification** · [Checks](docs/CHECKS.md) · [Test suite](tests/README.md) · [Documentation index](docs/README.md)

<a id="citation"></a>

## 📖 Citation

```bibtex
@article{yu2026skydive,
  title={{Skydive-Neo}: An Open-Source Native Full-Duplex Voice Computer-Use Agent},
  author={Yu, Qize and Chen, Yue and Chen, Hongming and Cui, Ziteng and He, Minghua and Zhang, Haojun and Lu, Jiarui and Xie, Ji and Wang, Yuran and Song, Wenxuan and others},
  journal={arXiv preprint arXiv:2612.36607},
  year={2026}
}
```

<a id="license"></a>

## 📄 License

The authors dedicate their original Skydive-Neo contributions to the public domain under [CC0 1.0 Universal](LICENSE). You may use, modify and redistribute these contributions, including commercially, without additional restrictions from the authors. Third-party code, speech assets, model files and dependencies retain their respective terms. Preserve the applicable notices and attributions listed in [LICENSES.md](LICENSES.md) when redistributing them.
