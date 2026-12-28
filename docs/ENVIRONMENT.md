# Rebuilding the runtime · 运行环境复现

The Linux host runs the model. A Mac or Windows PC runs the desktop client. The two architectures use separate Python environments because they depend on different versions of Transformers. Both repositories include the same [complete package table](../env/PACKAGES.md), [installer](../env/install.py) and [native library lock](../desktop/runtime.json). Rebuilding uses public packages and local model files. No preconfigured image is required.

Linux 主机运行模型，Mac 或 Windows 电脑运行桌面端。两个架构依赖的 Transformers 版本不同，请使用独立的 Python 环境。代码和模型仓库均附[完整包表](../env/PACKAGES.md)、[安装器](../env/install.py)及[原生库锁文件](../desktop/runtime.json)。可以直接使用公开软件包和本地模型文件复现，无需预置镜像。

## 1. Select a target · 选择目标

| Task / 用途 | Target / 目标 | Packages / 包数 | Download / 下载量 | Host / 主机 |
| --- | --- | ---: | ---: | --- |
| OSS inference or training / OSS 推理或训练 | `linux-oss-cuda` | 79 | 4.63 GB | x86-64 Linux, glibc ≥ 2.32, SM90 |
| OSS checks / OSS 预检 | `linux-oss-check` | 56 | 300 MB | x86-64 Linux, glibc ≥ 2.28 |
| Internal inference or training / Internal 推理或训练 | `linux-cuda` | 67 | 4.61 GB | x86-64 Linux, glibc ≥ 2.32, SM90 |
| Internal checks / Internal 预检 | `linux-check` | 44 | 284 MB | x86-64 Linux, glibc ≥ 2.28 |
| Legacy Python client / 旧版 Python 客户端 | `macos-arm64`, `macos-x86_64` | 31, 35 | 72, 88 MB | macOS 14+, matching native CPU / 对应的原生架构 |

The Linux targets use CPython 3.12, PyTorch 2.9.1, NumPy 2.2.6 and Safetensors 0.8.0. OSS uses Transformers 5.27.1, tokenizers 0.23.3 and the Qwen4 tokenizer files included in the model. Internal uses Transformers 5.8.1 and tokenizers 0.22.2. The CPU builds can validate arguments, schemas, imports and selected operations. The live backends require CUDA.

Linux 使用 CPython 3.12、PyTorch 2.9.1、NumPy 2.2.6 和 Safetensors 0.8.0。OSS 使用 Transformers 5.27.1、tokenizers 0.23.3 和随模型提供的 Qwen4 分词器文件。Internal 使用 Transformers 5.8.1 和 tokenizers 0.22.2。CPU 环境可校验参数、结构、导入和部分算子，实时后端需要 CUDA。

## 2. Linux host · Linux 主机

For the GPU targets, prepare an x86-64 system such as Ubuntu 22.04 with CPython 3.12, `venv`, pip, Python development headers, a C++20 compiler and the full [CUDA 12.8 Update 1 toolkit](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-linux/index.html). NVIDIA lists 570.124.06 for the [Linux driver paired with this toolkit](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html). Use a compatible host driver. The wheels provide runtime libraries. First use of the custom extensions also needs `nvcc` and headers. The build checks used CPython 3.12.16, GCC 11.4 and nvcc 12.8.93.

GPU 可选用 Ubuntu 22.04 等 x86-64 系统，准备 CPython 3.12、venv、pip、Python 开发头文件、C++20 编译器和完整的 CUDA 12.8 Update 1。驱动请按上面的 NVIDIA 版本表配置。wheel 提供运行库，首次编译自定义扩展还需要 nvcc 和头文件。编译核查使用 CPython 3.12.16、GCC 11.4 和 nvcc 12.8.93。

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

The CUDA locks pair PyTorch `+cu128` with Triton 3.5.1, NCCL 2.27.5, [FlashAttention 2.8.3](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3), [causal-conv1d 1.7.0](https://github.com/Dao-AILab/causal-conv1d/releases/tag/v1.7.0) and flash-linear-attention 0.6.2. The two prebuilt custom wheels require the PyTorch 2.9 C++11 ABI. Use paths without spaces for the CUDA toolkit, compiler, source build tree, extension cache and GPU virtual environment. The PyTorch extension linker can split library flags. Quote all paths in commands.

GPU 锁文件指定 CUDA 12.8 的 PyTorch 和以上算子版本。两个预编译扩展要求 PyTorch 2.9 的 C++11 ABI。PyTorch 扩展链接器可能拆分库路径，工具链、源代码编译目录、扩展缓存和 GPU 虚拟环境请选无空格的目录，命令中的路径均加引号。

**Memory planning.** Start with two SM90 GPUs in the 80 GB class with peer access for OSS and eight for Internal. TP4 is also available. Start with the documented defaults on an otherwise idle host. The usable context and free memory depend on topology, quantization and active processes. For OSS TP2/TP4, the BF16 PLE n-gram table (128 × 1,250,028 × 128 elements) takes about 38.15 GiB of host memory. Allow that much plus 8 GiB free (at least 46.15 GiB total) in a local shared-memory mount for the reusable copy. Leave extra RAM for the OS, model loading and pinned memory. If space is insufficient the engine can use a separate mapping per process. Failed device registration can force GPU sharding and increase VRAM use. Check memory before launch.

**内存规划。** OSS 建议先按两张 80 GB 级别的 SM90 互联 GPU 规划，Internal 默认八张，也有 TP4 路径。显存和可用上下文受互联、量化与其他进程影响。OSS 的 TP2/TP4 使用约 38.15 GiB 的 BF16 PLE 嵌入表。若要复用一份共享映射，请为本地共享内存预留该容量及额外 8 GiB，合计至少 46.15 GiB，并为系统、加载过程及锁页内存留出额外空间。共享空间不足时可能每个进程单独映射。主机内存注册失败时可能改用显存分片，需重新核查显存。

## 3. Install from the locks · 按锁文件安装

Run the following from the root of `Code` with the model in a sibling `Model` directory. A different location can be supplied via `SKYDIVE_MODEL` or `--model-dir`. Installation and environment checks also work from `Model`. Keep virtual environments, wheel caches and outputs outside both repositories.

下面命令从 `Code` 根目录运行，示例使用同级 `Model` 目录。可通过 `SKYDIVE_MODEL` 或 `--model-dir` 改位置。安装和环境检查在 `Model` 根目录也可执行。请将虚拟环境、wheel 缓存和输出放在两个仓库之外。

```bash
export SKYDIVE_MODEL="$(cd ../Model && pwd -P)"
export SKYDIVE_CACHE="$HOME/.cache/skydive-neo"
target=linux-oss-cuda
python3.12 -m venv "$HOME/.venvs/skydive-$target"
source "$HOME/.venvs/skydive-$target/bin/activate"
python env/install.py "$target" --cache "$SKYDIVE_CACHE/wheels"
python env/check.py "$target" --packages-only
python env/check.py "$target" --tp 2
python verify.py --arch oss --quick
python serve.py --arch oss --check
```

For Internal use `target=linux-cuda`, a new environment, `--tp 8` and the [Internal paths](BRIDGE.md). If only a CPU is available, select `linux-oss-check` or `linux-check` and run `python env/check.py "$target"` without `--tp`. Use [the offline test commands](CHECKS.md) for this configuration.

Internal 使用 `target=linux-cuda`、独立环境、`--tp 8` 和[对应组件路径](BRIDGE.md)。只有 CPU 时选 `linux-oss-check` 或 `linux-check`，运行 `python env/check.py "$target"` 时去掉 `--tp`，再按[离线核查说明](CHECKS.md)操作。

## 4. Disconnected hosts · 离线安装

On a connected Linux or Mac host, run the first command for each target. Copy the complete cache including the per-target directory to the same location on the destination, or adjust `--cache`. Run the second command inside a fresh matching virtual environment. Repeated fetches reuse validated wheels. Fetching uses Python 3.11+ and installation requires CPython 3.12. Drivers, compiler tools, operating system packages and model files are separate.

在可联网的 Linux 或 Mac 上按目标分别执行第一条命令，将包含目标子目录的完整缓存复制到目标机同一路径，或调整 `--cache`。在目标虚拟环境中运行第二条。已校验的 wheel 会复用。下载可用 Python 3.11 以上版本，安装使用 CPython 3.12。驱动、工具链、系统软件包及模型需单独准备。

```bash
python3.12 env/install.py linux-oss-cuda --fetch-only --cache "$HOME/skydive-wheels" --jobs 4
python env/install.py linux-oss-cuda --offline --cache "$HOME/skydive-wheels"
```

For the current clients follow [macOS and Windows](DESKTOP.md). The native libraries have a smaller, separate cache. For the optional Python Mac client, use a native `macos-$(uname -m)` virtual environment with the matching lock and the instructions in `Code/internal/mac_client/README.md`.

原生客户端使用单独的小型缓存，请按 [macOS 与 Windows 指南](DESKTOP.md) 操作。可选的 Python Mac 客户端使用与 `macos-$(uname -m)` 匹配的原生虚拟环境，步骤在 `Code/internal/mac_client/README.md`。

## 5. Diagnosing a failed check · 排错

| Symptom / 现象 | Action / 处理 |
| --- | --- |
| `GLIBC`, `undefined symbol` | Start in a clean venv. Confirm glibc, C++11 ABI, CUDA build and wheel tags. Remove unrelated libraries from this process's search path. / 检查 glibc、ABI、CUDA 版本与 wheel 标签，避免混用其他环境的库。 |
| `nvcc` or `Python.h` missing / 缺失 | Verify `CUDA_HOME/bin/nvcc`, `include/cuda_runtime.h`, `lib64/libcudart.so` and matching interpreter development headers. / 核实完整 CUDA 工具包和 Python 头文件。 |
| Peer access unavailable / 无法互访 | Inspect the GPU topology. Use the general engine's `--disable-p2p` option where applicable. / 核查互联，必要时在通用引擎上关闭自定义 P2P。 |
| Missing shard or tiny pointer file / 分片缺失 | Finish downloading large files and run `python verify.py` before importing the local tokenizer. / 下载完整大文件，再校验模型。 |
| Stale build / 编译缓存陈旧 | Point `SKYDIVE_CACHE` at a fresh writable local directory. Rebuild the extensions after changing PyTorch or CUDA. / 指向新的可写目录，切换 PyTorch 或 CUDA 后重新编译。 |
