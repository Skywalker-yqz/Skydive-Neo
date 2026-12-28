# Checks and validation scope · 校验与验证范围

Start with a clean model directory. The two repositories ship the same `verify.py`. It uses the Python standard library to check pinned component manifests, file sizes, tensor types, offsets, shapes, header hashes and shard indices. By default it also hashes all payload bytes. Run the full check before importing the local model's Python tokenizer. Treat the release and the files running in your environment as trusted code only after you have checked their origin.

从干净的模型目录开始。两个仓库都提供同一份标准库脚本 `verify.py`，检查固定的组件清单、文件大小、张量类型、偏移、形状、头部哈希和分片索引。默认还会对所有文件内容计算哈希。在导入随模型附带的 Python 分词器之前，请先核实来源并执行完整校验。

## Model repository · 模型仓库

```bash
# From the extracted Model directory
python3 verify.py --model-dir . --quick
python3 verify.py --model-dir . --strict
```

- `--quick` skips full Safetensors payload hashes. All other checks stay active. Use it for repeated local checks after a full pass.
- `--strict` additionally checks `SHA256SUMS`, tools, documents and the entire extracted file list. Use it **before** adding files such as `.git/`, caches or local credentials. After a Git or Hub checkout use the normal component check.
- The default `auto` checks OSS and desktop and adds Internal if present. `--arch all` requires all three public components. `--arch oss`, `--arch desktop` and `--arch internal` allow selective downloads. The Internal check covers only its public files.

`--quick` 跳过 Safetensors 内容的全量哈希，适合完整检查后的快速复查。`--strict` 额外校验 `SHA256SUMS`、工具、文档和解压后的完整目录，适合尚未建立 Git 仓库、尚未添加缓存的原始解压目录。使用 Git 或 Hub 下载后请选择常规组件校验。默认模式自动识别两种发行包。`--arch all` 要求三个公开组件齐全。分组件下载时可显式选择架构或桌面组件。Internal 校验只覆盖公开部分。

## OSS offline checks · OSS 离线检查

Run in `Code` with `linux-oss-check` or `linux-oss-cuda` active. Use the unmodified packaged model for the tensor tests. Run tests in separate processes because the engines have different module namespaces and dependencies.

请在 `Code` 中激活 `linux-oss-check` 或 `linux-oss-cuda`。张量测试使用原始发布包。两个架构的内部模块名及依赖不同，各测试应分进程运行。

```bash
export SKYDIVE_MODEL="$(cd ../Model && pwd -P)"
python serve.py --arch oss --check
python tests/test_oss.py
python tests/test_protocol.py --arch oss
python tests/test_benchmarks.py
python tests/test_training_inputs.py --arch oss
python tests/check_oss_shards.py
python tests/check_oss_components.py
python oss/benchmarks/audio_desktop.py --check
python oss/benchmarks/parity.py --mode record --check
```

The default component test runs the real vision, streaming AuT, CAM++ and bridge weights on synthetic input and supplies artificial Thinker states. To run all 24 Thinker layers on CPU, allow at least 48 GiB free host RAM and run the command below. Its CPU reference multiplies one expert at a time inside the test. Tensor-parallel layout tests use tensor shapes without allocating the full model. These scripts do not start training, launch a service or control the desktop.

默认组件测试使用合成输入、真实视觉编码器、流式 AuT、CAM++ 和桥接权重，Thinker 状态为模拟值。以下完整模式会读取 24 层 Thinker，建议至少有 48 GiB 空闲主机内存。该测试在 CPU 上逐专家计算矩阵乘法。张量并行布局测试用真实形状模拟分片，不申请完整模型显存。这些命令不会启动训练、部署服务或控制桌面。

```bash
python tests/check_oss_components.py --full
```

## Internal offline checks · Internal 离线检查

Use the `linux-check` or `linux-cuda` environment. The protocol and argument tests use stand-ins for hardware operations. Without `SKYDIVE_PRIVATE_AUDIO`, the training input test checks that a missing private component is reported. On an authorized machine it also checks both trainer entry points.

使用 `linux-check` 或 `linux-cuda`。协议与参数测试用替身隔离硬件操作。未设置 `SKYDIVE_PRIVATE_AUDIO` 时，训练输入测试会检查缺少声学包是否给出明确提示。已授权且设置该变量时，会额外检查两个训练入口。

```bash
python internal/tests/test_arguments.py
python tests/test_protocol.py --arch internal
python tests/test_training_inputs.py --arch internal
```

## What was verified · 已核验项目

| Area / 范围 | Result / 结果 |
| --- | --- |
| Model / 模型 | Checked file hashes and indices. Compared exported bridge, acoustic and Thinker tensor bytes to source. / 检查文件哈希、索引及桥接、音频和 Thinker 导出前后的张量内容。 |
| Bridge / 桥接 | On a fixed two-slot CPU input, 68 source and release outputs matched elementwise across 418,832 values. This covers the adapter and auxiliary outputs for that input. / 固定两个听觉槽的 CPU 输入下，原实现与发布版的 68 项输出、418,832 个值逐项一致。范围限于该输入的适配器与辅助输出。 |
| Sharding / 分片 | Checked 10 supported TP and quantization layouts across all ranks, plus the eight-way frozen backbone layout. / 核对十种并行度与量化组合的全部分片，以及八路冻结主干结构。 |
| Linux | Rebuilt isolated environments, verified imports, compiled and loaded SM90 extensions with the CUDA 12.8 toolchain. / 在隔离环境核对包和导入，以 CUDA 12.8 编译并加载 SM90 扩展。 |
| Desktop / 桌面 | Parsed Swift, exercised eight portable tests with Linux compatibility adapters, checked both macOS library sets. Windows MSVC target passed Cargo checks and Clippy. Twenty-five Rust tests passed on Linux without GUI features. / Swift 语法和八项可移植测试通过，校验两种 Mac 动态库。Windows MSVC 目标通过 Cargo 和 Clippy 检查，Linux 上通过 25 项无界面 Rust 测试。 |

**Remaining validation on target hardware.** The release checks did not start optimization, run live multi-GPU decoding, sign or launch a native Mac app, or operate a Windows desktop. They establish component compatibility for the tested paths. End-to-end latency, control behavior and platform permissions still require a supervised run on the target system. See [desktop setup](DESKTOP.md).

**仍需在目标硬件确认。** 本次核查未启动训练或多卡在线解码，未在原生 Mac 上签名启动应用，也未控制 Windows 桌面。以上结果验证了所测组件的衔接。端到端延迟、实际控制行为和系统权限仍应在目标设备上有人看管地确认，详见[桌面部署](DESKTOP.md)。
