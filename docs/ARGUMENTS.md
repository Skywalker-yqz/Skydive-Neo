# Command reference · 参数手册

Run in `Code` with the matching [environment](ENVIRONMENT.md) active. `--arch oss` is the default. The launcher selects one architecture per process. Use different terminal sessions, virtual environments, GPU sets, HTTP ports and rendezvous ports for concurrent services. Each engine has its own cache and loader.

进入 `Code` 并激活对应[运行环境](ENVIRONMENT.md)。默认 `--arch oss`。每个进程只加载一个架构。并行运行两个服务时，应分别使用不同终端、虚拟环境、GPU、HTTP 端口与分布式通信端口。两套引擎独立加载和缓存。

```bash
python serve.py --arch oss --help
python serve.py --arch internal --help
python train.py --arch oss --task bridge --help
python train.py --arch internal --task bridge --help
python train.py --arch internal --task mtp --help
python verify.py --help
```

## Model and process selection · 模型与进程

`--model-dir` takes precedence over `SKYDIVE_MODEL`. Its default is `Model` beside `Code`. The model directory is the parent of `oss/`, `desktop/` and, in the combined package, `internal/`. Individual component flags override only the specified paths. See [the bridge guide](BRIDGE.md) for the actual files. Use separate arguments and quote paths with spaces.

`--model-dir` 优先于 `SKYDIVE_MODEL`。默认使用 `Code` 旁的 `Model`。模型根目录下有 `oss/` 和 `desktop/`，合版另有 `internal/`。各组件路径可独立覆盖，文件说明见[桥接文档](BRIDGE.md)。参数名与值分开传递，有空格的路径请加引号。

| `serve.py` | OSS | Internal |
| --- | --- | --- |
| `--tp` | 2 by default, also 4 or 8 / 默认 2，可用 4 或 8 | 8 by default, also 2 or 4 / 默认 8，可用 2 或 4 |
| `--host` | `127.0.0.1` | `127.0.0.1` |
| `--port` | `18710` | `18086` |
| `--master-port` | `29782` | `29500`, or `MASTER_PORT` / 可由环境变量设置 |
| `--max-seq-len` | `131072`. Multiple of 4 in 4096…1048576 / 4 的倍数 | `131072`. Allow room for the system prompt, images and output / 预留系统提示、截图与输出空间 |
| `--protocol` | `v3`, `auto` | `v3`, `auto`, legacy `v1` or `v2` / 兼容旧协议 |
| `--mtp` | `native` | `native` or `distilled` / 原生或蒸馏 |
| `--mtp-draft-k` | 1…11, default 11 / 默认 11 | 1…7, TP2 defaults to 3, TP4/8 to 6 / 默认随并行度变化 |
| `--ckpt` | OSS bridge / OSS 桥接 | Internal bridge / Internal 桥接 |
| `--mtp-ckpt` | Optional alias for the same Qwen4 directory / 与 Qwen4 根目录相同 | Native directory or distilled file override / 原生目录或蒸馏文件 |
| `--disable-p2p` | Collective fallback / 通信回退 | Disables custom peer operations on the general engine / 通用引擎关闭自定义点对点算子 |
| `--use-p2p-engine` | Default / 默认 | Force the general engine for TP2 / 强制 TP2 走通用引擎 |

Use one of the following options at a time. `--check` validates paths and layout on the CPU. `--print-command` only prints the worker command and can show unresolved paths. `--precompile-only` needs the CUDA toolchain and builds the architecture's primary extensions. Additional kernels can still compile on first use. Launching without these options starts the service. The launcher handles `torchrun`. Keep the public HTTP port distinct from the distributed rendezvous port.

以下选项应单独使用。`--check` 在 CPU 上检查路径和结构。`--print-command` 仅打印工作进程命令，不能证明文件存在。`--precompile-only` 需 CUDA 工具链，预编译主要扩展，首次运行仍可能编译额外算子。省略以上选项将启动服务。启动器自行调用 `torchrun`。请为 HTTP 和分布式通信设置不同端口。

## OSS options · OSS 选项

| Parameter / 参数 | Default / 默认 | Effect / 作用 |
| --- | --- | --- |
| `--qwen4-dir` | `oss/qwen4` | Language, vision, tokenizer and draft weights / 语言、视觉、分词器和草稿头 |
| `--thinker-dir` | `oss/hearing/thinker` | Qwen3-Omni prefix / 声学前缀 |
| `--streaming-aut` | `oss/hearing/streaming-aut.safetensors` | Merged streaming encoder / 合并的流式编码器 |
| `--cam-weights` | `oss/hearing/campplus.bin` | Causal speaker model / 因果声纹模型 |
| `--quant` | `hybrid` | Runtime expert weight format / 运行时专家量化方式 |
| `--reserve-gb` | `10.5` | GPU memory reserved from the prefill cache / 预填充缓存之外预留的显存 |
| `--thinker-split` | `14` | On TP2, start the second device at this layer (0…24) / TP2 第二张卡从该层开始 |
| `--shm-dir` | `/dev/shm` | Local PLE shared-memory root / 本机 PLE 共享内存目录 |
| `--policy` | `Code/oss/Config/hot_harness.json` | Explicit JSON policy file / 交互策略文件 |

TP2 and TP4 accept `hybrid`, `int8`, `int4` and `bf16`. Hybrid keeps the full-attention, boundary and coupled layers on the INT8 path and uses INT4 elsewhere for the relevant experts. TP8 requires `bf16` or `int4` because an expert shard is 64 columns wide and the INT8 kernel expects groups of 128. Shape compatibility does not ensure the chosen context fits into VRAM. The relevant fallback variables are `QWEN4_MOE_QUANT`, `QWEN4_PREFILL_RESERVE_FREE_GB`, `QWEN4_THINKER24_SPLIT_LAYER`, `SKYDIVE_SHM_DIR` and `SKYDIVE_HOT_HARNESS_JSON`. Command-line values take priority.

TP2 和 TP4 可选上述四种模式。混合模式在全注意力层、边界层和接入桥接的层使用 INT8 路径，其余相关专家使用 INT4。TP8 时每个专家分片为 64 列，INT8 算子要求 128 列一组，因此只能选择 `bf16` 或 `int4`。通过形状检查仍需实测显存。命令行参数优先于上列环境变量。

```bash
python serve.py --arch oss --tp 2 --quant hybrid --check
python serve.py --arch oss --tp 4 --quant int4 --max-seq-len 32768 --print-command
python serve.py --arch oss --tp 8 --quant bf16 --check
```

## Internal options · Internal 选项

The public subset is under `internal/`. Set `SKYDIVE_PRIVATE_AUDIO` or pass `--audio-dir` on an authorized host. `--cam-weights` defaults to `campplus.bin` under the selected audio directory. `--vlm-dir` defaults to `internal/vlm`. `--vision-dir` follows `--vlm-dir`. With `--mtp native` the draft weights come from the VLM directory. With `--mtp distilled` they come from `internal/Skydive-Neo-Internal-MTP.safetensors`. An explicit `--mtp-ckpt` selects the provided path. The older single-architecture layout remains readable locally.

公开子集位于 `internal/`。在已获授权的主机设置 `SKYDIVE_PRIVATE_AUDIO` 或传入 `--audio-dir`。`--cam-weights` 默认读取声学目录内的 `campplus.bin`。`--vlm-dir` 默认使用 `internal/vlm`，`--vision-dir` 跟随该目录。原生 MTP 从视觉语言模型目录加载，蒸馏 MTP 从独立文件加载，`--mtp-ckpt` 可显式覆盖。旧版单架构目录仍能在本地读取。

```bash
python serve.py --arch internal --tp 2 --mtp native --audio-dir "$SKYDIVE_PRIVATE_AUDIO" --check
python serve.py --arch internal --tp 8 --mtp distilled --audio-dir "$SKYDIVE_PRIVATE_AUDIO" --check
```

## Training and local input · 训练及本地输入

Run `train.py` via `python` for checks. For actual optimization put distributed options **before** `train.py` and trainer options after it. OSS supports `--stage stage1`, `stage2` and `eval_only` with `--task bridge`. Internal supports `--task bridge` and `--task mtp` and needs the authorized audio bundle. Use `Code/oss/training/README.md` and `Code/internal/training/README.md` for the separate data contracts, stage controls and checkpoint names. Keep run outputs outside the release.

校验请直接用 `python` 运行 `train.py`。实际训练时，分布式选项放在 `train.py` **之前**，训练参数放在其后。OSS 使用 `--task bridge`，支持 `stage1`、`stage2` 和 `eval_only`。Internal 支持桥接或蒸馏头训练，需要独立授权的声学组件。两个训练子目录的说明列出了输入格式、阶段选项和权重命名。请将运行输出保存到发布目录之外。
