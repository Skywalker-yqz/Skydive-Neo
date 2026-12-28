# OSS simulator checks and numerical comparisons · OSS 模拟器及数值对照

Use the [shared synthetic fixtures](../../internal/benchmarks/assets/README.md). The two tools import the simulator from the Internal code directory. Running them against OSS uses only OSS weights. The local checks below require no service or desktop session. Run from `Code` in the OSS environment.

输入来自[共用合成场景](../../internal/benchmarks/assets/README.md)。两个工具引用 Internal 代码目录的模拟器，在 OSS 下仅使用 OSS 权重。以下本地检查无需启动服务或桌面会话。请在 OSS 环境中从 `Code` 根目录运行。

```bash
python oss/benchmarks/audio_desktop.py --check
python oss/benchmarks/parity.py --mode record --check
```

### Service replay · 服务回放

For a dedicated running OSS backend use `python oss/benchmarks/audio_desktop.py --url http://127.0.0.1:18710 --report runs/audio-desktop.json`. Use SSH forwarding for remote hosts. The simulator sends synthetic audio and screen frames and can change server session state. `--decode-target`, `--react-ms`, `--fold-ms` and `--compress-ms` are configurable test thresholds. The report describes this machine and run. It is separate from OSWorld scores.

仅在专用 OSS 后端就绪后使用上述命令。远端请通过 SSH 转发。回放发送合成语音和画面，可能改变服务会话状态。上述四个参数为可配置的测试阈值。报告反映该机器和该次运行情况，与 OSWorld 得分分开解读。

### Two-rank comparison · 双路数值对照

Use the OSS CUDA environment with two free devices. Record a BF16 reference first, then compare the other mode under the same settings. Only use reference files you produced or trust. Both commands below run GPU inference.

在 OSS CUDA 环境中预留两张设备。先生成 BF16 参考记录，再以相同设置对比其他模式。只使用自己生成或可信的参考文件。以下两条命令都将执行 GPU 推理。

```bash
torchrun --standalone --nproc-per-node=2 oss/benchmarks/parity.py \
  --mode record --quant bf16 --out runs/bf16-reference.pt
torchrun --standalone --nproc-per-node=2 oss/benchmarks/parity.py \
  --mode compare --quant hybrid --ref runs/bf16-reference.pt --report runs/parity.json
```

Keep the same model root and `--wav-dir` across runs. Inspect the reported token, action and text differences before interpreting a quantization result. Keep generated references and reports outside version control.

前后保持模型根目录和 `--wav-dir` 不变。解读量化结果前检查词元、动作与文本差异。参考文件及运行报告请保存在版本控制之外。

[Skydive-Neo](../../README.md) · [Related guide · 相关指南](../../docs/CHECKS.md) · [License notices · 许可声明](../../LICENSES.md)

## Optional JSON adapter · 独立 JSON 接口

[gui_adapter.py](gui_adapter.py) exposes the demo's original `/v1/chat/completions` and JSON duplex routes. It uses the [OSS engine](../engine/README.md). The native desktop apps use `serve.py` and its binary routes. Run one backend per GPU set.

此入口保留演示版本的 `/v1/chat/completions` 和 JSON 双工路由，使用 [OSS 引擎](../engine/README.md)。原生桌面应用使用 `serve.py` 的二进制路由。不同服务应分配独立的 GPU 组。

Prepare your own local UTF-8 JSONL and matching 16 kHz mono files. Each row has a unique `task_id`, unique `text` after whitespace normalization, and optional `lang`. The following sample requires `wav/example_1.wav`. Set `TASKS` to the directory containing the manifest and `wav/`. Treat all input, audit and capture files as private.

请自备本地 UTF-8 JSONL 及配套 16 kHz 单声道音频。每行包含唯一编号 `task_id`、空白归一化后仍唯一的 `text`，以及可选的 `lang`。下例需对应 `wav/example_1.wav`，将 `TASKS` 设为清单与 `wav/` 的上级目录。所有输入、审计和截图文件均请妥善保管。

```json
{"task_id":"example_1","text":"Describe this screen.","lang":"en"}
```

```bash
# Local input check, no server
python oss/benchmarks/gui_adapter.py --check --input-mode voice \
  --osworld-manifest "$TASKS/tasks.jsonl" --osworld-wav-dir "$TASKS/wav"

# Optional GPU service
torchrun --standalone --nproc-per-node=2 oss/benchmarks/gui_adapter.py \
  --input-mode voice --effort low --port 18080 --mtp-draft-k 3 \
  --osworld-manifest "$TASKS/tasks.jsonl" --osworld-wav-dir "$TASKS/wav" \
  --audit-jsonl runs/voice-audit.jsonl
```

In the first non-system message, send a single text part with `Instruction: Describe this screen.`, a blank line and `Previous actions: …`. Keep any image in a separate image part. Speech mode replaces the matched instruction with audio features. Unmatched voice requests fail. `--input-mode text` uses written instructions and does not require a speech manifest. For a clean comparison keep the same task IDs, observation format, step budget, history policy and tools. For GUI-only evaluation grant only `computer_use`. Log direct shell access as a separate condition.

首条非系统消息的文字部分写作 `Instruction: Describe this screen.`、空行、`Previous actions: …`，图片单独提供。语音模式将匹配到的指令替换为语音特征，无法匹配则拒绝请求。`--input-mode text` 使用文字指令，无需语音清单。比较时对齐任务编号、观察格式、步数、历史策略和工具权限。纯 GUI 仅授予 `computer_use`，可直接调用命令行的结果应单列。

The demo adapter provides `off`, `low` and `high` effort. It uses the demo history and cache implementation. A separate long-context evaluation ran with `xhigh` and a 4,096-token thinking budget. This demo cannot reproduce that protocol by changing one flag. The task environment, evaluator, official task files, speech conversions and orchestration are external. Use `--self-test` only on a GPU host to run the original synthetic self-test without an HTTP listener.

演示接口支持 `off`、`low`、`high`，采用演示版的历史和缓存实现。另一次长上下文评测采用 `xhigh` 和 4,096 个思考词元预算。仅修改一个参数无法在此接口复现该协议。任务环境、评分器、官方题目、转换后的语音和调度均需另备。`--self-test` 在 GPU 主机上运行原始合成自测，不监听 HTTP 端口。
