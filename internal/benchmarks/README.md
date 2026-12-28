# Internal replay and simulators · Internal 回放与模拟器

Skydive-12 and Skydive-Real-20 use [synthetic desktop and speech fixtures](assets/README.md). These are controlled scenarios. OSWorld uses a separate environment and scoring procedure. Install Noto Sans CJK on Linux for consistent Chinese rendering. Use a fresh output directory for each run.

Skydive-12 和 Skydive-Real-20 使用[合成桌面与语音输入](assets/README.md)，属于受控场景。OSWorld 使用独立环境与评分流程。在 Linux 上建议安装 Noto Sans CJK 字体以稳定中文渲染效果。每次回放请使用新输出目录。

## Simulated inputs · 模拟输入

From `Code`, use `python internal/benchmarks/build_skydive_real_20.py --out-dir runs/scenarios` to write the 20 scenario definitions and speech manifest. The builder does not generate sound. The packaged recordings are ready to use. Use `--bench-json` and `--wav-dir` on replay tools to change the input locations.

从 `Code` 使用以上命令可输出 20 个场景和语音清单。脚本不合成声音，随包录音可直接使用。回放时可通过 `--bench-json` 及 `--wav-dir` 指定输入位置。

## Internal GPU replay · Internal GPU 回放

The combined public model, a separately authorized audio directory and `linux-cuda` are needed. The first command checks the shared service paths. The second runs one simulated scenario on eight devices with native MTP. To use the distilled draft head, change `--mtp-ckpt` to `"$SKYDIVE_MODEL/internal/Skydive-Neo-Internal-MTP.safetensors"`. The streaming replay uses the Mac client's timing on Linux.

需准备合版模型、独立授权的声学目录和 `linux-cuda` 环境。首条命令检查公共路径，第二条用原生 MTP 在八张卡上执行一个模拟场景。蒸馏模式请将 `--mtp-ckpt` 换成上面的蒸馏文件。流式回放在 Linux 上复用 Mac 客户端节奏。

```bash
python serve.py --arch internal --audio-dir "$SKYDIVE_PRIVATE_AUDIO" --check
python -m torch.distributed.run --standalone --nproc-per-node 8 \
  internal/benchmarks/run_mac_tp8_bench_and_eval.py \
  --model-dir "$SKYDIVE_MODEL" --audio-dir "$SKYDIVE_PRIVATE_AUDIO" \
  --mtp-ckpt "$SKYDIVE_MODEL/internal/vlm" --protocol v3 --mtp-draft-k 6 \
  --use-p2p-engine --thinking-mode thinking --thinking-effort medium \
  --thinking-budget 200 --limit 1 --out-dir runs/real20-native
```

Use `--help` on `run_skydive_bench_12.py`, `run_skydive_bench_12_tp2.py` and `run_skydive_real_20_tp2.py` for single-device and two-rank options. Select the provided main bridge with the `v3` protocol. The eight-rank P2P microbenchmark needs compatible peer access.

单卡与双路脚本的参数可通过 `--help` 查看。使用本版主桥接时选 `v3` 协议。八路 P2P 微测试需设备支持相应的对等访问。

## Live browser test and OSWorld · 实机浏览器与 OSWorld

`run_mac_live_voice_e2e.py --help` describes the optional Mac test. `--live` opens a real browser, controls input, records the screen and writes local files. Use only on an isolated test desktop with the [legacy client](../mac_client/README.md) and a trusted server. It uses system speech synthesis and the local test page.

`run_mac_live_voice_e2e.py --help` 可查看选项。`--live` 会打开真实浏览器、控制键鼠、截屏并保存本地文件。请仅在隔离测试桌面上使用[原版客户端](../mac_client/README.md)及可信后端。测试使用系统语音合成和本地页面。

The model-side OSWorld voice adapter is in [duplex_gui_harness.py](../server/duplex_gui_harness.py). Use `--osworld-manifest` with JSONL fields `task_id`, `text` and optional `lang`, and `--osworld-wav-dir` with 16 kHz mono clips named `<task_id>.wav`. Check each match in `--audit-jsonl`. The adapter expects `Instruction: …`, a blank line and `Previous actions: …`. Provide your own authorized tasks, speech, environment, controller and evaluator.

OSWorld 模型侧语音适配器位于上述文件。清单逐行填写 `task_id`、`text` 和可选 `lang`，语音目录提供以任务编号命名的 16 kHz 单声道文件。首条指令应按上面的格式组织，中间留空行。请通过审计输出核对任务和语音匹配。任务、语音、运行环境、控制器和评分器需自行准备并取得所需授权。

[Skydive-Neo](../../README.md) · [Related guide · 相关指南](../../docs/CHECKS.md) · [License notices · 许可声明](../../LICENSES.md)
