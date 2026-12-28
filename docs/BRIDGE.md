# Connecting the weights · 权重与桥接

Paths on this page are relative to `SKYDIVE_MODEL`, the root of one model repository. The standalone OSS distribution has `oss/` and `desktop/`. The combined public distribution adds `internal/`. Use the matching loader in `Code`. The two bridges share a 16-station design but have different acoustic inputs, target widths and injection layers. All layer numbers below start at zero.

下文路径均相对单个模型仓库根目录 `SKYDIVE_MODEL`。OSS 独立版包含 `oss/` 与 `desktop/`，公开合版另有 `internal/`。请使用 `Code` 中对应的加载器。两个架构都采用 16 个桥接位置，但声学输入、目标维度和注入层不同。以下层号均从零开始。

## Skydive-Neo-OSS · Full inference release / 完整推理权重

```text
16 kHz mono ─┬─ streaming AuT ───┬── Thinker layers 0…23 ──┐
             │                   └── multi-depth taps ─────┤
             └─ causal CAM++ ──────────────────────────────┤
                                                           ▼
                                            16 causal adapter stations
                                                           │
                               input + PLE projections and 16 layer links
                                                           │
JPEG ────────── Qwen4 vision ───────────────────────────────┤
                                                           ▼
                                         Qwen4-35B-A3B + native MTP
                                                           │
                                                     action / reply
```

| Path / 路径 | Contents / 包含内容 | Override / 参数 |
| --- | --- | --- |
| `oss/Skydive-Neo-OSS.safetensors` | 549 tensors for the learned bridge, including the duplex heads / 主桥接及双工头 | `--ckpt` |
| `oss/hearing/streaming-aut.safetensors` | 525 streaming encoder tensors / 流式音频编码器 | `--streaming-aut` |
| `oss/hearing/thinker/` | 7 shards, index, preprocessor config. 9,433 Qwen3-Omni tensors / 七片、索引及预处理配置 | `--thinker-dir` |
| `oss/hearing/campplus.bin` | Frozen CAM++ frame features / 冻结的说话人特征提取器 | `--cam-weights` |
| `oss/qwen4/` | Qwen4-35B-A3B, 33 original shards with 1,466 tensors, local tokenizer and processor / 语言、视觉、原生 MTP 及分词预处理 | `--qwen4-dir` |

1. **Listening.** Each 240 ms slot produces three 2,048-wide AuT frames. The 16 AuT taps use layers `1, 3, …, 31`. The 24-layer Thinker exposes `1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19, 20, 22, 23`. The top Thinker features (6,144), AuT output (6,144) and causal CAM++ (1,024) form a 13,312-wide input after normalization. The 16 stations use a causal path with long-term exponential moving averages. See `oss/engine/omni_hearing.py` and `causal_cam.py`.

   **听觉。** 每个 240 毫秒听觉槽对应三个 2,048 维的 AuT 帧。AuT 在奇数层提取 16 组特征，Thinker 在上列 16 层提取特征。顶层 Thinker、AuT 输出与因果 CAM++ 分别归一化后拼成 13,312 维输入。16 个处理位置采用带长期指数移动平均的因果路径。

2. **Injection.** `link_A_L_embed` and `link_A_L_ple` each project 2,304 → 256 → 2,048 at the designated listening positions. `link_A_L` uses rank 384 at the Qwen4 layers listed below. Preserve the 512-wide adapter state, inter-station path, order, learned gates, normalization and continuation embeddings. The loader derives the actual layout from the checkpoint. See `oss/engine/qwen4_model.py` and `tp_qwen4_mtp_engine.py`.

   **注入。** 两路入口投影在听觉位置执行 2,304 → 256 → 2,048 的映射。16 个层间桥接采用秩 384，分别接到下列 Qwen4 层。需保留 512 维适配器状态、层间连接、排列顺序、门控、归一化及连续语音嵌入。加载器从权重读取结构。

```text
station     0  1  2  3  4   5   6   7   8   9  10  11  12  13  14  15
Thinker     1  2  4  5  7   8  10  11  13  14  16  17  19  20  22  23
Qwen4       1  3  5  7 11  13  15  19  21  23  27  29  31  35  37  39
```

3. **Vision and generation.** The Qwen4 directory includes 333 vision tensors. The TP loader uses 1,130 language and draft tensors, including 28 native MTP entries. Three additional native `mtp.layers.0.self_attn.indexer.*` entries remain in the original shards and are unused by this engine. Quantization is a runtime choice. Preserve the original BF16 tables, 40 language layers, vision weights and local tokenizer together. The OSS launcher accepts `--mtp native`. No separate draft checkpoint is required.

   **视觉与生成。** Qwen4 目录含 333 个视觉张量。张量并行加载器读取 1,130 个语言与草稿张量，其中 28 个属于原生 MTP。三项当前引擎未调用的原生 indexer 参数仍保留在原始分片中。量化由运行参数选择。请一起保留 BF16 表、40 层语言权重、视觉权重和分词器。OSS 使用原生 MTP，无需另配蒸馏头。

4. **Deliberate omissions.** The Thinker export keeps the prefix embedding and layers 0–23 used by this path. Later layers and unrelated generation components are outside its interface. The streaming AuT is the separately supplied, merged encoder. It cannot be reconstructed from the Thinker prefix. Desktop ASR is optional for server inference and supplies local captions. The model receives waveform features directly. No optimizer or training examples are required.

   **未纳入的部分。** Thinker 只保留所需的前缀嵌入与第 0–23 层，后续层和其他生成组件不参与此路径。流式 AuT 已单独提供，不能由 Thinker 前缀还原。桌面端 ASR 提供本地字幕，后端通过波形特征理解语音。推理无需优化器状态或训练样本。

## Skydive-Neo-Internal · Partial release / 部分公开

**The combined public package excludes the entire private 15B acoustic bundle.** Its checkpoints support inspection and authorized use with files supplied separately. Public downloads alone cannot run the Internal speech path. Do not substitute the OSS Thinker, streaming AuT, ASR text or a generic embedding table.

**公开合版完全排除私有 15B 声学包。** 合版可用于检查内部架构的公开组件，完整运行须由已有授权的用户另行提供匹配文件。只下载公开文件无法运行 Internal 语音链路。OSS 的 Thinker、流式 AuT、字幕文本或通用嵌入表均无法替代。

| File / 文件 | Integration / 接入方式 |
| --- | --- |
| `internal/Skydive-Neo-Internal.safetensors` | All 455 bridge tensors. Includes `link_R_A`, `tower_A`, `link_A_L`, input projection and auxiliary heads. / 完整保留桥接、适配器及辅助头。 |
| `internal/vlm/layer_00.safetensors` … `layer_63.safetensors` | Q8 language layers read directly by the layer loader. Retain all scales and auxiliary tensors. / 语言层由加载器逐层读取，保留尺度和辅助张量。 |
| `internal/vlm/vision.safetensors` | 333 vision tensors / 视觉编码器。 |
| `internal/vlm/embed_norm_head.safetensors` | Shared embedding, normalization, LM head and 15 native MTP tensors. The index covers this file and vision. / 共享嵌入、归一化、输出头和原生 MTP。索引覆盖本文件与视觉权重。 |
| `internal/Skydive-Neo-Internal-MTP.safetensors` | Optional 15-tensor distilled head selected by `--mtp distilled`. Use one draft head at a time. / 通过参数选择的可选蒸馏头，两种草稿头择一。 |

The Skydive-4T loader expects the original private acoustic directory outside the public tree. It needs a compatible AuT, its adapter, 36-layer acoustic trunk, the original fixed prompt rows and token mapping, matching configs, shard index and numbered shards. The default CAM++ path is `$SKYDIVE_PRIVATE_AUDIO/campplus.bin`. The public `oss/hearing/campplus.bin` has the same content and can be selected explicitly. This supplies only the speaker features.

Skydive-4T 加载器需要位于公开目录之外的原配声学目录。目录中须有匹配的 AuT、投影、36 层声学主干、原始固定提示嵌入及映射、配置、索引和全部对应分片。CAM++ 默认从私有目录读取。合版中 `oss/hearing/campplus.bin` 内容一致，可显式传入。该文件只能补齐说话人特征。

The audio features at layers 20–35 feed 16 causal audio stations through `link_R_A`. The input projection maps 2,304 → 192 → 5,120. The 16 `link_A_L` stations inject at language layers `3, 7, …, 63`. Keep the listen-slot mask, prompt order and original neutral and continuation embeddings. See `internal/engine/bridges_skydive.py`, `backbone_15b.py` and `internal/server/duplex_gui_harness_tp2.py`.

第 20–35 层的声学特征经 `link_R_A` 接入 16 个因果音频处理位置。入口投影为 2,304 → 192 → 5,120，层间连接对应第 `3、7、…、63` 层。须保留听觉槽位掩码、提示顺序、中性嵌入及连续语音嵌入。

```bash
# From Code, using the combined public repository
python verify.py --arch all --quick
# Only on an authorized host with the separate private directory already set
python serve.py --arch internal --audio-dir "$SKYDIVE_PRIVATE_AUDIO" --mtp native --check
python serve.py --arch internal --audio-dir "$SKYDIVE_PRIVATE_AUDIO" --mtp distilled --check
```

A successful `verify.py --arch internal` validates the **public subset**. The `serve.py --arch internal --check` preflight separately requires the external audio bundle. With only public files, that second check is expected to stop. For complete public deployment use `--arch oss`.

`verify.py --arch internal` 通过只表示**公开子集**完整。`serve.py --arch internal --check` 还检查外部声学包。仅有公开权重时，后者会按设计停止。完全依靠公开文件部署请选择 `--arch oss`。
