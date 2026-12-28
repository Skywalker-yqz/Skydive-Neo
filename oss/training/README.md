# OSS bridge training · OSS 桥接训练

Inference uses the released checkpoint directly. This directory preserves the two-stage Qwen4 bridge trainer, frozen hearing path, teacher and student token alignment, duplex heads, loss functions and optimizer. The public input interface accepts your own local files. It does not include training samples, a sampling recipe, remote storage adapters or optimizer state.

推理可直接使用发布的桥接权重。本目录保留 Qwen4 两阶段桥接训练、冻结听觉路径、师生词元对齐、双工头、损失及优化器。公开输入接口只接受用户自备的本地文件。训练样本、采样方案、远端存储适配及优化器状态均不随包提供。

## Inputs · 输入

Use UTF-8 JSON Lines with one object per nonempty line. Relative media paths resolve against the parent of **each JSONL file**. Supply a finite mono 16 kHz WAV for each spoken user turn. Optional images are read in order. Include an audio turn and at least one subsequent supervised assistant body. The following illustrates the schema. Supply your own matching media.

每个非空行存一个 UTF-8 JSON 对象。相对媒体路径以**各自 JSONL 文件的父目录**为基准。每个语音用户轮次提供 16 kHz 单声道 WAV，图像按列表顺序读取。至少需包含一个语音轮次及其后一个有监督目标的助手轮次。下例仅说明字段，请自备对应媒体。

```json
{"system":"Reply briefly.","loss_mode":"kl","turns":[{"role":"user","wav":"example.wav","audio_text":"Describe this screen.","images":["screen.png"]},{"role":"assistant","body":"A blank screen."}]}
```

| Field / 字段 | Meaning / 含义 |
| --- | --- |
| `loss_mode` | Specify `ce` or `kl` for stage 1. Stage 2 uses paired packs. / 第一阶段显式指定交叉熵或蒸馏，第二阶段使用配对样本。 |
| `role=user` | `wav` and aligned `audio_text`, optional `images`, `lang` and `is_speech`. / 语音、对应文本及可选图片、语言和语音标识。 |
| `role=user_text` | Additional `text` turn. / 附加文本轮次。 |
| `role=tool_response` | Observation with `text` or `images`. / 带文字或图片的观察。 |
| `role=assistant` | Target `body`. Optional `prefix` and `distill_weight`. / 目标正文及可选前缀和监督权重。 |
| `effort_mode` | Optional `off`, `low`, `high` or `xhigh`. / 可选的思考强度。 |

## Validate without optimization · 不启动训练的校验

Run in `Code` with the OSS environment. Set `DATA` to your input directory. The test generates disposable fixtures. `--check` builds one record per input file. `--check-all` checks all rows. Use that option before distributing the job. Long examples must fit `--max-pack-tokens` and a validation pack must fit the context. Reduce `--val-pack-size` when needed.

使用 OSS 环境，从 `Code` 根目录执行。将 `DATA` 设为本地输入目录。第一条测试会生成临时样本。`--check` 构建各文件的第一条记录，`--check-all` 检查全部行。建议在分布式运行前完整校验。单条样本不能超过最大打包长度，验证包须放得下上下文，必要时调小 `--val-pack-size`。

```bash
python tests/test_training_inputs.py --arch oss
python train.py --arch oss --stage stage1 \
  --train-jsonl "$DATA/train.jsonl" --val-jsonl "$DATA/val.jsonl" \
  --out-dir "$HOME/skydive-runs/stage1" --check-all
python train.py --arch oss --stage eval_only --val-jsonl "$DATA/val.jsonl" --check-all
```

## Training entry points · 实际训练入口

The commands below start GPU jobs. Use [the CUDA environment](../../docs/ENVIRONMENT.md) and a fresh output directory. The single-host example uses eight local processes. Have at least one usable training record per rank per loader worker. With `--num-workers 0` each rank loads its own inputs.

以下命令会启动 GPU 作业。按[环境指南](../../docs/ENVIRONMENT.md)准备 CUDA 并选用独立输出目录。示例采用单机八进程。每个进程的每个数据读取工作单元至少应分到一条可用输入。`--num-workers 0` 表示由各进程自行读取。

```bash
export TORCH_CUDA_ARCH_LIST=9.0
export MAX_JOBS=2
RUN="$HOME/skydive-runs"
torchrun --standalone --nproc-per-node=8 train.py --arch oss --stage stage1 \
  --train-jsonl "$DATA/train.jsonl" --val-jsonl "$DATA/val.jsonl" \
  --out-dir "$RUN/stage1" --num-workers 0

torchrun --standalone --nproc-per-node=8 train.py --arch oss --stage stage2 \
  --init-ckpt "$RUN/stage1/Skydive-Neo-OSS_stage1_final.safetensors" \
  --train-jsonl "$DATA/train.jsonl" --val-jsonl "$DATA/val.jsonl" \
  --out-dir "$RUN/stage2" --num-workers 0
```

- `--init-ckpt` loads an existing full bridge. Omitting it in a training stage initializes a new bridge. To adapt the distributed OSS checkpoint directly, pass `"$SKYDIVE_MODEL/oss/Skydive-Neo-OSS.safetensors"`. The frozen backbone, vision and hearing paths stay separate.
- `--resume` restores the most recent periodic `_sNNNN.safetensors` bridge and counters in the specified output directory. Optimizer moments and exact input cursor state are not restored. Use `--resume` and `--init-ckpt` separately.
- `--max-steps` is a hard cap. The first stage optionally uses `--target-audio-hours`. The second stage optionally uses `--min-global-episodes`. `--grad-accum`, `--lr`, `--warmup-steps`, `--eval-every` and `--save-every` control updates and persistence.
- `eval_only` uses the released bridge by default. Specify `--ckpt` or comma-separated `--eval-compare-ckpts` to select others. The comparison uses held-out KL. `--promote-winner-to` optionally copies the selected weights and writes a companion report. Choose a fresh path outside the model repository.

训练阶段不传 `--init-ckpt` 时新建桥接模块，也可显式指定上述 OSS 主权重作为起点。冻结主干、视觉与听觉路径另行加载。`--resume` 会恢复输出目录最新周期检查点和计数器，不恢复优化器动量或精确的数据位置，不能与初始化权重同时使用。最大步数为硬上限，两阶段分别支持音频时长或样本计数目标。学习率、预热、梯度累积及评估和保存频率均可传参。`eval_only` 默认验证发布桥接，可指定单个或多个检查点，按自备验证集的 KL 选择。若要复制优选权重，请使用模型仓库外的新路径。

To use a resulting bridge, pass its file to `python serve.py --arch oss --ckpt FILE --check` and run the [component checks](../../docs/CHECKS.md) before deploying it. Keep any new run files and local validation reports separate from this release.

使用新权重时，先显式传入 `--ckpt` 进行服务预检，再按[组件校验](../../docs/CHECKS.md)核对。新的训练文件与验证记录应独立存放。
