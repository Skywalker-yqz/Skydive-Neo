# Internal adaptation · Internal 微调

**Requires separate authorization and the original acoustic bundle.** This directory preserves the Skydive-4T bridge and MTP trainers. Use the matching [Internal architecture](../README.md) and [component paths](../../docs/BRIDGE.md). The public model subset alone is insufficient. Public OSS adaptation is described [here](../../oss/training/README.md).

**需要独立授权和原配声学组件。** 本目录保留 Skydive-4T 桥接与 MTP 训练入口。请使用匹配的 [Internal 架构](../README.md)和[组件路径](../../docs/BRIDGE.md)。只有公开子集时无法启动本路径。OSS 的微调步骤见[单独说明](../../oss/training/README.md)。

## Local data format · 本地输入格式

Set `DATA` to your local folder. It must contain a nonempty UTF-8 `train.jsonl`. Optional validation files use the same format. Both training and validation resolve relative paths from the directory passed to `--dataset-dir`. Each spoken user turn needs a mono 16 kHz WAV and aligned text. Optional observations can use Pillow-readable screenshots. The following shows the schema. No training media or input lists are included.

设置 `DATA` 指向本地文件夹，其中必须有非空的 UTF-8 `train.jsonl`。可选验证文件沿用相同格式。训练和验证的相对媒体路径均以 `--dataset-dir` 为基准。每个语音轮次需要 16 kHz 单声道 WAV 和对齐文本。图像可选，须能用 Pillow 读取。下例只展示字段，本包不附训练媒体或训练清单。

```json
{"system":"Reply briefly.","turns":[{"role":"user","wav":"example.wav","audio_text":"Describe this screen.","images":["screen.png"]},{"role":"assistant","body":"A blank screen."}]}
```

Use `role=user_text` for additional text, `role=tool_response` with `text` or `images` for observations and `role=assistant` with `body` for the target. For action targets keep the syntax consistent with `internal/engine/prompts.py`.

补充文字用 `user_text`，观察用 `tool_response` 和相应的文字或图片，监督目标用 `assistant` 的 `body`。动作语法请与 `internal/engine/prompts.py` 一致。

## Check arguments · 参数预检

Set `SKYDIVE_MODEL` and `SKYDIVE_PRIVATE_AUDIO` and run these commands from `Code`. `--check` validates model paths, critical component headers, trainer arguments and file presence. It does not run a training step or decode every media file.

设置 `SKYDIVE_MODEL` 和 `SKYDIVE_PRIVATE_AUDIO` 后，在 `Code` 根目录运行。`--check` 核查模型路径、关键组件头部、训练参数和文件存在性，不启动训练，也不逐项解码媒体。

```bash
python train.py --arch internal --task bridge --dataset-dir "$DATA" \
  --val-jsonl "$DATA/val.jsonl" --out-dir "$HOME/skydive-runs/bridge" --check
python train.py --arch internal --task mtp --dataset-dir "$DATA" \
  --val-jsonl "$DATA/val.jsonl" --out-dir "$HOME/skydive-runs/mtp" --check
```

## Run adaptation · 启动微调

The following commands start real jobs using `linux-cuda`. The bridge trainer defaults to the released bridge for both `--hotstart-ckpt` and `--ref-adapter-ckpt`. The input embedding bridge has rank 192. Use `--freeze-adapter` or `--unfreeze-adapter` and `--adapter-lr-scale` to control causal adapter updates. For MTP, `--frozen-bridges-ckpt` selects the fixed bridge and `--mtp-hotstart` selects a native directory or a distilled file. Specify your new bridge explicitly if it should replace the released one.

以下命令使用 `linux-cuda` 启动真实作业。桥接初始化与适配器参考权重默认都使用发布版桥接，入口投影的秩为 192。可控制适配器是否更新及其学习率倍数。蒸馏头训练分别通过 `--frozen-bridges-ckpt` 和 `--mtp-hotstart` 选定固定桥接与草稿头起点。如需使用自己训练的桥接，请显式指定文件。

```bash
export TORCH_CUDA_ARCH_LIST=9.0
export MAX_JOBS=2
export SKYDIVE_CUDA_SHARED_DIR="$HOME/.cache/skydive-neo/internal-cuda"
torchrun --standalone --nproc-per-node=8 train.py --arch internal --task bridge \
  --dataset-dir "$DATA" --out-dir "$HOME/skydive-runs/bridge" --num-workers 0
torchrun --standalone --nproc-per-node=8 train.py --arch internal --task mtp \
  --dataset-dir "$DATA" --out-dir "$HOME/skydive-runs/mtp" --num-workers 0
```

Use separate output directories. The original trainers write `Skydive-Neo-<tag>.safetensors` and `Skydive-Neo-MTP-<tag>.safetensors`. Test selected files via `--ckpt` and `--mtp distilled --mtp-ckpt` on the Internal service. Keep private data, credentials, run logs and acoustic files outside the checkout.

两种训练任务使用独立目录。输出沿用原训练器的文件命名。通过 Internal 服务的 `--ckpt` 和 `--mtp distilled --mtp-ckpt` 检验新文件。私有数据、凭据、日志和声学包应保存在仓库之外。
