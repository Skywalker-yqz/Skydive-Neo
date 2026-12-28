"""Skydive-Neo-OSS bridge training and validation. Use local media and torchrun."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _sub in ("engine", "server", "training", "engine/_prim"):
    _base = str(_ROOT / _sub)
    if _base not in sys.path:
        sys.path.insert(0, _base)
import argparse
import datetime
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from safetensors import SafetensorError
from causal_cam import CausalCAMExtractor
from episodes import (
    LazyJsonlEpisodeList,
    LocalWavSource,
    PairedTeacherStudentBuilderQwen4,
    Stage1PackDataset,
    Stage2PackDataset,
    pack_paired_docs_cpu,
)
from hearing import UnifiedHearingRunner
from losses import (
    compute_paired_teacher_distill_loss,
    compute_student_only_packed_ce_loss,
)
from omni_hearing import OmniHearingBridges, compute_omni_duplex_loss
from operations import set_use_grouped_mm
from optimizer import (
    IntraNodeZeRO1AdamW,
    all_reduce_params_fp32_chunked,
    set_cosine_lr,
    setup_dist,
)
from qwen4_model import (
    FrozenQwen4Backbone,
    SkydiveNeoOSS,
    build_qwen4_omni_bridges,
    encode_patchified_images_qwen4_vit,
    inspect_qwen4_bridge_ckpt,
    load_frozen_qwen4_vit,
    load_qwen4_bridges_hotstart,
    save_qwen4_bridges_safetensors,
)
from settings import add_paths, check_paths, resolve_paths
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoTokenizer


def _id_collate_pack(x: Any) -> Any:
    return x


def selection_score(m: Dict[str, float]) -> float:
    return float(m["val_kl"])


def load_bridge(bridges, path):
    inspect_qwen4_bridge_ckpt(path)
    stats = load_qwen4_bridges_hotstart(bridges, path)
    if stats["skipped_shape"] or stats["loaded"] != stats["total_bridge_keys"]:
        raise ValueError(f"Incomplete bridge {path.name} {stats}")
    return stats


@torch.no_grad()
def evaluate_validation(
    suites: Dict[str, List[Dict[str, Any]]],
    *,
    hear_runner: UnifiedHearingRunner,
    vit: Any,
    av_model: SkydiveNeoOSS,
    lm_head_L: torch.Tensor,
    device: torch.device,
    world: int,
) -> Dict[str, float]:
    av_model.eval()
    out: Dict[str, float] = {}
    for tag, pks in suites.items():
        if not pks:
            continue
        kl_s = acc_s = cos_s = tok_s = 0.0
        for pk in pks:
            a_feats, _, _, _, _ = hear_runner.forward_pack(pk, allow_grad=False)
            vis_emb, _ = encode_patchified_images_qwen4_vit(
                vit, pk["patches"], pk["grids"], device=device, chunk_images=16
            )
            norm_T = av_model.forward_packed_128k(
                l_ids=pk["t_ids"],
                doc_ids_L=pk["doc_ids_T"],
                a_src_idx=None,
                a_station_feats=None,
                pos_3d_cpu=pk["pos_3d_T_cpu"],
                vis_embeds=vis_emb,
                station_ckpt=False,
            )
            norm_S = av_model.forward_packed_128k(
                l_ids=pk["s_ids"],
                doc_ids_L=pk["doc_ids_S"],
                a_src_idx=pk["a_src_idx"],
                a_station_feats=a_feats,
                pos_3d_cpu=pk["pos_3d_S_cpu"],
                vis_embeds=vis_emb,
                station_ckpt=False,
            )
            _, st = compute_paired_teacher_distill_loss(
                norm_S,
                norm_T,
                pk,
                lm_head_L,
                w_kl=1.0,
                w_asst_hid=0.5,
                w_anchor_hid=1.0,
                w_ce=0.0,
                chunk_size=1024,
            )
            n_t = max(1.0, float(st["n_kl_tokens"]))
            kl_s += float(st["kl"]) * n_t
            acc_s += float(st["teacher_acc"]) * n_t
            cos_s += float(st["asst_cos"]) * n_t
            tok_s += n_t
        vec = torch.tensor([kl_s, acc_s, cos_s, tok_s], device=device, dtype=torch.float64)
        if dist.is_initialized() and world > 1:
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        den = max(1.0, float(vec[3].item()))
        if tag == "orig":
            out["val_kl"] = float(vec[0].item()) / den
            out["val_teacher_acc"] = float(vec[1].item()) / den
            out["val_asst_cos"] = float(vec[2].item()) / den
        else:
            out[f"val_{tag}_kl"] = float(vec[0].item()) / den
            out[f"val_{tag}_acc"] = float(vec[1].item()) / den
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    add_paths(ap, training=True)

    ap.add_argument("--stage", type=str, required=True, choices=("stage1", "stage2", "eval_only"))

    ap.add_argument(
        "--train-jsonl", type=Path, help="Local paired speech episodes, required for training"
    )
    ap.add_argument("--val-jsonl", type=Path, required=True, help="Held-out local episodes")
    ap.add_argument("--out-dir", type=Path, help="New output directory for this run")
    ap.add_argument(
        "--val-pack-size",
        type=int,
        default=8,
        help="Validation documents per rank, up to 128K combined tokens",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Restore latest periodic bridge and counters from --out-dir, without optimizer state",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Validate model paths, build one training and validation record on CPU and exit",
    )
    ap.add_argument("--check-all", action="store_true", help="Check every local row on CPU and exit")
    ap.add_argument("--plain-ckpt-stride", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5.6e-5)
    ap.add_argument("--warmup-steps", type=int, default=18)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--grad-clip", type=float, default=1.0)

    ap.add_argument(
        "--target-audio-hours", type=float, default=None, help="Optional stage1 stopping target"
    )
    ap.add_argument("--min-global-episodes", type=int, default=None, help="Optional stage2 target")
    ap.add_argument("--min-steps", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=280)

    ap.add_argument("--target-pack-tokens", type=int, default=12288)
    ap.add_argument("--max-pack-tokens", type=int, default=16384)
    ap.add_argument("--w-kl", type=float, default=1.0)
    ap.add_argument("--w-asst-hid", type=float, default=0.65)
    ap.add_argument("--w-anchor-hid", type=float, default=1.25)
    ap.add_argument("--w-ce", type=float, default=0.04)
    ap.add_argument("--w-duplex", type=float, default=0.35)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=35)
    ap.add_argument("--save-every", type=int, default=35)
    ap.add_argument("--eval-compare-ckpts", type=str, default="")
    ap.add_argument("--promote-winner-to", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args(argv)
    args.architecture = "Skydive-Neo-OSS"
    args.rank_al = 384
    args.check = args.check or args.check_all
    if args.max_pack_tokens > 131072 or args.target_pack_tokens > args.max_pack_tokens:
        ap.error("Expected target-pack-tokens <= max-pack-tokens <= 131072")
    for k in (
        "lr",
        "grad_clip",
        "grad_accum",
        "plain_ckpt_stride",
        "target_pack_tokens",
        "val_pack_size",
        "min_steps",
        "max_steps",
        "log_every",
        "eval_every",
        "save_every",
        "target_audio_hours",
        "min_global_episodes",
    ):
        v = getattr(args, k)
        if v is not None and (not math.isfinite(v) or v <= 0):
            ap.error(f"--{k.replace('_', '-')} must be positive")
    for k in (
        "seed",
        "w_kl",
        "w_asst_hid",
        "w_anchor_hid",
        "w_ce",
        "w_duplex",
        "warmup_steps",
        "num_workers",
    ):
        v = getattr(args, k)
        if not math.isfinite(v) or v < 0:
            ap.error(f"--{k.replace('_', '-')} must be nonnegative")
    if args.min_steps > args.max_steps:
        ap.error("--min-steps cannot exceed --max-steps")
    if args.stage == "eval_only":
        if args.resume or args.train_jsonl:
            ap.error("Use --val-jsonl and --ckpt or --eval-compare-ckpts for eval_only")
    elif args.eval_compare_ckpts or args.promote_winner_to:
        ap.error("Checkpoint comparison requires --stage eval_only")
    elif not args.train_jsonl or not args.out_dir:
        ap.error("Training needs --train-jsonl and --out-dir")
    if args.resume and args.ckpt:
        ap.error("Choose --resume or --init-ckpt")
    if args.eval_compare_ckpts and args.ckpt:
        ap.error("Choose --eval-compare-ckpts or --ckpt")
    if args.stage == "stage1" and args.min_global_episodes is not None:
        ap.error("--min-global-episodes is a stage2 stopping condition")
    if args.stage == "stage2" and args.target_audio_hours is not None:
        ap.error("--target-audio-hours is a stage1 stopping condition")
    args.init_ckpt = args.ckpt
    resolve_paths(args)
    if args.init_ckpt is not None:
        args.init_ckpt = args.ckpt
    args.candidates = []
    if args.stage == "eval_only":
        args.candidates = (
            [
                Path(f.strip()).expanduser().resolve()
                for f in args.eval_compare_ckpts.split(",")
                if f.strip()
            ]
            if args.eval_compare_ckpts
            else [args.ckpt]
        )
        if not args.candidates:
            ap.error("Expected one or more bridge files")
    try:
        check_paths(args, require_bridge=False)
        for b in args.candidates or ([args.init_ckpt] if args.init_ckpt else []):
            inspect_qwen4_bridge_ckpt(b)
        for p in [args.val_jsonl, args.train_jsonl]:
            if p is not None and (not p.is_file() or not p.stat().st_size):
                raise ValueError(f"Missing or empty local input {p}")
        if args.out_dir and args.stage != "eval_only":
            if args.out_dir.exists() and not args.out_dir.is_dir():
                raise ValueError("Output must be a directory")
            matches = existing_steps(args)
            if matches and not args.resume:
                raise ValueError("Output has step checkpoints, use --resume or choose a fresh --out-dir")
            if args.resume:
                if not matches:
                    raise ValueError("--resume requires a periodic checkpoint")
                inspect_qwen4_bridge_ckpt(matches[-1])
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, SafetensorError) as exc:
        ap.error(str(exc))
    return args


def existing_steps(args):
    prefix = f"{args.architecture}_{args.stage}_s"
    return sorted(
        (p for p in args.out_dir.glob(prefix + "*.safetensors") if p.stem[len(prefix) :].isdigit()),
        key=lambda p: int(p.stem[len(prefix) :]),
    )


def builder_for(args, tok, path):
    return PairedTeacherStudentBuilderQwen4(
        tok, LocalWavSource(path.parent), max_doc_tokens=args.max_pack_tokens, qwen4_native_protocol=True
    )


def check_inputs(args):
    tok = AutoTokenizer.from_pretrained(
        str(args.qwen4_dir), trust_remote_code=True, local_files_only=True
    )
    for file, validation in ((args.train_jsonl, False), (args.val_jsonl, True)):
        if file is None:
            continue
        rows = LazyJsonlEpisodeList(file)
        if not len(rows):
            raise ValueError("No episodes in " + str(file))
        workers = max(1, args.num_workers)
        if not validation and len(rows) < workers * int(os.environ.get("WORLD_SIZE", "1")):
            raise ValueError(
                "Need at least one training record per worker per rank. Reduce --num-workers or add examples."
            )
        builder = builder_for(args, tok, file)
        rng = random.Random(args.seed)
        validation_sizes = [0, 0]
        for i, row in enumerate(rows):
            doc = builder.build_doc(row, rng, is_eval=validation)
            if doc is None:
                raise ValueError(f"Unusable record {i + 1} in {file.name}")
            if validation and i < args.val_pack_size * int(os.environ.get("WORLD_SIZE", "1")):
                world = int(os.environ.get("WORLD_SIZE", "1"))
                rank = int(os.environ.get("RANK", "0"))
                if i % world == rank:
                    for j, name in enumerate(("s_ids", "t_ids")):
                        validation_sizes[j] += len(doc[name])
                    if max(validation_sizes) > 131072:
                        raise ValueError("Validation pack too large, reduce --val-pack-size")
            pk = pack_paired_docs_cpu([doc])
            if int(pk["n_docs"]) != 1 or not len(pk["wavs"]):
                raise ValueError("Invalid pack")
            if not args.check_all:
                break
        print(f"{file.name} OK ({i + 1}/{len(rows)} checked)")
    print("Skydive-Neo-OSS inputs and arguments OK")


def main():
    args = parse_args()
    if args.check:
        try:
            check_inputs(args)
        except (ValueError, OSError, KeyError, TypeError, RuntimeError, IndexError, EOFError) as exc:
            print(f"Training input check failed: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Skydive-Neo training requires CUDA. Use --check for CPU validation.")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    if int(os.environ.get("WORLD_SIZE", "1")) > 8 and int(os.environ["WORLD_SIZE"]) % 8:
        raise ValueError("Use complete groups of eight workers for multi-node sharding")

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
        torch.cuda.set_device(local_rank)
        dev = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(
            backend="nccl",
            timeout=datetime.timedelta(minutes=12),
            device_id=dev,
        )
        shard_group = None
    else:
        rank, world, local_rank, dev, shard_group = setup_dist()
    torch.cuda.set_device(dev)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    if (
        dist.is_initialized()
        and world >= 8
        and (shard_group is None or dist.get_world_size(shard_group) > 8)
    ):
        for _g0 in range(0, world, 8):
            _ranks = list(range(_g0, min(world, _g0 + 8)))
            if len(_ranks) == 8:
                _grp = dist.new_group(ranks=_ranks)
                if rank in _ranks:
                    shard_group = _grp
    set_use_grouped_mm(True)

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    tok_qwen4 = AutoTokenizer.from_pretrained(
        str(args.qwen4_dir), trust_remote_code=True, local_files_only=True
    )
    backbone_qwen4 = FrozenQwen4Backbone(args.qwen4_dir, device=dev, shard_group=shard_group)
    vit = load_frozen_qwen4_vit(args.qwen4_dir, device=dev)
    cam_ext = CausalCAMExtractor(weights_path=args.cam_weights, device=dev)
    hash_q4 = backbone_qwen4.frozen_hash()

    bridges = build_qwen4_omni_bridges(
        rank_al=args.rank_al, ple_embed_rank=256, device=dev, dtype=torch.bfloat16
    )

    resume_step = 0
    resume_cum_hours = 0.0
    resume_cum_docs = 0

    existing_step_ckpts = existing_steps(args) if args.resume else []

    if existing_step_ckpts and args.stage in ("stage1", "stage2"):
        from safetensors import safe_open as _resume_safe_open

        latest_ckpt = existing_step_ckpts[-1]
        st_res = load_bridge(bridges, latest_ckpt)
        with _resume_safe_open(str(latest_ckpt), framework="pt", device="cpu") as _rsf:
            _rmd = _rsf.metadata() or {}
            resume_step = int(_rmd.get("step", "0") or 0)
            resume_cum_hours = float(_rmd.get("cum_hrs", "0.0") or 0.0)
            resume_cum_docs = int(_rmd.get("cum_docs", "0") or 0)
        if rank == 0:
            print(
                f"[AUTO-RESUME {args.architecture} {args.stage}] Loaded {st_res} from {latest_ckpt.name} "
                f"(step={resume_step}, cum_hrs={resume_cum_hours:.2f}h, cum_docs={resume_cum_docs})",
                flush=True,
            )
    elif args.init_ckpt is not None:
        st_ld = load_bridge(bridges, args.init_ckpt)
        if rank == 0:
            print(f"[INIT-LOAD {args.architecture}] Loaded {st_ld} from {args.init_ckpt}", flush=True)
    av_model = SkydiveNeoOSS(backbone_qwen4=backbone_qwen4, bridges=bridges, vit=vit, device=dev)
    av_model.plain_ckpt_stride = int(args.plain_ckpt_stride)  # type: ignore[attr-defined]
    n_trainable, n_frozen_br = av_model.freeze_all_except_bridges()

    hear_runner = UnifiedHearingRunner(
        av_model=av_model,
        cam_ext=cam_ext,
        device=dev,
        shard_group=shard_group,
        qwen3_omni_dir=args.thinker_dir,
        streaming_aut_ckpt=args.streaming_aut,
    )
    val_builder = builder_for(args, tok_qwen4, args.val_jsonl)
    val_rng = random.Random(args.seed + 777)
    rows = LazyJsonlEpisodeList(args.val_jsonl)
    if not len(rows):
        raise ValueError("No validation episodes")
    indices = list(range(rank, len(rows), world)[: args.val_pack_size]) or [rank % len(rows)]
    docs = [val_builder.build_doc(rows[i], rng=val_rng, is_eval=True) for i in indices]
    if any(d is None for d in docs):
        raise ValueError("Unusable validation record, run --check-all")
    if max(sum(len(d[k]) for d in docs) for k in ("s_ids", "t_ids")) > 131072:
        raise ValueError("Validation pack too large, reduce --val-pack-size")
    val_suites = {"orig": [pack_paired_docs_cpu(docs)]}
    if args.stage == "eval_only":
        cands = args.candidates

        best_p: Optional[Path] = None
        best_sc = 1e9
        best_m: Dict[str, float] = {}
        for cp in cands:
            load_bridge(bridges, cp)
            if dist.is_initialized():
                for p in bridges.parameters():
                    dist.broadcast(p.data, src=0)
                dist.barrier()
            vm = evaluate_validation(
                val_suites,
                hear_runner=hear_runner,
                vit=vit,
                av_model=av_model,
                lm_head_L=backbone_qwen4.lm_head_L,
                device=dev,
                world=world,
            )
            sc = selection_score(vm)
            if rank == 0:
                print(
                    f"[EVAL-COMPARE {args.architecture}] {cp.name} -> sel={sc:.4f} | { {k: round(v, 4) for k, v in vm.items()} }",
                    flush=True,
                )
            if sc < best_sc:
                best_sc, best_p, best_m = sc, cp, vm
        if rank == 0 and best_p is not None and args.promote_winner_to is not None:
            args.promote_winner_to.parent.mkdir(parents=True, exist_ok=True)
            if best_p.resolve() != args.promote_winner_to.resolve():
                shutil.copy2(str(best_p), str(args.promote_winner_to))
            (args.promote_winner_to.parent / "winner_eval.json").write_text(
                json.dumps(
                    {
                        "architecture": args.architecture,
                        "winner": best_p.name,
                        "sel_score": round(best_sc, 5),
                        "metrics": best_m,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(
                f"[PROMOTE-WINNER {args.architecture}] {best_p} (sel={best_sc:.4f}) -> {args.promote_winner_to}",
                flush=True,
            )
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        return
    main_params: List[torch.nn.Parameter] = []
    nodecay_1d_params: List[torch.nn.Parameter] = []
    neutral_params: List[torch.nn.Parameter] = []
    for nm, p in bridges.named_parameters():
        if not p.requires_grad:
            continue
        if nm in ("neutral_emb_L", "audio_cont_emb_L"):
            neutral_params.append(p)
        elif p.ndim <= 1:
            nodecay_1d_params.append(p)
        else:
            main_params.append(p)

    trainable_params = main_params + nodecay_1d_params + neutral_params

    param_groups: List[Dict[str, Any]] = [
        {"params": main_params, "lr": args.lr, "weight_decay": 0.01, "lr_scale": 1.0}
    ]
    if nodecay_1d_params:
        param_groups.append(
            {"params": nodecay_1d_params, "lr": args.lr, "weight_decay": 0.0, "lr_scale": 1.0}
        )
    if neutral_params:
        neut_sc = 0.15
        param_groups.append(
            {"params": neutral_params, "lr": args.lr * neut_sc, "weight_decay": 0.0, "lr_scale": neut_sc}
        )
    opt = IntraNodeZeRO1AdamW(param_groups, shard_group=shard_group)

    if rank == 0:
        print(
            f"[START {args.architecture} {args.stage}] world={world} trainable={n_trainable / 1e6:.2f}M "
            f"lr={args.lr} grad_accum={args.grad_accum} plain_ckpt_stride={args.plain_ckpt_stride}",
            flush=True,
        )

    train_builder = builder_for(args, tok_qwen4, args.train_jsonl)
    train_recs = LazyJsonlEpisodeList(args.train_jsonl)
    if len(train_recs) < world * max(1, args.num_workers):
        raise ValueError("Need at least one training record per worker per rank")

    if args.stage == "stage1":
        s1_start_frac = (
            min(0.95, float(resume_cum_docs) / float(max(1, len(train_recs))))
            if resume_cum_docs > 0
            else 0.0
        )
        ds_train: IterableDataset = Stage1PackDataset(
            train_recs,
            train_builder,
            rank=rank,
            world=world,
            start_fraction=s1_start_frac,
            target_pack_tokens=args.target_pack_tokens,
            max_pack_tokens=args.max_pack_tokens,
            seed=args.seed + 101 + resume_step,
        )
    else:
        ds_train = Stage2PackDataset(
            train_recs,
            train_builder,
            rank=rank,
            world=world,
            target_pack_tokens=args.target_pack_tokens,
            max_pack_tokens=args.max_pack_tokens,
            seed=args.seed + 202,
        )
    dl = iter(
        DataLoader(
            ds_train,
            batch_size=None,
            collate_fn=_id_collate_pack,
            num_workers=args.num_workers,
            prefetch_factor=3 if args.num_workers else None,
            persistent_workers=args.num_workers > 0,
        )
    )

    def _save(tag: str, st_i: int, extra: Optional[Dict[str, Any]] = None) -> None:
        if rank != 0:
            return
        md = {
            "architecture": args.architecture,
            "stage": args.stage,
            "step": str(st_i),
            "qwen4_native_protocol": "1",
            "caption_system_gate": "1",
            **(extra or {}),
        }
        fp = args.out_dir / f"{args.architecture}_{args.stage}_{tag}.safetensors"
        save_qwen4_bridges_safetensors(bridges, fp, extra_meta=md)
        print(f"[SAVE {args.architecture} {args.stage}] {fp}", flush=True)

    v0 = evaluate_validation(
        val_suites,
        hear_runner=hear_runner,
        vit=vit,
        av_model=av_model,
        lm_head_L=backbone_qwen4.lm_head_L,
        device=dev,
        world=world,
    )
    best_sel = selection_score(v0) if (args.stage == "stage2" or resume_step > 0) else 1e9
    if rank == 0:
        print(
            f"[VAL step={resume_step} {args.architecture} {args.stage}] sel={selection_score(v0):.4f} | { {k: round(v, 4) for k, v in v0.items()} }",
            flush=True,
        )

    metrics_p = args.out_dir / f"metrics_{args.architecture}_{args.stage}.jsonl"
    cum_hours = float(resume_cum_hours)
    cum_docs = int(resume_cum_docs)
    step = int(resume_step)
    nan_skips = 0
    t_run0 = time.perf_counter()
    hrs_at_run0 = cum_hours
    av_model.train()

    while step < args.max_steps:
        if (
            args.stage == "stage1"
            and args.target_audio_hours is not None
            and step >= args.min_steps
            and cum_hours >= args.target_audio_hours
        ):
            break
        if (
            args.stage == "stage2"
            and args.min_global_episodes is not None
            and step >= args.min_steps
            and cum_docs >= args.min_global_episodes
        ):
            break
        step += 1
        t0 = time.perf_counter()

        if args.stage == "stage1":
            prog = (
                min(1.0, cum_hours / max(1.0, args.target_audio_hours))
                if args.target_audio_hours is not None
                else step / args.max_steps
            )
            if step <= args.warmup_steps:
                cur_lr = args.lr * (float(step) / float(max(1, args.warmup_steps)))
            elif prog < 0.3333:
                cur_lr = args.lr
            else:
                decay_p = (prog - 0.3333) / 0.6667
                cur_lr = args.lr * (0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, decay_p))))
            if resume_step > 0 and (step - resume_step) <= 8:
                cur_lr *= float(step - resume_step) / 8.0
            for pg in opt.param_groups:
                pg["lr"] = cur_lr * float(pg.get("lr_scale", 1.0))
        else:
            est_s2_steps = (
                args.max_steps
                if args.min_global_episodes is None
                else (
                    max(
                        args.min_steps,
                        min(
                            args.max_steps,
                            int(
                                math.ceil(max(1, step - 1) * args.min_global_episodes / max(1, cum_docs))
                            ),
                        ),
                    )
                    if cum_docs > 0
                    else max(args.min_steps, 265)
                )
            )
            cur_lr = set_cosine_lr(opt, step, max(est_s2_steps, step), args.warmup_steps, args.lr)
            if resume_step > 0 and (step - resume_step) <= 8:
                cur_lr *= float(step - resume_step) / 8.0
            for pg in opt.param_groups:
                pg["lr"] = cur_lr * float(pg.get("lr_scale", 1.0))
        opt.zero_grad(set_to_none=True)

        t_data = t_gpu = 0.0
        loc_sec = 0.0
        loc_docs = loc_toks = 0
        ce_vals: List[float] = []
        kl_vals: List[float] = []
        acc_vals: List[float] = []
        dup_vals: List[float] = []

        for _mi in range(args.grad_accum):
            td0 = time.perf_counter()
            pk = next(dl)
            t_data += time.perf_counter() - td0

            tg0 = time.perf_counter()
            a_feats, a_heads_loss, g_val, dup_out, chunk_counts = hear_runner.forward_pack(
                pk, allow_grad=True
            )
            pmode = str(pk.get("pack_mode", "kl"))

            # Match teacher collectives within each shard group, including ranks with CE-only packs.
            need_t_t = torch.tensor([0 if pmode == "ce" else 1], device=dev, dtype=torch.int32)
            if dist.is_initialized() and shard_group is not None:
                dist.all_reduce(need_t_t, op=dist.ReduceOp.MAX, group=shard_group)
            any_kl_in_shard = bool(int(need_t_t.item()) > 0)

            if pmode == "ce":
                if any_kl_in_shard:
                    with torch.no_grad():
                        _d_len = min(8, int(pk["s_ids"].shape[-1]))
                        _ = av_model.forward_packed_128k(
                            l_ids=pk["s_ids"][:, :_d_len],
                            doc_ids_L=pk["doc_ids_S"][:, :_d_len],
                            a_src_idx=None,
                            a_station_feats=None,
                            pos_3d_cpu=pk["pos_3d_S_cpu"][..., :_d_len],
                            vis_embeds=None,
                            station_ckpt=False,
                        )
                vis_ce = (
                    encode_patchified_images_qwen4_vit(
                        vit, pk["patches"], pk["grids"], device=dev, chunk_images=16
                    )[0]
                    if pk.get("patches")
                    else None
                )
                norm_S = av_model.forward_packed_128k(
                    l_ids=pk["s_ids"],
                    doc_ids_L=pk["doc_ids_S"],
                    a_src_idx=pk["a_src_idx"],
                    a_station_feats=a_feats,
                    pos_3d_cpu=pk["pos_3d_S_cpu"],
                    vis_embeds=vis_ce,
                    station_ckpt=True,
                )
                loss, st_c = compute_student_only_packed_ce_loss(
                    norm_S, pk, backbone_qwen4.lm_head_L, chunk_size=1024
                )
                ce_vals.append(st_c["ce"])
                acc_vals.append(st_c["tok_acc"])
            else:
                vis_emb, _ = encode_patchified_images_qwen4_vit(
                    vit, pk["patches"], pk["grids"], device=dev, chunk_images=16
                )
                with torch.no_grad():
                    norm_T = av_model.forward_packed_128k(
                        l_ids=pk["t_ids"],
                        doc_ids_L=pk["doc_ids_T"],
                        a_src_idx=None,
                        a_station_feats=None,
                        pos_3d_cpu=pk["pos_3d_T_cpu"],
                        vis_embeds=vis_emb,
                        station_ckpt=False,
                    )
                norm_S = av_model.forward_packed_128k(
                    l_ids=pk["s_ids"],
                    doc_ids_L=pk["doc_ids_S"],
                    a_src_idx=pk["a_src_idx"],
                    a_station_feats=a_feats,
                    pos_3d_cpu=pk["pos_3d_S_cpu"],
                    vis_embeds=vis_emb,
                    station_ckpt=True,
                )
                eff_w_ce = args.w_ce if args.stage == "stage2" else 0.10
                loss, st_k = compute_paired_teacher_distill_loss(
                    norm_S,
                    norm_T,
                    pk,
                    backbone_qwen4.lm_head_L,
                    w_kl=args.w_kl,
                    w_asst_hid=args.w_asst_hid,
                    w_anchor_hid=args.w_anchor_hid,
                    w_ce=eff_w_ce,
                    chunk_size=1024,
                )
                kl_vals.append(st_k["kl"])
                acc_vals.append(st_k["teacher_acc"])
                del norm_T

            if args.w_duplex > 0.0:
                if dup_out is not None:
                    br_ns: OmniHearingBridges = av_model.bridges  # type: ignore[assignment]
                    d_loss, d_val = compute_omni_duplex_loss(
                        dup_out,
                        chunk_counts,
                        pk.get("is_speech_utts"),
                        brain_duplex_gate=br_ns.brain_duplex_gate,
                        norm_S=norm_S,
                        a_src_idx=pk["a_src_idx"],
                    )
                    loss = loss + float(args.w_duplex) * d_loss + a_heads_loss
                    dup_vals.append(d_val)

            loss = loss + (norm_S.sum() * 0.0) + (a_feats[0][0].sum() * 0.0 if a_feats else 0.0)
            (loss / float(args.grad_accum)).backward()
            loc_sec += float(pk.get("audio_sec", 0.0))
            loc_docs += int(pk["n_docs"])
            loc_toks += int(pk["n_tokens_S"])
            del loss, norm_S, a_feats, pk
            t_gpu += time.perf_counter() - tg0

        agg_vec = torch.tensor([loc_sec, float(loc_docs)], device=dev, dtype=torch.float64)
        if dist.is_initialized() and world > 1:
            dist.all_reduce(agg_vec, op=dist.ReduceOp.SUM)
            all_reduce_params_fp32_chunked(trainable_params, world)
        cum_hours += float(agg_vec[0].item()) / 3600.0
        cum_docs += int(agg_vec[1].item())

        gnorm = float(opt.step(max_grad_norm=args.grad_clip))
        if not math.isfinite(gnorm):
            nan_skips += 1
        dt = time.perf_counter() - t0

        is_done = (
            (
                args.stage == "stage1"
                and args.target_audio_hours is not None
                and step >= args.min_steps
                and cum_hours >= args.target_audio_hours
            )
            or (
                args.stage == "stage2"
                and args.min_global_episodes is not None
                and step >= args.min_steps
                and cum_docs >= args.min_global_episodes
            )
            or (step >= args.max_steps)
        )
        if rank == 0 and (step % args.log_every == 0 or step == 1 or is_done):
            el_m = max(1e-4, (time.perf_counter() - t_run0) / 60.0)
            rec_l = {
                "step": step,
                "architecture": args.architecture,
                "stage": args.stage,
                "cum_hrs": round(cum_hours, 2),
                "hrs_per_min": round((cum_hours - hrs_at_run0) / el_m, 1),
                "cum_docs": cum_docs,
                "ce": round(sum(ce_vals) / len(ce_vals), 4) if ce_vals else -1.0,
                "kl": round(sum(kl_vals) / len(kl_vals), 4) if kl_vals else -1.0,
                "acc": round(sum(acc_vals) / len(acc_vals), 4) if acc_vals else -1.0,
                "duplex_loss": round(sum(dup_vals) / len(dup_vals), 4) if dup_vals else 0.0,
                "gnorm": round(gnorm, 3) if math.isfinite(gnorm) else -1.0,
                "nan_skips": nan_skips,
                "lr": round(cur_lr, 7),
                "dt_s": round(dt, 2),
                "t_data_s": round(t_data, 3),
                "gpu_busy_pct": round(100.0 * t_gpu / max(1e-4, dt), 1),
                "vram_gb": round(torch.cuda.max_memory_allocated(dev) / (1024**3), 1),
            }
            print(f"[TRAIN {args.architecture} {args.stage}] {rec_l}", flush=True)
            with metrics_p.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec_l) + "\n")

        if step % args.eval_every == 0 or is_done:
            vm = evaluate_validation(
                val_suites,
                hear_runner=hear_runner,
                vit=vit,
                av_model=av_model,
                lm_head_L=backbone_qwen4.lm_head_L,
                device=dev,
                world=world,
            )
            sc = selection_score(vm)
            if rank == 0:
                print(
                    f"[VAL {args.architecture} {args.stage} step={step} hrs={cum_hours:.1f}h docs={cum_docs}] "
                    f"sel={sc:.4f} (best={best_sel:.4f}) | { {k: round(v, 4) for k, v in vm.items()} }",
                    flush=True,
                )
                if sc < best_sel:
                    best_sel = sc
                    _save("best", step, {k: f"{v:.5f}" for k, v in vm.items()})
            av_model.train()

        if step % args.save_every == 0 or is_done:
            _save(f"s{step:04d}", step, {"cum_hrs": f"{cum_hours:.2f}", "cum_docs": str(cum_docs)})
            if is_done:
                _save("final", step, {"cum_hrs": f"{cum_hours:.2f}", "cum_docs": str(cum_docs)})

    hear_runner.verify_frozen_hash()
    assert backbone_qwen4.frozen_hash() == hash_q4, "Qwen4-35B-A3B mutated!"
    if rank == 0:
        print(
            f"[COMPLETE {args.architecture} {args.stage}] step={step} hrs={cum_hours:.2f}h docs={cum_docs} best_sel={best_sel:.4f}",
            flush=True,
        )
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
