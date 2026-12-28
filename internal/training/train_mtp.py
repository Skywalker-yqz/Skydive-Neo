"""Train only the Skydive-Neo MTP head on local user-supplied sequences."""
from __future__ import annotations

# --- skydive_4t modular repo path bootstrap ---
import sys as _skydive_sys
from pathlib import Path as _SkydivePath
_SKYDIVE_REPO_ROOT = _SkydivePath(__file__).resolve().parents[1]
for _sub in ("engine", "engine/_prim", "server", "mac_client", "training", "benchmarks", "open-skydive/src"):
    _p = str(_SKYDIVE_REPO_ROOT / _sub)
    if _p not in _skydive_sys.path:
        _skydive_sys.path.insert(0, _p)
# ----------------------------------------------

import argparse
import math
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


import numpy as np
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoTokenizer

from aut import AcousticPromptTokenizer
from skydive_paths import parse_model_args
from aut import load_frozen_15b_audio_frontend  # noqa: E402
from backbone_15b import Frozen15BBackbone, set_use_grouped_mm  # noqa: E402
from backbone_27b import Frozen27BBackbone, set_use_fused_prim_ops  # noqa: E402
from optimizer import IntraNodeZeRO1AdamW, all_reduce_params_bf16_chunked  # noqa: E402
from bridges_skydive import SkydiveBridges  # noqa: E402
from causal_cam import CausalCAMExtractor  # noqa: E402
from model_4t_av_gui import (  # noqa: E402
    FourTowerAVGUIModel,
    build_varlen_mrope_3d_cpu,
    encode_patchified_images_vit,
    load_frozen_qwen38_vit,
    patch_15b_aut_block_sdpa,
)
from mtp_4t_av_gui import (  # noqa: E402
    Qwen38MTPHead,
    build_mtp_shifted_inputs_128k,
    compute_mtp_distill_and_ce_loss,
    extract_frozen_4t_features_128k,
)
from helpers import run_frozen_hearing_on_pack, set_cosine_lr  # noqa: E402
from train_bridge import LazyJsonlEpisodeList, LocalWavSource, PairedTeacherStudentBuilderV3  # noqa: E402
from helpers import (  # noqa: E402
    build_step2_chained_inputs,
    evaluate_mtp_validation,
    module_param_sha256,
)
from optimizer import setup_dist  # noqa: E402


def student_doc_to_mtp_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Convert `PairedTeacherStudentBuilderV3` student `<N>` doc into standard next-token MTP target layout."""
    s_ids: List[int] = doc["s_ids"]
    T_S = len(s_ids)
    tgts = [-100] * T_S
    wgts = [0.0] * T_S
    for pos_s, gt_tok, w_tok in zip(doc["kl_s"], doc["kl_gt"], doc["kl_w"]):
        if 0 <= pos_s < T_S and w_tok > 0.0:
            tgts[pos_s] = int(gt_tok)
            wgts[pos_s] = float(w_tok)
    return {
        "ids": s_ids,
        "tgts": tgts,
        "wgts": wgts,
        "a_src_local": doc["a_src_local"],
        "n_chunks": doc["n_chunks"],
        "wavs": doc["wavs"],
        "langs": doc["langs"],
        "patches": doc["patches"],
        "grids": doc["grids"],
    }


def pack_mtp_docs_cpu(docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    l_ids: List[int] = []
    l_tgts: List[int] = []
    l_wgts: List[float] = []
    doc_ids: List[int] = []
    a_src: List[int] = []
    wavs_all: List[np.ndarray] = []
    langs_all: List[str] = []
    patches_all: List[np.ndarray] = []
    grids_all: List[Tuple[int, int, int]] = []

    ck_base = 0
    for d_i, doc in enumerate(docs):
        n_tok = len(doc["ids"])
        l_ids.extend(doc["ids"])
        l_tgts.extend(doc["tgts"])
        l_wgts.extend(doc["wgts"])
        doc_ids.extend([d_i] * n_tok)
        a_src.extend([(x + ck_base if x >= 0 else -1) for x in doc["a_src_local"]])
        ck_base += int(doc["n_chunks"])
        wavs_all.extend(doc["wavs"])
        langs_all.extend(doc["langs"])
        patches_all.extend(doc["patches"])
        grids_all.extend(doc["grids"])

    pos_3d = build_varlen_mrope_3d_cpu(l_ids, doc_ids, grids_all)
    return {
        "l_ids": torch.tensor([l_ids], dtype=torch.long),
        "target_ids": torch.tensor([l_tgts], dtype=torch.long),
        "token_weights": torch.tensor([l_wgts], dtype=torch.float32),
        "doc_ids_L": torch.tensor([doc_ids], dtype=torch.long),
        "a_src_idx": torch.tensor([a_src], dtype=torch.long),
        "pos_3d_cpu": pos_3d,
        "wavs": wavs_all,
        "langs": langs_all,
        "patches": patches_all,
        "grids": grids_all,
        "n_docs": len(docs),
        "n_tokens": len(l_ids),
    }


class MTPStreamDataset(IterableDataset):
    def __init__(
        self,
        records: List[Dict[str, Any]],
        builder: PairedTeacherStudentBuilderV3,
        *,
        rank: int,
        world: int,
        target_pack_tokens: int = 16384,
        max_pack_tokens: int = 24576,
        max_docs_per_pack: int = 20,
        seed: int = 20261220,
    ) -> None:
        super().__init__()
        self.records = records[rank::world] or records
        self.builder = builder
        self.target_pack_tokens = int(target_pack_tokens)
        self.max_pack_tokens = int(max_pack_tokens)
        self.max_docs_per_pack = int(max_docs_per_pack)
        self.seed = int(seed) + rank * 131

    def __iter__(self):
        winfo = torch.utils.data.get_worker_info()
        wid = winfo.id if winfo is not None else 0
        nw = winfo.num_workers if winfo is not None else 1
        my_recs = self.records[wid::nw] or self.records
        rng = random.Random(self.seed + wid * 997)
        order = list(range(len(my_recs)))

        buf: List[Dict[str, Any]] = []
        buf_toks = 0
        while True:
            accepted = False
            rng.shuffle(order)
            for idx in order:
                raw_d = self.builder.build_doc(my_recs[idx], rng=rng, is_eval=False)
                if raw_d is None:
                    continue
                doc = student_doc_to_mtp_doc(raw_d)
                d_len = len(doc["ids"])
                if d_len > self.max_pack_tokens:
                    continue
                accepted = True
                if d_len >= self.target_pack_tokens:
                    yield pack_mtp_docs_cpu([doc])
                    continue
                if buf and (buf_toks + d_len > self.max_pack_tokens or len(buf) >= self.max_docs_per_pack):
                    yield pack_mtp_docs_cpu(buf)
                    buf = [doc]
                    buf_toks = d_len
                else:
                    buf.append(doc)
                    buf_toks += d_len
                    if buf_toks >= self.target_pack_tokens:
                        yield pack_mtp_docs_cpu(buf)
                        buf = []
                        buf_toks = 0
            if not accepted:
                raise ValueError("No usable turns in this worker. Check WAV, images and token limits.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, help="Optional validation JSONL")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--frozen-bridges-ckpt", type=Path, help="Fixed bridge (default MODEL/internal/Skydive-Neo-Internal.safetensors)")
    ap.add_argument("--mtp-hotstart", type=Path, help="Native VLM directory or distilled MTP file (default --vlm-dir)")
    l0 = ap.add_mutually_exclusive_group()
    l0.add_argument("--enable-l0-embed-bridge", action="store_true", default=True)
    l0.add_argument("--disable-l0-embed-bridge", action="store_false", dest="enable_l0_embed_bridge")
    ap.add_argument("--l0-embed-rank", type=int, default=192)

    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--warmup-steps", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--target-pack-tokens", type=int, default=16384)
    ap.add_argument("--max-pack-tokens", type=int, default=24576)
    ap.add_argument("--max-doc-tokens", type=int, default=24576)
    ap.add_argument("--lr", type=float, default=6.0e-5)
    ap.add_argument("--alpha-kl", type=float, default=0.75, help="High Teacher-KL weight directly maximizes greedy speculative acceptance!")
    ap.add_argument("--step2-weight", type=float, default=0.50)
    ap.add_argument("--chain-prob", type=float, default=0.70)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--check", action="store_true", help="Check input paths and arguments on CPU and exit")
    args = parse_model_args(ap, mode="mtp")

    if not (args.dataset_dir / "train.jsonl").is_file():
        ap.error(f"Missing train.jsonl in {args.dataset_dir}")
    if args.num_workers < 0 or min(args.log_every, args.eval_every, args.save_every, args.grad_accum) < 1:
        ap.error("Use nonnegative --num-workers and positive logging, evaluation, save and accumulation intervals")
    for key in ("val_jsonl", "long_val_jsonl", "ctrl_val_jsonl"):
        path = getattr(args, key, None)
        if path is not None and not path.is_file():
            ap.error(f"Missing validation file {path}")
    train_recs = LazyJsonlEpisodeList(args.dataset_dir / "train.jsonl")
    if not len(train_recs):
        ap.error("train.jsonl is empty")

    if args.target_pack_tokens>args.max_pack_tokens or args.lr<=0 or not math.isfinite(args.lr) or args.grad_clip<=0 or not math.isfinite(args.grad_clip) or args.warmup_steps<0:
        ap.error("Check pack limits, learning rate, gradient clip and warmup")
    if args.check:
        print("Skydive-Neo-Internal training paths and arguments OK")
        return
    rank, world, local_rank, dev, shard_group = setup_dist()
    if dist.is_initialized() and shard_group is not None and dist.get_world_size(shard_group) > 8 and (world % 8 == 0):
        my_sub = rank // 8
        for si_g in range(world // 8):
            grp8 = dist.new_group(ranks=list(range(si_g * 8, (si_g + 1) * 8)))
            if si_g == my_sub:
                shard_group = grp8
    random.seed(args.seed + rank * 17)
    np.random.seed((args.seed + rank * 17) % (2**32 - 1))
    torch.manual_seed(args.seed + rank * 17)
    torch.cuda.manual_seed_all(args.seed + rank * 17)
    set_use_grouped_mm(True)
    set_use_fused_prim_ops(True)

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"=== Skydive-4T MTP-ONLY Trainer (enable_l0_embed_bridge={args.enable_l0_embed_bridge}) | "
            f"world={world} steps={args.steps} ga={args.grad_accum} lr={args.lr} alpha_kl={args.alpha_kl} ===",
            flush=True,
        )

    tok_15b = AcousticPromptTokenizer(args.m15_dir)
    tok_27b = AutoTokenizer.from_pretrained(str(args.vlm_dir), local_files_only=True)

    backbone_15b = Frozen15BBackbone(args.m15_dir, device=dev, shard_group=shard_group, load_lm_head=False)
    backbone_27b = Frozen27BBackbone(args.vlm_dir, device=dev, shard_group=shard_group)
    frontend_15b = patch_15b_aut_block_sdpa(load_frozen_15b_audio_frontend(str(args.m15_dir), device=dev))
    cam_ext = CausalCAMExtractor(weights_path=args.cam_weights, device=dev)
    vit = load_frozen_qwen38_vit(args.qwen38_dir, device=dev)

    bridges = SkydiveBridges(stage="desktop").to(dev)
    av_model = FourTowerAVGUIModel(
        backbone_27b=backbone_27b,
        bridges=bridges,
        vit=vit,
        backbone_15b=backbone_15b,
        L_bits=8,
        device=dev,
        enable_l0_embed_bridge=args.enable_l0_embed_bridge,
        l0_embed_rank=args.l0_embed_rank,
    ).eval()
    matched, tot = av_model.core.load_bridges_partial(args.frozen_bridges_ckpt)
    assert matched >= 453, f"Expected >=453 trained bridge keys from {args.frozen_bridges_ckpt}, got {matched}/{tot}"
    for p in bridges.parameters():
        p.requires_grad_(False)
    for p in vit.parameters():
        p.requires_grad_(False)

    if dist.is_initialized():
        for p in bridges.parameters():
            dist.broadcast(p.data, src=0)
        dist.barrier()

    hash_15_pre = backbone_15b.frozen_hash()
    hash_27_pre = backbone_27b.frozen_L_hash()
    hash_vit_pre = module_param_sha256(vit)
    hash_bridges_pre = module_param_sha256(bridges)

    mtp_head = Qwen38MTPHead(
        hidden_size=backbone_27b.cfg.dL,
        rot_dim=backbone_27b.cfg.rot_dim,
        rope_theta=backbone_27b.cfg.rope_theta,
        rms_norm_eps=backbone_27b.cfg.rms_norm_eps,
        dtype=torch.bfloat16,
    ).to(dev)
    mtp_hs = args.mtp_hotstart
    n_mtp_keys = mtp_head.load_from_safetensors(mtp_hs)
    assert n_mtp_keys == 15, f"Expected 15 mtp.* keys from {mtp_hs}, got {n_mtp_keys}"
    for p in mtp_head.parameters():
        p.requires_grad_(True)

    if dist.is_initialized():
        for p in mtp_head.parameters():
            dist.broadcast(p.data, src=0)
        dist.barrier()

    trainable_params = [p for p in mtp_head.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)

    audio_idx = LocalWavSource(args.dataset_dir)
    val_recs = LazyJsonlEpisodeList(args.val_jsonl) if args.val_jsonl else []
    builder = PairedTeacherStudentBuilderV3(tok_27b, audio_idx, max_doc_tokens=args.max_doc_tokens)
    val_rng = random.Random(args.seed + 777)
    val_packs: List[Dict[str, Any]] = []
    for record in val_recs[rank::world] or val_recs:
        rd = builder.build_doc(record, rng=val_rng, is_eval=True)
        if rd is not None:
            val_packs.append(pack_mtp_docs_cpu([student_doc_to_mtp_doc(rd)]))

    n_vp_t = torch.tensor([len(val_packs)], dtype=torch.long, device=dev)
    if dist.is_initialized():
        dist.all_reduce(n_vp_t, op=dist.ReduceOp.MIN)
    val_packs = val_packs[: int(n_vp_t.item())]

    ds_train = MTPStreamDataset(
        train_recs,
        builder,
        rank=rank,
        world=world,
        target_pack_tokens=args.target_pack_tokens,
        max_pack_tokens=args.max_pack_tokens,
        seed=args.seed + 19,
    )
    dl_train = iter(
        DataLoader(ds_train, batch_size=None, num_workers=args.num_workers, prefetch_factor=3 if args.num_workers else None, persistent_workers=bool(args.num_workers))
    )

    opt = IntraNodeZeRO1AdamW([{"params": trainable_params, "lr": args.lr, "weight_decay": 0.01}], shard_group=shard_group)

    def _save_mtp_ckpt(tag: str, step_num: int, extra: Optional[Dict[str, Any]] = None) -> None:
        if rank != 0:
            return
        meta = {
            "step": step_num,
            "version": "Skydive-Neo-MTP",
            "trainable_mtp_params": n_trainable,
            "frozen_bridges_ckpt": args.frozen_bridges_ckpt.name,
            "frozen_bridges_sha256": hash_bridges_pre,
            **(extra or {}),
        }
        fp = mtp_head.save_to_safetensors(args.out_dir / f"Skydive-Neo-MTP-{tag}.safetensors", extra_meta=meta)
        print(f"[SAVE-MTP] {fp.name} ({extra or {}})", flush=True)

    mtp_head.eval()
    best_val_acc1 = -1.0
    if val_packs:
        v0 = evaluate_mtp_validation(
            val_packs,
            frontend_15b=frontend_15b,
            backbone_15b=backbone_15b,
            cam_ext=cam_ext,
            tok_15b=tok_15b,
            av_model=av_model,
            mtp_head=mtp_head,
            alpha_kl=args.alpha_kl,
            step2_weight=args.step2_weight,
            device=dev,
        )
        best_val_acc1 = v0["val_mtp1_teacher_acc"]
        if rank == 0:
            print(
                f"[VAL-MTP step=0] val_loss={v0['val_loss']:.4f} mtp1_acc={v0['val_mtp1_teacher_acc']*100:.2f}% "
                f"mtp2_acc={v0['val_mtp2_teacher_acc']*100:.2f}%",
                flush=True,
            )

    metrics_path = args.out_dir / "mtp_metrics.jsonl"
    mtp_head.train()
    step_rng = random.Random(args.seed + rank * 31)

    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        cur_lr = set_cosine_lr(opt, step, args.steps, args.warmup_steps, args.lr)
        opt.zero_grad(set_to_none=True)

        t_data = t_gpu = 0.0
        toks_step = 0
        acc1_list: List[float] = []
        acc2_list: List[float] = []
        kl1_list: List[float] = []

        for _ in range(args.grad_accum):
            td0 = time.perf_counter()
            pk = next(dl_train)
            t_data += time.perf_counter() - td0

            tg0 = time.perf_counter()
            with torch.no_grad():
                a_feats = run_frozen_hearing_on_pack(
                    pk,
                    frontend_15b=frontend_15b,
                    backbone_15b=backbone_15b,
                    cam_ext=cam_ext,
                    tok_15b=tok_15b,
                    av_model=av_model,
                    device=dev,
                )
                vis_emb, _ = encode_patchified_images_vit(vit, pk["patches"], pk["grids"], device=dev, chunk_images=16)
                h_init_L, norm_L, cuL, mlL, cosL, sinL = extract_frozen_4t_features_128k(
                    av_model,
                    l_ids=pk["l_ids"],
                    doc_ids_L=pk["doc_ids_L"],
                    a_src_idx=pk["a_src_idx"],
                    a_station_feats=a_feats,
                    pos_3d_cpu=pk["pos_3d_cpu"],
                    vis_embeds=vis_emb,
                )
                emb_shift1, mtp_tgts_1d, mtp_wgts_1d, doc_1d = build_mtp_shifted_inputs_128k(
                    h_init_L, pk["target_ids"], pk["token_weights"], pk["doc_ids_L"]
                )
                del h_init_L, vis_emb, a_feats

            T_L = int(pk["n_tokens"])
            toks_step += T_L
            use_mtp_ckpt = T_L > 28672

            def _run_mtp_fwd(_emb: torch.Tensor, _hid: torch.Tensor) -> torch.Tensor:
                if use_mtp_ckpt:
                    return checkpoint(
                        lambda e_in, h_in: mtp_head.forward_packed(
                            inputs_embeds=e_in, hidden_states=h_in, cos=cosL, sin=sinL, cu_seqlens=cuL, max_seqlen=mlL
                        ),
                        _emb,
                        _hid,
                        use_reentrant=False,
                    )
                return mtp_head.forward_packed(
                    inputs_embeds=_emb, hidden_states=_hid, cos=cosL, sin=sinL, cu_seqlens=cuL, max_seqlen=mlL
                )

            h_mtp1 = _run_mtp_fwd(emb_shift1, norm_L)
            loss_1, st_1 = compute_mtp_distill_and_ce_loss(
                h_mtp1, norm_L, mtp_tgts_1d, mtp_wgts_1d, doc_1d, backbone_27b.lm_head_L, alpha_kl=args.alpha_kl, chunk_size=384
            )
            h_mtp1_det = h_mtp1.detach()
            del h_mtp1
            (loss_1 / float(args.grad_accum)).backward()
            del loss_1
            acc1_list.append(st_1["teacher_acc"])
            kl1_list.append(st_1["kl"])

            if args.step2_weight > 0.0:
                with torch.no_grad():
                    hid_s2, tgts_s2, wgts_s2 = build_step2_chained_inputs(
                        h_mtp1=h_mtp1_det,
                        norm_L=norm_L,
                        orig_target_ids=pk["target_ids"],
                        mtp_tgts_1d=mtp_tgts_1d,
                        mtp_wgts_1d=mtp_wgts_1d,
                        doc_1d=doc_1d,
                        chain_prob=args.chain_prob,
                        deterministic_eval=False,
                    )
                del h_mtp1_det
                if int((tgts_s2 >= 0).sum().item()) > 0:
                    h_mtp2 = _run_mtp_fwd(emb_shift1, hid_s2)
                    loss_2, st_2 = compute_mtp_distill_and_ce_loss(
                        h_mtp2, norm_L, tgts_s2, wgts_s2, doc_1d, backbone_27b.lm_head_L, alpha_kl=args.alpha_kl, chunk_size=384
                    )
                    del h_mtp2
                    ((args.step2_weight * loss_2) / float(args.grad_accum)).backward()
                    acc2_list.append(st_2["teacher_acc"])
                    del loss_2
                del hid_s2, tgts_s2, wgts_s2
            else:
                del h_mtp1_det
            del emb_shift1, norm_L, mtp_tgts_1d, mtp_wgts_1d, doc_1d
            t_gpu += time.perf_counter() - tg0

        if dist.is_initialized() and world > 1:
            for p in trainable_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p.data)
            all_reduce_params_bf16_chunked(trainable_params, world)

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item())
        opt.step()
        dt = time.perf_counter() - t0

        if rank == 0 and (step % args.log_every == 0 or step == 1 or step == args.steps):
            rec = {
                "step": step,
                "mtp1_kl": round(sum(kl1_list) / max(1, len(kl1_list)), 4),
                "mtp1_acc": round(sum(acc1_list) / max(1, len(acc1_list)), 4),
                "mtp2_acc": round(sum(acc2_list) / max(1, len(acc2_list)), 4),
                "gnorm": round(gnorm, 3),
                "lr": round(cur_lr, 7),
                "toks_r0": toks_step,
                "dt_s": round(dt, 2),
                "t_data_s": round(t_data, 2),
            }
            print(f"[TRAIN-MTP] {rec}", flush=True)
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

        if step % args.eval_every == 0 or step == args.steps:
            mtp_head.eval()
            if val_packs:
                vm = evaluate_mtp_validation(
                    val_packs,
                    frontend_15b=frontend_15b,
                    backbone_15b=backbone_15b,
                    cam_ext=cam_ext,
                    tok_15b=tok_15b,
                    av_model=av_model,
                    mtp_head=mtp_head,
                    alpha_kl=args.alpha_kl,
                    step2_weight=args.step2_weight,
                    device=dev,
                )
                if rank == 0:
                    print(
                        f"[VAL-MTP step={step}] val_loss={vm['val_loss']:.4f} "
                        f"mtp1_acc={vm['val_mtp1_teacher_acc']*100:.2f}% mtp2_acc={vm['val_mtp2_teacher_acc']*100:.2f}% "
                        f"(best_acc1={best_val_acc1*100:.2f}%)",
                        flush=True,
                    )
                    if vm["val_mtp1_teacher_acc"] > best_val_acc1:
                        best_val_acc1 = vm["val_mtp1_teacher_acc"]
                        _save_mtp_ckpt("best", step, {k: round(v, 4) for k, v in vm.items()})
            mtp_head.train()

        if step % args.save_every == 0 or step == args.steps:
            _save_mtp_ckpt(f"s{step:04d}", step)

    assert backbone_15b.frozen_hash() == hash_15_pre, "15B acoustic trunk mutated!"
    assert backbone_27b.frozen_L_hash() == hash_27_pre, "27B L mutated!"
    assert module_param_sha256(vit) == hash_vit_pre, "ViT mutated!"
    assert module_param_sha256(bridges) == hash_bridges_pre, "Bridges mutated!"
    if rank == 0:
        print("[COMPLETE] Skydive-4T MTP-ONLY training finished & frozen hashes verified!", flush=True)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
