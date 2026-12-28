"""Skydive-Neo learning-rate schedule, acoustic inputs and MTP validation."""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from aut import build_15b_r_before_text, encode_wavs_15b_aut_fast
from backbone_15b import Frozen15BBackbone
from causal_cam import CausalCAMExtractor
from model_4t_av_gui import FourTowerAVGUIModel, encode_patchified_images_vit
from mtp_4t_av_gui import (
    Qwen38MTPHead, build_mtp_shifted_inputs_128k, compute_mtp_distill_and_ce_loss, extract_frozen_4t_features_128k,
)


def estimate_au_chunks(wav_samples: int) -> int:
    """Exact pre-AuT chunk count `C_i = (f_real + 2) // 3` where `f_real = max(1, (wav_samples // 160) // 8)` under `pad_to_200_mel=True`."""
    n_mel = int(wav_samples) // 160
    f_real = max(1, n_mel // 8)
    return (f_real + 2) // 3


@torch.no_grad()
def run_frozen_hearing_on_pack(
    pk: Dict[str, Any],
    *,
    frontend_15b: Any,
    backbone_15b: Frozen15BBackbone,
    cam_ext: CausalCAMExtractor,
    tok_15b: Any,
    av_model: FourTowerAVGUIModel,
    device: torch.device,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run 100% frozen `AuT -> 15B acoustic trunk -> CAM++ -> Causal Audio Adapter` (`no_grad`) on all utterances in `pk`."""
    wavs: List[np.ndarray] = pk["wavs"]
    langs: List[str] = pk["langs"]
    # Encode each utterance individually through AuT (~0.6ms/utt) to avoid HF Qwen3OmniMoeAudioEncoder multi-length split_with_sizes bug
    feats_aut = [encode_wavs_15b_aut_fast(frontend_15b, [w], pad_to_200_mel=True)[0] for w in wavs]

    r_after = tok_15b.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
    eo_emb = backbone_15b.embed_ids(torch.tensor([r_after], dtype=torch.long))[0]

    r_embs: List[torch.Tensor] = []
    doc_ids_R_list: List[int] = []
    r_tap_list: List[int] = []
    r_spans: List[Tuple[int, int]] = []
    doc_ids_A_list: List[int] = []
    kept_chunks: List[int] = []

    r_base = 0
    tap_base = 0
    for u_i, (w_u, ft, lg) in enumerate(zip(wavs, feats_aut, langs)):
        F_i = int(ft.shape[0])
        assert F_i >= 1, f"Empty AuT frames for wav size={w_u.size}"
        C_i = (F_i + 2) // 3
        rb_txt = build_15b_r_before_text("generic", lg, generic_prompt=True)
        rb_ids = tok_15b.encode(rb_txt, add_special_tokens=False)
        rb_emb = backbone_15b.embed_ids(torch.tensor([rb_ids], dtype=torch.long))[0]

        ep_r = torch.cat([rb_emb, ft.to(device=device, dtype=rb_emb.dtype), eo_emb], dim=0)
        len_r = int(ep_r.shape[0])
        r_embs.append(ep_r)
        doc_ids_R_list.extend([u_i] * len_r)

        aud_start = r_base + len(rb_ids)
        r_tap_list.extend(range(aud_start, aud_start + F_i))
        r_spans.append((tap_base, tap_base + F_i))
        tap_base += F_i
        r_base += len_r

        doc_ids_A_list.extend([u_i] * C_i)
        kept_chunks.append(C_i)

    r_init = torch.cat(r_embs, dim=0).unsqueeze(0)
    doc_ids_R = torch.tensor([doc_ids_R_list], dtype=torch.long)
    r_tap_idx = torch.tensor(r_tap_list, dtype=torch.long)
    doc_ids_A = torch.tensor([doc_ids_A_list], dtype=torch.long)
    cam_chunks = cam_ext.extract_chunk_240ms_512x2(wavs, kept_chunks).to(device=device)
    cam_valid = torch.ones((int(doc_ids_A.shape[1]),), dtype=torch.bool, device=device)

    hear_out = av_model.core.forward_hear_stream(
        r_init=r_init,
        doc_ids_R=doc_ids_R,
        r_tap_idx=r_tap_idx,
        r_turn_frame_spans=r_spans,
        doc_ids_A=doc_ids_A,
        cam_in_chunks=cam_chunks,
        cam_in_valid_mask_A=cam_valid,
        do_ckpt=False,
    )
    return hear_out["a_station_feats"]


def set_cosine_lr(opt: Any, step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step <= warmup_steps:
        lr = base_lr * (float(step) / float(max(1, warmup_steps)))
    else:
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        lr = base_lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
    for pg in opt.param_groups:
        pg["lr"] = lr
    return lr


def module_param_sha256(mod: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(mod.named_parameters()):
        h.update(name.encode("utf-8"))
        t = p.detach().float()
        # Sample deterministic statistics + edge slices on device -> host for fast & exact mutation detection
        flat = t.reshape(-1)
        head = flat[: min(64, flat.numel())].cpu().numpy().tobytes()
        tail = flat[max(0, flat.numel() - 64) :].cpu().numpy().tobytes()
        s_val = float(flat.sum().item())
        n_val = float(flat.norm().item())
        h.update(head)
        h.update(tail)
        h.update(f"{s_val:.8e}:{n_val:.8e}".encode("utf-8"))
    return h.hexdigest()


def build_step2_chained_inputs(
    *,
    h_mtp1: torch.Tensor,          # [1, T_L, 5120] bf16
    norm_L: torch.Tensor,          # [1, T_L, 5120] bf16
    orig_target_ids: torch.Tensor, # [1, T_L] long
    mtp_tgts_1d: torch.Tensor,     # [T_L] long
    mtp_wgts_1d: torch.Tensor,     # [T_L] float32
    doc_1d: torch.Tensor,          # [T_L] long
    chain_prob: float = 0.65,
    deterministic_eval: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct inference-aligned Pass-2 (`Step-2`, `t -> t+3`) hidden inputs:
    - All prompt, 720P image, `<N>` user audio, and `<tool_response>` positions keep exact `norm_L` (`100%` KV match!);
    - Selected assistant positions `u` (`orig_target_ids[u - 1] >= 0` in the same doc) receive `h_mtp1[u - 1]`
      paired with `emb_shift1[u] = embed(x_{u+1})` at `pos[u]`, predicting `mtp_tgts_1d[u] = x_{u+2}`!"""
    dev = h_mtp1.device
    T_L = int(h_mtp1.shape[1])
    orig_t1d = orig_target_ids.to(device=dev, non_blocking=True).reshape(-1)

    use_chain = torch.zeros((T_L,), device=dev, dtype=torch.bool)
    if T_L > 1:
        cand = (doc_1d[1:] == doc_1d[:-1]) & (orig_t1d[:-1] >= 0)
        if deterministic_eval:
            # Alternating stride-2 guarantees every evaluated Draft-2 token sees a 100% verified `norm_L` prefix!
            ar_odd = (torch.arange(1, T_L, device=dev) & 1) == 1
            use_chain[1:] = cand & ar_odd
            if int((use_chain & (mtp_tgts_1d >= 0)).sum().item()) == 0:
                use_chain[1:] = cand
        else:
            rnd = torch.rand((T_L - 1,), device=dev) < float(chain_prob)
            use_chain[1:] = cand & rnd
            if int((use_chain & (mtp_tgts_1d >= 0)).sum().item()) == 0:
                use_chain[1:] = cand

    h_in2 = norm_L.clone()
    if T_L > 1:
        shifted_h1 = h_mtp1[0, :-1]
        h_in2[0, 1:] = torch.where(use_chain[1:].unsqueeze(-1), shifted_h1, h_in2[0, 1:])

    mtp2_tgts = torch.where(use_chain & (mtp_tgts_1d >= 0), mtp_tgts_1d, torch.full_like(mtp_tgts_1d, -100))
    mtp2_wgts = torch.where(use_chain & (mtp_tgts_1d >= 0), mtp_wgts_1d, torch.zeros_like(mtp_wgts_1d))
    return h_in2, mtp2_tgts, mtp2_wgts


@torch.no_grad()
def evaluate_mtp_validation(
    val_packs: List[Dict[str, Any]],
    *,
    frontend_15b: Any,
    backbone_15b: Frozen15BBackbone,
    cam_ext: CausalCAMExtractor,
    tok_15b: Any,
    av_model: FourTowerAVGUIModel,
    mtp_head: Qwen38MTPHead,
    alpha_kl: float,
    step2_weight: float,
    device: torch.device,
) -> Dict[str, float]:
    tot_loss: List[float] = []
    ce1_list: List[float] = []
    kl1_list: List[float] = []
    acc1_tok = 0.0
    gt1_tok = 0.0
    n1_tok = 0.0
    acc2_tok = 0.0
    n2_tok = 0.0

    for pk in val_packs:
        a_feats = run_frozen_hearing_on_pack(
            pk,
            frontend_15b=frontend_15b,
            backbone_15b=backbone_15b,
            cam_ext=cam_ext,
            tok_15b=tok_15b,
            av_model=av_model,
            device=device,
        )
        vis_emb, _ = encode_patchified_images_vit(av_model.vit, pk["patches"], pk["grids"], device=device, chunk_images=16)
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
        h_mtp1 = mtp_head.forward_packed(
            inputs_embeds=emb_shift1,
            hidden_states=norm_L,
            cos=cosL,
            sin=sinL,
            cu_seqlens=cuL,
            max_seqlen=mlL,
        )
        l1, st1 = compute_mtp_distill_and_ce_loss(
            h_mtp1,
            norm_L,
            mtp_tgts_1d,
            mtp_wgts_1d,
            doc_1d,
            av_model.backbone_27b.lm_head_L,
            alpha_kl=alpha_kl,
        )

        h_in2, mtp2_tgts, mtp2_wgts = build_step2_chained_inputs(
            h_mtp1=h_mtp1,
            norm_L=norm_L,
            orig_target_ids=pk["target_ids"],
            mtp_tgts_1d=mtp_tgts_1d,
            mtp_wgts_1d=mtp_wgts_1d,
            doc_1d=doc_1d,
            deterministic_eval=True,
        )
        h_mtp2 = mtp_head.forward_packed(
            inputs_embeds=emb_shift1,
            hidden_states=h_in2,
            cos=cosL,
            sin=sinL,
            cu_seqlens=cuL,
            max_seqlen=mlL,
        )
        l2, st2 = compute_mtp_distill_and_ce_loss(
            h_mtp2,
            norm_L,
            mtp2_tgts,
            mtp2_wgts,
            doc_1d,
            av_model.backbone_27b.lm_head_L,
            alpha_kl=alpha_kl,
        )

        if st1["n_valid_docs"] > 0:
            comb = float(l1.item()) + float(step2_weight) * float(l2.item())
            tot_loss.append(comb)
            ce1_list.append(st1["ce"])
            kl1_list.append(st1["kl"])
            acc1_tok += st1["teacher_acc"] * st1["n_valid_tokens"]
            gt1_tok += st1["gt_acc"] * st1["n_valid_tokens"]
            n1_tok += st1["n_valid_tokens"]
            acc2_tok += st2["teacher_acc"] * st2["n_valid_tokens"]
            n2_tok += st2["n_valid_tokens"]

    vec = torch.tensor(
        [
            sum(tot_loss),
            float(max(1, len(tot_loss))),
            sum(ce1_list),
            sum(kl1_list),
            acc1_tok,
            gt1_tok,
            n1_tok,
            acc2_tok,
            n2_tok,
        ],
        dtype=torch.float64,
        device=device,
    )
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)

    denom_packs = max(1.0, float(vec[1].item()))
    n1_all = max(1.0, float(vec[6].item()))
    n2_all = max(1.0, float(vec[8].item()))
    return {
        "val_loss": float(vec[0].item()) / denom_packs,
        "val_mtp1_ce": float(vec[2].item()) / denom_packs,
        "val_mtp1_kl": float(vec[3].item()) / denom_packs,
        "val_mtp1_teacher_acc": float(vec[4].item()) / n1_all,
        "val_mtp1_gt_acc": float(vec[5].item()) / n1_all,
        "val_mtp2_teacher_acc": float(vec[7].item()) / n2_all,
        "val_tokens": float(vec[6].item()),
    }
