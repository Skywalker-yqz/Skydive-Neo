"""Original packed sequence and stateful operations used by the Skydive-4T runtime."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from backbone_15b import (
    Frozen15BLayer, apply_full_rope_bthd, flash_attn_varlen_func as fa_15b, qwen_rms_norm,
)

ACOUSTIC_FRAMES_PER_CHUNK = 3
SLOT_LISTEN_EMPTY = -1
SLOT_AUDIO_CONT = -2


def build_varlen_meta_cpu(doc_ids: torch.Tensor) -> Dict[str, Any]:
    """
    Build FlashAttention / GDN / conv1d varlen metadata on CPU BEFORE `.to(dev)`
    so training never stalls on GPU->CPU `.tolist()` syncs.
    `doc_ids`: [B, T] int32/int64 tensor on CPU.
    """
    if doc_ids.is_cuda:
        doc_ids = doc_ids.detach().cpu()
    B, T = int(doc_ids.shape[0]), int(doc_ids.shape[1])
    pos_list: List[List[int]] = []
    seq_idx_rows: List[List[int]] = []
    cu: List[int] = [0]
    max_len = 1
    running_doc = 0
    for b in range(B):
        d = doc_ids[b].tolist()
        p_row = [0] * T
        s_row = [0] * T
        cur_d = d[0]
        cur_p = 0
        seg_start = 0
        for t in range(T):
            if d[t] != cur_d:
                seg_len = t - seg_start
                if seg_len > max_len:
                    max_len = seg_len
                cu.append(cu[-1] + seg_len)
                seg_start = t
                cur_d = d[t]
                cur_p = 0
                running_doc += 1
            p_row[t] = cur_p
            s_row[t] = running_doc
            cur_p += 1
        seg_len = T - seg_start
        if seg_len > max_len:
            max_len = seg_len
        cu.append(cu[-1] + seg_len)
        running_doc += 1
        pos_list.append(p_row)
        seq_idx_rows.append(s_row)

    return {
        "positions": torch.tensor(pos_list, dtype=torch.long),
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32),
        "seq_idx": torch.tensor(seq_idx_rows, dtype=torch.int32),
        "max_len": int(max_len),
    }


def _meta_to_device(meta: Dict[str, Any], dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    return (
        meta["positions"].to(dev, non_blocking=True),
        meta["cu_seqlens"].to(dev, non_blocking=True),
        meta["seq_idx"].to(dev, non_blocking=True),
        int(meta["max_len"]),
    )


def _pack_3frame_chunks(x_r: torch.Tensor, turn_frame_spans: Sequence[Tuple[int, int]]) -> torch.Tensor:
    """Group `R`'s 12.5 Hz frame states into strict 240 ms chunks `[N_chunks, 3, d_R]` (pads tail frame cleanly)."""
    parts = []
    for s_f, e_f in turn_frame_spans:
        seg = x_r[s_f:e_f]
        fk = int(seg.shape[0])
        if fk == 0:
            continue
        rem = fk % ACOUSTIC_FRAMES_PER_CHUNK
        if rem != 0:
            seg = torch.cat([seg, seg[-1:].expand(ACOUSTIC_FRAMES_PER_CHUNK - rem, -1)], dim=0)
        parts.append(seg.view(-1, ACOUSTIC_FRAMES_PER_CHUNK, seg.shape[-1]))
    if not parts:
        return x_r.new_zeros((1, ACOUSTIC_FRAMES_PER_CHUNK, x_r.shape[-1]))
    return torch.cat(parts, dim=0)


def embed_l_ids_v3(
    backbone_L: Any,
    l_ids: torch.Tensor,
    neutral_emb_L: torch.Tensor,
    audio_cont_emb_L: torch.Tensor,
) -> torch.Tensor:
    """Embed `L` token ids with explicit 3-state online clock embeddings:
      - `id >= 0`: frozen `Qwen3.8-27B` token embedding (`SLOT_TEXT_ADVANCE` / prompt)
      - `id == SLOT_LISTEN_EMPTY (-1)`: trainable `neutral_emb_L` (empty listen/silence slot)
      - `id == SLOT_AUDIO_CONT   (-2)`: trainable `audio_cont_emb_L` (audio-continuation slot after `<|im_end|>`)
    """
    l_dev = l_ids.to(backbone_L.device)
    emb = backbone_L.embed_ids(l_dev.clamp(min=SLOT_LISTEN_EMPTY), neutral_emb_L)
    is_cont = l_dev == SLOT_AUDIO_CONT
    if bool(is_cont.any().item()):
        emb = torch.where(is_cont.unsqueeze(-1), audio_cont_emb_L.to(emb.dtype).view(1, 1, -1), emb)
    return emb


def _f15b_mixer_split(
    ly: Frozen15BLayer,
    h: torch.Tensor,          # [B, T, d_15b]
    cos: torch.Tensor,        # [B, T, 1, hd/2]
    sin: torch.Tensor,
    cu: torch.Tensor,         # [num_docs + 1] int32
    max_len: int,
    *,
    n_pre: Optional[torch.Tensor] = None,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Any]:
    """Split 15B attention forward returning `(o_out [B,T,2048], attn_out [B,T,4096], pf_moe)`."""
    B, T, _ = h.shape
    cfg = ly.cfg
    n = ly.pre_attn_norm(h) if n_pre is None else n_pre
    pf = ly.moe.prefetch()
    q_raw = F.linear(n, ly.q_w)
    k_raw = F.linear(n, ly.k_w)
    v_raw = F.linear(n, ly.v_w)
    if dq is not None:
        q_raw = q_raw + dq.to(q_raw.dtype)
    if dk is not None:
        k_raw = k_raw + dk.to(k_raw.dtype)
    if dv is not None:
        v_raw = v_raw + dv.to(v_raw.dtype)
    q = apply_full_rope_bthd(
        qwen_rms_norm(q_raw.view(B, T, cfg.num_attention_heads, cfg.head_dim), ly.q_norm, cfg.rms_norm_eps),
        cos, sin,
    )
    k = apply_full_rope_bthd(
        qwen_rms_norm(k_raw.view(B, T, cfg.num_key_value_heads, cfg.head_dim), ly.k_norm, cfg.rms_norm_eps),
        cos, sin,
    )
    v = v_raw.view(B, T, cfg.num_key_value_heads, cfg.head_dim)
    attn_out = fa_15b(
        q.reshape(B * T, cfg.num_attention_heads, cfg.head_dim),
        k.reshape(B * T, cfg.num_key_value_heads, cfg.head_dim),
        v.reshape(B * T, cfg.num_key_value_heads, cfg.head_dim),
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=max_len,
        max_seqlen_k=max_len,
        causal=True,
    ).view(B, T, cfg.num_attention_heads * cfg.head_dim)
    o_out = F.linear(attn_out, ly.o_w)
    return o_out, attn_out, pf


def _f15b_moe_split(
    ly: Frozen15BLayer,
    h: torch.Tensor,          # [B, T, d_15b]
    pf_moe: Any,
    *,
    dh_extra: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split 15B MoE block returning `(h_next, n2_post_norm, moe_out)` with additive CrossLink residual."""
    n2 = qwen_rms_norm(h, ly.post_norm, ly.cfg.rms_norm_eps)
    moe_out = ly.moe(n2, prefetched=pf_moe)
    h_next = h + moe_out
    if dh_extra is not None:
        h_next = h_next + dh_extra.to(h_next.dtype)
    return h_next, n2, moe_out


@torch.no_grad()
def _f27b_mixer_stateful_split(
    ly: Any,
    h: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layer_state: Any,
    L_bits: int = 8,
    *,
    n_pre: Optional[torch.Tensor] = None,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Any]:
    """Bit-exact stateful KV+GDN split for frozen 27B layer returning `(o_out, a_out, pf_gu)`."""
    from backbone_27b import (
        apply_partial_rope_bthd,
        causal_conv1d_diff_step,
        gdn_step_exact,
        gated_rms_norm,
        gemma_rms_norm,
        sdpa_causal_offset_27b,
    )
    B, T, _ = h.shape
    cfg = ly.cfg
    n = ly.pre_attn_norm(h) if n_pre is None else n_pre
    if ly.layer_type == "full_attention":
        q_raw, k_raw, v_raw = ly.qkv_grp(n, L_bits)
        pf_o = ly.o_ll.prefetch()
        q, gate = q_raw.view(B, T, cfg.n_q_L, cfg.head_dim * 2).chunk(2, dim=-1)
        if dq is not None:
            q = q + dq.to(q.dtype).view(B, T, cfg.n_q_L, cfg.head_dim)
        k = k_raw.view(B, T, cfg.n_kv_L, cfg.head_dim)
        if dk is not None:
            k = k + dk.to(k.dtype).view(B, T, cfg.n_kv_L, cfg.head_dim)
        v = v_raw.view(B, T, cfg.n_kv_L, cfg.head_dim)
        if dv is not None:
            v = v + dv.to(v.dtype).view(B, T, cfg.n_kv_L, cfg.head_dim)
        q = apply_partial_rope_bthd(gemma_rms_norm(q, ly.q_norm_L, cfg.rms_norm_eps), cos, sin, cfg.rot_dim)
        k = apply_partial_rope_bthd(gemma_rms_norm(k, ly.k_norm_L, cfg.rms_norm_eps), cos, sin, cfg.rot_dim)
        pos_off = 0 if layer_state.k is None else int(layer_state.k.shape[1])
        k_all = k if layer_state.k is None else torch.cat([layer_state.k, k], dim=1)
        v_all = v if layer_state.v is None else torch.cat([layer_state.v, v], dim=1)
        layer_state.k = k_all
        layer_state.v = v_all
        a = (sdpa_causal_offset_27b(q, k_all, v_all, pos_off) * torch.sigmoid(gate)).reshape(
            B, T, cfg.n_q_L * cfg.head_dim
        )
        pf_gu = ly.gu_grp.prefetch()
        o_out = ly.o_ll(a, L_bits, prefetched_c8=pf_o)
        return o_out, a, pf_gu
    else:
        n_rot = ly.gdn_qz_grp.rotate_input(n)
        qkv_raw, z_raw = ly.gdn_qz_grp.forward_prerot(n_rot, L_bits)
        a_gate, b_gate = ly.gdn_ab_grp.forward_prerot(n_rot, max(L_bits, 8))
        pf_o = ly.gdn_o_ll.prefetch()
        dkL = cfg.gdn_k_heads_L * cfg.gdn_head_dim
        qkv_c, layer_state.conv = causal_conv1d_diff_step(qkv_raw, ly.conv1d_w_L, layer_state.conv)
        q = qkv_c[..., :dkL].view(B, T, cfg.gdn_k_heads_L, cfg.gdn_head_dim)
        k = qkv_c[..., dkL : 2 * dkL].view(B, T, cfg.gdn_k_heads_L, cfg.gdn_head_dim)
        v = qkv_c[..., 2 * dkL :].view(B, T, cfg.gdn_v_heads_L, cfg.gdn_head_dim)
        g = -ly.A_log_L.exp() * F.softplus(a_gate.float() + ly.dt_bias_L)
        beta = torch.sigmoid(b_gate.float())
        y, layer_state.gdn = gdn_step_exact(q, k, v, g, beta, layer_state.gdn)
        z = z_raw.view(B, T, cfg.gdn_v_heads_L, cfg.gdn_head_dim)
        a = gated_rms_norm(y, z, ly.gdn_norm_L, cfg.rms_norm_eps).reshape(B, T, -1)
        pf_gu = ly.gu_grp.prefetch()
        o_out = ly.gdn_o_ll(a, L_bits, prefetched_c8=pf_o)
        return o_out, a, pf_gu
