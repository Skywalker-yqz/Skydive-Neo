"""Qwen4 tensor-parallel serving engine with native multi-token prediction."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from fast_qwen4_kernels import Qwen4NVSwitchP2PGroup, get_qwen4_fast_ext
from qwen4_model import (
    QWEN4_A_STATION_MAP,
    QWEN4_COUPLED_10_LAYERS,
    QWEN4_IMAGE_TOKEN_ID,
    QWEN4_MODEL_DIR_DEFAULT,
    Qwen4TextSpec,
    apply_partial_rope_bthd,
    qwen4_rms_norm,
)
from safetensors import safe_open
from visual_inputs import compute_interleaved_mrope_cos_sin

try:
    from flash_attn import flash_attn_varlen_func as _fa_varlen_func
    from flash_attn import flash_attn_with_kvcache as _fa_with_kvcache
except Exception:
    _fa_varlen_func = None
    _fa_with_kvcache = None

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr
except Exception:
    _fla_chunk_gdr = None


SLOT_SYS = 0
SLOT_PRE_SCREEN = 1
SLOT_TURN0_ANCHOR = 2
SLOT_LIVE = 3
SLOT_SYS_REPLY = 4
SLOT_FOLDED_ANCHOR = 5
SLOT_OSWORLD_CACHE_3 = 6
SLOT_OSWORLD_CACHE_4 = 7
NUM_ARENA_SLOTS = max(8, int(os.environ.get("QWEN4_NUM_ARENA_SLOTS", "8")))


def _quantize_i8_g128(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric Group-128 INT8 weight quantization (`7-bit` uniform mantissa + FP16 group scale)."""
    orig_shape = w.shape
    K = int(orig_shape[-1])
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    wg = w.float().view(*orig_shape[:-1], K // 128, 128)
    sc = (wg.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.float16).contiguous()
    wi8 = (
        (wg / sc.float().unsqueeze(-1))
        .round()
        .clamp(-127.0, 127.0)
        .to(torch.int8)
        .view(orig_shape)
        .contiguous()
    )
    return wi8, sc


def _quantize_u4_g64(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric Group-64 Nibble-Planar UINT4 `[0..15]` weight quantization (`lo` nibbles=`[0..15]`, `hi` nibbles=`[16..31]`
    within each 32-weight block for direct SM90 `__dp4a` SIMD + `__half2(scale, min)` packed as `int32`)."""
    orig_shape = w.shape
    K = int(orig_shape[-1])
    assert K % 64 == 0, f"K={K} must be divisible by 64"
    wg = w.float().view(*orig_shape[:-1], K // 64, 64)
    w_min = wg.amin(dim=-1)
    w_max = wg.amax(dim=-1)
    sc = ((w_max - w_min) / 15.0).clamp_min(1e-8).to(torch.float16)
    mn = w_min.to(torch.float16)
    q = (
        ((wg - mn.float().unsqueeze(-1)) / sc.float().unsqueeze(-1))
        .round()
        .clamp(0.0, 15.0)
        .to(torch.uint8)
    )
    q_blk = q.view(*orig_shape[:-1], K // 32, 2, 16)
    packed = (q_blk[..., 0, :] | (q_blk[..., 1, :] << 4)).reshape(*orig_shape[:-1], K // 2).contiguous()
    sz_f16 = torch.stack([sc, mn], dim=-1).contiguous()
    sz_i32 = sz_f16.view(torch.int32).squeeze(-1).contiguous()
    return packed, sz_i32


@dataclass
class ArenaSlotMeta:
    computed_len: int = 0
    mrope_pos: int = 0
    mtp_computed_len: int = 0
    has_pending_mtp: bool = False
    qsa_synced_len: int = 0


@dataclass
class ShardedQwen4Layer:
    layer_idx: int
    layer_type: str  # "linear_attention" (30 GDN) or "full_attention" (10 QSA)
    slot_idx: int
    attn_hc_norm: torch.Tensor  # [8192]
    attn_hc_di: torch.Tensor  # [260, 8192] packed (down[256] + inj[4])
    attn_hc_up: torch.Tensor  # [8192, 256]
    mlp_hc_norm: torch.Tensor  # [8192]
    mlp_hc_di: torch.Tensor  # [260, 8192] packed (down[256] + inj[4])
    mlp_hc_up: torch.Tensor  # [8192, 256]

    w_pgs: torch.Tensor  # [257 + 2*inter_local, 2048] (gate[256] + sh_gate_logit[1] + sh_g + sh_u)
    w_gu_tp: Optional[torch.Tensor]  # BF16 [256, 2*inter_local, 2048] (when moe_quant == 'bf16')
    w_dn_tp: Optional[torch.Tensor]  # BF16 [256, 2048, inter_local]   (when moe_quant == 'bf16')
    w_gu_tp_t: Optional[torch.Tensor]  # [256, 2048, 2*inter_local] view for torch._grouped_mm prefill
    w_dn_tp_t: Optional[torch.Tensor]  # [256, inter_local, 2048] view for torch._grouped_mm prefill
    w_sh_dn_tp: torch.Tensor
    w_gu_q: Optional[torch.Tensor] = None  # int8 or packed uint4 routed gate_up weights
    s_gu_q: Optional[torch.Tensor] = None  # fp16 (int8) or packed half2-as-int32 (uint4) scales
    w_dn_q: Optional[torch.Tensor] = None  # int8 or packed uint4 routed down weights
    s_dn_q: Optional[torch.Tensor] = None  # fp16 (int8) or packed half2-as-int32 (uint4) scales
    moe_quant: str = "bf16"  # per-layer 'bf16', 'int8', or 'int4'
    # QSA Full-Attention fields
    qkv_w: Optional[torch.Tensor] = None  # [n_q_local*512 + n_kv_local*512, 2048]
    o_local: Optional[torch.Tensor] = None  # [2048, n_q_local*256]
    q_norm: Optional[torch.Tensor] = None  # [256]
    k_norm: Optional[torch.Tensor] = None  # [256]
    idx_qk_proj: Optional[torch.Tensor] = None  # [640, 2048]
    idx_k_proj: Optional[torch.Tensor] = (
        None  # [128, 2048] slice for <1.5us CUDAGraph raw-key cache write
    )
    idx_q_norm: Optional[torch.Tensor] = None  # [128]
    idx_k_norm: Optional[torch.Tensor] = None  # [128]
    # GatedDeltaNet Linear-Attention fields
    qzab_w: Optional[torch.Tensor] = None  # [padded_rows, 2048]
    gdn_o_local: Optional[torch.Tensor] = None  # [2048, gdn_v_local*128]
    conv1d_w: Optional[torch.Tensor] = None  # [C_qkv_local, 4]
    A_log: Optional[torch.Tensor] = None  # [gdn_v_local] fp32
    dt_bias: Optional[torch.Tensor] = None  # [gdn_v_local] fp32
    gdn_norm: Optional[torch.Tensor] = None  # [128] bf16


def _grouped_moe_prefill_tp(
    x_3d: torch.Tensor,  # [1, T, 2048] bf16
    packed_sgu: torch.Tensor,  # [1, T, 257 + 2*inter_local] bf16 (already includes any audio dg/du!)
    w_gu_tp_t: torch.Tensor,  # [256, 2048, 2*inter_local]
    w_dn_tp_t: torch.Tensor,  # [256, inter_local, 2048]
    w_sh_dn_tp: torch.Tensor,  # [2048, inter_local]
    inter_local: int,
) -> torch.Tensor:
    """Fast Hopper `torch._grouped_mm` TP-sharded MoE forward for large prefill chunks (`T > 16`)."""
    _, T, H = x_3d.shape
    x_flat = x_3d.reshape(T, H)
    ps_flat = packed_sgu.reshape(T, -1)

    router_logits = ps_flat[:, :256]
    sh_logit = ps_flat[:, 256:257]
    sh_g = ps_flat[:, 257 : 257 + inter_local]
    sh_u = ps_flat[:, 257 + inter_local : 257 + 2 * inter_local]
    sh_out = torch.sigmoid(sh_logit) * F.linear(F.silu(sh_g) * sh_u, w_sh_dn_tp)

    probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    rw, sel_exp = torch.topk(probs, 8, dim=-1)
    rw = (rw / rw.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

    flat_exp = sel_exp.reshape(-1)
    sort_idx = torch.argsort(flat_exp, stable=False)
    sorted_exp = flat_exp[sort_idx]
    tok_idx = torch.div(sort_idx, 8, rounding_mode="floor")
    sorted_w = rw.reshape(-1)[sort_idx]
    offs_i32 = torch.bincount(sorted_exp, minlength=256).cumsum(dim=0).to(torch.int32)

    xs = x_flat.index_select(0, tok_idx).contiguous()
    gu = torch._grouped_mm(xs, w_gu_tp_t, offs=offs_i32)
    g_p, u_p = gu.split(inter_local, dim=-1)
    act = (F.silu(g_p) * u_p).contiguous()
    ys = torch._grouped_mm(act, w_dn_tp_t, offs=offs_i32)
    yw = (ys * sorted_w.unsqueeze(-1)).to(torch.bfloat16)

    inv = torch.empty_like(sort_idx)
    inv[sort_idx] = torch.arange(sort_idx.numel(), device=sort_idx.device)
    by_tok = yw.index_select(0, inv).view(T, 8, H)
    routed_out = by_tok.sum(dim=1)
    return (routed_out + sh_out).view(1, T, H)


class TPQwen4NativeMTPHead:
    """`TP=2/4/8` Sharded Native `Qwen4-35B-A3B` 1-Layer `MtpLayerHC` (`mtp.*`) with Option-A 4-Stream Chaining."""

    def __init__(
        self,
        qwen4_dir: Path | str,
        *,
        cfg: Qwen4TextSpec,
        tp_rank: int,
        tp_size: int,
        tp_group: Any,
        device: torch.device,
        p2p: Qwen4NVSwitchP2PGroup,
        ext_tp: Any,
        moe_scratch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        moe_quant: str = "bf16",
        dp4a_scratch: Optional[torch.Tensor] = None,
        prefill_scratch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        assert tp_size in (2, 4, 8) and 0 <= tp_rank < tp_size
        self.cfg = cfg
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        self.device = device
        self.p2p = p2p
        self.ext = ext_tp
        self.eps = float(cfg.rms_norm_eps)
        self.moe_quant = "int8" if str(moe_quant) == "hybrid" else str(moe_quant)
        self._dp4a_scratch = dp4a_scratch
        self._prefill_scratch = prefill_scratch
        self._tk_i, self._tk_w, self._sh_s, self._sh_a, self._rt_a = moe_scratch
        self._hc_mid = torch.empty((32, 256), device=device, dtype=torch.bfloat16)

        self.n_q_local = cfg.num_attention_heads // self.tp_size
        self.n_kv_local = max(1, cfg.num_key_value_heads // self.tp_size)
        self.kv_start = (self.tp_rank * cfg.num_key_value_heads) // self.tp_size
        self.inter_local = cfg.moe_intermediate_size // self.tp_size

        qdir = Path(qwen4_dir)
        wm: Dict[str, str] = json.loads(
            (qdir / "model.safetensors.index.json").read_text(encoding="utf-8")
        )["weight_map"]
        handles: Dict[str, Any] = {}

        def _get(key: str) -> torch.Tensor:
            sh = wm[key]
            if sh not in handles:
                handles[sh] = safe_open(str(qdir / sh), framework="pt", device="cpu")
            return handles[sh].get_tensor(key).to(torch.bfloat16)

        def _get_sl(key: str) -> Any:
            sh = wm[key]
            if sh not in handles:
                handles[sh] = safe_open(str(qdir / sh), framework="pt", device="cpu")
            return handles[sh].get_slice(key)

        r = self.tp_rank
        il = self.inter_local

        self.enorm_w = _get("mtp.pre_fc_norm_embedding.weight").to(device).contiguous()
        self.hnorm_w = _get("mtp.pre_fc_norm_hidden.weight").to(device).contiguous()
        self.e_proj_w = _get("mtp.fc_embedding.weight").to(device).contiguous()
        self.h_proj_w = _get("mtp.fc_hidden.weight").to(device).contiguous()

        px = "mtp.layers.0"
        self.attn_hc_norm = _get(f"{px}.attn_hyper_connection.hc_norm.weight").to(device).contiguous()
        self.attn_hc_di = (
            F.pad(
                torch.cat(
                    [
                        _get(f"{px}.attn_hyper_connection.input_mix_weight_down.weight"),
                        _get(f"{px}.attn_hyper_connection.block_inject_weight.weight"),
                    ],
                    dim=0,
                ),
                (0, 0, 0, 12),
            )
            .to(device)
            .contiguous()
        )
        self.attn_hc_up = (
            _get(f"{px}.attn_hyper_connection.input_mix_weight_up.weight").to(device).contiguous()
        )

        self.mlp_hc_norm = _get(f"{px}.mlp_hyper_connection.hc_norm.weight").to(device).contiguous()
        self.mlp_hc_di = (
            F.pad(
                torch.cat(
                    [
                        _get(f"{px}.mlp_hyper_connection.input_mix_weight_down.weight"),
                        _get(f"{px}.mlp_hyper_connection.block_inject_weight.weight"),
                    ],
                    dim=0,
                ),
                (0, 0, 0, 12),
            )
            .to(device)
            .contiguous()
        )
        self.mlp_hc_up = (
            _get(f"{px}.mlp_hyper_connection.input_mix_weight_up.weight").to(device).contiguous()
        )

        q_row = self.n_q_local * 512
        kv_row = self.n_kv_local * 256
        q_loc = _get(f"{px}.self_attn.q_proj.weight")[r * q_row : (r + 1) * q_row, :]
        k_loc = _get(f"{px}.self_attn.k_proj.weight")[
            self.kv_start * 256 : self.kv_start * 256 + kv_row, :
        ]
        v_loc = _get(f"{px}.self_attn.v_proj.weight")[
            self.kv_start * 256 : self.kv_start * 256 + kv_row, :
        ]
        self.qkv_w = torch.cat([q_loc, k_loc, v_loc], dim=0).to(device).contiguous()
        self.kv_w = self.qkv_w[q_row:, :].contiguous()
        self.q_norm = _get(f"{px}.self_attn.q_norm.weight").to(device).contiguous()
        self.k_norm = _get(f"{px}.self_attn.k_norm.weight").to(device).contiguous()
        o_col = self.n_q_local * 256
        self.o_local = (
            _get(f"{px}.self_attn.o_proj.weight")[:, r * o_col : (r + 1) * o_col].to(device).contiguous()
        )

        gu_sl = _get_sl(f"{px}.mlp.experts.gate_up_proj")
        g_tp = gu_sl[:, r * il : (r + 1) * il, :].to(torch.bfloat16)
        u_tp = gu_sl[:, 512 + r * il : 512 + (r + 1) * il, :].to(torch.bfloat16)
        raw_gu = torch.cat([g_tp, u_tp], dim=1).to(device).contiguous()
        raw_dn = (
            _get_sl(f"{px}.mlp.experts.down_proj")[:, :, r * il : (r + 1) * il]
            .to(torch.bfloat16)
            .to(device)
            .contiguous()
        )
        self.w_gu_q: Optional[torch.Tensor] = None
        self.s_gu_q: Optional[torch.Tensor] = None
        self.w_dn_q: Optional[torch.Tensor] = None
        self.s_dn_q: Optional[torch.Tensor] = None
        if self.moe_quant == "int8":
            self.w_gu_q, self.s_gu_q = _quantize_i8_g128(raw_gu)
            self.w_dn_q, self.s_dn_q = _quantize_i8_g128(raw_dn)
            self.w_gu_tp = None
            self.w_dn_tp = None
            self.w_gu_tp_t = None
            self.w_dn_tp_t = None
            del raw_gu, raw_dn
        elif self.moe_quant == "int4":
            self.w_gu_q, self.s_gu_q = _quantize_u4_g64(raw_gu)
            self.w_dn_q, self.s_dn_q = _quantize_u4_g64(raw_dn)
            self.w_gu_tp = None
            self.w_dn_tp = None
            self.w_gu_tp_t = None
            self.w_dn_tp_t = None
            del raw_gu, raw_dn
        else:
            self.w_gu_tp = raw_gu
            self.w_dn_tp = raw_dn
            self.w_gu_tp_t = self.w_gu_tp.transpose(1, 2)
            self.w_dn_tp_t = self.w_dn_tp.transpose(1, 2)

        sh_g = _get(f"{px}.mlp.shared_expert.gate_proj.weight")[r * il : (r + 1) * il, :]
        sh_u = _get(f"{px}.mlp.shared_expert.up_proj.weight")[r * il : (r + 1) * il, :]
        self.w_pgs = (
            F.pad(
                torch.cat(
                    [
                        _get(f"{px}.mlp.gate.weight"),
                        _get(f"{px}.mlp.shared_expert_gate.weight"),
                        sh_g,
                        sh_u,
                    ],
                    dim=0,
                ),
                (0, 0, 0, 15),
            )
            .to(device)
            .contiguous()
        )
        self.w_sh_dn_tp = (
            _get(f"{px}.mlp.shared_expert.down_proj.weight")[:, r * il : (r + 1) * il]
            .to(device)
            .contiguous()
        )

        self.mix_hc_norm = _get("mtp.hyper_connection_mixer.hc_norm.weight").to(device).contiguous()
        self.mix_hc_down = (
            _get("mtp.hyper_connection_mixer.input_mix_weight_down.weight").to(device).contiguous()
        )
        self.mix_hc_up = (
            _get("mtp.hyper_connection_mixer.input_mix_weight_up.weight").to(device).contiguous()
        )
        handles.clear()

    def _combine_h4_and_emb(self, inputs_embeds: torch.Tensor, h4_states: torch.Tensor) -> torch.Tensor:
        """Exact `MtpLayerHC` entrance fusion: `(h_proj(hnorm(h4)) + e_proj(enorm(emb)).unsqueeze(-2)).flatten(-2)`."""
        ext = self.ext
        e_n = ext.qwen4_grouped_gemma_rmsnorm_bf16(
            inputs_embeds.contiguous(), self.enorm_w, 2048, self.eps
        )
        e_p = F.linear(e_n, self.e_proj_w)  # [1, T, 2048]
        h_n = ext.qwen4_grouped_gemma_rmsnorm_bf16(h4_states.contiguous(), self.hnorm_w, 2048, self.eps)
        h_p = F.linear(h_n.unflatten(-1, (4, 2048)), self.h_proj_w)  # [1, T, 4, 2048]
        return (h_p + e_p.unsqueeze(-2)).flatten(-2).contiguous()  # [1, T, 8192]

    def forward_kvcache(
        self,
        *,
        inputs_embeds: torch.Tensor,  # [1, T, 2048]
        h4_states: torch.Tensor,  # [1, T, 8192] (Layer-39 4-stream OR previous MTP 4-stream!)
        cos: torch.Tensor,  # [1, T, 1, 32] fp32
        sin: torch.Tensor,  # [1, T, 1, 32] fp32
        k_cache: torch.Tensor,  # [1, MAX_S, n_kv_local, 256]
        v_cache: torch.Tensor,  # [1, MAX_S, n_kv_local, 256]
        cache_seqlens_i32: torch.Tensor,  # [1] int32
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(h_out_2048 [1, T, 2048], h_blk_8192 [1, T, 8192])` — CUDA-Graph-safe for `T <= 16`!"""
        ext = self.ext
        T = int(inputs_embeds.shape[1])
        hyper = self._combine_h4_and_emb(inputs_embeds, h4_states)

        hn_a = ext.qwen4_grouped_gemma_rmsnorm_bf16(hyper, self.attn_hc_norm, 2048, self.eps)
        di_a = F.linear(hn_a, self.attn_hc_di)
        mid_a, inj_a = ext.qwen4_hc_silu_quarter_inj_bf16(
            di_a, self._hc_mid if T <= 32 else torch.Tensor(), True
        )
        up_a = F.linear(mid_a, self.attn_hc_up)
        x_a = ext.qwen4_hc_weighted_mean_inject_bf16(hn_a, up_a, None, 0)[0]

        qkv = F.linear(x_a, self.qkv_w)
        q, k, v = ext.fa_qkv_norm_rope_split_bf16_tp(
            qkv, self.q_norm, self.k_norm, cos, sin, self.n_q_local, self.n_kv_local, self.eps
        )
        a_fa = _fa_with_kvcache(
            q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens_i32, causal=(T > 1)
        )
        a_gated = ext.attn_gate_bf16(a_fa, qkv)
        o_part = F.linear(a_gated, self.o_local)
        if T <= 32:
            hyper, hn_m = self.p2p.allreduce_hc_inject_rmsnorm_bf16(
                o_part, hyper, inj_a, self.mlp_hc_norm, self.eps
            )
        else:
            hyper = self.p2p.allreduce_hc_inject_bf16(o_part, hyper, inj_a)
            hn_m = ext.qwen4_grouped_gemma_rmsnorm_bf16(hyper, self.mlp_hc_norm, 2048, self.eps)

        di_m = F.linear(hn_m, self.mlp_hc_di)
        mid_m, inj_m = ext.qwen4_hc_silu_quarter_inj_bf16(
            di_m, self._hc_mid if T <= 32 else torch.Tensor(), True
        )
        up_m = F.linear(mid_m, self.mlp_hc_up)
        x_m = ext.qwen4_hc_weighted_mean_inject_bf16(hn_m, up_m, None, 0)[0]

        psgu = F.linear(x_m, self.w_pgs)
        if T <= 32:
            if self.moe_quant == "int8":
                moe_part = ext.qwen4_moe_top8_shared_i8(
                    x_m,
                    psgu,
                    self.w_gu_q,
                    self.s_gu_q,
                    self.w_dn_q,
                    self.s_dn_q,
                    self.w_sh_dn_tp,
                    self._tk_i,
                    self._tk_w,
                    self._sh_s,
                    self._sh_a,
                    self._rt_a,
                    self._dp4a_scratch,
                )
            elif self.moe_quant == "int4":
                moe_part = ext.qwen4_moe_top8_shared_u4(
                    x_m,
                    psgu,
                    self.w_gu_q,
                    self.s_gu_q,
                    self.w_dn_q,
                    self.s_dn_q,
                    self.w_sh_dn_tp,
                    self._tk_i,
                    self._tk_w,
                    self._sh_s,
                    self._sh_a,
                    self._rt_a,
                    self._dp4a_scratch,
                )
            else:
                moe_part = ext.qwen4_moe_top8_shared_bf16(
                    x_m,
                    psgu,
                    self.w_gu_tp,
                    self.w_dn_tp,
                    self.w_sh_dn_tp,
                    self._tk_i,
                    self._tk_w,
                    self._sh_s,
                    self._sh_a,
                    self._rt_a,
                )
            h_blk, hn_f = self.p2p.allreduce_hc_inject_rmsnorm_bf16(
                moe_part, hyper, inj_m, self.mix_hc_norm, self.eps
            )
        else:
            if self.w_gu_tp_t is not None and self.w_dn_tp_t is not None:
                gu_t, dn_t = self.w_gu_tp_t, self.w_dn_tp_t
            else:
                assert self._prefill_scratch is not None
                gu_sc, dn_sc = self._prefill_scratch
                if self.moe_quant == "int8":
                    ext.qwen4_dequant_i8_g128_bf16(self.w_gu_q, self.s_gu_q, gu_sc)
                    ext.qwen4_dequant_i8_g128_bf16(self.w_dn_q, self.s_dn_q, dn_sc)
                else:
                    ext.qwen4_dequant_u4_g64_bf16(self.w_gu_q, self.s_gu_q, gu_sc)
                    ext.qwen4_dequant_u4_g64_bf16(self.w_dn_q, self.s_dn_q, dn_sc)
                gu_t, dn_t = gu_sc.transpose(1, 2), dn_sc.transpose(1, 2)
            moe_part = _grouped_moe_prefill_tp(x_m, psgu, gu_t, dn_t, self.w_sh_dn_tp, self.inter_local)
            h_blk = self.p2p.allreduce_hc_inject_bf16(moe_part, hyper, inj_m)
            hn_f = ext.qwen4_grouped_gemma_rmsnorm_bf16(h_blk, self.mix_hc_norm, 2048, self.eps)

        di_f = F.linear(hn_f, self.mix_hc_down)
        mid_f = ext.qwen4_hc_silu_quarter_bf16(di_f, self._hc_mid if T <= 32 else torch.Tensor())
        up_f = F.linear(mid_f, self.mix_hc_up)
        h_out = ext.qwen4_hc_weighted_mean_inject_bf16(hn_f, up_f, None, 0)[0]
        return h_out, h_blk

    def forward_tree_batch(
        self,
        *,
        inputs_embeds: torch.Tensor,  # [1, M_b, 2048]
        h4_states: torch.Tensor,  # [1, M_b, 8192]
        cos: torch.Tensor,  # [1, M_b, 1, 32]
        sin: torch.Tensor,  # [1, M_b, 1, 32]
        k_prefix: torch.Tensor,  # [max_seq, n_kv_local, 256]
        v_prefix: torch.Tensor,  # [max_seq, n_kv_local, 256]
        tree_k_scratch: torch.Tensor,  # [16, n_kv_local, 256]
        tree_v_scratch: torch.Tensor,  # [16, n_kv_local, 256]
        scratch_slot_offset: int,
        prefix_len_i32: torch.Tensor,  # [1] int32
        anc_mask_i32: torch.Tensor,  # [M_b] int32 bitmask over tree_k_scratch[0..15]
        partial_ml_f32: torch.Tensor,
        partial_o_f32: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ext = self.ext
        M_b = int(inputs_embeds.size(1))
        hyper = self._combine_h4_and_emb(inputs_embeds, h4_states)
        hn_a = ext.qwen4_grouped_gemma_rmsnorm_bf16(hyper, self.attn_hc_norm, 2048, self.eps)
        di_a = F.linear(hn_a, self.attn_hc_di)
        mid_a, inj_a = ext.qwen4_hc_silu_quarter_inj_bf16(di_a, self._hc_mid, True)
        up_a = F.linear(mid_a, self.attn_hc_up)
        x_a = ext.qwen4_hc_weighted_mean_inject_bf16(hn_a, up_a, None, 0)[0]

        qkv = F.linear(x_a, self.qkv_w)
        q, k, v = ext.fa_qkv_norm_rope_split_bf16_tp(
            qkv, self.q_norm, self.k_norm, cos, sin, self.n_q_local, self.n_kv_local, self.eps
        )
        if scratch_slot_offset >= 0:
            tree_k_scratch[scratch_slot_offset : scratch_slot_offset + M_b].copy_(k[0])
            tree_v_scratch[scratch_slot_offset : scratch_slot_offset + M_b].copy_(v[0])
        a_gated = ext.qwen4_gqa_tree_decode_attn_gated_bf16(
            q,
            k_prefix,
            v_prefix,
            tree_k_scratch,
            tree_v_scratch,
            prefix_len_i32,
            anc_mask_i32,
            qkv,
            partial_ml_f32,
            partial_o_f32,
            self.n_q_local,
            self.n_kv_local,
        )
        o_part = F.linear(a_gated, self.o_local)
        hyper, hn_m = self.p2p.allreduce_hc_inject_rmsnorm_bf16(
            o_part, hyper, inj_a, self.mlp_hc_norm, self.eps
        )

        di_m = F.linear(hn_m, self.mlp_hc_di)
        mid_m, inj_m = ext.qwen4_hc_silu_quarter_inj_bf16(di_m, self._hc_mid, True)
        up_m = F.linear(mid_m, self.mlp_hc_up)
        x_m = ext.qwen4_hc_weighted_mean_inject_bf16(hn_m, up_m, None, 0)[0]

        psgu = F.linear(x_m, self.w_pgs)
        if self.moe_quant == "int8":
            moe_part = ext.qwen4_moe_top8_shared_i8(
                x_m,
                psgu,
                self.w_gu_q,
                self.s_gu_q,
                self.w_dn_q,
                self.s_dn_q,
                self.w_sh_dn_tp,
                self._tk_i,
                self._tk_w,
                self._sh_s,
                self._sh_a,
                self._rt_a,
                self._dp4a_scratch,
            )
        elif self.moe_quant == "int4":
            moe_part = ext.qwen4_moe_top8_shared_u4(
                x_m,
                psgu,
                self.w_gu_q,
                self.s_gu_q,
                self.w_dn_q,
                self.s_dn_q,
                self.w_sh_dn_tp,
                self._tk_i,
                self._tk_w,
                self._sh_s,
                self._sh_a,
                self._rt_a,
                self._dp4a_scratch,
            )
        else:
            moe_part = ext.qwen4_moe_top8_shared_bf16(
                x_m,
                psgu,
                self.w_gu_tp,
                self.w_dn_tp,
                self.w_sh_dn_tp,
                self._tk_i,
                self._tk_w,
                self._sh_s,
                self._sh_a,
                self._rt_a,
            )
        h_blk, hn_f = self.p2p.allreduce_hc_inject_rmsnorm_bf16(
            moe_part, hyper, inj_m, self.mix_hc_norm, self.eps
        )
        di_f = F.linear(hn_f, self.mix_hc_down)
        mid_f = ext.qwen4_hc_silu_quarter_bf16(di_f, self._hc_mid)
        up_f = F.linear(mid_f, self.mix_hc_up)
        h_out = ext.qwen4_hc_weighted_mean_inject_bf16(hn_f, up_f, None, 0)[0]
        return h_out, h_blk

    def forward_prefill_kv_only(
        self,
        *,
        inputs_embeds: torch.Tensor,  # [1, T, 2048]
        h4_states: torch.Tensor,  # [1, T, 8192]
        cos: torch.Tensor,  # [1, T, 1, 32]
        sin: torch.Tensor,  # [1, T, 1, 32]
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_len: int,
    ) -> None:
        """Populate MTP KV cache across a prefill chunk (`kv_only=True`) in `<0.15 ms` without running MTP MoE!"""
        ext = self.ext
        T = int(inputs_embeds.shape[1])
        hyper = self._combine_h4_and_emb(inputs_embeds, h4_states)
        hn_a = ext.qwen4_grouped_gemma_rmsnorm_bf16(hyper, self.attn_hc_norm, 2048, self.eps)
        di_a = F.linear(hn_a, self.attn_hc_di)
        up_a = F.linear(F.silu(di_a[..., :256] * 0.25), self.attn_hc_up)
        x_a, _ = ext.qwen4_hc_weighted_mean_inject_bf16(hn_a, up_a, di_a, 256)

        kv_row = self.n_kv_local * 256
        kv = F.linear(x_a, self.kv_w)
        k_raw = kv[..., :kv_row].view(1, T, self.n_kv_local, 256).contiguous()
        v = kv[..., kv_row:].view(1, T, self.n_kv_local, 256)
        k_n = ext.qwen4_grouped_gemma_rmsnorm_bf16(
            k_raw.view(1, T, kv_row), self.k_norm.repeat(self.n_kv_local), 256, self.eps
        ).view(1, T, self.n_kv_local, 256)
        k = apply_partial_rope_bthd(k_n, cos, sin, 64)
        end_len = start_len + T
        k_cache[:, start_len:end_len].copy_(k)
        v_cache[:, start_len:end_len].copy_(v)


class TPShardedQwen4MTPEngine:
    """`TP=2/4/8` Lossless Sharded `Qwen4-35B-A3B` + Native `MtpLayerHC` + SM90 P2P CUDA-Graphed Engine."""

    QWEN4_IMAGE_TOKEN_ID = QWEN4_IMAGE_TOKEN_ID
    QWEN_IMAGE_TOKEN_ID = QWEN4_IMAGE_TOKEN_ID  # Alias for shared harness helpers

    def __init__(
        self,
        *,
        qwen4_dir: Path | str = QWEN4_MODEL_DIR_DEFAULT,
        bridges: Any,
        tp_rank: int,
        tp_size: int,
        tp_group: Any,
        device: torch.device,
        l_layer_to_st: Optional[Dict[int, int]] = None,
        a_station_map: Optional[Sequence[int]] = None,
        draft_k: int = 5,
        max_seq_len: int = 16384,
        enable_p2p: bool = True,
    ) -> None:
        assert tp_size in (2, 4, 8) and 0 <= tp_rank < tp_size
        assert 1 <= draft_k <= 11, f"Unsupported draft_k={draft_k}; expected 1..11"
        assert _fa_with_kvcache is not None and _fa_varlen_func is not None, (
            "flash_attn is required for the CUDA server"
        )

        self.qwen4_dir = Path(qwen4_dir)
        self.cfg = Qwen4TextSpec.from_model_dir(self.qwen4_dir)
        self.bridges = bridges
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        self.device = device
        self.draft_k = int(draft_k)
        self.M = 1 + self.draft_k
        self.max_seq_len = int(max_seq_len)

        self.dL = self.cfg.hidden_size  # 2048
        self.hc_count = self.cfg.hc_count  # 4
        self.hc_dim = self.dL * self.hc_count  # 8192
        self.num_layers = self.cfg.num_layers  # 40
        self.rot_dim = self.cfg.rot_dim  # 64
        self.rope_theta = self.cfg.rope_theta  # 10_000_000.0
        self.mrope_section = self.cfg.mrope_section
        self.eps = self.cfg.rms_norm_eps  # 1e-6
        self.eos_token_id = self.cfg.eos_token_id  # 248044

        self.n_q_local = self.cfg.num_attention_heads // self.tp_size
        self.n_kv_local = max(1, self.cfg.num_key_value_heads // self.tp_size)
        self.kv_start = (self.tp_rank * self.cfg.num_key_value_heads) // self.tp_size
        self.inter_local = self.cfg.moe_intermediate_size // self.tp_size
        self.gdn_k_local = self.cfg.linear_num_key_heads // self.tp_size
        self.gdn_v_local = self.cfg.linear_num_value_heads // self.tp_size
        self.gdn_dim = self.cfg.linear_key_head_dim  # 128
        self.C_qkv_local = (2 * self.gdn_k_local + self.gdn_v_local) * self.gdn_dim

        eff_coupled = getattr(bridges, "l_coupled_layers", QWEN4_COUPLED_10_LAYERS)
        eff_amap = (
            a_station_map
            if a_station_map is not None
            else getattr(bridges, "a_station_map", QWEN4_A_STATION_MAP)
        )
        self.l_layer_to_st = (
            dict(l_layer_to_st)
            if l_layer_to_st is not None
            else {int(ll): si for si, ll in enumerate(eff_coupled)}
        )
        self.a_station_map = tuple(int(x) for x in eff_amap)

        self.ext_tp = get_qwen4_fast_ext()
        assert self.ext_tp is not None, "SM90 fast_qwen4_kernels failed to load!"
        self.p2p = Qwen4NVSwitchP2PGroup(
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            tp_group=self.tp_group,
            device=self.device,
            ext=self.ext_tp,
            enable_p2p=bool(enable_p2p),
        )
        if self.tp_rank == 0:
            print(
                f"[TP{self.tp_size}-Qwen4-Engine] NVSwitch One-Shot P2P AllReduce+HC: "
                f"{'ENABLED' if self.p2p.enabled else 'FALLBACK_NCCL'} (k={self.draft_k}, M={self.M})",
                flush=True,
            )

        # Pre-allocated CUDA-Graph-safe MoE + Dedup + Tree-16 + QSA Indexer + DP4A scratch buffers
        self.moe_quant = os.environ.get("QWEN4_MOE_QUANT", "hybrid").strip().lower()
        if self.moe_quant in ("int8_int4", "w8w4"):
            self.moe_quant = "hybrid"
        assert self.moe_quant in ("bf16", "int8", "int4", "hybrid"), (
            f"Unsupported QWEN4_MOE_QUANT={self.moe_quant}"
        )
        self.use_draft_head_int8 = os.environ.get(
            "QWEN4_DRAFT_HEAD_INT8", "1" if self.moe_quant != "bf16" else "0"
        ).strip() not in ("0", "false", "False")
        self.enable_tree_mtp = os.environ.get("QWEN4_ENABLE_TREE_MTP", "1").strip() not in (
            "0",
            "false",
            "False",
        )
        self.M_tree = int(os.environ.get("QWEN4_TREE_NODES", "24"))
        assert self.M_tree == 24, f"Unsupported QWEN4_TREE_NODES={self.M_tree}; expected 24"
        self.M_max = max(self.M, self.M_tree)
        self.max_qsa_groups = max(1, self.max_seq_len // 4)
        self._moe_tk_i = torch.empty((32, 8), device=device, dtype=torch.int32)
        self._moe_tk_w = torch.empty((32, 8), device=device, dtype=torch.float32)
        self._moe_sh_s = torch.empty((32,), device=device, dtype=torch.float32)
        self._moe_sh_a = torch.empty((32, self.inter_local), device=device, dtype=torch.bfloat16)
        self._moe_rt_a = torch.empty((32, 8, self.inter_local), device=device, dtype=torch.bfloat16)
        self._moe_part_dn = torch.empty((32 * 8, self.dL), device=device, dtype=torch.bfloat16)
        self._moe_d_nu = torch.zeros((2,), device=device, dtype=torch.int32)
        self._moe_u_exp = torch.zeros((256,), device=device, dtype=torch.int32)
        self._moe_u_cnt = torch.zeros((256,), device=device, dtype=torch.int32)
        self._moe_u_pairs = torch.zeros((256, 32), device=device, dtype=torch.int32)
        self._dp4a_scratch = torch.empty((65536,), device=device, dtype=torch.int32)
        self._hc_mid_buf = torch.empty((32, 256), device=device, dtype=torch.bfloat16)
        self._lm_cta_partial_u64 = torch.zeros((528,), device=device, dtype=torch.int64)
        self._lm_row_cta_u64 = torch.zeros((32 * 64,), device=device, dtype=torch.int64)
        self._lm_cta_retire_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self._draft_topk_cta_v = torch.empty((4, 264, 4), device=device, dtype=torch.float32)
        self._draft_topk_cta_i = torch.empty((4, 264, 4), device=device, dtype=torch.int32)
        self._tree_attn_ml = torch.empty((32, self.n_q_local, 17, 2), device=device, dtype=torch.float32)
        self._tree_attn_o = torch.empty((32, self.n_q_local, 17, 256), device=device, dtype=torch.float32)
        # Supports up to 32,768 QSA groups (`131,072` tokens) per query row (`4.26 MB`)!
        self._qsa_qi_scratch = torch.empty(
            (32, 512 + max(512, self.max_qsa_groups)), device=device, dtype=torch.float32
        )
        self._qsa_top_g_buf = torch.empty((32, 512), device=device, dtype=torch.long)
        self._qsa_tstart_buf = torch.empty((32,), device=device, dtype=torch.long)
        self._qsa_tend_buf = torch.empty((32,), device=device, dtype=torch.long)
        self._prefill_gu_scratch: Optional[torch.Tensor] = (
            torch.empty((256, 2 * self.inter_local, self.dL), device=device, dtype=torch.bfloat16)
            if self.moe_quant != "bf16"
            else None
        )
        self._prefill_dn_scratch: Optional[torch.Tensor] = (
            torch.empty((256, self.dL, self.inter_local), device=device, dtype=torch.bfloat16)
            if self.moe_quant != "bf16"
            else None
        )

        # Load sharded 40-layer Qwen4 + HBM3-sharded Layer-1 PLE + vocab-sharded lm_head
        self._load_sharded_qwen4_weights()

        # Load 1-layer native MtpLayerHC (`mtp.*`)
        self.mtp = TPQwen4NativeMTPHead(
            self.qwen4_dir,
            cfg=self.cfg,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            tp_group=self.tp_group,
            device=self.device,
            p2p=self.p2p,
            ext_tp=self.ext_tp,
            moe_scratch=(self._moe_tk_i, self._moe_tk_w, self._moe_sh_s, self._moe_sh_a, self._moe_rt_a),
            moe_quant=self.moe_quant,
            dp4a_scratch=self._dp4a_scratch,
            prefill_scratch=(
                (self._prefill_gu_scratch, self._prefill_dn_scratch)
                if (self._prefill_gu_scratch is not None and self._prefill_dn_scratch is not None)
                else None
            ),
        )
        self.gdn_state_is_vk = self._detect_and_verify_gdn_state_layout()

        # Keep primary 128K live & anchor slots (1, 2, 3, 5) at full `max_seq_len`; cap extra LRU slots 6+ to save ~3.4 GiB/GPU!
        sys_cap = min(self.max_seq_len, 4096)
        extra_cap = min(self.max_seq_len, int(os.environ.get("QWEN4_EXTRA_SLOT_CAP", "8192")))
        self.slot_max_lens: Tuple[int, ...] = (
            sys_cap,  # 0: SLOT_SYS
            self.max_seq_len,  # 1: SLOT_PRE_SCREEN (full 128K)
            self.max_seq_len,  # 2: SLOT_TURN0_ANCHOR (full 128K)
            self.max_seq_len,  # 3: SLOT_LIVE (full 128K)
            sys_cap,  # 4: SLOT_SYS_REPLY
            self.max_seq_len,  # 5: SLOT_FOLDED_ANCHOR (full 128K)
        ) + (extra_cap,) * max(0, NUM_ARENA_SLOTS - 6)
        self.k_arena: List[torch.Tensor] = [
            torch.zeros((self.n_fa, 1, s_cap, self.n_kv_local, 256), device=device, dtype=torch.bfloat16)
            for s_cap in self.slot_max_lens
        ]
        self.v_arena: List[torch.Tensor] = [
            torch.zeros((self.n_fa, 1, s_cap, self.n_kv_local, 256), device=device, dtype=torch.bfloat16)
            for s_cap in self.slot_max_lens
        ]
        self.mtp_k_arena: List[torch.Tensor] = [
            torch.zeros((1, s_cap, self.n_kv_local, 256), device=device, dtype=torch.bfloat16)
            for s_cap in self.slot_max_lens
        ]
        self.mtp_v_arena: List[torch.Tensor] = [
            torch.zeros((1, s_cap, self.n_kv_local, 256), device=device, dtype=torch.bfloat16)
            for s_cap in self.slot_max_lens
        ]
        # Exact QSA Indexer raw-key + compressed-group-key + M-RoPE cos/sin cache per slot
        self.max_qsa_groups = self.max_seq_len // 4
        self.idx_raw_k_arena: List[torch.Tensor] = [
            torch.zeros((self.n_fa, 1, s_cap, 128), device=device, dtype=torch.bfloat16)
            for s_cap in self.slot_max_lens
        ]
        self.idx_comp_kg_arena: List[torch.Tensor] = [
            torch.zeros((self.n_fa, 1, max(1, s_cap // 4), 128), device=device, dtype=torch.bfloat16)
            for s_cap in self.slot_max_lens
        ]
        self.pos_cos_arena: List[torch.Tensor] = [
            torch.zeros((1, s_cap, 1, 32), device=device, dtype=torch.float32)
            for s_cap in self.slot_max_lens
        ]
        self.pos_sin_arena: List[torch.Tensor] = [
            torch.zeros((1, s_cap, 1, 32), device=device, dtype=torch.float32)
            for s_cap in self.slot_max_lens
        ]

        self.conv_arena = torch.zeros(
            (NUM_ARENA_SLOTS, self.n_gdn, self.C_qkv_local, 3), device=device, dtype=torch.bfloat16
        )
        self.gdn_arena = torch.zeros(
            (NUM_ARENA_SLOTS, self.n_gdn, self.gdn_v_local, self.gdn_dim, self.gdn_dim),
            device=device,
            dtype=torch.float32,
        )
        self.ple_conv_arena = torch.zeros(
            (NUM_ARENA_SLOTS, self.hc_dim, 9), device=device, dtype=torch.bfloat16
        )
        self.ple_ctx_arena = torch.full(
            (NUM_ARENA_SLOTS, 2), self.eos_token_id, device=device, dtype=torch.long
        )
        self.last_hidden_arena = torch.zeros(
            (NUM_ARENA_SLOTS, 1, 1, self.dL), device=device, dtype=torch.bfloat16
        )
        self.pending_mtp_h4_arena = torch.zeros(
            (NUM_ARENA_SLOTS, 1, 1, self.hc_dim), device=device, dtype=torch.bfloat16
        )
        self.arena_meta: List[ArenaSlotMeta] = [ArenaSlotMeta() for _ in range(NUM_ARENA_SLOTS)]

        # Fast O(1) snapshot buffers for `SLOT_LIVE` mid-step preemption rollback
        self._live_rec_snap_meta: Optional[ArenaSlotMeta] = None
        self._live_rec_snap_conv = torch.zeros_like(self.conv_arena[SLOT_LIVE])
        self._live_rec_snap_gdn = torch.zeros_like(self.gdn_arena[SLOT_LIVE])
        self._live_rec_snap_ple_conv = torch.zeros_like(self.ple_conv_arena[SLOT_LIVE])
        self._live_rec_snap_ple_ctx = torch.zeros_like(self.ple_ctx_arena[SLOT_LIVE])
        self._live_rec_snap_last_hidden = torch.zeros_like(self.last_hidden_arena[SLOT_LIVE])
        self._live_rec_snap_pending_h4 = torch.zeros_like(self.pending_mtp_h4_arena[SLOT_LIVE])

        self.live_k_buf = self.k_arena[SLOT_LIVE]
        self.live_v_buf = self.v_arena[SLOT_LIVE]
        self.live_conv_buf = self.conv_arena[SLOT_LIVE]
        self.live_gdn_buf = self.gdn_arena[SLOT_LIVE]
        self.live_ple_conv_buf = self.ple_conv_arena[SLOT_LIVE]
        self.live_ple_ctx_buf = self.ple_ctx_arena[SLOT_LIVE]
        self.live_mtp_k_buf = self.mtp_k_arena[SLOT_LIVE]
        self.live_mtp_v_buf = self.mtp_v_arena[SLOT_LIVE]
        self.live_idx_raw_k_buf = self.idx_raw_k_arena[SLOT_LIVE]
        self.live_idx_kg_buf = self.idx_comp_kg_arena[SLOT_LIVE]
        self.live_pos_cos_buf = self.pos_cos_arena[SLOT_LIVE]
        self.live_pos_sin_buf = self.pos_sin_arena[SLOT_LIVE]

        # Token history arena for In-Graph GPU Suffix N-Gram Lookahead Splice!
        self.tok_hist_arena = torch.zeros(
            (len(self.slot_max_lens), max(self.slot_max_lens) + 64), device=device, dtype=torch.int32
        )
        self.live_tok_hist_buf = self.tok_hist_arena[SLOT_LIVE]

        # Speculative verify M-step / Tree-20 rollback snapshots + L2-resident branch-only GDN cache (saves 0.50 GiB VRAM/GPU & 503 MB/step DRAM writes!)
        self.conv_snap = torch.zeros(
            (self.M_max, self.n_gdn, self.C_qkv_local, 3), device=device, dtype=torch.bfloat16
        )
        self.gdn_snap = (
            torch.zeros(
                (self.M_max, self.n_gdn, self.gdn_v_local, self.gdn_dim, self.gdn_dim),
                device=device,
                dtype=torch.float32,
            )
            if self.gdn_state_is_vk
            else torch.empty((0,), device=device, dtype=torch.float32)
        )
        self._gdn_branch_scratch = torch.empty(
            (8, self.gdn_v_local, self.gdn_dim, self.gdn_dim), device=device, dtype=torch.float32
        )
        self._gdn_qkv_cache = torch.empty(
            (self.n_gdn, self.M_max, self.C_qkv_local), device=device, dtype=torch.bfloat16
        )
        self._gdn_ab_cache = torch.empty(
            (self.n_gdn, self.M_max, 2 * self.gdn_v_local), device=device, dtype=torch.bfloat16
        )
        self._gdn_A_log_all = torch.stack(
            [ly.A_log for ly in self.layers if ly.layer_type != "full_attention"], dim=0
        ).contiguous()  # type: ignore[misc]
        self._gdn_dt_bias_all = torch.stack(
            [ly.dt_bias for ly in self.layers if ly.layer_type != "full_attention"], dim=0
        ).contiguous()  # type: ignore[misc]
        self._fa_idx_k_norm_all = torch.stack(
            [ly.idx_k_norm for ly in self.layers if ly.layer_type == "full_attention"], dim=0
        ).contiguous()  # type: ignore[misc]
        self.ple_conv_snap = torch.zeros(
            (self.M_max, self.hc_dim, 9), device=device, dtype=torch.bfloat16
        )
        self.verify_tree_k_buf = torch.zeros(
            (self.n_fa, self.M_tree, self.n_kv_local, 256), device=device, dtype=torch.bfloat16
        )
        self.verify_tree_v_buf = torch.zeros(
            (self.n_fa, self.M_tree, self.n_kv_local, 256), device=device, dtype=torch.bfloat16
        )
        self.verify_tree_idx_k_buf = torch.zeros(
            (self.n_fa, self.M_tree, 128), device=device, dtype=torch.bfloat16
        )
        self.mtp_tree_k_scratch = torch.zeros(
            (16, self.n_kv_local, 256), device=device, dtype=torch.bfloat16
        )
        self.mtp_tree_v_scratch = torch.zeros(
            (16, self.n_kv_local, 256), device=device, dtype=torch.bfloat16
        )

        # Zero-Dead-Node DFS Tree-24 Topology (6 GDN branch parents `{0, 1, 2, 3, 4, 6}` -> 6.3 MiB L2-resident!)
        #   Spine (depth 7): 0->1->2->3->4->5->6->7 (+ 6->8 d7 top-2!)
        #   Deep top-2/3/4 MTP branches: 4->9, 3->10->11, 2->12->13, 1->14->15->16, 1->17, 1->23(d1 top-4!), 0->18->19->20, 0->21->22
        _full_tree24_parents = [
            -1,
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            6,
            4,
            3,
            10,
            2,
            12,
            1,
            14,
            15,
            1,
            0,
            18,
            19,
            0,
            21,
            1,
        ]
        self.tree_parents_py = _full_tree24_parents[: self.M_tree]
        self.tree_depths_py = [0] * self.M_tree
        self.tree_anc_masks_py = [0] * self.M_tree
        self.tree_children_py: List[List[int]] = [[] for _ in range(self.M_tree)]
        for _u in range(self.M_tree):
            _p = self.tree_parents_py[_u]
            if _p >= 0:
                self.tree_depths_py[_u] = self.tree_depths_py[_p] + 1
                self.tree_children_py[_p].append(_u)
            _cur = _u
            _m = 0
            while _cur >= 0:
                _m |= 1 << _cur
                _cur = self.tree_parents_py[_cur]
            self.tree_anc_masks_py[_u] = _m
        _branch_parents = sorted(
            {
                self.tree_parents_py[_m]
                for _m in range(1, self.M_tree)
                if self.tree_parents_py[_m] != _m - 1
            }
        )
        assert len(_branch_parents) <= 8
        _branch_slot_py = [
            _branch_parents.index(_u) if _u in _branch_parents else -1 for _u in range(self.M_tree)
        ]
        self.tree_branch_slot_i32 = torch.tensor(
            _branch_slot_py, device=device, dtype=torch.int32
        ).contiguous()
        self.tree_parent_i32 = torch.tensor(
            self.tree_parents_py, device=device, dtype=torch.int32
        ).contiguous()
        self.tree_depths_i64 = torch.tensor(
            self.tree_depths_py, device=device, dtype=torch.long
        ).contiguous()
        self.tree_anc_mask_i32 = torch.tensor(
            self.tree_anc_masks_py, device=device, dtype=torch.int32
        ).contiguous()

        # MTP DFS Tree-24 Scratch Ancestor Bitmasks across scratch KV slots 0..12:
        #   s1 (slots 0..2):  [1, 18, 21]
        #   s2 (slots 3..5):  [2, 14, 19]
        #   s3 (slots 6..8):  [3, 11, 15]
        #   s4 (slots 9..10): [4, 9]
        #   s5 (slot  11):    [5]
        #   s6 (slot  12):    [6]
        self.mtp_s1_mask = torch.tensor([1 << 0, 1 << 1, 1 << 2], device=device, dtype=torch.int32)
        self.mtp_s2_mask = torch.tensor(
            [(1 << 0) | (1 << 3), (1 << 0) | (1 << 4), (1 << 1) | (1 << 5)],
            device=device,
            dtype=torch.int32,
        )
        self.mtp_s3_mask = torch.tensor(
            [
                (1 << 0) | (1 << 3) | (1 << 6),
                (1 << 0) | (1 << 3) | (1 << 7),
                (1 << 0) | (1 << 4) | (1 << 8),
            ],
            device=device,
            dtype=torch.int32,
        )
        self.mtp_s4_mask = torch.tensor(
            [(1 << 0) | (1 << 3) | (1 << 6) | (1 << 9), (1 << 0) | (1 << 3) | (1 << 6) | (1 << 10)],
            device=device,
            dtype=torch.int32,
        )
        self.mtp_s5_mask = torch.tensor(
            [(1 << 0) | (1 << 3) | (1 << 6) | (1 << 9) | (1 << 11)], device=device, dtype=torch.int32
        )
        self.mtp_s6_mask = torch.tensor(
            [(1 << 0) | (1 << 3) | (1 << 6) | (1 << 9) | (1 << 11) | (1 << 12)],
            device=device,
            dtype=torch.int32,
        )

        self.mtp_s1_toks = torch.zeros((3,), device=device, dtype=torch.long)
        self.mtp_s1_h4 = torch.zeros((1, 3, self.hc_dim), device=device, dtype=torch.bfloat16)
        self.mtp_s2_toks = torch.zeros((3,), device=device, dtype=torch.long)
        self.mtp_s2_h4 = torch.zeros((1, 3, self.hc_dim), device=device, dtype=torch.bfloat16)
        self.mtp_s3_toks = torch.zeros((3,), device=device, dtype=torch.long)
        self.mtp_s3_h4 = torch.zeros((1, 3, self.hc_dim), device=device, dtype=torch.bfloat16)
        self.mtp_s4_toks = torch.zeros((2,), device=device, dtype=torch.long)
        self.mtp_s4_h4 = torch.zeros((1, 2, self.hc_dim), device=device, dtype=torch.bfloat16)
        self.mtp_s5_toks = torch.zeros((1,), device=device, dtype=torch.long)
        self.mtp_s5_h4 = torch.zeros((1, 1, self.hc_dim), device=device, dtype=torch.bfloat16)

        # 1D RoPE lookup table for text tokens (3D M-RoPE equals 1D RoPE whenever T==H==W!)
        pos_1d = torch.arange(self.max_seq_len + 64, device=device, dtype=torch.float32)
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.rot_dim, 2, device=device, dtype=torch.float32) / self.rot_dim)
        )
        freqs = torch.outer(pos_1d, inv_freq)
        self.cos_table = torch.cos(freqs).unsqueeze(1).contiguous()  # [max_seq+64, 1, 32]
        self.sin_table = torch.sin(freqs).unsqueeze(1).contiguous()

        # Static CUDA Graph I/O Buffers
        self.draft_p_toks_buf = torch.zeros((16,), device=device, dtype=torch.long)
        self.draft_p_h4_buf = torch.zeros((1, 16, self.hc_dim), device=device, dtype=torch.bfloat16)
        self.draft_p_mrope_buf = torch.zeros((16,), device=device, dtype=torch.long)
        self.draft_mtp_len_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self.draft_self_mrope_buf = torch.zeros((16,), device=device, dtype=torch.long)

        self.verify_in_toks_buf = torch.zeros((self.M_max,), device=device, dtype=torch.long)
        self.verify_mrope_vec_buf = torch.zeros((self.M,), device=device, dtype=torch.long)
        self.tree_verify_mrope_vec_buf = torch.zeros((self.M_tree,), device=device, dtype=torch.long)
        self.verify_kv_len_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self.verify_hidden_buf = torch.zeros(
            (1, self.M_max, self.dL), device=device, dtype=torch.bfloat16
        )
        self.verify_h4_buf = torch.zeros(
            (1, self.M_max, self.hc_dim), device=device, dtype=torch.bfloat16
        )
        self.result_pack_buf = torch.zeros((2 * self.M,), device=device, dtype=torch.long)
        self.tree_result_pack_buf = torch.zeros((2 * self.M_tree,), device=device, dtype=torch.long)

        self.commit_toks_buf = torch.zeros((8,), device=device, dtype=torch.long)
        self.commit_mrope_buf = torch.zeros((8,), device=device, dtype=torch.long)
        self.commit_kv_len_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self.commit_mtp_len_i32 = torch.zeros((1,), device=device, dtype=torch.int32)

        self._offsets_8 = torch.arange(8, device=device, dtype=torch.long)
        self._offsets_16 = torch.arange(16, device=device, dtype=torch.long)
        self._offsets_4 = torch.arange(4, device=device, dtype=torch.long)
        self._offsets_3 = torch.arange(3, device=device, dtype=torch.long)
        self._m_offsets = torch.arange(self.M, device=device, dtype=torch.long)
        self._qsa_group_arange = torch.arange(self.max_qsa_groups, device=device, dtype=torch.long)
        self._argmax_local_bufs = {
            m: torch.zeros((1, m, 2), device=device, dtype=torch.float32)
            for m in sorted({1, self.M, self.M_tree, 4, 8})
        }
        self._argmax_gather_bufs = {
            m: torch.zeros((self.tp_size, m, 2), device=device, dtype=torch.float32)
            for m in sorted({1, self.M, self.M_tree, 4, 8})
        }

        self.draft_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_graph: Optional[torch.cuda.CUDAGraph] = None
        self.verify_long_graph: Optional[torch.cuda.CUDAGraph] = None
        self.step_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.step_long_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.commit_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.commit_long_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.mtp_commit_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.tree_draft_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.tree_verify_graph: Optional[torch.cuda.CUDAGraph] = None
        self.tree_verify_long_graph: Optional[torch.cuda.CUDAGraph] = None
        self.tree_step_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.tree_long_step_graphs: Dict[int, torch.cuda.CUDAGraph] = {}

        self._capture_all_graphs()

    def _load_sharded_qwen4_weights(self) -> None:
        wm: Dict[str, str] = json.loads(
            (self.qwen4_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
        )["weight_map"]
        handles: Dict[str, Any] = {}

        def _sf(key: str) -> Any:
            sh = wm[key]
            if sh not in handles:
                handles[sh] = safe_open(str(self.qwen4_dir / sh), framework="pt", device="cpu")
            return handles[sh]

        def _full(key: str) -> torch.Tensor:
            return _sf(key).get_tensor(key)

        def _sl(key: str) -> Any:
            return _sf(key).get_slice(key)

        r = self.tp_rank
        dev = self.device
        il = self.inter_local

        self.embed_text_L = (
            _full("model.language_model.embed_tokens.weight").to(dev, torch.bfloat16).contiguous()
        )
        assert self.cfg.vocab_size % self.tp_size == 0
        self.vocab_local = self.cfg.vocab_size // self.tp_size
        self.vocab_offset = r * self.vocab_local
        _lm_sl = _sl("lm_head.weight")
        self.lm_head_local = (
            _lm_sl[self.vocab_offset : self.vocab_offset + self.vocab_local, :]
            .to(torch.bfloat16)
            .to(dev)
            .contiguous()
        )
        # Optimal 152,384-token INT8 draft vocabulary (`0..152,063 + 248,000..248,319` = `76,192` rows/GPU on TP=2):
        _n_sp_tail = self.cfg.vocab_size - 248000
        _n_low = min(248000, int(os.environ.get("QWEN4_DRAFT_LOW_VOCAB", "152384")) - _n_sp_tail)
        _n_low = ((_n_low + (self.tp_size * 8 - 1)) // (self.tp_size * 8)) * (
            self.tp_size * 8
        ) - _n_sp_tail
        _all_d_ids = list(range(0, _n_low)) + list(range(248000, self.cfg.vocab_size))
        _d_per_r = len(_all_d_ids) // self.tp_size
        _my_d_ids = _all_d_ids[r * _d_per_r : (r + 1) * _d_per_r]
        _d_chunks = []
        _i0 = 0
        while _i0 < len(_my_d_ids):
            _i1 = _i0 + 1
            while _i1 < len(_my_d_ids) and _my_d_ids[_i1] == _my_d_ids[_i1 - 1] + 1:
                _i1 += 1
            _d_chunks.append(_lm_sl[_my_d_ids[_i0] : _my_d_ids[_i1 - 1] + 1, :].to(torch.bfloat16))
            _i0 = _i1
        _d_bf16 = torch.cat(_d_chunks, dim=0).to(dev).contiguous()
        self.draft_id_map_local = torch.tensor(_my_d_ids, device=dev, dtype=torch.int32).contiguous()
        self.draft_lm_head_i8: Optional[torch.Tensor] = None
        self.draft_lm_head_sc: Optional[torch.Tensor] = None
        if self.use_draft_head_int8:
            self.draft_lm_head_i8, self.draft_lm_head_sc = _quantize_i8_g128(_d_bf16)
            self.draft_lm_head_local = torch.empty((0, self.dL), device=dev, dtype=torch.bfloat16)
            del _d_bf16
        else:
            self.draft_lm_head_local = _d_bf16
        self.final_hc_norm = (
            _full("model.language_model.hyper_connection_mixer.hc_norm.weight")
            .to(dev, torch.bfloat16)
            .contiguous()
        )
        self.final_hc_down = (
            _full("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
            .to(dev, torch.bfloat16)
            .contiguous()
        )
        self.final_hc_up = (
            _full("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")
            .to(dev, torch.bfloat16)
            .contiguous()
        )

        # The released BF16 PLE table spans 38.15 GiB in total across 128 parts.

        ple_px = f"model.language_model.layers.{self.cfg.ple_layer_idx}.ple"
        n_parts = 128
        assert n_parts % self.tp_size == 0
        sh0_sl = _sl(f"{ple_px}.ple_embedding.ngram_embedding.shard_0.weight")
        rows_per_part = int(sh0_sl.get_shape()[0])
        ple_row_dim = int(sh0_sl.get_shape()[1])
        self.ple_total_rows = n_parts * rows_per_part
        self.ple_uva_dev_ptr = 0
        self._ple_shm_mm = None
        self._ple_shm_fd = None
        use_uva_ple = (self.tp_size <= 4 or os.environ.get("QWEN4_PLE_UVA", "0") == "1") and hasattr(
            self.ext_tp, "register_host_uva_ptr"
        )
        if use_uva_ple:
            import fcntl
            import mmap
            import shutil

            total_bytes = int(self.ple_total_rows) * ple_row_dim * 2
            # Keep existing shared and anonymous mappings. Agree on one per-user,
            # per-model cache before allocating so all ranks take the same barrier.
            import hashlib

            root = Path(os.environ.get("SKYDIVE_SHM_DIR") or "/dev/shm").expanduser()
            fingerprint = hashlib.sha256(str(self.qwen4_dir.resolve()).encode())
            ple_shards = {
                wm[f"{ple_px}.ple_embedding.ngram_embedding.shard_{i}.weight"] for i in range(n_parts)
            }
            for name in sorted(ple_shards):
                st = (self.qwen4_dir / name).stat()
                fingerprint.update(f"{name}:{st.st_size}:{st.st_mtime_ns}".encode())
            shm_dir = root / f"skydive-neo-{os.getuid()}-{fingerprint.hexdigest()[:20]}"
            shm_bin = shm_dir / "ple.bf16"
            shm_ready = shm_dir / "ple.ready"
            shm_lock = shm_dir / "ple.lock"
            share = False
            if self.tp_rank == 0 and root.is_dir():
                try:
                    shm_dir.mkdir(mode=0o700, exist_ok=True)
                    st = shm_dir.stat()
                    if not shm_dir.is_symlink() and st.st_uid == os.getuid() and not (st.st_mode & 0o077):
                        share = (
                            shm_ready.is_file()
                            and shm_bin.is_file()
                            and shm_bin.stat().st_size == total_bytes
                        ) or shutil.disk_usage(shm_dir).free >= total_bytes + (8 << 30)
                except OSError:
                    share = False
            choice = torch.tensor([share], dtype=torch.int32, device=dev)
            dist.broadcast(choice, src=0, group=self.tp_group)
            if choice.item():
                if self.tp_rank == 0:
                    lock_fd = os.open(str(shm_lock), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_EX)
                        if not (
                            shm_ready.is_file()
                            and shm_bin.is_file()
                            and shm_bin.stat().st_size == total_bytes
                        ):
                            print(
                                f"[TP{self.tp_size}-Qwen4-Engine] Populating shared UVA PLE table "
                                f"({total_bytes / (1024**3):.2f} GiB across all engines on node)...",
                                flush=True,
                            )
                            fd_w = os.open(str(shm_bin), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                            os.ftruncate(fd_w, total_bytes)
                            mm_w = mmap.mmap(
                                fd_w,
                                total_bytes,
                                flags=mmap.MAP_SHARED,
                                prot=mmap.PROT_READ | mmap.PROT_WRITE,
                            )
                            dst_u16 = torch.frombuffer(mm_w, dtype=torch.bfloat16).view(
                                self.ple_total_rows, ple_row_dim
                            )
                            for pi in range(n_parts):
                                dst_u16[pi * rows_per_part : (pi + 1) * rows_per_part].copy_(
                                    _full(f"{ple_px}.ple_embedding.ngram_embedding.shard_{pi}.weight").to(
                                        torch.bfloat16
                                    )
                                )
                            mm_w.flush()
                            del dst_u16
                            mm_w.close()
                            os.close(fd_w)
                            shm_ready.write_text("ready\n", encoding="utf-8")
                    finally:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                        os.close(lock_fd)
                dist.barrier(group=self.tp_group)
                self._ple_shm_fd = os.open(str(shm_bin), os.O_RDWR)
                self._ple_shm_mm = mmap.mmap(
                    self._ple_shm_fd,
                    total_bytes,
                    flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                )
                self._ple_host_t = torch.frombuffer(self._ple_shm_mm, dtype=torch.bfloat16)
            else:
                self._ple_shm_mm = mmap.mmap(
                    -1,
                    total_bytes,
                    flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                )
                dst_u16 = torch.frombuffer(self._ple_shm_mm, dtype=torch.bfloat16).view(
                    self.ple_total_rows, ple_row_dim
                )
                for pi in range(n_parts):
                    dst_u16[pi * rows_per_part : (pi + 1) * rows_per_part].copy_(
                        _full(f"{ple_px}.ple_embedding.ngram_embedding.shard_{pi}.weight").to(
                            torch.bfloat16
                        )
                    )
                self._ple_host_t = dst_u16.view(-1)
            uva_ok_local = 0
            uva_ptr_local = 0
            uva_err_msg = ""
            try:
                uva_ptr_local = int(
                    self.ext_tp.register_host_uva_ptr(int(self._ple_host_t.data_ptr()), total_bytes)
                )
                uva_ok_local = 1 if uva_ptr_local != 0 else 0
            except Exception as exc:
                uva_err_msg = str(exc)
                uva_ok_local = 0
            ok_t = torch.tensor([uva_ok_local], device=dev, dtype=torch.int32)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=self.tp_group)
            if int(ok_t.item()) == 1:
                self.ple_uva_dev_ptr = uva_ptr_local
                self.ple_row_start = 0
                self.ple_row_end = self.ple_total_rows
                self.ple_n_rows_local = 0
                self.ple_ngram_local = torch.empty((0, ple_row_dim), device=dev, dtype=torch.bfloat16)
                if self.tp_rank == 0:
                    print(
                        f"[TP{self.tp_size}-Qwen4-Engine] Shared Zero-Copy UVA PLE table mapped -> saved "
                        f"{(total_bytes / self.tp_size) / (1024**3):.2f} GiB HBM3/GPU!",
                        flush=True,
                    )
            else:
                if self.tp_rank == 0:
                    print(
                        f"[TP{self.tp_size}-Qwen4-Engine] UVA pin unavailable ({uva_err_msg[:180]}); "
                        f"falling back to HBM3-sharded PLE ({(total_bytes / self.tp_size) / (1024**3):.2f} GiB/GPU).",
                        flush=True,
                    )
                self._ple_host_t = None
                if self._ple_shm_mm is not None:
                    try:
                        self._ple_shm_mm.close()
                    except Exception:
                        pass
                    self._ple_shm_mm = None
                if self._ple_shm_fd is not None:
                    try:
                        os.close(self._ple_shm_fd)
                    except Exception:
                        pass
                    self._ple_shm_fd = None
                use_uva_ple = False
        if not use_uva_ple:
            parts_per_rk = n_parts // self.tp_size
            p_lo = r * parts_per_rk
            p_hi = p_lo + parts_per_rk
            self.ple_row_start = p_lo * rows_per_part
            self.ple_row_end = p_hi * rows_per_part
            self.ple_ngram_local = (
                torch.cat(
                    [
                        _full(f"{ple_px}.ple_embedding.ngram_embedding.shard_{pi}.weight")
                        for pi in range(p_lo, p_hi)
                    ],
                    dim=0,
                )
                .to(dev, torch.bfloat16)
                .contiguous()
            )
            self.ple_n_rows_local = int(self.ple_ngram_local.shape[0])
        self.ple_multipliers = (
            _full(f"{ple_px}.ple_embedding.layer_multipliers").to(dev, torch.long).contiguous()
        )
        self.ple_vocab_sizes = (
            _full(f"{ple_px}.ple_embedding.ngram_heads_vocab_sizes").to(dev, torch.long).contiguous()
        )
        self.ple_offsets = (
            _full(f"{ple_px}.ple_embedding.ngram_heads_offsets").to(dev, torch.long).contiguous()
        )
        self.ple_kv_proj = (
            torch.cat([_full(f"{ple_px}.key_proj.weight"), _full(f"{ple_px}.value_proj.weight")], dim=0)
            .to(dev, torch.bfloat16)
            .contiguous()
        )  # [10240, 2048]
        self.ple_norm_key = _full(f"{ple_px}.norm_key.weight").to(dev, torch.bfloat16).contiguous()
        self.ple_norm_query = _full(f"{ple_px}.norm_query.weight").to(dev, torch.bfloat16).contiguous()
        self.ple_norm_conv = _full(f"{ple_px}.norm_conv.weight").to(dev, torch.bfloat16).contiguous()
        self.ple_conv_w = (
            _full(f"{ple_px}.conv1d.weight").squeeze(1).to(dev, torch.bfloat16).contiguous()
        )  # [8192, 4]
        self.ple_conv_w_3d = self.ple_conv_w.unsqueeze(1).contiguous()

        self.layers: List[ShardedQwen4Layer] = []
        self.fa_indices: List[int] = []
        fa_slot = 0
        gdn_slot = 0
        q_row = self.n_q_local * 512
        kv_row = self.n_kv_local * 256
        o_col = self.n_q_local * 256
        dk_loc = self.gdn_k_local * 128
        dv_loc = self.gdn_v_local * 128

        for li in range(self.num_layers):
            px = f"model.language_model.layers.{li}"
            ltype = self.cfg.layer_types[li]
            attn_hc_norm = (
                _full(f"{px}.attn_hyper_connection.hc_norm.weight").to(dev, torch.bfloat16).contiguous()
            )
            attn_hc_di = (
                F.pad(
                    torch.cat(
                        [
                            _full(f"{px}.attn_hyper_connection.input_mix_weight_down.weight"),
                            _full(f"{px}.attn_hyper_connection.block_inject_weight.weight"),
                        ],
                        dim=0,
                    ),
                    (0, 0, 0, 12),
                )
                .to(dev, torch.bfloat16)
                .contiguous()
            )
            attn_hc_up = (
                _full(f"{px}.attn_hyper_connection.input_mix_weight_up.weight")
                .to(dev, torch.bfloat16)
                .contiguous()
            )

            mlp_hc_norm = (
                _full(f"{px}.mlp_hyper_connection.hc_norm.weight").to(dev, torch.bfloat16).contiguous()
            )
            mlp_hc_di = (
                F.pad(
                    torch.cat(
                        [
                            _full(f"{px}.mlp_hyper_connection.input_mix_weight_down.weight"),
                            _full(f"{px}.mlp_hyper_connection.block_inject_weight.weight"),
                        ],
                        dim=0,
                    ),
                    (0, 0, 0, 12),
                )
                .to(dev, torch.bfloat16)
                .contiguous()
            )
            mlp_hc_up = (
                _full(f"{px}.mlp_hyper_connection.input_mix_weight_up.weight")
                .to(dev, torch.bfloat16)
                .contiguous()
            )

            gu_sl = _sl(f"{px}.mlp.experts.gate_up_proj")
            g_tp = gu_sl[:, r * il : (r + 1) * il, :].to(torch.bfloat16)
            u_tp = gu_sl[:, 512 + r * il : 512 + (r + 1) * il, :].to(torch.bfloat16)
            raw_gu = torch.cat([g_tp, u_tp], dim=1).to(dev).contiguous()
            raw_dn = (
                _sl(f"{px}.mlp.experts.down_proj")[:, :, r * il : (r + 1) * il]
                .to(torch.bfloat16)
                .to(dev)
                .contiguous()
            )
            if self.moe_quant == "hybrid":
                # Keep all 10 QSA full-attention layers + boundary GDN layers (0..3, 36..39) + audio-coupled layers in 7-bit INT8;

                ly_quant = (
                    "int8"
                    if (ltype == "full_attention" or li < 4 or li >= 36 or li in self.l_layer_to_st)
                    else "int4"
                )
            else:
                ly_quant = self.moe_quant

            w_gu_q: Optional[torch.Tensor] = None
            s_gu_q: Optional[torch.Tensor] = None
            w_dn_q: Optional[torch.Tensor] = None
            s_dn_q: Optional[torch.Tensor] = None
            if ly_quant == "int8":
                w_gu_q, s_gu_q = _quantize_i8_g128(raw_gu)
                w_dn_q, s_dn_q = _quantize_i8_g128(raw_dn)
                w_gu_tp = None
                w_dn_tp = None
                w_gu_tp_t = None
                w_dn_tp_t = None
                del raw_gu, raw_dn
            elif ly_quant == "int4":
                w_gu_q, s_gu_q = _quantize_u4_g64(raw_gu)
                w_dn_q, s_dn_q = _quantize_u4_g64(raw_dn)
                w_gu_tp = None
                w_dn_tp = None
                w_gu_tp_t = None
                w_dn_tp_t = None
                del raw_gu, raw_dn
            else:
                w_gu_tp = raw_gu
                w_dn_tp = raw_dn
                w_gu_tp_t = w_gu_tp.transpose(1, 2)
                w_dn_tp_t = w_dn_tp.transpose(1, 2)
            sh_g = _full(f"{px}.mlp.shared_expert.gate_proj.weight")[r * il : (r + 1) * il, :]
            sh_u = _full(f"{px}.mlp.shared_expert.up_proj.weight")[r * il : (r + 1) * il, :]
            w_pgs = (
                F.pad(
                    torch.cat(
                        [
                            _full(f"{px}.mlp.gate.weight"),
                            _full(f"{px}.mlp.shared_expert_gate.weight"),
                            sh_g,
                            sh_u,
                        ],
                        dim=0,
                    ),
                    (0, 0, 0, 15),
                )
                .to(dev, torch.bfloat16)
                .contiguous()
            )
            w_sh_dn_tp = (
                _full(f"{px}.mlp.shared_expert.down_proj.weight")[:, r * il : (r + 1) * il]
                .to(dev, torch.bfloat16)
                .contiguous()
            )

            if ltype == "full_attention":
                slot = fa_slot
                fa_slot += 1
                self.fa_indices.append(li)
                q_loc = _full(f"{px}.self_attn.q_proj.weight")[r * q_row : (r + 1) * q_row, :]
                k_loc = _full(f"{px}.self_attn.k_proj.weight")[
                    self.kv_start * 256 : self.kv_start * 256 + kv_row, :
                ]
                v_loc = _full(f"{px}.self_attn.v_proj.weight")[
                    self.kv_start * 256 : self.kv_start * 256 + kv_row, :
                ]
                qkv_w = torch.cat([q_loc, k_loc, v_loc], dim=0).to(dev, torch.bfloat16).contiguous()
                o_local = (
                    _full(f"{px}.self_attn.o_proj.weight")[:, r * o_col : (r + 1) * o_col]
                    .to(dev, torch.bfloat16)
                    .contiguous()
                )
                q_norm = _full(f"{px}.self_attn.q_norm.weight").to(dev, torch.bfloat16).contiguous()
                k_norm = _full(f"{px}.self_attn.k_norm.weight").to(dev, torch.bfloat16).contiguous()
                idx_qk = (
                    _full(f"{px}.self_attn.indexer.index_qk_proj.weight")
                    .to(dev, torch.bfloat16)
                    .contiguous()
                )
                idx_k_only = idx_qk[4 * 128 :, :].contiguous()
                idx_qn = (
                    _full(f"{px}.self_attn.indexer.q_layernorm.weight")
                    .to(dev, torch.bfloat16)
                    .contiguous()
                )
                idx_kn = (
                    _full(f"{px}.self_attn.indexer.k_layernorm.weight")
                    .to(dev, torch.bfloat16)
                    .contiguous()
                )
                self.layers.append(
                    ShardedQwen4Layer(
                        layer_idx=li,
                        layer_type=ltype,
                        slot_idx=slot,
                        attn_hc_norm=attn_hc_norm,
                        attn_hc_di=attn_hc_di,
                        attn_hc_up=attn_hc_up,
                        mlp_hc_norm=mlp_hc_norm,
                        mlp_hc_di=mlp_hc_di,
                        mlp_hc_up=mlp_hc_up,
                        w_pgs=w_pgs,
                        w_gu_tp=w_gu_tp,
                        w_dn_tp=w_dn_tp,
                        w_gu_tp_t=w_gu_tp_t,
                        w_dn_tp_t=w_dn_tp_t,
                        w_sh_dn_tp=w_sh_dn_tp,
                        w_gu_q=w_gu_q,
                        s_gu_q=s_gu_q,
                        w_dn_q=w_dn_q,
                        s_dn_q=s_dn_q,
                        moe_quant=ly_quant,
                        qkv_w=qkv_w,
                        o_local=o_local,
                        q_norm=q_norm,
                        k_norm=k_norm,
                        idx_qk_proj=idx_qk,
                        idx_k_proj=idx_k_only,
                        idx_q_norm=idx_qn,
                        idx_k_norm=idx_kn,
                    )
                )
            else:
                slot = gdn_slot
                gdn_slot += 1
                in_qkv = _full(f"{px}.linear_attn.in_proj_qkv.weight")
                q_g = in_qkv[r * dk_loc : (r + 1) * dk_loc, :]
                k_g = in_qkv[2048 + r * dk_loc : 2048 + (r + 1) * dk_loc, :]
                v_g = in_qkv[4096 + r * dv_loc : 4096 + (r + 1) * dv_loc, :]
                z_g = _full(f"{px}.linear_attn.in_proj_z.weight")[r * dv_loc : (r + 1) * dv_loc, :]
                a_g = _full(f"{px}.linear_attn.in_proj_a.weight")[
                    r * self.gdn_v_local : (r + 1) * self.gdn_v_local, :
                ]
                b_g = _full(f"{px}.linear_attn.in_proj_b.weight")[
                    r * self.gdn_v_local : (r + 1) * self.gdn_v_local, :
                ]
                qzab_raw = torch.cat([q_g, k_g, v_g, z_g, a_g, b_g], dim=0).to(torch.bfloat16)
                r_qz = int(qzab_raw.shape[0])
                r_pad = ((r_qz + 63) // 64) * 64
                if r_pad > r_qz:
                    qzab_w = torch.zeros((r_pad, self.dL), device=dev, dtype=torch.bfloat16)
                    qzab_w[:r_qz].copy_(qzab_raw.to(dev))
                else:
                    qzab_w = qzab_raw.to(dev).contiguous()

                cw_full = _full(f"{px}.linear_attn.conv1d.weight").squeeze(1)
                conv1d_w = (
                    torch.cat(
                        [
                            cw_full[r * dk_loc : (r + 1) * dk_loc, :],
                            cw_full[2048 + r * dk_loc : 2048 + (r + 1) * dk_loc, :],
                            cw_full[4096 + r * dv_loc : 4096 + (r + 1) * dv_loc, :],
                        ],
                        dim=0,
                    )
                    .to(dev, torch.bfloat16)
                    .contiguous()
                )
                A_log = (
                    _full(f"{px}.linear_attn.A_log")[r * self.gdn_v_local : (r + 1) * self.gdn_v_local]
                    .to(dev, torch.float32)
                    .contiguous()
                )
                dt_bias = (
                    _full(f"{px}.linear_attn.dt_bias")[r * self.gdn_v_local : (r + 1) * self.gdn_v_local]
                    .to(dev, torch.float32)
                    .contiguous()
                )
                gdn_norm = _full(f"{px}.linear_attn.norm.weight").to(dev, torch.bfloat16).contiguous()
                gdn_o_local = (
                    _full(f"{px}.linear_attn.out_proj.weight")[:, r * dv_loc : (r + 1) * dv_loc]
                    .to(dev, torch.bfloat16)
                    .contiguous()
                )
                self.layers.append(
                    ShardedQwen4Layer(
                        layer_idx=li,
                        layer_type=ltype,
                        slot_idx=slot,
                        attn_hc_norm=attn_hc_norm,
                        attn_hc_di=attn_hc_di,
                        attn_hc_up=attn_hc_up,
                        mlp_hc_norm=mlp_hc_norm,
                        mlp_hc_di=mlp_hc_di,
                        mlp_hc_up=mlp_hc_up,
                        w_pgs=w_pgs,
                        w_gu_tp=w_gu_tp,
                        w_dn_tp=w_dn_tp,
                        w_gu_tp_t=w_gu_tp_t,
                        w_dn_tp_t=w_dn_tp_t,
                        w_sh_dn_tp=w_sh_dn_tp,
                        w_gu_q=w_gu_q,
                        s_gu_q=s_gu_q,
                        w_dn_q=w_dn_q,
                        s_dn_q=s_dn_q,
                        moe_quant=ly_quant,
                        qzab_w=qzab_w,
                        gdn_o_local=gdn_o_local,
                        conv1d_w=conv1d_w,
                        A_log=A_log,
                        dt_bias=dt_bias,
                        gdn_norm=gdn_norm,
                    )
                )

        handles.clear()
        self.n_fa = fa_slot
        self.n_gdn = gdn_slot
        assert self.n_fa == 10 and self.n_gdn == 30

    def populate_bf16_prefill_cache(self, reserve_free_gb: float = 4.0) -> int:
        """Pre-dequantize as many quantized MoE layers into spare HBM3 as fit (leaving `reserve_free_gb` headroom across
        all TP ranks) so `T > 16` 720p visual, multi-image folding, and long-context compression prefills execute pure
        Hopper `torch._grouped_mm` BF16 Tensor Core GEMMs with 0.00ms dequant overhead, while decode keeps 2x-3.6x
        quantized MoE HBM3 bandwidth!"""
        if self.moe_quant == "bf16":
            if self.tp_rank == 0:
                free_b, tot_b = torch.cuda.mem_get_info(self.device)
                print(
                    f"[TP{self.tp_size}-Qwen4-Engine] All 40 layers natively resident in BF16 "
                    f"(Rank-0 free VRAM: {free_b / (1024**3):.2f}/{tot_b / (1024**3):.2f} GiB).",
                    flush=True,
                )
            return self.num_layers

        torch.cuda.synchronize(self.device)
        already_cached = sum(1 for ly in self.layers if ly.w_gu_tp_t is not None)
        if already_cached == self.num_layers:
            return already_cached
        free_b, tot_b = torch.cuda.mem_get_info(self.device)
        min_free_t = torch.tensor([int(free_b)], device=self.device, dtype=torch.int64)
        dist.all_reduce(min_free_t, op=dist.ReduceOp.MIN, group=self.tp_group)
        avail_bytes = max(0, int(min_free_t.item()) - int(float(reserve_free_gb) * (1024**3)))
        per_layer_bytes = 256 * (2 * self.inter_local + self.inter_local) * self.dL * 2
        add_budget = avail_bytes // max(1, per_layer_bytes)
        newly_added = 0
        cached = 0
        for li in range(self.num_layers):
            ly = self.layers[li]
            if ly.w_gu_tp_t is not None:
                cached += 1
                continue
            if newly_added >= add_budget:
                continue
            gu_bf = torch.empty(
                (256, 2 * self.inter_local, self.dL), device=self.device, dtype=torch.bfloat16
            )
            dn_bf = torch.empty(
                (256, self.dL, self.inter_local), device=self.device, dtype=torch.bfloat16
            )
            if ly.moe_quant == "int8":
                self.ext_tp.qwen4_dequant_i8_g128_bf16(ly.w_gu_q, ly.s_gu_q, gu_bf)
                self.ext_tp.qwen4_dequant_i8_g128_bf16(ly.w_dn_q, ly.s_dn_q, dn_bf)
            else:
                self.ext_tp.qwen4_dequant_u4_g64_bf16(ly.w_gu_q, ly.s_gu_q, gu_bf)
                self.ext_tp.qwen4_dequant_u4_g64_bf16(ly.w_dn_q, ly.s_dn_q, dn_bf)
            ly.w_gu_tp_t = gu_bf.transpose(1, 2)
            ly.w_dn_tp_t = dn_bf.transpose(1, 2)
            newly_added += 1
            cached += 1
        if (
            cached == self.num_layers
            and self.mtp.w_gu_tp_t is None
            and (avail_bytes - newly_added * per_layer_bytes) >= per_layer_bytes
        ):
            gu_m = torch.empty(
                (256, 2 * self.inter_local, self.dL), device=self.device, dtype=torch.bfloat16
            )
            dn_m = torch.empty((256, self.dL, self.inter_local), device=self.device, dtype=torch.bfloat16)
            if self.mtp.moe_quant == "int8":
                self.ext_tp.qwen4_dequant_i8_g128_bf16(self.mtp.w_gu_q, self.mtp.s_gu_q, gu_m)
                self.ext_tp.qwen4_dequant_i8_g128_bf16(self.mtp.w_dn_q, self.mtp.s_dn_q, dn_m)
            else:
                self.ext_tp.qwen4_dequant_u4_g64_bf16(self.mtp.w_gu_q, self.mtp.s_gu_q, gu_m)
                self.ext_tp.qwen4_dequant_u4_g64_bf16(self.mtp.w_dn_q, self.mtp.s_dn_q, dn_m)
            self.mtp.w_gu_tp_t = gu_m.transpose(1, 2)
            self.mtp.w_dn_tp_t = dn_m.transpose(1, 2)
        torch.cuda.synchronize(self.device)
        if self.tp_rank == 0:
            free_after, _ = torch.cuda.mem_get_info(self.device)
            print(
                f"[TP{self.tp_size}-Qwen4-Engine] Quantized MoE decode={self.moe_quant.upper()} "
                f"(draft_head_i8={self.use_draft_head_int8}); pre-cached {cached}/{self.num_layers} BF16 prefill layers "
                f"(Rank-0 free VRAM: {free_after / (1024**3):.2f}/{tot_b / (1024**3):.2f} GiB).",
                flush=True,
            )
        return cached

    def embed_ids(
        self,
        tok_ids: torch.Tensor,
        neutral_vec: Optional[torch.Tensor] = None,
        audio_cont_vec: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tok_ids = tok_ids.to(self.device, non_blocking=True)
        safe = tok_ids.clamp(min=0, max=self.cfg.vocab_size - 1)
        emb = F.embedding(safe, self.embed_text_L)
        if neutral_vec is not None:
            emb = torch.where(
                (tok_ids == -1).unsqueeze(-1), neutral_vec.to(emb.dtype).view(1, 1, -1), emb
            )
        if audio_cont_vec is not None:
            emb = torch.where(
                (tok_ids == -2).unsqueeze(-1), audio_cont_vec.to(emb.dtype).view(1, 1, -1), emb
            )
        ple_ids = torch.where(tok_ids >= 0, safe, torch.full_like(safe, self.eos_token_id))
        return emb, ple_ids

    def _detect_and_verify_gdn_state_layout(self) -> bool:
        assert _fla_chunk_gdr is not None
        dev = self.device
        H_k, H_v, D = self.gdn_k_local, self.gdn_v_local, 128
        g = torch.Generator(device=dev)
        g.manual_seed(1234)
        q = F.normalize(
            torch.randn((1, 4, H_k, D), device=dev, dtype=torch.bfloat16, generator=g), dim=-1
        )
        k = F.normalize(
            torch.randn((1, 4, H_k, D), device=dev, dtype=torch.bfloat16, generator=g), dim=-1
        )
        v = torch.randn((1, 4, H_v, D), device=dev, dtype=torch.bfloat16, generator=g)
        gv = -0.2 * torch.rand((1, 4, H_v), device=dev, dtype=torch.float32, generator=g)
        bv = 0.3 * torch.rand((1, 4, H_v), device=dev, dtype=torch.float32, generator=g)
        q_rep = q.repeat_interleave(H_v // H_k, dim=2).contiguous()
        k_rep = k.repeat_interleave(H_v // H_k, dim=2).contiguous()
        y_ref, st_ref = _fla_chunk_gdr(
            q_rep,
            k_rep,
            v,
            g=gv,
            beta=bv,
            initial_state=None,
            output_final_state=True,
            use_qk_l2norm_in_kernel=False,
        )
        q_c = torch.cat(
            [q.reshape(1, 4, -1), k.reshape(1, 4, -1), v.reshape(1, 4, -1)], dim=-1
        ).contiguous()
        A_log = torch.zeros((H_v,), device=dev, dtype=torch.float32)
        dt_bias = torch.zeros((H_v,), device=dev, dtype=torch.float32)
        a_in = torch.log(torch.expm1((-gv).clamp_min(1e-6))).to(torch.bfloat16)
        b_in = torch.logit(bv.clamp(1e-5, 1.0 - 1e-5)).to(torch.bfloat16)
        qzab = torch.cat(
            [q_c, torch.zeros((1, 4, H_v * D), device=dev, dtype=torch.bfloat16), a_in, b_in], dim=-1
        ).contiguous()
        a_off = q_c.shape[-1] + H_v * D
        b_off = a_off + H_v

        st_kv = torch.zeros((H_v, D, D), device=dev, dtype=torch.float32)
        y_kv = self.ext_tp.gdn_mstep_recurrent_snap_bf16(
            q_c, qzab, A_log, dt_bias, st_kv, None, H_k, H_v, a_off, b_off, 0, 1, False, False
        )
        err_kv = (st_kv - st_ref[0]).abs().max().item()
        err_vk = (st_kv.transpose(-1, -2) - st_ref[0]).abs().max().item()
        y_err = (y_kv.float() - y_ref.float()).abs().max().item()
        is_vk = err_vk < err_kv
        if self.tp_rank == 0:
            print(
                f"[TP{self.tp_size}-Qwen4-Engine] Verified register M-step GDN kernel "
                f"(H_k={H_k}, H_v={H_v}, state_is_vk={is_vk}, y_err={y_err:.2e})!",
                flush=True,
            )
        assert y_err < 5e-3, f"Qwen4 GDN M-step parity failed: y_err={y_err}"
        return is_vk

    def _compute_ple_ngram_ids_with_ctx(
        self, ple_ids_2d: torch.Tensor, prev_ctx_1d: torch.Tensor
    ) -> torch.Tensor:
        """CUDA-Graph-safe exact 2-gram + 3-gram hashed `[1, T, 16]` PLE index computation with EOS reset."""
        T = int(ple_ids_2d.shape[1])
        hist = torch.cat([prev_ctx_1d.view(1, 2), ple_ids_2d.long()], dim=-1)  # [1, S = T + 2]
        S = T + 2
        positions = torch.arange(S, device=self.device, dtype=torch.long)
        eos_pos = torch.where(hist == self.eos_token_id, positions, -1)
        prev_eos_inc = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat([eos_pos.new_full((1, 1), -1), prev_eos_inc[:, :-1]], dim=1)
        pos_in_seg = positions.unsqueeze(0) - (prev_eos + 1)

        s0 = hist
        # shift = 1
        g1 = (positions - 1).clamp_min(0).unsqueeze(0)
        s1 = torch.where(
            (pos_in_seg >= 1) & (positions.unsqueeze(0) >= 1), hist.gather(1, g1), self.eos_token_id
        )
        # shift = 2
        g2 = (positions - 2).clamp_min(0).unsqueeze(0)
        s2 = torch.where(
            (pos_in_seg >= 2) & (positions.unsqueeze(0) >= 2), hist.gather(1, g2), self.eos_token_id
        )

        m0 = self.ple_multipliers[0]
        m1 = self.ple_multipliers[1]
        m2 = self.ple_multipliers[2]

        mix2 = torch.bitwise_xor(s0 * m0, s1 * m1)
        b2 = torch.remainder(
            mix2.unsqueeze(-1), self.ple_vocab_sizes[:8].view(1, 1, 8)
        ) + self.ple_offsets[:8].view(1, 1, 8)
        mix3 = torch.bitwise_xor(mix2, s2 * m2)
        b3 = torch.remainder(
            mix3.unsqueeze(-1), self.ple_vocab_sizes[8:16].view(1, 1, 8)
        ) + self.ple_offsets[8:16].view(1, 1, 8)
        return torch.cat([b2[:, -T:], b3[:, -T:]], dim=-1).contiguous()  # [1, T, 16]

    def _lookup_ple_hbm3_tp(self, ngram_ids: torch.Tensor, *, allow_p2p: bool) -> torch.Tensor:
        """Exact PLE embedding lookup (`0.0` ULP difference): Zero-Copy UVA when `tp_size<=4`, HBM3-sharded when `tp_size==8`."""
        if getattr(self, "ple_uva_dev_ptr", 0) != 0:
            return self.ext_tp.qwen4_ple_uva_lookup_bf16(
                ngram_ids.contiguous(), int(self.ple_uva_dev_ptr), int(self.ple_total_rows)
            )
        T = int(ngram_ids.shape[1])
        in_shard = (ngram_ids >= self.ple_row_start) & (ngram_ids < self.ple_row_end)
        local_idx = (ngram_ids - self.ple_row_start).clamp(0, self.ple_n_rows_local - 1)
        part = F.embedding(local_idx, self.ple_ngram_local)
        part = (
            torch.where(in_shard.unsqueeze(-1), part, torch.zeros_like(part))
            .reshape(1, T, self.dL)
            .contiguous()
        )
        if allow_p2p and T <= 16 and self.p2p.enabled:
            return self.p2p.allreduce_bf16(part)
        dist.all_reduce(part, group=self.tp_group)
        return part

    def _apply_ple_layer1(
        self,
        hyper: torch.Tensor,  # [1, T, 8192]
        ple_ids_2d: torch.Tensor,  # [1, T] long
        slot_id: int,
        *,
        save_snap: bool,
        update_ctx_inplace: bool,
        d_ple_emb: Optional[torch.Tensor] = None,
        tree_parent_i32: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ext = self.ext_tp
        T = int(hyper.shape[1])
        prev_ctx = self.ple_ctx_arena[slot_id]
        if getattr(self, "ple_uva_dev_ptr", 0) != 0 and T <= 32:
            emb = ext.qwen4_ple_fused_uva_lookup_tree_bf16(
                prev_ctx,
                ple_ids_2d.contiguous(),
                tree_parent_i32,
                self.ple_multipliers,
                self.ple_vocab_sizes,
                self.ple_offsets,
                int(self.ple_uva_dev_ptr),
                int(self.eos_token_id),
                int(self.ple_total_rows),
            )
        else:
            assert tree_parent_i32 is None
            ngram_ids = self._compute_ple_ngram_ids_with_ctx(ple_ids_2d, prev_ctx)
            emb = self._lookup_ple_hbm3_tp(ngram_ids, allow_p2p=(T <= 32))
        if d_ple_emb is not None:
            emb = (emb + d_ple_emb.to(torch.bfloat16)).contiguous()

        kv_ple = F.linear(emb, self.ple_kv_proj)  # [1, T, 10240]
        key_raw = kv_ple[..., :8192].contiguous()
        val = kv_ple[..., 8192:].contiguous()
        key_n = ext.qwen4_grouped_gemma_rmsnorm_bf16(
            key_raw, self.ple_norm_key, 2048, self.eps
        ).unflatten(-1, (4, 2048))
        qry_n = ext.qwen4_grouped_gemma_rmsnorm_bf16(
            hyper, self.ple_norm_query, 2048, self.eps
        ).unflatten(-1, (4, 2048))

        gate = (key_n * qry_n).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(2048.0))
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_val = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2).to(torch.bfloat16).contiguous()
        gated_val_n = ext.qwen4_grouped_gemma_rmsnorm_bf16(gated_val, self.ple_norm_conv, 2048, self.eps)

        if T <= 32 or save_snap:
            out_hyper = ext.qwen4_ple_conv1d_d3_tree_bf16(
                hyper,
                gated_val,
                gated_val_n,
                self.ple_conv_w,
                self.ple_conv_arena[slot_id],
                self.ple_conv_snap if save_snap else None,
                tree_parent_i32,
                save_snap,
            )
        else:
            # Large prefill (`T > 16`): exact F.conv1d with dilation=3 + 9-step state update
            gvn_t = gated_val_n.transpose(1, 2)  # [1, 8192, T]
            cat_in = torch.cat(
                [self.ple_conv_arena[slot_id].unsqueeze(0), gvn_t], dim=-1
            )  # [1, 8192, T + 9]
            self.ple_conv_arena[slot_id].copy_(cat_in[0, :, -9:])
            c_out = F.conv1d(
                cat_in, self.ple_conv_w_3d, bias=None, padding=0, dilation=3, groups=self.hc_dim
            )
            out_hyper = hyper + gated_val + F.silu(c_out).transpose(1, 2).to(torch.bfloat16)

        if update_ctx_inplace:
            hist_tail = torch.cat([prev_ctx.view(2), ple_ids_2d.reshape(-1)], dim=0)[-2:]
            self.ple_ctx_arena[slot_id].copy_(hist_tail)
        return out_hyper

    def _tp_argmax_m(self, h_2d: torch.Tensor, M: int) -> torch.Tensor:
        if M == 1 and self.p2p.enabled and self.tp_size in (2, 4, 8):
            return self.p2p.lm_head_gemv1_argmax_global(
                h_2d,
                self.lm_head_local,
                self._lm_cta_partial_u64,
                self._lm_cta_retire_i32,
                self.vocab_offset,
            )
        logits = F.linear(h_2d, self.lm_head_local)
        max_v, max_i = logits.max(dim=-1)
        return self.p2p.argmax_global(max_v, max_i, self.vocab_offset)

    @torch.no_grad()
    def sample_live_next_token_masked(
        self,
        allowed_local_mask: torch.Tensor,
        *,
        temperature: float = 0.0,
        rng_seed: int = 0,
    ) -> int:
        h0 = self.last_hidden_arena[SLOT_LIVE][0]  # [1, dL]
        logits = F.linear(h0, self.lm_head_local).float().squeeze(0)
        logits = logits.masked_fill(~allowed_local_mask, -1e30)
        if float(temperature) <= 1e-5:
            max_v, max_i = logits.max(dim=-1)
            if self.p2p.enabled:
                return int(
                    self.p2p.argmax_global(max_v.unsqueeze(0), max_i.unsqueeze(0), self.vocab_offset)[
                        0
                    ].item()
                )
            loc_buf = self._argmax_local_bufs[1]
            gat_buf = self._argmax_gather_bufs[1]
            loc_buf[0, 0, 0] = max_v
            loc_buf[0, 0, 1] = (max_i + self.vocab_offset).float()
            dist.all_gather_into_tensor(gat_buf, loc_buf, group=self.tp_group)
            best_r = int(gat_buf[:, 0, 0].argmax().item())
            return int(gat_buf[best_r, 0, 1].item())
        scaled = logits / float(temperature)
        return self._tp_gumbel_sample_row(scaled, rng_seed + 31)

    def _tp_draft_argmax_1(self, h_1_2d: torch.Tensor) -> torch.Tensor:
        if self.p2p.enabled and self.tp_size in (2, 4, 8):
            if self.draft_lm_head_i8 is not None and self.draft_lm_head_sc is not None:
                return self.p2p.lm_head_i8_gemv1_argmax_global(
                    h_1_2d,
                    self.draft_lm_head_i8,
                    self.draft_lm_head_sc,
                    self._lm_cta_partial_u64,
                    self._lm_cta_retire_i32,
                    0,
                    self.draft_id_map_local,
                )
            return self.p2p.lm_head_gemv1_argmax_global(
                h_1_2d,
                self.draft_lm_head_local,
                self._lm_cta_partial_u64,
                self._lm_cta_retire_i32,
                0,
                self.draft_id_map_local,
            )
        return self._tp_argmax_m(h_1_2d, 1)

    def _draft_topk4_local(self, h_mb_2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.draft_lm_head_i8 is not None and self.draft_lm_head_sc is not None:
            tv, ti = self.ext_tp.qwen4_draft_lm_head_i8_topk4_bf16(
                h_mb_2d.contiguous(),
                self.draft_lm_head_i8,
                self.draft_lm_head_sc,
                self._draft_topk_cta_v,
                self._draft_topk_cta_i,
            )
            return tv, ti
        return torch.topk(F.linear(h_mb_2d, self.draft_lm_head_local), 4, dim=-1)

    def _update_cached_qsa_groups(
        self,
        slot_id: int,
        slot: int,
        ly: ShardedQwen4Layer,
        start_len: int,
        end_len: int,
    ) -> None:
        """Incrementally populate newly completed 4-token QSA compressed key groups in `idx_comp_kg_arena[slot_id]`."""
        g_prev = start_len // 4
        g_now = end_len // 4
        if g_now <= g_prev:
            return
        n_new_g = g_now - g_prev
        tok_lo = g_prev * 4
        tok_hi = g_now * 4
        ki_blk = self.idx_raw_k_arena[slot_id][slot, :, tok_lo:tok_hi].view(1, n_new_g, 4, 128)
        cg32 = self.pos_cos_arena[slot_id][:, tok_lo:tok_hi:4, :, :]
        sg32 = self.pos_sin_arena[slot_id][:, tok_lo:tok_hi:4, :, :]
        kg_new = qwen4_rms_norm(
            ki_blk.float().mean(dim=2).to(torch.bfloat16), ly.idx_k_norm, eps=self.eps
        )  # type: ignore[arg-type]
        kg_new = apply_partial_rope_bthd(kg_new.unsqueeze(2), cg32, sg32, 64).squeeze(2)
        self.idx_comp_kg_arena[slot_id][slot, :, g_prev:g_now].copy_(kg_new)

    def _ensure_live_qsa_groups_synced(self, target_len: int) -> None:
        meta = self.arena_meta[SLOT_LIVE]
        synced = int(meta.qsa_synced_len)
        if (target_len // 4) > (synced // 4):
            self.ext_tp.qwen4_qsa_sync_committed_groups_bf16(
                self.live_idx_raw_k_buf,
                self._fa_idx_k_norm_all,
                self.live_pos_cos_buf[0],
                self.live_pos_sin_buf[0],
                self.live_idx_kg_buf,
                int(synced),
                int(target_len),
                self.eps,
            )
        meta.qsa_synced_len = int(target_len)

    def _sync_live_qsa_groups_after_step(self, prev_len: int, new_len: int) -> None:
        _ = (prev_len, new_len)

    def _run_qsa_sparse_attention_long(
        self,
        slot_id: int,
        ly: ShardedQwen4Layer,
        qk_idx: torch.Tensor,  # [1, T_q, 640] precomputed F.linear(x_q, ly.idx_qk_proj)
        q_rot: torch.Tensor,  # [1, T_q, n_q_local, 256]
        cos_q: torch.Tensor,  # [1, T_q, 1, 32] fp32
        sin_q: torch.Tensor,  # [1, T_q, 1, 32] fp32
        start_len: int,
        T_q: int,
    ) -> torch.Tensor:
        """Fast exact `Qwen4MoeTextQSAIndexer` (`budget=2048, compress_ratio=4`) sparse attention for `end_len > 2048`
        (zero `torch.searchsorted`, zero `repeat_interleave(8)` KV copy!)."""
        slot = ly.slot_idx
        end_len = start_len + T_q
        assert ly.idx_q_norm is not None and ly.idx_k_norm is not None

        g_done = end_len // 4
        if g_done <= 512:
            cuq = torch.tensor([0, T_q], device=self.device, dtype=torch.int32)
            cuk = torch.tensor([0, end_len], device=self.device, dtype=torch.int32)
            return _fa_varlen_func(
                q_rot.reshape(T_q, self.n_q_local, 256),
                self.k_arena[slot_id][slot, :, :end_len].reshape(end_len, self.n_kv_local, 256),
                self.v_arena[slot_id][slot, :, :end_len].reshape(end_len, self.n_kv_local, 256),
                cu_seqlens_q=cuq,
                cu_seqlens_k=cuk,
                max_seqlen_q=T_q,
                max_seqlen_k=end_len,
                causal=True,
            ).view(1, T_q, self.n_q_local, 256)

        qi = qwen4_rms_norm(qk_idx[..., : 4 * 128].view(1, T_q, 4, 128), ly.idx_q_norm, eps=self.eps)
        qi = apply_partial_rope_bthd(qi, cos_q, sin_q, 64)

        kg = self.idx_comp_kg_arena[slot_id][slot, 0, :g_done]  # [g_done, 128] bf16
        # BF16 Tensor Core matmul -> FP32 ReLU sum across 4 indexer heads
        scores_4h = torch.matmul(qi[0].reshape(T_q * 4, 128), kg.t()).float().view(T_q, 4, g_done)
        scores = scores_4h.relu().sum(dim=1) * (1.0 / math.sqrt(128.0))  # [T_q, g_done]

        q_counts = torch.arange(start_len + 1, end_len + 1, device=self.device, dtype=torch.long)  # [T_q]
        comp_groups = q_counts >> 2  # [T_q]
        g_idx = torch.arange(g_done, device=self.device, dtype=torch.long).unsqueeze(0)
        scores = scores.masked_fill(g_idx >= comp_groups.unsqueeze(1), float("-inf"))
        top_v, top_g = scores.topk(512, dim=-1)  # [T_q, 512]

        k_full = self.k_arena[slot_id][slot, :, :end_len]
        v_full = self.v_arena[slot_id][slot, :, :end_len]

        top_g_safe = top_g.masked_fill(top_v == float("-inf"), -1).contiguous()
        t_start = (comp_groups << 2).contiguous()
        q_cnt_c = q_counts.contiguous()
        if T_q <= 32:
            zero_gate = torch.zeros(
                (1, T_q, self.n_q_local * 512), device=self.device, dtype=torch.bfloat16
            )
            return (
                self.ext_tp.qwen4_qsa_sparse_gqa_decode_gated_bf16(
                    q_rot,
                    k_full[0],
                    v_full[0],
                    None,
                    None,
                    top_g_safe,
                    t_start,
                    q_cnt_c,
                    None,
                    zero_gate,
                    self._tree_attn_ml,
                    self._tree_attn_o,
                    self.n_q_local,
                    self.n_kv_local,
                ).view(1, T_q, self.n_q_local, 256)
                * 2.0
            )

        # Fixed 256-token tile scratch (~68 MiB max, zero unbounded VRAM growth even at T_q=32K!)
        tile = 256
        if getattr(self, "_prefill_tile_ml", None) is None:
            self._prefill_tile_ml = torch.empty(
                (tile, self.n_q_local, 17, 2), device=self.device, dtype=torch.float32
            )
            self._prefill_tile_o = torch.empty(
                (tile, self.n_q_local, 17, 256), device=self.device, dtype=torch.float32
            )
            self._prefill_tile_zgate = torch.zeros(
                (1, tile, self.n_q_local * 512), device=self.device, dtype=torch.bfloat16
            )
        out_full = torch.empty((1, T_q, self.n_q_local, 256), device=self.device, dtype=torch.bfloat16)
        for s0 in range(0, T_q, tile):
            s1 = min(T_q, s0 + tile)
            m_t = s1 - s0
            part = self.ext_tp.qwen4_qsa_sparse_gqa_decode_gated_bf16(
                q_rot[:, s0:s1].contiguous(),
                k_full[0],
                v_full[0],
                None,
                None,
                top_g_safe[s0:s1],
                t_start[s0:s1],
                q_cnt_c[s0:s1],
                None,
                self._prefill_tile_zgate[:, :m_t, :],
                self._prefill_tile_ml,
                self._prefill_tile_o,
                self.n_q_local,
                self.n_kv_local,
            ).view(1, m_t, self.n_q_local, 256)
            out_full[:, s0:s1].copy_(part)
        out_full.mul_(2.0)  # undo sigmoid(0)=0.5 since caller applies attn_gate_bf16
        return out_full

    def _run_qsa_sparse_attention_graphed_live(
        self,
        ly: ShardedQwen4Layer,
        x_q: torch.Tensor,
        q_rot: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        idx_pos_live: torch.Tensor,
        kv_len_i32: torch.Tensor,
        M_w: int,
        qkv_for_gate: torch.Tensor,
    ) -> torch.Tensor:

        _ = idx_pos_live
        slot = ly.slot_idx
        qk = F.linear(x_q, ly.idx_qk_proj)  # type: ignore[arg-type]
        top_g = self._qsa_top_g_buf[:M_w]
        t_start = self._qsa_tstart_buf[:M_w]
        t_end = self._qsa_tend_buf[:M_w]
        self.ext_tp.qwen4_qsa_indexer_top512_bf16(
            qk,
            ly.idx_q_norm,
            ly.idx_k_norm,
            cos_q,
            sin_q,
            self.live_pos_cos_buf[0],
            self.live_pos_sin_buf[0],
            self.live_idx_raw_k_buf[slot, 0],
            self.live_idx_kg_buf[slot, 0],
            None,
            kv_len_i32,
            self._qsa_qi_scratch,
            top_g,
            t_start,
            t_end,
            self.eps,
            False,
        )
        return self.ext_tp.qwen4_qsa_sparse_gqa_decode_gated_bf16(
            q_rot,
            self.live_k_buf[slot, 0],
            self.live_v_buf[slot, 0],
            None,
            None,
            top_g,
            t_start,
            t_end,
            None,
            qkv_for_gate,
            self._tree_attn_ml,
            self._tree_attn_o,
            self.n_q_local,
            self.n_kv_local,
        )

    def _run_qsa_sparse_tree_attention_graphed_live(
        self,
        ly: ShardedQwen4Layer,
        x_q: torch.Tensor,
        q_rot: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        kv_len_i32: torch.Tensor,
        M_w: int,
        qkv_for_gate: torch.Tensor,
    ) -> torch.Tensor:
        slot = ly.slot_idx
        qk = F.linear(x_q, ly.idx_qk_proj)  # type: ignore[arg-type]
        top_g = self._qsa_top_g_buf[:M_w]
        t_start = self._qsa_tstart_buf[:M_w]
        t_end = self._qsa_tend_buf[:M_w]
        self.ext_tp.qwen4_qsa_indexer_top512_bf16(
            qk,
            ly.idx_q_norm,
            ly.idx_k_norm,
            cos_q,
            sin_q,
            self.live_pos_cos_buf[0],
            self.live_pos_sin_buf[0],
            self.live_idx_raw_k_buf[slot, 0],
            self.live_idx_kg_buf[slot, 0],
            self.verify_tree_idx_k_buf[slot],
            kv_len_i32,
            self._qsa_qi_scratch,
            top_g,
            t_start,
            t_end,
            self.eps,
            True,
        )
        return self.ext_tp.qwen4_qsa_sparse_gqa_decode_gated_bf16(
            q_rot,
            self.live_k_buf[slot, 0],
            self.live_v_buf[slot, 0],
            self.verify_tree_k_buf[slot],
            self.verify_tree_v_buf[slot],
            top_g,
            t_start,
            t_end,
            self.tree_anc_mask_i32,
            qkv_for_gate,
            self._tree_attn_ml,
            self._tree_attn_o,
            self.n_q_local,
            self.n_kv_local,
        )

    def _forward_qwen4_small_live(
        self,
        toks_1d: torch.Tensor,
        mrope_1d: torch.Tensor,
        kv_len_i32: torch.Tensor,
        *,
        M_w: int,
        save_snap: bool,
        use_qsa_long: bool = False,
        cur_len_int: int = 0,
        is_tree: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """40-Layer `TP=2/4/8` forward (`CUDA-Graph-safe` when `use_qsa_long=False`).
        Returns `(h_emb [1, M_w, 2048], h_norm [1, M_w, 2048], hyper_L [1, M_w, 8192])`."""
        ext = self.ext_tp
        p2p = self.p2p
        h_emb = F.embedding(toks_1d, self.embed_text_L).unsqueeze(0)
        hyper = h_emb.repeat(1, 1, 4).contiguous()
        cos = self.cos_table.index_select(0, mrope_1d).unsqueeze(0)
        sin = self.sin_table.index_select(0, mrope_1d).unsqueeze(0)

        C_qkv = self.C_qkv_local
        z_off = C_qkv
        a_off = C_qkv + self.gdn_v_local * 128
        b_off = a_off + self.gdn_v_local

        tp_arg = self.tree_parent_i32 if is_tree else None
        idx_pos_live: Optional[torch.Tensor] = None
        if not is_tree:
            idx_pos_live = kv_len_i32.to(torch.long) + self._offsets_16[:M_w]
            if use_qsa_long or (not save_snap):
                self.live_pos_cos_buf[0].index_copy_(0, idx_pos_live, cos[0])
                self.live_pos_sin_buf[0].index_copy_(0, idx_pos_live, sin[0])

        n_layers = len(self.layers)
        ple_li = self.cfg.ple_layer_idx
        hn_a = ext.qwen4_grouped_gemma_rmsnorm_bf16(hyper, self.layers[0].attn_hc_norm, 2048, self.eps)

        for li, ly in enumerate(self.layers):
            if li == ple_li:
                hyper = self._apply_ple_layer1(
                    hyper,
                    toks_1d.unsqueeze(0),
                    SLOT_LIVE,
                    save_snap=save_snap,
                    update_ctx_inplace=(not save_snap),
                    tree_parent_i32=tp_arg,
                )
                hn_a = ext.qwen4_grouped_gemma_rmsnorm_bf16(hyper, ly.attn_hc_norm, 2048, self.eps)

            slot = ly.slot_idx
            di_a = F.linear(hn_a, ly.attn_hc_di)
            mid_a, inj_a = ext.qwen4_hc_silu_quarter_inj_bf16(di_a, self._hc_mid_buf, True)
            up_a = F.linear(mid_a, ly.attn_hc_up)
            x_a = ext.qwen4_hc_weighted_mean_inject_bf16(hn_a, up_a, None, 0)[0]

            if ly.layer_type == "full_attention":
                qkv = F.linear(x_a, ly.qkv_w)  # type: ignore[arg-type]
                q, k, v = ext.fa_qkv_norm_rope_split_bf16_tp(
                    qkv, ly.q_norm, ly.k_norm, cos, sin, self.n_q_local, self.n_kv_local, self.eps
                )
                if is_tree:
                    self.verify_tree_k_buf[slot].copy_(k[0])
                    self.verify_tree_v_buf[slot].copy_(v[0])
                    if not use_qsa_long:
                        ki_fast = F.linear(x_a, ly.idx_k_proj)  # type: ignore[arg-type]
                        self.verify_tree_idx_k_buf[slot].copy_(ki_fast[0])
                        a_gated = ext.qwen4_gqa_tree_decode_attn_gated_bf16(
                            q,
                            self.live_k_buf[slot, 0],
                            self.live_v_buf[slot, 0],
                            self.verify_tree_k_buf[slot],
                            self.verify_tree_v_buf[slot],
                            kv_len_i32,
                            self.tree_anc_mask_i32,
                            qkv,
                            self._tree_attn_ml,
                            self._tree_attn_o,
                            self.n_q_local,
                            self.n_kv_local,
                        )
                    else:
                        a_gated = self._run_qsa_sparse_tree_attention_graphed_live(
                            ly, x_a, q, cos, sin, kv_len_i32, M_w, qkv
                        )
                elif not use_qsa_long:
                    assert idx_pos_live is not None
                    ki_fast = F.linear(x_a, ly.idx_k_proj)  # type: ignore[arg-type]
                    self.live_idx_raw_k_buf[slot, 0].index_copy_(0, idx_pos_live, ki_fast[0])
                    a_fa = _fa_with_kvcache(
                        q,
                        self.live_k_buf[slot],
                        self.live_v_buf[slot],
                        k=k,
                        v=v,
                        cache_seqlens=kv_len_i32,
                        causal=(M_w > 1),
                    )
                    a_gated = ext.attn_gate_bf16(a_fa, qkv)
                else:
                    assert idx_pos_live is not None
                    self.live_k_buf[slot, 0].index_copy_(0, idx_pos_live, k[0])
                    self.live_v_buf[slot, 0].index_copy_(0, idx_pos_live, v[0])
                    a_gated = self._run_qsa_sparse_attention_graphed_live(
                        ly, x_a, q, cos, sin, idx_pos_live, kv_len_i32, M_w, qkv
                    )
                o_part = F.linear(a_gated, ly.o_local)  # type: ignore[arg-type]
                hyper, hn_m = p2p.allreduce_hc_inject_rmsnorm_bf16(
                    o_part, hyper, inj_a, ly.mlp_hc_norm, self.eps
                )
            else:
                qzab = F.linear(x_a, ly.qzab_w)  # type: ignore[arg-type]
                qkv_c = ext.conv1d_k4_tree_silu_bf16(
                    qzab,
                    ly.conv1d_w,
                    self.live_conv_buf[slot],
                    self.conv_snap if save_snap else None,
                    tp_arg,
                    C_qkv,
                    slot,
                    self.n_gdn,
                    save_snap,
                )
                if not self.gdn_state_is_vk:
                    y_gdn = ext.gdn_tree_recurrent_branch_bf16(
                        qkv_c,
                        qzab,
                        ly.A_log,
                        ly.dt_bias,
                        self.live_gdn_buf[slot],
                        self._gdn_branch_scratch if (save_snap and is_tree) else None,
                        self._gdn_qkv_cache[slot] if save_snap else None,
                        self._gdn_ab_cache[slot] if save_snap else None,
                        tp_arg,
                        self.tree_branch_slot_i32 if (save_snap and is_tree) else None,
                        self.gdn_k_local,
                        self.gdn_v_local,
                        a_off,
                        b_off,
                        save_snap,
                    )
                else:
                    y_gdn = ext.gdn_mstep_recurrent_snap_bf16(
                        qkv_c,
                        qzab,
                        ly.A_log,
                        ly.dt_bias,
                        self.live_gdn_buf[slot],
                        self.gdn_snap if save_snap else None,
                        self.gdn_k_local,
                        self.gdn_v_local,
                        a_off,
                        b_off,
                        slot,
                        self.n_gdn,
                        save_snap,
                        self.gdn_state_is_vk,
                    )
                g_out = ext.qwen4_gated_rmsnorm_sigmoid_bf16(y_gdn, qzab, ly.gdn_norm, z_off, self.eps)
                o_part = F.linear(g_out, ly.gdn_o_local)  # type: ignore[arg-type]
                hyper, hn_m = p2p.allreduce_hc_inject_rmsnorm_bf16(
                    o_part, hyper, inj_a, ly.mlp_hc_norm, self.eps
                )

            di_m = F.linear(hn_m, ly.mlp_hc_di)
            mid_m, inj_m = ext.qwen4_hc_silu_quarter_inj_bf16(di_m, self._hc_mid_buf, True)
            up_m = F.linear(mid_m, ly.mlp_hc_up)
            x_m = ext.qwen4_hc_weighted_mean_inject_bf16(hn_m, up_m, None, 0)[0]

            psgu = F.linear(x_m, ly.w_pgs)
            if ly.moe_quant == "int8":
                if M_w >= 8:
                    moe_part = ext.qwen4_moe_dedup_top8_shared_i8(
                        x_m,
                        psgu,
                        ly.w_gu_q,
                        ly.s_gu_q,
                        ly.w_dn_q,
                        ly.s_dn_q,
                        ly.w_sh_dn_tp,
                        self._moe_tk_i,
                        self._moe_tk_w,
                        self._moe_sh_s,
                        self._moe_sh_a,
                        self._moe_rt_a,
                        self._moe_part_dn,
                        self._moe_d_nu,
                        self._moe_u_exp,
                        self._moe_u_cnt,
                        self._moe_u_pairs,
                        self._dp4a_scratch,
                    )
                else:
                    moe_part = ext.qwen4_moe_top8_shared_i8(
                        x_m,
                        psgu,
                        ly.w_gu_q,
                        ly.s_gu_q,
                        ly.w_dn_q,
                        ly.s_dn_q,
                        ly.w_sh_dn_tp,
                        self._moe_tk_i,
                        self._moe_tk_w,
                        self._moe_sh_s,
                        self._moe_sh_a,
                        self._moe_rt_a,
                        self._dp4a_scratch,
                    )
            elif ly.moe_quant == "int4":
                if M_w >= 8:
                    moe_part = ext.qwen4_moe_dedup_top8_shared_u4(
                        x_m,
                        psgu,
                        ly.w_gu_q,
                        ly.s_gu_q,
                        ly.w_dn_q,
                        ly.s_dn_q,
                        ly.w_sh_dn_tp,
                        self._moe_tk_i,
                        self._moe_tk_w,
                        self._moe_sh_s,
                        self._moe_sh_a,
                        self._moe_rt_a,
                        self._moe_part_dn,
                        self._moe_d_nu,
                        self._moe_u_exp,
                        self._moe_u_cnt,
                        self._moe_u_pairs,
                        self._dp4a_scratch,
                    )
                else:
                    moe_part = ext.qwen4_moe_top8_shared_u4(
                        x_m,
                        psgu,
                        ly.w_gu_q,
                        ly.s_gu_q,
                        ly.w_dn_q,
                        ly.s_dn_q,
                        ly.w_sh_dn_tp,
                        self._moe_tk_i,
                        self._moe_tk_w,
                        self._moe_sh_s,
                        self._moe_sh_a,
                        self._moe_rt_a,
                        self._dp4a_scratch,
                    )
            elif M_w >= 8:
                moe_part = ext.qwen4_moe_dedup_top8_shared_bf16(
                    x_m,
                    psgu,
                    ly.w_gu_tp,
                    ly.w_dn_tp,
                    ly.w_sh_dn_tp,
                    self._moe_tk_i,
                    self._moe_tk_w,
                    self._moe_sh_s,
                    self._moe_sh_a,
                    self._moe_rt_a,
                    self._moe_part_dn,
                    self._moe_d_nu,
                    self._moe_u_exp,
                    self._moe_u_cnt,
                    self._moe_u_pairs,
                )
            else:
                moe_part = ext.qwen4_moe_top8_shared_bf16(
                    x_m,
                    psgu,
                    ly.w_gu_tp,
                    ly.w_dn_tp,
                    ly.w_sh_dn_tp,
                    self._moe_tk_i,
                    self._moe_tk_w,
                    self._moe_sh_s,
                    self._moe_sh_a,
                    self._moe_rt_a,
                )
            if li + 1 == n_layers:
                hyper, hn_f = p2p.allreduce_hc_inject_rmsnorm_bf16(
                    moe_part, hyper, inj_m, self.final_hc_norm, self.eps
                )
            elif li + 1 == ple_li:
                hyper = p2p.allreduce_hc_inject_bf16(moe_part, hyper, inj_m)
            else:
                hyper, hn_a = p2p.allreduce_hc_inject_rmsnorm_bf16(
                    moe_part, hyper, inj_m, self.layers[li + 1].attn_hc_norm, self.eps
                )

        di_f = F.linear(hn_f, self.final_hc_down)
        mid_f = ext.qwen4_hc_silu_quarter_bf16(di_f, self._hc_mid_buf)
        up_f = F.linear(mid_f, self.final_hc_up)
        h_norm = ext.qwen4_hc_weighted_mean_inject_bf16(hn_f, up_f, None, 0)[0]
        return h_emb, h_norm, hyper

    @torch.no_grad()
    def _draft_graph_body(self, P_len: int) -> None:
        p_toks = self.draft_p_toks_buf[:P_len]
        p_emb = F.embedding(p_toks, self.embed_text_L).unsqueeze(0)
        p_h4 = self.draft_p_h4_buf[:, :P_len, :]
        p_mrope = self.draft_p_mrope_buf[:P_len]
        p_cos = self.cos_table.index_select(0, p_mrope).unsqueeze(0)
        p_sin = self.sin_table.index_select(0, p_mrope).unsqueeze(0)

        h_out, h_blk = self.mtp.forward_kvcache(
            inputs_embeds=p_emb,
            h4_states=p_h4,
            cos=p_cos,
            sin=p_sin,
            k_cache=self.live_mtp_k_buf,
            v_cache=self.live_mtp_v_buf,
            cache_seqlens_i32=self.draft_mtp_len_i32,
        )
        d_prev = self._tp_draft_argmax_1(h_out[0, P_len - 1 : P_len, :])
        self.verify_in_toks_buf[1:2].copy_(d_prev)
        cur_h4 = h_blk[
            :, P_len - 1 : P_len, :
        ]  # Option-A 4-stream self-chaining (`5.070 tok/verify` at k=5!)

        for step_j in range(1, self.draft_k):
            tmp_len_i32 = self.draft_mtp_len_i32 + (P_len + step_j - 1)
            pos_j = self.draft_self_mrope_buf[step_j - 1 : step_j]
            c_j = self.cos_table.index_select(0, pos_j).unsqueeze(0)
            s_j = self.sin_table.index_select(0, pos_j).unsqueeze(0)
            e_j = F.embedding(d_prev, self.embed_text_L).unsqueeze(0)
            h_out_j, h_blk_j = self.mtp.forward_kvcache(
                inputs_embeds=e_j,
                h4_states=cur_h4,
                cos=c_j,
                sin=s_j,
                k_cache=self.live_mtp_k_buf,
                v_cache=self.live_mtp_v_buf,
                cache_seqlens_i32=tmp_len_i32,
            )
            d_prev = self._tp_draft_argmax_1(h_out_j[0])
            self.verify_in_toks_buf[1 + step_j : 2 + step_j].copy_(d_prev)
            cur_h4 = h_blk_j

    @torch.no_grad()
    def _verify_graph_body(self, use_qsa_long: bool = False) -> None:
        v_in = self.verify_in_toks_buf[: self.M]
        _, h_norm, hyper_4 = self._forward_qwen4_small_live(
            v_in,
            self.verify_mrope_vec_buf,
            self.verify_kv_len_i32,
            M_w=self.M,
            save_snap=True,
            use_qsa_long=use_qsa_long,
            is_tree=False,
        )
        self.verify_hidden_buf[:, : self.M, :].copy_(h_norm)
        self.verify_h4_buf[:, : self.M, :].copy_(hyper_4)
        logits = F.linear(h_norm[0], self.lm_head_local)
        self.p2p.logits_argmax_pack_global(
            logits, v_in, self.result_pack_buf, self._lm_row_cta_u64, self.vocab_offset
        )

    @torch.no_grad()
    def _mtp_commit_graph_body(self, P_len: int) -> None:
        p_toks = self.draft_p_toks_buf[:P_len]
        p_emb = F.embedding(p_toks, self.embed_text_L).unsqueeze(0)
        p_h4 = self.draft_p_h4_buf[:, :P_len, :]
        p_mrope = self.draft_p_mrope_buf[:P_len]
        p_cos = self.cos_table.index_select(0, p_mrope).unsqueeze(0)
        p_sin = self.sin_table.index_select(0, p_mrope).unsqueeze(0)
        self.mtp.forward_kvcache(
            inputs_embeds=p_emb,
            h4_states=p_h4,
            cos=p_cos,
            sin=p_sin,
            k_cache=self.live_mtp_k_buf,
            v_cache=self.live_mtp_v_buf,
            cache_seqlens_i32=self.draft_mtp_len_i32,
        )

    @torch.no_grad()
    def _tree_draft_graph_body(self, P_len: int) -> None:
        p_toks = self.draft_p_toks_buf[:P_len]
        p_emb = F.embedding(p_toks, self.embed_text_L).unsqueeze(0)
        p_h4 = self.draft_p_h4_buf[:, :P_len, :]
        p_mrope = self.draft_p_mrope_buf[:P_len]
        p_cos = self.cos_table.index_select(0, p_mrope).unsqueeze(0)
        p_sin = self.sin_table.index_select(0, p_mrope).unsqueeze(0)
        h_out0, h_blk0 = self.mtp.forward_kvcache(
            inputs_embeds=p_emb,
            h4_states=p_h4,
            cos=p_cos,
            sin=p_sin,
            k_cache=self.live_mtp_k_buf,
            v_cache=self.live_mtp_v_buf,
            cache_seqlens_i32=self.draft_mtp_len_i32,
        )
        tv0, ti0 = self._draft_topk4_local(h_out0[0, P_len - 1 : P_len, :])
        self.p2p.topk4_tree24_scatter(
            tv0,
            ti0,
            self.draft_id_map_local,
            h_blk0[0, P_len - 1 : P_len, :],
            self.verify_in_toks_buf[: self.M_tree],
            self.mtp_s1_toks,
            self.mtp_s1_h4[0],
            1,
            0,
        )

        base_mtp_len_i32 = self.draft_mtp_len_i32 + P_len

        pos1 = self.draft_self_mrope_buf[0:1].expand(3)
        h_out1, h_blk1 = self.mtp.forward_tree_batch(
            inputs_embeds=F.embedding(self.mtp_s1_toks, self.embed_text_L).unsqueeze(0),
            h4_states=self.mtp_s1_h4,
            cos=self.cos_table.index_select(0, pos1).unsqueeze(0),
            sin=self.sin_table.index_select(0, pos1).unsqueeze(0),
            k_prefix=self.live_mtp_k_buf[0],
            v_prefix=self.live_mtp_v_buf[0],
            tree_k_scratch=self.mtp_tree_k_scratch,
            tree_v_scratch=self.mtp_tree_v_scratch,
            scratch_slot_offset=0,
            prefix_len_i32=base_mtp_len_i32,
            anc_mask_i32=self.mtp_s1_mask,
            partial_ml_f32=self._tree_attn_ml,
            partial_o_f32=self._tree_attn_o,
        )
        tv1, ti1 = self._draft_topk4_local(h_out1[0])
        self.p2p.topk4_tree24_scatter(
            tv1,
            ti1,
            self.draft_id_map_local,
            h_blk1[0],
            self.verify_in_toks_buf[: self.M_tree],
            self.mtp_s2_toks,
            self.mtp_s2_h4[0],
            3,
            1,
        )

        pos2 = self.draft_self_mrope_buf[1:2].expand(3)
        h_out2, h_blk2 = self.mtp.forward_tree_batch(
            inputs_embeds=F.embedding(self.mtp_s2_toks, self.embed_text_L).unsqueeze(0),
            h4_states=self.mtp_s2_h4,
            cos=self.cos_table.index_select(0, pos2).unsqueeze(0),
            sin=self.sin_table.index_select(0, pos2).unsqueeze(0),
            k_prefix=self.live_mtp_k_buf[0],
            v_prefix=self.live_mtp_v_buf[0],
            tree_k_scratch=self.mtp_tree_k_scratch,
            tree_v_scratch=self.mtp_tree_v_scratch,
            scratch_slot_offset=3,
            prefix_len_i32=base_mtp_len_i32,
            anc_mask_i32=self.mtp_s2_mask,
            partial_ml_f32=self._tree_attn_ml,
            partial_o_f32=self._tree_attn_o,
        )
        tv2, ti2 = self._draft_topk4_local(h_out2[0])
        self.p2p.topk4_tree24_scatter(
            tv2,
            ti2,
            self.draft_id_map_local,
            h_blk2[0],
            self.verify_in_toks_buf[: self.M_tree],
            self.mtp_s3_toks,
            self.mtp_s3_h4[0],
            3,
            2,
        )

        pos3 = self.draft_self_mrope_buf[2:3].expand(3)
        h_out3, h_blk3 = self.mtp.forward_tree_batch(
            inputs_embeds=F.embedding(self.mtp_s3_toks, self.embed_text_L).unsqueeze(0),
            h4_states=self.mtp_s3_h4,
            cos=self.cos_table.index_select(0, pos3).unsqueeze(0),
            sin=self.sin_table.index_select(0, pos3).unsqueeze(0),
            k_prefix=self.live_mtp_k_buf[0],
            v_prefix=self.live_mtp_v_buf[0],
            tree_k_scratch=self.mtp_tree_k_scratch,
            tree_v_scratch=self.mtp_tree_v_scratch,
            scratch_slot_offset=6,
            prefix_len_i32=base_mtp_len_i32,
            anc_mask_i32=self.mtp_s3_mask,
            partial_ml_f32=self._tree_attn_ml,
            partial_o_f32=self._tree_attn_o,
        )
        tv3, ti3 = self._draft_topk4_local(h_out3[0])
        self.p2p.topk4_tree24_scatter(
            tv3,
            ti3,
            self.draft_id_map_local,
            h_blk3[0],
            self.verify_in_toks_buf[: self.M_tree],
            self.mtp_s4_toks,
            self.mtp_s4_h4[0],
            3,
            3,
        )

        pos4 = self.draft_self_mrope_buf[3:4].expand(2)
        h_out4, h_blk4 = self.mtp.forward_tree_batch(
            inputs_embeds=F.embedding(self.mtp_s4_toks, self.embed_text_L).unsqueeze(0),
            h4_states=self.mtp_s4_h4,
            cos=self.cos_table.index_select(0, pos4).unsqueeze(0),
            sin=self.sin_table.index_select(0, pos4).unsqueeze(0),
            k_prefix=self.live_mtp_k_buf[0],
            v_prefix=self.live_mtp_v_buf[0],
            tree_k_scratch=self.mtp_tree_k_scratch,
            tree_v_scratch=self.mtp_tree_v_scratch,
            scratch_slot_offset=9,
            prefix_len_i32=base_mtp_len_i32,
            anc_mask_i32=self.mtp_s4_mask,
            partial_ml_f32=self._tree_attn_ml,
            partial_o_f32=self._tree_attn_o,
        )
        tv4, ti4 = self._draft_topk4_local(h_out4[0])
        self.p2p.topk4_tree24_scatter(
            tv4,
            ti4,
            self.draft_id_map_local,
            h_blk4[0],
            self.verify_in_toks_buf[: self.M_tree],
            self.mtp_s5_toks,
            self.mtp_s5_h4[0],
            2,
            4,
        )
        pos5 = self.draft_self_mrope_buf[4:5]
        h_out5, h_blk5 = self.mtp.forward_tree_batch(
            inputs_embeds=F.embedding(self.mtp_s5_toks, self.embed_text_L).unsqueeze(0),
            h4_states=self.mtp_s5_h4,
            cos=self.cos_table.index_select(0, pos5).unsqueeze(0),
            sin=self.sin_table.index_select(0, pos5).unsqueeze(0),
            k_prefix=self.live_mtp_k_buf[0],
            v_prefix=self.live_mtp_v_buf[0],
            tree_k_scratch=self.mtp_tree_k_scratch,
            tree_v_scratch=self.mtp_tree_v_scratch,
            scratch_slot_offset=11,
            prefix_len_i32=base_mtp_len_i32,
            anc_mask_i32=self.mtp_s5_mask,
            partial_ml_f32=self._tree_attn_ml,
            partial_o_f32=self._tree_attn_o,
        )
        d5 = self._tp_draft_argmax_1(h_out5[0])
        self.verify_in_toks_buf[6:7].copy_(d5)

        pos6 = self.draft_self_mrope_buf[5:6]
        h_out6, h_blk6 = self.mtp.forward_tree_batch(
            inputs_embeds=F.embedding(d5, self.embed_text_L).unsqueeze(0),
            h4_states=h_blk5,
            cos=self.cos_table.index_select(0, pos6).unsqueeze(0),
            sin=self.sin_table.index_select(0, pos6).unsqueeze(0),
            k_prefix=self.live_mtp_k_buf[0],
            v_prefix=self.live_mtp_v_buf[0],
            tree_k_scratch=self.mtp_tree_k_scratch,
            tree_v_scratch=self.mtp_tree_v_scratch,
            scratch_slot_offset=12,
            prefix_len_i32=base_mtp_len_i32,
            anc_mask_i32=self.mtp_s6_mask,
            partial_ml_f32=self._tree_attn_ml,
            partial_o_f32=self._tree_attn_o,
        )
        tv6, ti6 = self._draft_topk4_local(h_out6[0])
        self.p2p.topk4_tree24_scatter(
            tv6,
            ti6,
            self.draft_id_map_local,
            h_blk6[0],
            self.verify_in_toks_buf[: self.M_tree],
            None,
            None,
            1,
            5,
        )

        self.ext_tp.qwen4_ngram_tree_splice(
            self.live_tok_hist_buf, self.verify_kv_len_i32, self.verify_in_toks_buf[: self.M_tree]
        )

    @torch.no_grad()
    def _tree_verify_graph_body(self, use_qsa_long: bool = False) -> None:
        v_in = self.verify_in_toks_buf[: self.M_tree]
        _, h_norm, hyper_4 = self._forward_qwen4_small_live(
            v_in,
            self.tree_verify_mrope_vec_buf,
            self.verify_kv_len_i32,
            M_w=self.M_tree,
            save_snap=True,
            use_qsa_long=use_qsa_long,
            is_tree=True,
        )
        self.verify_hidden_buf[:, : self.M_tree, :].copy_(h_norm)
        self.verify_h4_buf[:, : self.M_tree, :].copy_(hyper_4)
        logits = F.linear(h_norm[0], self.lm_head_local)
        self.p2p.logits_argmax_pack_global(
            logits, v_in, self.tree_result_pack_buf, self._lm_row_cta_u64, self.vocab_offset
        )

    @torch.no_grad()
    def _commit_small_graph_body(self, M_c: int, use_qsa_long: bool = False) -> None:
        toks = self.commit_toks_buf[:M_c]
        mropes = self.commit_mrope_buf[:M_c]
        h_emb, h_norm, hyper_4 = self._forward_qwen4_small_live(
            toks, mropes, self.commit_kv_len_i32, M_w=M_c, save_snap=False, use_qsa_long=use_qsa_long
        )
        cos_c = self.cos_table.index_select(0, mropes).unsqueeze(0)
        sin_c = self.sin_table.index_select(0, mropes).unsqueeze(0)
        p_h4 = self.pending_mtp_h4_arena[SLOT_LIVE]
        h4_cat = p_h4 if M_c == 1 else torch.cat([p_h4, hyper_4[:, :-1, :]], dim=1)
        self.mtp.forward_kvcache(
            inputs_embeds=h_emb,
            h4_states=h4_cat,
            cos=cos_c,
            sin=sin_c,
            k_cache=self.live_mtp_k_buf,
            v_cache=self.live_mtp_v_buf,
            cache_seqlens_i32=self.commit_mtp_len_i32,
        )
        self.last_hidden_arena[SLOT_LIVE].copy_(h_norm[:, -1:, :])
        self.pending_mtp_h4_arena[SLOT_LIVE].copy_(hyper_4[:, -1:, :])

    @torch.no_grad()
    def _capture_all_graphs(self) -> None:
        dist.barrier(group=self.tp_group)
        self.draft_p_toks_buf.fill_(100)
        self.draft_p_mrope_buf.copy_(16 + self._offsets_16)
        self.draft_mtp_len_i32.fill_(16)
        self.draft_self_mrope_buf.copy_(20 + self._offsets_16)
        self.tree_verify_mrope_vec_buf.copy_(16 + self.tree_depths_i64)
        self.verify_in_toks_buf.fill_(100)
        self.verify_mrope_vec_buf.copy_(16 + self._m_offsets)
        self.verify_kv_len_i32.fill_(16)
        self.commit_toks_buf.fill_(100)
        self.commit_mrope_buf.copy_(16 + self._offsets_8)
        self.commit_kv_len_i32.fill_(16)
        self.commit_mtp_len_i32.fill_(15)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))

        for p_len in range(1, self.M + 1):
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._draft_graph_body(p_len)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.tp_group)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                self._draft_graph_body(p_len)
            torch.cuda.synchronize(self.device)
            self.draft_graphs[p_len] = g

        with torch.cuda.stream(s):
            for _ in range(3):
                self._verify_graph_body()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.tp_group)
        vg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(vg, stream=s):
            self._verify_graph_body()
        torch.cuda.synchronize(self.device)
        self.verify_graph = vg

        for p_len in range(1, self.M + 1):
            with torch.cuda.stream(s):
                self._draft_graph_body(p_len)
                self._verify_graph_body()
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.tp_group)
            sg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(sg, stream=s):
                self._draft_graph_body(p_len)
                self._verify_graph_body()
            torch.cuda.synchronize(self.device)
            self.step_graphs[p_len] = sg

        for mc in (1, 4, 8):
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._commit_small_graph_body(mc, use_qsa_long=False)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.tp_group)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=s):
                self._commit_small_graph_body(mc, use_qsa_long=False)
            torch.cuda.synchronize(self.device)
            self.commit_graphs[mc] = cg

        # Capture long-context (`L > 2048`) static QSA CUDA Graphs (`verify_long`, `step_long[1..M]`, `commit_long[1,4,8]`)
        shared_pool = vg.pool()
        self.draft_p_mrope_buf.copy_(2064 + self._offsets_16)
        self.draft_mtp_len_i32.fill_(2064)
        self.draft_self_mrope_buf.copy_(2068 + self._offsets_16)
        self.verify_mrope_vec_buf.copy_(2064 + self._m_offsets)
        self.verify_kv_len_i32.fill_(2064)
        self.commit_mrope_buf.copy_(2064 + self._offsets_8)
        self.commit_kv_len_i32.fill_(2064)
        self.commit_mtp_len_i32.fill_(2063)

        with torch.cuda.stream(s):
            for _ in range(3):
                self._verify_graph_body(use_qsa_long=True)
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.tp_group)
        vlg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(vlg, pool=shared_pool, stream=s):
            self._verify_graph_body(use_qsa_long=True)
        torch.cuda.synchronize(self.device)
        self.verify_long_graph = vlg

        for p_len in range(1, self.M + 1):
            with torch.cuda.stream(s):
                self._draft_graph_body(p_len)
                self._verify_graph_body(use_qsa_long=True)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.tp_group)
            slg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(slg, pool=shared_pool, stream=s):
                self._draft_graph_body(p_len)
                self._verify_graph_body(use_qsa_long=True)
            torch.cuda.synchronize(self.device)
            self.step_long_graphs[p_len] = slg

        for mc in (1, 4, 8):
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._commit_small_graph_body(mc, use_qsa_long=True)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.tp_group)
            clg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(clg, pool=shared_pool, stream=s):
                self._commit_small_graph_body(mc, use_qsa_long=True)
            torch.cuda.synchronize(self.device)
            self.commit_long_graphs[mc] = clg

        # Capture fast `done:` epilogue MTP commit graphs (`1..max(M, 8)`) -> 0.19 ms instead of 27.7 ms eager!
        self.draft_p_mrope_buf.copy_(16 + self._offsets_16)
        self.draft_mtp_len_i32.fill_(16)
        for mc_p in range(1, max(self.M, 8) + 1):
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._mtp_commit_graph_body(mc_p)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.tp_group)
            mcg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(mcg, pool=shared_pool, stream=s):
                self._mtp_commit_graph_body(mc_p)
            torch.cuda.synchronize(self.device)
            self.mtp_commit_graphs[mc_p] = mcg

        # Capture Tree-24 (`M_tree = 24`) batched draft + deduplicated-MoE / coalesced-GDN verify CUDA Graphs!
        if self.enable_tree_mtp and self.p2p.enabled:
            self.draft_p_toks_buf.fill_(100)
            self.draft_p_mrope_buf.copy_(16 + self._offsets_16)
            self.draft_mtp_len_i32.fill_(16)
            self.draft_self_mrope_buf.copy_(20 + self._offsets_16)
            self.verify_in_toks_buf.fill_(100)
            self.tree_verify_mrope_vec_buf.copy_(16 + self.tree_depths_i64)
            self.verify_kv_len_i32.fill_(16)

            max_tree_p = max(self.M, 8)
            for p_len in range(1, max_tree_p + 1):
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._tree_draft_graph_body(p_len)
                torch.cuda.synchronize(self.device)
                dist.barrier(group=self.tp_group)
                tdg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(tdg, pool=shared_pool, stream=s):
                    self._tree_draft_graph_body(p_len)
                torch.cuda.synchronize(self.device)
                self.tree_draft_graphs[p_len] = tdg

            with torch.cuda.stream(s):
                for _ in range(2):
                    self._tree_verify_graph_body()
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.tp_group)
            tvg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(tvg, pool=shared_pool, stream=s):
                self._tree_verify_graph_body()
            torch.cuda.synchronize(self.device)
            self.tree_verify_graph = tvg

            for p_len in range(1, max_tree_p + 1):
                with torch.cuda.stream(s):
                    self._tree_draft_graph_body(p_len)
                    self._tree_verify_graph_body()
                torch.cuda.synchronize(self.device)
                dist.barrier(group=self.tp_group)
                tsg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(tsg, pool=shared_pool, stream=s):
                    self._tree_draft_graph_body(p_len)
                    self._tree_verify_graph_body()
                torch.cuda.synchronize(self.device)
                self.tree_step_graphs[p_len] = tsg

            self.draft_p_mrope_buf.copy_(2064 + self._offsets_16)
            self.draft_mtp_len_i32.fill_(2064)
            self.draft_self_mrope_buf.copy_(2068 + self._offsets_16)
            self.tree_verify_mrope_vec_buf.copy_(2064 + self.tree_depths_i64)
            self.verify_kv_len_i32.fill_(2064)

            with torch.cuda.stream(s):
                for _ in range(2):
                    self._tree_verify_graph_body(use_qsa_long=True)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.tp_group)
            tvlg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(tvlg, pool=shared_pool, stream=s):
                self._tree_verify_graph_body(use_qsa_long=True)
            torch.cuda.synchronize(self.device)
            self.tree_verify_long_graph = tvlg

            for p_len in range(1, max_tree_p + 1):
                with torch.cuda.stream(s):
                    self._tree_draft_graph_body(p_len)
                    self._tree_verify_graph_body(use_qsa_long=True)
                torch.cuda.synchronize(self.device)
                dist.barrier(group=self.tp_group)
                tlsg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(tlsg, pool=shared_pool, stream=s):
                    self._tree_draft_graph_body(p_len)
                    self._tree_verify_graph_body(use_qsa_long=True)
                torch.cuda.synchronize(self.device)
                self.tree_long_step_graphs[p_len] = tlsg

        # Pre-warm every captured CUDA graph once so first live user decode never pays cold cudaGraphLaunch upload latency!
        with torch.cuda.stream(s):
            self.verify_kv_len_i32.fill_(16)
            self.draft_mtp_len_i32.fill_(16)
            self.commit_kv_len_i32.fill_(16)
            self.commit_mtp_len_i32.fill_(15)
            for _g in self.step_graphs.values():
                _g.replay()
            for _g in self.tree_step_graphs.values():
                _g.replay()
            for _g in self.commit_graphs.values():
                _g.replay()
            for _g in self.mtp_commit_graphs.values():
                _g.replay()
            self.verify_kv_len_i32.fill_(2064)
            self.draft_mtp_len_i32.fill_(2064)
            self.commit_kv_len_i32.fill_(2064)
            self.commit_mtp_len_i32.fill_(2063)
            for _g in self.step_long_graphs.values():
                _g.replay()
            for _g in self.tree_long_step_graphs.values():
                _g.replay()
            for _g in self.commit_long_graphs.values():
                _g.replay()
        torch.cuda.synchronize(self.device)
        torch.cuda.current_stream(self.device).wait_stream(s)
        # Clear warmup KV & QSA raw-key residue (`0..64` and `2048..2112`) so partial 4-token QSA groups around L~2060 stay 0.0-ULP clean!
        self.k_arena[SLOT_LIVE][:, :, :64].zero_()
        self.v_arena[SLOT_LIVE][:, :, :64].zero_()
        self.idx_raw_k_arena[SLOT_LIVE][:, :, :64].zero_()
        self.pos_cos_arena[SLOT_LIVE][:, :64].zero_()
        self.pos_sin_arena[SLOT_LIVE][:, :64].zero_()
        self.mtp_k_arena[SLOT_LIVE][:, :64].zero_()
        self.mtp_v_arena[SLOT_LIVE][:, :64].zero_()
        if self.slot_max_lens[SLOT_LIVE] >= 2112:
            self.k_arena[SLOT_LIVE][:, :, 2048:2112].zero_()
            self.v_arena[SLOT_LIVE][:, :, 2048:2112].zero_()
            self.idx_raw_k_arena[SLOT_LIVE][:, :, 2048:2112].zero_()
            self.pos_cos_arena[SLOT_LIVE][:, 2048:2112].zero_()
            self.pos_sin_arena[SLOT_LIVE][:, 2048:2112].zero_()
            self.mtp_k_arena[SLOT_LIVE][:, 2048:2112].zero_()
            self.mtp_v_arena[SLOT_LIVE][:, 2048:2112].zero_()
        self.reset_slot(SLOT_LIVE)
        dist.barrier(group=self.tp_group)
        if self.tp_rank == 0:
            print(
                f"[TP{self.tp_size}-Qwen4-Engine] Captured all CUDA Graphs: draft[1..{self.M}], "
                f"verify+verify_long(M={self.M}, k={self.draft_k}, p2p={self.p2p.enabled}), "
                f"step+step_long[1..{self.M}], commit+commit_long[1,4,8]!",
                flush=True,
            )

    @torch.no_grad()
    def reset_slot(self, slot_id: int) -> None:
        self.arena_meta[slot_id] = ArenaSlotMeta()
        self.conv_arena[slot_id].zero_()
        self.gdn_arena[slot_id].zero_()
        self.ple_conv_arena[slot_id].zero_()
        self.ple_ctx_arena[slot_id].fill_(self.eos_token_id)
        self.idx_comp_kg_arena[slot_id].zero_()

    @torch.no_grad()
    def clone_slot(self, src_slot: int, dst_slot: int) -> None:
        if src_slot == dst_slot:
            return
        if src_slot == SLOT_LIVE:
            self._ensure_live_qsa_groups_synced(self.arena_meta[SLOT_LIVE].computed_len)
        meta = self.arena_meta[src_slot]
        self.arena_meta[dst_slot] = ArenaSlotMeta(
            computed_len=meta.computed_len,
            mrope_pos=meta.mrope_pos,
            mtp_computed_len=meta.mtp_computed_len,
            has_pending_mtp=meta.has_pending_mtp,
            qsa_synced_len=meta.qsa_synced_len,
        )
        if meta.computed_len > 0:
            self.tok_hist_arena[dst_slot, : meta.computed_len].copy_(
                self.tok_hist_arena[src_slot, : meta.computed_len]
            )
        L = meta.computed_len
        assert L <= self.slot_max_lens[dst_slot]
        if L > 0:
            self.k_arena[dst_slot][:, :, :L].copy_(self.k_arena[src_slot][:, :, :L])
            self.v_arena[dst_slot][:, :, :L].copy_(self.v_arena[src_slot][:, :, :L])
            self.idx_raw_k_arena[dst_slot][:, :, :L].copy_(self.idx_raw_k_arena[src_slot][:, :, :L])
            g_done = L // 4
            if g_done > 0:
                self.idx_comp_kg_arena[dst_slot][:, :, :g_done].copy_(
                    self.idx_comp_kg_arena[src_slot][:, :, :g_done]
                )
            self.pos_cos_arena[dst_slot][:, :L].copy_(self.pos_cos_arena[src_slot][:, :L])
            self.pos_sin_arena[dst_slot][:, :L].copy_(self.pos_sin_arena[src_slot][:, :L])
        ML = meta.mtp_computed_len
        if ML > 0:
            self.mtp_k_arena[dst_slot][:, :ML].copy_(self.mtp_k_arena[src_slot][:, :ML])
            self.mtp_v_arena[dst_slot][:, :ML].copy_(self.mtp_v_arena[src_slot][:, :ML])
        self.conv_arena[dst_slot].copy_(self.conv_arena[src_slot])
        self.gdn_arena[dst_slot].copy_(self.gdn_arena[src_slot])
        self.ple_conv_arena[dst_slot].copy_(self.ple_conv_arena[src_slot])
        self.ple_ctx_arena[dst_slot].copy_(self.ple_ctx_arena[src_slot])
        self.last_hidden_arena[dst_slot].copy_(self.last_hidden_arena[src_slot])
        self.pending_mtp_h4_arena[dst_slot].copy_(self.pending_mtp_h4_arena[src_slot])

    @torch.no_grad()
    def snapshot_live_recurrent_state(self) -> None:
        meta = self.arena_meta[SLOT_LIVE]
        self._live_rec_snap_meta = ArenaSlotMeta(
            computed_len=meta.computed_len,
            mrope_pos=meta.mrope_pos,
            mtp_computed_len=meta.mtp_computed_len,
            has_pending_mtp=meta.has_pending_mtp,
        )
        self._live_rec_snap_conv.copy_(self.conv_arena[SLOT_LIVE])
        self._live_rec_snap_gdn.copy_(self.gdn_arena[SLOT_LIVE])
        self._live_rec_snap_ple_conv.copy_(self.ple_conv_arena[SLOT_LIVE])
        self._live_rec_snap_ple_ctx.copy_(self.ple_ctx_arena[SLOT_LIVE])
        self._live_rec_snap_last_hidden.copy_(self.last_hidden_arena[SLOT_LIVE])
        self._live_rec_snap_pending_h4.copy_(self.pending_mtp_h4_arena[SLOT_LIVE])

    @torch.no_grad()
    def restore_live_recurrent_state(self) -> bool:
        sm = self._live_rec_snap_meta
        if sm is None:
            return False
        self.arena_meta[SLOT_LIVE] = ArenaSlotMeta(
            computed_len=sm.computed_len,
            mrope_pos=sm.mrope_pos,
            mtp_computed_len=sm.mtp_computed_len,
            has_pending_mtp=sm.has_pending_mtp,
        )
        self.conv_arena[SLOT_LIVE].copy_(self._live_rec_snap_conv)
        self.gdn_arena[SLOT_LIVE].copy_(self._live_rec_snap_gdn)
        self.ple_conv_arena[SLOT_LIVE].copy_(self._live_rec_snap_ple_conv)
        self.ple_ctx_arena[SLOT_LIVE].copy_(self._live_rec_snap_ple_ctx)
        self.last_hidden_arena[SLOT_LIVE].copy_(self._live_rec_snap_last_hidden)
        self.pending_mtp_h4_arena[SLOT_LIVE].copy_(self._live_rec_snap_pending_h4)
        self._live_rec_snap_meta = None
        return True

    def _build_chunk_mrope_pos_3d(
        self, start_pos: int, chunk_ids: Sequence[int], grids: Sequence[Tuple[int, int, int]]
    ) -> Tuple[torch.Tensor, int]:
        T_c = len(chunk_ids)
        pos_3d = torch.zeros((3, 1, T_c), dtype=torch.long)
        g_iter = iter(grids)
        cur = int(start_pos)
        p = 0
        img_id = self.QWEN4_IMAGE_TOKEN_ID
        while p < T_c:
            if chunk_ids[p] != img_id:
                q = p + 1
                while q < T_c and chunk_ids[q] != img_id:
                    q += 1
                seg = q - p
                pos_3d[:, 0, p:q] = torch.arange(cur, cur + seg, dtype=torch.long).unsqueeze(0)
                cur += seg
                p = q
            else:
                t_g, h_g, w_g = next(g_iter)
                lt, lh, lw = int(t_g), int(h_g) // 2, int(w_g) // 2
                n_vis = lt * lh * lw
                q = p + n_vis
                pos_w = (torch.arange(lw, dtype=torch.long) + cur).repeat(lh * lt)
                pos_h = (torch.arange(lh, dtype=torch.long) + cur).repeat_interleave(lw).repeat(lt)
                pos_t = torch.arange(lt, dtype=torch.long).repeat_interleave(lh * lw) + cur
                pos_3d[0, 0, p:q] = pos_t
                pos_3d[1, 0, p:q] = pos_h
                pos_3d[2, 0, p:q] = pos_w
                cur += max(int(h_g), int(w_g)) // 2
                p = q
        return pos_3d.to(self.device, non_blocking=True), cur

    @torch.no_grad()
    def prefill_small_live_graphed(self, token_ids: Sequence[int]) -> None:
        meta = self.arena_meta[SLOT_LIVE]
        N = len(token_ids)
        assert meta.has_pending_mtp and N > 0
        self.live_tok_hist_buf[meta.computed_len : meta.computed_len + N].copy_(
            torch.tensor(list(token_ids), device=self.device, dtype=torch.int32)
        )
        idx = 0
        for step_w, offs in ((8, self._offsets_8), (4, self._offsets_4)):
            while idx + step_w <= N:
                sub_t = torch.tensor(token_ids[idx : idx + step_w], device=self.device, dtype=torch.long)
                prev_len = meta.computed_len
                use_long = (prev_len + step_w) > self.cfg.indexer_budget
                if use_long and meta.qsa_synced_len < prev_len:
                    self._ensure_live_qsa_groups_synced(prev_len)
                self.commit_toks_buf[:step_w].copy_(sub_t)
                self.commit_mrope_buf[:step_w].copy_(meta.mrope_pos + offs)
                self.commit_kv_len_i32.fill_(prev_len)
                self.commit_mtp_len_i32.fill_(meta.mtp_computed_len)
                if not use_long:
                    self.commit_graphs[step_w].replay()
                else:
                    self.commit_long_graphs[step_w].replay()
                meta.computed_len += step_w
                meta.mrope_pos += step_w
                meta.mtp_computed_len += step_w
                if not use_long:
                    self._sync_live_qsa_groups_after_step(prev_len, meta.computed_len)
                idx += step_w
        while idx < N:
            prev_len = meta.computed_len
            use_long = (prev_len + 1) > self.cfg.indexer_budget
            if use_long and meta.qsa_synced_len < prev_len:
                self._ensure_live_qsa_groups_synced(prev_len)
            self.commit_toks_buf[0] = int(token_ids[idx])
            self.commit_mrope_buf[0] = int(meta.mrope_pos)
            self.commit_kv_len_i32.fill_(prev_len)
            self.commit_mtp_len_i32.fill_(meta.mtp_computed_len)
            if not use_long:
                self.commit_graphs[1].replay()
            else:
                self.commit_long_graphs[1].replay()
            meta.computed_len += 1
            meta.mrope_pos += 1
            meta.mtp_computed_len += 1
            if not use_long:
                self._sync_live_qsa_groups_after_step(prev_len, meta.computed_len)
            idx += 1

    @torch.no_grad()
    def prefill_chunk(
        self,
        slot_id: int,
        chunk_ids: Sequence[int],
        *,
        vis_embeds: Optional[torch.Tensor] = None,
        grids: Sequence[Tuple[int, int, int]] = (),
        a_station_feats: Optional[
            List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
        ] = None,
        a_src_1d: Optional[torch.Tensor] = None,
        _force_eager: bool = False,
    ) -> None:
        T = len(chunk_ids)
        assert T > 0
        meta = self.arena_meta[slot_id]

        if (
            not _force_eager
            and slot_id == SLOT_LIVE
            and meta.has_pending_mtp
            and T <= 24
            and vis_embeds is None
            and not grids
            and a_station_feats is None
            and all(t >= 0 and t != self.QWEN4_IMAGE_TOKEN_ID for t in chunk_ids)
            and max(meta.computed_len, meta.mrope_pos) + T + 16 < self.max_seq_len
        ):
            self.prefill_small_live_graphed(chunk_ids)
            return

        # 128K Long-Context & Multi-Image Visual Folding Zero-OOM Auto-Chunking (`<= 2048` tokens/slice -> `< 0.45 GiB` peak activation!):
        if not _force_eager and T > 2048:
            has_aud_in = a_station_feats is not None and a_src_1d is not None and len(a_station_feats) > 0
            if vis_embeds is None and not grids:
                c_list = list(chunk_ids)
                for s0 in range(0, T, 2048):
                    s1 = min(T, s0 + 2048)
                    sub_asrc = a_src_1d[s0:s1] if has_aud_in else None
                    sub_af = (
                        a_station_feats
                        if (sub_asrc is not None and bool((sub_asrc >= 0).any().item()))
                        else None
                    )
                    self.prefill_chunk(
                        slot_id,
                        c_list[s0:s1],
                        a_station_feats=sub_af,
                        a_src_1d=(sub_asrc if sub_af is not None else None),
                        _force_eager=True,
                    )
                return
            c_list = list(chunk_ids)
            g_list = list(grids)
            img_id = self.QWEN4_IMAGE_TOKEN_ID
            g_idx = 0
            v_off = 0
            p = 0
            while p < T:
                sub_end = p
                sub_g0 = g_idx
                sub_v0 = v_off
                while sub_end < T:
                    if c_list[sub_end] == img_id:
                        t_g, h_g, w_g = g_list[g_idx]
                        n_vis = int(t_g) * (int(h_g) // 2) * (int(w_g) // 2)
                        if sub_end > p and (sub_end - p + n_vis) > 2048:
                            break
                        sub_end += n_vis
                        g_idx += 1
                        v_off += n_vis
                        if (sub_end - p) >= 2048:
                            break
                    else:
                        q = sub_end + 1
                        while q < T and c_list[q] != img_id and (q - p) < 2048:
                            q += 1
                        sub_end = q
                        if (sub_end - p) >= 2048:
                            break
                sub_vis = (
                    vis_embeds[sub_v0:v_off] if (vis_embeds is not None and v_off > sub_v0) else None
                )
                sub_grids = g_list[sub_g0:g_idx]
                sub_asrc = a_src_1d[p:sub_end] if has_aud_in else None
                sub_af = (
                    a_station_feats
                    if (sub_asrc is not None and bool((sub_asrc >= 0).any().item()))
                    else None
                )
                self.prefill_chunk(
                    slot_id,
                    c_list[p:sub_end],
                    vis_embeds=sub_vis,
                    grids=sub_grids,
                    a_station_feats=sub_af,
                    a_src_1d=(sub_asrc if sub_af is not None else None),
                    _force_eager=True,
                )
                p = sub_end
            return

        pos_3d, next_pos = self._build_chunk_mrope_pos_3d(meta.mrope_pos, chunk_ids, grids)
        cosL, sinL = compute_interleaved_mrope_cos_sin(
            pos_3d, self.rot_dim, self.rope_theta, self.mrope_section
        )

        ids_t = torch.tensor([list(chunk_ids)], dtype=torch.long, device=self.device)
        hL, ple_ids = self.embed_ids(
            ids_t, self.bridges.neutral_emb_L, getattr(self.bridges, "audio_cont_emb_L", None)
        )
        if vis_embeds is not None and vis_embeds.numel() > 0:
            img_mask = ids_t.reshape(-1) == self.QWEN4_IMAGE_TOKEN_ID
            h_flat = hL.reshape(-1, self.dL).clone()
            h_flat[img_mask] = vis_embeds.to(device=self.device, dtype=torch.bfloat16)
            hL = h_flat.unsqueeze(0)

        has_audio = a_station_feats is not None and a_src_1d is not None and len(a_station_feats) > 0
        ac_bp: Optional[torch.Tensor] = getattr(a_station_feats, "ac_bypass", None) if has_audio else None
        if has_audio and hasattr(self.bridges, "link_A_L_embed"):
            a_emb_src = a_station_feats[-1][2]  # type: ignore[index]
            if a_emb_src.shape[0] > 0:
                hL = hL + self.bridges.link_A_L_embed(a_emb_src, gather_idx=a_src_1d).unsqueeze(0).to(
                    torch.bfloat16
                )
        if (
            has_audio
            and ac_bp is not None
            and ac_bp.shape[0] > 0
            and hasattr(self.bridges, "link_AuT_L_embed")
        ):
            hL = hL + self.bridges.link_AuT_L_embed(ac_bp, gather_idx=a_src_1d).unsqueeze(0).to(
                torch.bfloat16
            )
        d_ple_audio: Optional[torch.Tensor] = None
        if has_audio and hasattr(self.bridges, "link_A_L_ple"):
            a_ple_src = a_station_feats[-1][2]  # type: ignore[index]
            if a_ple_src.shape[0] > 0:
                d_ple_audio = (
                    self.bridges.link_A_L_ple(a_ple_src, gather_idx=a_src_1d)
                    .unsqueeze(0)
                    .to(torch.bfloat16)
                )
        if (
            has_audio
            and ac_bp is not None
            and ac_bp.shape[0] > 0
            and getattr(self.bridges, "link_AuT_L_ple", None) is not None
        ):
            d_ple_ac = (
                self.bridges.link_AuT_L_ple(ac_bp, gather_idx=a_src_1d).unsqueeze(0).to(torch.bfloat16)
            )  # type: ignore[misc]
            d_ple_audio = d_ple_ac if d_ple_audio is None else (d_ple_audio + d_ple_ac)
        h_embed = hL

        hyper = hL.repeat(1, 1, 4).contiguous()

        r = self.tp_rank
        if slot_id == SLOT_LIVE and meta.qsa_synced_len < meta.computed_len:
            self._ensure_live_qsa_groups_synced(meta.computed_len)
        start_len = meta.computed_len
        end_len = start_len + T
        assert end_len < self.slot_max_lens[slot_id], (
            f"Slot {slot_id} overflow: {end_len} >= {self.slot_max_lens[slot_id]}"
        )
        self.pos_cos_arena[slot_id][:, start_len:end_len].copy_(cosL)
        self.pos_sin_arena[slot_id][:, start_len:end_len].copy_(sinL)

        cuq = torch.tensor([0, T], device=self.device, dtype=torch.int32)
        cuk = torch.tensor([0, end_len], device=self.device, dtype=torch.int32)
        ext = self.ext_tp
        p2p = self.p2p
        use_p2p = p2p.enabled and (T <= 16)
        C_qkv = self.C_qkv_local
        z_off = C_qkv
        a_off = C_qkv + self.gdn_v_local * 128
        b_off = a_off + self.gdn_v_local
        q_row = self.n_q_local * 512
        kv_row = self.n_kv_local * 256
        il = self.inter_local

        for li, ly in enumerate(self.layers):
            if li == self.cfg.ple_layer_idx:
                hyper = self._apply_ple_layer1(
                    hyper,
                    ple_ids,
                    slot_id,
                    save_snap=False,
                    update_ctx_inplace=True,
                    d_ple_emb=d_ple_audio,
                )

            slot = ly.slot_idx
            hn_a = ext.qwen4_grouped_gemma_rmsnorm_bf16(hyper, ly.attn_hc_norm, 2048, self.eps)
            di_a = F.linear(hn_a, ly.attn_hc_di)
            up_a = F.linear(F.silu(di_a[..., :256] * 0.25), ly.attn_hc_up)
            x_a, inj_a = ext.qwen4_hc_weighted_mean_inject_bf16(hn_a, up_a, di_a, 256)

            st_q4 = self.l_layer_to_st.get(li, -1) if has_audio else -1
            lk_AL = self.bridges.link_A_L[st_q4] if st_q4 >= 0 else None
            use_full_bridge = bool(getattr(lk_AL, "full_bridge", False)) if lk_AL is not None else False
            na = aa = n2a = mida = None
            d_ac_m_cur: Optional[torch.Tensor] = None
            if st_q4 >= 0:
                st_a = self.a_station_map[st_q4] if len(a_station_feats) == 16 else st_q4  # type: ignore[arg-type]
                na, aa, n2a, mida = a_station_feats[st_a]  # type: ignore[index]
                if use_full_bridge and na is not None and na.shape[0] > 0:
                    x_a = (
                        x_a + lk_AL.s2b_attn_pre(na, gather_idx=a_src_1d).unsqueeze(0).to(torch.bfloat16)
                    ).contiguous()
                if (
                    st_q4 in (3, 7, 11, 15)
                    and ac_bp is not None
                    and ac_bp.shape[0] > 0
                    and hasattr(self.bridges, "link_AuT_L_deep")
                ):
                    d_ac_2 = (
                        self.bridges.link_AuT_L_deep[st_q4 // 4](ac_bp, gather_idx=a_src_1d)
                        .unsqueeze(0)
                        .to(torch.bfloat16)
                    )
                    d_ac_a_cur, d_ac_m_cur = d_ac_2.chunk(2, dim=-1)
                    x_a = (x_a + d_ac_a_cur).contiguous()

            if ly.layer_type == "full_attention":
                # Keep raw QSA indexer key + compressed 4-token group key cached for every prefill token
                qk_idx = F.linear(x_a, ly.idx_qk_proj)  # type: ignore[arg-type]
                self.idx_raw_k_arena[slot_id][slot, :, start_len:end_len].copy_(qk_idx[..., 4 * 128 :])
                self._update_cached_qsa_groups(slot_id, slot, ly, start_len, end_len)

                qkv = F.linear(x_a, ly.qkv_w)  # type: ignore[arg-type]
                if st_q4 >= 0 and lk_AL is not None and na is not None and na.shape[0] > 0:
                    qkv_mod = qkv.clone()
                    if use_full_bridge and lk_AL.s2b_qkv is not None:
                        dq_qonly, dk_f, dv_f = lk_AL.split_qkv_b(
                            lk_AL.s2b_qkv(na, gather_idx=a_src_1d).unsqueeze(0)
                        )
                        dq_loc = dq_qonly.view(1, T, self.cfg.num_attention_heads, 256)[
                            :, :, r * self.n_q_local : (r + 1) * self.n_q_local, :
                        ].to(torch.bfloat16)
                        q_view = qkv_mod[..., :q_row].view(1, T, self.n_q_local, 512)
                        q_view[..., :256] = q_view[..., :256] + dq_loc
                    else:
                        dq_f, dk_f, dv_f = lk_AL.split_qkv_b(
                            lk_AL.s2b_qkv(na, gather_idx=a_src_1d).unsqueeze(0)
                        )
                        qkv_mod[..., :q_row] = qkv_mod[..., :q_row] + dq_f[
                            ..., r * q_row : (r + 1) * q_row
                        ].to(torch.bfloat16)
                    qkv_mod[..., q_row : q_row + kv_row] = qkv_mod[..., q_row : q_row + kv_row] + dk_f[
                        ..., self.kv_start * 256 : self.kv_start * 256 + kv_row
                    ].to(torch.bfloat16)
                    qkv_mod[..., q_row + kv_row :] = qkv_mod[..., q_row + kv_row :] + dv_f[
                        ..., self.kv_start * 256 : self.kv_start * 256 + kv_row
                    ].to(torch.bfloat16)
                    qkv = qkv_mod

                q, k, v = ext.fa_qkv_norm_rope_split_bf16_tp(
                    qkv, ly.q_norm, ly.k_norm, cosL, sinL, self.n_q_local, self.n_kv_local, self.eps
                )
                self.k_arena[slot_id][slot, :, start_len:end_len].copy_(k)
                self.v_arena[slot_id][slot, :, start_len:end_len].copy_(v)

                if end_len <= self.cfg.indexer_budget:
                    a_fa = _fa_varlen_func(
                        q.reshape(T, self.n_q_local, 256),
                        self.k_arena[slot_id][slot, :, :end_len].reshape(end_len, self.n_kv_local, 256),
                        self.v_arena[slot_id][slot, :, :end_len].reshape(end_len, self.n_kv_local, 256),
                        cu_seqlens_q=cuq,
                        cu_seqlens_k=cuk,
                        max_seqlen_q=T,
                        max_seqlen_k=end_len,
                        causal=True,
                    ).view(1, T, self.n_q_local, 256)
                else:
                    a_fa = self._run_qsa_sparse_attention_long(
                        slot_id, ly, qk_idx, q, cosL, sinL, start_len, T
                    )

                a_gated = ext.attn_gate_bf16(a_fa, qkv)
                o_part = F.linear(a_gated, ly.o_local)  # type: ignore[arg-type]
                if st_q4 < 0:
                    if use_p2p:
                        hyper = p2p.allreduce_hc_inject_bf16(o_part, hyper, inj_a)
                    else:
                        dist.all_reduce(o_part, group=self.tp_group)
                        hyper = ext.qwen4_hc_inject_bf16(o_part, hyper, inj_a)
                else:
                    if use_p2p:
                        o_sum = p2p.allreduce_bf16(o_part)
                    else:
                        o_sum = o_part.contiguous()
                        dist.all_reduce(o_sum, group=self.tp_group)
                    if aa is not None and aa.shape[0] > 0:
                        o_sum = o_sum + lk_AL.s2b_o(aa, gather_idx=a_src_1d).unsqueeze(0).to(
                            torch.bfloat16
                        )  # type: ignore[union-attr]
                    hyper = ext.qwen4_hc_inject_bf16(o_sum, hyper, inj_a)
            else:
                qzab = F.linear(x_a, ly.qzab_w)  # type: ignore[arg-type]
                if T <= 16:
                    qkv_c = ext.conv1d_k4_mstep_silu_bf16(
                        qzab,
                        ly.conv1d_w,
                        self.conv_arena[slot_id, slot],
                        None,
                        C_qkv,
                        slot,
                        self.n_gdn,
                        False,
                    )
                    y_gdn = ext.gdn_mstep_recurrent_snap_bf16(
                        qkv_c,
                        qzab,
                        ly.A_log,
                        ly.dt_bias,
                        self.gdn_arena[slot_id, slot],
                        None,
                        self.gdn_k_local,
                        self.gdn_v_local,
                        a_off,
                        b_off,
                        slot,
                        self.n_gdn,
                        False,
                        self.gdn_state_is_vk,
                    )
                else:
                    # Fast chunked GatedDeltaRule (`fla`) for large prefill (`T > 16`, e.g. 1300-tok 720P screenshot!)
                    qkv_in = qzab[..., :C_qkv].transpose(1, 2)  # [1, C_qkv, T]
                    cat_c = torch.cat([self.conv_arena[slot_id, slot].unsqueeze(0), qkv_in], dim=-1)
                    self.conv_arena[slot_id, slot].copy_(cat_c[0, :, -3:])
                    qkv_c = (
                        F.silu(
                            F.conv1d(cat_c, ly.conv1d_w.unsqueeze(1), bias=None, padding=0, groups=C_qkv)  # type: ignore[union-attr]
                        )
                        .transpose(1, 2)
                        .to(torch.bfloat16)
                        .contiguous()
                    )

                    dk_tot = self.gdn_k_local * 128
                    dv_tot = self.gdn_v_local * 128
                    qg, kg, vg = torch.split(qkv_c, [dk_tot, dk_tot, dv_tot], dim=-1)
                    qg = qg.view(1, T, self.gdn_k_local, 128).repeat_interleave(
                        self.gdn_v_local // self.gdn_k_local, dim=2
                    )
                    kg = kg.view(1, T, self.gdn_k_local, 128).repeat_interleave(
                        self.gdn_v_local // self.gdn_k_local, dim=2
                    )
                    vg = vg.view(1, T, self.gdn_v_local, 128)
                    a_raw = qzab[..., a_off:b_off].float()
                    b_raw = qzab[..., b_off : b_off + self.gdn_v_local]
                    g_val = -ly.A_log.exp() * F.softplus(a_raw + ly.dt_bias)  # type: ignore[union-attr]
                    beta_val = torch.sigmoid(b_raw)

                    init_st = self.gdn_arena[slot_id, slot].unsqueeze(0)
                    if self.gdn_state_is_vk:
                        init_st = init_st.transpose(-1, -2).contiguous()
                    y_gdn, fin_st = _fla_chunk_gdr(
                        qg,
                        kg,
                        vg,
                        g=g_val,
                        beta=beta_val,
                        initial_state=init_st,
                        output_final_state=True,
                        use_qk_l2norm_in_kernel=True,
                    )
                    if self.gdn_state_is_vk:
                        self.gdn_arena[slot_id, slot].copy_(fin_st[0].transpose(-1, -2))
                    else:
                        self.gdn_arena[slot_id, slot].copy_(fin_st[0])
                    y_gdn = y_gdn.contiguous()

                g_out = ext.qwen4_gated_rmsnorm_sigmoid_bf16(y_gdn, qzab, ly.gdn_norm, z_off, self.eps)
                o_part = F.linear(g_out, ly.gdn_o_local)  # type: ignore[arg-type]
                if st_q4 < 0:
                    if use_p2p:
                        hyper = p2p.allreduce_hc_inject_bf16(o_part, hyper, inj_a)
                    else:
                        dist.all_reduce(o_part, group=self.tp_group)
                        hyper = ext.qwen4_hc_inject_bf16(o_part, hyper, inj_a)
                else:
                    if use_p2p:
                        o_sum = p2p.allreduce_bf16(o_part)
                    else:
                        o_sum = o_part.contiguous()
                        dist.all_reduce(o_sum, group=self.tp_group)
                    if aa is not None and aa.shape[0] > 0:
                        o_sum = o_sum + lk_AL.s2b_o(aa, gather_idx=a_src_1d).unsqueeze(0).to(
                            torch.bfloat16
                        )  # type: ignore[union-attr]
                    hyper = ext.qwen4_hc_inject_bf16(o_sum, hyper, inj_a)

            hn_m = ext.qwen4_grouped_gemma_rmsnorm_bf16(hyper, ly.mlp_hc_norm, 2048, self.eps)
            di_m = F.linear(hn_m, ly.mlp_hc_di)
            up_m = F.linear(F.silu(di_m[..., :256] * 0.25), ly.mlp_hc_up)
            x_m, inj_m = ext.qwen4_hc_weighted_mean_inject_bf16(hn_m, up_m, di_m, 256)

            if st_q4 >= 0 and use_full_bridge and n2a is not None and n2a.shape[0] > 0:
                x_m = (
                    x_m + lk_AL.s2b_moe_pre(n2a, gather_idx=a_src_1d).unsqueeze(0).to(torch.bfloat16)
                ).contiguous()  # type: ignore[union-attr]

            psgu = F.linear(x_m, ly.w_pgs)
            if st_q4 >= 0 and (not use_full_bridge) and n2a is not None and n2a.shape[0] > 0:
                dg_f, du_f = lk_AL.split_gu_b(lk_AL.s2b_ffn_gu(n2a, gather_idx=a_src_1d).unsqueeze(0))  # type: ignore[union-attr]
                psgu = psgu.clone()
                psgu[..., 257 : 257 + il] = psgu[..., 257 : 257 + il] + dg_f[
                    ..., r * il : (r + 1) * il
                ].to(torch.bfloat16)
                psgu[..., 257 + il : 257 + 2 * il] = psgu[..., 257 + il : 257 + 2 * il] + du_f[
                    ..., r * il : (r + 1) * il
                ].to(torch.bfloat16)

            if T <= 16:
                if (ly.w_gu_tp is None) and ly.moe_quant == "int8":
                    moe_part = ext.qwen4_moe_top8_shared_i8(
                        x_m,
                        psgu,
                        ly.w_gu_q,
                        ly.s_gu_q,
                        ly.w_dn_q,
                        ly.s_dn_q,
                        ly.w_sh_dn_tp,
                        self._moe_tk_i,
                        self._moe_tk_w,
                        self._moe_sh_s,
                        self._moe_sh_a,
                        self._moe_rt_a,
                        self._dp4a_scratch,
                    )
                elif (ly.w_gu_tp is None) and ly.moe_quant == "int4":
                    moe_part = ext.qwen4_moe_top8_shared_u4(
                        x_m,
                        psgu,
                        ly.w_gu_q,
                        ly.s_gu_q,
                        ly.w_dn_q,
                        ly.s_dn_q,
                        ly.w_sh_dn_tp,
                        self._moe_tk_i,
                        self._moe_tk_w,
                        self._moe_sh_s,
                        self._moe_sh_a,
                        self._moe_rt_a,
                        self._dp4a_scratch,
                    )
                else:
                    moe_part = ext.qwen4_moe_top8_shared_bf16(
                        x_m,
                        psgu,
                        ly.w_gu_tp,
                        ly.w_dn_tp,
                        ly.w_sh_dn_tp,
                        self._moe_tk_i,
                        self._moe_tk_w,
                        self._moe_sh_s,
                        self._moe_sh_a,
                        self._moe_rt_a,
                    )
            else:
                if ly.w_gu_tp_t is not None and ly.w_dn_tp_t is not None:
                    gu_t, dn_t = ly.w_gu_tp_t, ly.w_dn_tp_t
                else:
                    assert self._prefill_gu_scratch is not None and self._prefill_dn_scratch is not None
                    if ly.moe_quant == "int8":
                        ext.qwen4_dequant_i8_g128_bf16(ly.w_gu_q, ly.s_gu_q, self._prefill_gu_scratch)
                        ext.qwen4_dequant_i8_g128_bf16(ly.w_dn_q, ly.s_dn_q, self._prefill_dn_scratch)
                    else:
                        ext.qwen4_dequant_u4_g64_bf16(ly.w_gu_q, ly.s_gu_q, self._prefill_gu_scratch)
                        ext.qwen4_dequant_u4_g64_bf16(ly.w_dn_q, ly.s_dn_q, self._prefill_dn_scratch)
                    gu_t = self._prefill_gu_scratch.transpose(1, 2)
                    dn_t = self._prefill_dn_scratch.transpose(1, 2)
                moe_part = _grouped_moe_prefill_tp(x_m, psgu, gu_t, dn_t, ly.w_sh_dn_tp, il)

            if st_q4 < 0:
                if use_p2p:
                    hyper = p2p.allreduce_hc_inject_bf16(moe_part, hyper, inj_m)
                else:
                    dist.all_reduce(moe_part, group=self.tp_group)
                    hyper = ext.qwen4_hc_inject_bf16(moe_part, hyper, inj_m)
            else:
                if use_p2p:
                    m_sum = p2p.allreduce_bf16(moe_part)
                else:
                    m_sum = moe_part.contiguous()
                    dist.all_reduce(m_sum, group=self.tp_group)
                if mida is not None and mida.shape[0] > 0:
                    if use_full_bridge:
                        m_sum = m_sum + lk_AL.s2b_moe_post(mida, gather_idx=a_src_1d).unsqueeze(0).to(
                            torch.bfloat16
                        )  # type: ignore[union-attr]
                    else:
                        m_sum = m_sum + lk_AL.s2b_ffn_dn(mida, gather_idx=a_src_1d).unsqueeze(0).to(
                            torch.bfloat16
                        )  # type: ignore[union-attr]
                if d_ac_m_cur is not None:
                    m_sum = m_sum + d_ac_m_cur
                hyper = ext.qwen4_hc_inject_bf16(m_sum, hyper, inj_m)

        self.tok_hist_arena[slot_id, start_len:end_len].copy_(ple_ids[0].to(torch.int32))
        meta.computed_len = end_len
        meta.mrope_pos = next_pos
        meta.qsa_synced_len = end_len
        hn_f = ext.qwen4_grouped_gemma_rmsnorm_bf16(hyper, self.final_hc_norm, 2048, self.eps)
        up_f = F.linear(F.silu(F.linear(hn_f, self.final_hc_down) * 0.25), self.final_hc_up)
        h_norm_all = ext.qwen4_hc_weighted_mean_inject_bf16(hn_f, up_f, None, 0)[0]
        self.last_hidden_arena[slot_id].copy_(h_norm_all[:, -1:, :])

        if not meta.has_pending_mtp:
            if T > 1:
                self.mtp.forward_prefill_kv_only(
                    inputs_embeds=h_embed[:, 1:, :],
                    h4_states=hyper[:, :-1, :],
                    cos=cosL[:, 1:, :, :],
                    sin=sinL[:, 1:, :, :],
                    k_cache=self.mtp_k_arena[slot_id],
                    v_cache=self.mtp_v_arena[slot_id],
                    start_len=meta.mtp_computed_len,
                )
                meta.mtp_computed_len += T - 1
        else:
            h4_cat = torch.cat([self.pending_mtp_h4_arena[slot_id], hyper[:, :-1, :]], dim=1)
            self.mtp.forward_prefill_kv_only(
                inputs_embeds=h_embed,
                h4_states=h4_cat,
                cos=cosL,
                sin=sinL,
                k_cache=self.mtp_k_arena[slot_id],
                v_cache=self.mtp_v_arena[slot_id],
                start_len=meta.mtp_computed_len,
            )
            meta.mtp_computed_len += T

        self.pending_mtp_h4_arena[slot_id].copy_(hyper[:, -1:, :])
        meta.has_pending_mtp = True

    @torch.no_grad()
    def _tp_gumbel_sample_row(self, scaled_1d: torch.Tensor, rng_seed: int) -> int:
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(rng_seed) + 100003 * int(self.tp_rank))
        u = torch.empty_like(scaled_1d).uniform_(1e-6, 1.0 - 1e-6, generator=gen)
        noisy = scaled_1d - (-u.log()).log()
        max_v, max_i = noisy.max(dim=-1)
        if self.p2p.enabled:
            return int(
                self.p2p.argmax_global(max_v.unsqueeze(0), max_i.unsqueeze(0), self.vocab_offset)[
                    0
                ].item()
            )
        loc_buf = self._argmax_local_bufs[1]
        gat_buf = self._argmax_gather_bufs[1]
        loc_buf[0, 0, 0] = max_v
        loc_buf[0, 0, 1] = (max_i + self.vocab_offset).float()
        dist.all_gather_into_tensor(gat_buf, loc_buf, group=self.tp_group)
        best_r = int(gat_buf[:, 0, 0].argmax().item())
        return int(gat_buf[best_r, 0, 1].item())

    @torch.no_grad()
    def _tp_spec_verify_temperature(
        self, h_M: torch.Tensor, drafts: List[int], temperature: float, step_seed: int
    ) -> List[int]:
        M = int(h_M.shape[0])
        k_draft = M - 1
        inv_T = 1.0 / max(1e-5, float(temperature))
        scaled = F.linear(h_M, self.lm_head_local).float() * inv_T

        max_loc = scaled.amax(dim=-1)
        sumexp_loc = torch.exp(scaled - max_loc.unsqueeze(-1)).sum(dim=-1)
        loc_buf = self._argmax_local_bufs[M]
        gat_buf = self._argmax_gather_bufs[M]
        loc_buf[0, :, 0].copy_(max_loc)
        loc_buf[0, :, 1].copy_(sumexp_loc)
        dist.all_gather_into_tensor(gat_buf, loc_buf, group=self.tp_group)

        g_max = gat_buf[:, :, 0].amax(dim=0)
        g_sum = (gat_buf[:, :, 1] * torch.exp(gat_buf[:, :, 0] - g_max.unsqueeze(0))).sum(dim=0)
        log_Z = g_max + torch.log(g_sum.clamp_min(1e-20))

        p_draft = torch.zeros((k_draft,), device=self.device, dtype=torch.float32)
        v0 = self.vocab_offset
        v1 = v0 + self.vocab_local
        for j in range(k_draft):
            dj = int(drafts[j])
            if v0 <= dj < v1:
                p_draft[j] = torch.exp(scaled[j, dj - v0] - log_Z[j])
        dist.all_reduce(p_draft, op=dist.ReduceOp.SUM, group=self.tp_group)
        p_list = p_draft.tolist()

        gen_shared = torch.Generator(device="cpu")
        gen_shared.manual_seed(int(step_seed) & 0x7FFFFFFF)
        u_list = torch.rand((k_draft,), generator=gen_shared).tolist()

        preds = [0] * M
        for j in range(k_draft):
            if u_list[j] < p_list[j]:
                preds[j] = int(drafts[j])
            else:
                dj = int(drafts[j])
                row_j = scaled[j].clone()
                if v0 <= dj < v1:
                    row_j[dj - v0] = -1e30
                preds[j] = self._tp_gumbel_sample_row(row_j, step_seed + 37 * (j + 1))
                return preds
        preds[k_draft] = self._tp_gumbel_sample_row(scaled[k_draft], step_seed + 997)
        return preds

    @torch.no_grad()
    def decode_live_speculative(
        self,
        *,
        max_new_tokens: int,
        im_end_id: int,
        tc_close_id: int,
        temperature: float = 0.0,
        rng_seed: int = 0,
        t1_reference: bool = False,
        think_close_id: int = -1,
        think_budget_cap: int = 0,
    ) -> Tuple[List[int], bool, Dict[str, Any]]:
        assert self.verify_graph is not None
        meta = self.arena_meta[SLOT_LIVE]
        cur_len = int(meta.computed_len)
        cur_mrope = int(meta.mrope_pos)
        mtp_len = int(meta.mtp_computed_len)
        assert meta.has_pending_mtp and mtp_len == cur_len - 1, (
            f"Qwen4 MTP invariant violated: {mtp_len} vs {cur_len}"
        )
        use_temp = float(temperature) > 1e-5

        h0 = self.last_hidden_arena[SLOT_LIVE][0]
        if not use_temp:
            t_cur = int(self._tp_argmax_m(h0, 1)[0].item())
        else:
            sc0 = (F.linear(h0, self.lm_head_local).float() / float(temperature)).squeeze(0)
            t_cur = self._tp_gumbel_sample_row(sc0, rng_seed + 17)
        if t_cur == im_end_id:
            return (
                [],
                False,
                {
                    "verify_steps": 0,
                    "drafted": 0,
                    "accepted": 0,
                    "tokens_per_verify": 1.0,
                    "stopped_on_think_cap": False,
                },
            )
        gen_ids: List[int] = [t_cur]
        saw_think_close = bool(think_close_id < 0 or t_cur == think_close_id)
        if t_cur == tc_close_id:
            return (
                gen_ids,
                True,
                {
                    "verify_steps": 0,
                    "drafted": 0,
                    "accepted": 0,
                    "tokens_per_verify": 1.0,
                    "stopped_on_think_cap": False,
                },
            )
        if (not saw_think_close) and think_budget_cap > 0 and len(gen_ids) >= think_budget_cap:
            self.prefill_small_live_graphed([t_cur])
            return (
                gen_ids,
                False,
                {
                    "verify_steps": 0,
                    "drafted": 0,
                    "accepted": 0,
                    "tokens_per_verify": 1.0,
                    "stopped_on_think_cap": True,
                },
            )

        if t1_reference:
            steps_t1 = 0
            stopped_t1 = False
            hit_think_cap_t1 = False
            while len(gen_ids) < max_new_tokens:
                self.prefill_small_live_graphed([t_cur])
                steps_t1 += 1
                h_next = self.last_hidden_arena[SLOT_LIVE][0]
                t_next = int(self._tp_argmax_m(h_next, 1)[0].item())
                if t_next == im_end_id:
                    break
                gen_ids.append(t_next)
                if t_next == think_close_id:
                    saw_think_close = True
                if t_next == tc_close_id:
                    stopped_t1 = True
                    break
                if (not saw_think_close) and think_budget_cap > 0 and len(gen_ids) >= think_budget_cap:
                    self.prefill_small_live_graphed([t_next])
                    hit_think_cap_t1 = True
                    break
                t_cur = t_next
            return (
                gen_ids,
                stopped_t1,
                {
                    "verify_steps": steps_t1,
                    "drafted": 0,
                    "accepted": 0,
                    "accept_rate": 0.0,
                    "tokens_per_verify": 1.0,
                    "mode": "t1_qwen4_reference",
                    "stopped_on_think_cap": hit_think_cap_t1,
                },
            )

        M = self.M
        M_tree = self.M_tree
        tree_spine_depth = 7 if M_tree >= 24 else (6 if M_tree >= 20 else 5)
        k_draft = self.draft_k
        p_len = 1
        self.draft_p_toks_buf[0] = t_cur
        self.draft_p_h4_buf[:, 0:1, :].copy_(self.pending_mtp_h4_arena[SLOT_LIVE])
        self.draft_p_mrope_buf[0] = cur_mrope
        self.draft_mtp_len_i32.fill_(mtp_len)
        self.draft_self_mrope_buf.copy_((cur_mrope + 1) + self._offsets_16)
        self.verify_in_toks_buf[0] = t_cur
        self.verify_mrope_vec_buf.copy_(cur_mrope + self._m_offsets)
        self.tree_verify_mrope_vec_buf.copy_(cur_mrope + self.tree_depths_i64)
        self.verify_kv_len_i32.fill_(cur_len)

        verify_steps = 0
        total_drafted = 0
        total_accepted = 0
        stopped_on_tc = False
        stopped_on_think_cap = False
        can_use_tree = bool(
            self.enable_tree_mtp and (not use_temp) and (self.tree_verify_graph is not None)
        )
        in_tool_call = bool(t_cur == 248058)
        prefer_chain_streak = bool(in_tool_call or t_cur in (248058, 27))

        import gc as _gc

        _gc_was = _gc.isenabled()
        if _gc_was:
            _gc.disable()

        live_max_cap = self.slot_max_lens[SLOT_LIVE] - 64
        while len(gen_ids) < max_new_tokens:
            use_tree_step = bool(
                can_use_tree
                and (not prefer_chain_streak)
                and (p_len in self.tree_step_graphs)
                and ((cur_len + M_tree) <= live_max_cap)
            )
            use_long_qsa = (cur_len + (M_tree if use_tree_step else M)) > self.cfg.indexer_budget
            if use_long_qsa and meta.qsa_synced_len < cur_len:
                meta.computed_len = cur_len
                self._ensure_live_qsa_groups_synced(cur_len)

            if use_tree_step:
                if not use_long_qsa:
                    self.tree_step_graphs[p_len].replay()
                else:
                    self.tree_long_step_graphs[p_len].replay()
                mtp_len += p_len
                verify_steps += 1
                total_drafted += tree_spine_depth

                tpack = self.tree_result_pack_buf.tolist()
                tin = tpack[:M_tree]
                tpreds = tpack[M_tree:]

                acc_nodes = [0]
                cur_u = 0
                done = False
                next_t_cur = -1

                while True:
                    true_tok = int(tpreds[cur_u])
                    if true_tok == im_end_id:
                        done = True
                        break
                    gen_ids.append(true_tok)
                    if true_tok == think_close_id:
                        saw_think_close = True
                    if true_tok == 248058:
                        in_tool_call = True
                    elif true_tok == 248059:
                        in_tool_call = False
                    matched_child = -1
                    for ch_u in self.tree_children_py[cur_u]:
                        if int(tin[ch_u]) == true_tok:
                            matched_child = ch_u
                            break
                    if true_tok == tc_close_id:
                        if matched_child >= 0:
                            total_accepted += 1
                        stopped_on_tc = True
                        done = True
                        break
                    if (
                        (not saw_think_close)
                        and think_budget_cap > 0
                        and len(gen_ids) >= think_budget_cap
                    ):
                        if matched_child >= 0:
                            total_accepted += 1
                        stopped_on_think_cap = True
                        done = True
                        break
                    if len(gen_ids) >= max_new_tokens:
                        if matched_child >= 0:
                            total_accepted += 1
                        done = True
                        break
                    if matched_child >= 0:
                        total_accepted += 1
                        cur_u = matched_child
                        acc_nodes.append(cur_u)
                    else:
                        next_t_cur = true_tok
                        break

                a_commit = len(acc_nodes)
                r_commit = a_commit - 1
                prefer_chain_streak = bool(
                    in_tool_call
                    or (saw_think_close and r_commit >= (tree_spine_depth - 1) and self.draft_k >= 6)
                    or (next_t_cur == 248058)
                )
            else:
                if not use_long_qsa:
                    self.step_graphs[p_len].replay()
                else:
                    self.step_long_graphs[p_len].replay()

                mtp_len += p_len
                verify_steps += 1
                total_drafted += k_draft

                pack = self.result_pack_buf.tolist()
                drafts = pack[1:M]
                if not use_temp:
                    preds = pack[M:]
                else:
                    preds = self._tp_spec_verify_temperature(
                        self.verify_hidden_buf[0, :M],
                        drafts,
                        float(temperature),
                        rng_seed + verify_steps * 1009,
                    )

                r_commit = 0
                done = False
                next_t_cur = -1

                for j in range(k_draft):
                    true_tok = int(preds[j])
                    if true_tok == im_end_id:
                        r_commit = j
                        done = True
                        break
                    gen_ids.append(true_tok)
                    if true_tok == think_close_id:
                        saw_think_close = True
                    if true_tok == 248058:
                        in_tool_call = True
                    elif true_tok == 248059:
                        in_tool_call = False
                    if true_tok == tc_close_id:
                        r_commit = j
                        if true_tok == drafts[j]:
                            total_accepted += 1
                        stopped_on_tc = True
                        done = True
                        break
                    if (
                        (not saw_think_close)
                        and think_budget_cap > 0
                        and len(gen_ids) >= think_budget_cap
                    ):
                        r_commit = j
                        if true_tok == drafts[j]:
                            total_accepted += 1
                        stopped_on_think_cap = True
                        done = True
                        break
                    if len(gen_ids) >= max_new_tokens:
                        r_commit = j
                        if true_tok == drafts[j]:
                            total_accepted += 1
                        done = True
                        break
                    if true_tok == drafts[j]:
                        total_accepted += 1
                        if j == k_draft - 1:
                            r_commit = k_draft
                            bonus_tok = int(preds[k_draft])
                            if bonus_tok == im_end_id:
                                done = True
                                break
                            gen_ids.append(bonus_tok)
                            if bonus_tok == think_close_id:
                                saw_think_close = True
                            if bonus_tok == 248058:
                                in_tool_call = True
                            elif bonus_tok == 248059:
                                in_tool_call = False
                            if bonus_tok == tc_close_id:
                                stopped_on_tc = True
                                done = True
                                break
                            if (
                                (not saw_think_close)
                                and think_budget_cap > 0
                                and len(gen_ids) >= think_budget_cap
                            ):
                                stopped_on_think_cap = True
                                done = True
                                break
                            if len(gen_ids) >= max_new_tokens:
                                done = True
                                break
                            next_t_cur = bonus_tok
                    else:
                        r_commit = j
                        next_t_cur = true_tok
                        break

                a_commit = r_commit + 1
                acc_nodes = list(range(a_commit))
                prefer_chain_streak = bool(
                    in_tool_call or (saw_think_close and r_commit >= 6) or (next_t_cur == 248058)
                )

            prev_len = cur_len
            prev_mrope = cur_mrope
            cur_len += a_commit
            cur_mrope += a_commit

            packed_acc = 0
            if use_tree_step:
                for _ji, _nu in enumerate(acc_nodes):
                    packed_acc |= (int(_nu) & 0xFF) << (_ji * 8)

            need_qsa_sync = bool(cur_len > self.cfg.indexer_budget or use_long_qsa)
            run_gdn_c = bool(not self.gdn_state_is_vk)

            if done:
                last_u = acc_nodes[-1]
                self.ext_tp.qwen4_post_verify_all_in_one(
                    self.live_conv_buf,
                    self.conv_snap,
                    self.live_gdn_buf,
                    self.gdn_snap,
                    self._gdn_qkv_cache,
                    self._gdn_ab_cache,
                    self._gdn_A_log_all,
                    self._gdn_dt_bias_all,
                    self.live_ple_conv_buf,
                    self.ple_conv_snap,
                    self.live_k_buf,
                    self.live_v_buf,
                    self.live_idx_raw_k_buf,
                    self.verify_tree_k_buf,
                    self.verify_tree_v_buf,
                    self.verify_tree_idx_k_buf,
                    self.live_tok_hist_buf,
                    self.live_ple_ctx_buf,
                    self.live_pos_cos_buf[0],
                    self.live_pos_sin_buf[0],
                    self.cos_table,
                    self.sin_table,
                    self.draft_p_toks_buf,
                    self.draft_p_h4_buf,
                    self.verify_h4_buf,
                    self.verify_in_toks_buf,
                    self.draft_p_mrope_buf,
                    self.draft_mtp_len_i32,
                    self.draft_self_mrope_buf,
                    self.verify_mrope_vec_buf,
                    self.tree_verify_mrope_vec_buf,
                    self.tree_depths_i64,
                    self.verify_kv_len_i32,
                    self._fa_idx_k_norm_all,
                    self.live_idx_kg_buf,
                    int(self.gdn_k_local),
                    int(self.gdn_v_local),
                    int(self.M_max),
                    int(M_tree),
                    int(M),
                    int(a_commit),
                    int(packed_acc),
                    int(0),
                    int(prev_mrope),
                    int(cur_mrope),
                    int(prev_len),
                    int(cur_len),
                    int(mtp_len),
                    float(self.eps),
                    bool(use_tree_step),
                    run_gdn_c,
                    need_qsa_sync,
                )
                if need_qsa_sync:
                    meta.qsa_synced_len = cur_len
                if r_commit > 0:
                    if r_commit in self.mtp_commit_graphs:
                        self.mtp_commit_graphs[r_commit].replay()
                    else:
                        self._mtp_commit_graph_body(r_commit)
                    mtp_len += r_commit
                self.last_hidden_arena[SLOT_LIVE].copy_(self.verify_hidden_buf[:, last_u : last_u + 1, :])
                self.pending_mtp_h4_arena[SLOT_LIVE].copy_(self.verify_h4_buf[:, last_u : last_u + 1, :])
                if stopped_on_think_cap and len(gen_ids) > 0:
                    meta.computed_len = cur_len
                    meta.mrope_pos = cur_mrope
                    meta.mtp_computed_len = mtp_len
                    meta.has_pending_mtp = True
                    self.prefill_small_live_graphed([int(gen_ids[-1])])
                    cur_len = int(meta.computed_len)
                    cur_mrope = int(meta.mrope_pos)
                    mtp_len = int(meta.mtp_computed_len)
                break

            t_cur = next_t_cur
            p_len = a_commit
            self.ext_tp.qwen4_post_verify_all_in_one(
                self.live_conv_buf,
                self.conv_snap,
                self.live_gdn_buf,
                self.gdn_snap,
                self._gdn_qkv_cache,
                self._gdn_ab_cache,
                self._gdn_A_log_all,
                self._gdn_dt_bias_all,
                self.live_ple_conv_buf,
                self.ple_conv_snap,
                self.live_k_buf,
                self.live_v_buf,
                self.live_idx_raw_k_buf,
                self.verify_tree_k_buf,
                self.verify_tree_v_buf,
                self.verify_tree_idx_k_buf,
                self.live_tok_hist_buf,
                self.live_ple_ctx_buf,
                self.live_pos_cos_buf[0],
                self.live_pos_sin_buf[0],
                self.cos_table,
                self.sin_table,
                self.draft_p_toks_buf,
                self.draft_p_h4_buf,
                self.verify_h4_buf,
                self.verify_in_toks_buf,
                self.draft_p_mrope_buf,
                self.draft_mtp_len_i32,
                self.draft_self_mrope_buf,
                self.verify_mrope_vec_buf,
                self.tree_verify_mrope_vec_buf,
                self.tree_depths_i64,
                self.verify_kv_len_i32,
                self._fa_idx_k_norm_all,
                self.live_idx_kg_buf,
                int(self.gdn_k_local),
                int(self.gdn_v_local),
                int(self.M_max),
                int(M_tree),
                int(M),
                int(a_commit),
                int(packed_acc),
                int(t_cur),
                int(prev_mrope),
                int(cur_mrope),
                int(prev_len),
                int(cur_len),
                int(mtp_len),
                float(self.eps),
                bool(use_tree_step),
                run_gdn_c,
                need_qsa_sync,
            )
            if need_qsa_sync:
                meta.qsa_synced_len = cur_len

        if _gc_was:
            _gc.enable()

        meta.computed_len = cur_len
        meta.mrope_pos = cur_mrope
        meta.mtp_computed_len = mtp_len
        meta.has_pending_mtp = True

        stats = {
            "verify_steps": verify_steps,
            "drafted": total_drafted,
            "accepted": total_accepted,
            "accept_rate": round(float(total_accepted) / float(max(1, total_drafted)), 4),
            "tokens_per_verify": round(float(len(gen_ids)) / float(max(1, verify_steps)), 3),
            "stopped_on_think_cap": stopped_on_think_cap,
        }
        return gen_ids, stopped_on_tc, stats
