#!/usr/bin/env python3
"""
Frozen Qwen3.8-27B language backbone for Skydive-Neo.

Design invariants:
  - Single 27B L track (64 layers: `[GDN, GDN, GDN, FullAttention] x 16`, hidden=5120, ffn=17408).
  - 100% FROZEN (`FrozenMatGPTQLinear` + `FrozenMatGPTQGroup` + frozen norms/embed/lm_head; ZERO `nn.Parameter`!).
  - Fixed precision `L_bits = 8`.
  - Sparse QKV cross ONLY on Full-Attention layers (`(li + 1) % 4 == 0`):
      * Native `q_proj` outputs 12,288 = `[24 heads x 512]`, split into Q `[24, 256]` (6144) and Gate `[24, 256]` (6144).
      * `dq` (6144) is scattered ONLY onto the Q half BEFORE Gemma Q-Norm & partial RoPE (`rot_dim=64`).
      * Attention Gate remains 100% frozen from native `q_proj`!
      * `dk` (1024) and `dv` (1024) are added to raw K/V BEFORE Gemma K-Norm & partial RoPE.
  - Intra-node NVLink sharding (`shard_group`) shrinks frozen 27B weights from ~25 GB -> ~3.75 GB/GPU.
  - Supports both packed training (`flash_attn_varlen_func`, `chunk_gated_delta_rule`, `causal_conv1d_fn`)
    and exact incremental stateful streaming (`KV / GDN / conv1d` caches).
"""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

_PRIM_DIR = Path(__file__).resolve().parent / "_prim"
if str(_PRIM_DIR) not in sys.path:
    sys.path.insert(0, str(_PRIM_DIR))
from frozen_matgptq import FrozenMatGPTQFusedGroup as FrozenMatGPTQGroup, FrozenMatGPTQLinear, get_skydive_cuda_ext  # noqa: E402

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
except ImportError:
    def fused_recurrent_gated_delta_rule(
        q, k, v, g, beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True
    ):
        B, T, H, D = q.shape
        qf, kf, vf = q.float(), k.float(), v.float()
        if use_qk_l2norm_in_kernel:
            qf = F.normalize(qf, p=2, dim=-1, eps=1e-6)
            kf = F.normalize(kf, p=2, dim=-1, eps=1e-6)
        qf = qf * (D ** -0.5)
        gf, bf = g.float(), beta.float()
        S = (
            torch.zeros((B, H, D, D), device=q.device, dtype=torch.float32)
            if initial_state is None
            else initial_state.float().clone()
        )
        outs = []
        for t in range(T):
            qt, kt, vt = qf[:, t], kf[:, t], vf[:, t]
            gt = gf[:, t].exp().unsqueeze(-1).unsqueeze(-1)
            bt = bf[:, t].unsqueeze(-1)
            S = S * gt
            kv_mem = torch.einsum("bhkd,bhk->bhd", S, kt)
            delta = (vt - kv_mem) * bt
            S = S + torch.einsum("bhk,bhd->bhkd", kt, delta)
            outs.append(torch.einsum("bhkd,bhk->bhd", S, qt).to(q.dtype))
        return torch.stack(outs, dim=1), (S if output_final_state else None)

    def chunk_gated_delta_rule(
        q, k, v, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True, cu_seqlens=None
    ):
        if cu_seqlens is None:
            return fused_recurrent_gated_delta_rule(
                q, k, v, g, beta, initial_state=initial_state, output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
        cu = cu_seqlens.tolist()
        outs = []
        for i in range(len(cu) - 1):
            s, e = cu[i], cu[i + 1]
            y, _ = fused_recurrent_gated_delta_rule(
                q[:, s:e], k[:, s:e], v[:, s:e], g[:, s:e], beta[:, s:e],
                initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            outs.append(y)
        return torch.cat(outs, dim=1), None

try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:
    def causal_conv1d_fn(x, weight, bias=None, seq_idx=None, activation="silu"):
        B, C, T = x.shape
        K = weight.shape[-1]
        xf, wf = x.float(), weight.float()
        x_pad = F.pad(xf, (K - 1, 0))
        out = torch.zeros_like(xf)
        for k in range(K):
            d = K - 1 - k
            tap = x_pad[:, :, k : k + T]
            if seq_idx is not None and d > 0:
                valid = torch.zeros((B, T), device=x.device, dtype=torch.bool)
                valid[:, d:] = seq_idx[:, d:] == seq_idx[:, :-d]
                tap = tap * valid.unsqueeze(1).float()
            out = out + tap * wf[:, k].view(1, C, 1)
        if bias is not None:
            out = out + bias.float().view(1, C, 1)
        if activation == "silu":
            out = F.silu(out)
        return out.to(x.dtype)

try:
    from flash_attn import flash_attn_varlen_func
except ImportError:
    def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=True):
        cu = cu_seqlens_q.tolist()
        Hq, Hkv = q.shape[1], k.shape[1]
        rep = Hq // Hkv
        outs = []
        for i in range(len(cu) - 1):
            s, e = cu[i], cu[i + 1]
            qd = q[s:e].transpose(0, 1).unsqueeze(0)
            kd = k[s:e].transpose(0, 1).unsqueeze(0)
            vd = v[s:e].transpose(0, 1).unsqueeze(0)
            if rep > 1:
                kd = kd.repeat_interleave(rep, dim=1)
                vd = vd.repeat_interleave(rep, dim=1)
            od = F.scaled_dot_product_attention(qd, kd, vd, is_causal=causal)
            outs.append(od.squeeze(0).transpose(0, 1))
        return torch.cat(outs, dim=0)


# Canonical Qwen3.8-27B special IDs
QWEN27B_ENDOFTEXT_ID = 248044
QWEN27B_IM_START_ID = 248045
QWEN27B_IM_END_ID = 248046
QWEN27B_NEUTRAL_ID = -1

_USE_FUSED_PRIM_OPS: bool = False


def set_use_fused_prim_ops(enabled: bool) -> None:
    global _USE_FUSED_PRIM_OPS
    _USE_FUSED_PRIM_OPS = bool(enabled)


# ============================================================================
# 1. Exact Qwen3.8-27B Primitives (with Fused CUDA Kernels from skydive_cuda_ops)
# ============================================================================
class _FusedGemmaRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        ext = get_skydive_cuda_ext()
        xc, wc = x.contiguous(), weight.contiguous()
        y, inv_rms = ext.gemma_rms_norm_fwd(xc, wc, float(eps))
        ctx.save_for_backward(xc, wc, inv_rms)
        ctx.need_dw = bool(ctx.needs_input_grad[1])
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        xc, wc, inv_rms = ctx.saved_tensors
        ext = get_skydive_cuda_ext()
        dx, dw = ext.gemma_rms_norm_bwd(dy.contiguous(), xc, wc, inv_rms, ctx.need_dw)
        return dx, (dw if ctx.need_dw else None), None


class _FusedGatedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float):
        ext = get_skydive_cuda_ext()
        xc, zc, wc = x.contiguous(), z.contiguous(), weight.contiguous()
        y, inv_rms = ext.gated_rms_norm_fwd(xc, zc, wc, float(eps))
        ctx.save_for_backward(xc, zc, wc, inv_rms)
        ctx.need_dw = bool(ctx.needs_input_grad[2])
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        xc, zc, wc, inv_rms = ctx.saved_tensors
        ext = get_skydive_cuda_ext()
        dx, dz, dw = ext.gated_rms_norm_bwd(dy.contiguous(), xc, zc, wc, inv_rms, ctx.need_dw)
        return dx, dz, (dw if ctx.need_dw else None), None


class _FusedSwiGLUBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g: torch.Tensor, u: torch.Tensor):
        ext = get_skydive_cuda_ext()
        gc, uc = g.contiguous(), u.contiguous()
        y = ext.swiglu_bf16_fwd(gc, uc)
        ctx.save_for_backward(gc, uc)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        gc, uc = ctx.saved_tensors
        ext = get_skydive_cuda_ext()
        dg, du = ext.swiglu_bf16_bwd(dy.contiguous(), gc, uc)
        return dg, du


class _FusedPartialRopeBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_dim: int):
        ext = get_skydive_cuda_ext()
        cc, sc = cos.contiguous(), sin.contiguous()
        y = ext.partial_rope_bf16(x.contiguous(), cc, sc, int(rot_dim), False)
        ctx.save_for_backward(cc, sc)
        ctx.rot_dim = int(rot_dim)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        cc, sc = ctx.saved_tensors
        ext = get_skydive_cuda_ext()
        dx = ext.partial_rope_bf16(dy.contiguous(), cc, sc, ctx.rot_dim, True)
        return dx, None, None, None


def fused_swiglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    if _USE_FUSED_PRIM_OPS and g.is_cuda and g.dtype == torch.bfloat16 and u.dtype == torch.bfloat16 and (g.numel() & 3) == 0:
        return _FusedSwiGLUBF16Fn.apply(g, u)
    return F.silu(g) * u


def gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if _USE_FUSED_PRIM_OPS and x.is_cuda and x.dtype == torch.bfloat16 and weight.dtype in (torch.bfloat16, torch.float32):
        return _FusedGemmaRMSNormFn.apply(x, weight, eps)
    xf = x.float()
    r = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (r * (1.0 + weight.float())).to(x.dtype)


def gated_rms_norm(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if _USE_FUSED_PRIM_OPS and x.is_cuda and x.dtype == torch.bfloat16 and z.dtype == torch.bfloat16 and weight.dtype in (torch.bfloat16, torch.float32):
        return _FusedGatedRMSNormFn.apply(x, z, weight, eps)
    xf = x.float()
    r = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (r * weight.float() * F.silu(z.float())).to(x.dtype)


def compute_partial_rope(
    positions: torch.Tensor,
    rot_dim: int = 64,
    theta: float = 10000000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = positions.device
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, device=dev, dtype=torch.float32) / float(rot_dim)))
    if positions.ndim == 1:
        freqs = torch.outer(positions.float(), inv_freq)
        cos = freqs.cos().unsqueeze(0).unsqueeze(2)
        sin = freqs.sin().unsqueeze(0).unsqueeze(2)
    else:
        freqs = positions.float().unsqueeze(-1) * inv_freq.view(1, 1, -1)
        cos = freqs.cos().unsqueeze(2)
        sin = freqs.sin().unsqueeze(2)
    return cos, sin


def apply_partial_rope_bthd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_dim: int = 64) -> torch.Tensor:
    if _USE_FUSED_PRIM_OPS and x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 4 and cos.dtype == torch.float32 and sin.dtype == torch.float32:
        return _FusedPartialRopeBF16Fn.apply(x, cos, sin, rot_dim)
    x_rot = x[..., :rot_dim].float()
    x_pass = x[..., rot_dim:]
    half = rot_dim // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    y = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
    return torch.cat([y, x_pass], dim=-1)


def causal_conv1d_diff_step(
    x_btc: torch.Tensor,
    weight: torch.Tensor,
    conv_state: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, C = x_btc.shape
    K = weight.shape[-1]
    x_bct = x_btc.transpose(1, 2)
    past = torch.zeros((B, C, K - 1), device=x_btc.device, dtype=x_btc.dtype) if conv_state is None else conv_state.to(x_btc.dtype)
    full = torch.cat([past, x_bct], dim=2)
    y_bct = F.conv1d(full.float(), weight.float(), bias=None, stride=1, padding=0, groups=C)
    new_state = full[:, :, -(K - 1) :].contiguous()
    return F.silu(y_bct).to(x_btc.dtype).transpose(1, 2).contiguous(), new_state


def gdn_step_exact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, H_k, D = q.shape
    H_v = v.shape[2]
    rep = H_v // H_k
    q_r = q.repeat_interleave(rep, dim=2) if rep > 1 else q
    k_r = k.repeat_interleave(rep, dim=2) if rep > 1 else k
    if T <= 16 and not q.requires_grad:
        out, final_s = fused_recurrent_gated_delta_rule(
            q_r, k_r, v, g=g, beta=beta,
            initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        return out, final_s
    out, final_s = chunk_gated_delta_rule(
        q_r, k_r, v, g=g, beta=beta,
        initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    return out, final_s


def sdpa_causal_offset_27b(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    pos_offset: int,
) -> torch.Tensor:
    B, T, Hq, D = q.shape
    Hkv = k_all.shape[2]
    S_tot = k_all.shape[1]
    if q.is_cuda and pos_offset == S_tot - T:
        cuq = torch.arange(B+1, device=q.device, dtype=torch.int32)*T
        cuk = torch.arange(B+1, device=q.device, dtype=torch.int32)*S_tot
        return flash_attn_varlen_func(q.reshape(B*T,Hq,D), k_all.reshape(B*S_tot,Hkv,D),
                                      v_all.reshape(B*S_tot,Hkv,D), cuq, cuk, T, S_tot,
                                      causal=True).view(B,T,Hq,D)
    qt, kt, vt = q.transpose(1, 2), k_all.transpose(1, 2), v_all.transpose(1, 2)
    rep = Hq // Hkv
    if rep > 1:
        kt = kt.repeat_interleave(rep, dim=1)
        vt = vt.repeat_interleave(rep, dim=1)
    if T == 1 and pos_offset == S_tot - 1:
        out = F.scaled_dot_product_attention(qt, kt, vt, is_causal=False)
    elif pos_offset == 0 and T == S_tot:
        out = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
    else:
        q_pos = torch.arange(pos_offset, pos_offset + T, device=q.device).unsqueeze(1)
        k_pos = torch.arange(S_tot, device=q.device).unsqueeze(0)
        out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=(k_pos <= q_pos))
    return out.transpose(1, 2).contiguous()


# ============================================================================
# 2. Config & Per-Layer State
# ============================================================================
@dataclass
class Qwen27BConfig:
    num_layers: int = 64
    full_attention_interval: int = 4
    dL: int = 5120
    ffn_L: int = 17408
    n_q_L: int = 24
    n_kv_L: int = 4
    head_dim: int = 256
    rot_dim: int = 64
    rope_theta: float = 10000000.0
    gdn_k_heads_L: int = 16
    gdn_v_heads_L: int = 48
    gdn_head_dim: int = 128
    conv_kernel: int = 4
    rms_norm_eps: float = 1e-6
    L_bits: int = 8
    L_out_floor: int = 8
    vocab_size: int = 248320

    def layer_type(self, li: int) -> str:
        return "full_attention" if ((li + 1) % self.full_attention_interval == 0) else "linear_attention"


@dataclass
class Qwen27BLayerState:
    layer_type: str
    k: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None
    gdn: Optional[torch.Tensor] = None
    conv: Optional[torch.Tensor] = None

    def clone(self) -> "Qwen27BLayerState":
        return Qwen27BLayerState(
            layer_type=self.layer_type,
            k=self.k.clone() if self.k is not None else None,
            v=self.v.clone() if self.v is not None else None,
            gdn=self.gdn.clone() if self.gdn is not None else None,
            conv=self.conv.clone() if self.conv is not None else None,
        )


@dataclass
class Qwen27BSessionState:
    layers: List[Qwen27BLayerState]
    computed_len: int = 0

    def clone(self) -> "Qwen27BSessionState":
        return Qwen27BSessionState(
            layers=[ls.clone() for ls in self.layers],
            computed_len=self.computed_len,
        )


# ============================================================================
# 3. Single Frozen 27B Layer with Exact Q-Only Cross Scatter
# ============================================================================
class Frozen27BLayer(nn.Module):
    def __init__(
        self,
        cfg: Qwen27BConfig,
        layer_idx: int,
        quant_pack: Dict[str, torch.Tensor],
        device: torch.device,
        shard_group: Any = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.layer_type = cfg.layer_type(layer_idx)

        self.register_buffer("in_norm_L", quant_pack["input_layernorm.weight"].to(device, dtype=torch.bfloat16).contiguous().clone())
        self.register_buffer("post_norm_L", quant_pack["post_attention_layernorm.weight"].to(device, dtype=torch.bfloat16).contiguous().clone())

        def _load_lin(pname: str, su_key: str, min_bits: int) -> FrozenMatGPTQLinear:
            return FrozenMatGPTQLinear(
                c8=quant_pack[f"{pname}.c8"],
                scale_fp16=quant_pack[f"{pname}.scale_fp16"],
                su_i8=quant_pack[su_key],
                min_bits=min_bits,
                group_size=128,
                shard_group=shard_group,
                device=device,
            )

        if self.layer_type == "full_attention":
            self.register_buffer("q_norm_L", quant_pack["self_attn.q_norm.weight"].to(device, dtype=torch.bfloat16).contiguous().clone())
            self.register_buffer("k_norm_L", quant_pack["self_attn.k_norm.weight"].to(device, dtype=torch.bfloat16).contiguous().clone())
            self.q_ll = _load_lin("self_attn.q_proj", "su_in", 2)
            self.k_ll = _load_lin("self_attn.k_proj", "su_in", 2)
            self.v_ll = _load_lin("self_attn.v_proj", "su_in", 2)
            self.o_ll = _load_lin("self_attn.o_proj", "su_out", cfg.L_out_floor)
            self.qkv_grp = FrozenMatGPTQGroup([self.q_ll, self.k_ll, self.v_ll])
        else:
            self.register_buffer("conv1d_w_L", quant_pack["linear_attn.conv1d.weight"].to(device, dtype=torch.bfloat16).contiguous().clone())
            self.register_buffer("A_log_L", quant_pack["linear_attn.A_log"].to(device, dtype=torch.float32).contiguous().clone())
            self.register_buffer("dt_bias_L", quant_pack["linear_attn.dt_bias"].to(device, dtype=torch.float32).contiguous().clone())
            self.register_buffer("gdn_norm_L", quant_pack["linear_attn.norm.weight"].to(device, dtype=torch.float32).contiguous().clone())
            self.gdn_qkv_ll = _load_lin("linear_attn.in_proj_qkv", "su_in", 2)
            self.gdn_z_ll = _load_lin("linear_attn.in_proj_z", "su_in", 2)
            self.gdn_a_ll = _load_lin("linear_attn.in_proj_a", "su_in", 8)
            self.gdn_b_ll = _load_lin("linear_attn.in_proj_b", "su_in", 8)
            self.gdn_o_ll = _load_lin("linear_attn.out_proj", "su_out", cfg.L_out_floor)
            self.gdn_qz_grp = FrozenMatGPTQGroup([self.gdn_qkv_ll, self.gdn_z_ll])
            self.gdn_ab_grp = FrozenMatGPTQGroup([self.gdn_a_ll, self.gdn_b_ll], unshard_small=True)

        self.gate_ll = _load_lin("mlp.gate_proj", "su_mlp", 2)
        self.up_ll = _load_lin("mlp.up_proj", "su_mlp", 2)
        self.down_ll = _load_lin("mlp.down_proj", "su_dn", 2)
        self.gu_grp = FrozenMatGPTQGroup([self.gate_ll, self.up_ll])

    def pre_attn_norm(self, h: torch.Tensor) -> torch.Tensor:
        return gemma_rms_norm(h, self.in_norm_L, self.cfg.rms_norm_eps)

    def forward_packed(
        self,
        h: torch.Tensor,                  # [B, T, 5120] bf16
        cos: torch.Tensor,                # [B, T, 1, 32] fp32
        sin: torch.Tensor,                # [B, T, 1, 32] fp32
        cu_seqlens: torch.Tensor,         # [num_docs + 1] int32
        max_seqlen: int,
        seq_idx: torch.Tensor,            # [B, T] int32
        L_bits: int = 8,
        n_pre: Optional[torch.Tensor] = None,
        dq: Optional[torch.Tensor] = None, # [B, T, 6144] bf16 (FullAttn only; Q half only, gate untouched!)
        dk: Optional[torch.Tensor] = None, # [B, T, 1024] bf16
        dv: Optional[torch.Tensor] = None, # [B, T, 1024] bf16
    ) -> torch.Tensor:
        B, T, _ = h.shape
        cfg = self.cfg
        n = self.pre_attn_norm(h) if n_pre is None else n_pre

        if self.layer_type == "full_attention":
            q_raw, k_raw, v_raw = self.qkv_grp(n, L_bits)
            pf_o = self.o_ll.prefetch()
            # CRITICAL scatter dq ONLY onto the Q half [B, T, 24, 256]; gate remains frozen!
            q, gate = q_raw.view(B, T, cfg.n_q_L, cfg.head_dim * 2).chunk(2, dim=-1)
            if dq is not None:
                q = q + dq.to(q.dtype).view(B, T, cfg.n_q_L, cfg.head_dim)
            k = k_raw.view(B, T, cfg.n_kv_L, cfg.head_dim)
            if dk is not None:
                k = k + dk.to(k.dtype).view(B, T, cfg.n_kv_L, cfg.head_dim)
            v = v_raw.view(B, T, cfg.n_kv_L, cfg.head_dim)
            if dv is not None:
                v = v + dv.to(v.dtype).view(B, T, cfg.n_kv_L, cfg.head_dim)

            q = apply_partial_rope_bthd(gemma_rms_norm(q, self.q_norm_L, cfg.rms_norm_eps), cos, sin, cfg.rot_dim)
            k = apply_partial_rope_bthd(gemma_rms_norm(k, self.k_norm_L, cfg.rms_norm_eps), cos, sin, cfg.rot_dim)
            a = flash_attn_varlen_func(
                q.reshape(B * T, cfg.n_q_L, cfg.head_dim),
                k.reshape(B * T, cfg.n_kv_L, cfg.head_dim),
                v.reshape(B * T, cfg.n_kv_L, cfg.head_dim),
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                causal=True,
            ).view(B, T, cfg.n_q_L, cfg.head_dim)
            a = (a * torch.sigmoid(gate)).reshape(B, T, cfg.n_q_L * cfg.head_dim)
            pf_gu = self.gu_grp.prefetch()
            h = h + self.o_ll(a, L_bits, prefetched_c8=pf_o)
        else:
            assert dq is None and dk is None and dv is None, "GDN layers must not receive QKV cross!"
            n_rot = self.gdn_qz_grp.rotate_input(n)
            qkv_raw, z_raw = self.gdn_qz_grp.forward_prerot(n_rot, L_bits)
            a_gate, b_gate = self.gdn_ab_grp.forward_prerot(n_rot, max(L_bits, 8))
            pf_o = self.gdn_o_ll.prefetch()

            dkL = cfg.gdn_k_heads_L * cfg.gdn_head_dim
            rep = cfg.gdn_v_heads_L // cfg.gdn_k_heads_L
            conv_w = self.conv1d_w_L.squeeze(1)

            qkv_c = causal_conv1d_fn(
                x=qkv_raw.contiguous().transpose(1, 2),
                weight=conv_w,
                bias=None,
                seq_idx=seq_idx,
                activation="silu",
            ).transpose(1, 2).contiguous()
            q = qkv_c[..., :dkL].reshape(1, B * T, cfg.gdn_k_heads_L, cfg.gdn_head_dim).repeat_interleave(rep, dim=2)
            k = qkv_c[..., dkL : 2 * dkL].reshape(1, B * T, cfg.gdn_k_heads_L, cfg.gdn_head_dim).repeat_interleave(rep, dim=2)
            v = qkv_c[..., 2 * dkL :].reshape(1, B * T, cfg.gdn_v_heads_L, cfg.gdn_head_dim)
            g = (-self.A_log_L.exp() * F.softplus(a_gate.float() + self.dt_bias_L)).reshape(1, B * T, cfg.gdn_v_heads_L)
            beta = torch.sigmoid(b_gate.float()).reshape(1, B * T, cfg.gdn_v_heads_L)
            y, _ = chunk_gated_delta_rule(
                q, k, v, g=g, beta=beta,
                initial_state=None, output_final_state=False,
                use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens,
            )
            z = z_raw.view(B, T, cfg.gdn_v_heads_L, cfg.gdn_head_dim)
            a = gated_rms_norm(y.view(B, T, cfg.gdn_v_heads_L, cfg.gdn_head_dim), z, self.gdn_norm_L, cfg.rms_norm_eps).reshape(B, T, -1)
            pf_gu = self.gu_grp.prefetch()
            h = h + self.gdn_o_ll(a, L_bits, prefetched_c8=pf_o)

        n2 = gemma_rms_norm(h, self.post_norm_L, cfg.rms_norm_eps)
        g_ff, u_ff = self.gu_grp(n2, L_bits, prefetched_c8=pf_gu)
        pf_dn = self.down_ll.prefetch()
        mid = fused_swiglu(g_ff, u_ff)
        h = h + self.down_ll(mid, L_bits, prefetched_c8=pf_dn)
        return h

    def forward_packed_mixer_only(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        seq_idx: torch.Tensor,
        L_bits: int = 8,
        n_pre: Optional[torch.Tensor] = None,
        dq: Optional[torch.Tensor] = None,
        dk: Optional[torch.Tensor] = None,
        dv: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Any]:
        """CrossLink-aligned split mixer forward returning `(o_out [B,T,5120], a_mixer [B,T,6144], pf_gu)`."""
        B, T, _ = h.shape
        cfg = self.cfg
        n = self.pre_attn_norm(h) if n_pre is None else n_pre
        assert self.layer_type == "full_attention", "CrossLink paired QKV/mixer split is for Full-Attention stations"
        q_raw, k_raw, v_raw = self.qkv_grp(n, L_bits)
        pf_o = self.o_ll.prefetch()
        q, gate = q_raw.view(B, T, cfg.n_q_L, cfg.head_dim * 2).chunk(2, dim=-1)
        if dq is not None:
            q = q + dq.to(q.dtype).view(B, T, cfg.n_q_L, cfg.head_dim)
        k = k_raw.view(B, T, cfg.n_kv_L, cfg.head_dim)
        if dk is not None:
            k = k + dk.to(k.dtype).view(B, T, cfg.n_kv_L, cfg.head_dim)
        v = v_raw.view(B, T, cfg.n_kv_L, cfg.head_dim)
        if dv is not None:
            v = v + dv.to(v.dtype).view(B, T, cfg.n_kv_L, cfg.head_dim)

        q = apply_partial_rope_bthd(gemma_rms_norm(q, self.q_norm_L, cfg.rms_norm_eps), cos, sin, cfg.rot_dim)
        k = apply_partial_rope_bthd(gemma_rms_norm(k, self.k_norm_L, cfg.rms_norm_eps), cos, sin, cfg.rot_dim)
        a = flash_attn_varlen_func(
            q.reshape(B * T, cfg.n_q_L, cfg.head_dim),
            k.reshape(B * T, cfg.n_kv_L, cfg.head_dim),
            v.reshape(B * T, cfg.n_kv_L, cfg.head_dim),
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            causal=True,
        ).view(B, T, cfg.n_q_L, cfg.head_dim)
        a = (a * torch.sigmoid(gate)).reshape(B, T, cfg.n_q_L * cfg.head_dim)
        pf_gu = self.gu_grp.prefetch()
        o_out = self.o_ll(a, L_bits, prefetched_c8=pf_o)
        return o_out, a, pf_gu

    def forward_packed_ffn_gu(
        self,
        h: torch.Tensor,
        L_bits: int = 8,
        prefetched_c8: Any = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]:
        """CrossLink-aligned split FFN gate/up returning `(n2 [B,T,5120], g_ff [B,T,17408], u_ff [B,T,17408], pf_dn)`."""
        n2 = gemma_rms_norm(h, self.post_norm_L, self.cfg.rms_norm_eps)
        g_ff, u_ff = self.gu_grp(n2, L_bits, prefetched_c8=prefetched_c8)
        pf_dn = self.down_ll.prefetch()
        return n2, g_ff, u_ff, pf_dn

    def forward_packed_ffn_down(
        self,
        mid: torch.Tensor,
        L_bits: int = 8,
        prefetched_c8: Any = None,
    ) -> torch.Tensor:
        """CrossLink-aligned split FFN down returning `d_out [B,T,5120]`."""
        return self.down_ll(mid, L_bits, prefetched_c8=prefetched_c8)

    def forward_stateful(
        self,
        h: torch.Tensor,
        positions: torch.Tensor,
        layer_state: Qwen27BLayerState,
        L_bits: int = 8,
        n_pre: Optional[torch.Tensor] = None,
        dq: Optional[torch.Tensor] = None,
        dk: Optional[torch.Tensor] = None,
        dv: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = h.shape
        cfg = self.cfg
        n = self.pre_attn_norm(h) if n_pre is None else n_pre

        if self.layer_type == "full_attention":
            cos, sin = compute_partial_rope(positions, cfg.rot_dim, cfg.rope_theta)
            q_raw, k_raw, v_raw = self.qkv_grp(n, L_bits)
            q, gate = q_raw.view(B, T, cfg.n_q_L, cfg.head_dim * 2).chunk(2, dim=-1)
            if dq is not None:
                q = q + dq.to(q.dtype).view(B, T, cfg.n_q_L, cfg.head_dim)
            k = k_raw.view(B, T, cfg.n_kv_L, cfg.head_dim)
            if dk is not None:
                k = k + dk.to(k.dtype).view(B, T, cfg.n_kv_L, cfg.head_dim)
            v = v_raw.view(B, T, cfg.n_kv_L, cfg.head_dim)
            if dv is not None:
                v = v + dv.to(v.dtype).view(B, T, cfg.n_kv_L, cfg.head_dim)

            q = apply_partial_rope_bthd(gemma_rms_norm(q, self.q_norm_L, cfg.rms_norm_eps), cos, sin, cfg.rot_dim)
            k = apply_partial_rope_bthd(gemma_rms_norm(k, self.k_norm_L, cfg.rms_norm_eps), cos, sin, cfg.rot_dim)
            pos_off = 0 if layer_state.k is None else layer_state.k.shape[1]
            k_all = k if layer_state.k is None else torch.cat([layer_state.k, k], dim=1)
            v_all = v if layer_state.v is None else torch.cat([layer_state.v, v], dim=1)
            layer_state.k = k_all
            layer_state.v = v_all
            a = (sdpa_causal_offset_27b(q, k_all, v_all, pos_off) * torch.sigmoid(gate)).reshape(
                B, T, cfg.n_q_L * cfg.head_dim
            )
            h = h + self.o_ll(a, L_bits)
        else:
            assert dq is None and dk is None and dv is None
            n_rot = self.gdn_qz_grp.rotate_input(n)
            qkv_raw, z_raw = self.gdn_qz_grp.forward_prerot(n_rot, L_bits)
            a_gate, b_gate = self.gdn_ab_grp.forward_prerot(n_rot, max(L_bits, 8))
            dkL = cfg.gdn_k_heads_L * cfg.gdn_head_dim
            qkv_c, layer_state.conv = causal_conv1d_diff_step(qkv_raw, self.conv1d_w_L, layer_state.conv)
            q = qkv_c[..., :dkL].view(B, T, cfg.gdn_k_heads_L, cfg.gdn_head_dim)
            k = qkv_c[..., dkL : 2 * dkL].view(B, T, cfg.gdn_k_heads_L, cfg.gdn_head_dim)
            v = qkv_c[..., 2 * dkL :].view(B, T, cfg.gdn_v_heads_L, cfg.gdn_head_dim)
            g = -self.A_log_L.exp() * F.softplus(a_gate.float() + self.dt_bias_L)
            beta = torch.sigmoid(b_gate.float())
            y, layer_state.gdn = gdn_step_exact(q, k, v, g, beta, layer_state.gdn)
            z = z_raw.view(B, T, cfg.gdn_v_heads_L, cfg.gdn_head_dim)
            a = gated_rms_norm(y, z, self.gdn_norm_L, cfg.rms_norm_eps).reshape(B, T, -1)
            h = h + self.gdn_o_ll(a, L_bits)

        n2 = gemma_rms_norm(h, self.post_norm_L, cfg.rms_norm_eps)
        g_ff, u_ff = self.gu_grp(n2, L_bits)
        mid = fused_swiglu(g_ff, u_ff)
        h = h + self.down_ll(mid, L_bits)
        return h


# ============================================================================
# 4. Complete Frozen 27B Container
# ============================================================================
class Frozen27BBackbone(nn.Module):
    def __init__(
        self,
        vlm_dir: Path,
        device: torch.device,
        shard_group: Any = None,
        cfg: Optional[Qwen27BConfig] = None,
    ) -> None:
        super().__init__()
        self.vlm_dir = Path(vlm_dir)
        self.device = device
        self.shard_group = shard_group
        self.cfg = cfg if cfg is not None else Qwen27BConfig()

        head_pack = load_file(str(self.vlm_dir / "embed_norm_head.safetensors"), device="cpu")
        self.register_buffer("embed_text_L", head_pack["embed_tokens.weight"].to(device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("final_norm_L", head_pack["norm.weight"].to(device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("lm_head_L", head_pack["lm_head.weight"].to(device, dtype=torch.bfloat16).contiguous())
        del head_pack

        self.layers = nn.ModuleList()
        for li in range(self.cfg.num_layers):
            pack = load_file(str(self.vlm_dir / f"layer_{li:02d}.safetensors"), device="cpu")
            ly = Frozen27BLayer(self.cfg, li, pack, device=device, shard_group=shard_group)
            del pack
            self.layers.append(ly)

        assert sum(1 for _ in self.parameters()) == 0, "FATAL: Frozen27BBackbone must have ZERO nn.Parameter!"

    def init_session_state(self) -> Qwen27BSessionState:
        return Qwen27BSessionState(
            layers=[Qwen27BLayerState(layer_type=self.cfg.layer_type(li)) for li in range(self.cfg.num_layers)],
            computed_len=0,
        )

    def embed_ids(self, tok_ids: torch.Tensor, neutral_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        tok_ids = tok_ids.to(self.device, non_blocking=True)
        safe = tok_ids.clamp(min=0)
        emb = F.embedding(safe, self.embed_text_L)
        if neutral_vec is not None:
            is_n = tok_ids < 0
            emb = torch.where(is_n.unsqueeze(-1), neutral_vec.to(emb.dtype).view(1, 1, -1), emb)
        return emb

    def apply_final_norm(self, h: torch.Tensor) -> torch.Tensor:
        return gemma_rms_norm(h, self.final_norm_L, self.cfg.rms_norm_eps)

    def frozen_L_hash(self) -> str:
        """
        Exact SHA-256 fingerprint matching `DualTowerLM.frozen_L_hash()`!
        Because rank 0 of `shard_group` owns rows 0..out//ws-1 (always >4096 bytes per projection),
        rank 0 produces the exact canonical hash `51d6d1f0...` even when sharded across 8 GPUs!
        """
        h = hashlib.sha256()
        h.update(self.embed_text_L.detach().cpu().view(torch.uint8).numpy().tobytes()[:65536])
        h.update(self.final_norm_L.detach().cpu().view(torch.uint8).numpy().tobytes())
        h.update(self.lm_head_L.detach().cpu().view(torch.uint8).numpy().tobytes()[:65536])
        for ly in self.layers:
            h.update(ly.in_norm_L.detach().cpu().view(torch.uint8).numpy().tobytes())
            h.update(ly.post_norm_L.detach().cpu().view(torch.uint8).numpy().tobytes())
            for m in ly.modules():
                if isinstance(m, FrozenMatGPTQLinear):
                    h.update(m.c8.detach().cpu().numpy().tobytes()[:4096])
                    h.update(m.scale_fp16.detach().cpu().numpy().tobytes()[:512])
        return h.hexdigest()

    def total_logical_params(self) -> int:
        n = int(self.embed_text_L.numel() + self.final_norm_L.numel() + self.lm_head_L.numel())
        for ly in self.layers:
            for k, b in ly.named_buffers():
                if k in ("in_norm_L", "post_norm_L", "q_norm_L", "k_norm_L", "conv1d_w_L", "A_log_L", "dt_bias_L", "gdn_norm_L"):
                    n += int(b.numel())
            for m in ly.modules():
                if isinstance(m, FrozenMatGPTQLinear):
                    n += int(m.out_features * m.in_features)
        return n
