#!/usr/bin/env python3
"""Frozen 15B acoustic backbone for Skydive-Neo.

36 MoE layers with the original routing, activation gradients and sharding.
The two fixed acoustic prompts use a compact embedding table in audio/.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

_PRIM_DIR = Path(__file__).resolve().parent / "_prim"
if str(_PRIM_DIR) not in sys.path:
    sys.path.insert(0, str(_PRIM_DIR))
import frozen_matgptq  # noqa: E402

try:
    from flash_attn import flash_attn_varlen_func
except ImportError:
    def flash_attn_varlen_func(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        causal: bool = True,
    ) -> torch.Tensor:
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


_USE_GROUPED_MM: bool = hasattr(torch, "_grouped_mm")


def set_use_grouped_mm(enabled: bool) -> None:
    global _USE_GROUPED_MM
    _USE_GROUPED_MM = bool(enabled) and hasattr(torch, "_grouped_mm")


@dataclass
class Acoustic15BConfig:
    num_layers: int = 36
    hidden_size: int = 2048
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    head_dim: int = 128
    moe_intermediate_size: int = 768
    source_num_experts: int = 128
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = True
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    vocab_size: int = 160916
    keep_ids: List[List[int]] = field(default_factory=list)

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> "Acoustic15BConfig":
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        tc = cfg["thinker_config"]["text_config"]
        ep = cfg.get("expert_pruning") or {}
        keep_ids = ep.get("keep_ids")
        n_layers = int(tc["num_hidden_layers"])
        if not keep_ids:
            keep_ids = [list(range(int(tc["num_experts"]))) for _ in range(n_layers)]
        return cls(
            num_layers=n_layers,
            hidden_size=int(tc["hidden_size"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            moe_intermediate_size=int(tc["moe_intermediate_size"]),
            source_num_experts=int(tc["num_experts"]),
            num_experts_per_tok=int(tc["num_experts_per_tok"]),
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta=float(tc.get("rope_theta", 1000000.0)),
            vocab_size=int(tc["vocab_size"]),
            keep_ids=[[int(x) for x in row] for row in keep_ids],
        )


# ============================================================================
# 1. Exact Qwen3-Omni-MoE Primitives (RMSNorm, Full 1D RoPE, Causal SDPA)
# ============================================================================
def qwen_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    r = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return weight * r.to(x.dtype)


def compute_full_rope(
    positions: torch.Tensor,
    head_dim: int = 128,
    theta: float = 1000000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = positions.device
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / float(head_dim)))
    if positions.ndim == 1:
        freqs = torch.outer(positions.float(), inv_freq)
        cos = freqs.cos().unsqueeze(0).unsqueeze(2)
        sin = freqs.sin().unsqueeze(0).unsqueeze(2)
    else:
        freqs = positions.float().unsqueeze(-1) * inv_freq.view(1, 1, -1)
        cos = freqs.cos().unsqueeze(2)
        sin = freqs.sin().unsqueeze(2)
    return cos, sin


def apply_full_rope_bthd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    y = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return y.to(x.dtype)


def sdpa_causal_offset_15b(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    pos_offset: int,
) -> torch.Tensor:
    B, T, Hq, D = q.shape
    Hkv = k_all.shape[2]
    S_tot = k_all.shape[1]
    if T == 0 or S_tot == 0:
        return q
    if q.is_cuda and T > 4 and pos_offset == S_tot - T:
        # FA2 right-aligns the causal mask for unequal Q/K lengths. Use the
        # same attention kernel as packed training, preserving native GQA.
        cuq = torch.arange(B+1, device=q.device, dtype=torch.int32)*T
        cuk = torch.arange(B+1, device=q.device, dtype=torch.int32)*S_tot
        return flash_attn_varlen_func(q.contiguous().view(B*T,Hq,D), k_all.contiguous().view(B*S_tot,Hkv,D),
                                      v_all.contiguous().view(B*S_tot,Hkv,D), cuq, cuk, T, S_tot,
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
# 2. Frozen Sharded MoE Expert MLP with Exact Analytical Backward
# ============================================================================
def _grouped_matmul_bf16(
    x_sorted: torch.Tensor,      # [M, K] bf16
    w_3d: torch.Tensor,          # [E, N, K] if transpose_w else [E, K, N]
    offs_i32: torch.Tensor,      # [E] int32 cumulative end offsets
    counts_list: Optional[List[int]],
    transpose_w: bool,
) -> torch.Tensor:
    M = x_sorted.shape[0]
    if M == 0:
        N = w_3d.shape[1] if transpose_w else w_3d.shape[2]
        return x_sorted.new_empty((0, N))
    if _USE_GROUPED_MM and x_sorted.is_cuda and x_sorted.dtype == torch.bfloat16:
        b = w_3d.transpose(1, 2) if transpose_w else w_3d
        return torch._grouped_mm(x_sorted, b, offs=offs_i32)

    # Exact fallback loop (works on CPU or any GPU without _grouped_mm)
    N = w_3d.shape[1] if transpose_w else w_3d.shape[2]
    out = x_sorted.new_empty((M, N))
    if counts_list is None:
        ends = offs_i32.tolist()
        s = 0
        for e, end in enumerate(ends):
            if end > s:
                xe = x_sorted[s:end]
                out[s:end] = F.linear(xe, w_3d[e]) if transpose_w else torch.matmul(xe, w_3d[e])
            s = end
    else:
        s = 0
        for e, c in enumerate(counts_list):
            if c > 0:
                end = s + c
                xe = x_sorted[s:end]
                out[s:end] = F.linear(xe, w_3d[e]) if transpose_w else torch.matmul(xe, w_3d[e])
                s = end
    return out


def _gather_experts(
    w_gu_local: torch.Tensor,
    w_dn_local: torch.Tensor,
    num_experts: int,
    shard_group: Any,
    prefetched: Optional[Tuple[torch.Tensor, Any, torch.Tensor, Any]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if shard_group is None:
        return w_gu_local, w_dn_local
    if prefetched is not None:
        w_gu_full, work_gu, w_dn_full, work_dn = prefetched
        if work_gu is not None:
            work_gu.wait()
        if work_dn is not None:
            work_dn.wait()
        return w_gu_full, w_dn_full
    w_gu_full = torch.empty(
        (num_experts, w_gu_local.shape[1], w_gu_local.shape[2]),
        device=w_gu_local.device,
        dtype=w_gu_local.dtype,
    )
    w_dn_full = torch.empty(
        (num_experts, w_dn_local.shape[1], w_dn_local.shape[2]),
        device=w_dn_local.device,
        dtype=w_dn_local.dtype,
    )
    work_gu = dist.all_gather_into_tensor(w_gu_full, w_gu_local, group=shard_group, async_op=True)
    work_dn = dist.all_gather_into_tensor(w_dn_full, w_dn_local, group=shard_group, async_op=True)
    work_gu.wait()
    work_dn.wait()
    return w_gu_full, w_dn_full


class _FrozenShardedExpertMLPFn(torch.autograd.Function):
    """
    Differentiable frozen SwiGLU MoE expert forward & exact analytical input backward!
      - Zero weight gradients (100% frozen experts).
      - Gathers `w_gu` [E, 2*I, H] and `w_dn` [E, H, I] across `shard_group` on demand,
        and frees them immediately unless `recompute_cache_wq_ctx(True)` is active!
    """

    @staticmethod
    def forward(
        ctx,
        x_sorted: torch.Tensor,       # [M, H] bf16
        offs_i32: torch.Tensor,       # [E] int32
        w_gu_local: torch.Tensor,     # [E_local, 2*I, H] bf16
        w_dn_local: torch.Tensor,     # [E_local, H, I] bf16
        num_experts: int,
        inter_dim: int,
        shard_group: Any,
        prefetched: Optional[Tuple[torch.Tensor, Any, torch.Tensor, Any]] = None,
    ) -> torch.Tensor:
        w_gu, w_dn = _gather_experts(w_gu_local, w_dn_local, num_experts, shard_group, prefetched)
        xs = x_sorted.contiguous()
        gu = _grouped_matmul_bf16(xs, w_gu, offs_i32, None, transpose_w=True)
        g, u = gu.split(inter_dim, dim=-1)
        # Match the native BF16 MLP: SiLU is rounded before multiplication.
        act = (F.silu(g) * u).contiguous()
        out = _grouped_matmul_bf16(act, w_dn, offs_i32, None, transpose_w=True)

        cache_w = bool(getattr(frozen_matgptq._RECOMPUTE_TLS, "cache_wq", False) and ctx.needs_input_grad[0])
        if cache_w:
            ctx.save_for_backward(xs, offs_i32, w_gu_local, w_dn_local, w_gu, w_dn)
        else:
            del w_gu, w_dn
            ctx.save_for_backward(xs, offs_i32, w_gu_local, w_dn_local)
        ctx.num_experts = num_experts
        ctx.inter_dim = inter_dim
        ctx.shard_group = shard_group
        ctx.needs_dx = ctx.needs_input_grad[0]
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_dx:
            return None, None, None, None, None, None, None, None
        saved = ctx.saved_tensors
        xs, offs_i32, w_gu_local, w_dn_local = saved[0], saved[1], saved[2], saved[3]
        if len(saved) == 6:
            w_gu, w_dn = saved[4], saved[5]
            cached = True
        else:
            cached = False
            w_gu, w_dn = _gather_experts(w_gu_local, w_dn_local, ctx.num_experts, ctx.shard_group, None)

        go = grad_out.contiguous()
        # 1. Recompute gate & up projections
        gu = _grouped_matmul_bf16(xs, w_gu, offs_i32, None, transpose_w=True)
        g, u = gu.split(ctx.inter_dim, dim=-1)
        gf = g.float()
        uf = u.float()
        sig = torch.sigmoid(gf)
        silu_g = gf * sig
        dsilu_dg = sig * (1.0 + gf * (1.0 - sig))

        # 2. grad_act = grad_out @ W_dn (non-transposed W_dn: [E, H, I]!)
        grad_act = _grouped_matmul_bf16(go, w_dn, offs_i32, None, transpose_w=False)
        grad_g = ((grad_act * u).float() * dsilu_dg).to(xs.dtype)
        grad_u = grad_act * F.silu(g)
        grad_gu = torch.cat([grad_g, grad_u], dim=-1).contiguous()

        # 3. grad_x = grad_gu @ W_gu (non-transposed W_gu: [E, 2*I, H]!)
        grad_x = _grouped_matmul_bf16(grad_gu, w_gu, offs_i32, None, transpose_w=False)
        if not cached:
            del w_gu, w_dn
        return grad_x, None, None, None, None, None, None, None


class FrozenShardedMoE(nn.Module):
    """
    Exact frozen `sparse MoE` with intra-node NVLink sharded experts.
    Router runs with source-width 128-column GEMM + softmax + TopK for bit-exact parity!
    """

    def __init__(
        self,
        cfg: Acoustic15BConfig,
        layer_idx: int,
        gate_weight: torch.Tensor,   # [E_l, H] bf16
        w_gu_local: torch.Tensor,    # [E_local, 2*I, H] bf16
        w_dn_local: torch.Tensor,    # [E_local, H, I] bf16
        shard_group: Any,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        self.inter_dim = cfg.moe_intermediate_size
        self.source_experts = cfg.source_num_experts
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = cfg.norm_topk_prob
        self.shard_group = shard_group

        keep = cfg.keep_ids[layer_idx]
        self.num_experts = len(keep)

        # Pre-expand router weight to exact [128, H] source GEMM shape (tiny: 128*2048*2 = 512 KB!)
        expanded_gate = torch.zeros((self.source_experts, self.hidden_size), dtype=torch.bfloat16)
        keep_t = torch.tensor(keep, dtype=torch.long)
        expanded_gate.index_copy_(0, keep_t, gate_weight.to(torch.bfloat16))
        orig_to_compact = torch.full((self.source_experts,), -1, dtype=torch.long)
        orig_to_compact[keep_t] = torch.arange(self.num_experts, dtype=torch.long)

        # Mask for 128-wide softmax (-inf on pruned experts, 0.0 on kept experts)
        prune_bias = torch.full((1, self.source_experts), float("-inf"), dtype=torch.bfloat16)
        prune_bias[0, keep_t] = 0.0

        self.register_buffer("expanded_gate_w", expanded_gate.to(device).contiguous())
        self.register_buffer("keep_ids_t", keep_t.to(device).contiguous())
        self.register_buffer("orig_to_compact", orig_to_compact.to(device).contiguous())
        self.register_buffer("prune_bias", prune_bias.to(device).contiguous())
        self.register_buffer("w_gu_local", w_gu_local.to(device=device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("w_dn_local", w_dn_local.to(device=device, dtype=torch.bfloat16).contiguous())

    def prefetch(self) -> Optional[Tuple[torch.Tensor, Any, torch.Tensor, Any]]:
        if self.shard_group is None:
            return None
        w_gu_full = torch.empty(
            (self.num_experts, self.w_gu_local.shape[1], self.w_gu_local.shape[2]),
            device=self.w_gu_local.device,
            dtype=self.w_gu_local.dtype,
        )
        w_dn_full = torch.empty(
            (self.num_experts, self.w_dn_local.shape[1], self.w_dn_local.shape[2]),
            device=self.w_dn_local.device,
            dtype=self.w_dn_local.dtype,
        )
        work_gu = dist.all_gather_into_tensor(w_gu_full, self.w_gu_local, group=self.shard_group, async_op=True)
        work_dn = dist.all_gather_into_tensor(w_dn_full, self.w_dn_local, group=self.shard_group, async_op=True)
        return (w_gu_full, work_gu, w_dn_full, work_dn)

    def forward(
        self,
        hidden_states: torch.Tensor,
        prefetched: Optional[Tuple[torch.Tensor, Any, torch.Tensor, Any]] = None,
    ) -> torch.Tensor:
        B, T, H = hidden_states.shape
        x_flat = hidden_states.reshape(-1, H)
        N = x_flat.shape[0]

        # Exact sparse MoE routing (keeps exact 128-wide GEMM & FP32 softmax!)
        raw_128 = F.linear(x_flat, self.expanded_gate_w)
        # Apply -inf mask to pruned slots without reallocating index_copy
        router_logits = raw_128 + self.prune_bias
        routing_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        routing_weights, orig_selected = torch.topk(routing_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(x_flat.dtype)

        selected_experts = self.orig_to_compact[orig_selected]  # [N, K]
        valid_sel = selected_experts >= 0
        # Zero weight on any rare FP32 softmax underflow pruned slot
        eff_weights = torch.where(valid_sel, routing_weights, routing_weights.new_zeros(()))
        safe_experts = selected_experts.clamp(min=0)

        # Sort N*K token-expert assignments by expert ID for contiguous grouped GEMM
        flat_exp = safe_experts.reshape(-1)  # [M], M = N * K
        sort_idx = torch.argsort(flat_exp, stable=False)
        sorted_exp = flat_exp[sort_idx]
        tok_idx = torch.div(sort_idx, self.top_k, rounding_mode="floor")
        sorted_w = eff_weights.reshape(-1)[sort_idx]

        # Compute cumulative expert end offsets [E] int32
        counts = torch.bincount(sorted_exp, minlength=self.num_experts)
        offs_i32 = counts.cumsum(dim=0).to(torch.int32)

        x_sorted = x_flat.index_select(0, tok_idx)
        y_sorted = _FrozenShardedExpertMLPFn.apply(
            x_sorted,
            offs_i32,
            self.w_gu_local,
            self.w_dn_local,
            self.num_experts,
            self.inter_dim,
            self.shard_group,
            prefetched,
        )
        y_weighted = (y_sorted * sorted_w.unsqueeze(-1)).to(x_flat.dtype)
        # Native source accumulates experts in increasing ID order with a BF16
        # rounding after every addition. A single atomic index_add is unordered
        # and changes the frozen MoE, especially when reused across 36 layers.
        inverse = torch.empty_like(sort_idx)
        inverse[sort_idx] = torch.arange(sort_idx.numel(), device=sort_idx.device)
        by_token = y_weighted.index_select(0, inverse).view(N, self.top_k, H)
        order = torch.argsort(safe_experts, dim=-1)
        ordered = torch.gather(by_token, 1, order.unsqueeze(-1).expand(-1, -1, H))
        out = x_flat.new_zeros((N, H))
        for slot in range(self.top_k):
            out = out + ordered[:, slot]
        return out.reshape(B, T, H)


# ============================================================================
# 3. Single Frozen 15B Layer with Pre-Norm Snapshot & QKV Cross Injection
# ============================================================================
@dataclass
class Acoustic15BLayerState:
    k: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None

    def clone(self) -> "Acoustic15BLayerState":
        return Acoustic15BLayerState(
            k=self.k.clone() if self.k is not None else None,
            v=self.v.clone() if self.v is not None else None,
        )


@dataclass
class Acoustic15BSessionState:
    layers: List[Acoustic15BLayerState]
    computed_len: int = 0

    def clone(self) -> "Acoustic15BSessionState":
        return Acoustic15BSessionState(
            layers=[ls.clone() for ls in self.layers],
            computed_len=self.computed_len,
        )


class Frozen15BLayer(nn.Module):
    def __init__(
        self,
        cfg: Acoustic15BConfig,
        layer_idx: int,
        tensors: Dict[str, torch.Tensor],
        w_gu_local: torch.Tensor,
        w_dn_local: torch.Tensor,
        shard_group: Any,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx

        # All frozen buffers — ZERO nn.Parameter!
        self.register_buffer("in_norm", tensors["input_layernorm.weight"].to(device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("post_norm", tensors["post_attention_layernorm.weight"].to(device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("q_norm", tensors["self_attn.q_norm.weight"].to(device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("k_norm", tensors["self_attn.k_norm.weight"].to(device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("q_w", tensors["self_attn.q_proj.weight"].to(device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("k_w", tensors["self_attn.k_proj.weight"].to(device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("v_w", tensors["self_attn.v_proj.weight"].to(device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("o_w", tensors["self_attn.o_proj.weight"].to(device, dtype=torch.bfloat16).contiguous())

        self.moe = FrozenShardedMoE(
            cfg=cfg,
            layer_idx=layer_idx,
            gate_weight=tensors["mlp.gate.weight"],
            w_gu_local=w_gu_local,
            w_dn_local=w_dn_local,
            shard_group=shard_group,
            device=device,
        )

    def pre_attn_norm(self, h: torch.Tensor) -> torch.Tensor:
        return qwen_rms_norm(h, self.in_norm, self.cfg.rms_norm_eps)

    def forward_packed(
        self,
        h: torch.Tensor,                  # [B, T, 2048] bf16
        cos: torch.Tensor,                # [B, T, 1, 64] fp32
        sin: torch.Tensor,                # [B, T, 1, 64] fp32
        cu_seqlens: torch.Tensor,         # [num_docs + 1] int32
        max_seqlen: int,
        n_pre: Optional[torch.Tensor] = None,
        dq: Optional[torch.Tensor] = None,
        dk: Optional[torch.Tensor] = None,
        dv: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = h.shape
        cfg = self.cfg
        n = self.pre_attn_norm(h) if n_pre is None else n_pre

        # Prefetch MoE expert weights over NVLink while attention runs!
        pf = self.moe.prefetch()

        q_raw = F.linear(n, self.q_w)
        k_raw = F.linear(n, self.k_w)
        v_raw = F.linear(n, self.v_w)
        if dq is not None:
            q_raw = q_raw + dq.to(q_raw.dtype)
        if dk is not None:
            k_raw = k_raw + dk.to(k_raw.dtype)
        if dv is not None:
            v_raw = v_raw + dv.to(v_raw.dtype)

        q = apply_full_rope_bthd(
            qwen_rms_norm(q_raw.view(B, T, cfg.num_attention_heads, cfg.head_dim), self.q_norm, cfg.rms_norm_eps),
            cos,
            sin,
        )
        k = apply_full_rope_bthd(
            qwen_rms_norm(k_raw.view(B, T, cfg.num_key_value_heads, cfg.head_dim), self.k_norm, cfg.rms_norm_eps),
            cos,
            sin,
        )
        v = v_raw.view(B, T, cfg.num_key_value_heads, cfg.head_dim)

        attn_out = flash_attn_varlen_func(
            q.reshape(B * T, cfg.num_attention_heads, cfg.head_dim),
            k.reshape(B * T, cfg.num_key_value_heads, cfg.head_dim),
            v.reshape(B * T, cfg.num_key_value_heads, cfg.head_dim),
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            causal=True,
        ).view(B, T, cfg.num_attention_heads * cfg.head_dim)
        h = h + F.linear(attn_out, self.o_w)

        n2 = qwen_rms_norm(h, self.post_norm, cfg.rms_norm_eps)
        h = h + self.moe(n2, prefetched=pf)
        return h

    def forward_stateful(
        self,
        h: torch.Tensor,                  # [B, T, 2048] bf16
        positions: torch.Tensor,          # [T] int64
        layer_state: Acoustic15BLayerState,
        n_pre: Optional[torch.Tensor] = None,
        dq: Optional[torch.Tensor] = None,
        dk: Optional[torch.Tensor] = None,
        dv: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = h.shape
        cfg = self.cfg
        cos, sin = compute_full_rope(positions, cfg.head_dim, cfg.rope_theta)
        n = self.pre_attn_norm(h) if n_pre is None else n_pre

        pf = self.moe.prefetch()

        q_raw = F.linear(n, self.q_w)
        k_raw = F.linear(n, self.k_w)
        v_raw = F.linear(n, self.v_w)
        if dq is not None:
            q_raw = q_raw + dq.to(q_raw.dtype)
        if dk is not None:
            k_raw = k_raw + dk.to(k_raw.dtype)
        if dv is not None:
            v_raw = v_raw + dv.to(v_raw.dtype)

        q = apply_full_rope_bthd(
            qwen_rms_norm(q_raw.view(B, T, cfg.num_attention_heads, cfg.head_dim), self.q_norm, cfg.rms_norm_eps),
            cos,
            sin,
        )
        k = apply_full_rope_bthd(
            qwen_rms_norm(k_raw.view(B, T, cfg.num_key_value_heads, cfg.head_dim), self.k_norm, cfg.rms_norm_eps),
            cos,
            sin,
        )
        v = v_raw.view(B, T, cfg.num_key_value_heads, cfg.head_dim)

        pos_off = 0 if layer_state.k is None else layer_state.k.shape[1]
        k_all = k if layer_state.k is None else torch.cat([layer_state.k, k], dim=1)
        v_all = v if layer_state.v is None else torch.cat([layer_state.v, v], dim=1)
        layer_state.k = k_all
        layer_state.v = v_all

        attn_out = sdpa_causal_offset_15b(q, k_all, v_all, pos_offset=pos_off).reshape(
            B, T, cfg.num_attention_heads * cfg.head_dim
        )
        h = h + F.linear(attn_out, self.o_w)

        n2 = qwen_rms_norm(h, self.post_norm, cfg.rms_norm_eps)
        h = h + self.moe(n2, prefetched=pf)
        return h


# ============================================================================
# 4. Complete Frozen 15B Thinker Container
# ============================================================================
class Frozen15BBackbone(nn.Module):
    """
    100% Frozen 15B acoustic Thinker Backbone (36L MoE, BF16, optional NVLink sharding).
    """

    def __init__(
        self,
        model_dir: Path,
        device: torch.device,
        shard_group: Any = None,
        load_lm_head: bool = False,
    ) -> None:
        super().__init__()
        if load_lm_head:
            raise ValueError("The acoustic encoder uses hidden states only. Set load_lm_head=False.")
        self.model_dir = Path(model_dir)
        self.device = device
        self.shard_group = shard_group
        self.cfg = Acoustic15BConfig.from_model_dir(self.model_dir)

        ws = dist.get_world_size(shard_group) if shard_group is not None else 1
        rk = dist.get_rank(shard_group) if shard_group is not None else 0

        idx_path = self.model_dir / "model.safetensors.index.json"
        wmap: Dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

        # Open each shard lazily and reuse handles during init
        open_files: Dict[str, Any] = {}

        def _get_tensor(key: str) -> torch.Tensor:
            fn = wmap[key]
            fh = open_files.get(fn)
            if fh is None:
                fh = safe_open(str(self.model_dir / fn), framework="pt", device="cpu")
                open_files[fn] = fh
            return fh.get_tensor(key)

        try:
            self.register_buffer(
                "embed_tokens",
                _get_tensor("thinker.model.embed_tokens.weight").to(device, dtype=torch.bfloat16).contiguous(),
            )
            self.register_buffer(
                "final_norm",
                _get_tensor("thinker.model.norm.weight").to(device, dtype=torch.bfloat16).contiguous(),
            )
            self.lm_head = None

            self.layers = nn.ModuleList()
            for li in range(self.cfg.num_layers):
                prefix = f"thinker.model.layers.{li}."
                non_exp = {
                    k: _get_tensor(prefix + k)
                    for k in (
                        "input_layernorm.weight",
                        "post_attention_layernorm.weight",
                        "self_attn.q_norm.weight",
                        "self_attn.k_norm.weight",
                        "self_attn.q_proj.weight",
                        "self_attn.k_proj.weight",
                        "self_attn.v_proj.weight",
                        "self_attn.o_proj.weight",
                        "mlp.gate.weight",
                    )
                }
                n_exp = len(self.cfg.keep_ids[li])
                assert n_exp % ws == 0, f"Layer {li} num_experts={n_exp} not divisible by shard_ws={ws}"
                e_local = n_exp // ws
                e_lo = rk * e_local
                e_hi = e_lo + e_local

                H = self.cfg.hidden_size
                I = self.cfg.moe_intermediate_size
                w_gu_local = torch.empty((e_local, 2 * I, H), dtype=torch.bfloat16)
                w_dn_local = torch.empty((e_local, H, I), dtype=torch.bfloat16)
                for loc_i, e_i in enumerate(range(e_lo, e_hi)):
                    ep = f"{prefix}mlp.experts.{e_i}."
                    w_gu_local[loc_i, :I] = _get_tensor(ep + "gate_proj.weight")
                    w_gu_local[loc_i, I:] = _get_tensor(ep + "up_proj.weight")
                    w_dn_local[loc_i] = _get_tensor(ep + "down_proj.weight")

                ly = Frozen15BLayer(
                    cfg=self.cfg,
                    layer_idx=li,
                    tensors=non_exp,
                    w_gu_local=w_gu_local,
                    w_dn_local=w_dn_local,
                    shard_group=shard_group,
                    device=device,
                )
                del non_exp, w_gu_local, w_dn_local
                self.layers.append(ly)
        finally:
            open_files.clear()

        # Hard invariant: ZERO trainable parameters inside frozen backbone!
        assert sum(1 for _ in self.parameters()) == 0, "FATAL: Frozen15BBackbone must have ZERO nn.Parameter!"

    def init_session_state(self) -> Acoustic15BSessionState:
        return Acoustic15BSessionState(
            layers=[Acoustic15BLayerState() for _ in range(self.cfg.num_layers)],
            computed_len=0,
        )

    def embed_ids(self, tok_ids: torch.Tensor, neutral_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        tok_ids = tok_ids.to(self.device, non_blocking=True)
        safe = tok_ids.clamp(min=0)
        emb = F.embedding(safe, self.embed_tokens)
        if neutral_vec is not None:
            is_n = tok_ids < 0
            emb = torch.where(is_n.unsqueeze(-1), neutral_vec.to(emb.dtype).view(1, 1, -1), emb)
        return emb

    def apply_final_norm(self, h: torch.Tensor) -> torch.Tensor:
        return qwen_rms_norm(h, self.final_norm, self.cfg.rms_norm_eps)

    def frozen_hash(self) -> str:
        """Deterministic SHA-256 fingerprint of local frozen buffers (for drift detection!)."""
        h = hashlib.sha256()
        h.update(self.embed_tokens.detach().cpu().view(torch.uint8).numpy().tobytes()[:65536])
        h.update(self.final_norm.detach().cpu().view(torch.uint8).numpy().tobytes())
        if self.lm_head is not None:
            h.update(self.lm_head.detach().cpu().view(torch.uint8).numpy().tobytes()[:65536])
        for ly in self.layers:
            h.update(ly.in_norm.detach().cpu().view(torch.uint8).numpy().tobytes())
            h.update(ly.post_norm.detach().cpu().view(torch.uint8).numpy().tobytes())
            h.update(ly.q_w.detach().cpu().view(torch.uint8).numpy().tobytes()[:4096])
            h.update(ly.moe.expanded_gate_w.detach().cpu().view(torch.uint8).numpy().tobytes()[:4096])
            h.update(ly.moe.w_gu_local.detach().cpu().view(torch.uint8).numpy().tobytes()[:4096])
            h.update(ly.moe.w_dn_local.detach().cpu().view(torch.uint8).numpy().tobytes()[:4096])
        return h.hexdigest()

    def total_logical_params(self) -> int:
        ws = dist.get_world_size(self.shard_group) if self.shard_group is not None else 1
        n = int(self.embed_tokens.numel() + self.final_norm.numel())
        if self.lm_head is not None:
            n += int(self.lm_head.numel())
        for ly in self.layers:
            n += int(
                ly.in_norm.numel()
                + ly.post_norm.numel()
                + ly.q_norm.numel()
                + ly.k_norm.numel()
                + ly.q_w.numel()
                + ly.k_w.numel()
                + ly.v_w.numel()
                + ly.o_w.numel()
                + ly.moe.num_experts * self.cfg.hidden_size
                + ws * (ly.moe.w_gu_local.numel() + ly.moe.w_dn_local.numel())
            )
        return n
