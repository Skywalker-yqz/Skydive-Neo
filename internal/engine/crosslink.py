"""CrossLink projections and the Causal Audio Adapter layer."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone_27b import apply_partial_rope_bthd


def rms_norm_weighted(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def bf16_linear(x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
    return F.linear(x, layer.weight.to(x.dtype), None if layer.bias is None else layer.bias.to(x.dtype))


try:
    from flash_attn import flash_attn_varlen_func as _flash_attn_varlen
except Exception:
    _flash_attn_varlen = None


def _causal_self_attn_packed(
    q: torch.Tensor,          # [B, T, Hq, hd]
    k: torch.Tensor,          # [B, T, Hkv, hd]
    v: torch.Tensor,          # [B, T, Hkv, hd]
    cu_seqlens: torch.Tensor, # [N_docs + 1] int32
    max_seqlen: int,
    cu_seqlens_cpu: Optional[List[int]] = None,
    window_size: int = 0,     # 0 = full causal; >0 = exact Ring-Buffer SWA attending [t-W+1 .. t]!
) -> torch.Tensor:
    """Packed varlen causal self-attention with optional native Ring-Buffer SWA (`window_size > 0`)."""
    B, T, Hq, hd = q.shape
    Hkv = k.shape[2]
    assert Hq % Hkv == 0, f"n_kv ({Hkv}) must divide n_q ({Hq}) for GQA / FlashAttention!"
    ws = int(window_size)
    if _flash_attn_varlen is not None and q.is_cuda:
        fa_kwargs = {"causal": True}
        if ws > 0:
            fa_kwargs["window_size"] = (ws - 1, 0)
        out = _flash_attn_varlen(
            q.reshape(B * T, Hq, hd),
            k.reshape(B * T, Hkv, hd),
            v.reshape(B * T, Hkv, hd),
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=int(max_seqlen),
            max_seqlen_k=int(max_seqlen),
            **fa_kwargs,
        )
        return out.view(B, T, Hq * hd)

    # Exact varlen causal / band-causal SWA fallback (CPU / synthetic verification)
    cu = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.tolist()
    rep = Hq // Hkv
    kf = k.repeat_interleave(rep, dim=2)
    vf = v.repeat_interleave(rep, dim=2)
    qf = q.reshape(B * T, Hq, hd)
    kf = kf.reshape(B * T, Hq, hd)
    vf = vf.reshape(B * T, Hq, hd)
    outs = []
    for s, e in zip(cu[:-1], cu[1:]):
        if e <= s:
            continue
        qi = qf[s:e].transpose(0, 1).unsqueeze(0)
        ki = kf[s:e].transpose(0, 1).unsqueeze(0)
        vi = vf[s:e].transpose(0, 1).unsqueeze(0)
        if ws > 0 and (e - s) > ws:
            L_i = e - s
            idx = torch.arange(L_i, device=qi.device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)
            band_mask = (diff >= 0) & (diff < ws)
            oi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=band_mask, is_causal=False)
        else:
            oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True)
        outs.append(oi.squeeze(0).transpose(0, 1).reshape(e - s, Hq * hd))
    return torch.cat(outs, dim=0).view(B, T, Hq * hd)


class LowRankPhasePort(nn.Module):
    """Unified zero-init low-rank CrossLink port with optional sub-chunk phase FiLM (`n_phases` = 1, 3, or 10).

    `B` is strictly zero-initialized (`B = 0`) so Step-0 output is identically 0 across all towers!
    When `n_phases > 1`:
      `z = A(x)` (`[N_src, r]`) -> gathered by `src_idx` & modulated per phase `p in [0..n_phases-1]`:
      `z_p = (1 + gamma[p]) * z + beta[p]` -> `B(z_p)` (`[N_dst, d_out]`).
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        rank: int = 64,
        *,
        n_phases: int = 1,
        zero_init_b: bool = True,
        out_scale: float = 1.0,
        disable_phase_beta: bool = False,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.rank = int(rank)
        self.n_phases = int(n_phases)
        self.out_scale = float(out_scale)
        self.disable_phase_beta = bool(disable_phase_beta)
        self.a = nn.Linear(self.d_in, self.rank, bias=False)
        self.b = nn.Linear(self.rank, self.d_out, bias=False)
        nn.init.normal_(self.a.weight, 0.0, 1.0 / math.sqrt(float(self.d_in)))
        if zero_init_b:
            nn.init.zeros_(self.b.weight)
        else:
            # Target exact output RMS ≈ 0.20 regardless of `out_scale`: std(out) = std(b) * sqrt(rank) * out_scale
            nn.init.normal_(self.b.weight, 0.0, 0.20 / max(1e-6, math.sqrt(float(self.rank)) * self.out_scale))
        if self.n_phases > 1:
            self.phase_gamma = nn.Parameter(torch.zeros(self.n_phases, self.rank, dtype=torch.float32))
            self.phase_beta: Optional[nn.Parameter] = (
                None if self.disable_phase_beta else nn.Parameter(torch.zeros(self.n_phases, self.rank, dtype=torch.float32))
            )
        else:
            self.phase_gamma = None
            self.phase_beta = None

    def encode_bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        return bf16_linear(x, self.a)

    def decode_from_bottleneck(
        self,
        z: torch.Tensor,                          # [..., rank]
        *,
        phase_idx: Optional[torch.Tensor] = None, # [...] long in [0, n_phases-1]
    ) -> torch.Tensor:
        if self.phase_gamma is not None and phase_idx is not None:
            g = F.embedding(phase_idx, self.phase_gamma.to(z.dtype))
            if self.phase_beta is not None:
                b = F.embedding(phase_idx, self.phase_beta.to(z.dtype))
                z = z * (1.0 + g) + b
            else:
                z = z * (1.0 + g)
        return bf16_linear(z, self.b) * self.out_scale

    def forward(
        self,
        x: torch.Tensor,
        *,
        gather_idx: Optional[torch.Tensor] = None, # [N_dst] long into x (or -1 for masked/neutral -> 0)
        phase_idx: Optional[torch.Tensor] = None,  # [N_dst] long in [0, n_phases-1]
    ) -> torch.Tensor:
        z = self.encode_bottleneck(x)
        if gather_idx is not None:
            valid = gather_idx >= 0
            safe = gather_idx.clamp(min=0, max=max(0, z.shape[0] - 1))
            z = F.embedding(safe, z)
            out = self.decode_from_bottleneck(z, phase_idx=phase_idx)
            return torch.where(valid.unsqueeze(-1), out, torch.zeros_like(out))
        return self.decode_from_bottleneck(z, phase_idx=phase_idx)


class ChunkPoolPort(nn.Module):
    """Order-preserving temporal chunk projector (`3` ASR frames -> exact 3-frame concat `3*d_in -> r`;
    `10` VQ tokens / `12` Whisper frames -> 2-half 120ms+120ms temporal concat `2*d_in -> r`)!
    Preserves intra-240ms chronological order (ZERO phonetic/onset blurring!) with ZERO Cross-Attention."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        rank: int = 64,
        *,
        n_phases: int = 1,
        zero_init_b: bool = True,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_phases = int(n_phases)
        if self.n_phases <= 1:
            self.n_groups = 1
        elif self.n_phases <= 4:
            # Exact per-frame concatenation (e.g. R's 3 x 80ms frames -> 3*d_R, D's 2 tokens -> 2*d_D!)
            self.n_groups = self.n_phases
        else:
            # 2-half temporal concatenation (first 120ms + second 120ms -> 2*d_in, e.g. V's 5+5 VQ, W's 6+6 frames!)
            self.n_groups = 2
        self.phase_logits = nn.Parameter(torch.zeros(self.n_phases, dtype=torch.float32)) if self.n_phases > self.n_groups else None
        self.port = LowRankPhasePort(d_in * self.n_groups, d_out, rank=rank, n_phases=1, zero_init_b=zero_init_b, out_scale=out_scale)

    def forward_1to1(self, x: torch.Tensor) -> torch.Tensor:
        return self.port(x)

    def forward_pooled(
        self,
        x_chunks: torch.Tensor,                   # [N_chunks, n_phases, d_in]
        *,
        gather_idx: Optional[torch.Tensor] = None, # [N_dst] long into N_chunks (or -1 -> 0)
    ) -> torch.Tensor:
        N, P, D = x_chunks.shape
        if self.n_groups == 1:
            pooled = x_chunks.squeeze(1)
        elif self.n_groups == P:
            # Exact chronological concatenation of all P sub-steps!
            pooled = x_chunks.reshape(N, P * D)
        else:
            # Split into `n_groups` equal chronological sub-windows with learned intra-window attention weights!
            gsz = P // self.n_groups
            xg = x_chunks[:, : self.n_groups * gsz, :].view(N, self.n_groups, gsz, D)
            if self.phase_logits is not None:
                wg = F.softmax(self.phase_logits[: self.n_groups * gsz].view(self.n_groups, gsz), dim=-1).to(x_chunks.dtype)
                pooled = torch.einsum("gp,ngpd->ngd", wg, xg).reshape(N, self.n_groups * D)
            else:
                pooled = xg.mean(dim=2).reshape(N, self.n_groups * D)
        return self.port(pooled, gather_idx=gather_idx)


class SideTowerLayer(nn.Module):
    """Self-only Causal Transformer layer used identically by BOTH `A` (16L, d1280) and `T` (16L, d1280)."""

    def __init__(
        self,
        *,
        d: int = 1280,
        ffn: int = 3584,
        n_q: int = 8,
        n_kv: int = 2,
        head_dim: int = 128,
        rot_dim: int = 64,
        is_last: bool = False,
        window_size: int = 0,
    ) -> None:
        super().__init__()
        self.d, self.ffn = int(d), int(ffn)
        self.n_q, self.n_kv, self.head_dim = int(n_q), int(n_kv), int(head_dim)
        assert self.n_q % self.n_kv == 0, f"SideTowerLayer: n_kv ({self.n_kv}) must divide n_q ({self.n_q})!"
        self.q_dim = self.n_q * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim
        self.rot_dim = min(int(rot_dim), self.head_dim)
        self.is_last = bool(is_last)
        self.window_size = int(window_size)

        self.in_norm = nn.RMSNorm(self.d)
        self.q_proj = nn.Linear(self.d, self.q_dim, bias=False)
        self.k_proj = nn.Linear(self.d, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(self.d, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, self.d, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)

        self.post_norm = nn.RMSNorm(self.d)
        self.gate_proj = nn.Linear(self.d, self.ffn, bias=False)
        self.up_proj = nn.Linear(self.d, self.ffn, bias=False)
        self.down_proj: Optional[nn.Linear] = None if self.is_last else nn.Linear(self.ffn, self.d, bias=False)

        for lin in (self.q_proj, self.k_proj, self.v_proj, self.gate_proj, self.up_proj):
            nn.init.normal_(lin.weight, 0.0, 1.0 / math.sqrt(float(self.d)))
        nn.init.normal_(self.o_proj.weight, 0.0, 0.02 / math.sqrt(float(self.q_dim)))
        if self.down_proj is not None:
            nn.init.normal_(self.down_proj.weight, 0.0, 0.02 / math.sqrt(float(self.ffn)))

    def pre_attn(self, h: torch.Tensor) -> torch.Tensor:
        return rms_norm_weighted(h, self.in_norm.weight)

    def forward_mixer(
        self,
        n_in: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        *,
        dq: Optional[torch.Tensor] = None,
        dk: Optional[torch.Tensor] = None,
        dv: Optional[torch.Tensor] = None,
        cu_seqlens_cpu: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = n_in.shape
        q = bf16_linear(n_in, self.q_proj)
        k = bf16_linear(n_in, self.k_proj)
        v = bf16_linear(n_in, self.v_proj)
        if dq is not None:
            q = q + dq.to(q.dtype)
            k = k + dk.to(k.dtype)
            v = v + dv.to(v.dtype)
        q = apply_partial_rope_bthd(
            rms_norm_weighted(q.view(B, T, self.n_q, self.head_dim), self.q_norm.weight), cos, sin, self.rot_dim
        )
        k = apply_partial_rope_bthd(
            rms_norm_weighted(k.view(B, T, self.n_kv, self.head_dim), self.k_norm.weight), cos, sin, self.rot_dim
        )
        v = v.view(B, T, self.n_kv, self.head_dim)
        a_out = _causal_self_attn_packed(
            q, k, v, cu_seqlens, max_seqlen, cu_seqlens_cpu=cu_seqlens_cpu, window_size=self.window_size
        )
        return bf16_linear(a_out, self.o_proj), a_out

    def forward_ffn_gu(
        self,
        h: torch.Tensor,
        *,
        dg: Optional[torch.Tensor] = None,
        du: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n2 = rms_norm_weighted(h, self.post_norm.weight)
        g = bf16_linear(n2, self.gate_proj)
        u = bf16_linear(n2, self.up_proj)
        if dg is not None:
            g = g + dg.to(g.dtype)
            u = u + du.to(u.dtype)
        mid = (F.silu(g.float()) * u.float()).to(h.dtype)
        return n2, mid

    def forward_ffn_down(self, mid: torch.Tensor) -> Optional[torch.Tensor]:
        if self.down_proj is None:
            return None
        return bf16_linear(mid, self.down_proj)
