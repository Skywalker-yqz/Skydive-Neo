"""Packing, low-rank projections, and frozen expert and rotary operations."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_PRIM_DIR = Path(__file__).resolve().parent / "_prim"
if str(_PRIM_DIR) not in sys.path:
    sys.path.insert(0, str(_PRIM_DIR))
from _prim import frozen_matgptq
from _prim.frozen_matgptq import get_skydive_cuda_ext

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


def _meta_to_device(
    meta: Dict[str, Any], dev: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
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


_USE_GROUPED_MM: bool = hasattr(torch, "_grouped_mm")


def set_use_grouped_mm(enabled: bool) -> None:
    global _USE_GROUPED_MM
    _USE_GROUPED_MM = bool(enabled) and hasattr(torch, "_grouped_mm")


def _grouped_matmul_bf16(
    x_sorted: torch.Tensor,  # [M, K] bf16
    w_3d: torch.Tensor,  # [E, N, K] if transpose_w else [E, K, N]
    offs_i32: torch.Tensor,  # [E] int32 cumulative end offsets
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
    @staticmethod
    def forward(
        ctx,
        x_sorted: torch.Tensor,  # [M, H] bf16
        offs_i32: torch.Tensor,  # [E] int32
        w_gu_local: torch.Tensor,  # [E_local, 2*I, H] bf16
        w_dn_local: torch.Tensor,  # [E_local, H, I] bf16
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

        cache_w = bool(
            getattr(frozen_matgptq._RECOMPUTE_TLS, "cache_wq", False) and ctx.needs_input_grad[0]
        )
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

        gu = _grouped_matmul_bf16(xs, w_gu, offs_i32, None, transpose_w=True)
        g, u = gu.split(ctx.inter_dim, dim=-1)
        gf = g.float()
        uf = u.float()
        sig = torch.sigmoid(gf)
        silu_g = gf * sig
        dsilu_dg = sig * (1.0 + gf * (1.0 - sig))

        grad_act = _grouped_matmul_bf16(go, w_dn, offs_i32, None, transpose_w=False)
        grad_g = ((grad_act * u).float() * dsilu_dg).to(xs.dtype)
        grad_u = grad_act * F.silu(g)
        grad_gu = torch.cat([grad_g, grad_u], dim=-1).contiguous()

        grad_x = _grouped_matmul_bf16(grad_gu, w_gu, offs_i32, None, transpose_w=False)
        if not cached:
            del w_gu, w_dn
        return grad_x, None, None, None, None, None, None, None


_USE_FUSED_PRIM_OPS: bool = False


def set_use_fused_prim_ops(enabled: bool) -> None:
    global _USE_FUSED_PRIM_OPS
    _USE_FUSED_PRIM_OPS = bool(enabled)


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


def compute_partial_rope(
    positions: torch.Tensor,
    rot_dim: int = 64,
    theta: float = 10000000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = positions.device
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rot_dim, 2, device=dev, dtype=torch.float32) / float(rot_dim))
    )
    if positions.ndim == 1:
        freqs = torch.outer(positions.float(), inv_freq)
        cos = freqs.cos().unsqueeze(0).unsqueeze(2)
        sin = freqs.sin().unsqueeze(0).unsqueeze(2)
    else:
        freqs = positions.float().unsqueeze(-1) * inv_freq.view(1, 1, -1)
        cos = freqs.cos().unsqueeze(2)
        sin = freqs.sin().unsqueeze(2)
    return cos, sin


def apply_partial_rope_bthd(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_dim: int = 64
) -> torch.Tensor:
    if (
        _USE_FUSED_PRIM_OPS
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 4
        and cos.dtype == torch.float32
        and sin.dtype == torch.float32
    ):
        return _FusedPartialRopeBF16Fn.apply(x, cos, sin, rot_dim)
    x_rot = x[..., :rot_dim].float()
    x_pass = x[..., rot_dim:]
    half = rot_dim // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    y = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
    return torch.cat([y, x_pass], dim=-1)


def rms_norm_weighted(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def bf16_linear(x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
    return F.linear(x, layer.weight.to(x.dtype), None if layer.bias is None else layer.bias.to(x.dtype))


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
            nn.init.normal_(
                self.b.weight, 0.0, 0.20 / max(1e-6, math.sqrt(float(self.rank)) * self.out_scale)
            )
        if self.n_phases > 1:
            self.phase_gamma = nn.Parameter(torch.zeros(self.n_phases, self.rank, dtype=torch.float32))
            self.phase_beta: Optional[nn.Parameter] = (
                None
                if self.disable_phase_beta
                else nn.Parameter(torch.zeros(self.n_phases, self.rank, dtype=torch.float32))
            )
        else:
            self.phase_gamma = None
            self.phase_beta = None

    def encode_bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        return bf16_linear(x, self.a)

    def decode_from_bottleneck(
        self,
        z: torch.Tensor,  # [..., rank]
        *,
        phase_idx: Optional[torch.Tensor] = None,  # [...] long in [0, n_phases-1]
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
        gather_idx: Optional[torch.Tensor] = None,  # [N_dst] long into x (or -1 for masked/neutral -> 0)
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


def estimate_au_chunks(wav_samples: int) -> int:
    """Exact pre-AuT chunk count `C_i = (f_real + 2) // 3` where `f_real = max(1, (wav_samples // 160) // 8)` under `pad_to_200_mel=True`."""
    n_mel = int(wav_samples) // 160
    f_real = max(1, n_mel // 8)
    return (f_real + 2) // 3
