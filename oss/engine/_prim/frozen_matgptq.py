#!/usr/bin/env python3
"""Frozen MatNested-G8 projections, fused linear operations and NVLink prefetch."""

from __future__ import annotations

import hashlib
import math
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load as load_cpp_ext

_SKYDIVE_EXT = None
_G8_RAW_CACHE: Optional[Dict[str, np.ndarray]] = None
_G8_DEV_CACHE: Dict[torch.device, Dict[str, torch.Tensor]] = {}
_RECOMPUTE_TLS = threading.local()


@contextmanager
def recompute_cache_wq_ctx(enabled: bool = True):
    """
    Thread-local guard enabled ONLY during a single checkpointed layer's recompute forward
    (right before that layer's backward runs ~1-2ms later). Saves the layer's dequantized
    / quantized BF16 `w_q` in autograd ctx for immediate backward reuse (~0.85 GB for 1 layer),
    cutting 26.9B L dequants & 3.03B S quants from 3x -> 2x per step with bit-exact parity!
    """
    prev = bool(getattr(_RECOMPUTE_TLS, "cache_wq", False))
    _RECOMPUTE_TLS.cache_wq = bool(enabled)
    try:
        yield
    finally:
        _RECOMPUTE_TLS.cache_wq = prev


# ============================================================================
# 1. Exact Hierarchical MatNested-G8 Codebook (identical to matgptq_codebooks.py)
# ============================================================================
def _phi(x: float) -> float:
    return 0.0 if not math.isfinite(x) else math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _Phi(x: float) -> float:
    if x == float("inf"):
        return 1.0
    if x == float("-inf"):
        return 0.0
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _inv_Phi(p: float) -> float:
    if p <= 0.0:
        return float("-inf")
    if p >= 1.0:
        return float("inf")
    lo, hi = -12.0, 12.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _Phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _lloyd_max_interval(
    lo: float, hi: float, n_levels: int, n_iter: int = 80
) -> Tuple[np.ndarray, np.ndarray]:
    p_lo, p_hi = _Phi(lo), _Phi(hi)
    edges = [_inv_Phi(p_lo + (i / n_levels) * (p_hi - p_lo)) for i in range(n_levels + 1)]
    edges[0], edges[-1] = lo, hi
    centroids = [0.0] * n_levels
    for _ in range(n_iter):
        for i in range(n_levels):
            a, b = edges[i], edges[i + 1]
            pa, pb = _Phi(a), _Phi(b)
            centroids[i] = (_phi(a) - _phi(b)) / max(pb - pa, 1e-15)
        for i in range(1, n_levels):
            edges[i] = 0.5 * (centroids[i - 1] + centroids[i])
    return np.asarray(centroids, dtype=np.float64), np.asarray(edges, dtype=np.float64)


def build_mat_nested_g8_tables() -> Dict[str, np.ndarray]:
    global _G8_RAW_CACHE
    if _G8_RAW_CACHE is not None:
        return _G8_RAW_CACHE
    c2_pos, e2_pos = _lloyd_max_interval(0.0, float("inf"), 2)
    t1 = float(e2_pos[1])
    c3_lo, e3_lo = _lloyd_max_interval(0.0, t1, 2)
    c3_hi, e3_hi = _lloyd_max_interval(t1, float("inf"), 2)
    c3_pos = np.concatenate([c3_lo, c3_hi])
    e3_pos = np.array([0.0, float(e3_lo[1]), t1, float(e3_hi[1]), float("inf")], dtype=np.float64)

    c4_parts, e4_list = [], [0.0]
    for i in range(4):
        ci, ei = _lloyd_max_interval(float(e3_pos[i]), float(e3_pos[i + 1]), 2)
        c4_parts.append(ci)
        e4_list.extend([float(ei[1]), float(e3_pos[i + 1])])
    c4_pos = np.concatenate(c4_parts)
    e4_pos = np.asarray(e4_list, dtype=np.float64)

    c8_parts, e8_list = [], [0.0]
    for i in range(8):
        ci, ei = _lloyd_max_interval(float(e4_pos[i]), float(e4_pos[i + 1]), 16)
        c8_parts.append(ci)
        e8_list.extend([float(v) for v in ei[1:]])
    c8_pos = np.concatenate(c8_parts)
    e8_pos = np.asarray(e8_list, dtype=np.float64)

    L2 = np.concatenate([-c2_pos[::-1], c2_pos]).astype(np.float32)
    L3 = np.concatenate([-c3_pos[::-1], c3_pos]).astype(np.float32)
    L4 = np.concatenate([-c4_pos[::-1], c4_pos]).astype(np.float32)
    L8 = np.concatenate([-c8_pos[::-1], c8_pos]).astype(np.float32)
    T8_pos = e8_pos[1:-1]
    T8 = np.concatenate([-T8_pos[::-1], [0.0], T8_pos]).astype(np.float32)
    _G8_RAW_CACHE = {"L2": L2, "L3": L3, "L4": L4, "L8": L8, "T8": T8}
    return _G8_RAW_CACHE


def get_g8_tables(device: torch.device) -> Dict[str, torch.Tensor]:
    if device not in _G8_DEV_CACHE:
        raw = build_mat_nested_g8_tables()
        _G8_DEV_CACHE[device] = {k: torch.from_numpy(v).to(device).contiguous() for k, v in raw.items()}
    return _G8_DEV_CACHE[device]


def make_su_sign(seed_str: str, K: int, device: torch.device) -> torch.Tensor:
    h = int.from_bytes(hashlib.sha256(seed_str.encode("utf-8")).digest()[:8], "little")
    gen = torch.Generator(device="cpu").manual_seed(h & 0x7FFFFFFF)
    s = (torch.randint(0, 2, (K,), generator=gen, dtype=torch.int8) * 2 - 1).to(device)
    return s.contiguous()


def sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def get_skydive_cuda_ext(build_dir: Optional[str] = None):
    global _SKYDIVE_EXT
    if _SKYDIVE_EXT is not None:
        return _SKYDIVE_EXT
    src = Path(__file__).resolve().parent / "skydive_cuda_ops.cu"
    from skydive_paths import CACHE

    env_bdir = os.environ.get("SKYDIVE_CUDA_BUILD_DIR", "").strip()
    rank = os.environ.get("LOCAL_RANK", os.environ.get("RANK", str(os.getpid())))
    if build_dir:
        bdir = Path(build_dir)
    elif os.environ.get("SKYDIVE_CUDA_SHARED_DIR", "").strip():
        # PyTorch's extension FileBaton serializes the one-time build in this
        # node-local directory. Remaining local ranks reuse the same binary.
        bdir = Path(os.environ["SKYDIVE_CUDA_SHARED_DIR"])
    elif env_bdir:
        bdir = Path(f"{env_bdir}_r{rank}")
    else:
        bdir = CACHE / f"primitives_r{rank}"
    bdir.mkdir(parents=True, exist_ok=True)
    _SKYDIVE_EXT = load_cpp_ext(
        name="skydive_cuda_ops",
        sources=[str(src)],
        build_directory=str(bdir),
        extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++20"],
        verbose=False,
    )
    return _SKYDIVE_EXT


# ============================================================================
# 2. Frozen Canonical MatNested-G8 Linear Layer (L Backbone, 100% Immutable)
# ============================================================================
class FusedFrozenMatGPTQLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,  # [..., K] bf16
        c8_local: torch.Tensor,  # [M_local, K] uint8 (full or intra-node sharded!)
        scale_fp16: torch.Tensor,  # [M, K//128] fp16 (frozen buffer)
        su_bf16: torch.Tensor,  # [K] bf16 (frozen buffer)
        eff_bits: int,
        out_features: int,
        shard_group: Any,
        prefetched_c8: Optional[Tuple[torch.Tensor, Any]] = None,
    ) -> torch.Tensor:
        ext = get_skydive_cuda_ext()
        tdev = get_g8_tables(c8_local.device)
        x_in = inp.contiguous()
        x_rot = ext.rht128_fused_bf16(x_in, su_bf16, True)
        if shard_group is not None:
            if prefetched_c8 is not None:
                c8_full, work = prefetched_c8
                if work is not None:
                    work.wait()
            else:
                c8_full = torch.empty(
                    (out_features, c8_local.shape[1]), device=c8_local.device, dtype=torch.uint8
                )
                dist.all_gather_into_tensor(c8_full, c8_local, group=shard_group)
            w_q = ext.dequant_c8_g128_to_bf16(c8_full, scale_fp16, tdev[f"L{eff_bits}"], eff_bits)
            del c8_full
        else:
            w_q = ext.dequant_c8_g128_to_bf16(c8_local, scale_fp16, tdev[f"L{eff_bits}"], eff_bits)
        y = F.linear(x_rot, w_q)
        cache_wq = bool(getattr(_RECOMPUTE_TLS, "cache_wq", False) and ctx.needs_input_grad[0])
        if cache_wq:
            ctx.save_for_backward(c8_local, scale_fp16, su_bf16, w_q)
        else:
            del w_q
            ctx.save_for_backward(c8_local, scale_fp16, su_bf16)
        ctx.eff_bits = eff_bits
        ctx.out_features = out_features
        ctx.shard_group = shard_group
        ctx.needs_grad_inp = ctx.needs_input_grad[0]
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        if not ctx.needs_grad_inp:
            return None, None, None, None, None, None, None, None
        saved = ctx.saved_tensors
        c8_local, scale_fp16, su_bf16 = saved[0], saved[1], saved[2]
        ext = get_skydive_cuda_ext()
        if len(saved) == 4:
            w_q = saved[3]
            cached = True
        else:
            cached = False
            tdev = get_g8_tables(c8_local.device)
            if ctx.shard_group is not None:
                c8_full = torch.empty(
                    (ctx.out_features, c8_local.shape[1]), device=c8_local.device, dtype=torch.uint8
                )
                dist.all_gather_into_tensor(c8_full, c8_local, group=ctx.shard_group)
                w_q = ext.dequant_c8_g128_to_bf16(
                    c8_full, scale_fp16, tdev[f"L{ctx.eff_bits}"], ctx.eff_bits
                )
                del c8_full
            else:
                w_q = ext.dequant_c8_g128_to_bf16(
                    c8_local, scale_fp16, tdev[f"L{ctx.eff_bits}"], ctx.eff_bits
                )
        grad_x_rot = torch.matmul(grad_y.contiguous(), w_q)
        if not cached:
            del w_q
        grad_inp = ext.rht128_fused_bf16(grad_x_rot.contiguous(), su_bf16, False)
        return grad_inp, None, None, None, None, None, None, None


class _FusedRHT128Fn(torch.autograd.Function):
    """Differentiable shared 128-pt RHT so multiple projections sharing `(x, su)` run RHT ONCE!"""

    @staticmethod
    def forward(ctx, inp: torch.Tensor, su_bf16: torch.Tensor) -> torch.Tensor:
        ext = get_skydive_cuda_ext()
        ctx.save_for_backward(su_bf16)
        return ext.rht128_fused_bf16(inp.contiguous(), su_bf16, True)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (su_bf16,) = ctx.saved_tensors
        ext = get_skydive_cuda_ext()
        return ext.rht128_fused_bf16(grad_out.contiguous(), su_bf16, False), None


class _FusedFrozenGroupPreRotFn(torch.autograd.Function):
    """
    Fused multi-projection frozen MatNested-G8 linear on ALREADY-ROTATED `x_rot`:
      - 1 single (optionally async-prefetched) NVLink `all_gather_into_tensor`
      - 1 single `dequant_c8_g128_to_bf16`
      - 1 single large cuBLAS GEMM (`F.linear`)
      - Zero extra VRAM: member `FrozenMatGPTQLinear.c8` buffers are slice views into `packed_c8_local`!
    """

    @staticmethod
    def forward(
        ctx,
        x_rot: torch.Tensor,  # [..., K] bf16 (already RHT-rotated!)
        packed_c8_local: torch.Tensor,  # [m_tot_local, K] uint8
        packed_scale_fp16: torch.Tensor,  # [ws * m_tot_local, K//128] fp16
        eff_bits: int,
        local_splits: Tuple[int, ...],
        ws: int,
        shard_group: Any,
        prefetched_c8: Optional[Tuple[torch.Tensor, Any]] = None,
    ):
        ext = get_skydive_cuda_ext()
        tdev = get_g8_tables(packed_c8_local.device)
        m_tot_local = int(packed_c8_local.shape[0])
        K = int(packed_c8_local.shape[1])
        if shard_group is not None and ws > 1:
            if prefetched_c8 is not None:
                c8_full, work = prefetched_c8
                if work is not None:
                    work.wait()
            else:
                c8_full = torch.empty(
                    (ws * m_tot_local, K), device=packed_c8_local.device, dtype=torch.uint8
                )
                dist.all_gather_into_tensor(c8_full, packed_c8_local, group=shard_group)
            w_q = ext.dequant_c8_g128_to_bf16(c8_full, packed_scale_fp16, tdev[f"L{eff_bits}"], eff_bits)
            del c8_full
        else:
            w_q = ext.dequant_c8_g128_to_bf16(
                packed_c8_local, packed_scale_fp16, tdev[f"L{eff_bits}"], eff_bits
            )

        y_packed = F.linear(x_rot, w_q)
        cache_wq = bool(getattr(_RECOMPUTE_TLS, "cache_wq", False) and ctx.needs_input_grad[0])
        if cache_wq:
            ctx.save_for_backward(packed_c8_local, packed_scale_fp16, w_q)
        else:
            del w_q
            ctx.save_for_backward(packed_c8_local, packed_scale_fp16)
        ctx.eff_bits = eff_bits
        ctx.local_splits = local_splits
        ctx.ws = ws
        ctx.shard_group = shard_group
        ctx.needs_grad_inp = ctx.needs_input_grad[0]

        lead = x_rot.shape[:-1]
        if ws > 1:
            # y_packed layout: [..., ws, m_tot_local] where each rank block holds [m_0, m_1, ...]
            yv = y_packed.view(*lead, ws, m_tot_local)
            outs = []
            off = 0
            for ml in local_splits:
                outs.append(yv[..., off : off + ml].contiguous().view(*lead, ws * ml))
                off += ml
            return tuple(outs)
        else:
            return tuple(t.contiguous() for t in y_packed.split(local_splits, dim=-1))

    @staticmethod
    def backward(ctx, *grad_ys: torch.Tensor):
        if not ctx.needs_grad_inp:
            return (None,) * 8
        saved = ctx.saved_tensors
        packed_c8_local, packed_scale_fp16 = saved[0], saved[1]
        ws = ctx.ws
        local_splits = ctx.local_splits
        m_tot_local = int(packed_c8_local.shape[0])
        K = int(packed_c8_local.shape[1])
        lead = grad_ys[0].shape[:-1]

        if ws > 1:
            parts = [g.contiguous().view(*lead, ws, ml) for g, ml in zip(grad_ys, local_splits)]
            grad_y_packed = torch.cat(parts, dim=-1).view(*lead, ws * m_tot_local)
        else:
            grad_y_packed = torch.cat([g.contiguous() for g in grad_ys], dim=-1)

        if len(saved) == 3:
            w_q = saved[2]
            cached = True
        else:
            cached = False
            ext = get_skydive_cuda_ext()
            tdev = get_g8_tables(packed_c8_local.device)
            if ctx.shard_group is not None and ws > 1:
                c8_full = torch.empty(
                    (ws * m_tot_local, K), device=packed_c8_local.device, dtype=torch.uint8
                )
                dist.all_gather_into_tensor(c8_full, packed_c8_local, group=ctx.shard_group)
                w_q = ext.dequant_c8_g128_to_bf16(
                    c8_full, packed_scale_fp16, tdev[f"L{ctx.eff_bits}"], ctx.eff_bits
                )
                del c8_full
            else:
                w_q = ext.dequant_c8_g128_to_bf16(
                    packed_c8_local, packed_scale_fp16, tdev[f"L{ctx.eff_bits}"], ctx.eff_bits
                )

        grad_x_rot = torch.matmul(grad_y_packed, w_q)
        if not cached:
            del w_q
        return grad_x_rot, None, None, None, None, None, None, None


class FrozenMatGPTQFusedGroup:
    """
    Zero-extra-VRAM fused wrapper over 2+ `FrozenMatGPTQLinear` modules sharing `(su_bf16, shard_group, min_bits)`:
      - Packs their local `c8` shards into ONE contiguous buffer and rebinds each member's `.c8` as a
        slice view so `frozen_L_hash()` & checkpoint/state inspection stay 100% bit-exact!
      - Supports optional `unshard_small=True` (e.g. tiny 245 KB `gdn_a/b` projections!) to gather ONCE
        at init and completely eliminate 192+ tiny blocking NCCL all-gathers per microstep!
      - Supports async NVLink `prefetch()` so `all_gather` runs concurrently with surrounding compute!
    """

    def __init__(self, members: Iterable["FrozenMatGPTQLinear"], *, unshard_small: bool = False):
        mems = list(members)
        assert len(mems) >= 2
        self.members = mems
        self.in_features = mems[0].in_features
        self.min_bits = max(m.min_bits for m in mems)
        self.su_bf16 = mems[0].su_bf16
        self.shard_group = mems[0].shard_group
        self.dev = mems[0].c8.device
        for m in mems[1:]:
            assert m.in_features == self.in_features
            assert m.shard_group is self.shard_group
            assert m.min_bits == mems[0].min_bits

        if self.shard_group is not None:
            ws = dist.get_world_size(self.shard_group)
        else:
            ws = 1

        if unshard_small and self.shard_group is not None and ws > 1:
            # Tiny projections (e.g. gdn_a + gdn_b = 480KB/layer): gather ONCE at init -> 0 runtime NCCL!
            c8_parts = []
            sc_parts = []
            splits = []
            for m in mems:
                c8_f = torch.empty((m.out_features, self.in_features), device=self.dev, dtype=torch.uint8)
                dist.all_gather_into_tensor(c8_f, m.c8, group=self.shard_group)
                c8_parts.append(c8_f)
                sc_parts.append(m.scale_fp16)
                splits.append(m.out_features)
            self.packed_c8_local = torch.cat(c8_parts, dim=0).contiguous()
            self.packed_scale_fp16 = torch.cat(sc_parts, dim=0).contiguous()
            self.local_splits = tuple(splits)
            self.ws = 1
            self.eff_shard_group = None
        else:
            self.ws = ws
            self.eff_shard_group = self.shard_group
            self.local_splits = tuple(int(m.c8.shape[0]) for m in mems)
            self.packed_c8_local = torch.cat([m.c8 for m in mems], dim=0).contiguous()
            # Rebind each member's .c8 to zero-copy slice view -> 0 extra VRAM, bit-exact frozen_L_hash!
            off = 0
            for m, ml in zip(mems, self.local_splits):
                m.c8 = self.packed_c8_local[off : off + ml]
                off += ml
            if ws > 1:
                # Reorder scale_fp16 into rank-interleaved layout matching all_gather(packed_c8_local)
                sc_blocks = []
                for r in range(ws):
                    for m, ml in zip(mems, self.local_splits):
                        sc_blocks.append(m.scale_fp16[r * ml : (r + 1) * ml])
                self.packed_scale_fp16 = torch.cat(sc_blocks, dim=0).contiguous()
            else:
                self.packed_scale_fp16 = torch.cat([m.scale_fp16 for m in mems], dim=0).contiguous()
        self.total_out_features = sum(m.out_features for m in mems)

    def prefetch(self) -> Optional[Tuple[torch.Tensor, Any]]:
        if self.eff_shard_group is None or self.ws <= 1:
            return None
        buf = torch.empty((self.total_out_features, self.in_features), device=self.dev, dtype=torch.uint8)
        work = dist.all_gather_into_tensor(
            buf, self.packed_c8_local, group=self.eff_shard_group, async_op=True
        )
        return (buf, work)

    def rotate_input(self, x: torch.Tensor) -> torch.Tensor:
        return _FusedRHT128Fn.apply(x, self.su_bf16)

    def forward_prerot(
        self,
        x_rot: torch.Tensor,
        bits: int,
        prefetched_c8: Optional[Tuple[torch.Tensor, Any]] = None,
    ) -> Tuple[torch.Tensor, ...]:
        eff_b = max(int(bits), self.min_bits)
        return _FusedFrozenGroupPreRotFn.apply(
            x_rot,
            self.packed_c8_local,
            self.packed_scale_fp16,
            eff_b,
            self.local_splits,
            self.ws,
            self.eff_shard_group,
            prefetched_c8,
        )

    def __call__(
        self,
        x: torch.Tensor,
        bits: int,
        prefetched_c8: Optional[Tuple[torch.Tensor, Any]] = None,
    ) -> Tuple[torch.Tensor, ...]:
        x_rot = self.rotate_input(x)
        return self.forward_prerot(x_rot, bits, prefetched_c8=prefetched_c8)


class CoalescedZero1Broadcaster:
    """
    Replaces 5,691 individual `dist.broadcast` calls with owner-interleaved flat coalesced NVLink
    broadcasts + fused `_foreach_copy_` packing/unpacking (~15-25x faster, bounded scratch VRAM!).
    """

    def __init__(
        self,
        param_owner: Iterable[Tuple[nn.Parameter, int]],
        sub_base: int,
        local_group: Any,
        max_chunk_bytes: int = 128 * 1024 * 1024,
    ):
        self.sub_base = int(sub_base)
        self.local_group = local_group
        by_key: Dict[Tuple[int, torch.dtype], List[nn.Parameter]] = {}
        for p, own in param_owner:
            by_key.setdefault((int(own), p.dtype), []).append(p)

        per_owner: Dict[int, List[Tuple[int, torch.dtype, int, List[Tuple[nn.Parameter, int, int]]]]] = {}
        for (own, dtype), plist in sorted(by_key.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
            elem_bytes = plist[0].element_size()
            max_elems = max(1, max_chunk_bytes // elem_bytes)
            cur_items: List[Tuple[nn.Parameter, int, int]] = []
            cur_off = 0
            for p in plist:
                n = int(p.numel())
                if cur_items and cur_off + n > max_elems:
                    per_owner.setdefault(own, []).append((own, dtype, cur_off, cur_items))
                    cur_items = []
                    cur_off = 0
                cur_items.append((p, cur_off, n))
                cur_off += n
            if cur_items:
                per_owner.setdefault(own, []).append((own, dtype, cur_off, cur_items))

        # Interleave chunks round-robin across owners so every 8-chunk wave saturates full NVLink ring!
        self.chunks: List[Tuple[int, torch.dtype, int, List[Tuple[nn.Parameter, int, int]]]] = []
        owners = sorted(per_owner.keys())
        max_len = max((len(per_owner[o]) for o in owners), default=0)
        for ci in range(max_len):
            for o in owners:
                if ci < len(per_owner[o]):
                    self.chunks.append(per_owner[o][ci])

    @torch.no_grad()
    def broadcast(self, my_sub_rank: int) -> None:
        if self.local_group is None or not self.chunks:
            return
        idx = 0
        n_ch = len(self.chunks)
        while idx < n_ch:
            wave = self.chunks[idx : idx + 8]
            idx += 8
            bufs = []
            works = []
            for own, dtype, tot_n, items in wave:
                dev = items[0][0].device
                buf = torch.empty(tot_n, device=dev, dtype=dtype)
                if own == my_sub_rank:
                    dsts = [buf[off : off + n] for _, off, n in items]
                    srcs = [p.data.reshape(-1) for p, _, _ in items]
                    torch._foreach_copy_(dsts, srcs)
                w = dist.broadcast(buf, src=self.sub_base + own, group=self.local_group, async_op=True)
                bufs.append((own, buf, items))
                works.append(w)
            for (own, buf, items), w in zip(bufs, works):
                w.wait()
                if own != my_sub_rank:
                    dsts = [p.data.reshape(-1) for p, _, _ in items]
                    srcs = [buf[off : off + n] for _, off, n in items]
                    torch._foreach_copy_(dsts, srcs)
            bufs.clear()
            works.clear()


class FrozenMatGPTQLinear(nn.Module):
    """
    Immutable single-source MatNested-G8 linear projection for the frozen L backbone.
    Stores ONLY `(uint8 c8, fp16 scale_fp16, bf16 su_bf16)`.
    Optionally shards `c8` across an intra-node NVLink `shard_group` (25 GB -> 3.1 GB/GPU!).
    Zero trainable parameters; differentiable with respect to input `x` when `x.requires_grad`!
    """

    def __init__(
        self,
        c8: torch.Tensor,
        scale_fp16: torch.Tensor,
        su_i8: torch.Tensor,
        min_bits: int = 2,
        group_size: int = 128,
        shard_group: Any = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        assert c8.dtype == torch.uint8 and c8.ndim == 2
        assert scale_fp16.dtype == torch.float16 and scale_fp16.ndim == 2
        assert su_i8.ndim == 1 and su_i8.shape[0] == c8.shape[1]
        self.out_features, self.in_features = int(c8.shape[0]), int(c8.shape[1])
        self.min_bits = int(min_bits)
        self.group_size = int(group_size)
        self.active_profile = 8
        self.shard_group = shard_group
        tgt_dev = device if device is not None else c8.device
        if shard_group is not None:
            ws = dist.get_world_size(shard_group)
            rk = dist.get_rank(shard_group)
            assert self.out_features % ws == 0, (
                f"out_features={self.out_features} not divisible by shard ws={ws}"
            )
            chunk = self.out_features // ws
            # Slice FIRST (often on CPU!) and clone() to sever any large parent safetensors storage!
            c8_store = c8[rk * chunk : (rk + 1) * chunk].contiguous().clone().to(tgt_dev)
        else:
            c8_store = c8.contiguous().clone().to(tgt_dev)
        self.register_buffer("c8", c8_store)
        self.register_buffer("scale_fp16", scale_fp16.contiguous().clone().to(tgt_dev))
        self.register_buffer("su_bf16", su_i8.to(device=tgt_dev, dtype=torch.bfloat16).contiguous().clone())
        # Optional negative-control perturbation flag (used ONLY in S0 isolation tests!)
        self.neg_rht_flip_sign: bool = False
        self.neg_scale_perturb: float = 0.0

    @property
    def effective_bits(self) -> int:
        return max(int(self.active_profile), self.min_bits)

    def prefetch(self) -> Optional[Tuple[torch.Tensor, Any]]:
        if self.shard_group is None:
            return None
        buf = torch.empty((self.out_features, self.in_features), device=self.c8.device, dtype=torch.uint8)
        work = dist.all_gather_into_tensor(buf, self.c8, group=self.shard_group, async_op=True)
        return (buf, work)

    def forward(
        self,
        x: torch.Tensor,
        profile_override: Optional[int] = None,
        prefetched_c8: Optional[Tuple[torch.Tensor, Any]] = None,
    ) -> torch.Tensor:
        p = self.active_profile if profile_override is None else int(profile_override)
        eff_b = max(p, self.min_bits)
        su = (-self.su_bf16) if self.neg_rht_flip_sign else self.su_bf16
        sc = (
            (self.scale_fp16 * (1.0 + self.neg_scale_perturb)).to(torch.float16)
            if self.neg_scale_perturb != 0.0
            else self.scale_fp16
        )
        return FusedFrozenMatGPTQLinearFn.apply(
            x, self.c8, sc, su, eff_b, self.out_features, self.shard_group, prefetched_c8
        )

    def metadata_hash(self) -> str:
        h = hashlib.sha256()
        h.update(
            f"{self.out_features}x{self.in_features}|min={self.min_bits}|gs={self.group_size}".encode()
        )
        h.update(self.c8.detach().cpu().numpy().tobytes())
        h.update(self.scale_fp16.detach().cpu().numpy().tobytes())
        h.update(self.su_bf16.detach().cpu().float().sign().to(torch.int8).numpy().tobytes())
        return h.hexdigest()
