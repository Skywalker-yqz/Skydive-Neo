"""Skydive-Neo distributed initialization, bucketed gradient averaging and AdamW."""
from __future__ import annotations

import datetime
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn


def setup_dist() -> Tuple[int, int, int, torch.device, Optional[Any]]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
        torch.cuda.set_device(local_rank)
        dev = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(
            backend="nccl",
            timeout=datetime.timedelta(minutes=45),
            device_id=dev,
        )
        local_ws = int(os.environ.get("LOCAL_WORLD_SIZE", min(world, max(1, torch.cuda.device_count()))))
        shard_group = None
        if local_ws > 1 and (world % local_ws == 0):
            n_nodes = world // local_ws
            my_node = rank // local_ws
            for ni in range(n_nodes):
                ranks_n = list(range(ni * local_ws, (ni + 1) * local_ws))
                grp = dist.new_group(ranks=ranks_n)
                if ni == my_node:
                    shard_group = grp
        return rank, world, local_rank, dev, shard_group
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev, None


def all_reduce_params_bf16_chunked(
    params: Sequence[nn.Parameter],
    world: int,
    *,
    bucket_elems: int = 128_000_000,  # 256 MB BF16 bucket (saves ~6.2 GB VRAM vs monolithic 3.22B buffer!)
) -> None:
    """Memory-bounded bucketed BF16 gradient AllReduce (`256 MB` scratch peak even for 3B+ models!)."""
    if world <= 1 or not dist.is_initialized():
        return
    req_p = [p for p in params if p.requires_grad]
    if not req_p:
        return
    dev = req_p[0].device
    inv_w = 1.0 / float(world)

    # Group params into buckets <= bucket_elems (or single param if larger than bucket_elems)
    buckets: List[Tuple[List[nn.Parameter], int]] = []
    cur_list: List[nn.Parameter] = []
    cur_n = 0
    for p in req_p:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        n = p.grad.numel()
        if cur_list and (cur_n + n > bucket_elems):
            buckets.append((cur_list, cur_n))
            cur_list = [p]
            cur_n = n
        else:
            cur_list.append(p)
            cur_n += n
    if cur_list:
        buckets.append((cur_list, cur_n))

    max_b = max(sz for _, sz in buckets)
    # Double-buffered async_op=True overlap: hide D2D pack/unpack copies behind multi-node NCCL AllReduce!
    if len(buckets) == 1:
        buf = torch.empty((max_b,), device=dev, dtype=torch.bfloat16)
        b_params, sz = buckets[0]
        view = buf[:sz]
        off = 0
        for p in b_params:
            g = p.grad
            assert g is not None
            n = g.numel()
            view[off : off + n].copy_(g.reshape(-1))
            off += n
        dist.all_reduce(view, op=dist.ReduceOp.SUM)
        view.mul_(inv_w)
        off = 0
        for p in b_params:
            g = p.grad
            assert g is not None
            n = g.numel()
            g.copy_(view[off : off + n].view_as(g))
            off += n
        del buf
        return

    bufs = [torch.empty((max_b,), device=dev, dtype=torch.bfloat16) for _ in range(2)]
    pending = None  # (work, view, b_params)
    for bi, (b_params, sz) in enumerate(buckets):
        view = bufs[bi & 1][:sz]
        off = 0
        for p in b_params:
            g = p.grad
            assert g is not None
            n = g.numel()
            view[off : off + n].copy_(g.reshape(-1))
            off += n
        work = dist.all_reduce(view, op=dist.ReduceOp.SUM, async_op=True)
        if pending is not None:
            p_work, p_view, p_params = pending
            p_work.wait()
            p_view.mul_(inv_w)
            poff = 0
            for pp in p_params:
                pg = pp.grad
                assert pg is not None
                pn = pg.numel()
                pg.copy_(p_view[poff : poff + pn].view_as(pg))
                poff += pn
        pending = (work, view, b_params)
    if pending is not None:
        p_work, p_view, p_params = pending
        p_work.wait()
        p_view.mul_(inv_w)
        poff = 0
        for pp in p_params:
            pg = pp.grad
            assert pg is not None
            pn = pg.numel()
            pg.copy_(p_view[poff : poff + pn].view_as(pg))
            poff += pn
    del bufs


class IntraNodeZeRO1AdamW:
    """Exact Intra-Node 8-GPU ZeRO-1 AdamW with FP32 Master Weights & Coalesced NVLink Broadcast.

    Every GPU in `shard_group` (size `S`, typically 8 GPUs/node) owns `1/S` of the model parameters
    (balanced by `numel`), stores FP32 master weights + FP32 AdamW `(m, v)` ONLY for its owned shard
    (`38.6 GB -> 4.83 GB` for 3.22B!), runs fused AdamW locally, and broadcasts updated parameters
    across `shard_group` in a single coalesced BF16 + FP32 NVLink pass.

    Mathematical parity: bit-exact to full-replicated FP32-master mixed-precision AdamW!
    """

    def __init__(
        self,
        param_groups: Sequence[Dict[str, Any]],
        *,
        shard_group: Optional[Any] = None,
        shard_rank: Optional[int] = None,
        shard_size: Optional[int] = None,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        fused: Optional[bool] = None,
    ) -> None:
        self.shard_group = shard_group
        if shard_rank is not None and shard_size is not None:
            self.shard_rank = int(shard_rank)
            self.shard_size = max(1, int(shard_size))
        elif shard_group is not None and dist.is_initialized():
            self.shard_rank = int(dist.get_rank(group=shard_group))
            self.shard_size = int(dist.get_world_size(group=shard_group))
        else:
            self.shard_rank = 0
            self.shard_size = 1

        # Public `param_groups` metadata list (mirrors torch.optim.Optimizer so LR schedulers work seamlessly!)
        self.param_groups: List[Dict[str, Any]] = []
        self._all_params: List[nn.Parameter] = []
        # Greedy numel-balanced assignment of every parameter to an owner rank in [0..shard_size-1]
        owner_loads = [0] * self.shard_size
        self._owner_params_bf16: List[List[nn.Parameter]] = [[] for _ in range(self.shard_size)]
        self._owner_params_fp32: List[List[nn.Parameter]] = [[] for _ in range(self.shard_size)]
        self._local_pairs: List[Tuple[nn.Parameter, nn.Parameter]] = []  # (model_p, fp32_master_p)

        local_opt_groups: List[Dict[str, Any]] = []
        self._group_idx_to_local_opt_idx: List[Optional[int]] = []

        for g_in in param_groups:
            g_meta = {k: v for k, v in g_in.items() if k != "params"}
            g_meta.setdefault("weight_decay", weight_decay)
            g_params = [p for p in g_in["params"] if p.requires_grad]
            g_meta["params"] = g_params
            self.param_groups.append(g_meta)

            local_masters: List[nn.Parameter] = []
            # Assign largest tensors first within group for near-perfect 1/8 memory balance
            indexed = sorted(enumerate(g_params), key=lambda kv: -kv[1].numel())
            owners = [0] * len(g_params)
            for orig_i, p in indexed:
                o = min(range(self.shard_size), key=lambda r: owner_loads[r])
                owners[orig_i] = o
                owner_loads[o] += p.numel()

            for p, o in zip(g_params, owners):
                self._all_params.append(p)
                if p.dtype == torch.bfloat16:
                    self._owner_params_bf16[o].append(p)
                else:
                    self._owner_params_fp32[o].append(p)
                if o == self.shard_rank:
                    mp = nn.Parameter(p.detach().to(torch.float32).clone())
                    local_masters.append(mp)
                    self._local_pairs.append((p, mp))

            if local_masters:
                self._group_idx_to_local_opt_idx.append(len(local_opt_groups))
                local_opt_groups.append({
                    "params": local_masters,
                    "lr": float(g_meta["lr"]),
                    "weight_decay": float(g_meta["weight_decay"]),
                })
            else:
                self._group_idx_to_local_opt_idx.append(None)

        self.owner_loads = owner_loads
        use_fused = bool(torch.cuda.is_available()) if fused is None else bool(fused)
        opt_kw: Dict[str, Any] = {"betas": betas, "eps": eps}
        if use_fused and torch.cuda.is_available():
            opt_kw["fused"] = True
        self._opt: Optional[torch.optim.AdamW] = (
            torch.optim.AdamW(local_opt_groups, **opt_kw) if local_opt_groups else None
        )

    def _sync_lrs_to_local_opt(self) -> None:
        if self._opt is None:
            return
        for gi, g_meta in enumerate(self.param_groups):
            li = self._group_idx_to_local_opt_idx[gi]
            if li is not None:
                self._opt.param_groups[li]["lr"] = float(g_meta["lr"])

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self._all_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        if self._opt is not None:
            self._opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def compute_global_grad_norm(self) -> float:
        """Exact global L2 grad norm across ALL model params (fused single-sync multi-tensor kernel!)."""
        grads = [p.grad.detach() for p in self._all_params if p.grad is not None]
        if not grads:
            return 0.0
        try:
            norms = torch._foreach_norm(grads, 2.0, dtype=torch.float32)
        except TypeError:
            norms = torch._foreach_norm(grads, 2.0)
        return float(torch.linalg.vector_norm(torch.stack([n.float() for n in norms]), 2.0).item())

    @torch.no_grad()
    def step(self, *, max_grad_norm: float = 1.0) -> float:
        """Clip grads -> step local FP32 master shard -> coalesced intra-node broadcast -> return global grad norm."""
        gn = self.compute_global_grad_norm()
        is_fin = 1 if math.isfinite(gn) else 0
        # CRITICAL: synchronize finiteness across ALL ranks before early-returning, otherwise a rank-local
        # NaN/Inf skips `_broadcast_owned_params()` while peers block forever in NCCL!
        if dist.is_initialized() and dist.get_world_size() > 1:
            dev = self._all_params[0].device
            ft = torch.tensor([is_fin], device=dev, dtype=torch.int32)
            dist.all_reduce(ft, op=dist.ReduceOp.MIN)
            is_fin = int(ft.item())
        if is_fin == 0:
            self.zero_grad(set_to_none=True)
            return float("nan") if math.isfinite(gn) else gn

        clip_coef = min(1.0, float(max_grad_norm) / (gn + 1e-6)) if max_grad_norm > 0.0 else 1.0
        self._sync_lrs_to_local_opt()

        # Copy (and clip) gradients ONLY for this rank's owned FP32 master weights, then immediately free ALL p.grad!
        for p, mp in self._local_pairs:
            if p.grad is None:
                mp.grad = torch.zeros_like(mp)
            else:
                g_fp32 = p.grad.detach().to(torch.float32)
                if clip_coef < 1.0:
                    g_fp32 = g_fp32 * clip_coef
                mp.grad = g_fp32
        for p in self._all_params:
            p.grad = None

        if self._opt is not None:
            self._opt.step()
            self._opt.zero_grad(set_to_none=True)

        # Write updated master weights back into local owned model params
        for p, mp in self._local_pairs:
            p.data.copy_(mp.data.to(p.dtype))

        # Coalesced intra-node broadcast so ALL `shard_size` GPUs hold identical updated weights
        if self.shard_size > 1 and self.shard_group is not None and dist.is_initialized():
            self._broadcast_owned_params()
        return gn

    @torch.no_grad()
    def _broadcast_owned_params(self) -> None:
        assert self.shard_group is not None
        dev = self._all_params[0].device
        global_ranks = dist.get_process_group_ranks(self.shard_group)
        for owner in range(self.shard_size):
            src_global = global_ranks[owner]
            for plist, dt in ((self._owner_params_bf16[owner], torch.bfloat16), (self._owner_params_fp32[owner], torch.float32)):
                if not plist:
                    continue
                tot = sum(p.numel() for p in plist)
                buf = torch.empty((tot,), device=dev, dtype=dt)
                if owner == self.shard_rank:
                    off = 0
                    for p in plist:
                        n = p.numel()
                        buf[off : off + n].copy_(p.data.reshape(-1))
                        off += n
                dist.broadcast(buf, src=src_global, group=self.shard_group)
                if owner != self.shard_rank:
                    off = 0
                    for p in plist:
                        n = p.numel()
                        p.data.copy_(buf[off : off + n].view_as(p.data))
                        off += n
                del buf

    def local_state_bytes(self) -> int:
        """Exact FP32 master + AdamW (m, v) bytes owned by THIS GPU (`~3 * 4B * local_numel`)."""
        return sum(mp.numel() for _, mp in self._local_pairs) * 12
