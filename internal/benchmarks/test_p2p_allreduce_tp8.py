#!/usr/bin/env python3
"""8-GPU NVSwitch One-Shot P2P AllReduce + Fused Res+RMSNorm+RHT128 + Global Argmax Verification & Microbenchmark."""
from __future__ import annotations
import argparse
import os, sys, time
from pathlib import Path
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from fast_tp_27b_kernels import NVSwitchP2PGroup, get_tp_fast_ext


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    dist.init_process_group(backend="nccl")
    r = dist.get_rank()
    ws = dist.get_world_size()
    dev = torch.device(f"cuda:{r}")
    torch.cuda.set_device(dev)

    ext = get_tp_fast_ext()
    assert ext is not None
    p2p = NVSwitchP2PGroup(tp_rank=r, tp_size=ws, tp_group=dist.group.WORLD, device=dev, ext=ext)
    if r == 0:
        print(f"[P2P-Test] world_size={ws} p2p.enabled={p2p.enabled}", flush=True)
    assert p2p.enabled, "NVSwitch P2P failed to enable!"

    g = torch.Generator(device=dev)
    g.manual_seed(1000 + r)
    M = 8
    x = torch.randn((1, M, 5120), device=dev, dtype=torch.bfloat16, generator=g) * 0.25
    g0 = torch.Generator(device=dev)
    g0.manual_seed(42)
    res = torch.randn((1, M, 5120), device=dev, dtype=torch.bfloat16, generator=g0)
    nw = torch.randn((5120,), device=dev, dtype=torch.bfloat16, generator=g0) * 0.1
    su = torch.where(torch.rand((5120,), device=dev, generator=g0) > 0.5, 1.0, -1.0).to(torch.bfloat16)

    # 1. Exactness check: Pure AllReduce
    y_p2p = p2p.allreduce_bf16(x)
    y_ref = x.clone()
    dist.all_reduce(y_ref, group=dist.group.WORLD)
    err_ar = (y_p2p.float() - y_ref.float()).abs().max().item()

    # 2. Exactness check: Fused AllReduce + Residual + GemmaRMSNorm + RHT128
    h_p2p, rot_p2p = p2p.allreduce_res_rmsnorm_rht128(x, res, nw, su, 1e-6)
    h_ref = res + y_ref
    rot_ref = ext.gemma_rmsnorm_rht128_bf16(h_ref, nw, su, 1e-6)
    err_h = (h_p2p.float() - h_ref.float()).abs().max().item()
    err_rot = (rot_p2p.float() - rot_ref.float()).abs().max().item()

    # 3. Exactness check: Global Argmax
    loc_v = torch.randn((M,), device=dev, dtype=torch.float32, generator=g)
    loc_i = torch.randint(0, 31040, (M,), device=dev, dtype=torch.int64, generator=g)
    got_i = p2p.argmax_global(loc_v, loc_i, r * 31040)
    all_v = [torch.empty_like(loc_v) for _ in range(ws)]
    all_i = [torch.empty_like(loc_i) for _ in range(ws)]
    dist.all_gather(all_v, loc_v)
    dist.all_gather(all_i, loc_i + r * 31040)
    best_r = torch.stack(all_v, dim=0).argmax(dim=0)
    exp_i = torch.stack(all_i, dim=0)[best_r, torch.arange(M, device=dev)]
    arg_ok = bool((got_i == exp_i).all().item())

    if r == 0:
        print(f"[P2P-Test] Parity: err_ar={err_ar:.5f}, err_h={err_h:.5f}, err_rot={err_rot:.5f}, argmax_exact={arg_ok}", flush=True)
    assert err_ar < 0.05 and err_rot < 0.08 and arg_ok

    # 3b. Stress mixed M=1,2,4,5,8 across MODE 0, 1, 2 and argmax!
    for m_test in (1, 2, 1, 4, 5, 1, 8, 1):
        xm = x[:, :m_test, :].contiguous()
        rm = res[:, :m_test, :].contiguous()
        _ = p2p.allreduce_bf16(xm)
        _ = p2p.allreduce_res_rmsnorm_rht128(xm, rm, nw, su, 1e-6)
        _ = p2p.allreduce_res_rmsnorm(xm, rm, nw, None, 1e-6)
        _ = p2p.argmax_global(loc_v[:min(m_test, M)], loc_i[:min(m_test, M)], r * 31040)
    torch.cuda.synchronize(dev)
    dist.barrier()
    if r == 0:
        print("[P2P-Test] Mixed M=1..8 MODE 0/1/2 + argmax stress OK!", flush=True)

    # 4. CUDA-Graph Latency Benchmark (128x fused calls = 1 full 64-layer 27B forward!)
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        for _ in range(5):
            h_t, r_t = p2p.allreduce_res_rmsnorm_rht128(x, res, nw, su, 1e-6)
    torch.cuda.synchronize(dev)
    dist.barrier()

    g_p2p = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_p2p, stream=s):
        h_cur = res
        for _ in range(128):
            h_cur, _ = p2p.allreduce_res_rmsnorm_rht128(x, h_cur, nw, su, 1e-6)
    torch.cuda.synchronize(dev)
    dist.barrier()

    g_nccl = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_nccl, stream=s):
        h_cur2 = res
        for _ in range(128):
            tmp = x.clone()
            dist.all_reduce(tmp, group=dist.group.WORLD)
            h_cur2 = h_cur2 + tmp
            _ = ext.gemma_rmsnorm_rht128_bf16(h_cur2, nw, su, 1e-6)
    torch.cuda.synchronize(dev)
    dist.barrier()

    for _ in range(10):
        g_p2p.replay()
        g_nccl.replay()
    torch.cuda.synchronize(dev)
    dist.barrier()

    e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    e0.record()
    for _ in range(50):
        g_p2p.replay()
    e1.record()
    for _ in range(50):
        g_nccl.replay()
    e2.record()
    torch.cuda.synchronize(dev)
    p2p_ms = e0.elapsed_time(e1) / 50.0
    nccl_ms = e1.elapsed_time(e2) / 50.0
    if r == 0:
        print(
            f"[P2P-Bench M={M}, 128 layers on {ws} GPUs] "
            f"Fused-P2P={p2p_ms:.3f} ms ({p2p_ms*1000/128:.2f} us/call) vs "
            f"NCCL+Res+Norm={nccl_ms:.3f} ms ({nccl_ms*1000/128:.2f} us/call) -> "
            f"SPEEDUP={nccl_ms/p2p_ms:.2f}x (saves {nccl_ms - p2p_ms:.3f} ms / verify!)",
            flush=True,
        )
    sys.stdout.flush()
    sys.stderr.flush()
    torch.cuda.synchronize(dev)
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
