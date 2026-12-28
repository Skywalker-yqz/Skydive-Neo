#!/usr/bin/env python3
"""Replay twenty simulated desktop scenarios through the Skydive-Neo streaming inference path."""
from __future__ import annotations

import sys as _skydive_sys
from pathlib import Path as _SkydivePath

_SKYDIVE_REPO_ROOT = _SkydivePath(__file__).resolve().parents[1]
for _sub in ("engine", "engine/_prim", "server", "mac_client", "training", "benchmarks", "open-skydive/src"):
    _p = str(_SKYDIVE_REPO_ROOT / _sub)
    if _p not in _skydive_sys.path:
        _skydive_sys.path.insert(0, _p)

import argparse
import base64
from collections import defaultdict
import datetime
import json
import os
from pathlib import Path
from skydive_paths import parse_model_args

ASSETS = Path(__file__).resolve().parent / "assets"
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist

from build_skydive_real_20 import (
    RealDesktopEnv20,
    check_real20_trigger,
    evaluate_real20_goal,
)
from duplex_gui_harness import load_wav_16k_mono
from skydive_4t_live_server import LiveStreamingSkydive4THarnessTP2


def _wav_to_pcm16_bytes(wav_path: Path) -> bytes:
    w = load_wav_16k_mono(wav_path)
    pcm = np.clip(np.round(w * 32767.0), -32768.0, 32767.0).astype(np.int16)
    return pcm.tobytes()


def _stream_audio_like_mac(
    harness: LiveStreamingSkydive4THarnessTP2,
    *,
    session_id: str,
    stream_id: str,
    frame_id: str,
    pcm_bytes: bytes,
    lang: str,
) -> tuple[bytes, int]:
    """Replicate Mac client's exact 0.72s streaming pre_stream_audio cadence, leaving the final EOT tail."""
    # 16kHz * 2 bytes/sample = 32,000 B/s. First chunk 0.82s (26,240B), then 0.72s (23,040B), leave >=0.25s tail.
    tot = len(pcm_bytes)
    first_chunk = 26240
    inc_chunk = 23040
    min_tail = 8000
    acked = 0
    if tot > first_chunk + min_tail:
        end_p = first_chunk
        while end_p <= tot - min_tail:
            delta = pcm_bytes[acked:end_p]
            harness.pre_stream_audio_blocks(
                session_id=session_id,
                stream_id=stream_id,
                pcm16_delta_b64=base64.b64encode(delta).decode("ascii"),
                offset_bytes=acked,
                lang=lang,
            )
            acked = end_p
            end_p += inc_chunk
    return pcm_bytes[acked:], acked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=("auto", "v1", "v2", "v3"), default="v3")
    ap.add_argument("--mtp-draft-k", type=int, choices=range(1, 8), default=5)
    ap.add_argument("--thinking-mode", choices=("thinking", "non-thinking"), default="thinking")
    ap.add_argument("--thinking-effort", choices=("low", "medium", "xhigh"), default="medium")
    ap.add_argument("--thinking-budget", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--use-p2p-engine", action="store_true")
    ap.add_argument("--disable-p2p", action="store_true")
    ap.add_argument("--bench-json", type=Path, default=ASSETS / "skydive_real_20_bench.json")
    ap.add_argument("--wav-dir", type=Path, default=ASSETS / "skydive_real20_wavs")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on number of scenarios (0 = all)")
    ap.add_argument("--compare-baseline-json", type=Path, default=None, help="Optional baseline summary JSON for parity check")
    ap.add_argument("--profile-only", action="store_true", help="Run surgical CUDA-Event micro-profiler and exit")
    args = parse_model_args(ap, mode="tp")

    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=2))
    tp_rank = dist.get_rank()
    tp_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", tp_rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    if args.profile_only and tp_size == 2 and args.mtp_draft_k <= 4 and not args.use_p2p_engine:
        ap.error("The profiler requires the general engine. Add --use-p2p-engine for this TP2 setting.")
    harness = LiveStreamingSkydive4THarnessTP2(
        ckpt_path=args.ckpt,
        m15_dir=args.m15_dir,
        vlm_dir=args.vlm_dir,
        qwen38_dir=args.qwen38_dir,
        cam_weights=args.cam_weights,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_group=dist.group.WORLD,
        device=device,
        native_mtp_path=args.mtp_ckpt,
        mtp_draft_k=args.mtp_draft_k,
        max_seq_len=args.max_seq_len,
        protocol=args.protocol,
        use_p2p_engine=(True if args.use_p2p_engine else None),
        enable_p2p=(not args.disable_p2p),
    )

    if args.profile_only:
        import torch.nn.functional as F
        from tp_27b_mtp_engine import _fa_with_kvcache
        eng = harness.engine
        mtp = eng.mtp
        ext = eng.ext_tp
        p2p = eng.p2p

        def _bc(fn, iters=30, warmup=8):
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize(device)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                fn()
            e1.record()
            torch.cuda.synchronize(device)
            return e0.elapsed_time(e1) / float(iters)

        eng.draft_mtp_len_i32.fill_(2048)
        eng.verify_kv_len_i32.fill_(2048)
        eng.draft_p_toks_buf.fill_(100)
        eng.verify_in_toks_buf.fill_(100)
        eng.verify_mrope_vec_buf.copy_(2048 + eng._m_offsets)
        eng.draft_self_mrope_buf.copy_(2050 + eng._offsets_8)

        dist.barrier()
        t_d1 = _bc(lambda: eng.draft_graphs[1].replay(), 40, 10)
        dist.barrier()
        t_d5 = _bc(lambda: eng.draft_graphs[5].replay(), 40, 10)
        dist.barrier()
        t_ver = _bc(lambda: eng.verify_graph.replay(), 40, 10)
        dist.barrier()

        x1 = torch.randn((1, 1, 5120), device=device, dtype=torch.bfloat16)
        h1 = torch.randn((1, 1, 5120), device=device, dtype=torch.bfloat16)
        x_fc = torch.randn((1, 1, mtp.fc_col_w), device=device, dtype=torch.bfloat16)
        x_o = torch.randn((1, 1, mtp.n_q_local * 256), device=device, dtype=torch.bfloat16)
        x_dn = torch.randn((1, 1, mtp.ffn_local), device=device, dtype=torch.bfloat16)
        cos1, sin1 = eng.cos_table[:1].unsqueeze(0), eng.sin_table[:1].unsqueeze(0)
        qkv1 = F.linear(x1, mtp.qkv_w)
        q1, k1, v1 = ext.fa_qkv_norm_rope_split_bf16_tp(qkv1, mtp.q_norm_w, mtp.k_norm_w, cos1, sin1, mtp.n_q_local, mtp.n_kv_local, mtp.eps)
        mv1 = torch.randn((1,), device=device, dtype=torch.float32)
        mi1 = torch.zeros((1,), device=device, dtype=torch.int64)

        dist.barrier()
        t_mtp_fwd = _bc(lambda: mtp.forward_kvcache(inputs_embeds=x1, hidden_states=h1, cos=cos1, sin=sin1, k_cache=eng.live_mtp_k_buf, v_cache=eng.live_mtp_v_buf, cache_seqlens_i32=eng.draft_mtp_len_i32), 40, 10)
        t_fc_i8 = _bc(lambda: ext.i8_rowscale_gemv_t1_bf16(x_fc[0], mtp.fc_i8, mtp.fc_sc), 50, 10)
        t_fc_bf = _bc(lambda: F.linear(x_fc, mtp.fc_local), 50, 10)
        t_qkv_i8 = _bc(lambda: ext.i8_rowscale_gemv_t1_bf16(x1[0], mtp.qkv_i8, mtp.qkv_sc), 50, 10)
        t_qkv_bf = _bc(lambda: F.linear(x1, mtp.qkv_w), 50, 10)
        t_m_fa = _bc(lambda: _fa_with_kvcache(q1, eng.live_mtp_k_buf, eng.live_mtp_v_buf, k=k1, v=v1, cache_seqlens=eng.draft_mtp_len_i32, causal=False), 50, 10)
        t_o_i8 = _bc(lambda: ext.i8_rowscale_gemv_t1_bf16(x_o[0], mtp.o_i8, mtp.o_sc), 50, 10)
        t_o_bf = _bc(lambda: F.linear(x_o, mtp.o_local), 50, 10)
        t_gu_i8 = _bc(lambda: ext.i8_rowscale_gemv_t1_bf16(x1[0], mtp.gu_i8, mtp.gu_sc), 50, 10)
        t_gu_bf = _bc(lambda: F.linear(x1, mtp.gu_w), 50, 10)
        t_dn_bf = _bc(lambda: F.linear(x_dn, mtp.down_local), 50, 10)
        t_lm_i8 = _bc(lambda: ext.i8_rowscale_gemv_t1_bf16(x1[0], eng.lm_draft_i8, eng.lm_draft_scale), 50, 10)
        t_lm_bf = _bc(lambda: F.linear(x1[0], eng.lm_head_local), 50, 10)
        lg1 = F.linear(x1[0], eng.lm_head_local)
        t_lg1_max = _bc(lambda: lg1.max(dim=-1), 50, 10)
        dist.barrier()
        t_p2p_ar1 = _bc(lambda: p2p.allreduce_bf16(x1), 50, 10)
        dist.barrier()
        t_p2p_arg1 = _bc(lambda: p2p.argmax_global(mv1, mi1, eng.vocab_offset), 50, 10)

        M = eng.M
        xM = torch.randn((1, M, 5120), device=device, dtype=torch.bfloat16)
        ly_g = eng.layers[0]
        ly_f = eng.layers[eng.fa_indices[0]]
        qzM = F.linear(xM, ly_g.qzab_bf16)
        qcM = ext.conv1d_k4_mstep_silu_bf16(qzM, ly_g.conv1d_w, eng.live_conv_buf[0], eng.conv_snap, eng.C_qkv_local, 0, eng.n_gdn, True)
        ygM = ext.gdn_mstep_recurrent_snap_bf16(qcM, qzM, ly_g.A_log, ly_g.dt_bias, eng.live_gdn_buf[0], eng.gdn_snap, eng.gdn_k_local, eng.gdn_v_local, eng.C_qkv_local + eng.gdn_v_local * 128, eng.C_qkv_local + eng.gdn_v_local * 128 + eng.gdn_v_local, 0, eng.n_gdn, True, eng.gdn_state_is_vk)
        qkvM = F.linear(xM, ly_f.qkv_bf16)
        cM, sM = eng.cos_table[:M].unsqueeze(0), eng.sin_table[:M].unsqueeze(0)
        qM, kM, vM = ext.fa_qkv_norm_rope_split_bf16_tp(qkvM, ly_f.q_norm, ly_f.k_norm, cM, sM, eng.n_q_local, eng.n_kv_local, eng.eps)
        guM = F.linear(xM, ly_g.gu_bf16)
        lgM = F.linear(xM[0], eng.lm_head_local)

        t_v_conv = _bc(lambda: ext.conv1d_k4_mstep_silu_bf16(qzM, ly_g.conv1d_w, eng.live_conv_buf[0], eng.conv_snap, eng.C_qkv_local, 0, eng.n_gdn, True), 50, 10)
        t_v_gdn = _bc(lambda: ext.gdn_mstep_recurrent_snap_bf16(qcM, qzM, ly_g.A_log, ly_g.dt_bias, eng.live_gdn_buf[0], eng.gdn_snap, eng.gdn_k_local, eng.gdn_v_local, eng.C_qkv_local + eng.gdn_v_local * 128, eng.C_qkv_local + eng.gdn_v_local * 128 + eng.gdn_v_local, 0, eng.n_gdn, True, eng.gdn_state_is_vk), 50, 10)
        t_v_grht = _bc(lambda: ext.gated_rmsnorm_rht128_bf16(ygM, qzM, ly_g.gdn_norm, ly_g.su_out_local, eng.C_qkv_local, eng.eps), 50, 10)
        t_v_fa = _bc(lambda: _fa_with_kvcache(qM, eng.live_k_buf[0], eng.live_v_buf[0], k=kM, v=vM, cache_seqlens=eng.verify_kv_len_i32, causal=True), 50, 10)
        t_v_swi = _bc(lambda: ext.swiglu_rht128_bf16(guM, ly_g.su_dn_local), 50, 10)
        t_v_lm = _bc(lambda: F.linear(xM[0], eng.lm_head_local), 50, 10)
        t_v_lm_max = _bc(lambda: lgM.max(dim=-1), 50, 10)
        t_v_gdn_cp = _bc(lambda: eng.live_gdn_buf.copy_(eng.gdn_snap[0]), 50, 10)
        dist.barrier()
        t_v_p2p = _bc(lambda: p2p.allreduce_res_rmsnorm_rht128(xM, xM, ly_g.post_norm, ly_g.su_mlp, eng.eps), 50, 10)

        if tp_rank == 0:
            print(f"\n================ [TP8 SURGICAL PROFILE (k={eng.draft_k}, M={M}, L=2048)] ================", flush=True)
            print(f"GRAPHS: draft[1]={t_d1:.3f}ms | draft[5]={t_d5:.3f}ms | verify(M={M})={t_ver:.3f}ms | sum(d1+v)={t_d1+t_ver:.3f}ms | sum(d5+v)={t_d5+t_ver:.3f}ms", flush=True)
            print(f"MTP 1-step (T=1, L=2048): forward_kvcache={t_mtp_fwd*1000:.1f}us", flush=True)
            print(f"  fc:   i8={t_fc_i8*1000:.1f}us vs bf16={t_fc_bf*1000:.1f}us", flush=True)
            print(f"  qkv:  i8={t_qkv_i8*1000:.1f}us vs bf16={t_qkv_bf*1000:.1f}us", flush=True)
            print(f"  fa:   {t_m_fa*1000:.1f}us", flush=True)
            print(f"  o:    i8={t_o_i8*1000:.1f}us vs bf16={t_o_bf*1000:.1f}us", flush=True)
            print(f"  gu:   i8={t_gu_i8*1000:.1f}us vs bf16={t_gu_bf*1000:.1f}us", flush=True)
            print(f"  down: bf16={t_dn_bf*1000:.1f}us", flush=True)
            print(f"  lm:   i8={t_lm_i8*1000:.1f}us vs bf16={t_lm_bf*1000:.1f}us | logits.max={t_lg1_max*1000:.1f}us", flush=True)
            print(f"  p2p:  ar1={t_p2p_ar1*1000:.1f}us | argmax1={t_p2p_arg1*1000:.1f}us", flush=True)
            print(f"VERIFY M={M} ops:", flush=True)
            print(f"  conv1d={t_v_conv*1000:.1f}us | gdn={t_v_gdn*1000:.1f}us | gated_rht={t_v_grht*1000:.1f}us (x48={(t_v_conv+t_v_gdn+t_v_grht)*48:.3f}ms)", flush=True)
            print(f"  fa_kvcache={t_v_fa*1000:.1f}us (x16={t_v_fa*16:.3f}ms)", flush=True)
            print(f"  swiglu_rht={t_v_swi*1000:.1f}us (x64={t_v_swi*64:.3f}ms)", flush=True)
            print(f"  p2p_fused={t_v_p2p*1000:.1f}us (x128={t_v_p2p*128:.3f}ms)", flush=True)
            print(f"  lm_head={t_v_lm*1000:.1f}us | lm_max={t_v_lm_max*1000:.1f}us | gdn_snap_copy={t_v_gdn_cp*1000:.1f}us", flush=True)

            import skydive_4t_live_server as srv
            _p_len_w, _p_st_w = harness._r_prompt_cache["zh"]
            for _be in (4, 6, 10, 18, 32):
                _df = torch.randn((_be, 2048), device=harness.device, dtype=torch.bfloat16)
                harness._advance_15b_r_frames(_df, 0, _p_len_w, [s.clone() for s in _p_st_w], [[[], [], [], []] for _ in range(harness.n_stations)], [[] for _ in range(len(harness.r_stem_set))])
            wav_p = sorted(args.wav_dir.glob("*.wav"))[0]
            w16 = load_wav_16k_mono(wav_p)
            tail_s = 7680
            aut_st = srv.IncrementalAuTStream(harness.frontend_15b)
            aut_st.step_streaming_safe(w16[:-tail_s])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            feat_aut = aut_st.finalize_eot(w16)
            torch.cuda.synchronize()
            t_aut_ms = (time.perf_counter() - t0) * 1000.0
            F_i = int(feat_aut.shape[0])
            hs = harness._new_hear_stream_state("prof", "zh")
            prev_f = max(0, F_i - 6)
            if prev_f > 0:
                harness._advance_15b_r_frames(feat_aut[:prev_f], 0, int(hs["prompt_len"]), hs["r_states"], hs["raw_taps"], hs["raw_stems"])
            cam_pre = harness._extract_cam_incremental(w16[:-tail_s], max(1, prev_f // 3), None)
            torch.cuda.synchronize(harness.hear_15b_device)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            harness._advance_15b_r_frames(feat_aut[prev_f:F_i], prev_f, int(hs["prompt_len"]), hs["r_states"], hs["raw_taps"], hs["raw_stems"])
            torch.cuda.synchronize(harness.hear_15b_device)
            t_15b_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            _ = harness._extract_cam_incremental(w16, max(1, (F_i + 2) // 3), cam_pre)
            torch.cuda.synchronize(device)
            t_cam_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            _ = harness._run_adapter_from_taps(w16, F_i, hs["raw_taps"], hs["raw_stems"], cam_pre=cam_pre)
            torch.cuda.synchronize(device)
            t_adapter_ms = (time.perf_counter() - t0) * 1000.0
            print(f"HEAR_TAIL (wav={wav_p.name}, F={F_i}, df={F_i-prev_f}): AuT_eot={t_aut_ms:.1f}ms | Acoustic15B_6f={t_15b_ms:.1f}ms | CAM++={t_cam_ms:.1f}ms | Adapter+CAM={t_adapter_ms:.1f}ms", flush=True)
            print("===========================================================================\n", flush=True)
        torch.cuda.synchronize(device)
        dist.barrier()
        os._exit(0)

    if tp_rank > 0:
        harness.run_worker_daemon_rank1()
        torch.cuda.synchronize(device)
        dist.barrier()
        os._exit(0)

    # Warmup 15B acoustic trunk Triton buckets + 1 full voice step so JIT overhead is excluded from metrics!
    from PIL import Image
    rng_w = np.random.default_rng(42)
    _p_len_w, _p_st_w = harness._r_prompt_cache["zh"]
    for _b_exact in (4, 6, 10, 18, 32):
        _df = torch.randn((_b_exact, 2048), device=harness.device, dtype=torch.bfloat16)
        _dtaps = [[[], [], [], []] for _ in range(harness.n_stations)]
        _dstems = [[] for _ in range(len(harness.r_stem_set))]
        harness._advance_15b_r_frames(_df, 0, _p_len_w, [s.clone() for s in _p_st_w], _dtaps, _dstems)

    im_w = Image.fromarray(rng_w.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
    w_raw = (rng_w.normal(0.0, 0.04, int(1.6 * 16000)) * 32767.0).clip(-32768, 32767).astype(np.int16).tobytes()
    harness.create_session(
        session_id="_warmup", screen_w=1280, screen_h=720,
        thinking_mode=args.thinking_mode, thinking_effort=args.thinking_effort, thinking_budget=args.thinking_budget,
        enable_reply_tool=True,
    )
    harness.pre_encode_screen_any_turn(session_id="_warmup", screenshot=im_w, frame_id="fw0")
    d_w, o_w = _stream_audio_like_mac(harness, session_id="_warmup", stream_id="sw0", frame_id="fw0", pcm_bytes=w_raw, lang="zh")
    _rw = harness.step_live(
        session_id="_warmup", frame_id="fw0", stream_id="sw0",
        pcm16_delta_b64=base64.b64encode(d_w).decode("ascii"), pcm16_offset_bytes=o_w,
        lang="zh", max_new_tokens=64,
        thinking_mode=args.thinking_mode, thinking_effort=args.thinking_effort, thinking_budget=args.thinking_budget,
    )
    harness.flush_pending_session_commit("_warmup")
    harness.active_session = None
    print(
        f"[MacBench-TP{tp_size}] Warmup OK: tps={_rw['pure_decode_tps']} eot_ms={_rw['server_wall_eot_to_tool_ms']} "
        f"hear_ms={_rw['hear_tower_ms']} pf_ms={_rw['prefill_ms']} p2p={getattr(getattr(harness.engine, 'p2p', None), 'enabled', False)}",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = json.loads(args.bench_json.read_text(encoding="utf-8"))
    if args.limit > 0:
        scenarios = scenarios[: args.limit]
    env = RealDesktopEnv20(width=1280, height=720)

    results: List[Dict[str, Any]] = []
    voice_ttft_ms_list: List[float] = []
    voice_hear_ms_list: List[float] = []
    voice_pf_ms_list: List[float] = []
    voice_eot_ms_list: List[float] = []
    react_ttft_ms_list: List[float] = []
    react_step_ms_list: List[float] = []
    pre_screen_ms_list: List[float] = []
    thinking_toks_list: List[int] = []

    total_gen_tokens = 0
    total_pure_decode_ms = 0.0
    mtp_drafted = 0
    mtp_accepted = 0
    mtp_verify_steps = 0

    cat_stats: Dict[str, List[bool]] = defaultdict(list)
    lang_stats: Dict[str, List[bool]] = defaultdict(list)

    for sc in scenarios:
        sid = sc["scenario_id"]
        screen = env.reset(sc["initial_app"], sc.get("init_overrides"))
        enable_rep = bool(sc.get("enable_reply_tool", True))
        harness.create_session(
            session_id=sid,
            screen_w=1280,
            screen_h=720,
            image_max=8,
            fold_size=4,
            temperature=0.0,
            thinking_mode=args.thinking_mode,
            thinking_effort=args.thinking_effort,
            thinking_budget=args.thinking_budget,
            enable_reply_tool=enable_rep,
        )
        fired_events: set[int] = set()
        spoken_outputs: List[str] = []
        terminal_actions: List[str] = []
        trace_steps: List[Dict[str, Any]] = []
        last_parsed: Optional[Dict[str, Any]] = None

        max_steps = int(sc.get("max_steps", 16))
        for step_idx in range(max_steps):
            due_ev: Optional[Dict[str, Any]] = None
            for ev_i, ev in enumerate(sc["events"]):
                if ev_i in fired_events:
                    continue
                if "at_step" in ev and int(ev["at_step"]) == step_idx:
                    due_ev = ev
                    fired_events.add(ev_i)
                    break
                if "trigger" in ev and check_real20_trigger(env, str(ev["trigger"]), last_parsed):
                    due_ev = ev
                    fired_events.add(ev_i)
                    break

            wav_path: Optional[Path] = None
            ev_lang = str(sc.get("lang", "zh"))
            if due_ev is not None:
                safe_uid = str(due_ev["utt_id"]).replace(":", "__")
                wav_path = args.wav_dir / f"{safe_uid}.wav"
                assert wav_path.is_file(), f"Missing WAV: {wav_path}"
                ev_lang = str(due_ev.get("lang", ev_lang))

            fid = f"{sid}_f{step_idx}"
            if step_idx == 0:
                t_pre0 = time.perf_counter()
                harness.pre_encode_screen_any_turn(session_id=sid, screenshot=screen, frame_id=fid)
                pre_ms = (time.perf_counter() - t_pre0) * 1000.0
                pre_screen_ms_list.append(pre_ms)
                assert wav_path is not None
                pcm_b = _wav_to_pcm16_bytes(wav_path)
                st_id = f"{sid}_st{step_idx}"
                delta_b, off_b = _stream_audio_like_mac(
                    harness, session_id=sid, stream_id=st_id, frame_id=fid, pcm_bytes=pcm_b, lang=ev_lang
                )
                out = harness.step_live(
                    session_id=sid,
                    frame_id=fid,
                    stream_id=st_id,
                    pcm16_delta_b64=base64.b64encode(delta_b).decode("ascii"),
                    pcm16_offset_bytes=off_b,
                    lang=ev_lang,
                    max_new_tokens=args.max_new_tokens,
                    thinking_mode=args.thinking_mode,
                    thinking_effort=args.thinking_effort,
                    thinking_budget=args.thinking_budget,
                )
            else:
                if wav_path is not None:
                    t_pre0 = time.perf_counter()
                    harness.pre_encode_screen_any_turn(session_id=sid, screenshot=screen, frame_id=fid)
                    pre_ms = (time.perf_counter() - t_pre0) * 1000.0
                    pre_screen_ms_list.append(pre_ms)
                    pcm_b = _wav_to_pcm16_bytes(wav_path)
                    st_id = f"{sid}_st{step_idx}"
                    delta_b, off_b = _stream_audio_like_mac(
                        harness, session_id=sid, stream_id=st_id, frame_id=fid, pcm_bytes=pcm_b, lang=ev_lang
                    )
                    out = harness.step_live(
                        session_id=sid,
                        frame_id=fid,
                        stream_id=st_id,
                        pcm16_delta_b64=base64.b64encode(delta_b).decode("ascii"),
                        pcm16_offset_bytes=off_b,
                        lang=ev_lang,
                        max_new_tokens=args.max_new_tokens,
                        thinking_mode=args.thinking_mode,
                        thinking_effort=args.thinking_effort,
                        thinking_budget=args.thinking_budget,
                    )
                else:
                    out = harness.step_live(
                        session_id=sid,
                        screenshot=screen,
                        frame_id=fid,
                        lang=ev_lang,
                        max_new_tokens=args.max_new_tokens,
                        thinking_mode=args.thinking_mode,
                        thinking_effort=args.thinking_effort,
                        thinking_budget=args.thinking_budget,
                    )
            # Replicate Mac background commit (happens during Mac OS action execution / UI settle!)
            harness.flush_pending_session_commit(sid)

            hear_ms = float(out.get("hear_tower_ms", 0.0))
            pf_ms = float(out.get("prefill_ms", 0.0))
            inline_sp = float(out.get("inline_screen_ms", 0.0))
            dec_ms = float(out.get("pure_decode_ms", 0.0))
            wall_ms = float(out.get("server_wall_eot_to_tool_ms", 0.0))
            gtoks = int(out.get("gen_tokens", 0))
            th_toks = int(out.get("thinking_tokens", 0))
            # Exact TTFT = EOT -> prefill+header done (first token argmax takes ~0.15-0.4ms on top)
            step_ttft_ms = max(0.0, wall_ms - dec_ms)
            thinking_toks_list.append(th_toks)
            total_gen_tokens += gtoks
            total_pure_decode_ms += dec_ms

            if wav_path is not None:
                voice_ttft_ms_list.append(step_ttft_ms)
                voice_hear_ms_list.append(hear_ms)
                voice_pf_ms_list.append(pf_ms)
                voice_eot_ms_list.append(wall_ms)
            else:
                react_ttft_ms_list.append(step_ttft_ms)
                react_step_ms_list.append(wall_ms)

            sp_st = out.get("mtp_spec_stats") or {}
            if sp_st.get("verify_steps", 0) > 0:
                mtp_verify_steps += int(sp_st.get("verify_steps", 0))
                mtp_drafted += int(sp_st.get("drafted", 0))
                mtp_accepted += int(sp_st.get("accepted", 0))

            parsed = out["parsed"]
            last_parsed = parsed
            osw_act = str(parsed.get("osworld_action", ""))
            terminal_actions.append(osw_act)
            if out.get("reply_text"):
                spoken_outputs.append(str(out["reply_text"]))
            elif parsed.get("spoken_response"):
                spoken_outputs.append(str(parsed["spoken_response"]))

            screen, ui_effect = env.step_action(parsed)

            trace_steps.append({
                "step": step_idx,
                "has_voice": wav_path is not None,
                "ttft_ms": round(step_ttft_ms, 2),
                "hear_ms": round(hear_ms, 2),
                "prefill_ms": round(pf_ms, 2),
                "inline_screen_ms": round(inline_sp, 2),
                "pure_decode_ms": round(dec_ms, 2),
                "pure_decode_tps": float(out.get("pure_decode_tps", 0.0)),
                "eot_to_tool_ms": round(wall_ms, 2),
                "thinking_tokens": th_toks,
                "gen_tokens": gtoks,
                "mtp_spec_stats": sp_st,
                "thinking_text": out.get("thinking_text", ""),
                "raw_output": out.get("raw_output", ""),
                "osworld_action": osw_act,
            })

            any_trigger_now = any(
                (ev_i not in fired_events)
                and ("trigger" in ev)
                and check_real20_trigger(env, str(ev["trigger"]), last_parsed)
                for ev_i, ev in enumerate(sc["events"])
            )
            passed_now, _ = evaluate_real20_goal(env, sc["goal_spec"], spoken_outputs, terminal_actions)
            all_events_fired = len(fired_events) == len(sc["events"])
            if all_events_fired and not any_trigger_now:
                if passed_now or osw_act in ("DONE", "FAIL", "CALL_USER", "REPLY_DONE"):
                    break

        passed, check_detail = evaluate_real20_goal(env, sc["goal_spec"], spoken_outputs, terminal_actions)
        cat_stats[sc["category"]].append(passed)
        lang_stats[sc["lang"]].append(passed)
        results.append({
            "scenario_id": sid,
            "category": sc["category"],
            "lang": sc["lang"],
            "passed": passed,
            "checks": check_detail,
            "steps_taken": len(trace_steps),
            "trace": trace_steps,
        })
        t0_rec = trace_steps[0]
        print(
            f"[MacPath TP={tp_size} k={args.mtp_draft_k}] {sid}: {'PASS' if passed else 'FAIL'} | "
            f"steps={len(trace_steps)} t0_ttft={t0_rec['ttft_ms']:.1f}ms t0_eot={t0_rec['eot_to_tool_ms']:.1f}ms "
            f"t0_tps={t0_rec['pure_decode_tps']:.1f} th_tok={t0_rec['thinking_tokens']} tot_tok={t0_rec['gen_tokens']}",
            flush=True,
        )

    harness.shutdown_workers()

    n_pass = sum(1 for r in results if r["passed"])
    pure_decode_tps = total_gen_tokens / max(1e-6, total_pure_decode_ms / 1000.0)

    parity_info: Optional[Dict[str, Any]] = None
    if args.compare_baseline_json and args.compare_baseline_json.is_file():
        base = json.loads(args.compare_baseline_json.read_text(encoding="utf-8"))
        base_map = {r["scenario_id"]: r for r in base.get("results", [])}
        exact_pass_match = 0
        exact_t0_out_match = 0
        exact_t0_act_match = 0
        compared = 0
        for r in results:
            br = base_map.get(r["scenario_id"])
            if br is None:
                continue
            compared += 1
            if bool(r["passed"]) == bool(br["passed"]):
                exact_pass_match += 1
            if r["trace"] and br.get("trace"):
                if r["trace"][0]["raw_output"] == br["trace"][0]["raw_output"]:
                    exact_t0_out_match += 1
                if r["trace"][0]["osworld_action"] == br["trace"][0]["osworld_action"]:
                    exact_t0_act_match += 1
        parity_info = {
            "baseline_file": args.compare_baseline_json.name,
            "compared_scenarios": compared,
            "pass_match": f"{exact_pass_match}/{compared}",
            "turn0_exact_output_match": f"{exact_t0_out_match}/{compared}",
            "turn0_exact_action_match": f"{exact_t0_act_match}/{compared}",
        }

    summary = {
        "benchmark": "Skydive-Real-20 (Real Mac Live Streaming Path)",
        "protocol": harness.protocol,
        "ckpt": args.ckpt.name,
        "mtp_path": args.mtp_ckpt.name,
        "tp_size": tp_size,
        "p2p_allreduce": bool(getattr(getattr(harness.engine, "p2p", None), "enabled", False)),
        "bf16_proj_flags": getattr(harness.engine, "bf16_proj_flags", None),
        "mtp_draft_k": int(args.mtp_draft_k),
        "thinking_config": {
            "mode": args.thinking_mode,
            "effort": args.thinking_effort,
            "budget": int(args.thinking_budget),
        },
        "total_scenarios": len(results),
        "passed_scenarios": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / max(1, len(results)), 2),
        "total_generated_tokens": total_gen_tokens,
        "total_pure_decode_ms": round(total_pure_decode_ms, 2),
        "pure_decode_tps": round(pure_decode_tps, 2),
        "mean_thinking_tokens": round(float(np.mean(thinking_toks_list)), 1) if thinking_toks_list else 0.0,
        "voice_turns": {
            "count": len(voice_ttft_ms_list),
            "mean_ttft_ms": round(float(np.mean(voice_ttft_ms_list)), 2) if voice_ttft_ms_list else 0.0,
            "p50_ttft_ms": round(float(np.percentile(voice_ttft_ms_list, 50)), 2) if voice_ttft_ms_list else 0.0,
            "mean_hear_tail_ms": round(float(np.mean(voice_hear_ms_list)), 2) if voice_hear_ms_list else 0.0,
            "mean_prefill_ms": round(float(np.mean(voice_pf_ms_list)), 2) if voice_pf_ms_list else 0.0,
            "mean_eot_to_tool_ms": round(float(np.mean(voice_eot_ms_list)), 2) if voice_eot_ms_list else 0.0,
            "p50_eot_to_tool_ms": round(float(np.percentile(voice_eot_ms_list, 50)), 2) if voice_eot_ms_list else 0.0,
        },
        "react_steps": {
            "count": len(react_ttft_ms_list),
            "mean_ttft_ms": round(float(np.mean(react_ttft_ms_list)), 2) if react_ttft_ms_list else 0.0,
            "mean_step_ms": round(float(np.mean(react_step_ms_list)), 2) if react_step_ms_list else 0.0,
        },
        "mean_pre_screen_ms": round(float(np.mean(pre_screen_ms_list)), 2) if pre_screen_ms_list else 0.0,
        "mtp_speculative_metrics": {
            "total_verify_steps": mtp_verify_steps,
            "total_drafted_tokens": mtp_drafted,
            "total_accepted_draft_tokens": mtp_accepted,
            "draft_accept_rate_pct": round(100.0 * mtp_accepted / max(1, mtp_drafted), 2),
            "mean_tokens_per_verify": round(total_gen_tokens / max(1, mtp_verify_steps), 3),
            "mean_ms_per_verify_cycle": round(total_pure_decode_ms / max(1, mtp_verify_steps), 3),
        },
        "parity": parity_info,
        "results": results,
    }
    sum_path = args.out_dir / f"mac_real20_tp{tp_size}_k{args.mtp_draft_k}_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n================ MAC REAL PATH TP={tp_size} k={args.mtp_draft_k} SUMMARY ================", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False, indent=2), flush=True)
    _skydive_sys.stdout.flush()
    _skydive_sys.stderr.flush()
    torch.cuda.synchronize(device)
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
