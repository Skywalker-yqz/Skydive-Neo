#!/usr/bin/env python3
"""Two-GPU Skydive-12 replay with native or distilled MTP."""
from __future__ import annotations

# --- skydive_4t modular repo path bootstrap ---
import sys as _skydive_sys
from pathlib import Path as _SkydivePath
_SKYDIVE_REPO_ROOT = _SkydivePath(__file__).resolve().parents[1]
for _sub in ("engine", "engine/_prim", "server", "mac_client", "training", "benchmarks", "open-skydive/src"):
    _p = str(_SKYDIVE_REPO_ROOT / _sub)
    if _p not in _skydive_sys.path:
        _skydive_sys.path.insert(0, _p)
# ----------------------------------------------

import argparse
import json
import os
from pathlib import Path
from skydive_paths import parse_model_args

ASSETS = Path(__file__).resolve().parent / "assets"
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist

from duplex_gui_harness_tp2 import FourTowerDuplexGUIHarnessTP2
from run_skydive_bench_12 import (
    InteractiveDesktopEnv,
    check_trigger_satisfied,
    evaluate_goal_spec,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=("auto", "v1", "v2", "v3"), default="auto")
    ap.add_argument("--mtp-draft-k", type=int, choices=range(1, 8), default=3)
    ap.add_argument("--bench-json", type=Path, default=ASSETS / "skydive_cua_bench_12.json")
    ap.add_argument("--wav-dir", type=Path, default=ASSETS / "skydive_wavs")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = parse_model_args(ap, mode="tp")

    dist.init_process_group(backend="nccl")
    tp_rank = dist.get_rank()
    tp_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", tp_rank))
    assert tp_size == 2, f"TP=2 runner requires world_size=2, got {tp_size}"
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    harness = FourTowerDuplexGUIHarnessTP2(
        ckpt_path=args.ckpt,
        m15_dir=args.m15_dir,
        vlm_dir=args.vlm_dir,
        qwen38_dir=args.qwen38_dir,
        cam_weights=args.cam_weights,
        protocol=args.protocol,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_group=dist.group.WORLD,
        device=device,
        native_mtp_path=args.mtp_ckpt,
        mtp_draft_k=args.mtp_draft_k,
    )

    if tp_rank == 1:
        harness.run_worker_daemon_rank1()
        torch.cuda.synchronize(device)
        dist.barrier()
        os._exit(0)

    # ---------------- Rank 0: Execute Full Skydive-12 Benchmark ----------------
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = json.loads(args.bench_json.read_text(encoding="utf-8"))
    env = InteractiveDesktopEnv(width=1280, height=720)

    results: List[Dict[str, Any]] = []
    post_speech_latencies_ms: List[float] = []
    step_latencies_ms: List[float] = []
    screen_prefill_ms_list: List[float] = []

    total_gen_tokens = 0
    total_pure_decode_ms = 0.0
    total_action_phase_ms = 0.0
    total_e2e_incl_screen_ms = 0.0

    mtp_total_drafted = 0
    mtp_total_accepted = 0
    mtp_total_verify_steps = 0

    # 1 warmup call on dummy session so first scenario measures true steady-state latency
    for sc in scenarios:
        sid = sc["scenario_id"]
        sc_dir = args.out_dir / sid
        sc_dir.mkdir(parents=True, exist_ok=True)

        screen = env.reset(sc["initial_app"])
        screen.save(sc_dir / "step_00.png")

        harness.create_session(session_id=sid, screen_w=1280, screen_h=720, image_max=5, fold_size=3)
        fired_events: set[int] = set()
        spoken_outputs: List[str] = []
        trace_steps: List[Dict[str, Any]] = []

        max_steps = int(sc.get("max_steps", 18))
        for step_idx in range(max_steps):
            due_ev: Optional[Dict[str, Any]] = None
            for ev_i, ev in enumerate(sc["events"]):
                if ev_i in fired_events:
                    continue
                if "at_step" in ev and int(ev["at_step"]) == step_idx:
                    due_ev = ev
                    fired_events.add(ev_i)
                    break
                if "trigger" in ev and check_trigger_satisfied(env, str(ev["trigger"])):
                    due_ev = ev
                    fired_events.add(ev_i)
                    break

            wav_path: Optional[Path] = None
            ev_lang = sc.get("lang", "en")
            if due_ev is not None:
                safe_uid = str(due_ev["utt_id"]).replace(":", "__")
                wav_path = args.wav_dir / f"{safe_uid}.wav"
                assert wav_path.is_file(), f"Missing synthesized voice WAV: {wav_path}"
                ev_lang = str(due_ev.get("lang", ev_lang))

            if step_idx == 0:
                pre_ms = harness.pre_encode_screen_while_listening(sid, screen)
                out = harness.step(
                    session_id=sid,
                    audio_wav=wav_path,
                    lang=ev_lang,
                    simulate_streaming_audio=True,
                    max_new_tokens=96,
                )
                out["screen_prefill_ms"] = round(pre_ms, 1)
            else:
                out = harness.step(
                    session_id=sid,
                    screenshot=screen,
                    audio_wav=wav_path,
                    lang=ev_lang,
                    simulate_streaming_audio=True,
                    max_new_tokens=96,
                )

            ps_ms = float(out["post_speech_to_tool_call_ms"])
            pdec_ms = float(out["pure_decode_ms"])
            sp_ms = float(out["screen_prefill_ms"])
            gtoks = int(out["gen_tokens"])

            total_gen_tokens += gtoks
            total_pure_decode_ms += pdec_ms
            total_action_phase_ms += ps_ms
            total_e2e_incl_screen_ms += ps_ms + (0.0 if step_idx == 0 else sp_ms)
            if sp_ms > 0:
                screen_prefill_ms_list.append(sp_ms)

            if wav_path is not None:
                post_speech_latencies_ms.append(ps_ms)
            else:
                step_latencies_ms.append(ps_ms)

            sp_st = out.get("mtp_spec_stats") or {}
            if sp_st.get("verify_steps", 0) > 0:
                mtp_total_drafted += int(sp_st.get("drafted", 0))
                mtp_total_accepted += int(sp_st.get("accepted", 0))
                mtp_total_verify_steps += int(sp_st.get("verify_steps", 0))

            parsed = out["parsed"]
            if parsed.get("spoken_response"):
                spoken_outputs.append(str(parsed["spoken_response"]))
            spoken_outputs.append(str(out["raw_output"]))

            screen, ui_effect = env.step_action(parsed)
            screen.save(sc_dir / f"step_{step_idx + 1:02d}.png")

            trace_steps.append(
                {
                    "step": step_idx,
                    "voice_event": due_ev["type"] if due_ev else None,
                    "voice_wav": wav_path.name if wav_path else None,
                    "post_speech_or_step_ms": out["post_speech_to_tool_call_ms"],
                    "pure_decode_ms": out["pure_decode_ms"],
                    "pure_decode_tps": out["pure_decode_tps"],
                    "screen_prefill_ms": out["screen_prefill_ms"],
                    "gen_tokens": gtoks,
                    "mtp_spec_stats": sp_st,
                    "folded_this_step": out["folded_this_step"],
                    "total_folded_images": out["total_folded_images"],
                    "raw_output": out["raw_output"],
                    "ui_effect": ui_effect,
                }
            )

            passed_now, _ = evaluate_goal_spec(env, sc["goal_spec"], spoken_outputs)
            all_events_fired = len(fired_events) == len(sc["events"])
            if all_events_fired and (passed_now or parsed.get("osworld_action") in ("DONE", "FAIL", "CALL_USER")):
                break

        passed, check_detail = evaluate_goal_spec(env, sc["goal_spec"], spoken_outputs)
        sc_res = {
            "scenario_id": sid,
            "category": sc["category"],
            "lang": sc["lang"],
            "passed": passed,
            "checks": check_detail,
            "steps_taken": len(trace_steps),
            "ui_clicks": env.ui_click_count,
            "turn0_post_speech_ms": trace_steps[0]["post_speech_or_step_ms"] if trace_steps else None,
            "total_folded_images": trace_steps[-1]["total_folded_images"] if trace_steps else 0,
            "trace": trace_steps,
        }
        results.append(sc_res)
        print(
            f"[Skydive-12-TP2] {sid}: {'PASS' if passed else 'FAIL'} | steps={len(trace_steps)} "
            f"turn0_post_speech={sc_res['turn0_post_speech_ms']}ms "
            f"step0_decode_tps={trace_steps[0]['pure_decode_tps']} checks={check_detail}",
            flush=True,
        )

    harness.shutdown_workers()

    n_pass = sum(1 for r in results if r["passed"])
    pure_decode_tps = total_gen_tokens / max(1e-6, total_pure_decode_ms / 1000.0)
    effective_action_tps = total_gen_tokens / max(1e-6, total_action_phase_ms / 1000.0)
    e2e_incl_720p_vit_prefill_tps = total_gen_tokens / max(1e-6, total_e2e_incl_screen_ms / 1000.0)
    all_step_ms = post_speech_latencies_ms + step_latencies_ms

    summary = {
        "ckpt": args.ckpt.name,
        "native_untrained_mtp_path": args.mtp_ckpt.name if args.mtp_ckpt.is_dir() else None,
        "mtp_path": args.mtp_ckpt.name,
        "tp_size": 2,
        "mtp_draft_k": int(args.mtp_draft_k),
        "pruning": "NONE (0% layer/channel/vocab/token pruning)",
        "total_scenarios": len(results),
        "passed_scenarios": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / max(1, len(results)), 2),
        "total_gui_steps": len(all_step_ms),
        "total_generated_tokens": total_gen_tokens,
        "pure_decode_tps": round(pure_decode_tps, 2),
        "effective_action_phase_tps": round(effective_action_tps, 2),
        "e2e_incl_720p_vit_prefill_tps": round(e2e_incl_720p_vit_prefill_tps, 2),
        "mean_post_speech_to_tool_call_ms": round(float(np.mean(post_speech_latencies_ms)), 1)
        if post_speech_latencies_ms
        else None,
        "p90_post_speech_to_tool_call_ms": round(float(np.percentile(post_speech_latencies_ms, 90)), 1)
        if post_speech_latencies_ms
        else None,
        "sub_1s_post_speech_rate_pct": round(
            100.0 * sum(1 for x in post_speech_latencies_ms if x < 1000.0) / max(1, len(post_speech_latencies_ms)), 1
        ),
        "sub_1s_all_steps_rate_pct": round(
            100.0 * sum(1 for x in all_step_ms if x < 1000.0) / max(1, len(all_step_ms)), 1
        ),
        "mean_gui_action_decode_ms": round(float(np.mean(step_latencies_ms)), 1) if step_latencies_ms else None,
        "mean_720p_screen_prefill_ms": round(float(np.mean(screen_prefill_ms_list)), 1)
        if screen_prefill_ms_list
        else None,
        "mtp_speculative_metrics": {
            "total_verify_steps": mtp_total_verify_steps,
            "total_drafted_tokens": mtp_total_drafted,
            "total_accepted_draft_tokens": mtp_total_accepted,
            "draft_accept_rate_pct": round(100.0 * mtp_total_accepted / max(1, mtp_total_drafted), 2),
            "mean_tokens_per_27b_verify_step": round(total_gen_tokens / max(1, mtp_total_verify_steps), 3),
        },
        "results": results,
    }
    sum_path = args.out_dir / "skydive_12_tp2_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n================ SKYDIVE-12 TP=2 SUMMARY ================", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False, indent=2), flush=True)
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    torch.cuda.synchronize(device)
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
