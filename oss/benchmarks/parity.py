"""Compare TP2 BF16 single-token decoding with speculative Qwen4 inference on simulated desktop tasks."""

from __future__ import annotations
import argparse
import json
import os
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
SIMULATOR = HERE.parents[1] / "internal" / "benchmarks"
sys.path.append(str(SIMULATOR))
DEFAULT_AUDIO = SIMULATOR / "assets" / "skydive_real20_wavs"

for part in ("engine", "server"):
    sys.path.insert(0, str(HERE.parent / part))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image

from build_skydive_real_20 import RealDesktopEnv20, build_skydive_real_20_scenarios
from live_server import LiveHarness
from duplex import CMD_SHUTDOWN
from settings import add_paths, check_paths, resolve_paths
from tp_qwen4_mtp_engine import SLOT_LIVE

WAV_DIRS = [DEFAULT_AUDIO]


def load_utt_wav_16k(utt_id: str) -> Tuple[bytes, np.ndarray]:
    fname = utt_id.replace(":", "__") + ".wav"
    for d in WAV_DIRS:
        p = d / fname
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                if (
                    wf.getframerate() != 16000
                    or wf.getnchannels() != 1
                    or wf.getsampwidth() != 2
                    or wf.getnframes() < 1
                ):
                    raise ValueError(f"Expected mono 16 kHz PCM16 in {p}")
                raw = wf.readframes(wf.getnframes())
            w = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            return raw, w
    raise FileNotFoundError(f"Could not find {fname} in {WAV_DIRS}")


def execute_parsed_on_env20(env: RealDesktopEnv20, parsed: Dict[str, Any]) -> bool:
    """Apply parsed `computer_use` tool call to `RealDesktopEnv20`; returns True if task terminated."""
    fn = str(parsed.get("tool_name") or parsed.get("function") or "")
    if fn == "reply":
        return False
    args = parsed.get("arguments") if isinstance(parsed.get("arguments"), dict) else parsed
    act = str(args.get("action") or parsed.get("action") or "")
    if act in ("terminate", "finish", "done"):
        return True
    px = args.get("pixel_coordinate") or parsed.get("pixel_coordinate")
    coord = args.get("coordinate") or parsed.get("coordinate")
    x_px, y_px = 640, 360
    if isinstance(px, (list, tuple)) and len(px) >= 2:
        x_px, y_px = int(round(float(px[0]))), int(round(float(px[1])))
    elif isinstance(coord, (list, tuple)) and len(coord) >= 2:
        x_px = int(round(float(coord[0]) / 1000.0 * env.width))
        y_px = int(round(float(coord[1]) / 1000.0 * env.height))

    if act == "left_click":
        env.click(x_px, y_px)
    elif act == "double_click":
        env.double_click(x_px, y_px)
    elif act == "type":
        txt = str(args.get("text") or parsed.get("text") or "")
        if isinstance(coord, (list, tuple)) and len(coord) >= 2:
            env.click(x_px, y_px)
        env.type_text(txt)
    elif act == "key":
        keys = args.get("keys") or parsed.get("keys") or []
        if isinstance(keys, str):
            keys = [keys]
        env.press_keys([str(k) for k in keys])
    elif act == "scroll":
        direction = str(args.get("direction") or parsed.get("direction") or "down")
        amt = int(args.get("amount") or parsed.get("amount") or 3)
        env.scroll(x_px, y_px, direction=direction, amount=amt)
    return False


@torch.no_grad()
def capture_live_slot_top_logits(
    harness: LiveHarness, topk: int = 256
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact full-vocabulary logits at current `SLOT_LIVE` post-norm hidden state across TP ranks (lockstep!).
    Returns `(full_logits_fp32_subsampled_4096, topk_ids_cpu, topk_vals_cpu)`."""
    eng = harness.engine
    h_norm = eng.last_hidden_arena[SLOT_LIVE].view(1, eng.dL)  # [1, 2048] bf16 (already post-RMSNorm!)
    local_logits = F.linear(h_norm, eng.lm_head_local).float().squeeze(0)  # [V_local]
    gathered = [torch.empty_like(local_logits) for _ in range(eng.tp_size)]
    dist.all_gather(gathered, local_logits, group=eng.tp_group)
    full_logits = torch.cat(gathered, dim=0)  # [V]
    top_vals, top_ids = torch.topk(full_logits, k=topk, dim=-1)
    sub_logits = full_logits[:: max(1, full_logits.numel() // 4096)][:4096].cpu()
    return sub_logits, top_ids.cpu(), top_vals.cpu()


def build_parity_cases() -> Dict[str, Any]:
    scenarios, _ = build_skydive_real_20_scenarios()
    sc_map = {s["scenario_id"]: s for s in scenarios}

    # 1. Trajectory cases: deterministic 3-step screenshot sequences generated on RealDesktopEnv20
    traj_cases: List[Dict[str, Any]] = []
    # Case T1: SR01 Bilibili tab switch -> click search box -> type query
    env1 = RealDesktopEnv20(width=1280, height=720)
    im_t1_0 = env1.reset("browser_app", {"portal_site": "Baidu"})
    raw_sr01, _ = load_utt_wav_16k("skydive:SR01:t0")
    env1.portal_site = "Bilibili"
    im_t1_1 = env1.render()
    env1.focused_input = "browser_search_box"
    im_t1_2 = env1.render()
    traj_cases.append(
        {
            "id": "TRAJ_SR01_bilibili_search_zh",
            "lang": "zh",
            "utt_pcm": raw_sr01,
            "frames": [im_t1_0, im_t1_1, im_t1_2],
        }
    )

    # Case T2: SR19 Spatial 2D grid card selection -> Approve Selected
    env2 = RealDesktopEnv20(width=1280, height=720)
    im_t2_0 = env2.reset("card_gallery", {})
    raw_sr19, _ = load_utt_wav_16k("skydive:SR19:t0")
    env2.selected_card_id = "R2C1_star"
    im_t2_1 = env2.render()
    traj_cases.append(
        {
            "id": "TRAJ_SR19_spatial_card_zh",
            "lang": "zh",
            "utt_pcm": raw_sr19,
            "frames": [im_t2_0, im_t2_1],
        }
    )

    # Case T3: SR14 EN Scrollable settings panel -> scroll down -> toggle -> save
    env3 = RealDesktopEnv20(width=1280, height=720)
    im_t3_0 = env3.reset("adv_settings", {"adv_scroll_y": 0})
    raw_sr14, _ = load_utt_wav_16k("skydive:SR14:t0")
    env3.adv_scroll_y = 200
    im_t3_1 = env3.render()
    env3.telemetry_audit_on = True
    im_t3_2 = env3.render()
    traj_cases.append(
        {
            "id": "TRAJ_SR14_scroll_prefs_en",
            "lang": "en",
            "utt_pcm": raw_sr14,
            "frames": [im_t3_0, im_t3_1, im_t3_2],
        }
    )

    # 2. Multi-image cases: 5-image (`L ~ 1700`, dense QSA) and 11-image (`L ~ 3400`, QSA sparse top-512 indexer!)
    multi_img_cases: List[Dict[str, Any]] = []
    for n_imgs, tag in ((5, "MULTI_IMG_5_DENSE_QSA"), (11, "MULTI_IMG_11_SPARSE_TOP512_QSA")):
        env_m = RealDesktopEnv20(width=1280, height=720)
        imgs_m: List[Image.Image] = [env_m.reset("photo_studio", {"resize_preset": "480p"})]
        for k in range(1, n_imgs):
            env_m.photo_tab = "resize" if (k % 2 == 1) else "filters"
            env_m.applied_filter = "Sepia" if k >= 2 else "None"
            env_m.resize_preset = "1080p" if k >= n_imgs - 2 else "720p"
            imgs_m.append(env_m.render())
        raw_sr18_0, _ = load_utt_wav_16k("skydive:SR18:t0")
        multi_img_cases.append(
            {
                "id": tag,
                "lang": "en",
                "utt_pcm": raw_sr18_0,
                "frames": imgs_m,
            }
        )

    # 3. Multi-audio cases: multi-turn spoken WAVs within a single continuous session
    multi_aud_cases: List[Dict[str, Any]] = []
    # Case A1: SR04 ZH Turn-0 GUI command -> Turn-1 mid-task voice Q&A `<function=reply>`
    sc_sr04 = next(s for s in scenarios if str(s["scenario_id"]).startswith("SR04_"))
    env_a1 = RealDesktopEnv20(width=1280, height=720)
    im_a1_0 = env_a1.reset(sc_sr04["initial_app"], sc_sr04.get("init_overrides"))
    raw_sr04_0, _ = load_utt_wav_16k("skydive:SR04:t0")
    raw_sr04_1, _ = load_utt_wav_16k("skydive:SR04:t1")
    multi_aud_cases.append(
        {
            "id": "MULTI_AUDIO_SR04_2TURN_ZH_GUI_AND_QA",
            "lang": "zh",
            "turns": [
                {"utt_pcm": raw_sr04_0, "frame": im_a1_0},
                {"utt_pcm": raw_sr04_1, "frame": im_a1_0},
            ],
        }
    )

    # Case A2: SR17 ZH 2-turn mic check greeting (`<function=reply>`) -> Dark Mode GUI command (`<function=computer_use>`)
    env_a2 = RealDesktopEnv20(width=1280, height=720)
    im_a2_0 = env_a2.reset("browser_app", {"browser_tab": "settings", "settings_section": "appearance"})
    raw_sr17_0, _ = load_utt_wav_16k("skydive:SR17:t0")
    raw_sr17_1, _ = load_utt_wav_16k("skydive:SR17:t1")
    multi_aud_cases.append(
        {
            "id": "MULTI_AUDIO_SR17_2TURN_ZH_REPLY_THEN_GUI",
            "lang": "zh",
            "turns": [
                {"utt_pcm": raw_sr17_0, "frame": im_a2_0},
                {"utt_pcm": raw_sr17_1, "frame": im_a2_0},
            ],
        }
    )

    # Case A3: SR20 EN 3-turn progressive voice commands + final `<function=reply>` status audit
    env_a3 = RealDesktopEnv20(width=1280, height=720)
    im_a3_0 = env_a3.reset("tracker_app", {})
    env_a3.ticket_title = "Audio bridge v2 rollout"
    im_a3_1 = env_a3.render()
    env_a3.ticket_priority = "High"
    env_a3.ticket_submitted = True
    im_a3_2 = env_a3.render()
    raw_sr20_0, _ = load_utt_wav_16k("skydive:SR20:t0")
    raw_sr20_1, _ = load_utt_wav_16k("skydive:SR20:t1")
    raw_sr20_2, _ = load_utt_wav_16k("skydive:SR20:t2")
    multi_aud_cases.append(
        {
            "id": "MULTI_AUDIO_SR20_3TURN_EN_FORM_AND_AUDIT",
            "lang": "en",
            "turns": [
                {"utt_pcm": raw_sr20_0, "frame": im_a3_0},
                {"utt_pcm": raw_sr20_1, "frame": im_a3_1},
                {"utt_pcm": raw_sr20_2, "frame": im_a3_2},
            ],
        }
    )

    return {
        "trajectories": traj_cases,
        "multi_image": multi_img_cases,
        "multi_audio": multi_aud_cases,
    }


def extract_action_and_px(parsed: Dict[str, Any]) -> Tuple[str, Optional[Tuple[float, float]]]:
    fn = str(parsed.get("tool_name") or parsed.get("function") or "")
    if fn == "reply":
        return "reply", None
    args = parsed.get("arguments") if isinstance(parsed.get("arguments"), dict) else parsed
    act = str(parsed.get("action_type") or args.get("action") or parsed.get("action") or fn or "none")
    px = parsed.get("pixel_coordinate") or args.get("pixel_coordinate")
    coord = args.get("coordinate") or parsed.get("coordinate")
    if isinstance(px, (list, tuple)) and len(px) >= 2:
        return act, (float(px[0]), float(px[1]))
    if isinstance(coord, (list, tuple)) and len(coord) >= 2:
        return act, (float(coord[0]) / 1000.0 * 1280.0, float(coord[1]) / 1000.0 * 720.0)
    return act, None


@torch.no_grad()
def run_all_suites_rank0(
    harness: LiveHarness,
    last_pre_decode_probe: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
) -> Dict[str, Any]:
    import base64

    suites = build_parity_cases()
    results: Dict[str, List[Dict[str, Any]]] = {"trajectories": [], "multi_image": [], "multi_audio": []}

    def _pop_probed_logits() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert last_pre_decode_probe[0] is not None
        return last_pre_decode_probe[0]

    # --- 1. Multi-Step GUI Trajectories ---
    for tc in suites["trajectories"]:
        sid = f"parity_{tc['id']}"
        harness.create_session(
            session_id=sid,
            screen_w=1280,
            screen_h=720,
            image_max=24,
            fold_size=16,
            thinking_mode="non-thinking",
            enable_reply_tool=True,
            lang=tc["lang"],
        )
        steps_out: List[Dict[str, Any]] = []
        for idx, im in enumerate(tc["frames"]):
            b64_pcm = base64.b64encode(tc["utt_pcm"]).decode("ascii") if idx == 0 else None
            out = harness.step_live(
                session_id=sid,
                screenshot=im,
                frame_id=f"f_{idx}",
                pcm16_16k_b64=b64_pcm,
                lang=tc["lang"],
                max_new_tokens=256,
                thinking_mode="non-thinking",
                enable_reply_tool=True,
            )
            sub_l, top_i, top_v = _pop_probed_logits()
            harness.flush_pending_session_commit(sid)
            act, px = extract_action_and_px(out["parsed"])
            steps_out.append(
                {
                    "step": idx,
                    "raw_output": out["raw_output"],
                    "action": act,
                    "pixel_xy": px,
                    "gen_tokens": out["gen_tokens"],
                    "pure_decode_tps": out["pure_decode_tps"],
                    "wall_ms": out["server_wall_eot_to_tool_ms"],
                    "sub_logits": sub_l,
                    "top_ids": top_i,
                    "top_vals": top_v,
                }
            )
        results["trajectories"].append({"id": tc["id"], "steps": steps_out})

    # --- 2. Multi-Image Inputs (Dense QSA & Sparse Top-512 QSA) ---
    for mc in suites["multi_image"]:
        sid = f"parity_{mc['id']}"
        harness.create_session(
            session_id=sid,
            screen_w=1280,
            screen_h=720,
            image_max=24,
            fold_size=16,
            thinking_mode="non-thinking",
            enable_reply_tool=True,
            lang=mc["lang"],
        )
        last_out = None
        for idx, im in enumerate(mc["frames"]):
            b64_pcm = base64.b64encode(mc["utt_pcm"]).decode("ascii") if idx == 0 else None
            last_out = harness.step_live(
                session_id=sid,
                screenshot=im,
                frame_id=f"mf_{idx}",
                pcm16_16k_b64=b64_pcm,
                lang=mc["lang"],
                max_new_tokens=192,
                thinking_mode="non-thinking",
                enable_reply_tool=True,
            )
            if idx == len(mc["frames"]) - 1:
                sub_l, top_i, top_v = _pop_probed_logits()
            harness.flush_pending_session_commit(sid)
        assert last_out is not None
        act, px = extract_action_and_px(last_out["parsed"])
        results["multi_image"].append(
            {
                "id": mc["id"],
                "num_images": len(mc["frames"]),
                "context_tokens": last_out.get("context_tokens", 0),
                "raw_output": last_out["raw_output"],
                "action": act,
                "pixel_xy": px,
                "pure_decode_tps": last_out["pure_decode_tps"],
                "wall_ms": last_out["server_wall_eot_to_tool_ms"],
                "sub_logits": sub_l,
                "top_ids": top_i,
                "top_vals": top_v,
            }
        )

    # --- 3. Multi-Audio Inputs (2-Turn & 3-Turn Bilingual Voice) ---
    for ac in suites["multi_audio"]:
        sid = f"parity_{ac['id']}"
        harness.create_session(
            session_id=sid,
            screen_w=1280,
            screen_h=720,
            image_max=24,
            fold_size=16,
            thinking_mode="non-thinking",
            enable_reply_tool=True,
            lang=ac["lang"],
        )
        turns_out: List[Dict[str, Any]] = []
        for tidx, turn in enumerate(ac["turns"]):
            b64_pcm = base64.b64encode(turn["utt_pcm"]).decode("ascii")
            out = harness.step_live(
                session_id=sid,
                screenshot=turn["frame"],
                frame_id=f"af_{tidx}",
                pcm16_16k_b64=b64_pcm,
                lang=ac["lang"],
                max_new_tokens=256,
                thinking_mode="non-thinking",
                enable_reply_tool=True,
            )
            sub_l, top_i, top_v = _pop_probed_logits()
            harness.flush_pending_session_commit(sid)
            act, px = extract_action_and_px(out["parsed"])
            turns_out.append(
                {
                    "turn": tidx,
                    "raw_output": out["raw_output"],
                    "is_reply_tool": bool(out["is_reply_tool"]),
                    "reply_text": out.get("reply_text", ""),
                    "action": act,
                    "pixel_xy": px,
                    "pure_decode_tps": out["pure_decode_tps"],
                    "wall_ms": out["server_wall_eot_to_tool_ms"],
                    "sub_logits": sub_l,
                    "top_ids": top_i,
                    "top_vals": top_v,
                }
            )
        results["multi_audio"].append({"id": ac["id"], "turns": turns_out})

    return results


def compare_records(ref: Dict[str, Any], opt: Dict[str, Any], quant_mode: str) -> Dict[str, Any]:
    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a.float().view(1, -1), b.float().view(1, -1)).item())

    def _tok_char_prefix_sim(s1: str, s2: str) -> float:
        if s1 == s2:
            return 1.0
        n = min(len(s1), len(s2))
        if n == 0:
            return 0.0
        matches = sum(1 for c1, c2 in zip(s1, s2) if c1 == c2)
        return matches / float(max(len(s1), len(s2)))

    # 1. Trajectories
    traj_details = []
    traj_act_matches = 0
    traj_total_steps = 0
    traj_px_l1s: List[float] = []
    traj_cos_list: List[float] = []
    traj_top1_matches = 0
    for r_case, o_case in zip(ref["trajectories"], opt["trajectories"]):
        for rs, os_ in zip(r_case["steps"], o_case["steps"]):
            traj_total_steps += 1
            act_ok = rs["action"] == os_["action"]
            traj_act_matches += int(act_ok)
            top1_ok = int(rs["top_ids"][0].item()) == int(os_["top_ids"][0].item())
            traj_top1_matches += int(top1_ok)
            c = _cos(rs["sub_logits"], os_["sub_logits"])
            traj_cos_list.append(c)
            px_err = None
            if rs["pixel_xy"] is not None and os_["pixel_xy"] is not None:
                px_err = abs(rs["pixel_xy"][0] - os_["pixel_xy"][0]) + abs(
                    rs["pixel_xy"][1] - os_["pixel_xy"][1]
                )
                traj_px_l1s.append(px_err)
            traj_details.append(
                {
                    "case": r_case["id"],
                    "step": rs["step"],
                    "bf16_action": rs["action"],
                    "opt_action": os_["action"],
                    "action_exact_match": act_ok,
                    "pixel_l1_error_px": round(px_err, 2) if px_err is not None else 0.0,
                    "logit_cosine_sim": round(c, 6),
                    "top1_logit_match": top1_ok,
                    "text_similarity": round(
                        _tok_char_prefix_sim(rs["raw_output"], os_["raw_output"]), 4
                    ),
                    "bf16_output": rs["raw_output"],
                    "opt_output": os_["raw_output"],
                    "opt_pure_decode_tps": os_["pure_decode_tps"],
                }
            )

    # 2. Multi-image
    mimg_details = []
    mimg_act_matches = 0
    mimg_cos_list: List[float] = []
    mimg_px_l1s: List[float] = []
    for rc, oc in zip(ref["multi_image"], opt["multi_image"]):
        act_ok = rc["action"] == oc["action"]
        mimg_act_matches += int(act_ok)
        c = _cos(rc["sub_logits"], oc["sub_logits"])
        mimg_cos_list.append(c)
        px_err = 0.0
        if rc["pixel_xy"] is not None and oc["pixel_xy"] is not None:
            px_err = abs(rc["pixel_xy"][0] - oc["pixel_xy"][0]) + abs(
                rc["pixel_xy"][1] - oc["pixel_xy"][1]
            )
            mimg_px_l1s.append(px_err)
        mimg_details.append(
            {
                "case": rc["id"],
                "num_images": rc["num_images"],
                "context_tokens": oc["context_tokens"],
                "bf16_action": rc["action"],
                "opt_action": oc["action"],
                "action_exact_match": act_ok,
                "pixel_l1_error_px": round(px_err, 2),
                "logit_cosine_sim": round(c, 6),
                "top1_logit_match": int(rc["top_ids"][0].item()) == int(oc["top_ids"][0].item()),
                "bf16_output": rc["raw_output"],
                "opt_output": oc["raw_output"],
                "opt_pure_decode_tps": oc["pure_decode_tps"],
            }
        )

    # 3. Multi-audio
    maud_details = []
    maud_route_matches = 0
    maud_total_turns = 0
    maud_cos_list: List[float] = []
    for rc, oc in zip(ref["multi_audio"], opt["multi_audio"]):
        for rt, ot in zip(rc["turns"], oc["turns"]):
            maud_total_turns += 1
            route_ok = (rt["is_reply_tool"] == ot["is_reply_tool"]) and (rt["action"] == ot["action"])
            maud_route_matches += int(route_ok)
            c = _cos(rt["sub_logits"], ot["sub_logits"])
            maud_cos_list.append(c)
            maud_details.append(
                {
                    "case": rc["id"],
                    "turn": rt["turn"],
                    "bf16_action": rt["action"],
                    "opt_action": ot["action"],
                    "routing_exact_match": route_ok,
                    "logit_cosine_sim": round(c, 6),
                    "top1_logit_match": int(rt["top_ids"][0].item()) == int(ot["top_ids"][0].item()),
                    "text_similarity": round(_tok_char_prefix_sim(rt["raw_output"], ot["raw_output"]), 4),
                    "bf16_output": rt["raw_output"],
                    "opt_output": ot["raw_output"],
                    "opt_pure_decode_tps": ot["pure_decode_tps"],
                }
            )

    all_cos = traj_cos_list + mimg_cos_list + maud_cos_list
    return {
        "quant_mode": quant_mode,
        "summary": {
            "overall_mean_logit_cosine_sim": round(float(np.mean(all_cos)), 6),
            "overall_min_logit_cosine_sim": round(float(np.min(all_cos)), 6),
            "trajectory_action_exact_match_rate": f"{traj_act_matches}/{traj_total_steps} ({100.0 * traj_act_matches / max(1, traj_total_steps):.1f}%)",
            "trajectory_mean_coord_l1_px": round(float(np.mean(traj_px_l1s)) if traj_px_l1s else 0.0, 2),
            "trajectory_top1_logit_agreement": f"{traj_top1_matches}/{traj_total_steps} ({100.0 * traj_top1_matches / max(1, traj_total_steps):.1f}%)",
            "multi_image_action_exact_match_rate": f"{mimg_act_matches}/{len(mimg_details)} ({100.0 * mimg_act_matches / max(1, len(mimg_details)):.1f}%)",
            "multi_image_mean_logit_cosine_sim": round(float(np.mean(mimg_cos_list)), 6),
            "multi_image_mean_coord_l1_px": round(float(np.mean(mimg_px_l1s)) if mimg_px_l1s else 0.0, 2),
            "multi_audio_routing_exact_match_rate": f"{maud_route_matches}/{maud_total_turns} ({100.0 * maud_route_matches / max(1, maud_total_turns):.1f}%)",
            "multi_audio_mean_logit_cosine_sim": round(float(np.mean(maud_cos_list)), 6),
        },
        "trajectories": traj_details,
        "multi_image": mimg_details,
        "multi_audio": maud_details,
    }


def main() -> None:
    global WAV_DIRS
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_paths(ap)
    ap.add_argument("--mode", choices=("record", "compare"), required=True)
    ap.add_argument("--mtp-draft-k", type=int, choices=range(1, 12), default=9)
    ap.add_argument("--max-seq-len", type=int, default=32768)
    ap.add_argument("--out", type=Path, default=Path("runs/bf16-reference.pt"))
    ap.add_argument("--ref", type=Path, default=Path("runs/bf16-reference.pt"))
    ap.add_argument("--report", type=Path, default=Path("runs/parity.json"))
    ap.add_argument("--quant", choices=("bf16", "int8", "int4", "hybrid"))
    ap.add_argument("--wav-dir", type=Path, default=DEFAULT_AUDIO)
    ap.add_argument(
        "--check", action="store_true", help="Check model paths and build simulator cases on CPU only"
    )
    args = ap.parse_args()
    WAV_DIRS = [args.wav_dir]
    resolve_paths(args)
    quant = (
        args.quant or os.environ.get("QWEN4_MOE_QUANT") or ("bf16" if args.mode == "record" else "hybrid")
    )
    if quant not in ("bf16", "int8", "int4", "hybrid") or (args.mode == "record" and quant != "bf16"):
        ap.error("Use bf16 to record a reference")
    os.environ["QWEN4_MOE_QUANT"] = quant
    if not 4096 <= args.max_seq_len <= 1048576 or args.max_seq_len % 4:
        ap.error("Use --max-seq-len 4096..1048576 divisible by four")
    from safetensors import SafetensorError

    try:
        check_paths(args)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, SafetensorError) as exc:
        ap.error(str(exc))
    if args.mode == "compare" and not args.ref.is_file():
        ap.error("Create --ref using --mode record first.")
    if args.check:
        cases = build_parity_cases()
        print("Checked simulated cases", {k: len(v) for k, v in cases.items()})
        return
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        ap.error("Run under torchrun --nproc-per-node=2")

    dist.init_process_group(backend="nccl")
    tp_rank = dist.get_rank()
    tp_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", tp_rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    harness = LiveHarness(
        ckpt_path=args.ckpt,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_group=dist.group.WORLD,
        device=device,
        thinker_dir=args.thinker_dir,
        streaming_aut=args.streaming_aut,
        cam_weights=args.cam_weights,
        qwen4_dir=args.qwen4_dir,
        mtp_draft_k=args.mtp_draft_k,
        max_seq_len=args.max_seq_len,
        protocol="v3",
        enable_p2p=True,
    )

    # Lockstep hook across BOTH Rank 0 and Rank 1 right at entry of `engine.decode_live_speculative`:
    # probes exact full-vocabulary post-prefill logits before speculative decode mutates SLOT_LIVE!
    last_pre_decode_probe: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = [None]
    force_t1_ref = bool(args.mode == "record")
    orig_decode_live = harness.engine.decode_live_speculative

    @torch.no_grad()
    def _hooked_decode_live(*d_args: Any, **d_kwargs: Any):
        probe = capture_live_slot_top_logits(harness)
        if tp_rank == 0:
            last_pre_decode_probe[0] = probe
        if force_t1_ref:
            d_kwargs["t1_reference"] = True
        return orig_decode_live(*d_args, **d_kwargs)

    harness.engine.decode_live_speculative = _hooked_decode_live  # type: ignore[method-assign]

    if tp_rank > 0:
        harness.run_worker_daemon_rank1()
        torch.cuda.synchronize(device)
        dist.barrier()
        os._exit(0)

    quant_mode = os.environ.get("QWEN4_MOE_QUANT", "bf16")
    print(
        f"[ParityVerifier] Running suites under QWEN4_MOE_QUANT={quant_mode} (mode={args.mode})...",
        flush=True,
    )
    rec = run_all_suites_rank0(harness, last_pre_decode_probe)
    harness._cmd_buf.zero_()
    harness._cmd_buf[0] = CMD_SHUTDOWN
    dist.broadcast(harness._cmd_buf, src=0, group=harness.tp_group)

    if args.mode == "record":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(rec, args.out)
        print(f"[ParityVerifier] Saved BF16 reference records to {args.out}", flush=True)
    else:
        ref = torch.load(args.ref, map_location="cpu", weights_only=True)
        rep = compare_records(ref, rec, quant_mode=quant_mode)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(rep["summary"], ensure_ascii=False, indent=2), flush=True)
        print(f"[ParityVerifier] Saved full parity report to {args.report}", flush=True)

    torch.cuda.synchronize(device)
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
