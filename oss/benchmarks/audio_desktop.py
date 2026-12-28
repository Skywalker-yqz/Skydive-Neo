"""Time the OSS voice client with bilingual simulator tasks, image folding and long contexts."""

from __future__ import annotations
import argparse
import math
from urllib.parse import urlsplit
import base64
import io
import json
import os
import socket
import statistics
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx
from PIL import Image

HERE = Path(__file__).resolve().parent
SIMULATOR = HERE.parents[1] / "internal" / "benchmarks"
sys.path.append(str(SIMULATOR))
DEFAULT_AUDIO = SIMULATOR / "assets" / "skydive_real20_wavs"

from build_skydive_real_20 import RealDesktopEnv20

WAV_DIR = DEFAULT_AUDIO
SAMPLES = (
    "skydive:SR01:t0",
    "skydive:SR17:t0",
    "skydive:SR17:t1",
    "skydive:SR20:t0",
    "skydive:SR20:t1",
    "skydive:SR20:t2",
    "skydive:SR18:t0",
    "skydive:SR09:t0",
    "skydive:SR09:t1",
    "skydive:SR09:t2",
    "skydive:SR06:t0",
)


def make_nodelay_client(base_url: str) -> httpx.Client:
    transport = httpx.HTTPTransport(
        retries=0, socket_options=[(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)]
    )
    return httpx.Client(base_url=base_url, timeout=90.0, trust_env=False, transport=transport)


def load_local_wav_pcm16(utt_id: str) -> Tuple[bytes, float]:
    fname = utt_id.replace(":", "__") + ".wav"
    p = WAV_DIR / fname
    if not p.is_file():
        raise FileNotFoundError(f"Missing local evaluation WAV: {p}")
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        if sr != 16000 or wf.getnchannels() != 1 or wf.getsampwidth() != 2 or not wf.getnframes():
            raise ValueError(f"Expected mono 16 kHz PCM16 in {p}")
        pcm = wf.readframes(wf.getnframes())
    return pcm, (len(pcm) / 2.0) / 16000.0


def pil_to_jpeg(im: Image.Image, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def apply_gui_action(env: RealDesktopEnv20, parsed: Dict[str, Any]) -> str:
    fn = str(parsed.get("tool_name") or parsed.get("function") or "")
    if fn == "reply":
        return "reply"
    args = parsed.get("arguments") if isinstance(parsed.get("arguments"), dict) else parsed
    act = str(parsed.get("action_type") or args.get("action") or parsed.get("action") or "")
    if act in ("terminate", "finish", "done"):
        return "terminate"
    _, effect = env.step_action(parsed)
    return f"{act} ({effect})"


def stream_voice_turn(
    client: httpx.Client,
    *,
    sid: str,
    jpg_bytes: bytes,
    pcm_bytes: bytes,
    lang: str,
    turn_tag: str,
    thinking_mode: str = "non-thinking",
    thinking_effort: str = "low",
    thinking_budget: int = 96,
) -> Tuple[Dict[str, Any], float]:
    fid = f"f_{turn_tag}"
    client.post(
        "/v1/duplex/pre_encode_screen",
        json={
            "session_id": sid,
            "frame_id": fid,
            "screenshot": base64.b64encode(jpg_bytes).decode("ascii"),
        },
    ).raise_for_status()

    st_id = f"st_{turn_tag}"
    acked = 0
    first_b, step_b, min_tail = 16000, 23040, 8000
    if len(pcm_bytes) > first_b + min_tail:
        end_b = first_b
        while end_b <= len(pcm_bytes) - min_tail:
            delta = pcm_bytes[acked:end_b]
            resp_ps = client.post(
                "/v1/duplex/pre_stream_audio",
                json={
                    "session_id": sid,
                    "stream_id": st_id,
                    "pcm16_delta_b64": base64.b64encode(delta).decode("ascii"),
                    "offset_bytes": acked,
                    "lang": lang,
                },
            ).raise_for_status().json()
            acked = int(resp_ps.get("acked_bytes", end_b))
            end_b += step_b

    t0 = time.perf_counter()
    resp = client.post(
        "/v1/duplex/step_live",
        json={
            "session_id": sid,
            "frame_id": fid,
            "stream_id": st_id if acked > 0 else "",
            "pcm16_delta_b64": base64.b64encode(pcm_bytes[acked:]).decode("ascii"),
            "pcm16_offset_bytes": acked,
            "pcm16_16k_b64": base64.b64encode(pcm_bytes).decode("ascii"),
            "lang": lang,
            "max_new_tokens": 512,
            "temperature": 0.0,
            "thinking_mode": thinking_mode,
            "thinking_effort": thinking_effort,
            "thinking_budget": thinking_budget,
            "enable_reply_tool": True,
            "disable_wait_tool": False,
        },
    )
    resp.raise_for_status()
    out = resp.json()
    rtt_ms = (time.perf_counter() - t0) * 1000.0
    return out, rtt_ms


def step_react_binary(
    client: httpx.Client,
    *,
    sid: str,
    jpg_bytes: bytes,
    frame_id: str,
    lang: str = "zh",
    thinking_mode: str = "non-thinking",
) -> Tuple[Dict[str, Any], float]:
    t0 = time.perf_counter()
    resp = client.post(
        "/v1/duplex/step_live_bin",
        content=jpg_bytes,
        headers={
            "Content-Type": "image/jpeg",
            "X-Session-Id": sid,
            "X-Frame-Id": frame_id,
            "X-Lang": lang,
            "X-Max-New-Tokens": "256",
            "X-Thinking-Mode": thinking_mode,
            "X-Thinking-Effort": "low",
            "X-Thinking-Budget": "96",
            "X-Disable-Wait-Tool": "0",
            "X-Enable-Reply-Tool": "1",
        },
    )
    resp.raise_for_status()
    out = resp.json()
    rtt_ms = (time.perf_counter() - t0) * 1000.0
    return out, rtt_ms


def main() -> None:
    global WAV_DIR
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument(
        "--url", "--server-url", default=os.environ.get("SKYDIVE_SERVER_URL", "http://127.0.0.1:18710")
    )
    ap.add_argument("--wav-dir", type=Path, default=DEFAULT_AUDIO)
    ap.add_argument("--report", type=Path, default=Path("runs/audio-desktop.json"))
    ap.add_argument("--decode-target", type=float, default=600.0, help="Tokens per second")
    ap.add_argument("--react-ms", type=float, default=350.0)
    ap.add_argument("--fold-ms", type=float, default=500.0)
    ap.add_argument("--compress-ms", type=float, default=500.0)
    ap.add_argument("--check", action="store_true", help="Only load local fixtures. Sends no requests.")
    args = ap.parse_args()
    endpoint = urlsplit(args.url)
    try:
        if (
            endpoint.scheme != "http"
            or endpoint.hostname != "127.0.0.1"
            or not endpoint.port
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.path not in ("", "/")
            or endpoint.query
            or endpoint.fragment
        ):
            ap.error("Use an SSH tunnel and http://127.0.0.1:PORT")
    except ValueError as exc:
        ap.error(str(exc))
    if not all(
        math.isfinite(v) and v > 0
        for v in (args.decode_target, args.react_ms, args.fold_ms, args.compress_ms)
    ):
        ap.error("Targets must be finite and positive")
    WAV_DIR = args.wav_dir
    if args.check:
        for sample in SAMPLES:
            load_local_wav_pcm16(sample)
        env = RealDesktopEnv20(width=1280, height=720)
        if not pil_to_jpeg(env.reset("browser_app", {"portal_site": "Baidu"})):
            raise ValueError("Missing JPEG")
        print(f"Checked {len(SAMPLES)} audio clips and a simulated screen")
        return
    with make_nodelay_client(args.url) as client:
        run(client, args)


def run(client, args):
    health = client.get("/health").raise_for_status().json()
    if health.get("architecture") != "Skydive-Neo-OSS" or not health.get("ready"):
        raise RuntimeError("Select a ready Skydive-Neo-OSS server")
    print(f"Connected to {args.url}")
    print(f"Architecture {health['architecture']}, context {health.get('max_seq_len')}")

    react_rtts_ms: List[float] = []
    react_server_ms: List[float] = []
    all_decode_tps: List[float] = []
    audio_task_results: List[Dict[str, Any]] = []

    # =========================================================================
    # Bilingual spoken tasks and step latency
    # =========================================================================
    print("\n--- [1/4] Local Real Audio Tasks (ZH & EN Multi-Turn WAVs) + ReAct Latency ---")

    # Task 1A: SR01 (ZH) Bilibili site switch + search query + click Search
    env_sr01 = RealDesktopEnv20(width=1280, height=720)
    im = env_sr01.reset("browser_app", {"portal_site": "Baidu"})
    pcm_sr01, dur_sr01 = load_local_wav_pcm16("skydive:SR01:t0")
    sid_sr01 = f"local_sr01_{int(time.time())}"
    client.post(
        "/v1/duplex/reset",
        json={
            "session_id": sid_sr01,
            "screen_w": 1280,
            "screen_h": 720,
            "image_max": 24,
            "fold_size": 16,
            "thinking_mode": "non-thinking",
            "enable_reply_tool": True,
            "lang": "zh",
        },
    ).raise_for_status()

    out0, voice_rtt0 = stream_voice_turn(
        client, sid=sid_sr01, jpg_bytes=pil_to_jpeg(im), pcm_bytes=pcm_sr01, lang="zh", turn_tag="sr01_t0"
    )
    if out0.get("gen_tokens", 0) >= 12:
        all_decode_tps.append(float(out0["pure_decode_tps"]))
    act = apply_gui_action(env_sr01, out0["parsed"])
    sr01_steps = [
        {
            "step": 0,
            "kind": "voice_eot",
            "rtt_ms": round(voice_rtt0, 2),
            "server_ms": out0["server_wall_eot_to_tool_ms"],
            "tps": out0["pure_decode_tps"],
            "action": act,
            "raw": out0["raw_output"],
        }
    ]

    for s_i in range(1, 6):
        if act == "terminate" or (
            env_sr01.last_search_site == "Bilibili" and len(env_sr01.last_search_query) > 0
        ):
            break
        im = env_sr01.render()
        out_s, rtt_s = step_react_binary(
            client, sid=sid_sr01, jpg_bytes=pil_to_jpeg(im), frame_id=f"sr01_s{s_i}", lang="zh"
        )
        react_rtts_ms.append(rtt_s)
        react_server_ms.append(float(out_s["server_wall_eot_to_tool_ms"]))
        if out_s.get("gen_tokens", 0) >= 12:
            all_decode_tps.append(float(out_s["pure_decode_tps"]))
        act = apply_gui_action(env_sr01, out_s["parsed"])
        sr01_steps.append(
            {
                "step": s_i,
                "kind": "react_bin",
                "rtt_ms": round(rtt_s, 2),
                "server_ms": out_s["server_wall_eot_to_tool_ms"],
                "tps": out_s["pure_decode_tps"],
                "action": act,
                "raw": out_s["raw_output"],
            }
        )
        if out_s.get("is_reply_tool") and not out_s.get("should_continue_gui", True):
            break
    audio_task_results.append(
        {
            "task": "SR01_ZH_bilibili_search",
            "audio_dur_s": round(dur_sr01, 2),
            "portal_site": env_sr01.portal_site,
            "last_search_site": env_sr01.last_search_site,
            "last_search_query": env_sr01.last_search_query,
            "goal_passed": env_sr01.last_search_site == "Bilibili"
            and len(env_sr01.last_search_query) > 0,
            "steps": sr01_steps,
        }
    )

    # Task 1B: SR17 (ZH 2-Turn Multi-Audio: Mic-Check Greeting `<function=reply>` -> Dark Mode Toggle & Apply)
    env_sr17 = RealDesktopEnv20(width=1280, height=720)
    im17 = env_sr17.reset("browser_app", {"browser_tab": "settings", "settings_section": "appearance"})
    pcm17_0, dur17_0 = load_local_wav_pcm16("skydive:SR17:t0")
    pcm17_1, dur17_1 = load_local_wav_pcm16("skydive:SR17:t1")
    sid_sr17 = f"local_sr17_{int(time.time())}"
    client.post(
        "/v1/duplex/reset",
        json={
            "session_id": sid_sr17,
            "screen_w": 1280,
            "screen_h": 720,
            "image_max": 24,
            "fold_size": 16,
            "thinking_mode": "non-thinking",
            "enable_reply_tool": True,
            "lang": "zh",
        },
    ).raise_for_status()

    out17_0, rtt17_0 = stream_voice_turn(
        client,
        sid=sid_sr17,
        jpg_bytes=pil_to_jpeg(im17),
        pcm_bytes=pcm17_0,
        lang="zh",
        turn_tag="sr17_t0",
    )
    if out17_0.get("gen_tokens", 0) >= 12:
        all_decode_tps.append(float(out17_0["pure_decode_tps"]))
    out17_1, rtt17_1 = stream_voice_turn(
        client,
        sid=sid_sr17,
        jpg_bytes=pil_to_jpeg(im17),
        pcm_bytes=pcm17_1,
        lang="zh",
        turn_tag="sr17_t1",
    )
    if out17_1.get("gen_tokens", 0) >= 12:
        all_decode_tps.append(float(out17_1["pure_decode_tps"]))
    act17 = apply_gui_action(env_sr17, out17_1["parsed"])
    sr17_steps = [
        {
            "turn": 0,
            "is_reply": out17_0["is_reply_tool"],
            "reply_text": out17_0.get("reply_text", ""),
            "rtt_ms": round(rtt17_0, 2),
            "tps": out17_0["pure_decode_tps"],
        },
        {"turn": 1, "action": act17, "rtt_ms": round(rtt17_1, 2), "tps": out17_1["pure_decode_tps"]},
    ]
    for s_i in range(1, 5):
        if act17 == "terminate" or (env_sr17.dark_mode and env_sr17.settings_applied):
            break
        im17 = env_sr17.render()
        out_s, rtt_s = step_react_binary(
            client, sid=sid_sr17, jpg_bytes=pil_to_jpeg(im17), frame_id=f"sr17_s{s_i}", lang="zh"
        )
        react_rtts_ms.append(rtt_s)
        react_server_ms.append(float(out_s["server_wall_eot_to_tool_ms"]))
        if out_s.get("gen_tokens", 0) >= 12:
            all_decode_tps.append(float(out_s["pure_decode_tps"]))
        act17 = apply_gui_action(env_sr17, out_s["parsed"])
        sr17_steps.append(
            {
                "step": s_i,
                "action": act17,
                "rtt_ms": round(rtt_s, 2),
                "server_ms": out_s["server_wall_eot_to_tool_ms"],
                "tps": out_s["pure_decode_tps"],
            }
        )
        if out_s.get("is_reply_tool") and not out_s.get("should_continue_gui", True):
            break
    audio_task_results.append(
        {
            "task": "SR17_ZH_2turn_reply_then_darkmode",
            "turn0_was_reply_zero_click": bool(out17_0["is_reply_tool"]),
            "dark_mode": env_sr17.dark_mode,
            "settings_applied": env_sr17.settings_applied,
            "goal_passed": bool(out17_0["is_reply_tool"])
            and env_sr17.dark_mode
            and env_sr17.settings_applied,
            "steps": sr17_steps,
        }
    )

    # Task 1C: SR20 (EN 3-Turn Multi-Audio: Type Ticket Title -> Set High Priority & Submit -> Final Voice Reply Audit)
    env_sr20 = RealDesktopEnv20(width=1280, height=720)
    im20 = env_sr20.reset("tracker_app", {})
    pcm20_0, _ = load_local_wav_pcm16("skydive:SR20:t0")
    pcm20_1, _ = load_local_wav_pcm16("skydive:SR20:t1")
    pcm20_2, _ = load_local_wav_pcm16("skydive:SR20:t2")
    sid_sr20 = f"local_sr20_{int(time.time())}"
    client.post(
        "/v1/duplex/reset",
        json={
            "session_id": sid_sr20,
            "screen_w": 1280,
            "screen_h": 720,
            "image_max": 24,
            "fold_size": 16,
            "thinking_mode": "non-thinking",
            "enable_reply_tool": True,
            "lang": "en",
        },
    ).raise_for_status()

    # Turn 0
    out20_0, rtt20_0 = stream_voice_turn(
        client,
        sid=sid_sr20,
        jpg_bytes=pil_to_jpeg(im20),
        pcm_bytes=pcm20_0,
        lang="en",
        turn_tag="sr20_t0",
    )
    all_decode_tps.append(float(out20_0["pure_decode_tps"]))
    act20 = apply_gui_action(env_sr20, out20_0["parsed"])
    for s_i in range(1, 5):
        if "audio bridge v2 rollout" in env_sr20.ticket_title.lower() or act20 == "terminate":
            break
        im20 = env_sr20.render()
        out_s, rtt_s = step_react_binary(
            client, sid=sid_sr20, jpg_bytes=pil_to_jpeg(im20), frame_id=f"sr20_t0_s{s_i}", lang="en"
        )
        react_rtts_ms.append(rtt_s)
        react_server_ms.append(float(out_s["server_wall_eot_to_tool_ms"]))
        all_decode_tps.append(float(out_s["pure_decode_tps"]))
        act20 = apply_gui_action(env_sr20, out_s["parsed"])

    # Turn 1
    im20 = env_sr20.render()
    out20_1, rtt20_1 = stream_voice_turn(
        client,
        sid=sid_sr20,
        jpg_bytes=pil_to_jpeg(im20),
        pcm_bytes=pcm20_1,
        lang="en",
        turn_tag="sr20_t1",
    )
    all_decode_tps.append(float(out20_1["pure_decode_tps"]))
    act20 = apply_gui_action(env_sr20, out20_1["parsed"])
    for s_i in range(1, 5):
        if env_sr20.ticket_submitted or act20 == "terminate":
            break
        im20 = env_sr20.render()
        out_s, rtt_s = step_react_binary(
            client, sid=sid_sr20, jpg_bytes=pil_to_jpeg(im20), frame_id=f"sr20_t1_s{s_i}", lang="en"
        )
        react_rtts_ms.append(rtt_s)
        react_server_ms.append(float(out_s["server_wall_eot_to_tool_ms"]))
        all_decode_tps.append(float(out_s["pure_decode_tps"]))
        act20 = apply_gui_action(env_sr20, out_s["parsed"])

    # Turn 2 (Spoken confirmation `<function=reply>`)
    im20 = env_sr20.render()
    out20_2, rtt20_2 = stream_voice_turn(
        client,
        sid=sid_sr20,
        jpg_bytes=pil_to_jpeg(im20),
        pcm_bytes=pcm20_2,
        lang="en",
        turn_tag="sr20_t2",
    )
    all_decode_tps.append(float(out20_2["pure_decode_tps"]))
    rep20_low = str(out20_2.get("reply_text") or out20_2.get("raw_output") or "").lower()
    audio_task_results.append(
        {
            "task": "SR20_EN_3turn_form_and_audit_reply",
            "ticket_title": env_sr20.ticket_title,
            "ticket_priority": env_sr20.ticket_priority,
            "ticket_submitted": env_sr20.ticket_submitted,
            "final_turn_is_reply": bool(out20_2["is_reply_tool"]),
            "final_reply_text": out20_2.get("reply_text", ""),
            "goal_passed": env_sr20.ticket_submitted
            and env_sr20.ticket_priority == "High"
            and ("high" in rep20_low),
        }
    )

    for ar in audio_task_results:
        print(f"  [AudioTask] {ar['task']}: goal_passed={ar['goal_passed']}")

    # =========================================================================
    # TEST 3: Multi-Image Visual Folding E2E latency (Warm & Cold!)
    # =========================================================================
    print("\n--- [2/4] Multi-Image Visual Folding E2E Latency ---")
    env_fold = RealDesktopEnv20(width=1280, height=720)
    im_f = env_fold.reset("photo_studio", {"resize_preset": "480p"})
    pcm_f, _ = load_local_wav_pcm16("skydive:SR18:t0")
    sid_fold = f"local_fold_{int(time.time())}"
    client.post(
        "/v1/duplex/reset",
        json={
            "session_id": sid_fold,
            "screen_w": 1280,
            "screen_h": 720,
            "image_max": 6,
            "fold_size": 4,
            "thinking_mode": "non-thinking",
            "enable_reply_tool": True,
            "lang": "en",
        },
    ).raise_for_status()

    out_f0, _ = stream_voice_turn(
        client, sid=sid_fold, jpg_bytes=pil_to_jpeg(im_f), pcm_bytes=pcm_f, lang="en", turn_tag="fold_t0"
    )
    warm_fold_rtt_ms = None
    warm_fold_server_ms = None
    for idx in range(1, 8):
        # Slightly mutate visual state each frame so unchanged-screen detector sees genuine new GUI frames
        env_fold.photo_tab = "resize" if (idx % 2 == 1) else "filters"
        env_fold.resize_preset = ["480p", "720p", "1080p"][idx % 3]
        env_fold.applied_filter = ["None", "Sepia", "Venetian Blinds"][idx % 3]
        im_f = env_fold.render()
        # Give background commit/prefold 120ms between human GUI steps (realistic CGEvent execution interval)
        time.sleep(0.12)
        out_fi, rtt_fi = step_react_binary(
            client, sid=sid_fold, jpg_bytes=pil_to_jpeg(im_f), frame_id=f"fold_s{idx}", lang="en"
        )
        if out_fi.get("folded_this_step"):
            warm_fold_rtt_ms = rtt_fi
            warm_fold_server_ms = float(out_fi["server_wall_eot_to_tool_ms"])
            print(
                f"  [Warm Pre-Folded Multi-Image Fold] step={idx} folded_images={out_fi['total_folded_images']} "
                f"server_ms={warm_fold_server_ms:.1f}ms client_e2e_rtt={warm_fold_rtt_ms:.1f}ms"
            )
            break

    # Cold Synchronous Packed Multi-Image Fold (invalidate `_prefolded_slot` via dynamic `/v1/duplex/config`)
    sid_cfold = f"local_cold_fold_{int(time.time())}"
    client.post(
        "/v1/duplex/reset",
        json={
            "session_id": sid_cfold,
            "screen_w": 1280,
            "screen_h": 720,
            "image_max": 12,
            "fold_size": 6,
            "thinking_mode": "non-thinking",
            "enable_reply_tool": True,
            "lang": "en",
        },
    ).raise_for_status()
    im_cf = env_fold.reset("photo_studio", {"resize_preset": "480p"})
    stream_voice_turn(
        client,
        sid=sid_cfold,
        jpg_bytes=pil_to_jpeg(im_cf),
        pcm_bytes=pcm_f,
        lang="en",
        turn_tag="cfold_t0",
    )
    for idx in range(1, 8):
        env_fold.photo_tab = "resize" if (idx % 2 == 1) else "filters"
        env_fold.resize_preset = ["480p", "720p", "1080p"][idx % 3]
        im_cf = env_fold.render()
        step_react_binary(
            client, sid=sid_cfold, jpg_bytes=pil_to_jpeg(im_cf), frame_id=f"cfold_pre_{idx}", lang="en"
        )
    # Dynamically tighten `image_max` from 12 -> 4 (`fold_size=6`) so next step MUST fold 6 images cold & synchronously!
    client.post(
        "/v1/duplex/config", json={"session_id": sid_cfold, "image_max": 4, "fold_size": 6}
    ).raise_for_status()
    env_fold.applied_filter = "Sepia"
    im_cf = env_fold.render()
    out_cfold, cold_fold_rtt_ms = step_react_binary(
        client, sid=sid_cfold, jpg_bytes=pil_to_jpeg(im_cf), frame_id="cfold_trigger", lang="en"
    )
    cold_fold_server_ms = float(out_cfold["server_wall_eot_to_tool_ms"])
    assert out_cfold.get("folded_this_step"), (
        f"Expected cold synchronous fold to trigger! Got: {out_cfold}"
    )
    print(
        f"  [Cold Packed Multi-Image Fold (6 imgs)] folded_images={out_cfold['total_folded_images']} "
        f"server_ms={cold_fold_server_ms:.1f}ms client_e2e_rtt={cold_fold_rtt_ms:.1f}ms"
    )

    # =========================================================================
    # TEST 4: Long-Context Rule Compression E2E latency
    # =========================================================================
    print("\n--- [3/4] Long-Context Rule Compression E2E Latency (24 Tool Rounds + 3 Voice Turns) ---")
    sid_comp = f"local_compress_{int(time.time())}"
    client.post(
        "/v1/duplex/reset",
        json={
            "session_id": sid_comp,
            "screen_w": 1280,
            "screen_h": 720,
            "image_max": 12,
            "fold_size": 8,
            "thinking_mode": "non-thinking",
            "enable_reply_tool": True,
            "lang": "zh",
            "compress_threshold_ratio": 0.85,
            "keep_recent_tool_rounds": 20,
        },
    ).raise_for_status()

    env_c = RealDesktopEnv20(width=1280, height=720)
    im_c = env_c.reset("browser_app", {"portal_site": "Baidu"})
    pcm_c0, _ = load_local_wav_pcm16("skydive:SR09:t0")
    pcm_c1, _ = load_local_wav_pcm16("skydive:SR09:t1")
    pcm_c2, _ = load_local_wav_pcm16("skydive:SR09:t2")

    stream_voice_turn(
        client, sid=sid_comp, jpg_bytes=pil_to_jpeg(im_c), pcm_bytes=pcm_c0, lang="zh", turn_tag="comp_t0"
    )
    last_ctx_tokens = 0
    for r_i in range(1, 24):
        if r_i == 8:
            im_c = env_c.render()
            stream_voice_turn(
                client,
                sid=sid_comp,
                jpg_bytes=pil_to_jpeg(im_c),
                pcm_bytes=pcm_c1,
                lang="zh",
                turn_tag="comp_t1",
            )
        elif r_i == 16:
            im_c = env_c.render()
            stream_voice_turn(
                client,
                sid=sid_comp,
                jpg_bytes=pil_to_jpeg(im_c),
                pcm_bytes=pcm_c2,
                lang="zh",
                turn_tag="comp_t2",
            )
        else:
            env_c.browser_tab = ["portal", "settings", "api_docs"][r_i % 3]
            env_c.settings_section = ["privacy", "search_engine", "appearance"][r_i % 3]
            im_c = env_c.render()
            out_ci, _ = step_react_binary(
                client, sid=sid_comp, jpg_bytes=pil_to_jpeg(im_c), frame_id=f"comp_s{r_i}", lang="zh"
            )
            last_ctx_tokens = int(out_ci.get("context_tokens", 0))

    # Set compress_threshold_ratio just below current context utilization so the very next live step
    # synchronously runs full `_maybe_rule_compress_over_threshold` (folding Turn-0 + dropping >20 rounds + rebuilding SLOT_LIVE packed)!
    max_seq = int(health.get("max_seq_len", 32768))
    trigger_ratio = max(0.05, min(0.80, (last_ctx_tokens - 128) / float(max_seq)))
    client.post(
        "/v1/duplex/config",
        json={
            "session_id": sid_comp,
            "compress_threshold_ratio": trigger_ratio,
            "keep_recent_tool_rounds": 20,
        },
    ).raise_for_status()

    env_c.browser_tab = "settings"
    env_c.settings_section = "appearance"
    im_c = env_c.render()
    out_comp, compress_rtt_ms = step_react_binary(
        client, sid=sid_comp, jpg_bytes=pil_to_jpeg(im_c), frame_id="comp_trigger", lang="zh"
    )
    compress_server_ms = float(out_comp["server_wall_eot_to_tool_ms"])
    assert (
        out_comp.get("rule_compressed_this_step") or int(out_comp.get("total_rule_compressions", 0)) >= 1
    ), f"Expected rule compression to trigger! Telemetry: {out_comp}"
    print(
        f"  [Long-Context Rule Compression] pre_ctx={last_ctx_tokens} -> post_ctx={out_comp.get('context_tokens')} "
        f"compressions={out_comp.get('total_rule_compressions')} "
        f"server_ms={compress_server_ms:.1f}ms client_e2e_rtt={compress_rtt_ms:.1f}ms"
    )

    # =========================================================================
    # TEST 5: Multi-Line Spoken Python Code Entry + GUI ReAct Decode TPS
    # =========================================================================
    print("\n--- [4/4] Decode Throughput Verification ---")
    sid_tps = f"local_tps_{int(time.time())}"
    client.post(
        "/v1/duplex/reset",
        json={
            "session_id": sid_tps,
            "screen_w": 1280,
            "screen_h": 720,
            "thinking_mode": "non-thinking",
            "enable_reply_tool": True,
            "lang": "en",
        },
    ).raise_for_status()
    env_t = RealDesktopEnv20(width=1280, height=720)
    im_t = env_t.reset("notes_app", {"focused_input": "notes_editor_body"})
    pcm_sr06, _ = load_local_wav_pcm16("skydive:SR06:t0")
    out_tps, _ = stream_voice_turn(
        client,
        sid=sid_tps,
        jpg_bytes=pil_to_jpeg(im_t),
        pcm_bytes=pcm_sr06,
        lang="en",
        turn_tag="sr06_code",
        thinking_mode="non-thinking",
    )
    long_decode_tps = float(out_tps["pure_decode_tps"])
    all_decode_tps.append(long_decode_tps)
    print(
        f"  [Spoken Python Code Entry (SR06)] gen_tokens={out_tps['gen_tokens']} pure_decode_tps={long_decode_tps:.2f} tok/s"
    )

    react_mean_ms = statistics.mean(react_rtts_ms)
    react_p50_ms = statistics.median(react_rtts_ms)
    react_p95_ms = sorted(react_rtts_ms)[min(len(react_rtts_ms) - 1, int(0.95 * len(react_rtts_ms)))]
    react_srv_mean_ms = statistics.mean(react_server_ms)
    peak_tps = max(all_decode_tps)
    mean_tps = statistics.mean(all_decode_tps)

    report = {
        "server_health": {
            k: health.get(k)
            for k in ("architecture", "tp_size", "mtp_draft_k", "max_seq_len", "protocol")
        },
        "sla_verification": {
            "decode_tps": {
                "target": f"> {args.decode_target} tok/s",
                "mean_tps": round(mean_tps, 2),
                "long_gen_tps": round(long_decode_tps, 2),
                "peak_tps": round(peak_tps, 2),
                "passed": max(mean_tps, long_decode_tps) > args.decode_target,
            },
            "react_e2e_ms": {
                "target": f"<= {args.react_ms} ms",
                "num_steps": len(react_rtts_ms),
                "server_mean_ms": round(react_srv_mean_ms, 2),
                "client_rtt_mean_ms": round(react_mean_ms, 2),
                "client_rtt_p50_ms": round(react_p50_ms, 2),
                "client_rtt_p95_ms": round(react_p95_ms, 2),
                "passed": react_mean_ms <= args.react_ms and react_p95_ms <= args.react_ms,
            },
            "multi_image_folding_ms": {
                "target": f"<= {args.fold_ms} ms",
                "warm_prefolded_server_ms": round(warm_fold_server_ms, 2)
                if warm_fold_server_ms is not None
                else None,
                "warm_prefolded_client_rtt_ms": round(warm_fold_rtt_ms, 2)
                if warm_fold_rtt_ms is not None
                else None,
                "cold_packed_server_ms": round(cold_fold_server_ms, 2),
                "cold_packed_client_rtt_ms": round(cold_fold_rtt_ms, 2),
                "passed": (warm_fold_rtt_ms is not None and warm_fold_rtt_ms <= args.fold_ms)
                and (cold_fold_rtt_ms <= args.fold_ms),
            },
            "long_context_compression_ms": {
                "target": f"<= {args.compress_ms} ms",
                "pre_compress_tokens": last_ctx_tokens,
                "post_compress_tokens": out_comp.get("context_tokens"),
                "server_ms": round(compress_server_ms, 2),
                "client_rtt_ms": round(compress_rtt_ms, 2),
                "passed": compress_rtt_ms <= args.compress_ms,
            },
            "local_audio_tasks": {
                "passed_count": sum(1 for r in audio_task_results if r["goal_passed"]),
                "total_count": len(audio_task_results),
                "all_passed": all(r["goal_passed"] for r in audio_task_results),
            },
        },
        "audio_task_details": audio_task_results,
    }

    out_path = args.report
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n================ FINAL LOCAL E2E SLA SUMMARY ================")
    print(json.dumps(report["sla_verification"], ensure_ascii=False, indent=2))
    print(f"Saved report -> {out_path}")

    for k, v in report["sla_verification"].items():
        if not v.get("passed", v.get("all_passed", False)):
            print(f"[SLA WARNING] Check failed: {k} -> {v}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
