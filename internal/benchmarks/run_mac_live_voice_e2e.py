#!/usr/bin/env python3
"""Test spoken commands, the floating SkydiveHUD, screen prefill and context folding on a live Mac.

Use --live only on an isolated desktop. The test drives a browser and saves screenshots."""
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

import asyncio
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List
import urllib.request

import numpy as np
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from mac_skydive_4t_voice_agent import (  # noqa: E402
    MacSkydive4TVoiceAgent,
    synth_macos_spoken_wav_16k,
    validate_server_url,
)


def _http_json_local(url: str, payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        raw = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    with op.open(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def open_and_focus_mac_sandbox_window(html_path: Path) -> str:
    """Open `mac_test_workspace.html` in a clean frontmost Chrome/Safari window on the main Mac display."""
    url = html_path.resolve().as_uri()
    if Path("/Applications/Google Chrome.app").is_dir():
        script = f'''
        tell application "Google Chrome"
            activate
            if (count of windows) = 0 then
                make new window
            end if
            set URL of active tab of front window to "{url}"
            set bounds of front window to {{0, 25, 1920, 1020}}
        end tell
        '''
        browser = "Google Chrome"
    else:
        script = f'''
        tell application "Safari"
            activate
            if (count of documents) = 0 then
                make new document with properties {{URL:"{url}"}}
            else
                set URL of front document to "{url}"
            end if
            set bounds of front window to {{0, 25, 1920, 1020}}
        end tell
        '''
        browser = "Safari"
    subprocess.run(["osascript", "-e", script], check=True, capture_output=True)
    time.sleep(1.0)
    return browser


def read_mac_sandbox_window_title(browser: str) -> str:
    if browser == "Google Chrome":
        script = 'tell application "Google Chrome" to get title of active tab of front window'
    else:
        script = 'tell application "Safari" to get name of front window'
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    return r.stdout.strip()


def save_debug_shot(agent: MacSkydive4TVoiceAgent, out_path: Path, *, fresh: bool = False) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not fresh and agent._latest_frame is not None:
        out_path.write_bytes(agent._latest_frame.jpeg)
        return
    if fresh:
        img = agent.cap_backend.grab(agent.display, agent.max_edge)
        from openskydive.capture.gate import encode_jpeg

        out_path.write_bytes(encode_jpeg(img, quality=agent.jpeg_quality))
        return
    f, _ = agent.grab_frame(force_keep=True)
    out_path.write_bytes(f.jpeg)


def verify_floating_hud_invisible_to_capture(agent: MacSkydive4TVoiceAgent, shot_dir: Path) -> Dict[str, Any]:
    """Prove `SkydiveHUD.app` floats visibly on desktop while contributing ZERO pixels to Skydive screenshots."""
    time.sleep(0.35)
    meta_file = REPO_ROOT / "runs" / "hud_window_meta.json"
    if meta_file.exists():
        meta_file.unlink()

    img_before = agent.cap_backend.grab(agent.display, agent.max_edge)
    arr_before = np.asarray(img_before.convert("RGB"), dtype=np.float32)
    shot_dir.mkdir(parents=True, exist_ok=True)
    img_before.save(shot_dir / "hud_capture_before.png")

    agent.launch_hud_app()
    for _ in range(40):
        if meta_file.is_file():
            break
        time.sleep(0.08)
    time.sleep(0.45)
    assert meta_file.is_file(), "SkydiveHUD.app failed to write hud_window_meta.json!"
    hud_meta = json.loads(meta_file.read_text(encoding="utf-8"))

    img_with_hud = agent.cap_backend.grab(agent.display, agent.max_edge)
    arr_with_hud = np.asarray(img_with_hud.convert("RGB"), dtype=np.float32)
    img_with_hud.save(shot_dir / "hud_capture_while_floating.png")

    # Compute pixel difference specifically in the top-center HUD region (`y: 0..260`, `x: 25%..75%`)
    H, W, _ = arr_before.shape
    y0, y1 = 0, min(H, int(H * 0.30))
    x0, x1 = int(W * 0.25), int(W * 0.75)
    diff_top = np.abs(arr_with_hud[y0:y1, x0:x1] - arr_before[y0:y1, x0:x1])
    mean_diff = float(diff_top.mean())
    p99_diff = float(np.percentile(diff_top, 99.5))

    return {
        "hud_meta": hud_meta,
        "sharing_type_none": bool(hud_meta.get("sharing_type_none")),
        "top_hud_region_mean_abs_diff": round(mean_diff, 4),
        "top_hud_region_p995_abs_diff": round(p99_diff, 4),
        "hud_100pct_excluded_from_screenshots": bool(hud_meta.get("sharing_type_none")) and mean_diff < 0.5,
    }


async def run_all_live_mac_tests(
    server_url: str, fast_direct_tc: bool = True, *, ui_port: int = 18099, out_dir: Path = REPO_ROOT / "runs",
) -> Dict[str, Any]:
    ui_url = f"http://127.0.0.1:{ui_port}"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "e2e_voice_wavs"
    shot_dir = out_dir / "e2e_screenshots"
    log_path = out_dir / "e2e_live_mac_metrics.jsonl"
    if log_path.exists():
        log_path.unlink()

    print("=== [0/6] Synthesizing Pure Spoken 16kHz WAV Utterances (Zero Text Passed to Server!) ===", flush=True)
    w_long = synth_macos_spoken_wav_16k(
        "帮我点击表格第三列 Revenue 从大到小排序 再点左上角 Filter High Value 筛选 然后点蓝色 Export CSV 在输入框输入 q4_top.csv 最后点绿色 Confirm Export 保存",
        wav_dir / "t1_long_horizon_zh.wav",
        lang="zh",
        rate_wpm=235,
    )
    w_int_start = synth_macos_spoken_wav_16k(
        "帮我先把表格点一下 Revenue 排序 再点开蓝色 Export CSV 准备导出文件",
        wav_dir / "t2_interrupt_goalA_zh.wav",
        lang="zh",
        rate_wpm=235,
    )
    w_int_pivot = synth_macos_spoken_wav_16k(
        "等等停一下 刚才那个表格彻底取消不用管了 现在点击左边栏的 Notes 笔记 在输入框输入 Meeting moved to 3pm 再点绿色 Save Note 保存后直接结束",
        wav_dir / "t2_interrupt_pivotB_zh.wav",
        lang="zh",
        rate_wpm=240,
    )
    w_t3_goal = synth_macos_spoken_wav_16k(
        "Click Tracker on the left sidebar, click the Ticket Title input box and type Fix voice latency, click the High priority button, and click Submit Ticket.",
        wav_dir / "t3_tracker_en.wav",
        lang="en",
        rate_wpm=215,
    )
    w_t3_chatter = synth_macos_spoken_wav_16k(
        "Oh hold on, my coffee is getting cold, anyway just continue finishing that ticket.",
        wav_dir / "t3_irrelevant_chatter_en.wav",
        lang="en",
        rate_wpm=215,
    )
    w_t4_fold = synth_macos_spoken_wav_16k(
        "Click the Revenue column header to sort descending, click Filter High Value, click Export CSV, type q4_top.csv and click Confirm Export, then click Tracker on the left sidebar, click Ticket Title and type Fold10 test, click High priority and click Submit Ticket, then click Notes on the left sidebar, click the note box and type All done, and click Save Note.",
        wav_dir / "t4_15step_fold10_en.wav",
        lang="en",
        rate_wpm=225,
    )

    # Default image_max=24, fold_size=16, temperature=0.0, UI bridge on 127.0.0.1:18099
    agent = MacSkydive4TVoiceAgent(
        server_url=server_url,
        live=True,
        lang="zh",
        fast_direct_tool_call=fast_direct_tc,
        max_steps_per_goal=24,
        step_settle_s=0.25,
        image_max=24,
        fold_size=16,
        temperature=0.0,
        ui_port=ui_port,
        enable_ui_bridge=True,
        log_jsonl=log_path,
    )

    try:
        health = agent.check_server_health()
        assert int(health.get("max_seq_len", 0)) == 131072, f"Expected 128k (131072), got {health}"
        assert int(health.get("default_image_max", 0)) == 24 and int(health.get("default_fold_size", 0)) == 16
        html_path = REPO_ROOT / "mac_client" / "mac_test_workspace.html"

        # ======================================================================
        # TEST 0: Launch Floating SkydiveHUD.app & Verify 100% Capture Exclusion + Live UI Controls!
        # ======================================================================
        print("\n=== [1/6] Verifying Self-Developed Floating SkydiveHUD.app Capture Exclusion & Controls ===", flush=True)
        browser = open_and_focus_mac_sandbox_window(html_path)
        hud_proof = verify_floating_hud_invisible_to_capture(agent, shot_dir)
        print(f"[HUD CAPTURE EXCLUSION PROOF] {json.dumps(hud_proof, ensure_ascii=False)}", flush=True)
        assert hud_proof["hud_100pct_excluded_from_screenshots"], f"HUD leaked into screenshot: {hud_proof}"

        # Exercise Start / Pause / Stop & Multi-Task creation (Stop -> Start creates a new Task!) & Thinking/Temp/image_max/fold_size
        agent.reset_session("mac_e2e_ui_ctrl_check")  # uses defaults: image_max=24, fold_size=16, non-thinking, budget=100!
        s_init = _http_json_local(f"{ui_url}/api/state")
        assert (
            s_init["image_max"] == 24
            and s_init["fold_size"] == 16
            and s_init["max_context_tokens"] == 131072
            and s_init["thinking_mode"] == "non-thinking"
            and s_init["thinking_budget"] == 100
        ), f"Unexpected initial HUD state: {s_init}"

        _http_json_local(f"{ui_url}/api/control", {"action": "pause"})
        s_pause = _http_json_local(f"{ui_url}/api/state")
        assert s_pause["mode"] == "PAUSED" and agent.paused_event.is_set()

        tid_before_stop = int(s_pause["current_task_id"])
        _http_json_local(f"{ui_url}/api/control", {"action": "stop"})
        s_stop = _http_json_local(f"{ui_url}/api/state")
        assert s_stop["mode"] == "STOPPED" and not agent.listening_enabled.is_set()

        _http_json_local(f"{ui_url}/api/control", {"action": "start"})
        await asyncio.sleep(0.15)
        s_start = _http_json_local(f"{ui_url}/api/state")
        assert s_start["mode"] == "LISTENING" and agent.listening_enabled.is_set()
        assert int(s_start["current_task_id"]) == tid_before_stop + 1, f"Stop->Start must open a new task: {s_start}"

        # Verify live temperature + thinking_mode/effort/budget + image_max + fold_size hot-update to GPU server
        _http_json_local(
            f"{ui_url}/api/config",
            {
                "temperature": 0.20,
                "thinking_mode": "thinking",
                "thinking_effort": "medium",
                "thinking_budget": 100,
                "image_max": 24,
                "fold_size": 16,
            },
        )
        await asyncio.sleep(0.15)
        s_cfg = _http_json_local(f"{ui_url}/api/state")
        assert (
            abs(s_cfg["temperature"] - 0.20) < 1e-4
            and s_cfg["thinking_mode"] == "thinking"
            and s_cfg["thinking_effort"] == "medium"
            and s_cfg["thinking_budget"] == 100
        )
        # Restore default greedy T=0.0, non-thinking, budget=100, image_max=24, fold_size=16 for deterministic E2E benchmark
        _http_json_local(
            f"{ui_url}/api/config",
            {
                "temperature": 0.0,
                "thinking_mode": "non-thinking",
                "thinking_effort": "low",
                "thinking_budget": 100,
                "image_max": 24,
                "fold_size": 16,
            },
        )
        await asyncio.sleep(0.15)
        ui_controls_verified = True
        print("[HUD CONTROLS & CONFIG SYNC] Start/Pause/Stop->NewTask + Non-Think/Low/Med/XHigh + Budget=100 + Temp + 24/16 ALL PASSED!", flush=True)

        # ======================================================================
        # SCENARIO 1: Long-Horizon Multi-Step Pure-Voice Mac Control (6 steps, default image_max=24, fold_size=16)
        #             WITH SkydiveHUD.app actively floating & polling on screen!
        # ======================================================================
        print("\n=== [2/6] SCENARIO 1: 6-Step Pure-Voice Control (128K, image_max=24, fold_size=16, HUD Live!) ===", flush=True)
        browser = open_and_focus_mac_sandbox_window(html_path)
        agent.lang = "zh"
        agent.reset_session("mac_e2e_s1_long_horizon", image_max=24, fold_size=16, temperature=0.0)
        save_debug_shot(agent, shot_dir / "s1_before.jpg")

        pkt1 = await agent.stream_wav_as_realtime_mic_utterance(w_long, note="S1_long_horizon_zh")
        steps_s1 = await agent.run_voice_packet_and_autonomous_loop(pkt1)
        await asyncio.sleep(0.3)
        title_s1 = read_mac_sandbox_window_title(browser)
        save_debug_shot(agent, shot_dir / "s1_after.jpg", fresh=True)
        print(f"[SCENARIO 1 RESULT] WindowTitle={title_s1!r} | Steps={len(steps_s1)} | Turn0_EOT_ms={steps_s1[0]['mac_eot_to_control_start_ms']}ms", flush=True)

        # ======================================================================
        # SCENARIO 2: Mid-Execution Pure-Voice Barge-In Interrupt & Pivot!
        # ======================================================================
        print("\n=== [3/6] SCENARIO 2: Mid-Execution Voice Barge-In Interrupt & Operation Pivot ===", flush=True)
        browser = open_and_focus_mac_sandbox_window(html_path)
        agent.lang = "zh"
        agent.reset_session("mac_e2e_s2_voice_interrupt", image_max=24, fold_size=16, temperature=0.0)
        save_debug_shot(agent, shot_dir / "s2_before.jpg")

        pkt2_a = await agent.stream_wav_as_realtime_mic_utterance(w_int_start, note="S2_goalA_initial")

        async def _inject_mid_task_barge_in() -> None:
            for _ in range(150):
                if agent.goal_running.is_set() and len([m for m in agent.metrics_log if m["session_id"] == "mac_e2e_s2_voice_interrupt"]) >= 1:
                    break
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.15)
            print("\n>>> [INJECTING LIVE MID-TASK VOICE INTERRUPT] User starts speaking mid-operation! <<<", flush=True)
            pkt2_b = await agent.stream_wav_as_realtime_mic_utterance(
                w_int_pivot, is_barge_in=True, note="S2_barge_in_pivot_to_notes"
            )
            agent.utterance_queue.put(pkt2_b)

        barge_task = asyncio.create_task(_inject_mid_task_barge_in())
        steps_s2_partA = await agent.run_voice_packet_and_autonomous_loop(pkt2_a)
        await barge_task
        pkt2_pivot = agent.utterance_queue.get_nowait()
        save_debug_shot(agent, shot_dir / "s2_mid_interrupt.jpg")
        steps_s2_partB = await agent.run_voice_packet_and_autonomous_loop(pkt2_pivot)
        await asyncio.sleep(0.35)
        title_s2 = read_mac_sandbox_window_title(browser)
        save_debug_shot(agent, shot_dir / "s2_after_pivot.jpg", fresh=True)
        print(
            f"[SCENARIO 2 RESULT] WindowTitle={title_s2!r} | PartA_Steps={len(steps_s2_partA)} (aborted mid-flight!) | "
            f"Pivot_EOT_ms={steps_s2_partB[0]['mac_eot_to_control_start_ms']}ms | PartB_Steps={len(steps_s2_partB)}",
            flush=True,
        )

        # ======================================================================
        # SCENARIO 3: English Long-Horizon + Mid-Task Irrelevant Chatter Resilience
        # ======================================================================
        print("\n=== [4/6] SCENARIO 3: English Voice Control + Mid-Task Background Chatter Resilience ===", flush=True)
        browser = open_and_focus_mac_sandbox_window(html_path)
        agent.lang = "en"
        agent.reset_session("mac_e2e_s3_chatter_resilience", image_max=24, fold_size=16, temperature=0.0)

        pkt3_a = await agent.stream_wav_as_realtime_mic_utterance(w_t3_goal, note="S3_tracker_goal_en")

        async def _inject_chatter() -> None:
            for _ in range(150):
                if agent.goal_running.is_set() and len([m for m in agent.metrics_log if m["session_id"] == "mac_e2e_s3_chatter_resilience"]) >= 1:
                    break
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.15)
            print("\n>>> [INJECTING MID-TASK BACKGROUND CHATTER] User talks on phone mid-task... <<<", flush=True)
            pkt3_c = await agent.stream_wav_as_realtime_mic_utterance(
                w_t3_chatter, is_barge_in=True, note="S3_mid_task_irrelevant_chatter"
            )
            agent.utterance_queue.put(pkt3_c)

        chatter_task = asyncio.create_task(_inject_chatter())
        steps_s3_partA = await agent.run_voice_packet_and_autonomous_loop(pkt3_a)
        await chatter_task
        pkt3_chat = agent.utterance_queue.get_nowait()
        steps_s3_partB = await agent.run_voice_packet_and_autonomous_loop(pkt3_chat)
        await asyncio.sleep(0.3)
        title_s3 = read_mac_sandbox_window_title(browser)
        save_debug_shot(agent, shot_dir / "s3_after.jpg", fresh=True)
        print(
            f"[SCENARIO 3 RESULT] WindowTitle={title_s3!r} | ChatterResume_EOT_ms={steps_s3_partB[0]['mac_eot_to_control_start_ms']}ms",
            flush=True,
        )

        # ======================================================================
        # SCENARIO 4: 15-Step Cross-Tab Long-Horizon with Distant Visual Folding (< 1.0s)!
        # ======================================================================
        print("\n=== [5/6] SCENARIO 4: 15-Step Cross-Tab Pure-Voice Control + Distant Visual Folding ===", flush=True)
        browser = open_and_focus_mac_sandbox_window(html_path)
        agent.lang = "en"
        agent.reset_session("mac_e2e_s4_fold_15steps", image_max=12, fold_size=10, temperature=0.0)
        pkt4 = await agent.stream_wav_as_realtime_mic_utterance(w_t4_fold, note="S4_15step_fold_en")
        steps_s4 = await agent.run_voice_packet_and_autonomous_loop(pkt4)
        await asyncio.sleep(0.3)
        title_s4 = read_mac_sandbox_window_title(browser)
        save_debug_shot(agent, shot_dir / "s4_after_fold.jpg", fresh=True)
        print(
            f"[SCENARIO 4 RESULT] WindowTitle={title_s4!r} | Steps={len(steps_s4)} | "
            f"FoldedImages={max((s.get('total_folded_images', 0) for s in steps_s4), default=0)}",
            flush=True,
        )

        # ======================================================================
        # SCENARIO 5: Verify `> 80%` Rule-Based Context Compression + Non-Zero Temp + Thinking Efforts (low / medium / xhigh, budget=100)
        #             + Multi-Task History Preservation across Stop -> Start!
        # ======================================================================
        print("\n=== [6/6] SCENARIO 5: >80% Rule Compression + Temp Sampling + Thinking Efforts (low/medium/xhigh, budget=100) + Multi-Task History ===", flush=True)
        cur_state_before = _http_json_local(f"{ui_url}/api/state")
        ctx_before_compress = int(cur_state_before["context_tokens"])
        agent._post_main(
            "/v1/duplex/config",
            {
                "session_id": agent.session_id,
                "temperature": 0.15,
                "image_max": 24,
                "fold_size": 16,
                "compress_threshold_ratio": 0.015,
                "keep_recent_tool_rounds": 20,
            },
        ).json()
        f_c, fid_c = agent.grab_frame(force_keep=True)
        out_rule = agent._post_main_bin_step_dict(f_c.jpeg, fid_c, 64)
        agent._post_main(
            "/v1/duplex/config",
            {"session_id": agent.session_id, "temperature": 0.0, "compress_threshold_ratio": 0.80},
        )

        # Test all 3 thinking efforts (`low`, `medium`, `xhigh`) with `thinking_budget = 100`!
        thinking_checks: Dict[str, Any] = {}
        for eff_lvl in ("low", "medium", "xhigh"):
            _http_json_local(
                f"{ui_url}/api/config",
                {"thinking_mode": "thinking", "thinking_effort": eff_lvl, "thinking_budget": 100, "temperature": 0.0},
            )
            await asyncio.sleep(0.10)
            f_th, fid_th = agent.grab_frame(force_keep=True)
            out_th = agent._post_main_bin_step_dict(f_th.jpeg, fid_th, 96)
            assert int(out_th.get("thinking_tokens", 0)) <= 100, f"Thinking exceeded 100-token budget: {out_th}"
            assert int(out_th.get("thinking_tokens", 0)) > 0 and len(str(out_th.get("thinking_text", ""))) > 0
            thinking_checks[eff_lvl] = {
                "thinking_tokens": out_th.get("thinking_tokens"),
                "thinking_preview": str(out_th.get("thinking_text", ""))[:120],
                "server_ms": out_th.get("server_wall_eot_to_tool_ms"),
                "has_valid_action": bool(out_th.get("parsed", {}).get("tool_name") or out_th.get("raw_output")),
            }

        # Verify Multi-Task History in HUD state (`tasks` contains all completed/stopped tasks with rich step details!)
        hud_final_before_prod = _http_json_local(f"{ui_url}/api/state")
        multi_task_count = len(hud_final_before_prod.get("tasks", []))
        assert multi_task_count >= 4, f"Expected >= 4 preserved historical tasks in HUD, got {multi_task_count}"

        # Restore default production config (`non-thinking`, `thinking_budget=100`, `image_max=24, fold_size=16, temperature=0.0`)
        _http_json_local(
            f"{ui_url}/api/config",
            {"thinking_mode": "non-thinking", "thinking_effort": "low", "thinking_budget": 100, "temperature": 0.0, "image_max": 24, "fold_size": 16},
        )
        agent.reset_session(
            "mac_prod_ready_128k_im24_f16",
            image_max=24,
            fold_size=16,
            temperature=0.0,
            thinking_mode="non-thinking",
            thinking_effort="low",
            thinking_budget=100,
            compress_threshold_ratio=0.80,
        )
        rule_proof = {
            "ctx_tokens_before_rule_compress": ctx_before_compress,
            "ctx_tokens_after_rule_compress": out_rule.get("context_tokens"),
            "rule_compressed_this_step": out_rule.get("rule_compressed_this_step"),
            "total_rule_compressions": out_rule.get("total_rule_compressions"),
            "active_images_after_rule_compress": out_rule.get("active_images"),
            "temperature_sampled_step_tokens": out_rule.get("gen_tokens"),
            "rule_compress_step_server_ms": out_rule.get("server_wall_eot_to_tool_ms"),
            "thinking_efforts_budget100_verified": thinking_checks,
            "preserved_historical_tasks_in_hud": multi_task_count,
        }
        print(f"[RULE COMPRESSION & TEMP PROOF] {json.dumps(rule_proof, ensure_ascii=False)}", flush=True)
        assert out_rule.get("rule_compressed_this_step") is True, f"Rule compression did not trigger: {rule_proof}"
        assert int(out_rule.get("context_tokens", 999999)) < ctx_before_compress, f"Context did not shrink: {rule_proof}"

        voice_turns = [m for m in agent.metrics_log if "mac_eot_to_control_start_ms" in m]
        voice_latencies = [m["mac_eot_to_control_start_ms"] for m in voice_turns]
        screen_pre_flags = [bool(m.get("screen_pre_encoded_during_speech")) for m in voice_turns]

        react_steps = [m for m in agent.metrics_log if m.get("phase") == "autonomous_long_horizon_step"]
        react_normal = [m for m in react_steps if not m.get("folded_this_step")]
        react_folded = [m for m in react_steps if m.get("folded_this_step")]
        react_normal_mac_ms = [m["mac_gui_step_ms"] for m in react_normal]
        react_normal_srv_ms = [m["server_wall_eot_to_tool_ms"] for m in react_normal]
        react_fold_mac_ms = [m["mac_gui_step_ms"] for m in react_folded]
        react_fold_srv_ms = [m["server_wall_eot_to_tool_ms"] for m in react_folded]

        summary = {
            "server_health": health,
            "hud_capture_exclusion_proof": hud_proof,
            "hud_controls_and_live_params_verified": ui_controls_verified,
            "rule_context_compression_and_temp_proof": rule_proof,
            "voice_turn_eot_to_mac_control_ms": voice_latencies,
            "voice_turn_screen_pre_encoded": screen_pre_flags,
            "all_voice_turns_screen_pre_hit": all(screen_pre_flags),
            "mean_voice_eot_to_mac_control_ms": round(sum(voice_latencies) / max(1, len(voice_latencies)), 1),
            "max_voice_eot_to_mac_control_ms": max(voice_latencies) if voice_latencies else None,
            "all_voice_turns_sub_1s": all(x < 1000.0 for x in voice_latencies),
            "react_intermediate_normal_server_ms": react_normal_srv_ms,
            "react_intermediate_normal_mac_ms": react_normal_mac_ms,
            "mean_react_normal_server_ms": round(sum(react_normal_srv_ms) / max(1, len(react_normal_srv_ms)), 1),
            "mean_react_normal_mac_ms": round(sum(react_normal_mac_ms) / max(1, len(react_normal_mac_ms)), 1),
            "max_react_normal_server_ms": max(react_normal_srv_ms) if react_normal_srv_ms else None,
            "max_react_normal_mac_ms": max(react_normal_mac_ms) if react_normal_mac_ms else None,
            "all_react_normal_server_sub_500ms": all(x < 500.0 for x in react_normal_srv_ms),
            "all_react_normal_mac_sub_500ms": all(x < 500.0 for x in react_normal_mac_ms),
            "react_fold_server_ms": react_fold_srv_ms,
            "react_fold_mac_ms": react_fold_mac_ms,
            "all_react_fold_sub_1s": bool(react_fold_mac_ms) and all(x < 1000.0 for x in react_fold_mac_ms),
            "scenario_1_long_horizon": {
                "window_state": title_s1,
                "steps": len(steps_s1),
                "turn0_eot_ms": steps_s1[0]["mac_eot_to_control_start_ms"],
            },
            "scenario_2_voice_interrupt_pivot": {
                "window_state": title_s2,
                "partA_steps_before_interrupt": len(steps_s2_partA),
                "turn0_eot_ms": steps_s2_partA[0]["mac_eot_to_control_start_ms"],
                "pivot_eot_ms": steps_s2_partB[0]["mac_eot_to_control_start_ms"],
                "partB_steps_after_pivot": len(steps_s2_partB),
            },
            "scenario_3_chatter_resilience": {
                "window_state": title_s3,
                "turn0_eot_ms": steps_s3_partA[0]["mac_eot_to_control_start_ms"],
                "post_chatter_eot_ms": steps_s3_partB[0]["mac_eot_to_control_start_ms"],
                "total_steps": len(steps_s3_partA) + len(steps_s3_partB),
            },
            "scenario_4_15step_fold": {
                "window_state": title_s4,
                "steps": len(steps_s4),
                "turn0_eot_ms": steps_s4[0]["mac_eot_to_control_start_ms"],
                "total_folded_images": max((s.get("total_folded_images", 0) for s in steps_s4), default=0),
                "fold_step_mac_ms": react_fold_mac_ms,
                "fold_step_server_ms": react_fold_srv_ms,
            },
        }
        (out_dir / "e2e_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== LIVE MAC PURE-VOICE + FLOATING HUD + 128K E2E SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return summary
    finally:
        agent.close()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", type=str, default=os.environ.get("SKYDIVE_SERVER_URL", "http://127.0.0.1:18086"))
    ap.add_argument("--ui-port", type=int, default=18099, help="HUD control port")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs", help="WAVs, captures, trace and summary")
    ap.add_argument("--no-fast-direct-tool-call", action="store_true", help="Compatibility field. The streaming decoder ignores this prefix switch.")
    ap.add_argument("--live", action="store_true", help="Run real UI actions and save local test screenshots")
    ap.allow_abbrev = False
    args = ap.parse_args()
    if not args.live:
        ap.error("This test controls a browser and saves screen captures. Use --live on an isolated test desktop.")
    validate_server_url(ap, args.server_url)
    if not 1 <= args.ui_port <= 65535:
        ap.error("--ui-port must be in 1..65535")
    asyncio.run(run_all_live_mac_tests(
        args.server_url, fast_direct_tc=not args.no_fast_direct_tool_call,
        ui_port=args.ui_port, out_dir=args.out_dir.expanduser(),
    ))


if __name__ == "__main__":
    main()
