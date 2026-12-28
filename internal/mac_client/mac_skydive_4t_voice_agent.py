#!/usr/bin/env python3
"""Skydive-Neo macOS voice client with full-duplex microphone input, screen capture and SwiftUI HUD.

Use --dry-run for a preview without Quartz action injection. Press Escape twice to stop live actions.
"""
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
import asyncio
import base64
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np

# Ensure local `open-skydive/src` is importable
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
OPENSKYDIVE_SRC = REPO_ROOT / "open-skydive" / "src"
if OPENSKYDIVE_SRC.is_dir() and str(OPENSKYDIVE_SRC) not in sys.path:
    sys.path.insert(0, str(OPENSKYDIVE_SRC))

from openskydive.act.executor import Executor  # noqa: E402
from openskydive.act.interrupt import UserInputMonitor  # noqa: E402
from openskydive.act.keys import KEY_CODES, normalize_key  # noqa: E402
from openskydive.act.quartz import DryRunBackend, QuartzBackend  # noqa: E402
from openskydive.audio.sources import read_wav, resample  # noqa: E402
from openskydive.audio.utterance import heard_speech  # noqa: E402
from openskydive.audio.vad import EnergyVAD  # noqa: E402
from openskydive.capture.backends import make_backend  # noqa: E402
from openskydive.capture.displays import pick_display  # noqa: E402
from openskydive.capture.gate import ChangeGate, encode_jpeg  # noqa: E402
from openskydive.clock import SessionClock  # noqa: E402
from openskydive.commands import Command, Rejected, parse_line, quote  # noqa: E402
from openskydive.safety.gate import SafetyGate  # noqa: E402
from openskydive.safety.killswitch import KillSwitch  # noqa: E402
from openskydive.types import DisplayGeometry, Frame  # noqa: E402

SR_16K = 16000
# Stream every 0.72s (`3` `<N>` = 23,040 bytes) with a final-tail catch-up at 0.48s (`2` `<N>` = 15,360 bytes)
# so EOT NEVER has more than 1~2 `<N>` chunks (`<= 6` frames) left, while keeping `http_main` TCP cwnd hot!
PRE_STREAM_FIRST_BYTES = 16000
PRE_STREAM_STEP_BYTES = 23040
PRE_STREAM_TAIL_CATCHUP_BYTES = 15360
MAC_CMD_SHORTCUT_KEYS = {"a", "c", "v", "x", "z", "s", "f", "l", "t", "w", "n", "r", "q", "=", "-", "+", "0", "[", "]"}


def _make_low_latency_http_client(base_url: str, timeout_s: float) -> httpx.Client:
    """Create a dedicated HTTP/1.1 Keep-Alive client with `TCP_NODELAY=1` (eliminates 40ms Nagle delay over SSH tunnel)."""
    transport = httpx.HTTPTransport(
        retries=0,
        socket_options=[(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)],
    )
    return httpx.Client(base_url=base_url, timeout=timeout_s, trust_env=False, transport=transport)


def frontmost_bundle_id() -> str:
    """Return frontmost macOS app bundle identifier (used to avoid Ctrl->Cmd remap inside terminals)."""
    try:
        from AppKit import NSWorkspace

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        return str(app.bundleIdentifier() or "") if app else ""
    except Exception:
        return ""


def _map_qwen38_key_to_openskydive(k: str) -> str:
    kl = k.strip().lower()
    alias = {
        "ctrl": "control",
        "control": "control",
        "cmd": "cmd",
        "command": "cmd",
        "super": "cmd",
        "win": "cmd",
        "meta": "cmd",
        "alt": "option",
        "opt": "option",
        "option": "option",
        "return": "enter",
        "enter": "enter",
        "esc": "escape",
        "escape": "escape",
        "bksp": "backspace",
        "backspace": "backspace",
        "del": "forwarddelete",
        "delete": "backspace",
        "pgup": "pageup",
        "page_up": "pageup",
        "pgdn": "pagedown",
        "page_down": "pagedown",
        "arrowup": "up",
        "arrowdown": "down",
        "arrowleft": "left",
        "arrowright": "right",
        "spacebar": "space",
    }
    mapped = alias.get(kl, kl)
    norm = normalize_key(mapped)
    return norm if norm else mapped


def qwen38_parsed_to_openskydive_lines(
    parsed: Dict[str, Any],
    *,
    adapt_ctrl_to_cmd_on_mac: bool = True,
    disable_wait_tool: bool = False,
) -> Tuple[List[str], str]:
    """Translate `skydive_4t` (`Qwen3.8 computer_use`) parsed tool-call into `open-skydive` command lines.

    Returns `(command_lines, terminal_status)` where `terminal_status` in `{"CONTINUE", "DONE", "FAIL", "CALL_USER", "WAIT"}`.
    """
    if not parsed.get("has_tool_call"):
        osw = str(parsed.get("osworld_action", "WAIT"))
        return [], ("DONE" if osw == "DONE" else "WAIT")

    tname = str(parsed.get("tool_name") or "computer_use").strip()
    args = parsed.get("arguments") or {}
    if tname == "reply" or bool(parsed.get("is_reply_tool", False)):
        raw_cont = parsed.get("should_continue_gui", args.get("continue_previous_task", False))
        if isinstance(raw_cont, bool):
            cont = raw_cont
        else:
            cont = str(raw_cont).strip().lower() in ("true", "1", "yes")
        return [], ("REPLY_CONTINUE" if cont else "REPLY_DONE")

    act = str(parsed.get("action_type", "")).strip()
    px = parsed.get("pixel_coordinate")
    x, y = (int(px[0]), int(px[1])) if (isinstance(px, (list, tuple)) and len(px) >= 2) else (None, None)

    if act == "terminate":
        st = str(args.get("status", "success")).lower()
        return [], ("FAIL" if st == "failure" else "DONE")
    if act == "call_user":
        return [], "CALL_USER"
    if act == "screenshot":
        return ["wait 150"], "CONTINUE"
    if act == "wait":
        if disable_wait_tool:
            return ["wait 150"], "CONTINUE"
        ms = int(max(200.0, min(5000.0, float(args.get("time", 1.0)) * 1000.0)))
        return [f"wait {ms}"], "CONTINUE"

    if act == "left_click" and x is not None and y is not None:
        return [f"click {x} {y}"], "CONTINUE"
    if act == "double_click" and x is not None and y is not None:
        return [f"double {x} {y}"], "CONTINUE"
    if act == "triple_click" and x is not None and y is not None:
        return [f"click {x} {y} left x3"], "CONTINUE"
    if act == "right_click" and x is not None and y is not None:
        return [f"click {x} {y} right"], "CONTINUE"
    if act == "middle_click" and x is not None and y is not None:
        return [f"click {x} {y} middle"], "CONTINUE"
    if act == "mouse_move" and x is not None and y is not None:
        return [f"move {x} {y}"], "CONTINUE"
    if act == "left_click_drag" and x is not None and y is not None:
        # Drag from current cursor (mapped in caller if needed) or move+drag
        sx, sy = args.get("start_coordinate") or [None, None]
        if sx is not None and sy is not None:
            return [f"drag {int(sx)} {int(sy)} {x} {y}"], "CONTINUE"
        return [f"hold mouse left", f"move {x} {y}", "release mouse"], "CONTINUE"
    if act == "left_mouse_down":
        lines = [f"move {x} {y}"] if (x is not None and y is not None) else []
        lines.append("hold mouse left")
        return lines, "CONTINUE"
    if act == "left_mouse_up":
        lines = [f"move {x} {y}"] if (x is not None and y is not None) else []
        lines.append("release mouse")
        return lines, "CONTINUE"
    if act == "type":
        txt = str(args.get("text", ""))
        if not txt:
            return [], "CONTINUE"
        # Split on newlines so multi-line typing safely uses press enter instead of raw newline
        parts = txt.split("\n")
        out_lines: List[str] = []
        for idx_p, seg in enumerate(parts):
            if seg:
                out_lines.append(f"type {quote(seg)}")
            if idx_p + 1 < len(parts):
                out_lines.append("press enter")
        return out_lines, "CONTINUE"
    if act in ("key", "key_down", "key_up"):
        keys_raw = args.get("keys", [])
        if isinstance(keys_raw, str):
            keys_raw = [k.strip() for k in keys_raw.split("+") if k.strip()]
        mapped = [_map_qwen38_key_to_openskydive(str(k)) for k in keys_raw if str(k).strip()]
        if not mapped:
            return [], "CONTINUE"
        if (
            adapt_ctrl_to_cmd_on_mac
            and "control" in mapped
            and "cmd" not in mapped
            and len(mapped) == 2
            and any(k in MAC_CMD_SHORTCUT_KEYS for k in mapped if k != "control")
        ):
            fb = frontmost_bundle_id().lower()
            if not any(t in fb for t in ("terminal", "iterm", "alacritty", "kitty", "wezterm")):
                mapped = ["cmd" if k == "control" else k for k in mapped]

        # Validate keys are recognized by openskydive
        valid_mapped = [k for k in mapped if (len(k) == 1 or k in KEY_CODES)]
        if not valid_mapped:
            return [], "CONTINUE"
        if act == "key":
            return [f"press {'+'.join(valid_mapped)}"], "CONTINUE"
        if act == "key_down":
            return [f"hold {valid_mapped[0]}"], "CONTINUE"
        return [f"release {valid_mapped[0]}"], "CONTINUE"
    if act in ("scroll", "hscroll"):
        pix = int(args.get("pixels", -300 if act == "scroll" else 300))
        # Qwen3.8 training traces emit wheel ticks (|pixels| <= 30, median=10), whereas OpenSkydive divides DY by 40 px/line.
        if 0 < abs(pix) <= 30:
            pix = pix * 120
        cx = x if x is not None else 640
        cy = y if y is not None else 360
        # Qwen3.8: positive pixels = scroll up, negative = scroll down.
        # OpenSkydive `scroll X Y DX DY`: positive DY = scroll down!
        if act == "scroll":
            return [f"scroll {cx} {cy} 0 {-pix}"], "CONTINUE"
        return [f"scroll {cx} {cy} {pix} 0"], "CONTINUE"

    return [], "CONTINUE"


def synth_macos_spoken_wav_16k(text: str, out_wav: Path, *, lang: str = "zh", rate_wpm: int = 195) -> Path:
    """Synthesize a real spoken audio WAV locally via macOS `say` + convert to 16kHz mono PCM16 WAV
    (strictly for feeding pure spoken audio waveforms when testing automated scenarios without speaking aloud)."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    candidates = (
        ["Tingting (Chinese (China mainland))", "Flo (Chinese (China mainland))", "Eddy (Chinese (China mainland))", "Tingting"]
        if lang.startswith("zh")
        else ["Flo (English (US))", "Eddy (English (US))", "Samantha", "Fred"]
    )
    with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tf:
        tmp_aiff = Path(tf.name)
    try:
        succeeded = False
        for v_name in candidates:
            rc = subprocess.run(["say", "-v", v_name, "-r", str(rate_wpm), "-o", str(tmp_aiff), text], capture_output=True)
            if rc.returncode == 0 and tmp_aiff.exists() and tmp_aiff.stat().st_size > 1024:
                succeeded = True
                break
        if not succeeded:
            subprocess.run(["say", "-r", str(rate_wpm), "-o", str(tmp_aiff), text], check=True, capture_output=True)
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(tmp_aiff), str(out_wav)],
            check=True,
            capture_output=True,
        )
    finally:
        tmp_aiff.unlink(missing_ok=True)
    return out_wav


@dataclass
class VoiceUtterancePacket:
    stream_id: str
    pcm16_bytes: bytes
    speech_start_mono: float
    speech_end_mono: float
    vad_detect_end_mono: float
    is_barge_in: bool = False
    note: str = ""
    asr_text: str = ""
    vad_wave_bars: List[float] = field(default_factory=list)
    user_turn_index: int = 0
    was_post_done_followup: bool = False


class MacSkydive4TVoiceAgent:
    """Real-time Full-Duplex Pure-Voice Mac Controller backed by trained `skydive_4t + MTP` on GPU."""

    def __init__(
        self,
        *,
        server_url: str = "http://127.0.0.1:18086",
        live: bool = True,
        max_edge: int = 1280,
        jpeg_quality: int = 78,
        lang: str = "zh",
        fast_direct_tool_call: bool = True,
        max_steps_per_goal: int = 20,
        step_settle_s: float = 0.25,
        vad_hangover_ms: int = 192,
        image_max: int = 24,
        fold_size: int = 16,
        temperature: float = 0.0,
        thinking_mode: str = "non-thinking",
        thinking_effort: str = "low",
        thinking_budget: int = 100,
        continue_after_done: bool = False,
        enable_reply_tool: bool = False,
        disable_wait_tool: bool = False,
        mic_device: Optional[int] = None,
        ui_port: int = 18099,
        enable_ui_bridge: bool = True,
        start_paused: bool = False,
        exclude_apps: Optional[List[str]] = None,
        log_jsonl: Optional[Path] = None,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.live = bool(live)
        self.max_edge = int(max_edge)
        self.jpeg_quality = int(jpeg_quality)
        self.lang = lang
        self.fast_direct_tool_call = bool(fast_direct_tool_call)
        self.max_steps_per_goal = int(max_steps_per_goal)
        self.step_settle_s = float(step_settle_s)
        # Hard-cap VAD end-of-speech hold wait to <= 200ms (`192ms` = 6 x 32ms Silero frames)
        self.vad_hangover_ms = min(200, max(96, int(vad_hangover_ms)))
        self.image_max = int(image_max)
        self.fold_size = int(fold_size)
        self.temperature = float(temperature)
        self.thinking_mode = str(thinking_mode)
        self.thinking_effort = str(thinking_effort)
        self.thinking_budget = int(thinking_budget)
        self.continue_after_done = bool(continue_after_done)
        self.enable_reply_tool = bool(enable_reply_tool)
        self.disable_wait_tool = bool(disable_wait_tool)
        self._user_turn_count: int = 0
        self._last_turn_finished_done: bool = False
        self._local_unfinished_gui_task: bool = False
        self.mic_device: Optional[int] = mic_device
        self._mic_reopen_event = threading.Event()
        self._vad_reset_event = threading.Event()
        self._mic_devices_list: List[Dict[str, Any]] = self._discover_mic_devices()
        self.ui_port = int(ui_port)
        self.log_jsonl = log_jsonl
        if self.log_jsonl:
            self.log_jsonl.parent.mkdir(parents=True, exist_ok=True)

        self.clock = SessionClock()
        self.killswitch = KillSwitch()
        self.display: DisplayGeometry = pick_display(1)  # Main display (1920x1080 pt @2x)
        # By default exclude ONLY our floating SkydiveHUD (`org.skydive-neo.hud`) so frontmost desktop windows
        # seen by the model always match macOS mouse/keyboard focus 1:1!
        eff_exclude = (
            list(exclude_apps)
            if exclude_apps is not None
            else ["org.skydive-neo.hud"]
        )
        if "org.skydive-neo.hud" not in eff_exclude:
            eff_exclude.append("org.skydive-neo.hud")
        self.cap_backend = make_backend("auto", exclude_bundle_ids=eff_exclude)
        self._capture_lock = threading.Lock()
        self._reset_lock = threading.Lock()
        self.change_gate = ChangeGate(threshold=1.5, heartbeat_s=2.0)

        self.act_backend = QuartzBackend() if self.live else DryRunBackend()
        self.executor = Executor(self.act_backend, self.clock, self.killswitch, live=self.live)
        self.safety_gate = SafetyGate(mode="mutating", confirmations=False, live=self.live, platform="macos")
        self.input_monitor = UserInputMonitor(
            self.killswitch,
            on_kill=self._on_esc_killswitch,
        ).start()

        # Three isolated persistent TCP_NODELAY=1 Keep-Alive lanes:
        #   1) http_main   : EOT step_live & autonomous GUI steps
        #   2) http_screen : dedicated screen pre-encoding (never queues behind audio pre-streaming -> 100% ScreenPre=True!)
        #   3) http_audio  : dedicated 0.72s (3-<N>) incremental audio pre-streaming
        self.http_main = _make_low_latency_http_client(self.server_url, 90.0)
        self._http_host = self.http_main.base_url.netloc.decode("ascii")
        self.http_screen = _make_low_latency_http_client(self.server_url, 60.0)
        self.http_audio = _make_low_latency_http_client(self.server_url, 60.0)
        self._bin_conn: Any = None
        self._main_lock = threading.Lock()
        self._screen_lock = threading.Lock()
        self._audio_lock = threading.Lock()

        self.session_id = f"mac_skydive4t_{uuid.uuid4().hex[:8]}"
        self._frame_seq = 0
        self._latest_frame: Optional[Frame] = None
        self._latest_frame_id: str = ""
        self._pre_encoded_frame_id: str = ""
        self._pre_encoded_at_step: int = 0
        self._remote_step_count: int = 0
        self._pending_rollback_step: int = 0
        self._active_stream_id: str = ""
        self._acked_stream_bytes: Dict[str, int] = {}

        # Full-duplex barge-in & utterance coordination
        self.goal_running = threading.Event()
        self.barge_in_speaking = threading.Event()
        self.listening_enabled = threading.Event()
        if not start_paused:
            self.listening_enabled.set()
        self.paused_event = threading.Event()
        self.stop_goal_event = threading.Event()
        self.utterance_queue: "queue.Queue[VoiceUtterancePacket]" = queue.Queue()
        self.metrics_log: List[Dict[str, Any]] = []

        # Zero-overhead UI telemetry snapshot (updated AFTER OS actions -> 0.000ms inference impact!)
        self._ui_lock = threading.Lock()
        self._ui_traj_seq = 0
        self._ui_trajectory: List[Dict[str, Any]] = []
        self._ui_task_seq = 1
        self._ui_current_task_id = 1
        self._start_creates_new_task = False
        self._next_voice_opens_new_task = False
        self._ui_tasks: List[Dict[str, Any]] = [
            {
                "task_id": 1,
                "title": "任务 #1",
                "status": "待命" if start_paused else "监听中",
                "started_at": time.strftime("%H:%M:%S"),
                "session_id": self.session_id,
                "steps": [],
            }
        ]
        self._ui_mode = "IDLE" if start_paused else "LISTENING"
        self._ui_mic_db = -58.0
        self._ui_vad_active = False
        self._ui_vad_prob = 0.0
        self._ui_vad_gain = 2.8
        self._ui_wave_bars: List[float] = [0.03] * 56
        self._ui_wave_gated: List[int] = [0] * 56
        self._ui_last_utt_bars: List[float] = []
        self._ui_last_utt_dur_s: float = 0.0
        self._ui_asr_streaming: bool = False
        self._ui_asr_text: str = ""
        self._ui_reply_seq: int = 0
        self._ui_reply_visible: bool = False
        self._ui_reply_text: str = ""
        self._ui_reply_continuing_task: bool = False
        self._ui_reply_ts: str = ""
        self._last_wave_ui_push_mono: float = 0.0
        self._local_asr: Any = None
        self._ui_context_tokens = 1231
        self._ui_max_context_tokens = 131072
        self._ui_active_images = 0
        self._ui_total_folded = 0
        self._ui_total_rule_compressions = 0
        self._ui_rule_compressed_last = False
        self._ui_last_latency_ms = 0.0
        self._ui_last_mtp_tpv = 0.0
        self._ui_current_action = (
            "等待点击「▶ 开始」启动纯语音监听..." if start_paused else "语音监听已就绪 — 请直接开口说话"
        )
        self._ui_state_bytes: bytes = b"{}"
        self._ui_http_srv: Any = None
        self._hud_proc: Any = None
        self._refresh_ui_snapshot()
        if enable_ui_bridge and self.ui_port > 0:
            self._start_ui_bridge_server()

    @staticmethod
    def _discover_mic_devices() -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = [{"id": -1, "name": "系统默认"}]
        try:
            import sounddevice as sd

            for idx, dev in enumerate(sd.query_devices()):
                if int(dev.get("max_input_channels", 0)) > 0:
                    out.append({"id": int(idx), "name": str(dev.get("name", f"Mic #{idx}"))})
        except Exception:
            pass
        return out

    def _active_mic_name(self) -> str:
        target = -1 if self.mic_device is None else int(self.mic_device)
        for d in self._mic_devices_list:
            if int(d["id"]) == target:
                if target == -1:
                    try:
                        import sounddevice as sd

                        def_in = sd.default.device[0]
                        if def_in is not None and int(def_in) >= 0:
                            nm = str(sd.query_devices(int(def_in)).get("name", "系统默认"))
                            return f"默认({nm})"
                    except Exception:
                        pass
                return str(d["name"])
        return f"Mic #{target}"

    def _begin_new_ui_task(
        self,
        *,
        status: str = "监听中",
        close_prev_status: Optional[str] = None,
        force_new: bool = False,
    ) -> int:
        with self._ui_lock:
            if self._ui_tasks:
                cur_t = self._ui_tasks[-1]
                if not force_new and len(cur_t.get("steps", [])) == 0 and close_prev_status is None:
                    cur_t["status"] = status
                    cur_t["started_at"] = time.strftime("%H:%M:%S")
                    cur_t["session_id"] = self.session_id
                    return int(cur_t["task_id"])
                if close_prev_status and cur_t.get("status") in ("进行中", "监听中", "待命"):
                    cur_t["status"] = close_prev_status
            self._ui_task_seq += 1
            tid = self._ui_task_seq
            self._ui_current_task_id = tid
            self._ui_tasks.append(
                {
                    "task_id": tid,
                    "title": f"任务 #{tid}",
                    "status": status,
                    "started_at": time.strftime("%H:%M:%S"),
                    "session_id": self.session_id,
                    "steps": [],
                }
            )
            if len(self._ui_tasks) > 30:
                self._ui_tasks = self._ui_tasks[-30:]
            return tid

    def _refresh_ui_snapshot(self) -> None:
        with self._ui_lock:
            max_c = max(1, int(self._ui_max_context_tokens))
            cur_c = int(self._ui_context_tokens)
            tasks_view = [
                {
                    "task_id": int(t["task_id"]),
                    "title": str(t["title"]),
                    "status": str(t["status"]),
                    "started_at": str(t["started_at"]),
                    "session_id": str(t.get("session_id", "")),
                    "step_count": len(t.get("steps", [])),
                    "steps": list(t.get("steps", [])[-80:]),
                }
                for t in self._ui_tasks
            ]
            cur_steps = tasks_view[-1]["steps"] if tasks_view else list(self._ui_trajectory[-60:])
            snap = {
                "connected": True,
                "mode": self._ui_mode,
                "session_id": self.session_id,
                "current_task_id": int(self._ui_current_task_id),
                "mic_db": round(float(self._ui_mic_db), 1),
                "mic_device_id": -1 if self.mic_device is None else int(self.mic_device),
                "mic_device_name": self._active_mic_name(),
                "mic_devices": list(self._mic_devices_list),
                "vad_active": bool(self._ui_vad_active),
                "vad_prob": round(float(self._ui_vad_prob), 3),
                "vad_gain": round(float(self._ui_vad_gain), 2),
                "vad_wave_bars": list(self._ui_wave_bars),
                "vad_wave_gated": list(self._ui_wave_gated),
                "last_utt_bars": list(self._ui_last_utt_bars),
                "last_utt_dur_s": round(float(self._ui_last_utt_dur_s), 2),
                "asr_streaming": bool(self._ui_asr_streaming),
                "asr_text": str(self._ui_asr_text),
                "context_tokens": cur_c,
                "max_context_tokens": max_c,
                "context_usage_ratio": round(cur_c / float(max_c), 4),
                "active_images": int(self._ui_active_images),
                "total_folded_images": int(self._ui_total_folded),
                "total_rule_compressions": int(self._ui_total_rule_compressions),
                "rule_compressed_last": bool(self._ui_rule_compressed_last),
                "temperature": round(float(self.temperature), 3),
                "thinking_mode": str(self.thinking_mode),
                "thinking_effort": str(self.thinking_effort),
                "thinking_budget": int(self.thinking_budget),
                "continue_after_done": bool(self.continue_after_done),
                "enable_reply_tool": bool(self.enable_reply_tool),
                "disable_wait_tool": bool(self.disable_wait_tool),
                "user_turn_count": int(self._user_turn_count),
                "reply_seq": int(self._ui_reply_seq),
                "reply_visible": bool(self._ui_reply_visible),
                "reply_text": str(self._ui_reply_text),
                "reply_continuing_task": bool(self._ui_reply_continuing_task),
                "reply_ts": str(self._ui_reply_ts),
                "image_max": int(self.image_max),
                "fold_size": int(self.fold_size),
                "last_latency_ms": round(float(self._ui_last_latency_ms), 1),
                "last_mtp_tpv": round(float(self._ui_last_mtp_tpv), 2),
                "current_action": self._ui_current_action,
                "trajectory": cur_steps,
                "tasks": tasks_view,
            }
            self._ui_state_bytes = json.dumps(snap, ensure_ascii=False).encode("utf-8")

    def _on_local_asr_partial(self, stream_id: str, text: str, is_final: bool) -> None:
        if not is_final and stream_id != self._active_stream_id:
            return
        self._ui_asr_streaming = not bool(is_final)
        if text or not is_final:
            self._ui_asr_text = text
        self._refresh_ui_snapshot()

    def _ingest_step_ui_telemetry(
        self,
        out: Dict[str, Any],
        *,
        phase: str,
        latency_ms: float,
        lines: List[str],
        term_status: Optional[str],
        exec_results: Optional[List[str]] = None,
        voice_note: str = "",
        asr_text: str = "",
        audio_dur_s: float = 0.0,
        utt_bars: Optional[List[float]] = None,
    ) -> None:
        if "context_tokens" in out:
            self._ui_context_tokens = int(out["context_tokens"])
        if "max_context_tokens" in out:
            self._ui_max_context_tokens = int(out["max_context_tokens"])
        if "active_images" in out:
            self._ui_active_images = int(out["active_images"])
        if "total_folded_images" in out:
            self._ui_total_folded = int(out["total_folded_images"])
        if "total_rule_compressions" in out:
            self._ui_total_rule_compressions = int(out["total_rule_compressions"])
        self._ui_rule_compressed_last = bool(out.get("rule_compressed_this_step", False))
        self._ui_last_latency_ms = float(latency_ms)
        self._ui_last_mtp_tpv = float(out.get("mtp_spec_stats", {}).get("tokens_per_verify", 0.0) or 0.0)

        parsed_obj = out.get("parsed") or {}
        is_reply = bool(out.get("is_reply_tool") or parsed_obj.get("tool_name") == "reply")
        plain_non_tool_reply = (
            (not is_reply)
            and (not parsed_obj.get("has_tool_call"))
            and (not lines)
            and str(parsed_obj.get("spoken_response") or out.get("raw_output") or "").strip()
        )
        reply_content = str(
            out.get("reply_text")
            or (parsed_obj.get("arguments") or {}).get("text")
            or (plain_non_tool_reply if plain_non_tool_reply else "")
        ).strip()
        if (is_reply or bool(plain_non_tool_reply)) and reply_content:
            cont_gui = (term_status == "REPLY_CONTINUE")
            self._ui_reply_seq += 1
            self._ui_reply_visible = True
            self._ui_reply_text = reply_content
            self._ui_reply_continuing_task = cont_gui
            self._ui_reply_ts = time.strftime("%H:%M:%S")
            cmd_txt = f"💬 回复: {reply_content}"
        else:
            cmd_txt = "; ".join(lines) if lines else (term_status or "noop")
            if out.get("screen_unchanged"):
                cmd_txt = f"[屏幕未变提示] {cmd_txt}"
        if "user_turn_count" in out and int(out["user_turn_count"]) > 0:
            self._user_turn_count = max(self._user_turn_count, int(out["user_turn_count"]))
        u_turn = max(1, int(self._user_turn_count))
        if self._ui_rule_compressed_last:
            badge = "80%规则压缩"
            cmd_txt = f"[>80%压缩: 视觉Fold+保留最近20轮] {cmd_txt}"
        elif out.get("folded_this_step"):
            badge = f"视觉Fold({self.fold_size})"
            cmd_txt = f"[折叠远端截图] {cmd_txt}"
        elif is_reply:
            badge = f"User#{u_turn}·💬续做" if term_status == "REPLY_CONTINUE" else f"User#{u_turn}·💬回复"
        elif phase.startswith("followup_user_turn_"):
            t_num = phase.rsplit("_", 1)[-1]
            badge = f"User#{t_num}·续聊"
        elif "voice" in phase:
            badge = f"User#{u_turn}·打断" if "barge" in phase else f"User#{u_turn}·语音"
        else:
            badge = "ReAct"

        raw_out = str(out.get("raw_output") or "").strip()
        parsed_d = out.get("parsed") or {}
        action_txt = str(parsed_d.get("spoken_response") or "").strip()
        tc_idx = raw_out.find("<tool_call>")
        if not action_txt and tc_idx > 0:
            action_txt = raw_out[:tc_idx].strip()
        tc_raw = raw_out[tc_idx:].strip() if tc_idx >= 0 else raw_out
        think_txt = str(out.get("thinking_text") or "").strip()
        think_toks = int(out.get("thinking_tokens") or 0)
        th_mode = str(out.get("thinking_mode") or self.thinking_mode)
        th_eff = str(out.get("thinking_effort") or self.thinking_effort)
        th_bud = int(out.get("thinking_budget") or self.thinking_budget)
        think_label = "non-thinking" if th_mode != "thinking" else f"{th_eff}·{think_toks}/{th_bud}tok"
        exec_det = "; ".join(exec_results) if exec_results else cmd_txt
        if asr_text:
            cmd_display = f"🗣️「{asr_text}」→ {cmd_txt}"
        else:
            cmd_display = cmd_txt

        self._ui_traj_seq += 1
        item = {
            "id": self._ui_traj_seq,
            "task_id": int(self._ui_current_task_id),
            "step": int(out.get("step") or self._ui_traj_seq),
            "phase": phase,
            "latency_ms": round(float(latency_ms), 1),
            "server_ms": round(float(out.get("server_wall_eot_to_tool_ms") or 0.0), 1),
            "hear_ms": round(float(out.get("hear_tower_ms") or 0.0), 1),
            "prefill_ms": round(float(out.get("prefill_ms") or 0.0), 1),
            "decode_ms": round(float(out.get("decode_ms") or 0.0), 1),
            "mtp_tpv": round(float(self._ui_last_mtp_tpv), 2),
            "context_tokens": int(self._ui_context_tokens),
            "command": cmd_display,
            "exec_detail": exec_det,
            "action_text": action_txt,
            "tool_call_raw": tc_raw,
            "thinking_text": think_txt,
            "thinking_tokens": think_toks,
            "thinking_label": think_label,
            "voice_note": voice_note,
            "asr_text": asr_text,
            "audio_dur_s": round(float(audio_dur_s), 2),
            "utt_bars": list(utt_bars) if utt_bars else [],
            "badge": badge,
            "ts_str": time.strftime("%H:%M:%S"),
        }
        with self._ui_lock:
            self._ui_trajectory.append(item)
            if len(self._ui_trajectory) > 200:
                self._ui_trajectory = self._ui_trajectory[-120:]
            if not self._ui_tasks:
                self._ui_tasks.append(
                    {
                        "task_id": self._ui_current_task_id,
                        "title": f"任务 #{self._ui_current_task_id}",
                        "status": "进行中",
                        "started_at": item["ts_str"],
                        "session_id": self.session_id,
                        "steps": [],
                    }
                )
            cur_task = self._ui_tasks[-1]
            cur_task["steps"].append(item)
            if voice_note and len(cur_task["steps"]) == 1:
                cur_task["title"] = f"任务 #{cur_task['task_id']}"
            if term_status == "DONE":
                cur_task["status"] = (
                    f"待续聊({u_turn}轮)" if self.continue_after_done else f"已完成({u_turn}轮)"
                )
            elif term_status in ("FAIL", "CALL_USER"):
                cur_task["status"] = f"{term_status}·{u_turn}轮"
            else:
                cur_task["status"] = f"进行中(第{u_turn}轮)"

        if term_status in ("DONE", "FAIL", "CALL_USER"):
            if self.continue_after_done:
                self._ui_current_action = f"[{term_status}·未清空] 第{max(1, self._user_turn_count)}轮完成 — 直接开口即新增第{max(1, self._user_turn_count) + 1}轮 User 对话"
            else:
                self._ui_current_action = f"[{term_status}] {cmd_txt}"
            if self.listening_enabled.is_set() and not self.paused_event.is_set():
                self._ui_mode = "LISTENING"
        elif term_status == "REPLY_DONE":
            self._ui_current_action = f"💬 已回复用户 — 正在监听下一轮语音..."
            if self.listening_enabled.is_set() and not self.paused_event.is_set():
                self._ui_mode = "LISTENING"
        elif term_status == "REPLY_CONTINUE":
            self._ui_current_action = f"💬 已回复用户 — 正在继续完成之前未做完的 GUI 操作..."
        else:
            self._ui_current_action = cmd_txt
        self._refresh_ui_snapshot()

    def update_live_config(
        self,
        *,
        temperature: Optional[float] = None,
        thinking_mode: Optional[str] = None,
        thinking_effort: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        continue_after_done: Optional[bool] = None,
        enable_reply_tool: Optional[bool] = None,
        disable_wait_tool: Optional[bool] = None,
        image_max: Optional[int] = None,
        fold_size: Optional[int] = None,
        mic_device_id: Optional[int] = None,
        compress_threshold_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        need_deferred_reset = False
        sys_schema_toggled = False
        if disable_wait_tool is not None:
            new_dw = bool(disable_wait_tool)
            if new_dw != self.disable_wait_tool:
                self.disable_wait_tool = new_dw
                sys_schema_toggled = True
                self._pre_encoded_frame_id = ""
                self._ui_current_action = (
                    "已从 System Prompt 去掉 wait 动作 — 模型将直接交互、不再输出 wait 2~5s 等待"
                    if new_dw
                    else "已恢复 System Prompt 中的 wait 动作"
                )
        if enable_reply_tool is not None:
            new_rep = bool(enable_reply_tool)
            if new_rep != self.enable_reply_tool:
                self.enable_reply_tool = new_rep
                sys_schema_toggled = True
                self._pre_encoded_frame_id = ""
                self._ui_current_action = (
                    "已开启「Reply对话」工具 — 非GUI对话将弹窗回复，若有未完成操作回复后自动继续做完"
                    if new_rep
                    else "已关闭「Reply对话」工具 — 恢复纯 computer_use 桌面控制模式"
                )
        if continue_after_done is not None:
            new_cad = bool(continue_after_done)
            if new_cad != self.continue_after_done:
                self.continue_after_done = new_cad
                if new_cad:
                    # Cancel any pending post-DONE new-task split if session is still alive, or let user continue seamlessly
                    if not self._next_voice_opens_new_task:
                        self._ui_current_action = "已开启「Done后续聊」— 每次完成后保留上下文，继续说话将新增一轮 User 对话"
                    else:
                        self._ui_current_action = "已开启「Done后续聊」— 从下一轮开始每次 Done 后均保留上下文续聊"
                else:
                    self._ui_current_action = "已切换为「Done后清空」— 每次任务 Done 后自动清空上下文开启新任务"
                    if self._last_turn_finished_done and not self.goal_running.is_set():
                        need_deferred_reset = True
        if mic_device_id is not None:
            new_dev = None if int(mic_device_id) < 0 else int(mic_device_id)
            if new_dev != self.mic_device:
                self.mic_device = new_dev
                self._mic_devices_list = self._discover_mic_devices()
                self._mic_reopen_event.set()
                self._ui_current_action = f"已切换麦克风为: {self._active_mic_name()}"
        if temperature is not None:
            self.temperature = max(0.0, min(2.0, float(temperature)))
        if thinking_mode is not None:
            m_low = str(thinking_mode).strip().lower()
            if m_low in ("non-thinking", "none", "off"):
                self.thinking_mode = "non-thinking"
            elif m_low in ("low", "medium", "xhigh"):
                self.thinking_mode = "thinking"
                self.thinking_effort = m_low
            elif m_low == "thinking":
                self.thinking_mode = "thinking"
        if thinking_effort is not None:
            e_low = str(thinking_effort).strip().lower()
            if e_low == "non-thinking":
                self.thinking_mode = "non-thinking"
            elif e_low in ("low", "medium", "xhigh"):
                self.thinking_effort = e_low
        if thinking_budget is not None:
            self.thinking_budget = max(16, min(2048, int(thinking_budget)))
        if image_max is not None:
            self.image_max = max(4, min(64, int(image_max)))
        if fold_size is not None:
            self.fold_size = max(1, min(64, int(fold_size)))
        self._refresh_ui_snapshot()

        def _sync_remote() -> None:
            if need_deferred_reset:
                try:
                    self.reset_session(create_new_ui_task=False)
                    self._next_voice_opens_new_task = True
                    return
                except Exception:
                    pass
            payload: Dict[str, Any] = {
                "session_id": self.session_id,
                "temperature": self.temperature,
                "thinking_mode": self.thinking_mode,
                "thinking_effort": self.thinking_effort,
                "thinking_budget": self.thinking_budget,
                "enable_reply_tool": self.enable_reply_tool,
                "disable_wait_tool": self.disable_wait_tool,
                "image_max": self.image_max,
                "fold_size": self.fold_size,
            }
            if compress_threshold_ratio is not None:
                payload["compress_threshold_ratio"] = float(compress_threshold_ratio)
            try:
                r = self._post_main("/v1/duplex/config", payload)
                if r.status_code == 200:
                    d = r.json()
                    if "context_tokens" in d:
                        self._ui_context_tokens = int(d["context_tokens"])
                    if "max_context_tokens" in d:
                        self._ui_max_context_tokens = int(d["max_context_tokens"])
                    self._refresh_ui_snapshot()
                    if sys_schema_toggled and not self.goal_running.is_set():
                        f_rt, fid_rt = self.grab_frame(force_keep=True)
                        self.async_pre_encode_screen(f_rt, fid_rt)
            except Exception:
                pass

        threading.Thread(target=_sync_remote, daemon=True).start()
        return {
            "status": "ok",
            "temperature": self.temperature,
            "thinking_mode": self.thinking_mode,
            "thinking_effort": self.thinking_effort,
            "thinking_budget": self.thinking_budget,
            "continue_after_done": self.continue_after_done,
            "enable_reply_tool": self.enable_reply_tool,
            "disable_wait_tool": self.disable_wait_tool,
            "user_turn_count": self._user_turn_count,
            "image_max": self.image_max,
            "fold_size": self.fold_size,
        }

    def _on_esc_killswitch(self) -> None:
        print("\n[KillSwitch] ESC x2 detected! Stopping current task (HUD & Agent stay connected).", flush=True)
        self.control_action("stop")

    def control_action(self, action: str) -> Dict[str, Any]:
        act = str(action).strip().lower()
        if act == "start":
            was_stopped = self._start_creates_new_task or self.killswitch.stopped
            self._start_creates_new_task = False
            self.killswitch._stopped.clear()
            self.killswitch.reason = None
            self.stop_goal_event.clear()
            self.paused_event.clear()
            self.listening_enabled.set()
            if was_stopped:
                # Stopping and clicking Start again opens a brand-new Task while keeping all prior task trajectories!
                new_tid = self._begin_new_ui_task(status="监听中", force_new=True)
                self._ui_mode = "LISTENING"
                self._ui_current_action = f"已开启新任务 #{new_tid} — 请直接开口说出指令"
                self._refresh_ui_snapshot()

                def _rst_for_new_task() -> None:
                    try:
                        self.reset_session(
                            image_max=self.image_max,
                            fold_size=self.fold_size,
                            temperature=self.temperature,
                            create_new_ui_task=False,
                        )
                    except Exception:
                        pass

                threading.Thread(target=_rst_for_new_task, daemon=True).start()
            else:
                with self._ui_lock:
                    if self._ui_tasks and self._ui_tasks[-1]["status"] in ("待命", "已暂停"):
                        self._ui_tasks[-1]["status"] = "进行中" if self.goal_running.is_set() else "监听中"
                self._ui_mode = "ACTING" if self.goal_running.is_set() else "LISTENING"
                self._ui_current_action = "纯语音监听已开启 — 请直接开口说出指令"
                self._refresh_ui_snapshot()

                def _warm_screen() -> None:
                    try:
                        f, fid = self.grab_frame(force_keep=True)
                        self.async_pre_encode_screen(f, fid)
                    except Exception:
                        pass

                threading.Thread(target=_warm_screen, daemon=True).start()
        elif act == "pause":
            self.paused_event.set()
            self._vad_reset_event.set()
            self.barge_in_speaking.clear()
            self.executor.release_all()
            with self._ui_lock:
                if self._ui_tasks and self._ui_tasks[-1]["status"] in ("进行中", "监听中"):
                    self._ui_tasks[-1]["status"] = "已暂停"
            self._ui_mode = "PAUSED"
            self._ui_current_action = "已暂停 — 点击「▶ 继续」恢复语音与动作执行"
            self._refresh_ui_snapshot()
        elif act == "stop":
            self.stop_goal_event.set()
            self._vad_reset_event.set()
            self.paused_event.clear()
            self.listening_enabled.clear()
            self.barge_in_speaking.clear()
            while not self.utterance_queue.empty():
                try:
                    self.utterance_queue.get_nowait()
                except queue.Empty:
                    break
            self.executor.release_all()
            with self._ui_lock:
                if self._ui_tasks:
                    self._ui_tasks[-1]["status"] = "已停止"
            self._start_creates_new_task = True
            self._ui_mode = "STOPPED"
            self._ui_current_action = "已停止当前任务 — 点击「▶ 开始」将自动开启新任务"
            self._refresh_ui_snapshot()
        elif act in ("reset", "new_task"):
            self.killswitch._stopped.clear()
            self.killswitch.reason = None
            self.stop_goal_event.set()
            self.paused_event.clear()
            self.barge_in_speaking.clear()
            while not self.utterance_queue.empty():
                try:
                    self.utterance_queue.get_nowait()
                except queue.Empty:
                    break
            self.executor.release_all()
            new_tid = self._begin_new_ui_task(
                status="监听中" if self.listening_enabled.is_set() else "待命",
                close_prev_status="已归档",
                force_new=True,
            )
            self._start_creates_new_task = False
            self._ui_current_action = f"正在为新任务 #{new_tid} 初始化远端 128K 会话..."
            self._refresh_ui_snapshot()

            def _do_rst() -> None:
                try:
                    self.reset_session(
                        image_max=self.image_max,
                        fold_size=self.fold_size,
                        temperature=self.temperature,
                        create_new_ui_task=False,
                    )
                    self.stop_goal_event.clear()
                    self._ui_mode = "LISTENING" if self.listening_enabled.is_set() else "IDLE"
                    self._ui_current_action = (
                        f"新任务 #{new_tid} 就绪 (128K) — 请直接开口说话"
                        if self.listening_enabled.is_set()
                        else f"新任务 #{new_tid} 就绪 — 点击「▶ 开始」监听语音"
                    )
                    self._refresh_ui_snapshot()
                except Exception as exc:
                    self._ui_current_action = f"重置异常: {exc}"
                    self._refresh_ui_snapshot()

            threading.Thread(target=_do_rst, daemon=True).start()
        elif act == "dismiss_reply":
            self._ui_reply_visible = False
            self._refresh_ui_snapshot()
        elif act == "clear_history":
            with self._ui_lock:
                self._ui_trajectory.clear()
                cur_status = "监听中" if self.listening_enabled.is_set() else "待命"
                self._ui_task_seq = 1
                self._ui_current_task_id = 1
                self._ui_tasks = [
                    {
                        "task_id": 1,
                        "title": "任务 #1",
                        "status": cur_status,
                        "started_at": time.strftime("%H:%M:%S"),
                        "session_id": self.session_id,
                        "steps": [],
                    }
                ]
            self._refresh_ui_snapshot()
        return {"status": "ok", "action": act, "mode": self._ui_mode, "current_task_id": self._ui_current_task_id}

    def _start_ui_bridge_server(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        agent_ref = self

        class _UIBridgeHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _reply(self, code: int, raw: bytes) -> None:
                hdr = (
                    f"HTTP/1.1 {code} OK\r\n"
                    f"Content-Type: application/json; charset=utf-8\r\n"
                    f"Content-Length: {len(raw)}\r\n"
                    f"Connection: keep-alive\r\n\r\n"
                ).encode("latin-1")
                self.wfile.write(hdr + raw)
                self.wfile.flush()

            def do_GET(self) -> None:
                if self.path.startswith("/api/state"):
                    self._reply(200, agent_ref._ui_state_bytes)
                else:
                    self._reply(404, b'{"error":"not_found"}')

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
                if self.path == "/api/control":
                    out = agent_ref.control_action(str(body.get("action", "")))
                    self._reply(200, json.dumps(out).encode("utf-8"))
                elif self.path == "/api/config":
                    out = agent_ref.update_live_config(
                        temperature=body.get("temperature"),
                        thinking_mode=body.get("thinking_mode"),
                        thinking_effort=body.get("thinking_effort"),
                        thinking_budget=body.get("thinking_budget"),
                        continue_after_done=body.get("continue_after_done"),
                        enable_reply_tool=body.get("enable_reply_tool"),
                        disable_wait_tool=body.get("disable_wait_tool"),
                        image_max=body.get("image_max"),
                        fold_size=body.get("fold_size"),
                        mic_device_id=body.get("mic_device_id"),
                        compress_threshold_ratio=body.get("compress_threshold_ratio"),
                    )
                    self._reply(200, json.dumps(out).encode("utf-8"))
                else:
                    self._reply(404, b'{"error":"not_found"}')

        class _ReuseServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        try:
            srv = _ReuseServer(("127.0.0.1", self.ui_port), _UIBridgeHandler)
            self._ui_http_srv = srv
            threading.Thread(target=srv.serve_forever, name="skydive-hud-ipc", daemon=True).start()
        except OSError as exc:
            raise RuntimeError(f"HUD port {self.ui_port} unavailable. Choose --ui-port or close the other client.") from exc

    def launch_hud_app(self) -> None:
        import subprocess

        app_bin = THIS_DIR / "SkydiveHUD.app" / "Contents" / "MacOS" / "SkydiveHUD"
        if not app_bin.is_file():
            return
        # The HUD can restart a disconnected agent from a different working directory.
        env = os.environ.copy()
        env["SKYDIVE_SERVER_URL"] = self.server_url
        env["SKYDIVE_PYTHON"] = sys.executable
        env["SKYDIVE_HUD_DRY_RUN"] = "0" if self.live else "1"
        for key in ("SKYDIVE_MODEL", "SKYDIVE_MAC_ASSETS"):
            if env.get(key):
                env[key] = str(Path(env[key]).expanduser().resolve())
        self._hud_proc = subprocess.Popen(
            [str(app_bin), "--port", str(self.ui_port)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _ensure_bin_conn_locked(self) -> socket.socket:
        import urllib.parse

        if self._bin_conn is None:
            u = urllib.parse.urlparse(self.server_url)
            s = socket.create_connection((u.hostname or "127.0.0.1", u.port or 18086), timeout=90.0)
            try:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 262144)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)
            except Exception:
                pass
            self._bin_conn = s
        return self._bin_conn

    @staticmethod
    def _read_http11_json_response(sock: socket.socket) -> Tuple[int, bytes]:
        buf = bytearray()
        hdr_end = -1
        while hdr_end < 0:
            chunk = sock.recv(16384)
            if not chunk:
                raise ConnectionError("EOF reading HTTP/1.1 response header")
            buf.extend(chunk)
            hdr_end = buf.find(b"\r\n\r\n")
        hdr_raw = bytes(buf[:hdr_end]).decode("latin-1")
        body = bytearray(buf[hdr_end + 4 :])
        lines = hdr_raw.split("\r\n")
        status_code = int(lines[0].split(" ", 2)[1])
        content_len = 0
        for ln in lines[1:]:
            if ln.lower().startswith("content-length:"):
                content_len = int(ln.split(":", 1)[1].strip())
                break
        while len(body) < content_len:
            chunk = sock.recv(min(65536, content_len - len(body)))
            if not chunk:
                raise ConnectionError("EOF reading HTTP/1.1 response body")
            body.extend(chunk)
        return status_code, bytes(body[:content_len])

    def _ping_main_keepalive(self) -> None:
        if not self._main_lock.acquire(blocking=False):
            return
        try:
            self.http_main.get("/health")
            sock = self._ensure_bin_conn_locked()
            ping = f"GET /health HTTP/1.1\r\nHost: {self._http_host}\r\nConnection: keep-alive\r\n\r\n"
            sock.sendall(ping.encode("ascii"))
            self._read_http11_json_response(sock)
        except Exception:
            try:
                if self._bin_conn is not None:
                    self._bin_conn.close()
            except Exception:
                pass
            self._bin_conn = None
        finally:
            self._main_lock.release()

    def _post_main(self, path: str, payload: Dict[str, Any]) -> httpx.Response:
        with self._main_lock:
            return self.http_main.post(path, json=payload)

    def _post_main_bin_step_dict(self, jpeg_bytes: bytes, fid: str, max_new_tokens: int = 96) -> Dict[str, Any]:
        """True single-syscall `sock.sendall(hdr_bytes + jpeg_bytes)` raw HTTP/1.1 Keep-Alive ReAct step
        (bypasses Python 3.12 `http.client` header/8KB-chunk splitting that triggered 3x40ms Delayed-ACK on SSH direct-tcpip!)."""
        temp_line = f"X-Temperature: {self.temperature:.4f}\r\n" if self.temperature > 1e-5 else ""
        think_lines = (
            f"X-Thinking-Mode: thinking\r\n"
            f"X-Thinking-Effort: {self.thinking_effort}\r\n"
            f"X-Thinking-Budget: {self.thinking_budget}\r\n"
            if self.thinking_mode == "thinking"
            else ""
        )
        dw_line = "X-Disable-Wait-Tool: 1\r\n" if self.disable_wait_tool else ""
        hdr_bytes = (
            f"POST /v1/duplex/step_live_bin HTTP/1.1\r\n"
            f"Host: {self._http_host}\r\n"
            f"Connection: keep-alive\r\n"
            f"Content-Type: image/jpeg\r\n"
            f"X-Session-Id: {self.session_id}\r\n"
            f"X-Frame-Id: {fid}\r\n"
            f"X-Lang: {self.lang}\r\n"
            f"X-Max-New-Tokens: {max_new_tokens}\r\n"
            f"{temp_line}"
            f"{think_lines}"
            f"{dw_line}"
            f"Content-Length: {len(jpeg_bytes)}\r\n\r\n"
        ).encode("ascii")
        pkt = hdr_bytes + jpeg_bytes
        with self._main_lock:
            for attempt in range(2):
                try:
                    sock = self._ensure_bin_conn_locked()
                    sock.sendall(pkt)
                    code, raw = self._read_http11_json_response(sock)
                    if code != 200:
                        raise RuntimeError(f"step_live_bin HTTP {code}: {raw[:300]!r}")
                    return json.loads(raw.decode("utf-8"))
                except Exception:
                    try:
                        if self._bin_conn is not None:
                            self._bin_conn.close()
                    except Exception:
                        pass
                    self._bin_conn = None
                    if attempt == 1:
                        raise
            raise RuntimeError("unreachable")

    def check_server_health(self) -> Dict[str, Any]:
        r = self.http_main.get("/health")
        r.raise_for_status()
        info = r.json()
        print(
            f"[MacAgent] Connected to Skydive-Neo: model={info.get('model')} "
            f"protocol={info.get('protocol', 'auto')} l0_embed={info.get('l0_embed', False)} "
            f"gpu={info.get('gpu_name')} mtp_k={info.get('mtp_draft_k')} "
            f"cuda_graph_mtp={info.get('cuda_graph_mtp_enabled')}",
            flush=True,
        )
        return info

    def reset_session(
        self,
        session_id: Optional[str] = None,
        *,
        image_max: Optional[int] = None,
        fold_size: Optional[int] = None,
        temperature: Optional[float] = None,
        thinking_mode: Optional[str] = None,
        thinking_effort: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        compress_threshold_ratio: float = 0.80,
        create_new_ui_task: bool = True,
    ) -> str:
        with self._reset_lock:
            if image_max is not None:
                self.image_max = int(image_max)
            if fold_size is not None:
                self.fold_size = int(fold_size)
            if temperature is not None:
                self.temperature = float(temperature)
            if thinking_mode is not None:
                self.thinking_mode = str(thinking_mode)
            if thinking_effort is not None:
                self.thinking_effort = str(thinking_effort)
            if thinking_budget is not None:
                self.thinking_budget = int(thinking_budget)
            self._next_voice_opens_new_task = False
            self._user_turn_count = 0
            self._last_turn_finished_done = False
            self._local_unfinished_gui_task = False
            self._remote_step_count = 0
            self._pending_rollback_step = 0
            self._pre_encoded_at_step = 0
            self.session_id = session_id or f"mac_skydive4t_{uuid.uuid4().hex[:8]}"
            if create_new_ui_task:
                self._begin_new_ui_task(
                    status="监听中" if self.listening_enabled.is_set() else "待命",
                    close_prev_status=None,
                )
            else:
                with self._ui_lock:
                    if self._ui_tasks and len(self._ui_tasks[-1].get("steps", [])) == 0:
                        self._ui_tasks[-1]["session_id"] = self.session_id
            self._pre_encoded_frame_id = ""
            f0, fid0 = self.grab_frame(force_keep=True)
            r = self._post_main(
                "/v1/duplex/reset",
                {
                    "session_id": self.session_id,
                    "screen_w": f0.width,
                    "screen_h": f0.height,
                    "image_max": int(self.image_max),
                    "fold_size": int(self.fold_size),
                    "temperature": float(self.temperature),
                    "thinking_mode": str(self.thinking_mode),
                    "thinking_effort": str(self.thinking_effort),
                    "thinking_budget": int(self.thinking_budget),
                    "enable_reply_tool": bool(self.enable_reply_tool),
                    "disable_wait_tool": bool(self.disable_wait_tool),
                    "compress_threshold_ratio": float(compress_threshold_ratio),
                },
            )
            r.raise_for_status()
            d = r.json()
            self._ui_context_tokens = int(d.get("context_tokens", 1231))
            self._ui_max_context_tokens = int(d.get("max_context_tokens", 131072))
            self._ui_active_images = int(d.get("active_images", 0))
            self._ui_total_folded = int(d.get("total_folded_images", 0))
            self._ui_total_rule_compressions = int(d.get("total_rule_compressions", 0))
            self._refresh_ui_snapshot()
            # Warm single-sendall binary ReAct socket & pre-encode initial desktop screen right away!
            self._ping_main_keepalive()
            self.async_pre_encode_screen(f0, fid0)
            return self.session_id

    def grab_frame(self, *, force_keep: bool = False) -> Tuple[Frame, str]:
        with self._capture_lock:
            img = self.cap_backend.grab(self.display, self.max_edge)
            t_now = self.clock.now()
            keep, changed, diff = self.change_gate.check(img, t_now)
            if not keep and not force_keep and self._latest_frame is not None:
                return self._latest_frame, self._latest_frame_id
            jpg = encode_jpeg(img, quality=self.jpeg_quality)
            self._frame_seq += 1
            fid = f"f{self._frame_seq}_{hashlib.md5(jpg).hexdigest()[:10]}"
            frame = Frame(
                jpeg=jpg,
                width=img.width,
                height=img.height,
                t=t_now,
                seq=self._frame_seq,
                display=self.display,
                changed=changed,
                diff=diff,
            )
            self._latest_frame = frame
            self._latest_frame_id = fid
            return frame, fid

    def _do_pre_encode_screen(self, sid: str, frame: Frame, fid: str) -> None:
        with self._screen_lock:
            if self._pre_encoded_frame_id == fid or sid != self.session_id:
                return
            try:
                r = self.http_screen.post(
                    "/v1/duplex/pre_encode_screen",
                    json={
                        "session_id": sid,
                        "frame_id": fid,
                        "screenshot": frame.b64(),
                    },
                )
                if r.status_code == 200:
                    self._pre_encoded_frame_id = fid
                    self._pre_encoded_at_step = self._remote_step_count
            except Exception:
                pass

    def async_pre_encode_screen(self, frame: Frame, fid: str) -> threading.Thread:
        sid = self.session_id
        th = threading.Thread(target=self._do_pre_encode_screen, args=(sid, frame, fid), daemon=True)
        th.start()
        return th

    def _do_pre_stream_audio(self, sid: str, stream_id: str, pcm16_delta: bytes, offset_bytes: int) -> None:
        with self._audio_lock:
            if sid != self.session_id or stream_id != self._active_stream_id:
                return
            if self._acked_stream_bytes.get(stream_id, 0) != offset_bytes:
                return
            try:
                r = self.http_audio.post(
                    "/v1/duplex/pre_stream_audio",
                    json={
                        "session_id": sid,
                        "stream_id": stream_id,
                        "pcm16_delta_b64": base64.b64encode(pcm16_delta).decode("ascii"),
                        "offset_bytes": offset_bytes,
                        "lang": self.lang,
                    },
                )
                if r.status_code == 200:
                    self._acked_stream_bytes[stream_id] = int(
                        r.json().get("acked_bytes", offset_bytes + len(pcm16_delta))
                    )
            except Exception:
                pass

    def async_pre_stream_audio(self, stream_id: str, pcm16_delta: bytes, offset_bytes: int) -> threading.Thread:
        sid = self.session_id
        th = threading.Thread(
            target=self._do_pre_stream_audio,
            args=(sid, stream_id, pcm16_delta, offset_bytes),
            daemon=True,
        )
        th.start()
        return th

    async def _execute_lines_on_mac(self, lines: List[str], frame: Frame) -> List[str]:
        """Validate via `open-skydive` `SafetyGate` and inject via `QuartzBackend` (`OUR_TAG`).
        Any `wait <ms>` command is sliced into 20ms interruptible intervals so user voice interrupts within <20ms!"""
        executed: List[str] = []
        for ln in lines:
            if self.killswitch.stopped or self.barge_in_speaking.is_set() or not self.utterance_queue.empty():
                self.executor.release_all()
                break
            parsed_cmd = parse_line(ln)
            if isinstance(parsed_cmd, Rejected) or parsed_cmd is None:
                executed.append(f"rejected:{ln}")
                continue
            assert isinstance(parsed_cmd, Command)
            verdict = self.safety_gate.rule_check(parsed_cmd)
            if verdict is not None and verdict.action == "deny":
                print(f"[SafetyGate] BLOCKED command {ln!r}: {verdict.reason}", flush=True)
                executed.append(f"denied:{ln}")
                continue
            if ln.strip().lower().startswith("wait "):
                try:
                    wait_ms = max(0, int(float(ln.strip().split()[1])))
                except Exception:
                    wait_ms = 150
                waited_ms = 0
                interrupted_w = False
                while waited_ms < wait_ms:
                    if (
                        self.killswitch.stopped
                        or self.stop_goal_event.is_set()
                        or self.barge_in_speaking.is_set()
                        or not self.utterance_queue.empty()
                    ):
                        interrupted_w = True
                        break
                    step_sl = min(20, wait_ms - waited_ms)
                    await asyncio.sleep(step_sl / 1000.0)
                    waited_ms += step_sl
                executed.append(f"{ln} -> {'interrupted' if interrupted_w else 'ok'}")
                if interrupted_w:
                    break
                continue
            res = await self.executor.execute(parsed_cmd, frame)
            executed.append(f"{ln} -> {'ok' if not res.error else res.error}")
        return executed

    def _record_metric(self, rec: Dict[str, Any]) -> None:
        self.metrics_log.append(rec)
        if self.log_jsonl is not None:
            with self.log_jsonl.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    async def run_voice_packet_and_autonomous_loop(self, pkt: VoiceUtterancePacket) -> List[Dict[str, Any]]:
        """Process one pure-voice utterance (initial command OR mid-task interrupt) and drive Mac until goal completes or next voice interrupt arrives!"""
        step_records: List[Dict[str, Any]] = []
        if pkt.user_turn_index > 0:
            was_post_done_followup = bool(pkt.was_post_done_followup)
            cur_turn_idx = int(pkt.user_turn_index)
        else:
            if self._next_voice_opens_new_task:
                self._next_voice_opens_new_task = False
                self._user_turn_count = 0
                self._begin_new_ui_task(status="进行中(第1轮)", force_new=True)
            was_post_done_followup = bool(self._last_turn_finished_done and self._user_turn_count >= 1)
            self._user_turn_count += 1
            self._last_turn_finished_done = False
            cur_turn_idx = self._user_turn_count
        self.stop_goal_event.clear()
        self.goal_running.set()
        self._ui_mode = "ACTING"
        self._refresh_ui_snapshot()
        try:
            rb_step = int(self._pending_rollback_step)
            self._pending_rollback_step = 0
            frame, fid = (self._latest_frame, self._latest_frame_id) if self._latest_frame else self.grab_frame(force_keep=True)
            assert frame is not None
            # Dedicated _screen_lock guarantees pre_encode_screen never blocked behind pre_stream_audio!
            # When `rb_step > 0`, `_rollback_unexecuted_gui_step` restores `SLOT_LIVE` in <0.08ms and `step_live`
            # reuses `eff_mid_b["vis_emb"]` from `VAD Start`'s `pre_encode_screen`, keeping `ScreenPre=True`!
            expected_step = max(0, rb_step - 1) if rb_step > 0 else self._remote_step_count
            with self._screen_lock:
                already_pre = (
                    self._pre_encoded_frame_id == fid
                    and self._pre_encoded_at_step in (self._remote_step_count, expected_step)
                )
            with self._audio_lock:
                acked_bytes = self._acked_stream_bytes.pop(pkt.stream_id, 0)

            t_http_send = time.monotonic()
            if 0 < acked_bytes <= len(pkt.pcm16_bytes):
                delta_bytes = pkt.pcm16_bytes[acked_bytes:]
                off_bytes = acked_bytes
            else:
                delta_bytes = pkt.pcm16_bytes
                off_bytes = 0
            payload: Dict[str, Any] = {
                "session_id": self.session_id,
                "frame_id": fid,
                "stream_id": pkt.stream_id,
                "pcm16_delta_b64": base64.b64encode(delta_bytes).decode("ascii"),
                "pcm16_offset_bytes": off_bytes,
                "pcm16_16k_b64": base64.b64encode(pkt.pcm16_bytes).decode("ascii"),
                "lang": self.lang,
                "fast_direct_tool_call": self.fast_direct_tool_call,
                "max_new_tokens": 512,
                "temperature": self.temperature,
                "thinking_mode": self.thinking_mode,
                "thinking_effort": self.thinking_effort,
                "thinking_budget": self.thinking_budget,
                "enable_reply_tool": self.enable_reply_tool,
                "disable_wait_tool": self.disable_wait_tool,
            }
            if rb_step > 0:
                payload["rollback_unexecuted_step"] = rb_step
            if not already_pre:
                payload["screenshot"] = frame.b64()

            resp = await asyncio.to_thread(self._post_main, "/v1/duplex/step_live", payload)
            resp.raise_for_status()
            out = resp.json()
            self._remote_step_count = int(out.get("step") or self._remote_step_count)
            t_http_done = time.monotonic()

            lines, term_status = qwen38_parsed_to_openskydive_lines(
                out["parsed"], disable_wait_tool=self.disable_wait_tool
            )
            if term_status in ("REPLY_DONE", "REPLY_CONTINUE"):
                # If a previous computer_use GUI task was still unfinished before this conversational turn,
                # guarantee we resume & finish it right after replying!
                if self._local_unfinished_gui_task or bool(out.get("should_continue_gui")):
                    term_status = "REPLY_CONTINUE"
            elif term_status in ("DONE", "FAIL"):
                self._local_unfinished_gui_task = False
            elif lines:
                self._local_unfinished_gui_task = True

            # Capture exact timestamp when first OS control action starts executing on Mac!
            t_ctrl_start = time.monotonic()
            exec_results = await self._execute_lines_on_mac(lines, frame) if lines else []
            t_ctrl_end = time.monotonic()

            eot_to_ctrl_start_ms = round((t_ctrl_start - pkt.vad_detect_end_mono) * 1000.0, 1)
            true_speech_end_to_ctrl_ms = round((t_ctrl_start - pkt.speech_end_mono) * 1000.0, 1)
            http_rtt_ms = round((t_http_done - t_http_send) * 1000.0, 1)

            voice_phase = (
                "barge_in_voice_pivot"
                if pkt.is_barge_in
                else (f"followup_user_turn_{cur_turn_idx}" if was_post_done_followup else "initial_or_followup_voice")
            )
            rec0 = {
                "ts": round(time.time(), 3),
                "session_id": self.session_id,
                "step": out.get("step"),
                "user_turn": cur_turn_idx,
                "phase": voice_phase,
                "note": pkt.note,
                "pure_voice_bytes": len(pkt.pcm16_bytes),
                "audio_duration_s": round(len(pkt.pcm16_bytes) / 2.0 / SR_16K, 2),
                "local_asr_text": pkt.asr_text,
                "screen_pre_encoded_during_speech": out.get("screen_pre_encoded"),
                "pre_streamed_audio_chunks": out.get("pre_streamed_audio_chunks", 0),
                "server_wall_eot_to_tool_ms": out.get("server_wall_eot_to_tool_ms"),
                "hear_tower_ms": out.get("hear_tower_ms"),
                "decode_ms": out.get("decode_ms"),
                "http_rtt_ms": http_rtt_ms,
                "mac_eot_to_control_start_ms": eot_to_ctrl_start_ms,
                "mac_speech_end_to_control_start_ms": true_speech_end_to_ctrl_ms,
                "mac_action_exec_ms": round((t_ctrl_end - t_ctrl_start) * 1000.0, 1),
                "mtp_spec_stats": out.get("mtp_spec_stats"),
                "raw_output": out.get("raw_output"),
                "openskydive_commands": lines,
                "exec_results": exec_results,
                "terminal_status": term_status,
                "context_tokens": out.get("context_tokens"),
                "max_context_tokens": out.get("max_context_tokens"),
                "rule_compressed_this_step": out.get("rule_compressed_this_step"),
            }
            self._record_metric(rec0)
            self._ingest_step_ui_telemetry(
                out,
                phase=rec0["phase"],
                latency_ms=eot_to_ctrl_start_ms,
                lines=lines,
                term_status=term_status,
                exec_results=exec_results,
                voice_note=pkt.note,
                asr_text=pkt.asr_text,
                audio_dur_s=float(rec0["audio_duration_s"]),
                utt_bars=pkt.vad_wave_bars,
            )
            step_records.append(rec0)
            print(
                f"\n[VOICE->MAC Step {out.get('step')}] "
                f"EOT->Control={eot_to_ctrl_start_ms:.1f}ms (Server={out.get('server_wall_eot_to_tool_ms')}ms, "
                f"ScreenPre={out.get('screen_pre_encoded')}, MTP={out.get('mtp_spec_stats', {}).get('tokens_per_verify', '-') } tok/ver) | "
                f"Cmds={lines} | Status={term_status}",
                flush=True,
            )
            if out.get("reply_text"):
                print(f"  [Reply Tool -> Popup]: {out['reply_text']} (continue_gui={term_status == 'REPLY_CONTINUE'})", flush=True)
            elif out.get("parsed", {}).get("spoken_response"):
                print(f"  [Model Reply]: {out['parsed']['spoken_response']}", flush=True)

            if term_status == "REPLY_DONE" or (term_status == "WAIT" and not lines):
                # Pure conversational reply (via `<function=reply>` or native plain-text answer) with NO GUI action:
                # Keep conversation context alive & pre-encode screen so user can keep chatting or give a GUI command!
                if not self.killswitch.stopped and not self.barge_in_speaking.is_set() and self.utterance_queue.empty():
                    f_end, fid_end = self.grab_frame(force_keep=True)
                    self.async_pre_encode_screen(f_end, fid_end)
                return step_records

            if term_status in ("DONE", "FAIL", "CALL_USER"):
                if pkt.note == "live_mic":
                    if self.continue_after_done:
                        # Optional Multi-Turn Continue Mode: DO NOT reset remote session! Keep context & pre-encode screen for next User turn!
                        self._last_turn_finished_done = True
                        if not self.killswitch.stopped and not self.barge_in_speaking.is_set() and self.utterance_queue.empty():
                            f_end, fid_end = self.grab_frame(force_keep=True)
                            self.async_pre_encode_screen(f_end, fid_end)
                    else:
                        await asyncio.to_thread(self.reset_session, create_new_ui_task=False)
                        self._next_voice_opens_new_task = True
                return step_records

            # ------------------------------------------------------------------
            # Autonomous Long-Horizon Multi-Step Loop (interruptible at any ms!)
            # ------------------------------------------------------------------
            for _hop in range(1, self.max_steps_per_goal):
                if self.killswitch.stopped or self.stop_goal_event.is_set():
                    break
                while self.paused_event.is_set() and not self.killswitch.stopped and not self.stop_goal_event.is_set():
                    await asyncio.sleep(0.05)
                if self.killswitch.stopped or self.stop_goal_event.is_set():
                    break
                # Poll in 20ms slices during UI settle so mid-task voice barge-in interrupts within <20ms!
                settled = 0.0
                interrupted = False
                while settled < self.step_settle_s:
                    if self.stop_goal_event.is_set() or self.killswitch.stopped:
                        interrupted = True
                        break
                    if self.paused_event.is_set():
                        await asyncio.sleep(0.04)
                        continue
                    if self.barge_in_speaking.is_set() or not self.utterance_queue.empty():
                        interrupted = True
                        break
                    await asyncio.sleep(0.02)
                    settled += 0.02
                if interrupted:
                    print("  [Full-Duplex Barge-In] Mid-task voice detected! Pausing current step for voice pivot...", flush=True)
                    self.executor.release_all()
                    break

                frame_n, fid_n = self.grab_frame(force_keep=True)
                if self.barge_in_speaking.is_set() or not self.utterance_queue.empty():
                    print("  [Full-Duplex Barge-In] Mid-task voice detected before step dispatch! Pivoting...", flush=True)
                    self.async_pre_encode_screen(frame_n, fid_n)
                    break

                t_s0 = time.monotonic()
                out_n = await asyncio.to_thread(
                    self._post_main_bin_step_dict,
                    frame_n.jpeg,
                    fid_n,
                    512,
                )
                self._remote_step_count = int(out_n.get("step") or self._remote_step_count)

                # Check again right before injecting OS events so if user started speaking during GPU inference,
                # we discard the stale OS action AND mark `out_n["step"]` for <0.08ms server-side GDN rollback
                # (keeping `_pre_encoded_frame_id` intact so `ScreenPre=True` is preserved!)
                if self.barge_in_speaking.is_set() or not self.utterance_queue.empty() or self.stop_goal_event.is_set():
                    self._pending_rollback_step = int(out_n.get("step") or 0)
                    print(
                        f"  [Full-Duplex Barge-In] Voice interrupt/stop arrived during GUI inference; "
                        f"discarding stale action & scheduling <0.1ms GDN rollback of Step {self._pending_rollback_step}!",
                        flush=True,
                    )
                    break

                lines_n, term_n = qwen38_parsed_to_openskydive_lines(
                    out_n["parsed"], disable_wait_tool=self.disable_wait_tool
                )
                if term_n in ("DONE", "FAIL"):
                    self._local_unfinished_gui_task = False
                elif lines_n:
                    self._local_unfinished_gui_task = True
                t_c0 = time.monotonic()
                exec_n = await self._execute_lines_on_mac(lines_n, frame_n) if lines_n else []
                step_ms = round((t_c0 - t_s0) * 1000.0, 1)

                rec_n = {
                    "ts": round(time.time(), 3),
                    "session_id": self.session_id,
                    "step": out_n.get("step"),
                    "phase": "autonomous_long_horizon_step",
                    "server_wall_eot_to_tool_ms": out_n.get("server_wall_eot_to_tool_ms"),
                    "mac_gui_step_ms": step_ms,
                    "folded_this_step": out_n.get("folded_this_step"),
                    "total_folded_images": out_n.get("total_folded_images"),
                    "rule_compressed_this_step": out_n.get("rule_compressed_this_step"),
                    "total_rule_compressions": out_n.get("total_rule_compressions"),
                    "context_tokens": out_n.get("context_tokens"),
                    "max_context_tokens": out_n.get("max_context_tokens"),
                    "mtp_spec_stats": out_n.get("mtp_spec_stats"),
                    "raw_output": out_n.get("raw_output"),
                    "openskydive_commands": lines_n,
                    "exec_results": exec_n,
                    "terminal_status": term_n,
                }
                self._record_metric(rec_n)
                self._ingest_step_ui_telemetry(
                    out_n,
                    phase="autonomous_long_horizon_step",
                    latency_ms=step_ms,
                    lines=lines_n,
                    term_status=term_n,
                    exec_results=exec_n,
                )
                step_records.append(rec_n)
                print(
                    f"  [AUTO-GUI Step {out_n.get('step')}] step_ms={step_ms:.1f}ms "
                    f"(folded={out_n.get('total_folded_images')}, unchanged={bool(out_n.get('screen_unchanged'))}) | Cmds={lines_n} | Status={term_n}",
                    flush=True,
                )
                if term_n == "REPLY_DONE" or (term_n == "WAIT" and not lines_n):
                    break
                if term_n in ("DONE", "FAIL", "CALL_USER"):
                    if pkt.note == "live_mic":
                        if self.continue_after_done:
                            self._last_turn_finished_done = True
                        else:
                            await asyncio.to_thread(self.reset_session, create_new_ui_task=False)
                            self._next_voice_opens_new_task = True
                    break

            # Pre-encode post-loop desktop state ONLY when idle (do NOT clobber active barge-in pre-encode!)
            if not self.killswitch.stopped and not self.barge_in_speaking.is_set() and self.utterance_queue.empty():
                f_end, fid_end = self.grab_frame(force_keep=True)
                self.async_pre_encode_screen(f_end, fid_end)
            return step_records
        finally:
            self.goal_running.clear()
            if self._ui_mode == "ACTING":
                self._ui_mode = "PAUSED" if self.paused_event.is_set() else (
                    "LISTENING" if self.listening_enabled.is_set() else "STOPPED"
                )
                self._refresh_ui_snapshot()

    def _feed_pcm_chunk_16k(
        self,
        pcm_20ms: bytes,
        vad: Any,
        state: Dict[str, Any],
        *,
        note: str = "",
    ) -> None:
        """Process one 20ms 16kHz PCM16 chunk through `SkydiveSileroVAD` + `LocalStreamingSherpaASR` + async screen/audio pre-encoders."""
        evs = vad.feed(pcm_20ms)
        if hasattr(vad, "snapshot_waveform_telemetry"):
            now_ui = time.monotonic()
            if (now_ui - self._last_wave_ui_push_mono) >= 0.064 or evs:
                self._last_wave_ui_push_mono = now_ui
                wt = vad.snapshot_waveform_telemetry()
                self._ui_vad_active = bool(wt["vad_active"])
                self._ui_vad_prob = float(wt["vad_prob"])
                self._ui_vad_gain = float(wt["vad_gain"])
                self._ui_wave_bars = wt["wave_bars"]
                self._ui_wave_gated = wt["wave_gated"]
                self._refresh_ui_snapshot()

        for ev in evs:
            if ev.kind == "start":
                sid_utt = f"utt_{uuid.uuid4().hex[:8]}"
                state["stream_id"] = sid_utt
                self._active_stream_id = sid_utt
                self._acked_stream_bytes[sid_utt] = 0
                state["sent_bytes"] = 0
                state["start_mono"] = time.monotonic()
                state["last_voiced_mono"] = state["start_mono"]
                state["is_barge_in"] = self.goal_running.is_set()
                self.barge_in_speaking.set()
                self._ui_asr_streaming = True
                self._ui_asr_text = ""
                if self._local_asr is not None:
                    self._local_asr.on_vad_start(sid_utt, ev.pcm)
                # IMMEDIATELY grab & pre-encode current Mac screen on GPU WHILE user is speaking!
                f_now, fid_now = self.grab_frame(force_keep=True)
                self.async_pre_encode_screen(f_now, fid_now)
                gain_x = getattr(getattr(vad, "gain_state", None), "effective_gain", 1.0)
                print(
                    f"\n[Skydive SileroVAD Start] ({'BARGE-IN INTERRUPT' if state['is_barge_in'] else 'Voice Command'}, "
                    f"p={getattr(vad, 'last_prob', 1.0):.2f}, gain={gain_x:.2f}x) "
                    f"Pre-encoding 1280x720 Mac screen {fid_now} while listening...",
                    flush=True,
                )
            elif ev.kind == "speech":
                if self._local_asr is not None:
                    self._local_asr.on_vad_speech(state.get("stream_id", ""), ev.pcm)
                # Use neural Silero VAD speech state (`is_frame_voiced`) when available, fallback to rms_dbfs
                if hasattr(vad, "is_frame_voiced"):
                    is_voiced = bool(vad.is_frame_voiced)
                else:
                    from openskydive.audio.vad import rms_dbfs

                    is_voiced = rms_dbfs(pcm_20ms) > max(vad.min_db, vad.noise_db + vad.margin_db)
                if is_voiced:
                    state["last_voiced_mono"] = time.monotonic()
                    # Keep http_main TCP cwnd warm only while actively voiced (never during hangover right before EOT!)
                    now_m = state["last_voiced_mono"]
                    if now_m - float(state.get("last_keepalive_mono", 0.0)) >= 0.55:
                        state["last_keepalive_mono"] = now_m
                        threading.Thread(target=self._ping_main_keepalive, daemon=True).start()
                    # Stream incremental 0.72s (3 `<N>` = 23,040-byte) delta chunks while user actively speaks!
                    sent_b = int(state.get("sent_bytes", 0))
                    need_b = PRE_STREAM_FIRST_BYTES if sent_b == 0 else PRE_STREAM_STEP_BYTES
                    if len(ev.pcm) - sent_b >= need_b:
                        end_b = len(ev.pcm)
                        state["sent_bytes"] = end_b
                        self.async_pre_stream_audio(state["stream_id"], ev.pcm[sent_b:end_b], sent_b)
            elif ev.kind == "end":
                t_vad_end = time.monotonic()
                self.barge_in_speaking.clear()
                self._ui_asr_streaming = False
                sid_utt = state.get("stream_id", f"utt_{uuid.uuid4().hex[:8]}")
                # Keep a 180ms trailing cushion after the last neural-voiced frame so final syllables are 100% intact!
                hang_bytes = max(0, (self.vad_hangover_ms - 180) * SR_16K // 1000 * 2)
                min_keep = max(9600, int(state.get("sent_bytes", 0)))
                cut_target = max(min_keep, len(ev.pcm) - hang_bytes)
                trimmed_pcm = ev.pcm[:cut_target] if hang_bytes > 0 else ev.pcm
                if len(trimmed_pcm) >= 9600:
                    from vad_frontend import downsample_pcm16_waveform_bars

                    dur_s = len(trimmed_pcm) / 2.0 / float(SR_16K)
                    utt_bars = downsample_pcm16_waveform_bars(trimmed_pcm, 36)
                    asr_final = ""
                    if self._local_asr is not None and self._local_asr.available:
                        asr_final = self._local_asr.finalize_utterance(sid_utt, trimmed_pcm)
                        # Ambient noise guard: if local ASR sees 0 lexical tokens (cough/desk/breath), do not hijack session!
                        if not asr_final.strip():
                            already_streamed_b = int(state.get("sent_bytes", 0))
                            if already_streamed_b == 0 or self._user_turn_count == 0:
                                if already_streamed_b > 0 and self._user_turn_count == 0:
                                    threading.Thread(
                                        target=self.reset_session, kwargs={"create_new_ui_task": False}, daemon=True
                                    ).start()
                                self._ui_asr_text = "[环境音/无文字，已过滤]"
                                self._ui_current_action = f"已过滤无词环境杂音 ({dur_s:.1f}s)"
                                self._refresh_ui_snapshot()
                                print(f"[Skydive VAD+ASR Guard] Ignored {dur_s:.2f}s non-speech ambient sound.", flush=True)
                                continue
                    if self._next_voice_opens_new_task:
                        self._next_voice_opens_new_task = False
                        self._user_turn_count = 0
                        self._begin_new_ui_task(status="进行中(第1轮)", force_new=True)
                    was_followup_now = bool(self._last_turn_finished_done and self._user_turn_count >= 1)
                    self._last_turn_finished_done = False
                    # Immediately increment User Conversation Turn (`turn + 1`) as soon as new user voice arrives!
                    self._user_turn_count += 1
                    cur_turn_now = self._user_turn_count
                    with self._ui_lock:
                        if self._ui_tasks:
                            self._ui_tasks[-1]["status"] = f"进行中(第{cur_turn_now}轮)"
                    self._ui_last_utt_bars = utt_bars
                    self._ui_last_utt_dur_s = dur_s
                    if asr_final:
                        self._ui_asr_text = asr_final
                    self._ui_mode = "SPEAKING"
                    asr_disp = f"「{asr_final}」" if asr_final else ""
                    self._ui_current_action = f"🎙 [第{cur_turn_now}轮User] 已输入语音 ({dur_s:.1f}s) {asr_disp} — 远端推理中..."
                    self._refresh_ui_snapshot()

                    def _save_debug_wavs(pcm_data: bytes, u_id: str) -> None:
                        try:
                            import wave

                            dbg_wav = REPO_ROOT / "runs" / "last_mic_utterance.wav"
                            clip_dir = REPO_ROOT / "runs" / "vad_clips"
                            clip_dir.mkdir(parents=True, exist_ok=True)
                            arch_wav = clip_dir / f"{int(time.time())}_{u_id}.wav"
                            for wp_out in (dbg_wav, arch_wav):
                                with wave.open(str(wp_out), "wb") as wf:
                                    wf.setnchannels(1)
                                    wf.setsampwidth(2)
                                    wf.setframerate(SR_16K)
                                    wf.writeframes(pcm_data)
                        except Exception:
                            pass

                    if os.environ.get("SKYDIVE_SAVE_MIC") == "1":
                        threading.Thread(target=_save_debug_wavs, args=(trimmed_pcm, sid_utt), daemon=True).start()
                    pkt = VoiceUtterancePacket(
                        stream_id=sid_utt,
                        pcm16_bytes=trimmed_pcm,
                        speech_start_mono=state.get("start_mono", t_vad_end),
                        speech_end_mono=state.get("last_voiced_mono", t_vad_end),
                        vad_detect_end_mono=t_vad_end,
                        is_barge_in=bool(state.get("is_barge_in", False)),
                        note=note,
                        asr_text=asr_final,
                        vad_wave_bars=utt_bars,
                        user_turn_index=cur_turn_now,
                        was_post_done_followup=was_followup_now,
                    )
                    self.utterance_queue.put(pkt)

    async def run_live_microphone_loop(self, duration_s: float = 0.0) -> None:
        """Interactive Always-On Pure-Voice Mac Control via Skydive Silero VAD v6 + Local Streaming Sherpa ASR (`16kHz` mono)."""
        import sounddevice as sd
        from vad_frontend import LocalStreamingSherpaASR, SkydiveSileroVAD

        self.check_server_health()
        self.reset_session()
        if self._local_asr is None:
            self._local_asr = LocalStreamingSherpaASR(on_partial=self._on_local_asr_partial, num_threads=2)
        vad = SkydiveSileroVAD(
            rate=SR_16K,
            onset_threshold=0.50,
            offset_threshold=0.30,
            min_speech_ms=128,
            hangover_ms=self.vad_hangover_ms,
            pre_roll_ms=224,
            enable_indoor_gain=True,
        )
        vad_state: Dict[str, Any] = {}

        def _mic_cb(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            if self._vad_reset_event.is_set():
                self._vad_reset_event.clear()
                vad.reset()
                vad_state.clear()
            if self.killswitch.stopped or not self.listening_enabled.is_set() or self.paused_event.is_set():
                return
            raw_b = bytes(indata)
            from openskydive.audio.vad import rms_dbfs

            gain_x = vad.gain_state.effective_gain
            self._ui_mic_db = min(0.0, rms_dbfs(raw_b) + 20.0 * math.log10(max(1.0, gain_x)))
            self._feed_pcm_chunk_16k(raw_b, vad, vad_state, note="live_mic")

        print(
            "\n================================================================================\n"
            "  Skydive-4T + MTP Full-Duplex Pure-Voice Mac Controller READY!\n"
            f"  - Active Microphone : {self._active_mic_name()}\n"
            "  - VAD & Audio Front : Skydive Silero VAD v6 (ONNX 32ms) + Adaptive Indoor Gain (2.8x softLimit)\n"
            "  - Speak naturally in Chinese or English to control your Mac (<1.0s response).\n"
            "  - Speak mid-task at ANY moment to interrupt & change operations!\n"
            "  - Press ESC twice (Esc x2) at any time for instant emergency stop.\n"
            "================================================================================",
            flush=True,
        )

        t0 = time.monotonic()
        blocksize = SR_16K * 20 // 1000  # 20ms frames = 320 samples
        while True:
            self._mic_reopen_event.clear()
            vad.reset()
            if duration_s > 0 and (time.monotonic() - t0) >= duration_s and self.utterance_queue.empty():
                break
            print(f"[MacAgent] Opening 16kHz audio stream on mic: {self._active_mic_name()}", flush=True)
            try:
                with sd.RawInputStream(
                    samplerate=SR_16K,
                    channels=1,
                    dtype="int16",
                    blocksize=blocksize,
                    device=self.mic_device,
                    callback=_mic_cb,
                ):
                    while not self._mic_reopen_event.is_set():
                        if duration_s > 0 and (time.monotonic() - t0) >= duration_s and self.utterance_queue.empty():
                            return
                        if self.killswitch.stopped or not self.listening_enabled.is_set() or self.paused_event.is_set():
                            await asyncio.sleep(0.03)
                            continue
                        try:
                            pkt = self.utterance_queue.get_nowait()
                        except queue.Empty:
                            await asyncio.sleep(0.015)
                            continue
                        try:
                            await self.run_voice_packet_and_autonomous_loop(pkt)
                        except Exception as exc:
                            print(f"[MacAgent] Recovering from loop error: {exc}", flush=True)
                            self._ui_current_action = f"执行异常(已自动恢复会话): {str(exc)[:64]}"
                            self._refresh_ui_snapshot()
                            try:
                                await asyncio.to_thread(self.reset_session, create_new_ui_task=False)
                            except Exception:
                                pass
            except Exception as pa_exc:
                print(
                    f"[MacAgent] CoreAudio/PortAudio stream reopen needed ({pa_exc}); re-initializing audio devices...",
                    flush=True,
                )
                await asyncio.sleep(0.35)
                try:
                    sd._terminate()
                    sd._initialize()
                except Exception:
                    pass
                if self.mic_device is not None:
                    print("[MacAgent] Falling back to macOS system default microphone after device change.", flush=True)
                    self.mic_device = None
                self._refresh_ui_snapshot()

    async def stream_wav_as_realtime_mic_utterance(
        self,
        wav_path: Path,
        *,
        is_barge_in: bool = False,
        note: str = "",
    ) -> VoiceUtterancePacket:
        """Stream a real spoken `.wav` file at real-time 20ms frame cadence so `pre_encode_screen` and `pre_stream_audio`
        execute concurrently during speech, then emit the exact `VoiceUtterancePacket` at speech EOT (`0ms` fake shortcut!)."""
        pcm, sr = read_wav(wav_path)
        if sr != SR_16K:
            pcm = resample(pcm, sr, SR_16K)
        assert heard_speech(pcm, SR_16K), f"WAV contains silence: {wav_path}"

        stream_id = f"utt_{uuid.uuid4().hex[:8]}"
        self._active_stream_id = stream_id
        self._acked_stream_bytes[stream_id] = 0
        t_start = time.monotonic()
        if is_barge_in:
            self.barge_in_speaking.set()

        # At t = 60ms of speech onset, trigger real async screen pre-encoding on GPU!
        step_20ms = SR_16K * 20 // 1000 * 2  # 640 bytes per 20ms
        sent_b = 0
        pre_screen_fired = False
        last_keepalive_mono = time.monotonic()
        buf = bytearray()

        for off in range(0, len(pcm), step_20ms):
            chunk = pcm[off : off + step_20ms]
            buf.extend(chunk)
            await asyncio.sleep(0.020)
            rem_pcm_b = len(pcm) - len(buf)
            if not pre_screen_fired and len(buf) >= step_20ms * 3:
                pre_screen_fired = True
                f_now, fid_now = self.grab_frame(force_keep=True)
                self.async_pre_encode_screen(f_now, fid_now)
            # Keep http_main TCP cwnd & SSH tunnel channel warm during speech, leaving a 0.55s quiet runway
            # (17,600 bytes) before EOT so http_main, http_audio, and server GPU queue are 100% idle at EOT!
            now_m = time.monotonic()
            if (now_m - last_keepalive_mono) >= 0.55 and rem_pcm_b > 17600:
                last_keepalive_mono = now_m
                threading.Thread(target=self._ping_main_keepalive, daemon=True).start()
            need_b = PRE_STREAM_FIRST_BYTES if sent_b == 0 else PRE_STREAM_STEP_BYTES
            if (len(buf) - sent_b) >= need_b and rem_pcm_b > 17600:
                end_b = len(buf)
                self.async_pre_stream_audio(stream_id, bytes(buf[sent_b:end_b]), sent_b)
                sent_b = end_b
            elif sent_b > 0 and (len(buf) - sent_b) >= PRE_STREAM_TAIL_CATCHUP_BYTES and 17600 < rem_pcm_b <= 20800:
                end_b = len(buf)
                self.async_pre_stream_audio(stream_id, bytes(buf[sent_b:end_b]), sent_b)
                sent_b = end_b

        t_eot = time.monotonic()
        self.barge_in_speaking.clear()
        return VoiceUtterancePacket(
            stream_id=stream_id,
            pcm16_bytes=bytes(buf),
            speech_start_mono=t_start,
            speech_end_mono=t_eot,
            vad_detect_end_mono=t_eot,
            is_barge_in=is_barge_in,
            note=note,
        )

    def close(self) -> None:
        self.executor.release_all()
        if self._hud_proc is not None and self._hud_proc.poll() is None:
            self._hud_proc.terminate()
        self.input_monitor.stop()
        if self._local_asr is not None:
            self._local_asr.close()
        if self._ui_http_srv is not None:
            try:
                self._ui_http_srv.shutdown()
            except Exception:
                pass
        if self._bin_conn is not None:
            self._bin_conn.close()
            self._bin_conn = None
        self.http_main.close()
        self.http_screen.close()
        self.http_audio.close()


def validate_server_url(ap, server_url: str) -> None:
    from urllib.parse import urlsplit

    try:
        url = urlsplit(server_url)
        port = url.port
    except ValueError as exc:
        ap.error(f"Invalid --server-url ({exc})")
    if url.scheme != "http" or not url.hostname or url.path not in ("", "/") or url.query or url.fragment or url.username is not None:
        ap.error("--server-url expects http://HOST:PORT (use an SSH tunnel for remote inference)")
    if not port:
        ap.error("Include a valid service port in --server-url")


def main() -> None:
    ap = argparse.ArgumentParser(description="Skydive-4T + MTP Local macOS Pure-Voice Full-Duplex Controller")
    ap.add_argument("--server-url", type=str, default=os.environ.get("SKYDIVE_SERVER_URL", "http://127.0.0.1:18086"))
    assets = ap.add_mutually_exclusive_group()
    assets.add_argument("--model-dir", type=Path, help="Model root containing desktop/")
    assets.add_argument("--mac-assets", type=Path, help="Local VAD and caption assets (SKYDIVE_MAC_ASSETS)")
    ap.add_argument("--mic", action="store_true", help="Run interactive always-on Mac microphone voice control")
    ap.add_argument("--no-ui", action="store_true", help="Do not auto-launch floating SkydiveHUD.app")
    ap.add_argument("--start-paused", action="store_true", help="Wait for user to click Start in SkydiveHUD before listening")
    ap.add_argument("--ui-port", type=int, default=18099)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--thinking-mode", type=str, default="non-thinking", choices=["non-thinking", "thinking"])
    ap.add_argument("--thinking-effort", type=str, default="low", choices=["low", "medium", "xhigh"])
    ap.add_argument("--thinking-budget", type=int, default=100)
    ap.add_argument(
        "--continue-after-done",
        action="store_true",
        help="Do not reset/clear context after DONE; instead append a new User conversation turn on subsequent speech",
    )
    ap.add_argument(
        "--enable-reply-tool",
        action="store_true",
        help="Add `reply` tool to System Prompt for natural dialogue; pops up reply window below HUD and resumes any unfinished GUI task afterward",
    )
    ap.add_argument(
        "--disable-wait-tool",
        action="store_true",
        help="Remove `action=wait` (and `time`) from System Prompt `computer_use` tool definition so model never emits 2~5s waits",
    )
    ap.add_argument("--image-max", type=int, default=24)
    ap.add_argument("--fold-size", type=int, default=16)
    ap.add_argument("--duration", type=float, default=0.0, help="Optional mic session timeout in seconds (0 = infinite)")
    ap.add_argument("--voice-wav", type=Path, default=None, help="Stream a single pure-voice WAV command in real time")
    ap.add_argument("--lang", type=str, default="zh", choices=["zh", "en"])
    ap.add_argument("--no-fast-direct-tool-call", action="store_true", help="Compatibility field. The streaming decoder ignores this prefix switch.")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        default=os.environ.get("SKYDIVE_HUD_DRY_RUN") == "1",
        help="Do not post Quartz CGEvents. A HUD restart inherits preview mode.",
    )
    ap.add_argument("--max-steps", type=int, default=24)
    ap.add_argument("--vad-hangover-ms", type=int, default=192)
    ap.add_argument("--mic-device", type=int, default=None, help="Optional PortAudio input device index")
    ap.add_argument("--exclude-app", action="append", default=None, help="Optional bundle IDs to exclude from capture")
    ap.add_argument("--log-jsonl", type=Path, default=None, help="Opt in to a local trace with commands and transcripts")
    ap.allow_abbrev = False
    args = ap.parse_args()
    validate_server_url(ap, args.server_url)
    if args.model_dir or args.mac_assets:
        assets = args.mac_assets or args.model_dir / ("desktop" if (args.model_dir / "desktop").is_dir() else "mac_client")
        assets = assets.expanduser().resolve()
        if not (assets / "silero_vad.onnx").is_file():
            ap.error(f"Expected silero_vad.onnx in {assets}")
        os.environ["SKYDIVE_MAC_ASSETS"] = str(assets)
    if args.start_paused and args.ui_port == 0 and args.voice_wav is None:
        ap.error("Choose a nonzero --ui-port to resume a paused microphone session")
    if not 4 <= args.image_max <= 64 or not 1 <= args.fold_size <= 64:
        ap.error("Expected --image-max in 4..64 and --fold-size in 1..64")
    if args.vad_hangover_ms < 0:
        ap.error("--vad-hangover-ms must be nonnegative")
    if not 0 <= args.ui_port <= 65535 or (not args.no_ui and not args.ui_port):
        ap.error("Choose a valid --ui-port or use --no-ui --ui-port 0")
    if args.voice_wav is not None and not args.voice_wav.is_file():
        ap.error(f"Missing --voice-wav file {args.voice_wav}")
    if args.max_steps < 1 or args.duration < 0:
        ap.error("Expected positive --max-steps and nonnegative --duration")
    if args.mic and args.voice_wav is not None:
        ap.error("Select one of --mic or --voice-wav")

    agent = MacSkydive4TVoiceAgent(
        server_url=args.server_url,
        live=not args.dry_run,
        lang=args.lang,
        fast_direct_tool_call=not args.no_fast_direct_tool_call,
        max_steps_per_goal=args.max_steps,
        vad_hangover_ms=args.vad_hangover_ms,
        image_max=args.image_max,
        fold_size=args.fold_size,
        temperature=args.temperature,
        thinking_mode=args.thinking_mode,
        thinking_effort=args.thinking_effort,
        thinking_budget=args.thinking_budget,
        continue_after_done=args.continue_after_done,
        enable_reply_tool=args.enable_reply_tool,
        disable_wait_tool=args.disable_wait_tool,
        mic_device=args.mic_device,
        ui_port=args.ui_port,
        start_paused=args.start_paused,
        exclude_apps=args.exclude_app,
        log_jsonl=args.log_jsonl,
    )
    if not args.no_ui:
        agent.launch_hud_app()
    try:
        if args.voice_wav is not None:
            agent.check_server_health()
            agent.reset_session()

            async def _run_single() -> None:
                pkt = await agent.stream_wav_as_realtime_mic_utterance(args.voice_wav, note=args.voice_wav.name)
                await agent.run_voice_packet_and_autonomous_loop(pkt)

            asyncio.run(_run_single())
        else:
            asyncio.run(agent.run_live_microphone_loop(duration_s=args.duration))
    finally:
        agent.close()


if __name__ == "__main__":
    main()
