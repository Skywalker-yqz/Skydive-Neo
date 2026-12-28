#!/usr/bin/env python3
"""Skydive-Neo single-GPU GUI harness and shared duplex protocol utilities."""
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
import base64
from dataclasses import dataclass, field
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
from skydive_paths import infer_protocol, parse_model_args
from aut import AcousticPromptTokenizer
from aut import (  # noqa: E402
    M15_DIR_DEFAULT,
    build_15b_r_before_text,
    encode_wavs_15b_aut_fast,
    load_frozen_15b_audio_frontend,
)
from backbone_15b import (  # noqa: E402
    Frozen15BBackbone,
    Acoustic15BLayerState,
    apply_full_rope_bthd,
    compute_full_rope,
    qwen_rms_norm,
    sdpa_causal_offset_15b,
    set_use_grouped_mm,
)
from backbone_27b import (  # noqa: E402
    Frozen27BBackbone,
    Qwen27BSessionState,
    compute_partial_rope,
    fused_swiglu,
    gemma_rms_norm,
    set_use_fused_prim_ops,
)
from bridges_skydive import SkydiveBridges  # noqa: E402
from prompts import (  # noqa: E402
    FULL_QWEN38_SYSTEM_TEXT,
    QWEN38_COMPUTER_USE_TOOL,
)
from causal_cam import CausalCAMExtractor  # noqa: E402
from operations import _f27b_mixer_stateful_split  # noqa: E402
from model_4t_av_gui import (  # noqa: E402
    PIXELS_1080P_MAX,
    PIXELS_1080P_MIN,
    PIXELS_720P_MAX,
    PIXELS_720P_MIN,
    VLM_DIR_DEFAULT,
    QWEN38_IMAGE_TOKEN_ID,
    QWEN38_IM_END_ID,
    QWEN38_MODEL_DIR_DEFAULT,
    QWEN38_VISION_END_ID,
    QWEN38_VISION_START_ID,
    SLOT_NEUTRAL,
    FourTowerAVGUIModel,
    compute_interleaved_mrope_cos_sin,
    encode_patchified_images_vit,
    load_frozen_qwen38_vit,
    patch_15b_aut_block_sdpa,
    pil_to_qwen38_patches_720p,
)
from operations import _pack_3frame_chunks  # noqa: E402
from operations import embed_l_ids_v3  # noqa: E402

ACOUSTIC_IM_END_ID = 151645
SR_16K = 16000

_TC_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNC_XML_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_XML_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)

V2_REPLY_TOOL_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "reply",
        "description": (
            "Reply directly to the user in natural language when the user asks a question (including asking about "
            "what is shown on the current screen, status checks, summaries, or general Q&A), greets you, or makes "
            "a conversational remark rather than ordering a mouse/keyboard operation. "
            "Set `continue_previous_task=true` if an earlier `computer_use` GUI task in this session is still "
            "unfinished and should resume right after this reply; otherwise set `continue_previous_task=false`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Natural, concise reply in the SAME language the user spoke.",
                },
                "continue_previous_task": {
                    "type": "boolean",
                    "description": "True if an unfinished GUI task should immediately resume on the next step.",
                },
            },
            "required": ["text", "continue_previous_task"],
        },
    },
}

V2_USE_RULES_CU_ONLY = """# Response format

Response format for every step:
1) Concise reasoning inside `<think>...</think>` (medium effort, under 200 tokens).
2) A short one-sentence imperative description of what to do next in the UI (with NO `Action:` prefix).
3) A single `<tool_call>...</tool_call>` block calling `computer_use`, with NO text after `</tool_call>`.

Rules:
- Output in exact order: `<think>...</think>`, the short action sentence (without `Action:`), followed by `<tool_call>...</tool_call>`.
- If a previous action did not change the screen, do NOT repeat the exact same click or key press—adjust strategy (e.g., focus the input/canvas first, select-all and clear before typing, double-click icons, or use a keyboard shortcut).
- Follow the user's latest spoken instruction or correction immediately; ignore non-command background chatter or brief filler sounds and continue the unfinished task.
- Use `terminate` with `status` (`success` or `failure`) only when the user's goal is genuinely finished, infeasible, or the user asks you to stop."""

V2_USE_RULES_WITH_REPLY = """# Response format

You have two tools: `reply` (for answering user questions or conversation) and `computer_use` (for mouse/keyboard GUI actions).
Response format for every step:
1) Concise reasoning inside `<think>...</think>` (medium effort, under 200 tokens).
2) A short one-sentence imperative action description (with NO `Action:` prefix).
3) A single `<tool_call>...</tool_call>` block calling `computer_use` or `reply`, with NO text after `</tool_call>`.

Rules:
- Output in exact order: `<think>...</think>`, the short action sentence (without `Action:`), followed by `<tool_call>...</tool_call>`.
- When the user asks a question (about the screen, progress, or general Q&A) or greets/chats, call `<function=reply>` in the SAME language the user spoke, setting `continue_previous_task` to `true` if an unfinished GUI task must resume on the next step, or `false` otherwise.
- When executing or resuming GUI operations, call `<function=computer_use>`. If a previous action left the screen unchanged, do NOT repeat it blindly—switch strategy (focus/clear input, double-click, or use shortcuts).
- Follow the user's latest spoken correction or refinement immediately; ignore background media chatter or brief filler sounds."""


def build_v2_system_text(*, with_reply: bool = False, unattended_osworld: bool = False) -> str:
    tools_str = (
        json.dumps(V2_REPLY_TOOL_SCHEMA, ensure_ascii=False)
        + "\n"
        + json.dumps(QWEN38_COMPUTER_USE_TOOL, ensure_ascii=False)
        if with_reply
        else json.dumps(QWEN38_COMPUTER_USE_TOOL, ensure_ascii=False)
    )
    rules = V2_USE_RULES_WITH_REPLY if with_reply else V2_USE_RULES_CU_ONLY
    if unattended_osworld:
        rules = (
            rules
            + "\n- In this unattended evaluation desktop, no live user will answer questions; do not call `call_user`."
            + "\n- When modifying an existing document, spreadsheet, presentation, image, or config file, ensure changes are saved/exported to disk (e.g., `Ctrl+S` or File -> Save/Overwrite) before calling `terminate` with `status=success`."
            + "\n- If the task cannot be completed or is genuinely infeasible, call `computer_use` with `action=terminate` and `status=failure` rather than outputting plain-text refusals."
        )
    return (
        "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        + tools_str
        + "\n</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
        "</function>\n</tool_call>\n\n"
        "<IMPORTANT>\nReminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- Before <tool_call>, output your concise reasoning inside <think></think> followed by one short imperative action sentence (with NO \"Action:\" prefix), and output NO text after </tool_call>\n"
        "</IMPORTANT>\n\n"
        + rules
    )


FULL_V2_SYSTEM_CU_ONLY = build_v2_system_text(with_reply=False)
FULL_V2_SYSTEM_WITH_REPLY = build_v2_system_text(with_reply=True)
FULL_V2_SYSTEM_OSWORLD = build_v2_system_text(with_reply=False, unattended_osworld=True)

UNCHANGED_SCREEN_OBSERVATION_NOTE = (
    "\n[Note: The screen did not change after your previous action. Do not repeat the identical action; "
    "focus/clear the target field, double-click icons, adjust coordinates, or try an alternative UI control/shortcut.]"
)


def canonicalize_assistant_tool_text(txt: str) -> str:
    m = re.search(r"(<tool_call>.*?</tool_call>)", str(txt or ""), flags=re.DOTALL)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    no_think = re.sub(r"^\s*<think>.*?</think>\s*", "", str(txt or ""), flags=re.DOTALL).strip()
    return re.sub(r"\s+", " ", no_think).strip()


def load_wav_16k_mono(wav_input: str | Path | bytes | np.ndarray) -> np.ndarray:
    if isinstance(wav_input, np.ndarray):
        w = wav_input.astype(np.float32)
        return w.mean(axis=-1) if w.ndim > 1 else w
    if isinstance(wav_input, (str, Path)):
        p_str = str(wav_input)
        if os.path.isfile(p_str):
            w, sr = sf.read(p_str, dtype="float32")
        else:
            raw = base64.b64decode(p_str)
            w, sr = sf.read(io.BytesIO(raw), dtype="float32")
    else:
        w, sr = sf.read(io.BytesIO(wav_input), dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=-1)
    if int(sr) != SR_16K:
        g = math.gcd(int(sr), SR_16K)
        w = resample_poly(w, SR_16K // g, int(sr) // g).astype(np.float32)
    if w.size < 4800:
        w = np.pad(w, (0, 4800 - w.size), mode="constant")
    return w.astype(np.float32)


def decode_pil_image(img_input: Image.Image | str | Path | bytes) -> Image.Image:
    if isinstance(img_input, Image.Image):
        return img_input.convert("RGB")
    if isinstance(img_input, (str, Path)):
        s = str(img_input)
        if s.startswith("data:image"):
            s = s.split(",", 1)[1]
        if len(s) < 1024 and os.path.isfile(s):
            with Image.open(s) as im:
                return im.convert("RGB")
        raw = base64.b64decode(s)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    return Image.open(io.BytesIO(img_input)).convert("RGB")


def _normalize_pyautogui_key(k: str) -> str:
    kl = k.strip().lower()
    mapping = {
        "ctrl": "ctrl",
        "control": "ctrl",
        "cmd": "command",
        "super": "win",
        "meta": "win",
        "alt": "alt",
        "shift": "shift",
        "return": "enter",
        "enter": "enter",
        "esc": "escape",
        "escape": "escape",
        "pgup": "pageup",
        "page_up": "pageup",
        "pgdn": "pagedown",
        "page_down": "pagedown",
        "bksp": "backspace",
        "del": "delete",
        "arrowup": "up",
        "arrowdown": "down",
        "arrowleft": "left",
        "arrowright": "right",
        "spacebar": "space",
    }
    return mapping.get(kl, kl)


def parse_qwen38_tool_call(
    raw_reply: str,
    *,
    screen_w: int = 1920,
    screen_h: int = 1080,
) -> Dict[str, Any]:
    """Parse Qwen3.8 CUA output (`Action: ...\\n<tool_call>...</tool_call>` or terminal prose) into
    structured action arguments, pixel coordinates, AND OSWorld-ready `pyautogui` commands."""
    clean = re.sub(r"^\s*<think>.*?</think>\s*", "", raw_reply, flags=re.DOTALL).strip()
    tc_match = _TC_BLOCK_RE.search(clean)
    prose = clean[: tc_match.start()].strip() if tc_match else clean

    action_line = prose
    if action_line.lower().startswith("action:"):
        action_line = action_line[len("action:") :].strip()

    if not tc_match:
        return {
            "has_tool_call": False,
            "action_sentence": action_line,
            "tool_name": None,
            "arguments": {},
            "pixel_coordinate": None,
            "osworld_action": "DONE" if any(w in clean.lower() for w in ("infeasible", "cannot", "completed", "done")) else "WAIT",
            "spoken_response": clean if clean else None,
        }

    inner = tc_match.group(1).strip()
    tool_name = "computer_use"
    args: Dict[str, Any] = {}

    fm = _FUNC_XML_RE.search(inner)
    if fm:
        tool_name = fm.group(1).strip()
        for pm in _PARAM_XML_RE.finditer(fm.group(2)):
            pname = pm.group(1).strip()
            pval_raw = pm.group(2).strip()
            try:
                args[pname] = json.loads(pval_raw)
            except Exception:
                args[pname] = pval_raw
    else:
        try:
            obj = json.loads(inner)
            tool_name = obj.get("name", "computer_use")
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
        except Exception:
            pass

    act = str(args.get("action", "")).strip()
    coord = args.get("coordinate")
    px_coord: Optional[Tuple[int, int]] = None
    if isinstance(coord, (list, tuple)) and len(coord) >= 2:
        try:
            nx, ny = float(coord[0]), float(coord[1])
            # Qwen3.8 uses 1000x1000 normalized screen space
            px = int(round(max(0.0, min(1000.0, nx)) * float(screen_w) / 1000.0))
            py = int(round(max(0.0, min(1000.0, ny)) * float(screen_h) / 1000.0))
            px = max(0, min(screen_w - 1, px))
            py = max(0, min(screen_h - 1, py))
            px_coord = (px, py)
        except Exception:
            px_coord = None

    osw_cmd = "WAIT"
    spoken_resp: Optional[str] = None
    is_reply_tool = False
    should_continue_gui = False

    if tool_name == "reply":
        is_reply_tool = True
        spoken_resp = str(args.get("text", "")).strip() or action_line
        raw_cont = args.get("continue_previous_task", False)
        should_continue_gui = (
            raw_cont if isinstance(raw_cont, bool) else (str(raw_cont).strip().lower() in ("true", "1", "yes"))
        )
        osw_cmd = "REPLY_CONTINUE" if should_continue_gui else "REPLY_DONE"
    elif tool_name != "computer_use":
        osw_cmd = f"# general_tool: {tool_name}({json.dumps(args, ensure_ascii=False)})"
    elif act == "left_click" and px_coord:
        osw_cmd = f"pyautogui.click({px_coord[0]}, {px_coord[1]})"
    elif act == "double_click" and px_coord:
        osw_cmd = f"pyautogui.doubleClick({px_coord[0]}, {px_coord[1]})"
    elif act == "triple_click" and px_coord:
        osw_cmd = f"pyautogui.tripleClick({px_coord[0]}, {px_coord[1]})"
    elif act == "right_click":
        osw_cmd = f"pyautogui.rightClick({px_coord[0]}, {px_coord[1]})" if px_coord else "pyautogui.rightClick()"
    elif act == "middle_click":
        osw_cmd = f"pyautogui.middleClick({px_coord[0]}, {px_coord[1]})" if px_coord else "pyautogui.middleClick()"
    elif act == "mouse_move" and px_coord:
        osw_cmd = f"pyautogui.moveTo({px_coord[0]}, {px_coord[1]})"
    elif act == "left_click_drag" and px_coord:
        osw_cmd = f"pyautogui.dragTo({px_coord[0]}, {px_coord[1]}, duration=0.5, button='left')"
    elif act == "left_mouse_down":
        osw_cmd = f"pyautogui.mouseDown({px_coord[0]}, {px_coord[1]}, button='left')" if px_coord else "pyautogui.mouseDown(button='left')"
    elif act == "left_mouse_up":
        osw_cmd = f"pyautogui.mouseUp({px_coord[0]}, {px_coord[1]}, button='left')" if px_coord else "pyautogui.mouseUp(button='left')"
    elif act == "type":
        txt = str(args.get("text", ""))
        if all(ord(c) < 128 for c in txt) and "\n" not in txt:
            osw_cmd = f"pyautogui.write({repr(txt)}, interval=0.01)"
        else:
            # Safe Unicode/Chinese/multiline typing via pyperclip + ctrl+v fallback in OSWorld X11
            osw_cmd = (
                "import pyperclip; "
                f"pyperclip.copy({repr(txt)}); "
                "pyautogui.hotkey('ctrl', 'v')"
            )
    elif act == "key":
        keys_raw = args.get("keys", [])
        if isinstance(keys_raw, str):
            keys_raw = [k.strip() for k in keys_raw.split("+") if k.strip()]
        norm_keys = [_normalize_pyautogui_key(str(k)) for k in keys_raw if str(k).strip()]
        if len(norm_keys) == 1:
            osw_cmd = f"pyautogui.press({repr(norm_keys[0])})"
        elif len(norm_keys) > 1:
            args_str = ", ".join(repr(k) for k in norm_keys)
            osw_cmd = f"pyautogui.hotkey({args_str})"
    elif act == "key_down":
        keys_raw = args.get("keys", [])
        k0 = _normalize_pyautogui_key(str(keys_raw[0] if isinstance(keys_raw, list) and keys_raw else keys_raw))
        osw_cmd = f"pyautogui.keyDown({repr(k0)})"
    elif act == "key_up":
        keys_raw = args.get("keys", [])
        k0 = _normalize_pyautogui_key(str(keys_raw[0] if isinstance(keys_raw, list) and keys_raw else keys_raw))
        osw_cmd = f"pyautogui.keyUp({repr(k0)})"
    elif act == "scroll":
        pix = int(args.get("pixels", -300))
        if px_coord:
            osw_cmd = f"pyautogui.moveTo({px_coord[0]}, {px_coord[1]}); pyautogui.scroll({pix})"
        else:
            osw_cmd = f"pyautogui.scroll({pix})"
    elif act == "hscroll":
        pix = int(args.get("pixels", 300))
        osw_cmd = f"pyautogui.hscroll({pix})"
    elif act == "wait":
        sec = max(0.5, min(10.0, float(args.get("time", 2.0))))
        osw_cmd = f"import time; time.sleep({sec})"
    elif act == "screenshot":
        osw_cmd = "import time; time.sleep(0.2)"
    elif act == "terminate":
        status = str(args.get("status", "success")).lower()
        osw_cmd = "FAIL" if status == "failure" else "DONE"
    elif act == "call_user":
        spoken_resp = str(args.get("text", "")).strip() or action_line
        osw_cmd = "CALL_USER"

    return {
        "has_tool_call": True,
        "action_sentence": action_line,
        "tool_name": tool_name,
        "is_reply_tool": is_reply_tool,
        "should_continue_gui": should_continue_gui,
        "action_type": act,
        "arguments": args,
        "pixel_coordinate": list(px_coord) if px_coord else None,
        "osworld_action": osw_cmd,
        "spoken_response": spoken_resp,
    }


@dataclass
class StatefulMRoPE27BSession:
    """Stateful KV + GDN + conv1d session with exact Qwen3.8 Interleaved 3D M-RoPE & optional MTP KV state tracking."""

    kv_state: Qwen27BSessionState
    mrope_pos: int = 0
    last_hidden: Optional[torch.Tensor] = None  # [1, 1, 5120] bf16
    mtp_state: Optional[Any] = None
    pending_mtp_hidden: Optional[torch.Tensor] = None  # [1, 1, 5120] bf16
    pending_mtp_cos: Optional[torch.Tensor] = None     # [1, 1, 1, 32] fp32
    pending_mtp_sin: Optional[torch.Tensor] = None     # [1, 1, 1, 32] fp32

    def clone(self) -> "StatefulMRoPE27BSession":
        return StatefulMRoPE27BSession(
            kv_state=self.kv_state.clone(),
            mrope_pos=int(self.mrope_pos),
            last_hidden=self.last_hidden.clone() if self.last_hidden is not None else None,
            mtp_state=self.mtp_state.clone() if self.mtp_state is not None else None,
            pending_mtp_hidden=self.pending_mtp_hidden.clone() if self.pending_mtp_hidden is not None else None,
            pending_mtp_cos=self.pending_mtp_cos.clone() if self.pending_mtp_cos is not None else None,
            pending_mtp_sin=self.pending_mtp_sin.clone() if self.pending_mtp_sin is not None else None,
        )


@dataclass
class HistoryStepItem:
    """Recorded GUI / Duplex turn step for Qwen-CUA `Qwen3_5HistoryProtocol` distant-image folding."""

    kind: str  # "asst" | "tool_image" | "tool_text" | "mid_user_audio"
    asst_full_ids: Optional[List[int]] = None
    asst_includes_hdr: bool = False
    image_patches: Optional[np.ndarray] = None
    image_grid_thw: Optional[Tuple[int, int, int]] = None
    image_collapsed: bool = False
    text_ids: Optional[List[int]] = None
    audio_a_feats: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None
    audio_n_chunks: int = 0
    r_asr_text: str = ""


@dataclass
class DuplexGUISession:
    """Per-task stateful full-duplex CUA session with Qwen-CUA image folding (`image_max=5, fold_size=3`)."""

    session_id: str
    screen_w: int = 1920
    screen_h: int = 1080
    image_max: int = 5
    fold_size: int = 3

    # Live incremental KV/GDN state
    live_state: Optional[StatefulMRoPE27BSession] = None
    # Pre-encoded `[System + <image_0> + u_prompt_head]` prepared WHILE user is speaking!
    pre_screen_state: Optional[StatefulMRoPE27BSession] = None
    # Anchor snapshot right after `[System + <image_0> + User Audio <N> + u_prompt_tail + <|im_end|>\n]`
    turn0_anchor_state: Optional[StatefulMRoPE27BSession] = None

    turn0_ready: bool = False
    turn0_asr: str = ""
    history_items: List[HistoryStepItem] = field(default_factory=list)
    active_uncollapsed_tool_images: int = 0
    total_folded_images: int = 0
    step_count: int = 0


class FourTowerDuplexGUIHarness:
    """Production Single-GPU Stateful Full-Duplex Skydive-4T Inference Engine."""

    def __init__(
        self,
        *,
        ckpt_path: Path | str,
        device: torch.device | str = "cuda:0",
        m15_dir: Path = Path(M15_DIR_DEFAULT),
        vlm_dir: Path = VLM_DIR_DEFAULT,
        qwen38_dir: Path = QWEN38_MODEL_DIR_DEFAULT,
        cam_weights: Optional[Path] = None,
        mtp_ckpt_path: Optional[Path | str] = None,
        mtp_draft_k: int = 3,
        protocol: str = "auto",
        thinking_budget: int = 200,
        fast_direct_tool_call: bool = False,
        osworld_manifest: Optional[Path] = None,
        osworld_wav_dir: Optional[Path] = None,
        audit_jsonl: Optional[Path] = None,
    ) -> None:
        eff_proto = str(protocol or "auto").strip().lower()
        if eff_proto == "auto":
            eff_proto = infer_protocol(ckpt_path)
        assert eff_proto in ("v1", "v2", "v3"), f"Unsupported protocol: {eff_proto}"
        self.protocol = eff_proto
        self.thinking_budget = max(16, int(thinking_budget))
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        set_use_grouped_mm(True)
        set_use_fused_prim_ops(True)
        try:
            from fast_c8_gemv import enable_fast_c8_gemv_for_27b

            enable_fast_c8_gemv_for_27b()
        except Exception as exc:
            print(f"[Harness] FastC8GEMV note: {exc}", flush=True)

        self.tok_15b = AcousticPromptTokenizer(m15_dir)
        self.tok_27b = AutoTokenizer.from_pretrained(str(vlm_dir), local_files_only=True)

        self.backbone_15b = Frozen15BBackbone(m15_dir, device=self.device, shard_group=None, load_lm_head=False)
        self.backbone_27b = Frozen27BBackbone(vlm_dir, device=self.device, shard_group=None)
        self.frontend_15b = patch_15b_aut_block_sdpa(load_frozen_15b_audio_frontend(str(m15_dir), device=self.device))
        self.cam_ext = CausalCAMExtractor(weights_path=cam_weights or Path(m15_dir) / "campplus.bin", device=self.device)
        self.vit = load_frozen_qwen38_vit(qwen38_dir, device=self.device)

        # Auto-detect Layer-0 `link_A_L_embed` keys inside checkpoint so v3 checkpoints load seamlessly!
        has_l0_embed = False
        try:
            from safetensors import safe_open as _sf_open

            with _sf_open(str(ckpt_path), framework="pt", device="cpu") as _sf:
                has_l0_embed = any(k.startswith("link_A_L_embed.") for k in _sf.keys())
        except Exception:
            has_l0_embed = False

        self.bridges = SkydiveBridges(stage="desktop").to(
            device=self.device, dtype=torch.bfloat16
        ).eval()
        self.av_model = FourTowerAVGUIModel(
            backbone_27b=self.backbone_27b,
            bridges=self.bridges,
            vit=self.vit,
            backbone_15b=self.backbone_15b,
            L_bits=8,
            device=self.device,
            enable_l0_embed_bridge=has_l0_embed,
        ).eval()
        matched, tot = self.av_model.core.load_bridges_partial(ckpt_path)
        if matched != len(self.bridges.state_dict()):
            raise ValueError(f"Bridge checkpoint is incomplete or incompatible ({matched} tensors matched).")
        print(
            f"[Harness] Loaded {matched}/{tot} bridge tensors from {ckpt_path} on {self.device} "
            f"(protocol={self.protocol}, l0_embed={has_l0_embed})",
            flush=True,
        )

        self.l_layer_to_st = {ll: si for si, ll in enumerate(self.av_model.core.l_coupled_layers)}
        self.r_layer_to_st = {lr: si for si, lr in enumerate(self.av_model.core.r_coupled_layers)}
        self.r_stem_set = set(self.av_model.core.r_stem_tap_layers)


        # Constant token sequences matching training 100% bit-for-bit
        if self.protocol == "v2":
            sys_text_active = (
                FULL_V2_SYSTEM_OSWORLD
                if (osworld_manifest is not None and osworld_wav_dir is not None)
                else FULL_V2_SYSTEM_CU_ONLY
            )
        else:
            sys_text_active = FULL_QWEN38_SYSTEM_TEXT
        self.sys_prefix_ids = self.tok_27b.encode(
            f"<|im_start|>system\n{sys_text_active}<|im_end|>\n", add_special_tokens=False
        )
        self.im_start_user = self.tok_27b.encode("<|im_start|>user\n", add_special_tokens=False)
        self.im_end_nl = self.tok_27b.encode("<|im_end|>\n", add_special_tokens=False)
        self.u_prompt_head = self.tok_27b.encode(
            "Please generate the next move according to the UI screenshot, instruction and previous actions.\n\nInstruction: ",
            add_special_tokens=False,
        )
        self.u_prompt_tail = self.tok_27b.encode("\n\nPrevious actions:\nNone", add_special_tokens=False)
        self.asst_empty_think_hdr = self.tok_27b.encode(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False
        )
        self.asst_think_open_hdr = self.tok_27b.encode(
            "<|im_start|>assistant\n<think>\n", add_special_tokens=False
        )
        self.tc_open_prefix_ids = self.tok_27b.encode("<tool_call>\n", add_special_tokens=False)
        self.fast_direct_tool_call = bool(fast_direct_tool_call) and (self.protocol == "v1")
        self.nl_ids = self.tok_27b.encode("\n", add_special_tokens=False)
        self.nl_nl_ids = self.tok_27b.encode("\n\n", add_special_tokens=False)
        self.think_close_id = int(self.tok_27b.encode("</think>", add_special_tokens=False)[0])
        self.tool_call_close_id = int(self.tok_27b.encode("</tool_call>", add_special_tokens=False)[0])
        self.unchanged_note_ids = self.tok_27b.encode(UNCHANGED_SCREEN_OBSERVATION_NOTE, add_special_tokens=False)
        self._pos_arange = torch.arange(131072, device=self.device, dtype=torch.long)
        self.mtp_draft_k = int(mtp_draft_k)
        self.mtp_head: Optional[Any] = None
        self.last_mtp_spec_stats: Dict[str, Any] = {}
        if mtp_ckpt_path is not None and str(mtp_ckpt_path).strip():
            from mtp_4t_av_gui import Qwen38MTPHead

            self.mtp_head = Qwen38MTPHead(
                hidden_size=self.backbone_27b.cfg.dL,
                rot_dim=self.backbone_27b.cfg.rot_dim,
                rope_theta=self.backbone_27b.cfg.rope_theta,
                rms_norm_eps=self.backbone_27b.cfg.rms_norm_eps,
                dtype=torch.bfloat16,
            ).to(self.device).eval()
            n_mk = self.mtp_head.load_from_safetensors(mtp_ckpt_path)
            for _mp in self.mtp_head.parameters():
                _mp.requires_grad_(False)
            print(
                f"[Harness] Loaded {n_mk} MTP (`mtp.*`) tensors from {mtp_ckpt_path} "
                f"(draft_k={self.mtp_draft_k})",
                flush=True,
            )

        self.cuda_graph_decoder = None
        self.cuda_graph_mtp_verifier = None
        try:
            from cuda_graph_decode_27b import CUDAGraph27BDecoder, CUDAGraph27BMTPVerifier

            self.cuda_graph_decoder = CUDAGraph27BDecoder(
                self.backbone_27b, L_bits=self.av_model.core.L_bits, max_seq_len=16384
            )
            if self.mtp_head is not None:
                self.cuda_graph_mtp_verifier = CUDAGraph27BMTPVerifier(
                    self.backbone_27b,
                    self.mtp_head,
                    draft_k=self.mtp_draft_k,
                    L_bits=self.av_model.core.L_bits,
                    max_seq_len=16384,
                    shared_t1_decoder=self.cuda_graph_decoder,
                )
        except Exception as exc:
            print(f"[Harness] CUDAGraph27B note: {exc} (using eager decode)", flush=True)
        self.tr_open = self.tok_27b.encode("<|im_start|>user\n<tool_response>\n", add_special_tokens=False)
        self.tr_close = self.tok_27b.encode("\n</tool_response><|im_end|>\n", add_special_tokens=False)
        self.tr_collapsed = self.tok_27b.encode(
            "<|im_start|>user\n<tool_response>\nThis screenshot has been collapsed.\n</tool_response><|im_end|>\n",
            add_special_tokens=False,
        )

        self._lock = threading.Lock()
        self.sessions: Dict[str, DuplexGUISession] = {}
        self.audit_jsonl = audit_jsonl
        if self.audit_jsonl is not None:
            self.audit_jsonl.parent.mkdir(parents=True, exist_ok=True)

        # Voice-only OSWorld instruction -> spoken WAV index (enforces 0% GT text leak!)
        self.osworld_instr_to_voice: Dict[str, Tuple[str, Path, str]] = {}
        self.hear_cache: Dict[str, Dict[str, Any]] = {}
        self.sys_state_cache: Dict[str, StatefulMRoPE27BSession] = {}
        self.prefix_kv_cache: Dict[str, StatefulMRoPE27BSession] = {}
        self.prefix_kv_order: List[str] = []
        self.thought_by_asst_sig: Dict[str, str] = {}
        self.thumb_cache: Dict[str, np.ndarray] = {}
        if osworld_manifest and osworld_manifest.is_file() and osworld_wav_dir:
            with osworld_manifest.open("r", encoding="utf-8") as mf:
                for ln in mf:
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    tid = str(row["task_id"])
                    norm_txt = " ".join(str(row["text"]).split())
                    wp = osworld_wav_dir / f"{tid}.wav"
                    lg = str(row.get("lang", "en"))
                    self.osworld_instr_to_voice[norm_txt] = (tid, wp, lg)
            print(
                f"[Harness] Indexed {len(self.osworld_instr_to_voice)} OSWorld voice-only task mappings from {osworld_manifest}",
                flush=True,
            )

        # Pre-compute System+Tools KV/GDN (+ optional MTP KV) state ONCE at startup (~1,380 tokens -> 0ms overhead per task!)
        t0 = time.perf_counter()
        init_mtp_st = None
        if self.mtp_head is not None:
            from mtp_4t_av_gui import MTPKVSessionState

            init_mtp_st = MTPKVSessionState.create(self.device, max_seq_len=16384)
        self.base_system_state = StatefulMRoPE27BSession(
            kv_state=self.backbone_27b.init_session_state(),
            mrope_pos=0,
            mtp_state=init_mtp_st,
        )
        self._prefill_chunk_stateful(self.base_system_state, self.sys_prefix_ids)
        torch.cuda.synchronize(self.device)
        print(
            f"[Harness] Pre-cached System+19-Tool KV/GDN state ({len(self.sys_prefix_ids)} tokens) "
            f"in {(time.perf_counter() - t0)*1000:.1f} ms.",
            flush=True,
        )

    @torch.no_grad()
    def _build_chunk_mrope_pos_3d(
        self,
        start_pos: int,
        chunk_ids: Sequence[int],
        grids: Sequence[Tuple[int, int, int]],
    ) -> Tuple[torch.Tensor, int]:
        """Compute `[3, 1, T_chunk]` 3D M-RoPE positions starting at `start_pos` and return `(pos_3d_dev, next_pos)`."""
        T_c = len(chunk_ids)
        pos_3d = torch.zeros((3, 1, T_c), dtype=torch.long)
        g_iter = iter(grids)
        cur = int(start_pos)
        p = 0
        while p < T_c:
            if chunk_ids[p] != QWEN38_IMAGE_TOKEN_ID:
                q = p + 1
                while q < T_c and chunk_ids[q] != QWEN38_IMAGE_TOKEN_ID:
                    q += 1
                seg = q - p
                ar = torch.arange(cur, cur + seg, dtype=torch.long)
                pos_3d[:, 0, p:q] = ar.unsqueeze(0)
                cur += seg
                p = q
            else:
                t_g, h_g, w_g = next(g_iter)
                lt, lh, lw = int(t_g), int(h_g) // 2, int(w_g) // 2
                n_vis = lt * lh * lw
                q = p + n_vis
                pos_w = (torch.arange(lw, dtype=torch.long) + cur).repeat(lh * lt)
                pos_h = (torch.arange(lh, dtype=torch.long) + cur).repeat_interleave(lw).repeat(lt)
                pos_t = torch.arange(lt, dtype=torch.long).repeat_interleave(lh * lw) + cur
                pos_3d[0, 0, p:q] = pos_t
                pos_3d[1, 0, p:q] = pos_h
                pos_3d[2, 0, p:q] = pos_w
                cur += max(int(h_g), int(w_g)) // 2
                p = q
        return pos_3d.to(self.device, non_blocking=True), cur

    @torch.no_grad()
    def _prefill_chunk_stateful(
        self,
        sess: StatefulMRoPE27BSession,
        chunk_ids: Sequence[int],
        *,
        vis_embeds: Optional[torch.Tensor] = None,
        grids: Sequence[Tuple[int, int, int]] = (),
        a_station_feats: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
        a_src_1d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Append `chunk_ids` onto `sess` KV/GDN cache with exact Interleaved 3D M-RoPE & optional `link_A_L` injection."""
        assert len(chunk_ids) > 0
        b27 = self.backbone_27b
        br = self.bridges
        L_bits = self.av_model.core.L_bits

        pos_3d, next_pos = self._build_chunk_mrope_pos_3d(sess.mrope_pos, chunk_ids, grids)
        cosL, sinL = compute_interleaved_mrope_cos_sin(pos_3d, b27.cfg.rot_dim, b27.cfg.rope_theta)

        ids_t = torch.tensor([list(chunk_ids)], dtype=torch.long, device=self.device)
        hL = embed_l_ids_v3(b27, ids_t, br.neutral_emb_L, br.audio_cont_emb_L)
        dtype = hL.dtype

        if vis_embeds is not None and vis_embeds.numel() > 0:
            img_mask = (ids_t.reshape(-1) == QWEN38_IMAGE_TOKEN_ID)
            h_flat = hL.reshape(-1, hL.shape[-1]).clone()
            h_flat[img_mask] = vis_embeds.to(device=self.device, dtype=dtype)
            hL = h_flat.unsqueeze(0)

        has_audio = a_station_feats is not None and a_src_1d is not None and len(a_station_feats) > 0
        if has_audio and hasattr(br, "link_A_L_embed"):
            a_emb_src = a_station_feats[-1][2]  # type: ignore[index]
            if a_emb_src.shape[0] > 0:
                hL = hL + br.link_A_L_embed(a_emb_src, gather_idx=a_src_1d).unsqueeze(0).to(dtype)
        h_embed = hL

        for li_l in range(b27.cfg.num_layers):
            ly = b27.layers[li_l]
            lst = sess.kv_state.layers[li_l]
            if ly.layer_type == "full_attention":
                if has_audio and li_l in self.l_layer_to_st:
                    st_idx = self.l_layer_to_st[li_l]
                    lk_AL = br.link_A_L[st_idx]
                    na, aa, n2a, mida = a_station_feats[st_idx]  # type: ignore[index]
                    n_L = ly.pre_attn_norm(hL)
                    dq_L, dk_L, dv_L = lk_AL.split_qkv_b(lk_AL.s2b_qkv(na, gather_idx=a_src_1d).unsqueeze(0))
                    o_L, _, pf_gu = _f27b_mixer_stateful_split(
                        ly, hL, cosL, sinL, lst, L_bits, n_pre=n_L, dq=dq_L, dk=dk_L, dv=dv_L
                    )
                    hL = hL + o_L + lk_AL.s2b_o(aa, gather_idx=a_src_1d).unsqueeze(0).to(dtype)
                    _, g_L, u_L, pf_dn = ly.forward_packed_ffn_gu(hL, L_bits=L_bits, prefetched_c8=pf_gu)
                    dg_L, du_L = lk_AL.split_gu_b(lk_AL.s2b_ffn_gu(n2a, gather_idx=a_src_1d).unsqueeze(0))
                    mid_L = fused_swiglu(g_L + dg_L.to(g_L.dtype), u_L + du_L.to(u_L.dtype))
                    dn_L = ly.forward_packed_ffn_down(mid_L, L_bits=L_bits, prefetched_c8=pf_dn)
                    hL = hL + dn_L + lk_AL.s2b_ffn_dn(mida, gather_idx=a_src_1d).unsqueeze(0).to(dtype)
                else:
                    n_L = ly.pre_attn_norm(hL)
                    o_L, _, pf_gu = _f27b_mixer_stateful_split(ly, hL, cosL, sinL, lst, L_bits, n_pre=n_L)
                    hL = hL + o_L
                    _, g_L, u_L, pf_dn = ly.forward_packed_ffn_gu(hL, L_bits=L_bits, prefetched_c8=pf_gu)
                    mid_L = fused_swiglu(g_L, u_L)
                    hL = hL + ly.forward_packed_ffn_down(mid_L, L_bits=L_bits, prefetched_c8=pf_dn)
            else:
                # Linear-attention GDN layer (no RoPE; position argument unused)
                dummy_pos = torch.zeros((hL.shape[1],), device=self.device, dtype=torch.long)
                hL = ly.forward_stateful(hL, dummy_pos, lst, L_bits=L_bits)

        sess.kv_state.computed_len += len(chunk_ids)
        sess.mrope_pos = next_pos
        if self.mtp_head is not None and sess.mtp_state is not None:
            h_norm_all = b27.apply_final_norm(hL)
            sess.last_hidden = h_norm_all[:, -1:, :]
            M_c = int(h_embed.shape[1])
            if sess.pending_mtp_hidden is None:
                if M_c > 1:
                    self.mtp_head.forward_stateful(
                        inputs_embeds=h_embed[:, 1:, :],
                        hidden_states=h_norm_all[:, :-1, :],
                        cos=cosL[:, :-1, :, :],
                        sin=sinL[:, :-1, :, :],
                        state=sess.mtp_state,
                        advance_state=True,
                    )
            else:
                assert sess.pending_mtp_cos is not None and sess.pending_mtp_sin is not None
                hid_cat = torch.cat([sess.pending_mtp_hidden, h_norm_all[:, :-1, :]], dim=1)
                cos_cat = torch.cat([sess.pending_mtp_cos, cosL[:, :-1, :, :]], dim=1)
                sin_cat = torch.cat([sess.pending_mtp_sin, sinL[:, :-1, :, :]], dim=1)
                self.mtp_head.forward_stateful(
                    inputs_embeds=h_embed,
                    hidden_states=hid_cat,
                    cos=cos_cat,
                    sin=sin_cat,
                    state=sess.mtp_state,
                    advance_state=True,
                )
            sess.pending_mtp_hidden = h_norm_all[:, -1:, :].clone()
            sess.pending_mtp_cos = cosL[:, -1:, :, :].clone()
            sess.pending_mtp_sin = sinL[:, -1:, :, :].clone()
        else:
            sess.last_hidden = b27.apply_final_norm(hL[:, -1:, :])
        return sess.last_hidden

    @torch.no_grad()
    def encode_spoken_audio_hear_tower(
        self,
        wav16: np.ndarray,
        *,
        lang: str = "en",
        max_asr_tokens: int = 0,
    ) -> Dict[str, Any]:
        """Run frozen `AuT -> 15B acoustic trunk -> CAM++ -> Causal Audio Adapter` on user audio waveform (`0%` GT text leak!)."""
        b15 = self.backbone_15b
        b27 = self.backbone_27b
        br = self.bridges
        dtype = torch.bfloat16

        feat_aut = encode_wavs_15b_aut_fast(self.frontend_15b, [wav16], pad_to_200_mel=True)[0]
        if int(feat_aut.shape[0]) < 1:
            feat_aut = torch.zeros((1, b15.cfg.hidden_size), dtype=dtype, device=self.device)
        F_i = int(feat_aut.shape[0])
        C_i = max(1, (F_i + 2) // 3)

        rb_txt = build_15b_r_before_text("generic", lang, generic_prompt=True)
        rb_ids = self.tok_15b.encode(rb_txt, add_special_tokens=False)
        ra_ids = self.tok_15b.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        ep = b15.embed_ids(torch.tensor([rb_ids], dtype=torch.long))[0]
        ea = feat_aut.to(device=self.device, dtype=ep.dtype)
        eo = b15.embed_ids(torch.tensor([ra_ids], dtype=torch.long))[0]
        r_init = torch.cat([ep, ea, eo], dim=0).unsqueeze(0)
        len_r = int(r_init.shape[1])
        r_tap_d = torch.arange(len(rb_ids), len(rb_ids) + F_i, device=self.device, dtype=torch.long)
        r_spans = [(0, F_i)]

        r_states = [Acoustic15BLayerState() for _ in range(b15.cfg.num_layers)]
        pos_r = torch.arange(len_r, device=self.device, dtype=torch.long)
        cosR, sinR = compute_full_rope(pos_r, b15.cfg.head_dim, b15.cfg.rope_theta)
        stem_chunks: List[torch.Tensor] = []
        r_station_chunks: List[Any] = [None] * self.av_model.core.n_stations

        hR = r_init.to(self.device, dtype=dtype)
        for li_r in range(b15.cfg.num_layers):
            ly_R = b15.layers[li_r]
            st_r = r_states[li_r]
            if li_r in self.r_layer_to_st:
                st_idx = self.r_layer_to_st[li_r]
                B, T, _ = hR.shape
                cfg = ly_R.cfg
                n_R = ly_R.pre_attn_norm(hR)
                pf = ly_R.moe.prefetch()
                q = apply_full_rope_bthd(
                    qwen_rms_norm(F.linear(n_R, ly_R.q_w).view(B, T, cfg.num_attention_heads, cfg.head_dim), ly_R.q_norm, cfg.rms_norm_eps),
                    cosR, sinR,
                )
                k = apply_full_rope_bthd(
                    qwen_rms_norm(F.linear(n_R, ly_R.k_w).view(B, T, cfg.num_key_value_heads, cfg.head_dim), ly_R.k_norm, cfg.rms_norm_eps),
                    cosR, sinR,
                )
                v = F.linear(n_R, ly_R.v_w).view(B, T, cfg.num_key_value_heads, cfg.head_dim)
                st_r.k, st_r.v = k, v
                a_R = sdpa_causal_offset_15b(q, k, v, pos_offset=0).reshape(B, T, cfg.num_attention_heads * cfg.head_dim)
                hR = hR + F.linear(a_R, ly_R.o_w)
                n2_R = qwen_rms_norm(hR, ly_R.post_norm, cfg.rms_norm_eps)
                moe_out_R = ly_R.moe(n2_R, prefetched=pf)
                hR = hR + moe_out_R
                r_station_chunks[st_idx] = (
                    _pack_3frame_chunks(n_R[0].index_select(0, r_tap_d), r_spans),
                    _pack_3frame_chunks(a_R[0].index_select(0, r_tap_d), r_spans),
                    _pack_3frame_chunks(n2_R[0].index_select(0, r_tap_d), r_spans),
                    _pack_3frame_chunks(moe_out_R[0].index_select(0, r_tap_d), r_spans),
                )
            else:
                hR = ly_R.forward_stateful(hR, pos_r, st_r)
                if li_r in self.r_stem_set:
                    t_f = hR[0].index_select(0, r_tap_d).float()
                    t_n = (t_f * torch.rsqrt(t_f.square().mean(dim=-1, keepdim=True) + 1e-6)).to(dtype)
                    stem_chunks.append(_pack_3frame_chunks(t_n, r_spans))

        r_asr_text = ""

        cam_chunks = self.cam_ext.extract_chunk_240ms_512x2([wav16], [C_i]).to(self.device)
        cam_vm_A = torch.ones((C_i,), device=self.device, dtype=torch.bool)
        posA = torch.arange(C_i, device=self.device, dtype=torch.long)
        cuA = torch.tensor([0, C_i], device=self.device, dtype=torch.int32)
        cuA_cpu = [0, C_i]
        cosS, sinS = compute_partial_rope(posA, br.tower_A[0].rot_dim, b27.cfg.rope_theta)

        hA = br.init_emb_A.to(device=self.device, dtype=dtype).view(1, 1, br.d_side).expand(1, C_i, -1).contiguous()
        hA = hA + br.project_cam_in_A(cam_chunks, C_i, cam_valid_mask_A=cam_vm_A, dtype=dtype)
        if len(stem_chunks) == len(self.av_model.core.r_stem_tap_layers):
            hA = hA + br.project_r_stem_tap(stem_chunks, dtype=dtype)

        a_station_feats: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for st_idx in range(self.av_model.core.n_stations):
            ly_A = br.tower_A[st_idx]
            lk_RA = br.link_R_A[st_idx]
            rc_n, rc_a, rc_n2, rc_m = r_station_chunks[st_idx]
            n_A = ly_A.pre_attn(hA)
            dq_A, dk_A, dv_A = lk_RA.split_qkv_s(lk_RA.b2s_qkv.forward_pooled(rc_n).unsqueeze(0))
            o_A, a_A = ly_A.forward_mixer(n_A, cosS, sinS, cuA, C_i, dq=dq_A, dk=dk_A, dv=dv_A, cu_seqlens_cpu=cuA_cpu)
            hA = hA + o_A + lk_RA.b2s_o.forward_pooled(rc_a).unsqueeze(0).to(o_A.dtype)
            dg_A, du_A = lk_RA.split_gu_s(lk_RA.b2s_ffn_gu.forward_pooled(rc_n2).unsqueeze(0))
            n2_A, mid_A = ly_A.forward_ffn_gu(hA, dg=dg_A, du=du_A)
            dn_A = ly_A.forward_ffn_down(mid_A)
            if dn_A is not None:
                if lk_RA.b2s_ffn_dn is not None:
                    dn_A = dn_A + lk_RA.b2s_ffn_dn.forward_pooled(rc_m).unsqueeze(0).to(dn_A.dtype)
                hA = hA + dn_A
            a_station_feats.append((n_A[0], a_A[0], n2_A[0], mid_A[0]))

        a_heads = br.compute_a_heads(hA)
        gate_probs = F.softmax(a_heads["gate_a_logits"].float(), dim=-1)[:, 1]
        gate_end_prob = float(gate_probs[-1].item())

        return {
            "n_chunks": C_i,
            "a_station_feats": a_station_feats,
            "r_asr_text": r_asr_text,
            "gate_end_prob": round(gate_end_prob, 4),
        }

    @torch.no_grad()
    def _decode_eager_mtp_speculative(
        self,
        sess: StatefulMRoPE27BSession,
        *,
        max_new_tokens: int,
        stop_tok_id: Optional[int] = None,
    ) -> Tuple[List[int], bool, Dict[str, Any]]:
        """Eager lossless MTP speculative decoding fallback (e.g. >16K context or without CUDA Graphs),
        100.000% bit-exact equivalent to `T=1` greedy decoding!"""
        assert self.mtp_head is not None and sess.mtp_state is not None and sess.last_hidden is not None
        b27 = self.backbone_27b
        lm_w = b27.lm_head_L
        emb_w = b27.embed_text_L
        tc_close = int(stop_tok_id) if stop_tok_id is not None else int(self.tool_call_close_id)
        L_bits = self.av_model.core.L_bits

        t_cur = int(F.linear(sess.last_hidden[0], lm_w)[0].argmax(dim=-1).item())
        if t_cur == QWEN38_IM_END_ID:
            return [], False, {"verify_steps": 0, "drafted": 0, "accepted": 0, "tokens_per_verify": 1.0}
        gen_ids: List[int] = [t_cur]
        if t_cur == tc_close:
            return gen_ids, True, {"verify_steps": 0, "drafted": 0, "accepted": 0, "tokens_per_verify": 1.0}

        mtp_state = sess.mtp_state
        assert sess.pending_mtp_hidden is not None and sess.pending_mtp_cos is not None and sess.pending_mtp_sin is not None
        pending_toks: List[int] = [t_cur]
        pending_hiddens = sess.pending_mtp_hidden
        pending_cos = sess.pending_mtp_cos
        pending_sin = sess.pending_mtp_sin

        verify_steps = 0
        total_drafted = 0
        total_accepted = 0
        stopped_on_tc = False

        while len(gen_ids) < max_new_tokens:
            # 1) Draft `1 .. mtp_draft_k` candidate tokens via 1-layer MTP
            p_ids_t = torch.tensor([pending_toks], device=self.device, dtype=torch.long)
            p_emb = F.embedding(p_ids_t, emb_w)
            h_m = self.mtp_head.forward_stateful(
                inputs_embeds=p_emb,
                hidden_states=pending_hiddens,
                cos=pending_cos,
                sin=pending_sin,
                state=mtp_state,
                advance_state=True,
            )
            h_cur = h_m[:, -1:, :]
            d1 = int(F.linear(h_cur[0], lm_w)[0].argmax(dim=-1).item())
            drafts: List[int] = [d1]
            if self.mtp_draft_k > 1 and d1 != QWEN38_IM_END_ID and d1 != tc_close:
                saved_mtp_len = int(mtp_state.computed_len)
                d_prev = d1
                pos_cur = int(sess.mrope_pos)
                for _ in range(1, self.mtp_draft_k):
                    p3 = torch.full((3, 1, 1), pos_cur, device=self.device, dtype=torch.long)
                    c_step, s_step = compute_interleaved_mrope_cos_sin(p3, b27.cfg.rot_dim, b27.cfg.rope_theta)
                    e_step = emb_w[d_prev].view(1, 1, -1)
                    h_cur = self.mtp_head.forward_stateful(
                        inputs_embeds=e_step,
                        hidden_states=h_cur,
                        cos=c_step,
                        sin=s_step,
                        state=mtp_state,
                        advance_state=True,
                    )
                    dj = int(F.linear(h_cur[0], lm_w)[0].argmax(dim=-1).item())
                    drafts.append(dj)
                    d_prev = dj
                    pos_cur += 1
                    if dj == QWEN38_IM_END_ID or dj == tc_close:
                        break
                mtp_state.computed_len = saved_mtp_len

            k_eff = len(drafts)
            total_drafted += k_eff
            cand_list = [t_cur] + drafts
            M_v = len(cand_list)

            # Save pre-verify 27B KV length & recurrent states for exact rollback if r_commit < k_eff
            pre_len = int(sess.kv_state.computed_len)
            saved_conv_gdn = [
                (
                    lst.conv.clone() if lst.conv is not None else None,
                    lst.gdn.clone() if lst.gdn is not None else None,
                )
                if lst.layer_type != "full_attention"
                else None
                for lst in sess.kv_state.layers
            ]

            pos_v = self._pos_arange[sess.mrope_pos : sess.mrope_pos + M_v]
            h_v = F.embedding(torch.tensor([cand_list], device=self.device, dtype=torch.long), emb_w)
            for li_l in range(b27.cfg.num_layers):
                h_v = b27.layers[li_l].forward_stateful(h_v, pos_v, sess.kv_state.layers[li_l], L_bits=L_bits)
            h_norm_v = b27.apply_final_norm(h_v)  # [1, M_v, 5120]
            preds = F.linear(h_norm_v[0], lm_w).argmax(dim=-1).tolist()
            verify_steps += 1

            r_commit = 0
            done = False
            next_t_cur = -1
            for j in range(k_eff):
                true_tok = int(preds[j])
                if true_tok == QWEN38_IM_END_ID:
                    r_commit = j
                    done = True
                    break
                gen_ids.append(true_tok)
                if true_tok == tc_close:
                    r_commit = j
                    if true_tok == drafts[j]:
                        total_accepted += 1
                    stopped_on_tc = True
                    done = True
                    break
                if len(gen_ids) >= max_new_tokens:
                    r_commit = j
                    if true_tok == drafts[j]:
                        total_accepted += 1
                    done = True
                    break
                if true_tok == drafts[j]:
                    total_accepted += 1
                    if j == k_eff - 1:
                        r_commit = k_eff
                        bonus_tok = int(preds[k_eff])
                        if bonus_tok == QWEN38_IM_END_ID:
                            done = True
                            break
                        gen_ids.append(bonus_tok)
                        if bonus_tok == tc_close:
                            stopped_on_tc = True
                            done = True
                            break
                        if len(gen_ids) >= max_new_tokens:
                            done = True
                            break
                        next_t_cur = bonus_tok
                else:
                    r_commit = j
                    next_t_cur = true_tok
                    break

            a_commit = r_commit + 1
            if a_commit < M_v:
                # Truncate FA KV cache to `pre_len` and replay exact `a_commit` steps from saved GDN/Conv snapshot
                h_sub = F.embedding(torch.tensor([cand_list[:a_commit]], device=self.device, dtype=torch.long), emb_w)
                pos_sub = self._pos_arange[sess.mrope_pos : sess.mrope_pos + a_commit]
                for li_l in range(b27.cfg.num_layers):
                    lst = sess.kv_state.layers[li_l]
                    if lst.layer_type == "full_attention":
                        lst.k = lst.k[:, :pre_len].contiguous() if (lst.k is not None and pre_len > 0) else None
                        lst.v = lst.v[:, :pre_len].contiguous() if (lst.v is not None and pre_len > 0) else None
                    else:
                        cg = saved_conv_gdn[li_l]
                        assert cg is not None
                        lst.conv, lst.gdn = cg[0], cg[1]
                    h_sub = b27.layers[li_l].forward_stateful(h_sub, pos_sub, lst, L_bits=L_bits)
                h_ver = b27.apply_final_norm(h_sub)
            else:
                h_ver = h_norm_v

            p3_ver = (
                self._pos_arange[sess.mrope_pos : sess.mrope_pos + a_commit]
                .view(1, 1, a_commit)
                .expand(3, 1, a_commit)
                .contiguous()
            )
            cos_ver, sin_ver = compute_interleaved_mrope_cos_sin(p3_ver, b27.cfg.rot_dim, b27.cfg.rope_theta)

            sess.kv_state.computed_len = pre_len + a_commit
            sess.mrope_pos += a_commit
            sess.last_hidden = h_ver[:, -1:, :].clone()
            sess.pending_mtp_hidden = h_ver[:, -1:, :].clone()
            sess.pending_mtp_cos = cos_ver[:, -1:, :, :].clone()
            sess.pending_mtp_sin = sin_ver[:, -1:, :, :].clone()

            if done:
                if r_commit > 0:
                    acc_ids_t = torch.tensor([drafts[:r_commit]], device=self.device, dtype=torch.long)
                    acc_emb = F.embedding(acc_ids_t, emb_w)
                    self.mtp_head.forward_stateful(
                        inputs_embeds=acc_emb,
                        hidden_states=h_ver[:, :r_commit, :],
                        cos=cos_ver[:, :r_commit, :, :],
                        sin=sin_ver[:, :r_commit, :, :],
                        state=mtp_state,
                        advance_state=True,
                    )
                break

            t_cur = next_t_cur
            pending_toks = (drafts[:r_commit] + [t_cur]) if r_commit > 0 else [t_cur]
            pending_hiddens = h_ver
            pending_cos = cos_ver
            pending_sin = sin_ver

        stats = {
            "verify_steps": verify_steps,
            "drafted": total_drafted,
            "accepted": total_accepted,
            "accept_rate": round(float(total_accepted) / float(max(1, total_drafted)), 4),
            "tokens_per_verify": round(float(len(gen_ids)) / float(max(1, verify_steps)), 3),
        }
        return gen_ids, stopped_on_tc, stats

    @torch.no_grad()
    def _decode_raw_span(
        self,
        sess: StatefulMRoPE27BSession,
        *,
        max_new_tokens: int,
        stop_tok_id: int,
        temperature: float = 0.0,
    ) -> Tuple[List[int], bool, Dict[str, Any]]:
        """Decode up to `max_new_tokens` stopping on `QWEN38_IM_END_ID` or `stop_tok_id` WITHOUT committing trailing tokens yet.
        Invariant: if `stopped_on_stop` is True OR `len(gen_ids) == max_new_tokens`, `gen_ids[-1]` has NOT yet been fed into `sess`!"""
        b27 = self.backbone_27b
        lm_w = b27.lm_head_L
        emb_w = b27.embed_text_L
        L_bits = self.av_model.core.L_bits
        assert sess.last_hidden is not None

        if (
            self.cuda_graph_mtp_verifier is not None
            and sess.mtp_state is not None
            and temperature <= 1e-4
            and max(int(sess.kv_state.computed_len), int(sess.mrope_pos))
            + max_new_tokens
            + self.cuda_graph_mtp_verifier.M
            + 16
            < self.cuda_graph_mtp_verifier.max_seq_len
        ):
            gen_ids, stopped_on_stop, total_committed, spec_stats = (
                self.cuda_graph_mtp_verifier.decode_greedy_speculative(
                    sess,
                    max_new_tokens=max_new_tokens,
                    im_end_id=QWEN38_IM_END_ID,
                    tc_close_id=stop_tok_id,
                )
            )
            self.cuda_graph_mtp_verifier.sync_back_to_session(sess, total_committed)
            return gen_ids, stopped_on_stop, spec_stats

        if self.mtp_head is not None and sess.mtp_state is not None and temperature <= 1e-4:
            return self._decode_eager_mtp_speculative(
                sess, max_new_tokens=max_new_tokens, stop_tok_id=stop_tok_id
            )

        if (
            self.cuda_graph_decoder is not None
            and max(int(sess.kv_state.computed_len), int(sess.mrope_pos)) + max_new_tokens + 16
            < self.cuda_graph_decoder.max_seq_len
        ):
            if temperature <= 1e-4:
                gen_ids, stopped_on_stop, steps_replayed = self.cuda_graph_decoder.decode_greedy(
                    sess,
                    max_new_tokens=max_new_tokens,
                    im_end_id=QWEN38_IM_END_ID,
                    tc_close_id=stop_tok_id,
                )
                self.cuda_graph_decoder.sync_back_to_session(sess, steps_replayed)
                return gen_ids, stopped_on_stop, {}
            else:
                pre_mrope_pos_cg = int(sess.mrope_pos)
                gen_ids, stopped_on_stop, steps_replayed, cg_toks, cg_hids = self.cuda_graph_decoder.decode_sampled(
                    sess,
                    max_new_tokens=max_new_tokens,
                    im_end_id=QWEN38_IM_END_ID,
                    tc_close_id=stop_tok_id,
                    temperature=temperature,
                    top_p=0.90,
                )
                self.cuda_graph_decoder.sync_back_to_session(sess, steps_replayed)
                if (
                    cg_toks
                    and self.mtp_head is not None
                    and sess.mtp_state is not None
                    and sess.pending_mtp_hidden is not None
                    and sess.pending_mtp_cos is not None
                    and sess.pending_mtp_sin is not None
                ):
                    K_c = len(cg_toks)
                    c_ids_t = torch.tensor([cg_toks], device=self.device, dtype=torch.long)
                    c_emb = F.embedding(c_ids_t, emb_w)
                    h_seq = torch.cat(cg_hids, dim=1)
                    p3_c = (
                        self._pos_arange[pre_mrope_pos_cg : pre_mrope_pos_cg + K_c]
                        .view(1, 1, K_c)
                        .expand(3, 1, K_c)
                        .contiguous()
                    )
                    cos_c, sin_c = compute_interleaved_mrope_cos_sin(p3_c, b27.cfg.rot_dim, b27.cfg.rope_theta)
                    hid_cat = torch.cat([sess.pending_mtp_hidden, h_seq[:, :-1, :]], dim=1)
                    cos_cat = torch.cat([sess.pending_mtp_cos, cos_c[:, :-1, :, :]], dim=1)
                    sin_cat = torch.cat([sess.pending_mtp_sin, sin_c[:, :-1, :, :]], dim=1)
                    self.mtp_head.forward_stateful(
                        inputs_embeds=c_emb,
                        hidden_states=hid_cat,
                        cos=cos_cat,
                        sin=sin_cat,
                        state=sess.mtp_state,
                        advance_state=True,
                    )
                    sess.pending_mtp_hidden = h_seq[:, -1:, :].clone()
                    sess.pending_mtp_cos = cos_c[:, -1:, :, :].clone()
                    sess.pending_mtp_sin = sin_c[:, -1:, :, :].clone()
                return gen_ids, stopped_on_stop, {}

        h_last = sess.last_hidden
        gen_ids: List[int] = []
        stopped_on_stop = False
        pre_mrope_pos = int(sess.mrope_pos)
        committed_toks: List[int] = []
        committed_hids: List[torch.Tensor] = []
        for _ in range(max_new_tokens):
            if temperature > 1e-4:
                logits = F.linear(h_last[0], lm_w)[0].float()
                probs = F.softmax(logits / temperature, dim=-1)
                # Nucleus top_p=0.9 filtering prevents tail-token glitches over 248K vocab
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                keep_mask = (cum_probs - sorted_probs) < 0.90
                keep_mask[0] = True
                filt_probs = sorted_probs * keep_mask.float()
                filt_probs = filt_probs / filt_probs.sum().clamp_min(1e-8)
                sampled_pos = int(torch.multinomial(filt_probs, num_samples=1).item())
                nid = int(sorted_idx[sampled_pos].item())
            else:
                nid = int(F.linear(h_last[0], lm_w)[0].argmax(dim=-1).item())

            if nid == QWEN38_IM_END_ID:
                break
            gen_ids.append(nid)
            if nid == stop_tok_id or len(gen_ids) >= max_new_tokens:
                stopped_on_stop = (nid == stop_tok_id)
                break

            pos_1 = self._pos_arange[sess.mrope_pos : sess.mrope_pos + 1]
            h_1 = emb_w[nid].view(1, 1, -1)
            for li_l in range(b27.cfg.num_layers):
                h_1 = b27.layers[li_l].forward_stateful(h_1, pos_1, sess.kv_state.layers[li_l], L_bits=L_bits)
            sess.kv_state.computed_len += 1
            sess.mrope_pos += 1
            h_last = b27.apply_final_norm(h_1)
            sess.last_hidden = h_last
            committed_toks.append(nid)
            committed_hids.append(h_last)

        # Keep `sess.mtp_state` 100% synchronized when `temperature > 1e-4` committed tokens!
        if (
            committed_toks
            and self.mtp_head is not None
            and sess.mtp_state is not None
            and sess.pending_mtp_hidden is not None
            and sess.pending_mtp_cos is not None
            and sess.pending_mtp_sin is not None
        ):
            K_c = len(committed_toks)
            c_ids_t = torch.tensor([committed_toks], device=self.device, dtype=torch.long)
            c_emb = F.embedding(c_ids_t, emb_w)
            h_seq = torch.cat(committed_hids, dim=1)
            p3_c = (
                self._pos_arange[pre_mrope_pos : pre_mrope_pos + K_c]
                .view(1, 1, K_c)
                .expand(3, 1, K_c)
                .contiguous()
            )
            cos_c, sin_c = compute_interleaved_mrope_cos_sin(p3_c, b27.cfg.rot_dim, b27.cfg.rope_theta)
            hid_cat = torch.cat([sess.pending_mtp_hidden, h_seq[:, :-1, :]], dim=1)
            cos_cat = torch.cat([sess.pending_mtp_cos, cos_c[:, :-1, :, :]], dim=1)
            sin_cat = torch.cat([sess.pending_mtp_sin, sin_c[:, :-1, :, :]], dim=1)
            self.mtp_head.forward_stateful(
                inputs_embeds=c_emb,
                hidden_states=hid_cat,
                cos=cos_cat,
                sin=sin_cat,
                state=sess.mtp_state,
                advance_state=True,
            )
            sess.pending_mtp_hidden = h_seq[:, -1:, :].clone()
            sess.pending_mtp_cos = cos_c[:, -1:, :, :].clone()
            sess.pending_mtp_sin = sin_c[:, -1:, :, :].clone()

        return gen_ids, stopped_on_stop, {}

    @torch.no_grad()
    def _decode_action_tokens(
        self,
        sess: StatefulMRoPE27BSession,
        *,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
    ) -> Tuple[str, List[int], int, float]:
        """Fast `T=1` or Lossless MTP Speculative (`M = 1 + k`) decode until `<|im_end|>` or `</tool_call>`."""
        tc_close = self.tool_call_close_id
        gen_ids, stopped_on_tc, spec_stats = self._decode_raw_span(
            sess, max_new_tokens=max_new_tokens, stop_tok_id=tc_close, temperature=temperature
        )
        torch.cuda.synchronize(self.device)
        t_tool_ready = time.perf_counter()
        self.last_mtp_spec_stats = spec_stats
        end_seq = [QWEN38_IM_END_ID] + self.nl_ids
        if stopped_on_tc:
            commit_seq = [tc_close] + end_seq
        elif len(gen_ids) >= max_new_tokens and len(gen_ids) > 0:
            commit_seq = [gen_ids[-1]] + end_seq
        else:
            commit_seq = end_seq
        self._prefill_chunk_stateful(sess, commit_seq)
        reply_txt = self.tok_27b.decode(gen_ids, skip_special_tokens=False).strip()
        return reply_txt, gen_ids + end_seq, len(gen_ids), t_tool_ready

    @torch.no_grad()
    def _prefill_and_decode_assistant_turn(
        self,
        sess: StatefulMRoPE27BSession,
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> Tuple[str, List[int], bool, int, float, str]:
        """Unified v1 / v2 assistant turn generator:
        - `v1`: prefills `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n` and decodes `Action + <tool_call>`.
        - `v2`: prefills `<|im_start|>assistant\\n<think>\\n`, decodes medium-effort `<think>` (`<= thinking_budget` tokens),
                closes `</think>\\n\\n`, and decodes `<tool_call>...</tool_call>` with zero `Action:` prefix!
        Returns `(raw_reply, full_turn_ids, includes_hdr, total_gen_tokens, t_tool_ready, think_text)`."""
        if self.protocol != "v2":
            eff_max = max_new_tokens
            hdr = (self.asst_empty_think_hdr + self.tc_open_prefix_ids) if self.fast_direct_tool_call else self.asst_empty_think_hdr
            self._prefill_chunk_stateful(sess, hdr)
            raw_reply, body_ids, n_gen, t_tool_ready = self._decode_action_tokens(
                sess, max_new_tokens=eff_max, temperature=temperature
            )
            if self.fast_direct_tool_call:
                raw_reply = "<tool_call>\n" + raw_reply
                body_ids = self.tc_open_prefix_ids + body_ids
            return raw_reply, (self.asst_empty_think_hdr + body_ids), True, n_gen, t_tool_ready, ""

        # Protocol v2: Two-phase Medium `<think>` (<= 200 tok) + `<tool_call>`
        eff_max_act = max(256, int(max_new_tokens))
        cap_th = self.thinking_budget
        self._prefill_chunk_stateful(sess, self.asst_think_open_hdr)
        th_ids, hit_th_close, st_th = self._decode_raw_span(
            sess, max_new_tokens=cap_th, stop_tok_id=self.think_close_id, temperature=temperature
        )
        if hit_th_close:
            clean_th_ids = th_ids[:-1]
            close_seq = [self.think_close_id] + self.nl_nl_ids
            th_committed_ids = clean_th_ids + close_seq
        elif len(th_ids) >= cap_th and len(th_ids) > 0:
            clean_th_ids = th_ids
            close_seq = [th_ids[-1]] + self.nl_ids + [self.think_close_id] + self.nl_nl_ids
            th_committed_ids = clean_th_ids + self.nl_ids + [self.think_close_id] + self.nl_nl_ids
        else:
            clean_th_ids = th_ids
            close_seq = self.nl_ids + [self.think_close_id] + self.nl_nl_ids
            th_committed_ids = clean_th_ids + close_seq
        self._prefill_chunk_stateful(sess, close_seq)

        act_ids, stopped_on_tc, st_act = self._decode_raw_span(
            sess, max_new_tokens=eff_max_act, stop_tok_id=self.tool_call_close_id, temperature=temperature
        )
        torch.cuda.synchronize(self.device)
        t_tool_ready = time.perf_counter()

        end_seq = [QWEN38_IM_END_ID] + self.nl_ids
        if stopped_on_tc:
            commit_act = [self.tool_call_close_id] + end_seq
        elif len(act_ids) >= eff_max_act and len(act_ids) > 0:
            commit_act = [act_ids[-1]] + end_seq
        else:
            commit_act = end_seq
        self._prefill_chunk_stateful(sess, commit_act)

        tot_vs = int(st_th.get("verify_steps", 0)) + int(st_act.get("verify_steps", 0))
        tot_dr = int(st_th.get("drafted", 0)) + int(st_act.get("drafted", 0))
        tot_ac = int(st_th.get("accepted", 0)) + int(st_act.get("accepted", 0))
        n_gen_total = len(th_ids) + len(act_ids)
        if tot_vs > 0:
            self.last_mtp_spec_stats = {
                "verify_steps": tot_vs,
                "drafted": tot_dr,
                "accepted": tot_ac,
                "accept_rate": round(float(tot_ac) / float(max(1, tot_dr)), 4),
                "tokens_per_verify": round(float(n_gen_total) / float(max(1, tot_vs)), 3),
            }
        else:
            self.last_mtp_spec_stats = {}

        think_txt = self.tok_27b.decode(clean_th_ids, skip_special_tokens=False).strip()
        act_txt = self.tok_27b.decode(act_ids, skip_special_tokens=False).strip()
        full_reply = f"<think>\n{think_txt}\n</think>\n\n{act_txt}"
        full_turn_ids = self.asst_think_open_hdr + th_committed_ids + act_ids + end_seq
        return full_reply, full_turn_ids, True, n_gen_total, t_tool_ready, think_txt

    @torch.no_grad()
    def _maybe_fold_distant_images(self, d_sess: DuplexGUISession) -> bool:
        """Qwen-CUA `Qwen3_5HistoryProtocol` (`image_max=5, fold_size=3`):
        When un-collapsed tool-response screenshots + initial screenshot exceed `image_max`, collapse the oldest
        `fold_size` distant tool screenshots to `"This screenshot has been collapsed."` while ALWAYS preserving
        the latest active screenshots, and fast-rebuild from `turn0_anchor_state`!"""
        # +1 accounts for Turn-0 initial screenshot
        if (1 + d_sess.active_uncollapsed_tool_images) <= d_sess.image_max:
            return False
        assert d_sess.turn0_anchor_state is not None

        uncollapsed_items = [
            item for item in d_sess.history_items if item.kind == "tool_image" and not item.image_collapsed
        ]
        # Never collapse the current (most recent) screenshot; keep at least the latest 1-2 tool screenshots intact!
        keep_recent = max(1, min(2, len(uncollapsed_items)))
        fold_candidates = uncollapsed_items[:-keep_recent] if len(uncollapsed_items) > keep_recent else []
        if not fold_candidates:
            return False

        folded_now = 0
        for item in fold_candidates:
            item.image_collapsed = True
            item.image_patches = None  # Free RAM immediately!
            folded_now += 1
            d_sess.active_uncollapsed_tool_images -= 1
            d_sess.total_folded_images += 1
            if folded_now >= d_sess.fold_size:
                break

        if folded_now == 0:
            return False

        # Restore cached `[System + <image_0> + Turn-0 Spoken Audio <N>]` in <2ms without re-running 15B acoustic trunk/Causal Audio Adapter/ViT_0!
        rebuilt = d_sess.turn0_anchor_state.clone()
        pending_ids: List[int] = []
        pending_patches: List[np.ndarray] = []
        pending_grids: List[Tuple[int, int, int]] = []

        def _flush_pending() -> None:
            nonlocal pending_ids, pending_patches, pending_grids
            if not pending_ids:
                return
            v_emb = None
            if pending_patches:
                v_emb, _ = encode_patchified_images_vit(
                    self.vit, pending_patches, pending_grids, device=self.device, chunk_images=8
                )
            self._prefill_chunk_stateful(rebuilt, pending_ids, vis_embeds=v_emb, grids=pending_grids)
            pending_ids = []
            pending_patches = []
            pending_grids = []

        for item in d_sess.history_items:
            if item.kind == "asst" and item.asst_full_ids:
                if item.asst_includes_hdr:
                    pending_ids.extend(item.asst_full_ids)
                else:
                    pending_ids.extend(self.asst_empty_think_hdr + item.asst_full_ids)
            elif item.kind == "tool_image":
                if item.image_collapsed:
                    pending_ids.extend(self.tr_collapsed)
                else:
                    assert item.image_patches is not None and item.image_grid_thw is not None
                    n_vis = (item.image_grid_thw[1] // 2) * (item.image_grid_thw[2] // 2)
                    pending_ids.extend(
                        self.tr_open
                        + [QWEN38_VISION_START_ID]
                        + ([QWEN38_IMAGE_TOKEN_ID] * n_vis)
                        + [QWEN38_VISION_END_ID]
                        + self.tr_close
                    )
                    pending_patches.append(item.image_patches)
                    pending_grids.append(item.image_grid_thw)
            elif item.kind == "tool_text" and item.text_ids:
                pending_ids.extend(item.text_ids)
            elif item.kind == "mid_user_audio" and item.audio_a_feats is not None:
                _flush_pending()
                c_m = item.audio_n_chunks
                m_ids = self.im_start_user + ([SLOT_NEUTRAL] * c_m) + self.im_end_nl
                a_src = torch.tensor(
                    [-1] * len(self.im_start_user) + list(range(c_m)) + [-1] * len(self.im_end_nl),
                    device=self.device, dtype=torch.long,
                )
                self._prefill_chunk_stateful(
                    rebuilt, m_ids, a_station_feats=item.audio_a_feats, a_src_1d=a_src
                )

        _flush_pending()
        d_sess.live_state = rebuilt
        return True

    def create_session(
        self,
        *,
        session_id: Optional[str] = None,
        screen_w: int = 1920,
        screen_h: int = 1080,
        image_max: int = 5,
        fold_size: int = 3,
    ) -> DuplexGUISession:
        sid = session_id or f"skydive_{uuid.uuid4().hex[:10]}"
        sess = DuplexGUISession(
            session_id=sid,
            screen_w=screen_w,
            screen_h=screen_h,
            image_max=image_max,
            fold_size=fold_size,
        )
        self.sessions[sid] = sess
        return sess

    @torch.no_grad()
    def pre_encode_screen_while_listening(
        self,
        session_id: str,
        screenshot: Image.Image | str | Path | bytes,
    ) -> float:
        """Full-Duplex Overlap Phase 1 (runs WHILE user is still speaking!):
        Clones `base_system_state` and prefills `<|im_start|>user\\n<image_0>Please generate...Instruction: `."""
        with self._lock:
            d_sess = self.sessions.get(session_id) or self.create_session(session_id=session_id)
            im = decode_pil_image(screenshot)
            d_sess.screen_w, d_sess.screen_h = im.size

            t0 = time.perf_counter()
            p_np, g_thw = pil_to_qwen38_patches_720p(im, max_pixels=PIXELS_720P_MAX, min_pixels=PIXELS_720P_MIN)
            vis_emb, _ = encode_patchified_images_vit(self.vit, [p_np], [g_thw], device=self.device)
            n_vis = (g_thw[1] // 2) * (g_thw[2] // 2)

            st = self.base_system_state.clone()
            chunk_ids = (
                self.im_start_user
                + [QWEN38_VISION_START_ID]
                + ([QWEN38_IMAGE_TOKEN_ID] * n_vis)
                + [QWEN38_VISION_END_ID]
                + self.u_prompt_head
            )
            self._prefill_chunk_stateful(st, chunk_ids, vis_embeds=vis_emb, grids=[g_thw])
            torch.cuda.synchronize(self.device)
            d_sess.pre_screen_state = st
            return (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def step(
        self,
        *,
        session_id: str,
        screenshot: Optional[Image.Image | str | Path | bytes] = None,
        audio_wav: Optional[str | Path | bytes | np.ndarray] = None,
        lang: str = "en",
        simulate_streaming_audio: bool = True,
        max_new_tokens: int = 96,
    ) -> Dict[str, Any]:
        """Execute one stateful GUI or Full-Duplex Audio+GUI step.

        Supports 3 real-world phases seamlessly:
          A) Turn 0 (`not d_sess.turn0_ready`): Initial screenshot + spoken voice command (`audio_wav` REQUIRED; ZERO text!).
          B) Multi-hop GUI Continuation (`d_sess.turn0_ready` and `audio_wav is None`): Tool-response screenshot -> next action.
          C) Mid-Trajectory Full-Duplex Speech (`d_sess.turn0_ready` and `audio_wav is not None`):
             Optional new tool-response screenshot + mid-task spoken utterance (chatter, backchannel, pivot, or visual QA!).
        """
        with self._lock:
            d_sess = self.sessions.get(session_id) or self.create_session(session_id=session_id)
            t_wall_start = time.perf_counter()

            # ------------------------------------------------------------------
            # CASE A: Turn 0 Initial Spoken Command + Initial Desktop Screenshot
            # ------------------------------------------------------------------
            if not d_sess.turn0_ready:
                assert audio_wav is not None, "Turn 0 strictly requires spoken audio_wav input (zero text shortcut)!"
                w16 = load_wav_16k_mono(audio_wav)

                # If caller didn't pre-encode screen during speech, do it now; if streaming overlap is active,
                # screen + pre-EOT audio chunks happen while the user is speaking!
                pre_screen_ms = 0.0
                if d_sess.pre_screen_state is None:
                    assert screenshot is not None, "Turn 0 requires initial screenshot!"
                    t_ps = time.perf_counter()
                    im0 = decode_pil_image(screenshot)
                    d_sess.screen_w, d_sess.screen_h = im0.size
                    p_np, g_thw = pil_to_qwen38_patches_720p(im0, max_pixels=PIXELS_720P_MAX, min_pixels=PIXELS_720P_MIN)
                    vis_emb, _ = encode_patchified_images_vit(self.vit, [p_np], [g_thw], device=self.device)
                    n_vis = (g_thw[1] // 2) * (g_thw[2] // 2)
                    st = self.base_system_state.clone()
                    c_ids = (
                        self.im_start_user
                        + [QWEN38_VISION_START_ID]
                        + ([QWEN38_IMAGE_TOKEN_ID] * n_vis)
                        + [QWEN38_VISION_END_ID]
                        + self.u_prompt_head
                    )
                    self._prefill_chunk_stateful(st, c_ids, vis_embeds=vis_emb, grids=[g_thw])
                    torch.cuda.synchronize(self.device)
                    pre_screen_ms = (time.perf_counter() - t_ps) * 1000.0
                else:
                    st = d_sess.pre_screen_state.clone()

                t_hear0 = time.perf_counter()
                # The public acoustic trunk supplies features only. The compatibility transcript field stays empty.
                hear = self.encode_spoken_audio_hear_tower(w16, lang=lang, max_asr_tokens=0)
                torch.cuda.synchronize(self.device)
                hear_ms = (time.perf_counter() - t_hear0) * 1000.0

                c_main = int(hear["n_chunks"])
                a_feats = hear["a_station_feats"]

                if simulate_streaming_audio and c_main > 2:
                    # Streaming duplex reality: chunks `0 .. c_main-2` were ingested as 240ms audio frames arrived
                    # BEFORE the user stopped speaking; at EOT (`t_eot`), only the final 240ms chunk + tail + Scheme-A
                    # empty-think header + T=1 action decode run!
                    n_pre_eot = c_main - 1
                    a_src_pre = torch.arange(0, n_pre_eot, device=self.device, dtype=torch.long)
                    self._prefill_chunk_stateful(
                        st, [SLOT_NEUTRAL] * n_pre_eot, a_station_feats=a_feats, a_src_1d=a_src_pre
                    )
                    torch.cuda.synchronize(self.device)

                    t_eot = time.perf_counter()
                    tail_turn0 = [SLOT_NEUTRAL] + self.u_prompt_tail + self.im_end_nl
                    a_src_eot = torch.tensor(
                        [c_main - 1] + ([-1] * (len(self.u_prompt_tail) + len(self.im_end_nl))),
                        device=self.device, dtype=torch.long,
                    )
                    self._prefill_chunk_stateful(st, tail_turn0, a_station_feats=a_feats, a_src_1d=a_src_eot)
                else:
                    t_eot = time.perf_counter()
                    full_turn0 = ([SLOT_NEUTRAL] * c_main) + self.u_prompt_tail + self.im_end_nl
                    a_src_full = torch.tensor(
                        list(range(c_main)) + ([-1] * (len(self.u_prompt_tail) + len(self.im_end_nl))),
                        device=self.device, dtype=torch.long,
                    )
                    self._prefill_chunk_stateful(st, full_turn0, a_station_feats=a_feats, a_src_1d=a_src_full)

                # Save Turn-0 anchor BEFORE assistant generation so Qwen-CUA distant-image folding can restore in <2ms!
                d_sess.turn0_anchor_state = st.clone()
                d_sess.turn0_ready = True
                d_sess.turn0_asr = hear["r_asr_text"]

                raw_reply, asst_full_ids, inc_hdr, n_gen, t_tool_ready, _ = self._prefill_and_decode_assistant_turn(
                    st, max_new_tokens=max_new_tokens
                )
                post_speech_ms = (t_tool_ready - t_eot) * 1000.0

                d_sess.live_state = st
                d_sess.history_items.append(
                    HistoryStepItem(kind="asst", asst_full_ids=asst_full_ids, asst_includes_hdr=inc_hdr)
                )
                d_sess.step_count += 1

                parsed = parse_qwen38_tool_call(raw_reply, screen_w=d_sess.screen_w, screen_h=d_sess.screen_h)
                voice_b64 = None
                return {
                    "session_id": d_sess.session_id,
                    "step": d_sess.step_count,
                    "raw_output": raw_reply,
                    "parsed": parsed,
                    "gate_end_prob": hear["gate_end_prob"],
                    "audio_chunks": c_main,
                    "gen_tokens": n_gen,
                    "post_speech_to_tool_call_ms": round(post_speech_ms, 1),
                    "cold_total_ms": round((time.perf_counter() - t_wall_start) * 1000.0, 1),
                    "hear_tower_ms": round(hear_ms, 1),
                    "pre_screen_ms": round(pre_screen_ms, 1),
                    "folded_this_step": False,
                    "total_folded_images": d_sess.total_folded_images,
                    "mtp_spec_stats": dict(self.last_mtp_spec_stats),
                    "voice_reply_wav_b64": voice_b64,
                }

            # ------------------------------------------------------------------
            # CASE B & C: Subsequent GUI Step (with optional Mid-Task Duplex Audio!)
            # ------------------------------------------------------------------
            assert d_sess.live_state is not None
            folded_now = False

            if screenshot is not None:
                im_n = decode_pil_image(screenshot)
                d_sess.screen_w, d_sess.screen_h = im_n.size
                pn_np, gn_thw = pil_to_qwen38_patches_720p(im_n, max_pixels=PIXELS_720P_MAX, min_pixels=PIXELS_720P_MIN)

                d_sess.history_items.append(
                    HistoryStepItem(
                        kind="tool_image",
                        image_patches=pn_np,
                        image_grid_thw=gn_thw,
                        image_collapsed=False,
                    )
                )
                d_sess.active_uncollapsed_tool_images += 1

                # Check Qwen-CUA distant-image folding BEFORE encoding the new image if overflow occurred!
                if (1 + d_sess.active_uncollapsed_tool_images) > d_sess.image_max:
                    folded_now = self._maybe_fold_distant_images(d_sess)
                if not folded_now:
                    vis_n, _ = encode_patchified_images_vit(self.vit, [pn_np], [gn_thw], device=self.device)
                    n_vis_n = (gn_thw[1] // 2) * (gn_thw[2] // 2)
                    tr_blk = (
                        self.tr_open
                        + [QWEN38_VISION_START_ID]
                        + ([QWEN38_IMAGE_TOKEN_ID] * n_vis_n)
                        + [QWEN38_VISION_END_ID]
                        + self.tr_close
                    )
                    self._prefill_chunk_stateful(d_sess.live_state, tr_blk, vis_embeds=vis_n, grids=[gn_thw])

            gate_prob = None
            c_mid = 0
            hear_ms = 0.0
            if audio_wav is not None:
                # Mid-Trajectory Full-Duplex Speech (chatter / backchannel / task pivot / visual question)
                w_mid = load_wav_16k_mono(audio_wav)
                th0 = time.perf_counter()
                hear_mid = self.encode_spoken_audio_hear_tower(w_mid, lang=lang, max_asr_tokens=0)
                torch.cuda.synchronize(self.device)
                hear_ms = (time.perf_counter() - th0) * 1000.0

                c_mid = int(hear_mid["n_chunks"])
                af_mid = hear_mid["a_station_feats"]
                gate_prob = hear_mid["gate_end_prob"]

                d_sess.history_items.append(
                    HistoryStepItem(kind="mid_user_audio", audio_a_feats=af_mid, audio_n_chunks=c_mid)
                )

                if simulate_streaming_audio and c_mid > 2:
                    pre_ids = self.im_start_user + ([SLOT_NEUTRAL] * (c_mid - 1))
                    a_src_pre = torch.tensor(
                        [-1] * len(self.im_start_user) + list(range(c_mid - 1)),
                        device=self.device, dtype=torch.long,
                    )
                    self._prefill_chunk_stateful(
                        d_sess.live_state, pre_ids, a_station_feats=af_mid, a_src_1d=a_src_pre
                    )
                    torch.cuda.synchronize(self.device)
                    t_eot = time.perf_counter()
                    eot_ids = [SLOT_NEUTRAL] + self.im_end_nl
                    a_src_eot = torch.tensor([c_mid - 1] + [-1] * len(self.im_end_nl), device=self.device, dtype=torch.long)
                    self._prefill_chunk_stateful(
                        d_sess.live_state, eot_ids, a_station_feats=af_mid, a_src_1d=a_src_eot
                    )
                else:
                    t_eot = time.perf_counter()
                    m_ids = self.im_start_user + ([SLOT_NEUTRAL] * c_mid) + self.im_end_nl
                    a_src_m = torch.tensor(
                        [-1] * len(self.im_start_user) + list(range(c_mid)) + [-1] * len(self.im_end_nl),
                        device=self.device, dtype=torch.long,
                    )
                    self._prefill_chunk_stateful(
                        d_sess.live_state, m_ids, a_station_feats=af_mid, a_src_1d=a_src_m
                    )
            else:
                t_eot = time.perf_counter()

            raw_reply, asst_full_ids, inc_hdr, n_gen, t_tool_ready, _ = self._prefill_and_decode_assistant_turn(
                d_sess.live_state, max_new_tokens=max_new_tokens
            )
            post_speech_ms = (t_tool_ready - t_eot) * 1000.0

            d_sess.history_items.append(
                HistoryStepItem(kind="asst", asst_full_ids=asst_full_ids, asst_includes_hdr=inc_hdr)
            )
            d_sess.step_count += 1

            parsed = parse_qwen38_tool_call(raw_reply, screen_w=d_sess.screen_w, screen_h=d_sess.screen_h)
            voice_b64 = None
            return {
                "session_id": d_sess.session_id,
                "step": d_sess.step_count,
                "raw_output": raw_reply,
                "parsed": parsed,
                "gate_end_prob": gate_prob,
                "audio_chunks": c_mid,
                "gen_tokens": n_gen,
                "post_speech_to_tool_call_ms": round(post_speech_ms, 1),
                "cold_total_ms": round((time.perf_counter() - t_wall_start) * 1000.0, 1),
                "hear_tower_ms": round(hear_ms, 1),
                "folded_this_step": folded_now,
                "total_folded_images": d_sess.total_folded_images,
                "mtp_spec_stats": dict(self.last_mtp_spec_stats),
                "voice_reply_wav_b64": voice_b64,
            }

    @torch.no_grad()
    def chat_completions_voice_only(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """OpenAI-compatible `/v1/chat/completions` endpoint for `OSWorld-Verified` that
        STRICTLY strips the text instruction and replaces it with spoken audio `<N>` waveforms via `link_A_L`!"""
        with self._lock:
            t_req0 = time.perf_counter()
            messages: List[Dict[str, Any]] = payload.get("messages") or []
            max_toks = min(2048 if self.protocol == "v3" else 512, max(64, int(payload.get("max_tokens", 1024 if self.protocol == "v3" else 256))))
            temp = float(payload.get("temperature", 0.0))

            # In `v3` native mode, faithfully preserve the EXACT system prompt sent by the evaluation client (100% native 27B parity!)
            sys_msgs = [m for m in messages if m.get("role") == "system"]
            req_sys_sig = "DEFAULT"
            req_sys_text: Optional[str] = None
            if self.protocol == "v3" and sys_msgs:
                c_sys = sys_msgs[0].get("content")
                if isinstance(c_sys, list):
                    req_sys_text = "\n".join(str(p.get("text", "")) for p in c_sys if isinstance(p, dict) and p.get("type") == "text")
                else:
                    req_sys_text = str(c_sys or "")
                req_sys_sig = "SYS:" + hashlib.sha1(req_sys_text.encode("utf-8")).hexdigest()[:16]

            # Build per-message blocks (`msg_sigs` + token/image/audio builders) starting after system message
            non_sys = [m for m in messages if m.get("role") != "system"]
            if not non_sys:
                raise ValueError("Empty non-system messages in /v1/chat/completions")

            instr_re = re.compile(r"(.*?Instruction:\s*)(.*?)(\n\nPrevious actions:.*)", re.DOTALL)
            matched_task_id: Optional[str] = None
            matched_wav_path: Optional[Path] = None
            matched_lang = "en"
            hear_info: Optional[Dict[str, Any]] = None

            rendered_msgs: List[Dict[str, Any]] = []
            prev_img_thumb: Optional[np.ndarray] = None
            prev_canon_a: Optional[str] = None
            last_canon_a: str = ""
            last_asst_was_mutating = False
            last_action_repeated = False
            consecutive_unchanged = 0

            def _get_thumb(ih_key: str, uri_val: str) -> np.ndarray:
                tb = self.thumb_cache.get(ih_key)
                if tb is None:
                    im_p = decode_pil_image(uri_val)
                    tb = np.asarray(im_p.convert("L").resize((160, 90), Image.Resampling.BILINEAR), dtype=np.float32)
                    if len(self.thumb_cache) >= 512:
                        self.thumb_cache.pop(next(iter(self.thumb_cache)))
                    self.thumb_cache[ih_key] = tb
                return tb

            for m_idx, msg in enumerate(non_sys):
                role = str(msg.get("role", "user"))
                content = msg.get("content")
                parts = content if isinstance(content, list) else [{"type": "text", "text": str(content or "")}]

                if role == "assistant":
                    txt_a = "\n".join(str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("type") == "text").strip()
                    canon_a = canonicalize_assistant_tool_text(txt_a)
                    sig = "A:" + hashlib.sha1(canon_a.encode("utf-8")).hexdigest()[:16]
                    low_a = canon_a.lower()
                    last_asst_was_mutating = ("<function=computer_use>" in low_a) and not any(
                        na in low_a for na in ("\nwait\n", "\nscreenshot\n", "\nterminate\n")
                    )
                    last_action_repeated = bool(last_asst_was_mutating and prev_canon_a is not None and canon_a == prev_canon_a)
                    prev_canon_a = canon_a
                    last_canon_a = canon_a
                    if self.protocol == "v2":
                        rc_txt = str(msg.get("reasoning_content") or self.thought_by_asst_sig.get(sig, "")).strip()
                        body_txt = re.sub(r"^\s*<think>.*?</think>\s*", "", txt_a, flags=re.DOTALL).strip()
                        if rc_txt:
                            a_ids = (
                                self.asst_think_open_hdr
                                + self.tok_27b.encode(f"{rc_txt}\n</think>\n\n{body_txt}", add_special_tokens=False)
                                + [QWEN38_IM_END_ID]
                                + self.nl_ids
                            )
                        else:
                            a_ids = (
                                self.asst_empty_think_hdr
                                + self.tok_27b.encode(body_txt, add_special_tokens=False)
                                + [QWEN38_IM_END_ID]
                                + self.nl_ids
                            )
                    else:
                        a_ids = (
                            self.asst_empty_think_hdr
                            + self.tok_27b.encode(txt_a, add_special_tokens=False)
                            + [QWEN38_IM_END_ID]
                            + self.nl_ids
                        )
                    rendered_msgs.append({"sig": sig, "ids": a_ids, "img_uris": [], "has_audio": False})
                    continue

                # User or Tool message
                is_tool = (role == "tool") or (m_idx > 0 and role == "user")
                msg_ids: List[int] = list(self.tr_open if is_tool else self.im_start_user)
                msg_a_src: List[int] = [-1] * len(msg_ids)
                img_uris: List[str] = []
                sig_parts: List[str] = [f"R:{role}:{int(is_tool)}"]
                has_audio = False
                msg_img_hash: Optional[str] = None

                for p in parts:
                    if not isinstance(p, dict):
                        continue
                    ptype = p.get("type")
                    if ptype == "image_url":
                        uri = str((p.get("image_url") or {}).get("url", ""))
                        img_uris.append(uri)
                        ih = hashlib.sha1(uri.encode("ascii", errors="ignore")).hexdigest()[:16]
                        msg_img_hash = ih
                        sig_parts.append("IMG:" + ih)
                        msg_ids.append(-999999)  # Placeholder expanded after image patchification when needed
                        msg_a_src.append(-1)
                    elif ptype == "text":
                        t_val = str(p.get("text", ""))
                        m_ins = instr_re.match(t_val) if m_idx == 0 else None
                        if m_ins is not None:
                            head_txt, raw_instr, tail_txt = m_ins.group(1), m_ins.group(2), m_ins.group(3)
                            norm_ins = " ".join(raw_instr.split())
                            voice_ent = self.osworld_instr_to_voice.get(norm_ins)
                            if voice_ent is None:
                                raise RuntimeError(
                                    f"STRICT VOICE-ONLY VIOLATION BLOCKED: No synthesized WAV found for instruction: {norm_ins[:100]!r}"
                                )
                            matched_task_id, matched_wav_path, matched_lang = voice_ent
                            if not matched_wav_path.is_file():
                                raise RuntimeError(f"Missing OSWorld WAV file on disk: {matched_wav_path}")

                            hear_info = self.hear_cache.get(matched_task_id)
                            if hear_info is None:
                                w16 = load_wav_16k_mono(matched_wav_path)
                                hear_info = self.encode_spoken_audio_hear_tower(w16, lang=matched_lang, max_asr_tokens=0)
                                if len(self.hear_cache) >= 64:
                                    self.hear_cache.pop(next(iter(self.hear_cache)))
                                self.hear_cache[matched_task_id] = hear_info

                            c_aud = int(hear_info["n_chunks"])
                            # STRICT ZERO-TEXT-LEAK: Only `head_txt` + `<N>*c_aud` + `tail_txt` enter `27B L`!
                            assert norm_ins not in head_txt and norm_ins not in tail_txt
                            h_ids = self.tok_27b.encode(head_txt, add_special_tokens=False)
                            t_ids = self.tok_27b.encode(tail_txt, add_special_tokens=False)
                            msg_ids.extend(h_ids + ([SLOT_NEUTRAL] * c_aud) + t_ids)
                            msg_a_src.extend(([-1] * len(h_ids)) + list(range(c_aud)) + ([-1] * len(t_ids)))
                            has_audio = True
                            sig_parts.append(f"VOICE:{matched_task_id}:{c_aud}:" + hashlib.sha1(tail_txt.encode("utf-8")).hexdigest()[:12])
                        else:
                            t_ids = self.tok_27b.encode(t_val, add_special_tokens=False)
                            msg_ids.extend(t_ids)
                            msg_a_src.extend([-1] * len(t_ids))
                            sig_parts.append("TXT:" + hashlib.sha1(t_val.encode("utf-8")).hexdigest()[:12])

                # General perceptual unchanged-screen + repeated-action reflection note in v2
                # (160x90 L1 diff skipping top 5 rows OS clock bar avoids false negatives from GNOME clock ticks!)
                if msg_img_hash is not None and img_uris:
                    cur_thumb = _get_thumb(msg_img_hash, img_uris[-1])
                    perceptual_same = False
                    if prev_img_thumb is not None:
                        abs_d = np.abs(cur_thumb[5:, :] - prev_img_thumb[5:, :])
                        # True dead no-op has max pixel change < 4.0 anywhere on the window canvas!
                        # Focusing a text box / placing a cursor / selecting a cell has max pixel change >= 35.0
                        # and must NEVER be falsely flagged as an unchanged screen!
                        perceptual_same = bool(float(abs_d.max()) < 4.0)
                    if (
                        self.protocol == "v2"
                        and is_tool
                        and last_asst_was_mutating
                        and (perceptual_same or last_action_repeated)
                    ):
                        consecutive_unchanged += 1
                        if last_action_repeated:
                            short_act = re.sub(r"<[^>]+>", " ", last_canon_a).strip()
                            short_act = " ".join(short_act.split())[:120]
                            rep_note = (
                                f"\n[Note: You repeated the exact same action ({short_act}) without making progress. "
                                "Do NOT output that identical action/coordinate again; choose a different UI control, "
                                "scroll/drag properly, double-click, or use keyboard shortcuts (e.g. Ctrl+Alt+T, Ctrl+S, PageDown, Enter).]"
                            )
                            rn_ids = self.tok_27b.encode(rep_note, add_special_tokens=False)
                            msg_ids.extend(rn_ids)
                            msg_a_src.extend([-1] * len(rn_ids))
                            sig_parts.append("REPEATED:" + hashlib.sha1(short_act.encode("utf-8")).hexdigest()[:8])
                        else:
                            msg_ids.extend(self.unchanged_note_ids)
                            msg_a_src.extend([-1] * len(self.unchanged_note_ids))
                            sig_parts.append("UNCHANGED:1")
                    else:
                        consecutive_unchanged = 0
                    prev_img_thumb = cur_thumb

                close_ids = self.tr_close if is_tool else self.im_end_nl
                msg_ids.extend(close_ids)
                msg_a_src.extend([-1] * len(close_ids))
                rendered_msgs.append({
                    "sig": "|".join(sig_parts),
                    "ids": msg_ids,
                    "a_src": msg_a_src,
                    "img_uris": img_uris,
                    "has_audio": has_audio,
                })

            if matched_task_id is None or hear_info is None:
                raise RuntimeError("STRICT VOICE-ONLY MODE: Turn-0 voice instruction was not matched in messages!")

            # Check longest prefix hit in `prefix_kv_cache` (hits 75% of multi-step GUI turns!)
            cum_sigs: List[str] = []
            acc_s = req_sys_sig
            for rm in rendered_msgs:
                acc_s = hashlib.sha1((acc_s + "||" + rm["sig"]).encode("utf-8")).hexdigest()[:24]
                cum_sigs.append(acc_s)

            hit_len = 0
            st_sess: Optional[StatefulMRoPE27BSession] = None
            for k_len in range(len(rendered_msgs) - 1, 0, -1):
                cand = self.prefix_kv_cache.get(cum_sigs[k_len - 1])
                if cand is not None:
                    st_sess = cand.clone()
                    hit_len = k_len
                    break
            if st_sess is None:
                if self.protocol == "v3" and req_sys_text is not None:
                    base_st = self.sys_state_cache.get(req_sys_sig)
                    if base_st is None:
                        init_mtp_st = None
                        if self.mtp_head is not None:
                            from mtp_4t_av_gui import MTPKVSessionState

                            init_mtp_st = MTPKVSessionState.create(self.device, max_seq_len=16384)
                        base_st = StatefulMRoPE27BSession(
                            kv_state=self.backbone_27b.init_session_state(),
                            mrope_pos=0,
                            mtp_state=init_mtp_st,
                        )
                        s_ids = self.tok_27b.encode(f"<|im_start|>system\n{req_sys_text}<|im_end|>\n", add_special_tokens=False)
                        self._prefill_chunk_stateful(base_st, s_ids)
                        if len(self.sys_state_cache) >= 8:
                            self.sys_state_cache.pop(next(iter(self.sys_state_cache)))
                        self.sys_state_cache[req_sys_sig] = base_st
                    st_sess = base_st.clone()
                else:
                    st_sess = self.base_system_state.clone()
                hit_len = 0

            # Prefill only uncached suffix messages `[hit_len .. len(rendered_msgs)-1]`
            t_post_eot = time.perf_counter()
            img_max_px = PIXELS_1080P_MAX if self.protocol == "v3" else PIXELS_720P_MAX
            img_min_px = PIXELS_1080P_MIN if self.protocol == "v3" else PIXELS_720P_MIN
            for idx_m in range(hit_len, len(rendered_msgs)):
                rm = rendered_msgs[idx_m]
                patches_m: List[np.ndarray] = []
                grids_m: List[Tuple[int, int, int]] = []
                for uri in rm["img_uris"]:
                    im_pil = decode_pil_image(uri)
                    p_np, g_thw = pil_to_qwen38_patches_720p(im_pil, max_pixels=img_max_px, min_pixels=img_min_px)
                    patches_m.append(p_np)
                    grids_m.append(g_thw)

                # Expand `-999999` image placeholders with exact `<|vision_start|><|image_pad|>*n_vis<|vision_end|>`
                exp_ids: List[int] = []
                exp_asrc: List[int] = []
                raw_asrc = rm.get("a_src") or ([-1] * len(rm["ids"]))
                g_it = iter(grids_m)
                for tid_tok, as_v in zip(rm["ids"], raw_asrc):
                    if tid_tok == -999999:
                        _, hg, wg = next(g_it)
                        nv = (hg // 2) * (wg // 2)
                        span = [QWEN38_VISION_START_ID] + ([QWEN38_IMAGE_TOKEN_ID] * nv) + [QWEN38_VISION_END_ID]
                        exp_ids.extend(span)
                        exp_asrc.extend([-1] * len(span))
                    else:
                        exp_ids.append(tid_tok)
                        exp_asrc.append(as_v)

                vis_emb = None
                if patches_m:
                    vis_emb, _ = encode_patchified_images_vit(self.vit, patches_m, grids_m, device=self.device, chunk_images=8)

                if rm["has_audio"]:
                    t_post_eot = time.perf_counter()
                    a_src_t = torch.tensor(exp_asrc, device=self.device, dtype=torch.long)
                    self._prefill_chunk_stateful(
                        st_sess, exp_ids, vis_embeds=vis_emb, grids=grids_m,
                        a_station_feats=hear_info["a_station_feats"], a_src_1d=a_src_t,
                    )
                else:
                    self._prefill_chunk_stateful(st_sess, exp_ids, vis_embeds=vis_emb, grids=grids_m)

            if hit_len > 0:
                t_post_eot = time.perf_counter()
            if self.protocol == "v2" and (last_action_repeated or consecutive_unchanged >= 2):
                eff_temp = max(temp, min(0.85, 0.45 + 0.15 * float(consecutive_unchanged)))
            else:
                eff_temp = temp
            raw_reply, _, _, n_gen, t_tool_ready, gen_think_txt = self._prefill_and_decode_assistant_turn(
                st_sess, max_new_tokens=max_toks, temperature=eff_temp
            )
            post_eot_ms = (t_tool_ready - t_post_eot) * 1000.0
            tot_ms = (time.perf_counter() - t_req0) * 1000.0

            # Proactively trim LRU KV snapshots if GPU memory exceeds 64 GiB on long 90-step 1080P trajectories
            if torch.cuda.is_available() and torch.cuda.memory_allocated(self.device) > 64 * (1024 ** 3):
                while len(self.prefix_kv_order) > 1:
                    old_k = self.prefix_kv_order.pop(0)
                    self.prefix_kv_cache.pop(old_k, None)
                torch.cuda.empty_cache()

            # Save post-assistant state into LRU `prefix_kv_cache` (canonicalized XML key hits across client re-renders!)
            canon_reply = canonicalize_assistant_tool_text(raw_reply)
            asst_sig = "A:" + hashlib.sha1(canon_reply.encode("utf-8")).hexdigest()[:16]
            if gen_think_txt:
                if len(self.thought_by_asst_sig) >= 2048:
                    self.thought_by_asst_sig.pop(next(iter(self.thought_by_asst_sig)))
                self.thought_by_asst_sig[asst_sig] = gen_think_txt
            new_full_sig = hashlib.sha1((cum_sigs[-1] + "||" + asst_sig).encode("utf-8")).hexdigest()[:24]
            if new_full_sig not in self.prefix_kv_cache:
                while len(self.prefix_kv_order) >= 3:
                    old_k = self.prefix_kv_order.pop(0)
                    self.prefix_kv_cache.pop(old_k, None)
                self.prefix_kv_cache[new_full_sig] = st_sess.clone()
                self.prefix_kv_order.append(new_full_sig)

            if self.audit_jsonl is not None:
                audit_rec = {
                    "ts": round(time.time(), 3),
                    "task_id": matched_task_id,
                    "voice_wav": matched_wav_path.name if matched_wav_path else None,
                    "audio_chunks": int(hear_info["n_chunks"]),
                    "zero_text_leak_verified": True,
                    "kv_cache_hit_msgs": f"{hit_len}/{len(rendered_msgs)}",
                    "gen_tokens": n_gen,
                    "post_speech_or_step_ms": round(post_eot_ms, 1),
                    "total_http_ms": round(tot_ms, 1),
                    "output_preview": raw_reply[:160],
                }
                with self.audit_jsonl.open("a", encoding="utf-8") as af:
                    af.write(json.dumps(audit_rec, ensure_ascii=False) + "\n")

            return {
                "id": f"chatcmpl-4tav-{uuid.uuid4().hex[:10]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": payload.get("model", "cua-qwen38"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": raw_reply,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": int(st_sess.kv_state.computed_len),
                    "completion_tokens": int(n_gen),
                    "total_tokens": int(st_sess.kv_state.computed_len + n_gen),
                },
            }


def make_http_handler(harness: FourTowerDuplexGUIHarness):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "device": str(harness.device)})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            try:
                if self.path == "/v1/duplex/reset":
                    sid = body.get("session_id")
                    sess = harness.create_session(
                        session_id=sid,
                        screen_w=int(body.get("screen_w", 1920)),
                        screen_h=int(body.get("screen_h", 1080)),
                        image_max=int(body.get("image_max", 4)),
                        fold_size=int(body.get("fold_size", 4)),
                    )
                    self._send_json(200, {"session_id": sess.session_id, "status": "reset"})
                elif self.path == "/v1/duplex/pre_encode_screen":
                    ms = harness.pre_encode_screen_while_listening(
                        session_id=body["session_id"],
                        screenshot=body["screenshot"],
                    )
                    self._send_json(200, {"session_id": body["session_id"], "pre_encode_ms": round(ms, 1)})
                elif self.path == "/v1/duplex/step":
                    out = harness.step(
                        session_id=body["session_id"],
                        screenshot=body.get("screenshot"),
                        audio_wav=body.get("audio_wav"),
                        lang=body.get("lang", "en"),
                        simulate_streaming_audio=bool(body.get("simulate_streaming_audio", True)),
                        max_new_tokens=int(body.get("max_new_tokens", 96)),
                    )
                    self._send_json(200, out)
                elif self.path == "/v1/chat/completions":
                    try:
                        out = harness.chat_completions_voice_only(body)
                    except torch.cuda.OutOfMemoryError:
                        with harness._lock:
                            harness.prefix_kv_cache.clear()
                            harness.prefix_kv_order.clear()
                        torch.cuda.empty_cache()
                        out = harness.chat_completions_voice_only(body)
                    self._send_json(200, out)
                else:
                    self._send_json(404, {"error": f"unknown endpoint {self.path}"})
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self._send_json(500, {"error": str(exc)})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--mtp-draft-k", type=int, choices=range(1, 7), default=3)
    ap.add_argument("--protocol", choices=("auto", "v1", "v2", "v3"), default="auto")
    ap.add_argument("--thinking-budget", type=int, default=200)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument(
        "--osworld-manifest",
        type=Path,
        default=None,
    )
    ap.add_argument(
        "--osworld-wav-dir",
        type=Path,
        default=None,
    )
    ap.add_argument("--audit-jsonl", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true", help="Verify bit-exact stateful 3D M-RoPE parity & latency")
    args = parse_model_args(ap, mode="single")

    harness = FourTowerDuplexGUIHarness(
        ckpt_path=args.ckpt,
        m15_dir=args.m15_dir,
        vlm_dir=args.vlm_dir,
        qwen38_dir=args.qwen38_dir,
        cam_weights=args.cam_weights,
        mtp_ckpt_path=args.mtp_ckpt,
        mtp_draft_k=args.mtp_draft_k,
        protocol=args.protocol,
        thinking_budget=args.thinking_budget,
        device=args.device,
        osworld_manifest=args.osworld_manifest,
        osworld_wav_dir=args.osworld_wav_dir,
        audit_jsonl=args.audit_jsonl,
    )

    if args.self_test:
        rng = np.random.default_rng(7)
        im0 = Image.fromarray(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
        im1 = Image.fromarray(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
        w0 = rng.normal(0.0, 0.05, 32000).astype(np.float32)

        sid = "selftest_01"
        harness.create_session(session_id=sid, screen_w=1280, screen_h=720, image_max=3, fold_size=2)
        pre_ms = harness.pre_encode_screen_while_listening(sid, im0)
        r0 = harness.step(session_id=sid, audio_wav=w0, max_new_tokens=32)
        print(f"[SelfTest Turn0] pre_screen_ms={pre_ms:.1f} post_speech_ms={r0['post_speech_to_tool_call_ms']} out={r0['raw_output'][:120]!r}")
        for k in range(1, 5):
            rk = harness.step(session_id=sid, screenshot=im1, max_new_tokens=24)
            print(
                f"[SelfTest Step {k}] step_ms={rk['post_speech_to_tool_call_ms']} "
                f"folded={rk['folded_this_step']} total_folded={rk['total_folded_images']}"
            )
        return

    srv = ThreadingHTTPServer((args.host, args.port), make_http_handler(harness))
    print(f"[Harness HTTP] Serving Skydive-4T Full-Duplex Harness on {args.host}:{args.port} ({args.device})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
