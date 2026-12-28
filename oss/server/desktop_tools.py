"""GUI action decoding, XML normalization and desktop coordinates."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from PIL import Image
from qwen_cua_prompts import (
    QWEN_COMPUTER_USE_TOOL,
)
from scipy.signal import resample_poly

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
        + json.dumps(QWEN_COMPUTER_USE_TOOL, ensure_ascii=False)
        if with_reply
        else json.dumps(QWEN_COMPUTER_USE_TOOL, ensure_ascii=False)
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
        '- Before <tool_call>, output your concise reasoning inside <think></think> followed by one short imperative action sentence (with NO "Action:" prefix), and output NO text after </tool_call>\n'
        "</IMPORTANT>\n\n" + rules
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


def compute_ultrawide_16x9_letterbox(w_orig: int, h_orig: int) -> Tuple[int, int, int]:
    """For ultrawide desktops (`aspect > 1.85`, e.g. 21:9 `2560x1080`, `1920x810`, `1600x676`, `1280x540`),
    compute symmetric top/bottom letterbox padding `(h_canvas, pad_top, pad_bot)` onto a canonical `16:9` canvas
    so ViT 3D M-RoPE sees an exact `16:9` desktop aspect ratio matching GUI training distribution."""
    w = int(w_orig)
    h = int(h_orig)
    if w > 0 and h > 0 and (float(w) / float(h)) > 1.85:
        h_canvas = max(h, int(round(float(w) * 9.0 / 16.0)))
        pad_tot = max(0, h_canvas - h)
        pad_top = pad_tot // 2
        pad_bot = pad_tot - pad_top
        return h_canvas, pad_top, pad_bot
    return max(1, h), 0, 0


def unletterbox_ultrawide_norm1000_y(ny_canvas: float, w_orig: int, h_orig: int) -> float:
    """Inverse-map a `[0..1000]` Y coordinate predicted on the `16:9` letterboxed canvas back to the physical
    ultrawide desktop `[0..1000]` space."""
    h_canvas, pad_top, pad_bot = compute_ultrawide_16x9_letterbox(w_orig, h_orig)
    if (pad_top == 0 and pad_bot == 0) or h_orig <= 0 or h_canvas <= 0:
        return max(0.0, min(1000.0, float(ny_canvas)))
    y_top_1000 = 1000.0 * float(pad_top) / float(h_canvas)
    active_h_1000 = 1000.0 * float(h_orig) / float(h_canvas)
    if active_h_1000 <= 1e-6:
        return max(0.0, min(1000.0, float(ny_canvas)))
    ny_real = (float(ny_canvas) - y_top_1000) * 1000.0 / active_h_1000
    return max(0.0, min(1000.0, ny_real))


def parse_qwen_tool_call(
    raw_reply: str,
    *,
    screen_w: int = 1920,
    screen_h: int = 1080,
    coord_space: str = "norm1000",
) -> Dict[str, Any]:
    """Parse Qwen CUA output (`Action: ...\\n<tool_call>...</tool_call>` or terminal prose) into
    structured action arguments, pixel coordinates, AND OSWorld-ready `pyautogui` commands."""
    think_m = re.match(r"^\s*<think>(.*?)</think>\s*", raw_reply, flags=re.DOTALL)
    think_body = think_m.group(1) if think_m else ""
    clean = re.sub(r"^\s*<think>.*?</think>\s*", "", raw_reply, flags=re.DOTALL).strip()
    tc_match = _TC_BLOCK_RE.search(clean)
    fm_direct = None if tc_match else _FUNC_XML_RE.search(clean)

    if think_body and (
        (not tc_match and not fm_direct)
        or (
            tc_match
            and "<parameter=action>call_user</parameter>" in tc_match.group(1)
            and "<tool_call>" in think_body
        )
    ):
        tc_in_think = _TC_BLOCK_RE.search(think_body)
        if (
            tc_in_think
            and "<function=" in tc_in_think.group(1)
            and "<parameter=action>call_user</parameter>" not in tc_in_think.group(1)
        ):
            tc_match = tc_in_think
            fm_direct = None
    if tc_match:
        prose = clean[: tc_match.start()].strip()
    elif fm_direct:
        prose = clean[: fm_direct.start()].strip()
    else:
        prose = clean

    action_line = prose
    if action_line.lower().startswith("action:"):
        action_line = action_line[len("action:") :].strip()

    if not tc_match and not fm_direct:
        clean_stripped = clean.strip()
        is_bare_done = clean_stripped.upper() in ("DONE", "FAIL", "INFEASIBLE")
        return {
            "has_tool_call": False,
            "action_sentence": action_line,
            "tool_name": None,
            "arguments": {},
            "pixel_coordinate": None,
            "osworld_action": "DONE" if is_bare_done else ("REPLY_DONE" if clean_stripped else "WAIT"),
            "spoken_response": clean_stripped if clean_stripped else None,
        }

    inner = tc_match.group(1).strip() if tc_match else fm_direct.group(0).strip()  # type: ignore[union-attr]
    tool_name = "computer_use"
    args: Dict[str, Any] = {}

    fm = _FUNC_XML_RE.search(inner)
    if fm:
        tool_name = fm.group(1).strip()
        for pm in _PARAM_XML_RE.finditer(fm.group(2)):
            pname = pm.group(1).strip()
            pval_body = re.sub(r"^\r?\n|\r?\n$", "", pm.group(2))
            pval_stripped = pval_body.strip()
            if pname in ("text", "content", "code", "command"):
                args[pname] = pval_body
            else:
                try:
                    args[pname] = json.loads(pval_stripped)
                except Exception:
                    args[pname] = pval_stripped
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
    if act == "click":
        act = "left_click"
        args["action"] = "left_click"
    coord = args.get("coordinate")
    px_coord: Optional[Tuple[int, int]] = None
    h_canvas_lb, pad_top_lb, pad_bot_lb = (
        compute_ultrawide_16x9_letterbox(screen_w, screen_h)
        if coord_space != "pixel"
        else (max(1, screen_h), 0, 0)
    )
    has_lb = pad_top_lb > 0 or pad_bot_lb > 0
    if isinstance(coord, (list, tuple)) and len(coord) >= 2:
        try:
            nx, ny = float(coord[0]), float(coord[1])
            if coord_space == "pixel":
                px = max(0, min(screen_w - 1, int(round(nx))))
                py = max(0, min(screen_h - 1, int(round(ny))))
            else:
                # if the model emitted raw canvas pixel coordinates (>1000), un-letterbox Y by `pad_top_lb` and normalize.
                if (nx > 1000.5 or ny > 1000.5) and screen_w > 0 and screen_h > 0:
                    px = max(0, min(screen_w - 1, int(round(nx))))
                    py = max(0, min(screen_h - 1, int(round(ny - float(pad_top_lb)))))
                    args["coordinate"] = [
                        max(0, min(1000, int(round(px * 1000.0 / float(screen_w))))),
                        max(0, min(1000, int(round(py * 1000.0 / float(screen_h))))),
                    ]
                else:
                    nx_c = max(0.0, min(1000.0, nx))
                    ny_c = (
                        unletterbox_ultrawide_norm1000_y(ny, screen_w, screen_h)
                        if has_lb
                        else max(0.0, min(1000.0, ny))
                    )
                    if has_lb:
                        args["coordinate"] = [int(round(nx_c)), int(round(ny_c))]
                    px = int(round(nx_c * float(screen_w) / 1000.0))
                    py = int(round(ny_c * float(screen_h) / 1000.0))
                    px = max(0, min(screen_w - 1, px))
                    py = max(0, min(screen_h - 1, py))
            px_coord = (px, py)
        except Exception:
            px_coord = None

    if has_lb and isinstance(args.get("path"), list):
        unlb_path = []
        for wp in args["path"]:
            if isinstance(wp, (list, tuple)) and len(wp) >= 2:
                try:
                    wx = max(0.0, min(1000.0, float(wp[0])))
                    wy = unletterbox_ultrawide_norm1000_y(float(wp[1]), screen_w, screen_h)
                    unlb_path.append([round(wx, 1), round(wy, 1)])
                except Exception:
                    pass
        if unlb_path:
            args["path"] = unlb_path

    osw_cmd = "WAIT"
    spoken_resp: Optional[str] = None
    is_reply_tool = False
    should_continue_gui = False

    if tool_name == "reply" or (tool_name == "computer_use" and act.lower() == "reply"):
        tool_name = "reply"
        is_reply_tool = True
        spoken_resp = str(args.get("text", "")).strip() or action_line
        raw_cont = args.get("continue_previous_task", False)
        should_continue_gui = (
            raw_cont
            if isinstance(raw_cont, bool)
            else (str(raw_cont).strip().lower() in ("true", "1", "yes"))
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
        osw_cmd = (
            f"pyautogui.rightClick({px_coord[0]}, {px_coord[1]})"
            if px_coord
            else "pyautogui.rightClick()"
        )
    elif act == "middle_click":
        osw_cmd = (
            f"pyautogui.middleClick({px_coord[0]}, {px_coord[1]})"
            if px_coord
            else "pyautogui.middleClick()"
        )
    elif act == "mouse_move" and px_coord:
        osw_cmd = f"pyautogui.moveTo({px_coord[0]}, {px_coord[1]})"
    elif act == "left_click_drag" and px_coord:
        osw_cmd = f"pyautogui.dragTo({px_coord[0]}, {px_coord[1]}, duration=0.5, button='left')"
    elif act == "left_mouse_down":
        osw_cmd = (
            f"pyautogui.mouseDown({px_coord[0]}, {px_coord[1]}, button='left')"
            if px_coord
            else "pyautogui.mouseDown(button='left')"
        )
    elif act == "left_mouse_up":
        osw_cmd = (
            f"pyautogui.mouseUp({px_coord[0]}, {px_coord[1]}, button='left')"
            if px_coord
            else "pyautogui.mouseUp(button='left')"
        )
    elif act == "type":
        txt = str(args.get("text", ""))
        if all(ord(c) < 128 for c in txt) and "\n" not in txt:
            osw_cmd = f"pyautogui.write({repr(txt)}, interval=0.01)"
        else:
            # Safe Unicode/Chinese/multiline typing via pyperclip + ctrl+v fallback in OSWorld X11
            osw_cmd = f"import pyperclip; pyperclip.copy({repr(txt)}); pyautogui.hotkey('ctrl', 'v')"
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
    elif act == "hold_key":
        keys_raw = args.get("keys", [])
        if isinstance(keys_raw, str):
            keys_raw = [k.strip() for k in keys_raw.split("+") if k.strip()]
        elif not keys_raw and args.get("key"):
            keys_raw = [str(args["key"]).strip()]
        norm_keys = [_normalize_pyautogui_key(str(k)) for k in keys_raw if str(k).strip()]
        sec = max(0.06, min(5.0, float(args.get("time", args.get("duration", 0.6)))))
        if norm_keys:
            downs = "; ".join(f"pyautogui.keyDown({repr(k)})" for k in norm_keys)
            ups = "; ".join(f"pyautogui.keyUp({repr(k)})" for k in reversed(norm_keys))
            osw_cmd = f"import time; {downs}; time.sleep({sec}); {ups}"
    elif act == "key_down":
        keys_raw = args.get("keys", [])
        k0 = _normalize_pyautogui_key(
            str(keys_raw[0] if isinstance(keys_raw, list) and keys_raw else keys_raw)
        )
        osw_cmd = f"pyautogui.keyDown({repr(k0)})"
    elif act == "key_up":
        keys_raw = args.get("keys", [])
        k0 = _normalize_pyautogui_key(
            str(keys_raw[0] if isinstance(keys_raw, list) and keys_raw else keys_raw)
        )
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
class HistoryStepItem:
    """Recorded GUI / Duplex turn step for Qwen-CUA `Qwen3_5HistoryProtocol` distant-image folding."""

    kind: str  # "asst" | "tool_image" | "tool_text" | "mid_user_audio"
    asst_full_ids: Optional[List[int]] = None
    asst_includes_hdr: bool = False
    asst_body_ids: Optional[List[int]] = None
    image_patches: Optional[np.ndarray] = None
    image_grid_thw: Optional[Tuple[int, int, int]] = None
    image_collapsed: bool = False
    text_ids: Optional[List[int]] = None
    audio_a_feats: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None
    audio_n_chunks: int = 0
    r_asr_text: str = ""
