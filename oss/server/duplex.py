"""Tensor-parallel streaming GUI harness for Skydive-Neo-OSS."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _sub in ("engine", "server", "training", "engine/_prim"):
    _base = str(_ROOT / _sub)
    if _base not in sys.path:
        sys.path.insert(0, _base)
import hashlib
import json
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
import hot_harness_policy
from causal_cam import DEFAULT_CAMPPLUS_WEIGHTS, CausalCAMExtractor
from desktop_tools import (
    FULL_V2_SYSTEM_CU_ONLY,
    FULL_V2_SYSTEM_WITH_REPLY,
    UNCHANGED_SCREEN_OBSERVATION_NOTE,
    V2_REPLY_TOOL_SCHEMA,
    V2_USE_RULES_CU_ONLY,
    V2_USE_RULES_WITH_REPLY,
    HistoryStepItem,
    canonicalize_assistant_tool_text,
    compute_ultrawide_16x9_letterbox,
    decode_pil_image,
    load_wav_16k_mono,
    parse_qwen_tool_call,
)
from operations import estimate_au_chunks, set_use_fused_prim_ops, set_use_grouped_mm
from qwen4_model import (
    QWEN4_COUPLED_10_LAYERS,
    AudioStationFeatsList,
    build_and_load_qwen4_bridges_from_ckpt,
    encode_patchified_images_qwen4_vit,
    encode_qwen4_native_asst_body_ids,
    encode_qwen4_native_system_ids,
    load_frozen_qwen4_vit,
)
from qwen_cua_prompts import QWEN_COMPUTER_USE_TOOL, QWEN_USE_SYSTEM_PROMPT
from skydive_paths import (
    QWEN3_OMNI_DIR_DEFAULT,
    QWEN4_MODEL_DIR_DEFAULT,
    STREAMING_AUT_MERGED_DEFAULT,
)
from tp_qwen4_mtp_engine import (
    SLOT_FOLDED_ANCHOR,
    SLOT_LIVE,
    SLOT_PRE_SCREEN,
    SLOT_SYS,
    SLOT_SYS_REPLY,
    SLOT_TURN0_ANCHOR,
    TPShardedQwen4MTPEngine,
)
from visual_inputs import (
    PIXELS_720P_MAX,
    PIXELS_720P_MIN,
    PIXELS_1080P_MAX,
    PIXELS_1080P_MIN,
    QWEN_IM_END_ID,
    QWEN_IMAGE_TOKEN_ID,
    QWEN_VISION_END_ID,
    QWEN_VISION_START_ID,
    SLOT_NEUTRAL,
    pil_to_qwen_patches_720p,
)

_TOOL_SPLIT_RE = re.compile(r"(<tool_call>\r?\n?|</tool_call>)")
import copy
import importlib


def build_computer_use_tool_schema(*, disable_wait: bool = False) -> Dict[str, Any]:
    """Return `QWEN_COMPUTER_USE_TOOL` enriched with optional `path` (multi-point drawing) and `delta`
    (relative 3D camera movement), and optionally with `action=wait` & `time` completely stripped."""
    tool = copy.deepcopy(QWEN_COMPUTER_USE_TOOL)
    fn = tool["function"]
    props = fn["parameters"]["properties"]
    props["path"] = {
        "type": "array",
        "description": (
            "Optional list of [x, y] waypoints [[x1, y1], [x2, y2], ...] in 0-1000 screen coordinates for "
            "`left_click_drag` or `mouse_move` to draw a complete smooth curve, circle, arc, smiley, or freehand "
            "stroke in a single step (presses at path[0], glides smoothly through all waypoints, releases at path[-1])."
        ),
        "items": {"type": "array", "items": {"type": "number"}},
    }
    props["delta"] = {
        "type": "array",
        "description": (
            "Optional relative mouse displacement [dx, dy] (-1000..1000 scale; dx>0 turns right, dx<0 turns left, "
            "dy<0 looks up, dy>0 looks down) for `mouse_move` or `left_click_drag` to rotate/aim the camera in 3D games "
            "or pointer-locked views."
        ),
        "items": {"type": "number"},
    }
    if not disable_wait:
        act_prop = props.get("action")
        if isinstance(act_prop, dict) and "description" in act_prop:
            act_prop["description"] = str(act_prop["description"]).replace(
                "* `wait`: Wait specified seconds for the change to happen.",
                "* `wait`: Pause briefly (capped at most 0.5 seconds / 500ms per step) for a UI transition to update.",
            )
        time_prop = props.get("time")
        if isinstance(time_prop, dict):
            time_prop["description"] = (
                "The duration in seconds: for `action=hold_key` to continuously hold keys (e.g. 0.3-2.5s), "
                "or for `action=wait` (capped at 0.5s / 500ms maximum per step; do not use multi-second waits)."
            )
        return tool
    fn["description"] = (
        str(fn.get("description", ""))
        .replace(
            "* Some applications may take time to start or process actions, so you may need to wait and take "
            "successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window "
            "doesn't open, try wait and taking another screenshot.\n",
            "",
        )
        .replace("even after waiting, ", "")
    )
    act_prop = props["action"]
    act_prop["enum"] = [a for a in act_prop["enum"] if a != "wait"]
    act_prop["description"] = str(act_prop.get("description", "")).replace(
        "\n* `wait`: Wait specified seconds for the change to happen.",
        "",
    )
    if isinstance(props.get("time"), dict):
        props["time"]["description"] = (
            "The duration in seconds to continuously hold keys for `action=hold_key` (e.g. 0.3-2.5s)."
        )
    return tool


_XML_KEYS_PARAM_RE = re.compile(r"(<parameter=keys>\s*)(.*?)(\s*</parameter>)", re.DOTALL)
_XML_COORD_PARAM_RE = re.compile(
    r"(<parameter=(?:coordinate|start_coordinate)>\s*)(.*?)(\s*</parameter>)", re.DOTALL
)
_XML_STATUS_PARAM_RE = re.compile(r"(<parameter=status>\s*)(.*?)(\s*</parameter>)", re.DOTALL)


def _sanitize_osworld_xml_tool_call(raw_reply: str) -> str:
    """Pure schema-syntax canonicalizer for Qwen XML `<tool_call>` blocks:
    1) Fixes nested Python-in-JSON list tokens inside `<parameter=keys>` (e.g. `["['ctrl", "a']`, `["['ctrl", "o']"]`,
       `["['enter']"]`, `['ctrl', 's']`) into strict JSON arrays `["ctrl", "a"]`.
    2) Fixes trailing duplicate `"]` on `<parameter=coordinate>` (e.g. `[512, 340]"]` -> `[512, 340]`).
    3) Canonicalizes `<parameter=status>` synonyms (`fail` -> `failure`, `done`/`ok`/`pass` -> `success`) for `terminate`.
    4) Deduplicates `</think></think>` into single `</think>`.
    """
    if not raw_reply:
        return raw_reply
    out = raw_reply.replace("</think></think>", "</think>")
    if "<parameter=" not in out:
        return out

    def _fix_keys(m: re.Match[str]) -> str:
        pre, val, post = m.group(1), m.group(2).strip(), m.group(3)
        try:
            parsed = json.loads(val)
            if (
                isinstance(parsed, list)
                and parsed
                and all(
                    isinstance(x, str) and x.strip() and not any(ch in x for ch in ("[", "]", "'", '"'))
                    for x in parsed
                )
            ):
                return pre + json.dumps([x.strip() for x in parsed]) + post
        except Exception:
            pass
        # Recover clean key tokens from mixed Python/JSON list representation
        toks: List[str] = []
        for seg in val.split(","):
            cl = re.sub(r'^[\s\[\]\'"\\]+|[\s\[\]\'"\\]+$', "", seg)
            if not cl:
                continue
            if "+" in cl and len(cl) > 1 and cl not in ("+", "numpad+"):
                for sub in cl.split("+"):
                    scl = re.sub(r'^[\s\[\]\'"\\]+|[\s\[\]\'"\\]+$', "", sub)
                    if scl:
                        toks.append(scl)
            else:
                toks.append(cl)
        # Collapse accidental trailing duplicate from `["['enter', "0']", "enter"]`
        if (
            len(toks) >= 2
            and toks[0] == toks[-1]
            and toks[0] in ("enter", "return", "escape", "esc", "tab")
        ):
            toks = toks[:-1]
        if toks:
            return pre + json.dumps(toks) + post
        return m.group(0)

    def _fix_coord(m: re.Match[str]) -> str:
        pre, val, post = m.group(1), m.group(2).strip(), m.group(3)
        nums = re.findall(r"-?\d+(?:\.\d+)?", val)
        if len(nums) == 2:
            try:
                return pre + json.dumps([int(round(float(nums[0]))), int(round(float(nums[1])))]) + post
            except Exception:
                pass
        return m.group(0)

    def _fix_status(m: re.Match[str]) -> str:
        pre, val, post = m.group(1), m.group(2).strip().strip("'\"").lower(), m.group(3)
        if val in ("fail", "failed", "failure", "error", "infeasible", "impossible"):
            return pre + "failure" + post
        if val in ("success", "succeeded", "done", "ok", "pass", "passed", "complete", "completed"):
            return pre + "success" + post
        return m.group(0)

    out = _XML_KEYS_PARAM_RE.sub(_fix_keys, out)
    out = _XML_COORD_PARAM_RE.sub(_fix_coord, out)
    if "<parameter=action>\nterminate" in out or "<parameter=action>terminate" in out:
        out = _XML_STATUS_PARAM_RE.sub(_fix_status, out)
    return out


QWEN_COMPUTER_USE_TOOL_ENHANCED: Dict[str, Any] = build_computer_use_tool_schema(disable_wait=False)
QWEN_COMPUTER_USE_TOOL_NO_WAIT: Dict[str, Any] = build_computer_use_tool_schema(disable_wait=True)

QWEN_REPLY_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "reply",
        "description": (
            "Reply directly to the user in natural language when the user wants to have a conversation, ask a question "
            "(including asking about their voice/timbre/emotion, ambient sounds/music, what is shown on the current screen, general Q&A, status checks, or casual chat), "
            "or make a remark rather than issuing a GUI mouse/keyboard action command. "
            "Set `continue_previous_task=true` if an earlier `computer_use` GUI task in this session is still unfinished "
            "and must immediately resume right after delivering this reply; set `continue_previous_task=false` when there "
            "is no unfinished GUI task."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": (
                        "Natural, helpful conversational reply to show to the user. "
                        "MUST be in the SAME language the user spoke (e.g. reply in Chinese when the user speaks Chinese)."
                    ),
                },
                "continue_previous_task": {
                    "type": "boolean",
                    "description": (
                        "True if an earlier unfinished `computer_use` GUI task still needs more GUI steps to finish "
                        "immediately after this reply; False if no GUI task is pending."
                    ),
                },
            },
            "required": ["text", "continue_previous_task"],
        },
    },
}

CAMERA_3D_AND_DRAWING_RULE = (
    "\n- 3D camera rotation & pointer-lock games: To rotate the camera view or aim in 3D games / pointer-locked views, "
    "call `computer_use` with `action=mouse_move` and `delta=[dx, dy]` (e.g. `[250, 0]` to turn right, `[-250, 0]` "
    "to turn left, `[0, -150]` to look up, `[0, 150]` to look down), or move `coordinate=[x, y]` away from screen "
    "center `[500, 500]` toward the desired look direction (for drag-to-orbit 3D viewers, use `left_click_drag`)."
    "\n- Continuous movement & sustained key control (`hold_key`): When controlling a character, vehicle, or target that "
    "requires continuous key holding to move or execute a sustained action (e.g. holding `w`/`a`/`s`/`d`/arrow/space keys "
    "to walk, run, steer, or move in 3D/2D games and interactive apps, where a brief `action=key` tap barely moves), use "
    '`action=hold_key` with `keys` and `time` (e.g. `action="hold_key"`, `keys=["w"]`, `time=0.8`) instead of short `key` taps.'
    "\n- Canvas drawing & freehand curves: When drawing shapes, circles, arcs, smiley faces, or freehand strokes on a "
    "canvas/paint app, call `computer_use` with `action=left_click_drag` and `path=[[x1, y1], [x2, y2], ...]` (0-1000 "
    "coordinates, e.g. 12-16 waypoints along a circle or curve) to draw the entire smooth stroke in ONE single step."
)

INCREMENTAL_CODE_DOC_100_LINES_RULE = (
    "\n- Incremental code & document writing (MAX 100 LINES PER STEP): When writing code, HTML/CSS/JS webpages, "
    "scripts, configuration files, or long documents via `computer_use` (whether typing into an editor or writing "
    "via terminal commands such as `cat << 'EOF' > file` / `cat << 'EOF' >> file`), write AT MOST 100 lines per "
    "`<tool_call>` step so the output never exceeds token limits or truncates. If the full code or document exceeds "
    "100 lines, split it into consecutive steps of <= 100 lines each (write the first <= 100 lines, then append/continue "
    "the remaining sections in subsequent steps until complete)."
) + CAMERA_3D_AND_DRAWING_RULE

LATEST_INSTRUCTION_PRIORITY_RULE = (
    "\n- Latest instruction priority (multi-turn & mid-task voice override): The user may speak a new or updated "
    "instruction at any time, including mid-task while previous actions are still running. ALWAYS prioritize and "
    "execute the user's LATEST spoken instruction rather than merely continuing an earlier instruction. If the user "
    "cancels, modifies, or switches tasks (e.g., 'never mind, open Maps instead'), immediately abandon the old task "
    "and execute ONLY the latest spoken instruction."
) + INCREMENTAL_CODE_DOC_100_LINES_RULE

QWEN_USE_SYSTEM_PROMPT_WITH_REPLY = (
    """# Response format

You have TWO tools: `reply` (for conversation / answering user questions) and `computer_use` (for mouse/keyboard GUI actions).

1. When the user is chatting, greeting, asking a question (including asking about their spoken voice/timbre/emotion/background sound, what is on the screen, math/knowledge Q&A, or status checks), or NOT ordering a mouse/keyboard operation:
   Output `Action: Reply to the user.` followed by `<function=reply>` in the SAME language the user spoke (e.g. Chinese when the user speaks Chinese):
Action: Reply to the user.
<tool_call>
<function=reply>
<parameter=text>
这里填写用中文（或用户所说语言）直接回复用户的内容。
</parameter>
<parameter=continue_previous_task>
true
</parameter>
</function>
</tool_call>
   - Set `continue_previous_task` to `true` if an earlier `computer_use` GUI task in this session is still unfinished so you immediately resume and finish it on the next step; set `false` if no GUI task is pending.

2. When the user gives an actionable GUI operation command (open website/app, click, type, press key, scroll, close, save, etc.), or when resuming an unfinished GUI task right after `reply`:
   Output `Action: <short imperative>` followed by `<function=computer_use>`.
3. When the user explicitly commands you to STOP, ABORT, or EXIT an active GUI task and take over control themselves (e.g., "stop clicking, don't export, I'll take over with the mouse, just exit/end the task"):
   Immediately stop operating the UI and call `<function=computer_use>` with `action=terminate` and `status=success`.

Rules:
- Output at most ONE <tool_call>...</tool_call> per step, and nothing after </tool_call>. Always wrap conversational replies inside `<tool_call><function=reply>...</function></tool_call>` (never reply in bare text without a tool call).
- NEVER ignore a user's spoken question during an ongoing GUI task: always call `<function=reply>` first to answer them in their language, then continue `<function=computer_use>` on the next step until `terminate`."""
    + LATEST_INSTRUCTION_PRIORITY_RULE
)

WAIT_CAP_500MS_RULE = (
    "\n- Brief wait cap (MAX 0.5s / 500ms): `action=wait` sleeps at most 0.5 seconds (500ms) per call. "
    "Do NOT rely on multi-second `wait` calls or passive waiting loops; observe the live screenshot and act directly."
)

FULL_QWEN_SYSTEM_TEXT_DEFAULT = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    + json.dumps(QWEN_COMPUTER_USE_TOOL_ENHANCED, ensure_ascii=False)
    + "\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
    "</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>\n\n" + QWEN_USE_SYSTEM_PROMPT + LATEST_INSTRUCTION_PRIORITY_RULE + WAIT_CAP_500MS_RULE
)

FULL_QWEN_SYSTEM_TEXT_WITH_REPLY = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    + json.dumps(QWEN_REPLY_TOOL, ensure_ascii=False)
    + "\n"
    + json.dumps(QWEN_COMPUTER_USE_TOOL_ENHANCED, ensure_ascii=False)
    + "\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
    "</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>\n\n" + QWEN_USE_SYSTEM_PROMPT_WITH_REPLY + WAIT_CAP_500MS_RULE
)

FULL_QWEN_SYSTEM_TEXT_NO_WAIT = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    + json.dumps(QWEN_COMPUTER_USE_TOOL_NO_WAIT, ensure_ascii=False)
    + "\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
    "</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>\n\n"
    + QWEN_USE_SYSTEM_PROMPT
    + LATEST_INSTRUCTION_PRIORITY_RULE
    + "\n- Never call `action=wait` (it is disabled in this environment); operate directly on visible UI elements."
)

FULL_QWEN_SYSTEM_TEXT_WITH_REPLY_NO_WAIT = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    + json.dumps(QWEN_REPLY_TOOL, ensure_ascii=False)
    + "\n"
    + json.dumps(QWEN_COMPUTER_USE_TOOL_NO_WAIT, ensure_ascii=False)
    + "\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
    "</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>\n\n"
    + QWEN_USE_SYSTEM_PROMPT_WITH_REPLY
    + "\n- Never call `action=wait` (it is disabled in this environment); operate directly on visible UI elements."
)

FULL_V2_SYSTEM_CU_ONLY_NO_WAIT = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    + json.dumps(QWEN_COMPUTER_USE_TOOL_NO_WAIT, ensure_ascii=False)
    + "\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
    "</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    '- Before <tool_call>, output your concise reasoning inside <think></think> followed by one short imperative action sentence (with NO "Action:" prefix), and output NO text after </tool_call>\n'
    "</IMPORTANT>\n\n"
    + V2_USE_RULES_CU_ONLY
    + "\n- Never call `action=wait` (it is disabled in this environment); operate directly on visible UI elements."
)

FULL_V2_SYSTEM_WITH_REPLY_NO_WAIT = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    + json.dumps(V2_REPLY_TOOL_SCHEMA, ensure_ascii=False)
    + "\n"
    + json.dumps(QWEN_COMPUTER_USE_TOOL_NO_WAIT, ensure_ascii=False)
    + "\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
    "</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    '- Before <tool_call>, output your concise reasoning inside <think></think> followed by one short imperative action sentence (with NO "Action:" prefix), and output NO text after </tool_call>\n'
    "</IMPORTANT>\n\n"
    + V2_USE_RULES_WITH_REPLY
    + "\n- Never call `action=wait` (it is disabled in this environment); operate directly on visible UI elements."
)

CMD_CLONE_SLOT = 1
CMD_RESET_SLOT = 2
CMD_PREFILL_SMALL_LIVE = 3
CMD_PREFILL_FULL = 4
CMD_DECODE_SPEC = 5
CMD_SNAP_LIVE_RECURRENT = 6
CMD_RESTORE_LIVE_RECURRENT = 7
CMD_SAMPLE_ALLOWED_ACTION = 8
CMD_SHUTDOWN = 99


AUDIOCAP_SYS_SUFFIX_ZH = (
    "\n\n<audio_cap>说明：当前已开启全模态实时听觉感知模式——请直接聆听用户音频波形中的语音词句、说话人音色语气、背景环境音效与音乐器乐层次"
    "（含纯非人声音频或低语/嘈杂场景），严格依据真实听到的声学线索自然作答或调用工具，切勿臆测未听到的声源或输出 <audio_cap> 标签。"
)
AUDIOCAP_SYS_SUFFIX_EN = (
    "\n\n<audio_cap> Note: Full-modality live auditory perception is active—listen directly to the user's raw audio for spoken words, vocal timbre/emotion, "
    "background environmental sounds, and musical layers (including non-speech or faint/noisy clips). Respond or invoke tools strictly from what is genuinely audible without inventing unheard cues or outputting <audio_cap> tags."
)


@dataclass
class DuplexGUISessionTP2:
    session_id: str
    screen_w: int = 1920
    screen_h: int = 1080
    image_max: int = 24
    fold_size: int = 16
    temperature: float = 0.0
    thinking_mode: str = "non-thinking"  # "non-thinking" (default) or "thinking"
    thinking_effort: str = "low"  # Low or high for Qwen4 thinking mode
    thinking_budget: int = 100  # default 100 tokens
    enable_reply_tool: bool = False
    disable_wait_tool: bool = False
    enable_audio_cap: bool = False
    lang: str = "zh"
    compress_threshold_ratio: float = 0.80
    keep_recent_tool_rounds: int = 20
    has_pre_screen: bool = False
    turn0_ready: bool = False
    history_items: List[HistoryStepItem] = field(default_factory=list)
    active_uncollapsed_tool_images: int = 0
    total_folded_images: int = 0
    total_rule_compressions: int = 0
    step_count: int = 0
    user_turn_count: int = 0


class DuplexHarness:
    is_qwen4 = True
    is_omni_hearing = True

    def __init__(
        self,
        *,
        ckpt_path: Path | str,
        tp_rank: int,
        tp_size: int,
        tp_group: Any,
        device: torch.device,
        qwen4_dir: Path | str = QWEN4_MODEL_DIR_DEFAULT,
        thinker_dir: Path | str = QWEN3_OMNI_DIR_DEFAULT,
        streaming_aut: Path | str = STREAMING_AUT_MERGED_DEFAULT,
        cam_weights: Path | str = DEFAULT_CAMPPLUS_WEIGHTS,
        mtp_draft_k: int = 11,
        max_seq_len: int = 131072,
        protocol: str = "v3",
        enable_p2p: bool = True,
        osworld_manifest: Optional[Path] = None,
        osworld_wav_dir: Optional[Path] = None,
        audit_jsonl: Optional[Path] = None,
    ) -> None:
        assert tp_size in (2, 4, 8) and 0 <= tp_rank < tp_size
        self.qwen4_dir = Path(qwen4_dir)
        if protocol not in ("auto", "v3"):
            raise ValueError("Skydive-Neo-OSS uses protocol v3")
        eff_proto = "v3"
        self.protocol = eff_proto
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.device = device
        torch.cuda.set_device(device)
        set_use_grouped_mm(True)
        set_use_fused_prim_ops(True)
        self.bridges, q4_load_st = build_and_load_qwen4_bridges_from_ckpt(
            ckpt_path, device=device, dtype=torch.bfloat16
        )
        self.bridges.eval()
        matched, tot = int(q4_load_st["loaded"]), int(q4_load_st["total_bridge_keys"])

        if tp_rank == 0:
            bb_name = "Qwen4-35B-A3B"
            print(
                f"[TP{tp_size}-Harness] Loaded {matched}/{tot} bridge tensors from {ckpt_path} "
                f"(backbone={bb_name}, "
                f"arch={self.bridges.spec.get('arch_version', 'Skydive-Neo-OSS')}, protocol={self.protocol}, "
                f"l0_embed={hasattr(self.bridges, 'link_A_L_embed')}, "
                f"ple_or_engram={hasattr(self.bridges, 'link_A_L_ple') or hasattr(self.bridges, 'link_A_L_engram')})",
                flush=True,
            )

        self.n_stations = len(self.bridges.l_coupled_layers)
        q4_coupled = getattr(self.bridges, "l_coupled_layers", QWEN4_COUPLED_10_LAYERS)
        self.l_layer_to_st = {int(ll): si for si, ll in enumerate(q4_coupled)}

        self.engine = TPShardedQwen4MTPEngine(
            qwen4_dir=self.qwen4_dir,
            bridges=self.bridges,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            device=device,
            l_layer_to_st=self.l_layer_to_st,
            draft_k=mtp_draft_k,
            max_seq_len=max_seq_len,
            enable_p2p=enable_p2p,
        )

        # Compact 24-int64 NVLink RPC packet buffer (`192 bytes`)
        self._cmd_buf = torch.zeros((24,), device=device, dtype=torch.long)
        tok_src = str(self.qwen4_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(
            tok_src, trust_remote_code=True, local_files_only=True
        )
        self.im_end_id = QWEN_IM_END_ID
        self.image_token_id = QWEN_IMAGE_TOKEN_ID
        self.stop_suffix_ids = None

        self._runtime_hot_override: Optional[Dict[str, Any]] = None
        self._hot_policy_cfg, self._hot_policy_hash, self._hot_policy_source = (
            hot_harness_policy.load_effective_hot_policy(None)
        )
        self._watched_hot_mtimes: Dict[str, int] = self._collect_hot_file_mtimes()
        self._last_hot_stat_check_mono: float = time.monotonic()
        _init_hot_s_map = hot_harness_policy.build_hot_qwen_system_map(
            policy_cfg=self._hot_policy_cfg,
            cu_tool_enhanced=QWEN_COMPUTER_USE_TOOL_ENHANCED,
            cu_tool_no_wait=QWEN_COMPUTER_USE_TOOL_NO_WAIT,
            reply_tool=QWEN_REPLY_TOOL,
            sys_prompt_with_reply=QWEN_USE_SYSTEM_PROMPT_WITH_REPLY,
            latest_instr_rule=LATEST_INSTRUCTION_PRIORITY_RULE,
            wait_cap_rule=WAIT_CAP_500MS_RULE,
        )
        _q4_native_flag = os.environ.get("QWEN4_NATIVE_PROTOCOL", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        if not _q4_native_flag and ckpt_path and Path(ckpt_path).is_file():
            try:
                from safetensors import safe_open as _q4_safe_open

                with _q4_safe_open(str(ckpt_path), framework="pt", device="cpu") as _sf_q4:
                    _md_q4 = _sf_q4.metadata() or {}
                    _q4_native_flag = str(_md_q4.get("qwen4_native_protocol", "0")).strip().lower() in (
                        "1",
                        "true",
                    )
            except Exception:
                pass
        self.qwen4_native_protocol: bool = bool(_q4_native_flag)
        self.effort_sys_off = (
            self._tok_sp("<|im_start|>system\n")
            + self._tok_dt("Reasoning effort is set to off.")
            + self._tok_sp("<|im_end|>\n")
        )
        self.effort_sys_low = (
            self._tok_sp("<|im_start|>system\n")
            + self._tok_dt("Reasoning effort is set to low.")
            + self._tok_sp("<|im_end|>\n")
        )
        self.effort_sys_high = (
            self._tok_sp("<|im_start|>system\n")
            + self._tok_dt("Reasoning effort is set to high.")
            + self._tok_sp("<|im_end|>\n")
        )

        def _enc_q4_sys(txt: str, eff_hdr: List[int], eff_mode: str = "off") -> List[int]:
            if self.qwen4_native_protocol:
                ids_n, _ = encode_qwen4_native_system_ids(
                    txt, eff_mode, sp_fn=self._tok_sp, dt_fn=self._tok_dt
                )
                return ids_n
            return (
                list(eff_hdr)
                + self._tok_sp("<|im_start|>system\n")
                + self._tok_dt(txt)
                + self._tok_sp("<|im_end|>\n")
            )

        self._enc_q4_sys_fn = _enc_q4_sys
        self._qwen4_eff_hdr_map: Dict[str, List[int]] = {
            "off": self.effort_sys_off,
            "low": self.effort_sys_low,
            "high": self.effort_sys_high,
        }
        if self.protocol == "v2":
            s_map_raw = {
                (False, False): FULL_V2_SYSTEM_CU_ONLY + INCREMENTAL_CODE_DOC_100_LINES_RULE,
                (True, False): FULL_V2_SYSTEM_WITH_REPLY + INCREMENTAL_CODE_DOC_100_LINES_RULE,
                (False, True): FULL_V2_SYSTEM_CU_ONLY_NO_WAIT + INCREMENTAL_CODE_DOC_100_LINES_RULE,
                (True, True): FULL_V2_SYSTEM_WITH_REPLY_NO_WAIT + INCREMENTAL_CODE_DOC_100_LINES_RULE,
            }
        else:
            s_map_raw = dict(_init_hot_s_map)
        self._qwen4_raw_s_map: Dict[Tuple[bool, bool], str] = dict(s_map_raw)
        self._sys_image_wh: Tuple[int, int] = (1280, 720)
        self._qwen4_sys_Maps: Dict[Tuple[str, bool, str], Dict[Tuple[bool, bool], List[int]]] = {}
        self._qwen4_wh_sys_cache: Dict[
            Tuple[int, int, str, bool, str], Dict[Tuple[bool, bool], List[int]]
        ] = {}
        for _eff_m, _eff_h in (
            ("off", self.effort_sys_off),
            ("low", self.effort_sys_low),
            ("high", self.effort_sys_high),
        ):
            for _ac in (False, True):
                for _lg in ("zh", "en"):
                    _suf = (
                        (AUDIOCAP_SYS_SUFFIX_ZH if _lg == "zh" else AUDIOCAP_SYS_SUFFIX_EN) if _ac else ""
                    )
                    _enc_m = {
                        k: _enc_q4_sys((v.rstrip() + _suf).strip() if _suf else v, _eff_h, _eff_m)
                        for k, v in s_map_raw.items()
                    }
                    self._qwen4_sys_Maps[(_eff_m, _ac, _lg)] = _enc_m
                    self._qwen4_wh_sys_cache[(1280, 720, _eff_m, _ac, _lg)] = _enc_m
        # Default Qwen4 boot map: Audio-Cap OFF (`False`), `zh`
        self._cached_sys_audio_cap: bool = False
        self._cached_sys_lang: str = "zh"
        self.sys_prefix_ids_map: Dict[Tuple[bool, bool], List[int]] = self._qwen4_sys_Maps[
            ("off", False, "zh")
        ]
        self.sys_prefix_ids_map_thinking: Dict[Tuple[bool, bool], List[int]] = self._qwen4_sys_Maps[
            ("low", False, "zh")
        ]
        self.sys_prefix_ids_map_thinking_high: Dict[Tuple[bool, bool], List[int]] = self._qwen4_sys_Maps[
            ("high", False, "zh")
        ]

        self._cached_sys_disable_wait: bool = False
        self._cached_sys_thinking: bool = False
        self.sys_prefix_ids = self.sys_prefix_ids_map[(False, False)]
        self.sys_reply_prefix_ids = self.sys_prefix_ids_map[(True, False)]
        self.im_start_user = self._tok_sp("<|im_start|>user\n")
        self.im_start_user_latest_instr = self.im_start_user + self._tok_dt(
            "Latest user spoken instruction (HIGHEST PRIORITY — follow this latest instruction; if the user cancels, modifies, or switches away from the previous task, immediately stop the old task and execute ONLY this latest instruction): "
        )
        self.im_start_user_reply_mode = self.im_start_user + self._tok_dt(
            "Latest user spoken message (HIGHEST PRIORITY — if asking a question or chatting, call `reply` in the user's language; if giving a new or changed GUI instruction, immediately stop the old task and execute ONLY this latest instruction): "
        )
        self.im_end_nl = self._tok_sp("<|im_end|>\n")
        _hp_prompts = self._hot_policy_cfg.get("prompts") or {}
        self.u_prompt_head = self._tok_dt(
            str(
                _hp_prompts.get("turn0_user_head")
                or "Please generate the next move according to the UI screenshot, instruction and previous actions.\n\nInstruction: "
            )
        )
        self.u_prompt_tail = self._tok_dt(
            str(_hp_prompts.get("turn0_user_tail_single_tool") or "\n\nPrevious actions:\nNone")
        )
        self.u_prompt_tail_audio_cap_single = self._tok_dt(
            str(_hp_prompts.get("turn0_user_tail_audio_cap_single_tool") or "\n\nPrevious actions:\nNone")
        )
        self.u_prompt_tail_reply_mode = self._tok_dt(
            "\n\n(Live microphone audio note: The audio above IS the user's real spoken voice waveform you directly hear right now—including spoken words, vocal timbre/pitch/pace/emotion, and ambient sounds. "
            "If the user is asking a question, chatting, or asking about their voice/timbre/tone/background sound rather than ordering a UI mouse/keyboard action, call <function=reply> in the user's language to answer directly from the voice/sound you just heard—never claim you cannot hear microphone audio, never ask them to speak again, and do not open a recording app unless asked to record/save audio; otherwise call <function=computer_use>.)\n\nPrevious actions:\nNone"
        )
        self.mid_user_tail_latest_instr = self._tok_dt(
            "\n(Execute the user's LATEST spoken instruction above. If it overrides or cancels an earlier instruction, abandon the old goal immediately and do NOT continue the superseded task.)"
        )
        self.mid_user_tail_audio_cap_single = self._tok_dt(
            str(_hp_prompts.get("mid_user_tail_audio_cap_single_tool") or "")
        )
        _v3_hdr_ov = str(_hp_prompts.get("mid_user_header_v3_override") or "")
        _v3_tail_ov = str(_hp_prompts.get("mid_user_tail_v3_override") or "")
        self.mid_user_hdr_v3_override = (
            (self.im_start_user + self._tok_dt(_v3_hdr_ov)) if _v3_hdr_ov else []
        )
        self.mid_user_tail_v3_override = self._tok_dt(_v3_tail_ov) if _v3_tail_ov else []
        self.mid_user_tail_reply_mode = self._tok_dt(
            "\n(Live microphone audio note: Follow the user's LATEST spoken message above—you directly hear their real voice, vocal timbre/pitch/pace/emotion, and ambient sound in this turn. "
            "If it is a new or changed UI mouse/keyboard command, abandon any superseded goal and execute ONLY this latest instruction via <function=computer_use>; "
            "if it is a question, chat, or asks to describe/analyze their voice or sound, call <function=reply> in the user's language to answer directly from the voice/sound you just heard with continue_previous_task=true/false—never claim you lack microphone access or ask them to speak again.)"
        )
        self.mid_user_hdr_v2 = self.im_start_user + self._tok_dt("[Live microphone audio]: ")
        self.mid_user_tail_v2_cu = self._tok_dt(
            "\n(Full-duplex rule: If the user modifies, refines, or cancels the task, immediately follow the latest instruction via <function=computer_use>; if the audio is unrelated background broadcast/media/chatter not addressed to the assistant, ignore it and continue the unfinished GUI task via <function=computer_use>.)"
        )
        self.mid_user_tail_v2_reply = self._tok_dt(
            "\n(Full-duplex rule: (1) If the user modifies, refines, or cancels the current task, immediately apply the latest instruction via <function=computer_use>; (2) If the audio is unrelated background broadcast/media/narration not addressed to you, do NOT reply—ignore it and continue the unfinished GUI task via <function=computer_use>; (3) Only if the user directly asks you a question or greets you, call <function=reply> in the user's language, setting continue_previous_task=true if an earlier GUI task is still unfinished.)"
        )
        self.asst_empty_think_hdr = self._tok_sp("<|im_start|>assistant\n<think></think>")
        self.asst_think_hdr_low = self._tok_sp("<|im_start|>assistant\n<think>")
        self.asst_think_hdr_medium = self._tok_sp("<|im_start|>assistant\n<think>")
        self.asst_think_hdr_xhigh = self._tok_sp("<|im_start|>assistant\n<think>") + self._tok_dt("1. ")
        self.nl_ids = self._tok_sp("\n")
        self.nl_nl_ids = self._tok_sp("\n\n")
        self.think_post_ids = []
        self.think_close_id = int(self._tok_sp("</think>")[0])
        self.tool_call_open_id = int(self._tok_sp("<tool_call>")[0])
        self.tool_call_close_id = int(self._tok_sp("</tool_call>")[0])
        self.asst_turn_end_ids = [QWEN_IM_END_ID] + self.nl_ids
        self.tr_open = self.im_start_user + self._tok_dt("<tool_response>\n")
        self.tr_close = self._tok_dt("\n</tool_response>") + self.im_end_nl
        self.tr_collapsed = (
            self.im_start_user
            + self._tok_dt("<tool_response>\nThis screenshot has been collapsed.\n</tool_response>")
            + self.im_end_nl
        )
        self.tr_reply_continue_prefix = self._tok_dt(
            str(
                _hp_prompts.get("tr_reply_continue_prefix")
                or "Reply delivered to user. Now continue completing the unfinished computer_use GUI task on the screen below:\n"
            )
        )
        self.tr_autonomous_nudge_prefix = self._tok_dt(
            str(
                _hp_prompts.get("tr_autonomous_nudge_prefix")
                or "Continue executing the next GUI action directly via <tool_call><function=computer_use>...</function></tool_call> (or call action='terminate' with status='success' if the GUI task is already finished). Current screen:\n"
            )
        )
        self.tr_reply_done_prefix = self._tok_dt(
            str(_hp_prompts.get("tr_reply_done_prefix") or "Reply delivered to user. Current screen:\n")
        )
        self.unchanged_note_ids = self._tok_dt(UNCHANGED_SCREEN_OBSERVATION_NOTE)
        self.tc_open_prefix_ids = self._encode_asst_body("<tool_call>\n")
        self.tc_cu_action_prefix_ids = self._encode_asst_body(
            "<tool_call>\n<function=computer_use>\n<parameter=action>\n"
        )
        valid_nowait_acts = list(
            QWEN_COMPUTER_USE_TOOL_NO_WAIT["function"]["parameters"]["properties"]["action"]["enum"]
        )
        allowed_first_ids = set()
        for _act_s in valid_nowait_acts:
            for _cand in (_act_s, f"{_act_s}\n"):
                _enc = self._tok_dt(_cand)
                if _enc:
                    allowed_first_ids.add(int(_enc[0]))
        v0 = int(self.engine.vocab_offset)
        v1 = v0 + int(self.engine.vocab_local)
        mask_cpu = torch.zeros((int(self.engine.vocab_local),), dtype=torch.bool)
        for _tid in allowed_first_ids:
            if v0 <= _tid < v1:
                mask_cpu[_tid - v0] = True
        self._allowed_nowait_action_mask_local = mask_cpu.to(device=self.device)

        if tp_rank == 0:
            n_vis_devs = torch.cuda.device_count()
            if tp_size == 2:
                dev0_idx = int(device.index) if device.index is not None else 0
                dev1_idx = (
                    (dev0_idx + 1)
                    if (dev0_idx + 1) < n_vis_devs
                    else (1 if n_vis_devs >= 2 else dev0_idx)
                )
                dev0 = torch.device(f"cuda:{dev0_idx}")
                dev1 = torch.device(f"cuda:{dev1_idx}")
                free_c1_gib = torch.cuda.mem_get_info(dev1)[0] / float(1024**3)
                self.hear_front_device = dev0

                min_c1_gib = 12.0
                if (n_vis_devs >= 2) and dev0_idx != dev1_idx:
                    # 24-layer FP8 Qwen3-Omni Thinker (~7.25 GiB) + AuT (1.3 GiB):
                    # Balance AuT + Thinker L0..13 (~5.5 GiB) on dev0 and Thinker L14..23 (~3.0 GiB) on dev1
                    self.hearing_device = dev0
                    self.hearing_device2 = dev1
                    self.hearing_split_layer = int(os.environ.get("QWEN4_THINKER24_SPLIT_LAYER", "14"))
                elif free_c1_gib >= min_c1_gib:
                    self.hearing_device = dev1
                    self.hearing_device2 = dev1
                    self.hearing_split_layer = 999
                else:
                    self.hearing_device = dev0
                    self.hearing_device2 = dev1
                    self.hearing_split_layer = 16
            else:
                self.hearing_device = torch.device("cuda:1") if n_vis_devs >= 2 else device
                self.hearing_device2 = self.hearing_device
                self.hearing_split_layer = 999
                self.hear_front_device = torch.device("cuda:2") if n_vis_devs >= 3 else device
            from omni_hearing import (
                FrozenQwen3OmniThinker24L,
                Qwen3OmniWhisperMelFrontend,
                StreamingQwen3OmniAudioTower,
            )

            q3_dir_p = Path(thinker_dir)
            s_aut_p = Path(streaming_aut)
            if not s_aut_p.is_file():
                raise FileNotFoundError(s_aut_p)
            with torch.cuda.device(self.hearing_device):
                self.q3_mel_fe: Any = Qwen3OmniWhisperMelFrontend(q3_dir_p, device=self.hearing_device)
                self.q3_aut: Any = StreamingQwen3OmniAudioTower(
                    q3_dir_p, merged_streaming_ckpt=s_aut_p, device=self.hearing_device
                )

                _th_nl = int(self.bridges.spec.get("thinker_num_layers", 24))
                self.q3_thinker24: Any = FrozenQwen3OmniThinker24L(
                    q3_dir_p,
                    num_layers=_th_nl,
                    device=self.hearing_device,
                    device2=self.hearing_device2,
                    split_layer=self.hearing_split_layer,
                    shard_group=None,
                    fp8_infer=True,
                )
            with torch.cuda.device(self.hear_front_device):
                self.cam_ext = CausalCAMExtractor(
                    weights_path=Path(cam_weights), device=self.hear_front_device
                )
            self.vit = load_frozen_qwen4_vit(self.qwen4_dir, device=device)
        else:
            self.hearing_device = device
            self.hear_front_device = device

            self.cam_ext = None
            self.vit = None

        self._lock = threading.Lock()
        self.active_session: Optional[DuplexGUISessionTP2] = None

        # Voice-only OSWorld instruction -> spoken WAV index & 3-Slot Static-Arena LRU Prefix KV Cache (`slots [1, 2, 5]`)
        self.audit_jsonl = audit_jsonl
        if self.audit_jsonl is not None and tp_rank == 0:
            self.audit_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.osworld_instr_to_voice: Dict[str, Tuple[str, Path, str]] = {}
        self.hear_cache: Dict[str, Dict[str, Any]] = {}
        self.thumb_cache: Dict[str, np.ndarray] = {}
        self.thought_by_asst_sig: Dict[str, str] = {}
        self._osworld_sys_slot_sigs: Dict[int, str] = {}
        self._osworld_sys_lru: List[int] = [SLOT_SYS, SLOT_SYS_REPLY]
        self._osworld_prefix_slot_sigs: Dict[str, int] = {}
        _n_arena = len(getattr(self.engine, "arena_meta", []))
        self._osworld_prefix_lru: List[int] = (
            [SLOT_PRE_SCREEN, SLOT_TURN0_ANCHOR, SLOT_FOLDED_ANCHOR] + list(range(6, _n_arena))
            if _n_arena > 6
            else [SLOT_PRE_SCREEN, SLOT_TURN0_ANCHOR, SLOT_FOLDED_ANCHOR]
        )
        from collections import OrderedDict as _OSWOrderedDict

        self._osworld_vis_lru: "_OSWOrderedDict[Tuple[str, bool], Tuple[torch.Tensor, Tuple[int, int, int]]]" = _OSWOrderedDict()
        self._osworld_vis_lru_cap: int = max(32, int(os.environ.get("OSWORLD_VIS_LRU_CAP", "256")))
        if tp_rank == 0 and osworld_manifest and osworld_manifest.is_file() and osworld_wav_dir:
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
                f"[TP{tp_size}-Harness] Indexed {len(self.osworld_instr_to_voice)} OSWorld voice-only task mappings from {osworld_manifest}",
                flush=True,
            )

        # Pre-cache BOTH System Schemas (`SLOT_SYS` 19-tool & `SLOT_SYS_REPLY` 19-tool + `reply`) ONCE at startup!
        dist.barrier(group=self.tp_group)
        if hasattr(self.engine, "populate_bf16_prefill_cache"):
            _res_gb = float(os.environ.get("QWEN4_PREFILL_RESERVE_FREE_GB", "10.5"))
            self.engine.populate_bf16_prefill_cache(reserve_free_gb=_res_gb)
        t0 = time.perf_counter()
        self.engine.reset_slot(SLOT_SYS)
        self.engine.prefill_chunk(SLOT_SYS, self.sys_prefix_ids)
        self.engine.reset_slot(SLOT_SYS_REPLY)
        self.engine.prefill_chunk(SLOT_SYS_REPLY, self.sys_reply_prefix_ids)
        torch.cuda.synchronize(device)
        dist.barrier(group=self.tp_group)
        if tp_rank == 0:
            print(
                f"[TP{tp_size}-Harness] Pre-cached SLOT_SYS ({len(self.sys_prefix_ids)} tok) + SLOT_SYS_REPLY "
                f"({len(self.sys_reply_prefix_ids)} tok) in {(time.perf_counter() - t0) * 1000.0:.1f} ms across {tp_size} GPUs.",
                flush=True,
            )

    def _tok_sp(self, text: str) -> List[int]:
        if hasattr(self.tokenizer, "tokenize_segment"):
            return list(self.tokenizer.tokenize_segment(text, allow_special=True))
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _tok_dt(self, text: str) -> List[int]:
        if not text:
            return []
        if hasattr(self.tokenizer, "tokenize_segment"):
            return list(self.tokenizer.tokenize_segment(text, allow_special=False))
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _encode_asst_body(self, body_txt: str) -> List[int]:
        if getattr(self, "qwen4_native_protocol", False):
            return encode_qwen4_native_asst_body_ids(body_txt, sp_fn=self._tok_sp, dt_fn=self._tok_dt)
        if "<tool_call>" not in body_txt:
            return self._tok_dt(body_txt)
        out: List[int] = []
        for part in _TOOL_SPLIT_RE.split(body_txt):
            if not part:
                continue
            if part.startswith("<tool_call>") or part == "</tool_call>":
                out.extend(self._tok_sp(part))
            else:
                out.extend(self._tok_dt(part))
        return out

    def _decode_and_normalize_asst_output(self, ids: Sequence[int]) -> str:
        raw = self.tokenizer.decode(ids, skip_special_tokens=False).strip()
        return raw

    def _vision_span_ids(
        self, grid_thw: Tuple[int, int, int], *, is_user_turn0: bool = False
    ) -> List[int]:
        n_vis = (int(grid_thw[1]) // 2) * (int(grid_thw[2]) // 2)
        return [QWEN_VISION_START_ID] + ([QWEN_IMAGE_TOKEN_ID] * n_vis) + [QWEN_VISION_END_ID]

    def _patchify_pil_image(
        self, im: Image.Image, *, high_res: bool = False
    ) -> Tuple[np.ndarray, Tuple[int, int, int]]:
        mx = PIXELS_1080P_MAX if high_res else PIXELS_720P_MAX
        mn = PIXELS_1080P_MIN if high_res else PIXELS_720P_MIN
        if self.device.type == "cuda":
            from visual_inputs import smart_resize_32

            rgb = im if im.mode == "RGB" else im.convert("RGB")
            w_orig, h_orig = rgb.size
            h_canvas, pad_top, pad_bot = compute_ultrawide_16x9_letterbox(w_orig, h_orig)
            u8_orig = (
                torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
                .to(device=self.device, non_blocking=True)
                .view(h_orig, w_orig, 3)
            )
            if pad_top > 0 or pad_bot > 0:
                u8_pad = torch.zeros((h_canvas, w_orig, 3), dtype=torch.uint8, device=self.device)
                u8_pad[pad_top : pad_top + h_orig] = u8_orig
                u8_orig = u8_pad
            r_h, r_w = smart_resize_32(h_canvas, w_orig, factor=32, min_pixels=mn, max_pixels=mx)
            if (w_orig, h_canvas) != (r_w, r_h):
                f_chw = u8_orig.permute(2, 0, 1).unsqueeze(0).to(torch.float32)
                f_rsz = F.interpolate(
                    f_chw, size=(r_h, r_w), mode="bicubic", align_corners=False, antialias=True
                )
                u8 = (
                    f_rsz.squeeze(0)
                    .permute(1, 2, 0)
                    .round()
                    .clamp(0.0, 255.0)
                    .to(torch.uint8)
                    .contiguous()
                )
            else:
                u8 = u8_orig
            arr_chw = ((u8.to(torch.float32) / 255.0) * 2.0 - 1.0).to(torch.float16).permute(2, 0, 1)
            patches_tchw = torch.stack((arr_chw, arr_chw), dim=0)
            grid_h = r_h // 16
            grid_w = r_w // 16
            pv = (
                patches_tchw.view(1, 2, 3, grid_h // 2, 2, 16, grid_w // 2, 2, 16)
                .permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
                .reshape(grid_h * grid_w, 1536)
                .contiguous()
            )
            return pv.cpu().numpy(), (1, grid_h, grid_w)
        if (pad_top_cpu := compute_ultrawide_16x9_letterbox(im.width, im.height)[1]) > 0:
            h_cv, pt_cv, _ = compute_ultrawide_16x9_letterbox(im.width, im.height)
            im_cv = Image.new("RGB", (im.width, h_cv), (0, 0, 0))
            im_cv.paste(im.convert("RGB"), (0, pt_cv))
            im = im_cv
        return pil_to_qwen_patches_720p(im, max_pixels=mx, min_pixels=mn)

    @torch.no_grad()
    def _encode_patches_vit(
        self,
        patches_list: Sequence[np.ndarray | torch.Tensor],
        grid_thw_list: Sequence[Tuple[int, int, int]],
        *,
        chunk_images: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return encode_patchified_images_qwen4_vit(
            self.vit, patches_list, grid_thw_list, device=self.device, chunk_images=chunk_images
        )

    @staticmethod
    def _collect_hot_file_mtimes() -> Dict[str, int]:
        here = Path(__file__).resolve().parent
        paths: List[Path] = [
            here / "qwen_cua_prompts.py",
            here / "hot_harness_policy.py",
            *hot_harness_policy.candidate_hot_harness_json_paths(),
        ]
        out: Dict[str, int] = {}
        for p in paths:
            try:
                if p.is_file():
                    out[str(p)] = int(p.stat().st_mtime_ns)
            except Exception:
                pass
        return out

    @torch.no_grad()
    def reload_hot_prompts_and_policy(
        self,
        *,
        runtime_override: Optional[Dict[str, Any]] = None,
        clear_runtime_override: bool = False,
        force: bool = False,
    ) -> Dict[str, Any]:

        t0 = time.perf_counter()
        cur_mtimes = self._collect_hot_file_mtimes()
        disk_changed = cur_mtimes != getattr(self, "_watched_hot_mtimes", {})
        self._watched_hot_mtimes = cur_mtimes
        self._last_hot_stat_check_mono = time.monotonic()

        if clear_runtime_override:
            self._runtime_hot_override = None
        elif runtime_override is not None:
            if isinstance(runtime_override, dict):
                self._runtime_hot_override = copy.deepcopy(runtime_override)

        global QWEN_COMPUTER_USE_TOOL, QWEN_COMPUTER_USE_TOOL_ENHANCED, QWEN_COMPUTER_USE_TOOL_NO_WAIT
        if disk_changed or force:
            try:
                import qwen_cua_prompts as _prompt_mod

                importlib.reload(_prompt_mod)
                QWEN_COMPUTER_USE_TOOL = _prompt_mod.QWEN_COMPUTER_USE_TOOL
                QWEN_COMPUTER_USE_TOOL_ENHANCED = build_computer_use_tool_schema(disable_wait=False)
                QWEN_COMPUTER_USE_TOOL_NO_WAIT = build_computer_use_tool_schema(disable_wait=True)
            except Exception as exc:
                print(f"[HotReload] Warning reloading qwen_cua_prompts: {exc}", flush=True)
            try:
                importlib.reload(hot_harness_policy)
            except Exception as exc:
                print(f"[HotReload] Warning reloading hot_harness_policy: {exc}", flush=True)

        new_cfg, new_hash, new_src = hot_harness_policy.load_effective_hot_policy(
            self._runtime_hot_override
        )
        prev_hash = str(getattr(self, "_hot_policy_hash", ""))
        self._hot_policy_cfg = new_cfg
        self._hot_policy_source = new_src

        if (not force) and (not disk_changed) and (new_hash == prev_hash):
            return {
                "reloaded": False,
                "slots_reprefilled": False,
                "policy_version": str(new_cfg.get("version") or ""),
                "policy_hash": new_hash,
                "policy_source": new_src,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        self._hot_policy_hash = new_hash
        hp_prompts = new_cfg.get("prompts") or {}
        self.u_prompt_head = self._tok_dt(
            str(
                hp_prompts.get("turn0_user_head")
                or "Please generate the next move according to the UI screenshot, instruction and previous actions.\n\nInstruction: "
            )
        )
        self.u_prompt_tail = self._tok_dt(
            str(hp_prompts.get("turn0_user_tail_single_tool") or "\n\nPrevious actions:\nNone")
        )
        self.u_prompt_tail_audio_cap_single = self._tok_dt(
            str(hp_prompts.get("turn0_user_tail_audio_cap_single_tool") or "\n\nPrevious actions:\nNone")
        )
        self.mid_user_tail_audio_cap_single = self._tok_dt(
            str(hp_prompts.get("mid_user_tail_audio_cap_single_tool") or "")
        )
        v3_hdr_ov = str(hp_prompts.get("mid_user_header_v3_override") or "")
        v3_tail_ov = str(hp_prompts.get("mid_user_tail_v3_override") or "")
        self.mid_user_hdr_v3_override = (
            (self.im_start_user + self._tok_dt(v3_hdr_ov)) if v3_hdr_ov else []
        )
        self.mid_user_tail_v3_override = self._tok_dt(v3_tail_ov) if v3_tail_ov else []
        self.tr_reply_continue_prefix = self._tok_dt(
            str(
                hp_prompts.get("tr_reply_continue_prefix")
                or "Reply delivered to user. Now continue completing the unfinished computer_use GUI task on the screen below:\n"
            )
        )
        self.tr_autonomous_nudge_prefix = self._tok_dt(
            str(
                hp_prompts.get("tr_autonomous_nudge_prefix")
                or "Continue executing the next GUI action directly via <tool_call><function=computer_use>...</function></tool_call> (or call action='terminate' with status='success' if the GUI task is already finished). Current screen:\n"
            )
        )
        self.tr_reply_done_prefix = self._tok_dt(
            str(hp_prompts.get("tr_reply_done_prefix") or "Reply delivered to user. Current screen:\n")
        )

        hot_s_map = hot_harness_policy.build_hot_qwen_system_map(
            policy_cfg=new_cfg,
            cu_tool_enhanced=QWEN_COMPUTER_USE_TOOL_ENHANCED,
            cu_tool_no_wait=QWEN_COMPUTER_USE_TOOL_NO_WAIT,
            reply_tool=QWEN_REPLY_TOOL,
            sys_prompt_with_reply=QWEN_USE_SYSTEM_PROMPT_WITH_REPLY,
            latest_instr_rule=LATEST_INSTRUCTION_PRIORITY_RULE,
            wait_cap_rule=WAIT_CAP_500MS_RULE,
        )

        slots_reprefilled = False
        if self.protocol != "v2":
            self._qwen4_raw_s_map = dict(hot_s_map)
            self._qwen4_sys_Maps = {}
            self._qwen4_wh_sys_cache = {}
            for _eff_m, _eff_h in (
                ("off", self.effort_sys_off),
                ("low", self.effort_sys_low),
                ("high", self.effort_sys_high),
            ):
                for _ac in (False, True):
                    for _lg in ("zh", "en"):
                        _suf = (
                            (AUDIOCAP_SYS_SUFFIX_ZH if _lg == "zh" else AUDIOCAP_SYS_SUFFIX_EN)
                            if _ac
                            else ""
                        )
                        _enc_m = {
                            k: self._enc_q4_sys_fn(
                                (v.rstrip() + _suf).strip() if _suf else v, _eff_h, _eff_m
                            )
                            for k, v in hot_s_map.items()
                        }
                        self._qwen4_sys_Maps[(_eff_m, _ac, _lg)] = _enc_m
                        self._qwen4_wh_sys_cache[(1280, 720, _eff_m, _ac, _lg)] = _enc_m
            self.sys_prefix_ids_map = self._qwen4_sys_Maps[("off", False, "zh")]
            self.sys_prefix_ids_map_thinking = self._qwen4_sys_Maps[("low", False, "zh")]
            self.sys_prefix_ids_map_thinking_high = self._qwen4_sys_Maps[("high", False, "zh")]
            cur_eff = getattr(self, "_cached_sys_effort", "low") if self._cached_sys_thinking else "off"
            cur_ac = bool(getattr(self, "_cached_sys_audio_cap", False))
            cur_lg = str(getattr(self, "_cached_sys_lang", "zh"))
            src_map = self._qwen4_sys_Maps[(cur_eff, cur_ac, cur_lg)]

            dw = bool(self._cached_sys_disable_wait)
            self.sys_prefix_ids = src_map[(False, dw)]
            self.sys_reply_prefix_ids = src_map[(True, dw)]
            self._rpc_reset_slot(SLOT_SYS)
            self._rpc_prefill(SLOT_SYS, self.sys_prefix_ids)
            self._rpc_reset_slot(SLOT_SYS_REPLY)
            self._rpc_prefill(SLOT_SYS_REPLY, self.sys_reply_prefix_ids)
            torch.cuda.synchronize(self.device)
            slots_reprefilled = True

        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[HotReload] Applied policy version={new_cfg.get('version')} hash={new_hash} src={new_src} "
            f"(SLOT_SYS={len(self.sys_prefix_ids)} tok, reprefilled={slots_reprefilled}) in {dt_ms:.1f} ms",
            flush=True,
        )
        return {
            "reloaded": True,
            "slots_reprefilled": slots_reprefilled,
            "policy_version": str(new_cfg.get("version") or ""),
            "policy_hash": new_hash,
            "policy_source": new_src,
            "sys_tokens_single_tool": len(self.sys_prefix_ids),
            "sys_tokens_with_reply": len(self.sys_reply_prefix_ids),
            "elapsed_ms": round(dt_ms, 2),
        }

    @torch.no_grad()
    def maybe_auto_hot_reload_from_disk(
        self, *, min_interval_sec: float = 0.5
    ) -> Optional[Dict[str, Any]]:
        now_m = time.monotonic()
        if (now_m - float(getattr(self, "_last_hot_stat_check_mono", 0.0))) < min_interval_sec:
            return None
        self._last_hot_stat_check_mono = now_m
        cur_mtimes = self._collect_hot_file_mtimes()
        if cur_mtimes == getattr(self, "_watched_hot_mtimes", {}):
            return None
        return self.reload_hot_prompts_and_policy(force=True)

    def _get_sys_slot_and_len(self, d_sess: Optional[DuplexGUISessionTP2] = None) -> Tuple[int, int]:
        if d_sess is not None and bool(getattr(d_sess, "enable_reply_tool", False)):
            return SLOT_SYS_REPLY, len(self.sys_reply_prefix_ids)
        return SLOT_SYS, len(self.sys_prefix_ids)

    def _get_turn0_tail(self, d_sess: DuplexGUISessionTP2) -> List[int]:
        """Return Turn-0 `u_prompt_tail` token IDs; supports single-tool (`enable_reply_tool=False`) and `enable_audio_cap`."""
        if self.protocol == "v2":
            return self.u_prompt_tail
        ac_on = bool(getattr(d_sess, "enable_audio_cap", False)) if self.protocol == "v3" else True
        if bool(getattr(d_sess, "enable_reply_tool", False)):
            return self.u_prompt_tail_reply_mode if ac_on else self.u_prompt_tail
        if ac_on and getattr(self, "u_prompt_tail_audio_cap_single", None):
            return self.u_prompt_tail_audio_cap_single
        return self.u_prompt_tail

    def _get_mid_user_hdr_and_tail(self, d_sess: DuplexGUISessionTP2) -> Tuple[List[int], List[int]]:
        """Return `(u_hdr_ids, u_tail_with_im_end_ids)` wrapping mid-task / follow-up User `<N>` audio."""
        if self.protocol == "v3":
            hdr_v3 = (
                list(self.mid_user_hdr_v3_override)
                if getattr(self, "mid_user_hdr_v3_override", None)
                else list(self.im_start_user)
            )
            if bool(getattr(d_sess, "enable_audio_cap", False)):
                if bool(getattr(d_sess, "enable_reply_tool", False)):
                    return hdr_v3, (self.mid_user_tail_reply_mode + self.im_end_nl)
                if getattr(self, "mid_user_tail_audio_cap_single", None):
                    return hdr_v3, (self.mid_user_tail_audio_cap_single + self.im_end_nl)
            if getattr(self, "mid_user_tail_v3_override", None):
                return hdr_v3, (self.mid_user_tail_v3_override + self.im_end_nl)
            return hdr_v3, self.im_end_nl
        if self.protocol == "v2":
            if bool(getattr(d_sess, "enable_reply_tool", False)):
                return self.mid_user_hdr_v2, (self.mid_user_tail_v2_reply + self.im_end_nl)
            return self.mid_user_hdr_v2, (self.mid_user_tail_v2_cu + self.im_end_nl)
        if bool(getattr(d_sess, "enable_reply_tool", False)):
            return self.im_start_user_reply_mode, (self.mid_user_tail_reply_mode + self.im_end_nl)
        return self.im_start_user_latest_instr, (self.mid_user_tail_latest_instr + self.im_end_nl)

    # Lockstep TP=2 Rank-0 <-> Rank-1 RPC Primitives

    @torch.no_grad()
    def run_worker_daemon_rank1(self) -> None:
        """Tight zero-GIL NCCL worker loop executed on all non-zero TP ranks (`1 .. tp_size - 1`)."""
        assert self.tp_rank > 0
        dev = self.device
        while True:
            dist.broadcast(self._cmd_buf, src=0, group=self.tp_group)
            cmd = int(self._cmd_buf[0].item())
            if cmd == CMD_SHUTDOWN:
                break
            elif cmd == CMD_CLONE_SLOT:
                src_s = int(self._cmd_buf[1].item())
                dst_s = int(self._cmd_buf[2].item())
                self.engine.clone_slot(src_s, dst_s)
            elif cmd == CMD_RESET_SLOT:
                s_id = int(self._cmd_buf[1].item())
                self.engine.reset_slot(s_id)
            elif cmd == CMD_PREFILL_SMALL_LIVE:
                n_tok = int(self._cmd_buf[1].item())
                toks = self._cmd_buf[8 : 8 + n_tok].tolist()
                self.engine.prefill_small_live_graphed(toks)
            elif cmd == CMD_PREFILL_FULL:
                slot_id = int(self._cmd_buf[1].item())
                T_c = int(self._cmd_buf[2].item())
                n_vis = int(self._cmd_buf[3].item())
                n_grids = int(self._cmd_buf[4].item())
                c_aud = int(self._cmd_buf[5].item())

                ids_buf = torch.empty((T_c,), device=dev, dtype=torch.long)
                dist.broadcast(ids_buf, src=0, group=self.tp_group)
                chunk_ids = ids_buf.tolist()

                vis_emb = None
                if n_vis > 0:
                    vis_d = int(getattr(self.engine, "dL", 5120))
                    vis_emb = torch.empty((n_vis, vis_d), device=dev, dtype=torch.bfloat16)
                    dist.broadcast(vis_emb, src=0, group=self.tp_group)

                grids: List[Tuple[int, int, int]] = []
                if n_grids > 0:
                    g_buf = torch.empty((n_grids, 3), device=dev, dtype=torch.long)
                    dist.broadcast(g_buf, src=0, group=self.tp_group)
                    grids = [(int(r[0]), int(r[1]), int(r[2])) for r in g_buf.tolist()]

                a_feats = None
                a_src = None
                if c_aud > 0:
                    has_ac_bp = int(self._cmd_buf[6].item()) == 1
                    af_pack = torch.empty(
                        (self.n_stations, c_aud, 13056), device=dev, dtype=torch.bfloat16
                    )
                    a_src = torch.empty((T_c,), device=dev, dtype=torch.long)
                    dist.broadcast(af_pack, src=0, group=self.tp_group)
                    dist.broadcast(a_src, src=0, group=self.tp_group)
                    a_feats = AudioStationFeatsList(
                        [
                            (
                                af_pack[si, :, :2304],
                                af_pack[si, :, 2304:4608],
                                af_pack[si, :, 4608:6912],
                                af_pack[si, :, 6912:],
                            )
                            for si in range(self.n_stations)
                        ]
                    )
                    if has_ac_bp:
                        ac_bp_dim = int(self._cmd_buf[7].item()) or 7168
                        ac_bp_recv = torch.empty((c_aud, ac_bp_dim), device=dev, dtype=torch.bfloat16)
                        dist.broadcast(ac_bp_recv, src=0, group=self.tp_group)
                        a_feats.ac_bypass = ac_bp_recv

                self.engine.prefill_chunk(
                    slot_id,
                    chunk_ids,
                    vis_embeds=vis_emb,
                    grids=grids,
                    a_station_feats=a_feats,
                    a_src_1d=a_src,
                )
            elif cmd == CMD_DECODE_SPEC:
                max_new = int(self._cmd_buf[1].item())
                im_end = int(self._cmd_buf[2].item())
                tc_close = int(self._cmd_buf[3].item())
                temp_f = float(self._cmd_buf[4].item()) / 1_000_000.0
                r_seed = int(self._cmd_buf[5].item())
                t1_ref = bool(int(self._cmd_buf[6].item()) == 1)
                th_close = int(self._cmd_buf[7].item())
                th_cap = int(self._cmd_buf[8].item())
                self.engine.decode_live_speculative(
                    max_new_tokens=max_new,
                    im_end_id=im_end,
                    tc_close_id=tc_close,
                    temperature=temp_f,
                    rng_seed=r_seed,
                    t1_reference=t1_ref,
                    think_close_id=th_close,
                    think_budget_cap=th_cap,
                )
            elif cmd == CMD_SNAP_LIVE_RECURRENT:
                self.engine.snapshot_live_recurrent_state()
            elif cmd == CMD_RESTORE_LIVE_RECURRENT:
                self.engine.restore_live_recurrent_state()
            elif cmd == CMD_SAMPLE_ALLOWED_ACTION:
                temp_f = float(self._cmd_buf[1].item()) / 1_000_000.0
                r_seed = int(self._cmd_buf[2].item())
                self.engine.sample_live_next_token_masked(
                    self._allowed_nowait_action_mask_local,
                    temperature=temp_f,
                    rng_seed=r_seed,
                )

    @torch.no_grad()
    def shutdown_workers(self) -> None:
        if self.tp_rank == 0:
            self._cmd_buf.zero_()
            self._cmd_buf[0] = CMD_SHUTDOWN
            dist.broadcast(self._cmd_buf, src=0, group=self.tp_group)

    @torch.no_grad()
    def _rpc_clone_slot(self, src_slot: int, dst_slot: int) -> None:
        self._cmd_buf.zero_()
        self._cmd_buf[0] = CMD_CLONE_SLOT
        self._cmd_buf[1] = src_slot
        self._cmd_buf[2] = dst_slot
        dist.broadcast(self._cmd_buf, src=0, group=self.tp_group)
        self.engine.clone_slot(src_slot, dst_slot)

    @torch.no_grad()
    def _rpc_reset_slot(self, slot_id: int) -> None:
        self._cmd_buf.zero_()
        self._cmd_buf[0] = CMD_RESET_SLOT
        self._cmd_buf[1] = slot_id
        dist.broadcast(self._cmd_buf, src=0, group=self.tp_group)
        self.engine.reset_slot(slot_id)

    @torch.no_grad()
    def _rpc_snapshot_live_recurrent(self) -> None:
        self._cmd_buf.zero_()
        self._cmd_buf[0] = CMD_SNAP_LIVE_RECURRENT
        dist.broadcast(self._cmd_buf, src=0, group=self.tp_group)
        self.engine.snapshot_live_recurrent_state()

    @torch.no_grad()
    def _rpc_restore_live_recurrent(self) -> bool:
        self._cmd_buf.zero_()
        self._cmd_buf[0] = CMD_RESTORE_LIVE_RECURRENT
        dist.broadcast(self._cmd_buf, src=0, group=self.tp_group)
        return self.engine.restore_live_recurrent_state()

    @torch.no_grad()
    def _rpc_sample_allowed_nowait_action(self, *, temperature: float = 0.0, rng_seed: int = 0) -> int:
        self._cmd_buf.zero_()
        self._cmd_buf[0] = CMD_SAMPLE_ALLOWED_ACTION
        self._cmd_buf[1] = int(round(max(0.0, float(temperature)) * 1_000_000.0))
        self._cmd_buf[2] = int(rng_seed)
        dist.broadcast(self._cmd_buf, src=0, group=self.tp_group)
        return self.engine.sample_live_next_token_masked(
            self._allowed_nowait_action_mask_local,
            temperature=temperature,
            rng_seed=rng_seed,
        )

    @torch.no_grad()
    def _ensure_sys_slots_for_wait_mode(
        self,
        disable_wait: bool,
        thinking_mode: Optional[str] = None,
        thinking_effort: Optional[str] = None,
        enable_audio_cap: Optional[bool] = None,
        lang: Optional[str] = None,
    ) -> bool:
        """Hot-swap pre-cached `SLOT_SYS` and `SLOT_SYS_REPLY` across `(disable_wait, effort in {off,low,high}, enable_audio_cap, lang)`!"""
        dw = bool(disable_wait)
        th = (
            (str(thinking_mode) == "thinking") if thinking_mode is not None else self._cached_sys_thinking
        )
        eff_raw = str(thinking_effort or getattr(self, "_cached_sys_effort", "low")).strip().lower()
        if eff_raw in ("high", "xhigh"):
            eff_norm = "high"
        else:
            eff_norm = "low"
        prev_eff = getattr(self, "_cached_sys_effort", "low")
        prev_ac = bool(getattr(self, "_cached_sys_audio_cap", False))
        prev_lg = str(getattr(self, "_cached_sys_lang", "zh"))
        ac = prev_ac if enable_audio_cap is None else bool(enable_audio_cap)
        lg = prev_lg if not lang else ("en" if str(lang).strip().lower().startswith("en") else "zh")
        has_th_map = True
        if (
            dw == self._cached_sys_disable_wait
            and (not has_th_map or th == self._cached_sys_thinking)
            and ((not th) or eff_norm == prev_eff)
            and (ac == prev_ac and lg == prev_lg)
        ):
            return False
        self._cached_sys_disable_wait = dw
        self._cached_sys_thinking = th
        self._cached_sys_effort = eff_norm
        self._cached_sys_audio_cap = ac
        self._cached_sys_lang = lg
        if hasattr(self, "_qwen4_sys_Maps"):
            q4_eff = eff_norm if th else "off"
            src_map = self._qwen4_sys_Maps[(q4_eff, ac, lg)]
        elif has_th_map and th:
            if (eff_norm == "high") and hasattr(self, "sys_prefix_ids_map_thinking_high"):
                src_map = self.sys_prefix_ids_map_thinking_high
            else:
                src_map = self.sys_prefix_ids_map_thinking
        else:
            src_map = self.sys_prefix_ids_map
        self.sys_prefix_ids = src_map[(False, dw)]
        self.sys_reply_prefix_ids = src_map[(True, dw)]
        self._rpc_reset_slot(SLOT_SYS)
        self._rpc_prefill(SLOT_SYS, self.sys_prefix_ids)
        self._rpc_reset_slot(SLOT_SYS_REPLY)
        self._rpc_prefill(SLOT_SYS_REPLY, self.sys_reply_prefix_ids)
        torch.cuda.synchronize(self.device)
        return True

    @torch.no_grad()
    def _rpc_prefill(
        self,
        slot_id: int,
        chunk_ids: Sequence[int],
        *,
        vis_embeds: Optional[torch.Tensor] = None,
        grids: Sequence[Tuple[int, int, int]] = (),
        a_station_feats: Optional[
            List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
        ] = None,
        a_src_1d: Optional[torch.Tensor] = None,
    ) -> None:
        T_c = len(chunk_ids)
        if T_c == 0:
            return
        meta = self.engine.arena_meta[slot_id]
        # Ultra-fast 1-packet path for `hdr_step` (8 tokens) & `commit_seq` (3-4 tokens) on `SLOT_LIVE`!
        if (
            slot_id == SLOT_LIVE
            and meta.has_pending_mtp
            and 1 <= T_c <= 16
            and vis_embeds is None
            and not grids
            and a_station_feats is None
            and all(t >= 0 and t != self.image_token_id for t in chunk_ids)
            and max(meta.computed_len, meta.mrope_pos) + T_c + 8 < self.engine.max_seq_len
        ):
            self._cmd_buf.zero_()
            self._cmd_buf[0] = CMD_PREFILL_SMALL_LIVE
            self._cmd_buf[1] = T_c
            for i, tid in enumerate(chunk_ids):
                self._cmd_buf[8 + i] = int(tid)
            dist.broadcast(self._cmd_buf, src=0, group=self.tp_group)
            self.engine.prefill_small_live_graphed(chunk_ids)
            return

        n_vis = int(vis_embeds.shape[0]) if (vis_embeds is not None and vis_embeds.numel() > 0) else 0
        n_grids = len(grids)
        c_aud = int(a_station_feats[0][0].shape[0]) if a_station_feats is not None else 0
        ac_bp = getattr(a_station_feats, "ac_bypass", None) if c_aud > 0 else None
        has_ac_bp = ac_bp is not None and ac_bp.numel() > 0

        self._cmd_buf.zero_()
        self._cmd_buf[0] = CMD_PREFILL_FULL
        self._cmd_buf[1] = slot_id
        self._cmd_buf[2] = T_c
        self._cmd_buf[3] = n_vis
        self._cmd_buf[4] = n_grids
        self._cmd_buf[5] = c_aud
        self._cmd_buf[6] = 1 if has_ac_bp else 0
        self._cmd_buf[7] = int(ac_bp.shape[-1]) if (has_ac_bp and ac_bp is not None) else 0
        dist.broadcast(self._cmd_buf, src=0, group=self.tp_group)

        ids_buf = torch.tensor(list(chunk_ids), device=self.device, dtype=torch.long)
        dist.broadcast(ids_buf, src=0, group=self.tp_group)

        if n_vis > 0:
            assert vis_embeds is not None
            ve = vis_embeds.to(device=self.device, dtype=torch.bfloat16).contiguous()
            dist.broadcast(ve, src=0, group=self.tp_group)
        else:
            ve = None

        if n_grids > 0:
            g_buf = torch.tensor(list(grids), device=self.device, dtype=torch.long)
            dist.broadcast(g_buf, src=0, group=self.tp_group)

        if c_aud > 0:
            assert a_station_feats is not None and a_src_1d is not None
            af_pack = (
                torch.stack(
                    [torch.cat([na, aa, n2a, mida], dim=-1) for (na, aa, n2a, mida) in a_station_feats],
                    dim=0,
                )
                .to(device=self.device, dtype=torch.bfloat16)
                .contiguous()
            )
            a_src_c = a_src_1d.to(device=self.device, dtype=torch.long).contiguous()
            dist.broadcast(af_pack, src=0, group=self.tp_group)
            dist.broadcast(a_src_c, src=0, group=self.tp_group)
            if has_ac_bp:
                assert ac_bp is not None
                ac_bp_c = ac_bp.to(device=self.device, dtype=torch.bfloat16).contiguous()
                dist.broadcast(ac_bp_c, src=0, group=self.tp_group)
        else:
            a_src_c = None

        self.engine.prefill_chunk(
            slot_id,
            chunk_ids,
            vis_embeds=ve,
            grids=grids,
            a_station_feats=a_station_feats,
            a_src_1d=a_src_c,
        )

    @torch.no_grad()
    def _rpc_decode_speculative(
        self,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        rng_seed: int = 0,
        stop_tok_id: Optional[int] = None,
        t1_reference: bool = False,
        think_close_id: int = -1,
        think_budget_cap: int = 0,
    ) -> Tuple[List[int], bool, Dict[str, Any], float]:
        eff_temp = max(0.0, float(temperature))
        eff_seed = int(rng_seed) if rng_seed else (int(time.time_ns()) & 0x3FFFFFFF)
        eff_stop = int(stop_tok_id) if stop_tok_id is not None else int(self.tool_call_close_id)
        eff_th_close = int(think_close_id)
        eff_th_cap = int(think_budget_cap)
        self._cmd_buf.zero_()
        self._cmd_buf[0] = CMD_DECODE_SPEC
        self._cmd_buf[1] = max_new_tokens
        self._cmd_buf[2] = self.im_end_id
        self._cmd_buf[3] = eff_stop
        self._cmd_buf[4] = int(round(eff_temp * 1_000_000.0))
        self._cmd_buf[5] = eff_seed
        self._cmd_buf[6] = 1 if t1_reference else 0
        self._cmd_buf[7] = eff_th_close
        self._cmd_buf[8] = eff_th_cap
        torch.cuda.synchronize(self.device)
        t_dec0 = time.perf_counter()
        dist.broadcast(self._cmd_buf, src=0, group=self.tp_group)
        gen_ids, stopped_on_tc, stats = self.engine.decode_live_speculative(
            max_new_tokens=max_new_tokens,
            im_end_id=self.im_end_id,
            tc_close_id=eff_stop,
            temperature=eff_temp,
            rng_seed=eff_seed,
            t1_reference=t1_reference,
            think_close_id=eff_th_close,
            think_budget_cap=eff_th_cap,
        )
        torch.cuda.synchronize(self.device)
        pure_dec_ms = (time.perf_counter() - t_dec0) * 1000.0
        return gen_ids, stopped_on_tc, stats, pure_dec_ms

    @torch.no_grad()
    def encode_spoken_audio_hear_tower(
        self,
        wav16: np.ndarray,
        *,
        lang: str = "en",
        force_chunks: Optional[int] = None,
    ) -> Dict[str, Any]:
        assert self.tp_rank == 0
        h_dev = getattr(self, "hearing_device", self.device)
        C_i = (
            int(force_chunks)
            if (force_chunks is not None and int(force_chunks) > 0)
            else max(1, estimate_au_chunks(int(wav16.size)))
        )
        with torch.cuda.device(h_dev):
            aut_out_3f, aut_16_taps = self.q3_aut.forward_streaming_causal([wav16], [C_i], self.q3_mel_fe)
            if self.q3_thinker24 is not None:
                th_16_taps = self.q3_thinker24.forward_packed_audio(aut_out_3f, [C_i])
            else:
                th_16_taps = None
            torch.cuda.synchronize(h_dev)
        cam_chunks = self.cam_ext.extract_chunk_240ms_512x2([wav16], [C_i]).to(self.device)
        aut_3f_d0 = aut_out_3f.to(self.device)
        aut_taps_d0 = [t.to(self.device) for t in aut_16_taps]
        th_taps_d0 = [t.to(self.device) for t in th_16_taps] if th_16_taps is not None else None
        a_station_feats, dup_out = self.bridges.build_station_feats_and_duplex(  # type: ignore[operator]
            aut_out_3f=aut_3f_d0,
            aut_16_taps=aut_taps_d0,
            thinker_16_taps=th_taps_d0,
            cam_chunks=cam_chunks,
            chunk_counts=[C_i],
            grad_ckpt=False,
        )
        gate_probs = F.softmax(dup_out["gate_a_logits"].float(), dim=-1)[:, 1]
        way4_probs = F.softmax(dup_out["duplex_4way_logits"].float(), dim=-1)[-1]
        return {
            "n_chunks": C_i,
            "a_station_feats": a_station_feats,
            "cam_chunks": cam_chunks,
            "gate_end_prob": round(float(gate_probs[-1].item()), 4),
            "non_speech_prob": round(float(way4_probs[2].item()), 4),
            "barge_in_prob": round(float(way4_probs[3].item()), 4),
            "gate_probs_1d": gate_probs.detach(),
            "dup_out": dup_out,
        }

    def create_session(
        self,
        *,
        session_id: Optional[str] = None,
        screen_w: int = 1920,
        screen_h: int = 1080,
        image_max: int = 24,
        fold_size: int = 16,
        temperature: float = 0.0,
        thinking_mode: Optional[str] = None,
        thinking_effort: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        enable_reply_tool: bool = False,
        disable_wait_tool: bool = False,
        enable_audio_cap: bool = False,
        lang: str = "zh",
        compress_threshold_ratio: float = 0.80,
        keep_recent_tool_rounds: int = 20,
    ) -> DuplexGUISessionTP2:
        def_mode = "thinking" if self.protocol == "v2" else "non-thinking"
        eff_m_init = str(thinking_mode if thinking_mode is not None else def_mode)
        def_eff = "medium" if self.protocol == "v2" else "low"
        eff_e_init = str(thinking_effort if thinking_effort is not None else def_eff)

        self._ensure_sys_slots_for_wait_mode(
            bool(disable_wait_tool),
            thinking_mode=eff_m_init,
            thinking_effort=eff_e_init,
            enable_audio_cap=bool(enable_audio_cap),
            lang=str(lang or "zh"),
        )
        sid = session_id or f"skydive_tp2_{uuid.uuid4().hex[:8]}"
        def_bud = 200 if self.protocol == "v2" else 100
        self.active_session = DuplexGUISessionTP2(
            session_id=sid,
            screen_w=screen_w,
            screen_h=screen_h,
            image_max=image_max,
            fold_size=fold_size,
            temperature=float(temperature),
            thinking_mode=str(thinking_mode if thinking_mode is not None else def_mode),
            thinking_effort=str(thinking_effort if thinking_effort is not None else def_eff),
            thinking_budget=int(thinking_budget if thinking_budget is not None else def_bud),
            enable_reply_tool=bool(enable_reply_tool),
            disable_wait_tool=bool(disable_wait_tool),
            enable_audio_cap=bool(enable_audio_cap),
            lang=str(lang or "zh"),
            compress_threshold_ratio=float(compress_threshold_ratio),
            keep_recent_tool_rounds=int(keep_recent_tool_rounds),
        )
        return self.active_session

    @torch.no_grad()
    def pre_encode_screen_while_listening(
        self,
        session_id: str,
        screenshot: Image.Image | str | Path | bytes,
    ) -> float:
        d_sess = self.active_session
        if d_sess is None or d_sess.session_id != session_id:
            d_sess = self.create_session(session_id=session_id)
        im = decode_pil_image(screenshot)
        d_sess.screen_w, d_sess.screen_h = im.size

        setattr(
            d_sess, "_last_thumb_u8", np.asarray(im.resize((160, 90), Image.BILINEAR), dtype=np.int16)
        )

        t0 = time.perf_counter()
        p_np, g_thw = self._patchify_pil_image(im, high_res=False)
        vis_emb, _ = self._encode_patches_vit([p_np], [g_thw])

        sys_slot, _ = self._get_sys_slot_and_len(d_sess)
        self._rpc_clone_slot(sys_slot, SLOT_PRE_SCREEN)
        chunk_ids = (
            self.im_start_user + self._vision_span_ids(g_thw, is_user_turn0=True) + self.u_prompt_head
        )
        self._rpc_prefill(SLOT_PRE_SCREEN, chunk_ids, vis_embeds=vis_emb, grids=[g_thw])
        torch.cuda.synchronize(self.device)
        d_sess.has_pre_screen = True
        return (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def _concat_audio_station_feats_list(feats_list: List[Any]) -> Any:
        if not feats_list:
            return None
        if len(feats_list) == 1:
            return feats_list[0]
        n_st = len(feats_list[0])
        out = AudioStationFeatsList()
        for si in range(n_st):
            out.append(
                (
                    torch.cat([f[si][0] for f in feats_list], dim=0),
                    torch.cat([f[si][1] for f in feats_list], dim=0),
                    torch.cat([f[si][2] for f in feats_list], dim=0),
                    torch.cat([f[si][3] for f in feats_list], dim=0),
                )
            )
        bps = [getattr(f, "ac_bypass", None) for f in feats_list]
        if all(bp is not None and bp.numel() > 0 for bp in bps):
            out.ac_bypass = torch.cat(bps, dim=0)  # type: ignore[arg-type]
        return out

    @torch.no_grad()
    def _prefill_history_slice_packed(
        self,
        d_sess: DuplexGUISessionTP2,
        dst_slot: int,
        slice_items: Sequence[HistoryStepItem],
        *,
        fold_id_set: Optional[set[int]] = None,
    ) -> None:
        """Pack any chronological mix of `asst`, `tool_image` (collapsed or active cached-ViT), `tool_text`,
        and multiple `mid_user_audio` turns into ONE single 40-layer `_rpc_prefill` pass!"""
        if not slice_items:
            return
        all_ids: List[int] = []
        all_vis: List[torch.Tensor] = []
        all_grids: List[Tuple[int, int, int]] = []
        all_afeats: List[Any] = []
        all_asrc: List[int] = []
        c_cursor = 0

        def _append_non_audio(ids_seq: Sequence[int]) -> None:
            n = len(ids_seq)
            if n > 0:
                all_ids.extend(ids_seq)
                all_asrc.extend((-1,) * n)

        for item in slice_items:
            if item.kind == "asst" and item.asst_full_ids:
                if item.asst_includes_hdr:
                    _append_non_audio(item.asst_full_ids)
                else:
                    _append_non_audio(self.asst_empty_think_hdr + item.asst_full_ids)
            elif item.kind == "tool_image":
                if item.image_collapsed or (fold_id_set is not None and id(item) in fold_id_set):
                    _append_non_audio(self.tr_collapsed)
                else:
                    assert item.image_grid_thw is not None
                    tr_pref = list(getattr(item, "_tr_prefix_ids", None) or [])
                    tr_suf = list(getattr(item, "_tr_suffix_ids", None) or [])
                    _append_non_audio(
                        self.tr_open
                        + tr_pref
                        + self._vision_span_ids(item.image_grid_thw, is_user_turn0=False)
                        + tr_suf
                        + self.tr_close
                    )
                    c_emb = getattr(item, "_cached_vis_emb", None)
                    if c_emb is None:
                        assert item.image_patches is not None
                        c_emb, _ = self._encode_patches_vit([item.image_patches], [item.image_grid_thw])
                        setattr(item, "_cached_vis_emb", c_emb)
                    all_vis.append(c_emb)
                    all_grids.append(item.image_grid_thw)
            elif item.kind == "tool_text" and item.text_ids:
                _append_non_audio(item.text_ids)
            elif item.kind == "mid_user_audio" and item.audio_a_feats is not None:
                c_m = int(item.audio_n_chunks)
                u_hdr, u_tail = self._get_mid_user_hdr_and_tail(d_sess)
                _append_non_audio(u_hdr)
                if c_m > 0:
                    c_actual = min(c_m, int(item.audio_a_feats[0][0].shape[0]))
                    all_ids.extend((SLOT_NEUTRAL,) * c_actual)
                    all_asrc.extend(range(c_cursor, c_cursor + c_actual))
                    all_afeats.append(item.audio_a_feats)
                    c_cursor += int(item.audio_a_feats[0][0].shape[0])
                _append_non_audio(u_tail)

        if not all_ids:
            return
        v_emb = torch.cat(all_vis, dim=0) if all_vis else None
        if all_afeats:
            af_cat = self._concat_audio_station_feats_list(all_afeats)
            a_src_t = torch.tensor(all_asrc, device=self.device, dtype=torch.long)
            self._rpc_prefill(
                dst_slot,
                all_ids,
                vis_embeds=v_emb,
                grids=all_grids,
                a_station_feats=af_cat,
                a_src_1d=a_src_t,
            )
        else:
            self._rpc_prefill(dst_slot, all_ids, vis_embeds=v_emb, grids=all_grids)

    @torch.no_grad()
    def _maybe_fold_distant_images(self, d_sess: DuplexGUISessionTP2) -> bool:
        if (1 + d_sess.active_uncollapsed_tool_images) <= d_sess.image_max:
            return False

        uncollapsed_items = [
            item
            for item in d_sess.history_items
            if item.kind == "tool_image" and not item.image_collapsed
        ]
        keep_recent = max(1, min(2, len(uncollapsed_items)))
        fold_candidates = uncollapsed_items[:-keep_recent] if len(uncollapsed_items) > keep_recent else []
        if not fold_candidates:
            return False

        folded_now = 0
        for item in fold_candidates:
            item.image_collapsed = True
            item.image_patches = None
            setattr(item, "_cached_vis_emb", None)
            folded_now += 1
            d_sess.active_uncollapsed_tool_images -= 1
            d_sess.total_folded_images += 1
            if folded_now >= d_sess.fold_size:
                break
        if folded_now == 0:
            return False

        # Single-pass O(1) Progressive Visual Folding from `SLOT_FOLDED_ANCHOR` -> `SLOT_LIVE`!
        # (`SLOT_FOLDED_ANCHOR` advancement is deferred to post-response `flush_pending_session_commit`!)
        first_uncollapsed_idx = len(d_sess.history_items)
        for idx_it, it_chk in enumerate(d_sess.history_items):
            if it_chk.kind == "tool_image" and not it_chk.image_collapsed:
                first_uncollapsed_idx = idx_it
                break

        anchor_idx = int(getattr(d_sess, "_folded_anchor_idx", 0))
        if anchor_idx < 0 or anchor_idx > first_uncollapsed_idx:
            anchor_idx = 0
            setattr(d_sess, "_folded_anchor_idx", 0)
        base_slot = SLOT_FOLDED_ANCHOR if anchor_idx > 0 else SLOT_TURN0_ANCHOR
        self._rpc_clone_slot(base_slot, SLOT_LIVE)
        self._prefill_history_slice_packed(d_sess, SLOT_LIVE, d_sess.history_items[anchor_idx:])
        return True

    @torch.no_grad()
    def _decode_tp2_assistant_turn(
        self,
        d_sess: DuplexGUISessionTP2,
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> Tuple[str, List[int], bool, int, float, Dict[str, Any], str, int]:

        end_seq = list(self.asst_turn_end_ids)
        if str(d_sess.thinking_mode) != "thinking":
            self._rpc_prefill(SLOT_LIVE, self.asst_empty_think_hdr)
            gen_ids, stopped_on_tc, spec_stats, pure_dec_ms = self._rpc_decode_speculative(
                max_new_tokens, temperature=temperature, stop_tok_id=self.tool_call_close_id
            )
            if stopped_on_tc and gen_ids:
                commit_seq = ([self.tool_call_close_id]) + end_seq
            elif len(gen_ids) >= max_new_tokens and len(gen_ids) > 0:
                commit_seq = [gen_ids[-1]] + end_seq
            else:
                commit_seq = end_seq
            self._rpc_prefill(SLOT_LIVE, commit_seq)
            reply_txt = self._decode_and_normalize_asst_output(gen_ids)
            body_ids = list(gen_ids) + end_seq
            setattr(d_sess, "_last_tp2_body_ids", body_ids)
            full_ids = self.asst_empty_think_hdr + body_ids
            return reply_txt, full_ids, True, len(gen_ids), pure_dec_ms, spec_stats, "", 0

        eff_max_act = max(256, int(max_new_tokens))
        cap_th = max(16, int(d_sess.thinking_budget))
        self._rpc_prefill(SLOT_LIVE, self.asst_think_hdr_medium)
        u_cap = cap_th + eff_max_act
        u_ids, stopped_on_tc, st_u, dec_u_ms = self._rpc_decode_speculative(
            u_cap,
            temperature=temperature,
            stop_tok_id=self.tool_call_close_id,
            think_close_id=int(self.think_close_id),
            think_budget_cap=int(cap_th),
        )
        if self.think_close_id in u_ids:
            tc_pos = u_ids.index(self.think_close_id)
            clean_th_ids = u_ids[:tc_pos]
            post_end = tc_pos + 1
            while (
                post_end < len(u_ids)
                and self.nl_ids
                and u_ids[post_end] == self.nl_ids[0]
                and (post_end - (tc_pos + 1)) < 2
            ):
                post_end += 1
            th_committed = list(u_ids[:post_end])
            act_ids = list(u_ids[post_end:])
            if stopped_on_tc and u_ids:
                commit_act = [self.tool_call_close_id] + end_seq
            elif len(u_ids) >= u_cap and u_ids:
                commit_act = [u_ids[-1]] + end_seq
            else:
                commit_act = end_seq
            self._rpc_prefill(SLOT_LIVE, commit_act)
            think_txt = self._decode_and_normalize_asst_output(clean_th_ids).strip()
            act_txt = self._decode_and_normalize_asst_output(act_ids)
            full_reply = f"<think>{think_txt}</think>{act_txt}"
            setattr(d_sess, "_last_tp2_body_ids", list(act_ids) + end_seq)
            full_ids = self.asst_think_hdr_medium + list(u_ids) + end_seq
            return full_reply, full_ids, True, len(u_ids), dec_u_ms, st_u, think_txt, len(clean_th_ids)
        # Budget cap hit without `</think>`: `SLOT_LIVE` already committed `u_ids[-1]`
        clean_th_ids = list(u_ids)
        close_seq = [self.think_close_id] + list(self.think_post_ids)
        th_committed = clean_th_ids + close_seq
        self._rpc_prefill(SLOT_LIVE, close_seq)
        act_ids, stopped_on_tc, st_act, dec_act_ms = self._rpc_decode_speculative(
            eff_max_act, temperature=temperature, stop_tok_id=self.tool_call_close_id
        )
        if stopped_on_tc and act_ids:
            commit_act = [self.tool_call_close_id] + end_seq
        elif len(act_ids) >= eff_max_act and len(act_ids) > 0:
            commit_act = [act_ids[-1]] + end_seq
        else:
            commit_act = end_seq
        self._rpc_prefill(SLOT_LIVE, commit_act)
        tot_vs = int(st_u.get("verify_steps", 0)) + int(st_act.get("verify_steps", 0))
        tot_dr = int(st_u.get("drafted", 0)) + int(st_act.get("drafted", 0))
        tot_ac = int(st_u.get("accepted", 0)) + int(st_act.get("accepted", 0))
        n_gen_tot = len(u_ids) + len(act_ids)
        comb_stats = {
            "verify_steps": tot_vs,
            "drafted": tot_dr,
            "accepted": tot_ac,
            "accept_rate": round(float(tot_ac) / float(max(1, tot_dr)), 4),
            "tokens_per_verify": round(float(n_gen_tot) / float(max(1, tot_vs)), 3),
        }
        think_txt = self._decode_and_normalize_asst_output(clean_th_ids).strip()
        act_txt = self._decode_and_normalize_asst_output(act_ids)
        full_reply = f"<think>{think_txt}</think>{act_txt}"
        setattr(d_sess, "_last_tp2_body_ids", list(act_ids) + end_seq)
        full_ids = self.asst_think_hdr_medium + th_committed + act_ids + end_seq
        return (
            full_reply,
            full_ids,
            True,
            n_gen_tot,
            (dec_u_ms + dec_act_ms),
            comb_stats,
            think_txt,
            len(clean_th_ids),
        )

    def _update_session_tracking_after_parse(
        self, d_sess: DuplexGUISessionTP2, parsed: Dict[str, Any]
    ) -> None:
        _args_p = parsed.get("arguments") or {}
        _act_p = str(parsed.get("action_type") or _args_p.get("action") or "").strip().lower()
        if (
            parsed.get("tool_name") == "reply"
            or bool(parsed.get("is_reply_tool", False))
            or (parsed.get("tool_name") == "computer_use" and _act_p == "reply")
        ):
            parsed["tool_name"] = "reply"
            parsed["is_reply_tool"] = True
            cont = bool(parsed.get("should_continue_gui", False)) or bool(
                getattr(d_sess, "_has_unfinished_gui_task", False)
                and bool((parsed.get("arguments") or {}).get("continue_previous_task", False))
            )
            setattr(d_sess, "_last_tool_was_reply", True)
            setattr(d_sess, "_last_reply_continue", cont)
            setattr(d_sess, "_last_action_mutating", False)
            return
        setattr(d_sess, "_last_tool_was_reply", False)
        setattr(d_sess, "_last_cu_schema_err", "")
        act = str(parsed.get("action_type") or "")
        if (
            parsed.get("has_tool_call")
            and act in ("left_click", "double_click", "triple_click", "mouse_move", "left_click_drag")
            and parsed.get("pixel_coordinate") is None
        ):
            setattr(
                d_sess,
                "_last_cu_schema_err",
                "\nNote: Invalid parameter 'coordinate' (expected [x, y] 2-integer array); action was not executed.",
            )
        if act == "terminate":
            setattr(d_sess, "_has_unfinished_gui_task", False)
            setattr(d_sess, "_last_action_mutating", False)
        elif parsed.get("has_tool_call") and act not in ("wait", "screenshot", "call_user"):
            setattr(d_sess, "_has_unfinished_gui_task", True)
            setattr(d_sess, "_last_action_mutating", True)
        else:
            setattr(d_sess, "_last_action_mutating", False)

    @torch.no_grad()
    def step(
        self,
        *,
        session_id: str,
        screenshot: Optional[Image.Image | str | Path | bytes] = None,
        audio_wav: Optional[str | Path | bytes | np.ndarray] = None,
        lang: str = "en",
        simulate_streaming_audio: bool = True,
        max_new_tokens: int = 512,
    ) -> Dict[str, Any]:
        d_sess = self.active_session
        if d_sess is None or d_sess.session_id != session_id:
            d_sess = self.create_session(session_id=session_id)
        t_wall_start = time.perf_counter()

        # CASE A: Turn 0 Initial Spoken Command + Desktop Screenshot

        if not d_sess.turn0_ready:
            assert audio_wav is not None
            w16 = load_wav_16k_mono(audio_wav)

            pre_screen_ms = 0.0
            if not d_sess.has_pre_screen:
                assert screenshot is not None
                pre_screen_ms = self.pre_encode_screen_while_listening(session_id, screenshot)
            self._rpc_clone_slot(SLOT_PRE_SCREEN, SLOT_LIVE)

            t_hear0 = time.perf_counter()
            hear = self.encode_spoken_audio_hear_tower(w16, lang=lang)
            torch.cuda.synchronize(self.device)
            hear_ms = (time.perf_counter() - t_hear0) * 1000.0

            c_main = int(hear["n_chunks"])
            a_feats = hear["a_station_feats"]
            t0_tail = self._get_turn0_tail(d_sess)

            if simulate_streaming_audio and c_main > 2:
                n_pre_eot = c_main - 1
                a_src_pre = torch.arange(0, n_pre_eot, device=self.device, dtype=torch.long)
                self._rpc_prefill(
                    SLOT_LIVE, [SLOT_NEUTRAL] * n_pre_eot, a_station_feats=a_feats, a_src_1d=a_src_pre
                )
                torch.cuda.synchronize(self.device)

                t_eot = time.perf_counter()
                tail_turn0 = [SLOT_NEUTRAL] + t0_tail + self.im_end_nl
                a_src_eot = torch.tensor(
                    [c_main - 1] + ([-1] * (len(t0_tail) + len(self.im_end_nl))),
                    device=self.device,
                    dtype=torch.long,
                )
                self._rpc_prefill(SLOT_LIVE, tail_turn0, a_station_feats=a_feats, a_src_1d=a_src_eot)
            else:
                torch.cuda.synchronize(self.device)
                t_eot = time.perf_counter()
                full_turn0 = ([SLOT_NEUTRAL] * c_main) + t0_tail + self.im_end_nl
                a_src_full = torch.tensor(
                    list(range(c_main)) + ([-1] * (len(t0_tail) + len(self.im_end_nl))),
                    device=self.device,
                    dtype=torch.long,
                )
                self._rpc_prefill(SLOT_LIVE, full_turn0, a_station_feats=a_feats, a_src_1d=a_src_full)

            self._rpc_clone_slot(SLOT_LIVE, SLOT_TURN0_ANCHOR)
            d_sess.turn0_ready = True

            reply_txt, full_ids, inc_hdr, n_gen, pure_dec_ms, spec_stats, think_txt, think_toks = (
                self._decode_tp2_assistant_turn(
                    d_sess, max_new_tokens=max_new_tokens, temperature=float(d_sess.temperature)
                )
            )
            t_tool_ready = time.perf_counter()
            post_speech_ms = (t_tool_ready - t_eot) * 1000.0

            b0_ids = getattr(d_sess, "_last_tp2_body_ids", None)
            has_th0 = bool(think_txt)
            d_sess.history_items.append(
                HistoryStepItem(
                    kind="asst",
                    asst_full_ids=(
                        full_ids if has_th0 else (list(b0_ids) if b0_ids is not None else full_ids)
                    ),
                    asst_includes_hdr=(inc_hdr if has_th0 else (b0_ids is None and inc_hdr)),
                    asst_body_ids=(list(b0_ids) if b0_ids is not None else None),
                )
            )
            d_sess.step_count += 1
            parsed = parse_qwen_tool_call(
                reply_txt,
                screen_w=d_sess.screen_w,
                screen_h=d_sess.screen_h,
                coord_space="norm1000",
            )
            self._update_session_tracking_after_parse(d_sess, parsed)
            return {
                "session_id": d_sess.session_id,
                "step": d_sess.step_count,
                "raw_output": reply_txt,
                "thinking_text": think_txt,
                "thinking_tokens": think_toks,
                "parsed": parsed,
                "gate_end_prob": hear["gate_end_prob"],
                "audio_chunks": c_main,
                "gen_tokens": n_gen,
                "pure_decode_ms": round(pure_dec_ms, 2),
                "pure_decode_tps": round(n_gen / max(1e-6, pure_dec_ms / 1000.0), 2),
                "post_speech_to_tool_call_ms": round(post_speech_ms, 1),
                "screen_prefill_ms": round(pre_screen_ms, 1),
                "cold_total_ms": round((time.perf_counter() - t_wall_start) * 1000.0, 1),
                "hear_tower_ms": round(hear_ms, 1),
                "folded_this_step": False,
                "total_folded_images": d_sess.total_folded_images,
                "screen_unchanged": False,
                "mtp_spec_stats": spec_stats,
            }

        # CASE B & C: Subsequent GUI Step (with optional Mid-Task Duplex Audio)

        folded_now = False
        screen_prefill_ms = 0.0
        screen_unchanged = False
        consec_unch = int(getattr(d_sess, "_consec_unchanged", 0))
        if screenshot is not None:
            t_sp0 = time.perf_counter()
            im_n = decode_pil_image(screenshot)
            d_sess.screen_w, d_sess.screen_h = im_n.size
            pn_np, gn_thw = self._patchify_pil_image(im_n, high_res=False)

            cur_thumb = np.asarray(im_n.resize((160, 90), Image.BILINEAR), dtype=np.int16)
            prev_thumb = getattr(d_sess, "_last_thumb_u8", None)
            setattr(d_sess, "_last_thumb_u8", cur_thumb)

            tr_pref_ids: List[int] = []
            tr_suf_ids: List[int] = []
            if getattr(d_sess, "_last_tool_was_reply", False):
                tr_pref_ids = (
                    list(self.tr_reply_continue_prefix)
                    if (audio_wav is None and getattr(d_sess, "_last_reply_continue", False))
                    else list(self.tr_reply_done_prefix)
                )
                setattr(d_sess, "_last_tool_was_reply", False)

            # Require max pixel diff < 4.0 across the window canvas so focusing an input box / placing a cursor
            # (which has max pixel diff >= 35) is NEVER misclassified as a failed dead click!
            is_dead_noop = False
            if prev_thumb is not None and prev_thumb.shape == cur_thumb.shape:
                abs_d = np.abs(cur_thumb[5:, :] - prev_thumb[5:, :])
                is_dead_noop = bool(float(abs_d.max()) < 4.0)

            last_schema_err_tp2 = str(getattr(d_sess, "_last_cu_schema_err", "") or "")
            if last_schema_err_tp2 and audio_wav is None:
                setattr(d_sess, "_last_cu_schema_err", "")
                screen_unchanged = True
                consec_unch += 1
                tr_suf_ids = self._tok_dt(last_schema_err_tp2)
            elif (
                self.protocol == "v2"
                and audio_wav is None
                and bool(getattr(d_sess, "_last_action_mutating", False))
                and is_dead_noop
            ):
                screen_unchanged = True
                consec_unch += 1
                tr_suf_ids = list(self.unchanged_note_ids)
            else:
                consec_unch = 0
            setattr(d_sess, "_consec_unchanged", consec_unch)

            it_img = HistoryStepItem(
                kind="tool_image",
                image_patches=pn_np,
                image_grid_thw=gn_thw,
                image_collapsed=False,
            )
            if tr_pref_ids:
                setattr(it_img, "_tr_prefix_ids", tr_pref_ids)
            if tr_suf_ids:
                setattr(it_img, "_tr_suffix_ids", tr_suf_ids)
            d_sess.history_items.append(it_img)
            d_sess.active_uncollapsed_tool_images += 1

            if (1 + d_sess.active_uncollapsed_tool_images) > d_sess.image_max:
                folded_now = self._maybe_fold_distant_images(d_sess)
            if not folded_now:
                vis_n, _ = self._encode_patches_vit([pn_np], [gn_thw])
                setattr(it_img, "_cached_vis_emb", vis_n)
                tr_blk = (
                    self.tr_open
                    + tr_pref_ids
                    + self._vision_span_ids(gn_thw, is_user_turn0=False)
                    + tr_suf_ids
                    + self.tr_close
                )
                self._rpc_prefill(SLOT_LIVE, tr_blk, vis_embeds=vis_n, grids=[gn_thw])
            torch.cuda.synchronize(self.device)
            screen_prefill_ms = (time.perf_counter() - t_sp0) * 1000.0

        gate_prob = None
        c_mid = 0
        hear_ms = 0.0
        if audio_wav is not None:
            setattr(d_sess, "_consec_unchanged", 0)
            consec_unch = 0
            w_mid = load_wav_16k_mono(audio_wav)
            th0 = time.perf_counter()
            hear_mid = self.encode_spoken_audio_hear_tower(w_mid, lang=lang)
            torch.cuda.synchronize(self.device)
            hear_ms = (time.perf_counter() - th0) * 1000.0

            c_mid = int(hear_mid["n_chunks"])
            af_mid = hear_mid["a_station_feats"]
            gate_prob = hear_mid["gate_end_prob"]
            to_strip_tp2 = [
                (idx_s, it_s)
                for idx_s, it_s in enumerate(d_sess.history_items)
                if it_s.kind == "asst" and it_s.asst_includes_hdr and it_s.asst_body_ids is not None
            ]
            if to_strip_tp2:
                min_s_idx = to_strip_tp2[0][0]
                for _, it_s in to_strip_tp2:
                    it_s.asst_full_ids = list(it_s.asst_body_ids)  # type: ignore[arg-type]
                    it_s.asst_includes_hdr = False
                anc_tp2 = int(getattr(d_sess, "_folded_anchor_idx", 0))
                if anc_tp2 < 0 or anc_tp2 > len(d_sess.history_items) or anc_tp2 > min_s_idx:
                    anc_tp2 = 0
                    setattr(d_sess, "_folded_anchor_idx", 0)
                    self._rpc_clone_slot(SLOT_TURN0_ANCHOR, SLOT_FOLDED_ANCHOR)
                base_tp2 = SLOT_FOLDED_ANCHOR if anc_tp2 > 0 else SLOT_TURN0_ANCHOR
                self._rpc_clone_slot(base_tp2, SLOT_LIVE)
                self._prefill_history_slice_packed(d_sess, SLOT_LIVE, d_sess.history_items[anc_tp2:])
            d_sess.history_items.append(
                HistoryStepItem(kind="mid_user_audio", audio_a_feats=af_mid, audio_n_chunks=c_mid)
            )
            u_hdr, u_tail = self._get_mid_user_hdr_and_tail(d_sess)

            if simulate_streaming_audio and c_mid > 2:
                pre_ids = u_hdr + ([SLOT_NEUTRAL] * (c_mid - 1))
                a_src_pre = torch.tensor(
                    [-1] * len(u_hdr) + list(range(c_mid - 1)),
                    device=self.device,
                    dtype=torch.long,
                )
                self._rpc_prefill(SLOT_LIVE, pre_ids, a_station_feats=af_mid, a_src_1d=a_src_pre)
                torch.cuda.synchronize(self.device)
                t_eot = time.perf_counter()
                eot_ids = [SLOT_NEUTRAL] + u_tail
                a_src_eot = torch.tensor(
                    [c_mid - 1] + [-1] * len(u_tail), device=self.device, dtype=torch.long
                )
                self._rpc_prefill(SLOT_LIVE, eot_ids, a_station_feats=af_mid, a_src_1d=a_src_eot)
            else:
                torch.cuda.synchronize(self.device)
                t_eot = time.perf_counter()
                m_ids = u_hdr + ([SLOT_NEUTRAL] * c_mid) + u_tail
                a_src_m = torch.tensor(
                    [-1] * len(u_hdr) + list(range(c_mid)) + [-1] * len(u_tail),
                    device=self.device,
                    dtype=torch.long,
                )
                self._rpc_prefill(SLOT_LIVE, m_ids, a_station_feats=af_mid, a_src_1d=a_src_m)
        else:
            t_eot = time.perf_counter()

        eff_temp = (
            max(float(d_sess.temperature), 0.35)
            if (self.protocol == "v2" and consec_unch >= 2)
            else float(d_sess.temperature)
        )
        reply_txt, full_ids, inc_hdr, n_gen, pure_dec_ms, spec_stats, think_txt, think_toks = (
            self._decode_tp2_assistant_turn(d_sess, max_new_tokens=max_new_tokens, temperature=eff_temp)
        )
        t_tool_ready = time.perf_counter()
        post_speech_ms = (t_tool_ready - t_eot) * 1000.0

        bn_ids = getattr(d_sess, "_last_tp2_body_ids", None)
        has_thn = bool(think_txt)
        d_sess.history_items.append(
            HistoryStepItem(
                kind="asst",
                asst_full_ids=(
                    full_ids if has_thn else (list(bn_ids) if bn_ids is not None else full_ids)
                ),
                asst_includes_hdr=(inc_hdr if has_thn else (bn_ids is None and inc_hdr)),
                asst_body_ids=(list(bn_ids) if bn_ids is not None else None),
            )
        )
        d_sess.step_count += 1
        parsed = parse_qwen_tool_call(
            reply_txt,
            screen_w=d_sess.screen_w,
            screen_h=d_sess.screen_h,
            coord_space="norm1000",
        )
        self._update_session_tracking_after_parse(d_sess, parsed)
        return {
            "session_id": d_sess.session_id,
            "step": d_sess.step_count,
            "raw_output": reply_txt,
            "thinking_text": think_txt,
            "thinking_tokens": think_toks,
            "parsed": parsed,
            "gate_end_prob": gate_prob,
            "audio_chunks": c_mid,
            "gen_tokens": n_gen,
            "pure_decode_ms": round(pure_dec_ms, 2),
            "pure_decode_tps": round(n_gen / max(1e-6, pure_dec_ms / 1000.0), 2),
            "post_speech_to_tool_call_ms": round(post_speech_ms, 1),
            "screen_prefill_ms": round(screen_prefill_ms, 1),
            "cold_total_ms": round((time.perf_counter() - t_wall_start) * 1000.0, 1),
            "hear_tower_ms": round(hear_ms, 1),
            "folded_this_step": folded_now,
            "total_folded_images": d_sess.total_folded_images,
            "screen_unchanged": screen_unchanged,
            "mtp_spec_stats": spec_stats,
        }

    def _get_or_populate_osworld_sys_slot(self, req_sys_sig: str, req_sys_text: Optional[str]) -> int:
        if req_sys_text is None:
            return SLOT_SYS
        for slot_id, sig in self._osworld_sys_slot_sigs.items():
            if sig == req_sys_sig and int(self.engine.arena_meta[slot_id].computed_len) > 0:
                if slot_id in self._osworld_sys_lru:
                    self._osworld_sys_lru.remove(slot_id)
                self._osworld_sys_lru.append(slot_id)
                return slot_id
        dst_slot = self._osworld_sys_lru.pop(0)
        self._osworld_sys_lru.append(dst_slot)
        osw_eff = os.environ.get("OSWORLD_REASONING_EFFORT", "off").strip().lower()
        if osw_eff not in ("off", "low", "high"):
            osw_eff = "off"
        if getattr(self, "qwen4_native_protocol", False):
            s_ids, _ = encode_qwen4_native_system_ids(
                req_sys_text, osw_eff, sp_fn=self._tok_sp, dt_fn=self._tok_dt
            )
        else:
            eff_hdr_osw = (
                self.effort_sys_high
                if osw_eff == "high"
                else (self.effort_sys_low if osw_eff == "low" else self.effort_sys_off)
            )
            s_ids = (
                list(eff_hdr_osw)
                + self._tok_sp("<|im_start|>system\n")
                + self._tok_dt(req_sys_text)
                + self._tok_sp("<|im_end|>\n")
            )
        self._rpc_reset_slot(dst_slot)
        self._rpc_prefill(dst_slot, s_ids)
        self._osworld_sys_slot_sigs[dst_slot] = req_sys_sig
        return dst_slot

    @torch.no_grad()
    def chat_completions_voice_only(self, payload: Dict[str, Any]) -> Dict[str, Any]:

        t_req0 = time.perf_counter()
        messages: List[Dict[str, Any]] = payload.get("messages") or []
        max_toks = min(
            2048 if self.protocol == "v3" else 512,
            max(64, int(payload.get("max_tokens", 1024 if self.protocol == "v3" else 256))),
        )
        temp = float(payload.get("temperature", 0.0))

        osw_eff = os.environ.get("OSWORLD_REASONING_EFFORT", "off").strip().lower()
        if osw_eff not in ("off", "low", "high"):
            osw_eff = "off"
        if osw_eff in ("low", "high"):
            max_toks = max(max_toks, 1536)

        sys_msgs = [m for m in messages if m.get("role") == "system"]
        req_sys_sig = f"DEFAULT_{osw_eff}"
        req_sys_text: Optional[str] = None
        if self.protocol == "v3" and sys_msgs:
            c_sys = sys_msgs[0].get("content")
            if isinstance(c_sys, list):
                req_sys_text = "\n".join(
                    str(p.get("text", ""))
                    for p in c_sys
                    if isinstance(p, dict) and p.get("type") == "text"
                )
            else:
                req_sys_text = str(c_sys or "")
            req_sys_sig = f"SYS_{osw_eff}:" + hashlib.sha1(req_sys_text.encode("utf-8")).hexdigest()[:16]

        non_sys = [m for m in messages if m.get("role") != "system"]
        if not non_sys:
            raise ValueError("Empty non-system messages in /v1/chat/completions")

        osw_w, osw_h = 1920, 1080

        instr_re = re.compile(r"(.*?Instruction:\s*)(.*?)(\n\nPrevious actions:.*)", re.DOTALL)
        matched_task_id: Optional[str] = None
        matched_wav_path: Optional[Path] = None
        matched_lang = "en"
        hear_info: Optional[Dict[str, Any]] = None

        rendered_msgs: List[Dict[str, Any]] = []
        for m_idx, msg in enumerate(non_sys):
            role = str(msg.get("role", "user"))
            content = msg.get("content")
            parts = (
                content if isinstance(content, list) else [{"type": "text", "text": str(content or "")}]
            )

            if role == "assistant":
                txt_a = "\n".join(
                    str(p.get("text", ""))
                    for p in parts
                    if isinstance(p, dict) and p.get("type") == "text"
                ).strip()
                canon_a = canonicalize_assistant_tool_text(txt_a)
                sig = "A:" + hashlib.sha1(canon_a.encode("utf-8")).hexdigest()[:16]
                body_txt = re.sub(r"^\s*<think>.*?</think>\s*", "", txt_a, flags=re.DOTALL).strip()
                a_ids = (
                    self.asst_empty_think_hdr + self._encode_asst_body(body_txt) + self.asst_turn_end_ids
                )
                rendered_msgs.append({"sig": sig, "ids": a_ids, "img_uris": [], "has_audio": False})
                continue

            is_tool = (role == "tool") or (m_idx > 0 and role == "user")
            msg_ids: List[int] = list(self.tr_open if is_tool else self.im_start_user)
            msg_a_src: List[int] = [-1] * len(msg_ids)
            img_uris: List[str] = []
            img_sha1s: List[str] = []
            sig_parts: List[str] = [f"R:{role}:{int(is_tool)}"]
            has_audio = False

            for p in parts:
                if not isinstance(p, dict):
                    continue
                ptype = p.get("type")
                if ptype == "image_url":
                    uri = str((p.get("image_url") or {}).get("url", ""))
                    img_uris.append(uri)
                    ih = hashlib.sha1(uri.encode("ascii", errors="ignore")).hexdigest()[:16]
                    img_sha1s.append(ih)
                    sig_parts.append("IMG:" + ih)
                    msg_ids.append(-999999)
                    msg_a_src.append(-1)
                elif ptype == "text":
                    t_val = str(p.get("text", ""))
                    pure_text_ub = os.environ.get("OSWORLD_PURE_TEXT", "0").strip().lower() in (
                        "1",
                        "true",
                        "yes",
                    )
                    m_ins = instr_re.match(t_val) if (m_idx == 0 and not pure_text_ub) else None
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
                            hear_info = self.encode_spoken_audio_hear_tower(w16, lang=matched_lang)
                            if len(self.hear_cache) >= 64:
                                self.hear_cache.pop(next(iter(self.hear_cache)))
                            self.hear_cache[matched_task_id] = hear_info

                        c_aud = int(hear_info["n_chunks"])
                        assert norm_ins not in head_txt and norm_ins not in tail_txt
                        h_ids = self._tok_dt(head_txt)
                        t_ids = self._tok_dt(tail_txt)
                        msg_ids.extend(h_ids + ([SLOT_NEUTRAL] * c_aud) + t_ids)
                        msg_a_src.extend(([-1] * len(h_ids)) + list(range(c_aud)) + ([-1] * len(t_ids)))
                        has_audio = True
                        sig_parts.append(
                            f"VOICE:{matched_task_id}:{c_aud}:"
                            + hashlib.sha1(tail_txt.encode("utf-8")).hexdigest()[:12]
                        )
                    else:
                        t_ids = self._tok_dt(t_val)
                        msg_ids.extend(t_ids)
                        msg_a_src.extend([-1] * len(t_ids))
                        sig_parts.append("TXT:" + hashlib.sha1(t_val.encode("utf-8")).hexdigest()[:12])

            close_ids = self.tr_close if is_tool else self.im_end_nl
            msg_ids.extend(close_ids)
            msg_a_src.extend([-1] * len(close_ids))
            rendered_msgs.append(
                {
                    "sig": "|".join(sig_parts),
                    "ids": msg_ids,
                    "a_src": msg_a_src,
                    "img_uris": img_uris,
                    "img_sha1s": img_sha1s,
                    "has_audio": has_audio,
                }
            )

        pure_text_ub_all = os.environ.get("OSWORLD_PURE_TEXT", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        if (not pure_text_ub_all) and (matched_task_id is None or hear_info is None):
            raise RuntimeError(
                "STRICT VOICE-ONLY MODE: Turn-0 voice instruction was not matched in messages!"
            )

        cum_sigs: List[str] = []
        acc_s = req_sys_sig
        for rm in rendered_msgs:
            acc_s = hashlib.sha1((acc_s + "||" + rm["sig"]).encode("utf-8")).hexdigest()[:24]
            cum_sigs.append(acc_s)

        hit_len = 0
        for k_len in range(len(rendered_msgs) - 1, 0, -1):
            cand_slot = self._osworld_prefix_slot_sigs.get(cum_sigs[k_len - 1])
            if cand_slot is not None and int(self.engine.arena_meta[cand_slot].computed_len) > 0:
                self._rpc_clone_slot(cand_slot, SLOT_LIVE)
                if cand_slot in self._osworld_prefix_lru:
                    self._osworld_prefix_lru.remove(cand_slot)
                self._osworld_prefix_lru.append(cand_slot)
                hit_len = k_len
                break

        if hit_len == 0:
            sys_slot = self._get_or_populate_osworld_sys_slot(req_sys_sig, req_sys_text)
            self._rpc_clone_slot(sys_slot, SLOT_LIVE)

        high_res_osw = bool(self.protocol == "v3")

        def _save_osworld_prefix_checkpoint(sig_key: str) -> None:
            if not sig_key or sig_key in self._osworld_prefix_slot_sigs:
                return
            _cur_live_l = int(self.engine.arena_meta[SLOT_LIVE].computed_len)
            if _cur_live_l <= 0:
                return
            _slot_lims = getattr(self.engine, "slot_max_lens", None)
            dst_p_slot = None
            for _cand_sl in list(self._osworld_prefix_lru):
                if _slot_lims is None:
                    _cand_cap = int(self.engine.max_seq_len)
                elif isinstance(_slot_lims, dict):
                    _cand_cap = int(_slot_lims.get(_cand_sl, int(self.engine.max_seq_len)))
                elif 0 <= int(_cand_sl) < len(_slot_lims):
                    _cand_cap = int(_slot_lims[int(_cand_sl)])
                else:
                    _cand_cap = int(self.engine.max_seq_len)
                if _cur_live_l <= _cand_cap:
                    dst_p_slot = _cand_sl
                    break
            if dst_p_slot is not None:
                self._osworld_prefix_lru.remove(dst_p_slot)
                self._osworld_prefix_lru.append(dst_p_slot)
                for old_sig, old_sl in list(self._osworld_prefix_slot_sigs.items()):
                    if old_sl == dst_p_slot:
                        self._osworld_prefix_slot_sigs.pop(old_sig, None)
                self._rpc_clone_slot(SLOT_LIVE, dst_p_slot)
                self._osworld_prefix_slot_sigs[sig_key] = dst_p_slot

        # Post-sliding-window common-prefix boundary: index of first message >= 1 carrying an active screenshot.
        # Whenever `cua-lite` strips/folds older screenshots (every `fold_size=4` or sliding step), messages
        # `0 .. stable_pre_window_len - 1` form a stable image-free prefix that can be checkpointed & reused in <0.2ms!
        stable_pre_window_len = next(
            (i for i in range(1, len(rendered_msgs)) if rendered_msgs[i]["img_uris"]),
            len(rendered_msgs),
        )
        vis_cache_hits = 0
        vis_cache_misses = 0

        def _prefill_range(start_idx: int) -> float:
            nonlocal vis_cache_hits, vis_cache_misses
            t_pe = time.perf_counter()
            idx_m = start_idx
            n_rm = len(rendered_msgs)
            while idx_m < n_rm:
                rm = rendered_msgs[idx_m]
                # Fast fused batch prefill for consecutive pure-text (folded / assistant) messages!
                if (not rm["img_uris"]) and (not rm["has_audio"]):
                    fused_ids: List[int] = []
                    while idx_m < n_rm:
                        rm_cur = rendered_msgs[idx_m]
                        if rm_cur["img_uris"] or rm_cur["has_audio"]:
                            break
                        fused_ids.extend(rm_cur["ids"])
                        idx_m += 1
                        if idx_m == 1 or idx_m == stable_pre_window_len:
                            break
                    if fused_ids:
                        self._rpc_prefill(SLOT_LIVE, fused_ids)
                    if idx_m == 1 and 0 < len(cum_sigs):
                        _save_osworld_prefix_checkpoint(cum_sigs[0])
                    if (
                        idx_m == stable_pre_window_len
                        and stable_pre_window_len >= 2
                        and (stable_pre_window_len - 1) < len(cum_sigs)
                    ):
                        _save_osworld_prefix_checkpoint(cum_sigs[stable_pre_window_len - 1])
                    continue

                vis_embs_m: List[torch.Tensor] = []
                grids_m: List[Tuple[int, int, int]] = []
                img_shas_m = rm.get("img_sha1s") or []
                for u_i, uri in enumerate(rm["img_uris"]):
                    ih = (
                        img_shas_m[u_i]
                        if u_i < len(img_shas_m)
                        else hashlib.sha1(uri.encode("ascii", errors="ignore")).hexdigest()[:16]
                    )
                    v_key = (ih, high_res_osw)
                    cached_vg = self._osworld_vis_lru.get(v_key)
                    if cached_vg is not None:
                        self._osworld_vis_lru.move_to_end(v_key)
                        v_emb_1, g_thw = cached_vg
                        vis_cache_hits += 1
                    else:
                        im_pil = decode_pil_image(uri)
                        p_np, g_thw = self._patchify_pil_image(im_pil, high_res=high_res_osw)
                        v_emb_1, _ = self._encode_patches_vit([p_np], [g_thw], chunk_images=1)
                        self._osworld_vis_lru[v_key] = (v_emb_1, g_thw)
                        while len(self._osworld_vis_lru) > self._osworld_vis_lru_cap:
                            self._osworld_vis_lru.popitem(last=False)
                        vis_cache_misses += 1
                    vis_embs_m.append(v_emb_1)
                    grids_m.append(g_thw)

                exp_ids: List[int] = []
                exp_asrc: List[int] = []
                raw_asrc = rm.get("a_src") or ([-1] * len(rm["ids"]))
                g_it = iter(grids_m)
                for tid_tok, as_v in zip(rm["ids"], raw_asrc):
                    if tid_tok == -999999:
                        g_cur = next(g_it)
                        span = self._vision_span_ids(g_cur, is_user_turn0=(idx_m == 0))
                        exp_ids.extend(span)
                        exp_asrc.extend([-1] * len(span))
                    else:
                        exp_ids.append(tid_tok)
                        exp_asrc.append(as_v)

                vis_emb: Optional[torch.Tensor] = None
                if len(vis_embs_m) == 1:
                    vis_emb = vis_embs_m[0]
                elif len(vis_embs_m) > 1:
                    vis_emb = torch.cat(vis_embs_m, dim=0)

                if rm["has_audio"]:
                    t_pe = time.perf_counter()
                    a_src_t = torch.tensor(exp_asrc, device=self.device, dtype=torch.long)
                    self._rpc_prefill(
                        SLOT_LIVE,
                        exp_ids,
                        vis_embeds=vis_emb,
                        grids=grids_m,
                        a_station_feats=hear_info["a_station_feats"],
                        a_src_1d=a_src_t,
                    )
                else:
                    self._rpc_prefill(SLOT_LIVE, exp_ids, vis_embeds=vis_emb, grids=grids_m)

                idx_m += 1
                if idx_m == 1 and 0 < len(cum_sigs):
                    _save_osworld_prefix_checkpoint(cum_sigs[0])
                if (
                    idx_m == stable_pre_window_len
                    and stable_pre_window_len >= 2
                    and (stable_pre_window_len - 1) < len(cum_sigs)
                ):
                    _save_osworld_prefix_checkpoint(cum_sigs[stable_pre_window_len - 1])
            return t_pe

        # Arena overflow protection on multi-image / long-horizon trajectories:
        # 1080p ViT frames can reach ~2100 tokens each, so use a conservative 2600 tok/image bound
        # and iteratively drop oldest middle user/assistant pairs until strictly below `max_seq_len`,
        # then re-probe Prefix LRU so Turn-0 Voice + common prefix is still reused (`hit_len >= 1`)!
        _max_arena_len = int(self.engine.max_seq_len)
        _est_added = sum(len(rm["ids"]) + 2600 * len(rm["img_uris"]) for rm in rendered_msgs[hit_len:])
        if (
            int(self.engine.arena_meta[SLOT_LIVE].computed_len) + _est_added + max_toks + 256
            >= _max_arena_len
        ):
            sys_slot = self._get_or_populate_osworld_sys_slot(req_sys_sig, req_sys_text)
            _sys_len = int(self.engine.arena_meta[sys_slot].computed_len)
            while len(rendered_msgs) > 3 and (
                _sys_len
                + sum(len(rm["ids"]) + 2600 * len(rm["img_uris"]) for rm in rendered_msgs)
                + max_toks
                + 256
                >= _max_arena_len
            ):
                # Drop oldest (assistant, user) pair after turn-0 voice instruction
                rendered_msgs = [rendered_msgs[0]] + rendered_msgs[3:]
            cum_sigs = []
            acc_s = req_sys_sig
            for rm in rendered_msgs:
                acc_s = hashlib.sha1((acc_s + "||" + rm["sig"]).encode("utf-8")).hexdigest()[:24]
                cum_sigs.append(acc_s)
            stable_pre_window_len = next(
                (i for i in range(1, len(rendered_msgs)) if rendered_msgs[i]["img_uris"]),
                len(rendered_msgs),
            )
            hit_len = 0
            for k_len in range(len(rendered_msgs) - 1, 0, -1):
                cand_slot = self._osworld_prefix_slot_sigs.get(cum_sigs[k_len - 1])
                if cand_slot is not None and int(self.engine.arena_meta[cand_slot].computed_len) > 0:
                    self._rpc_clone_slot(cand_slot, SLOT_LIVE)
                    if cand_slot in self._osworld_prefix_lru:
                        self._osworld_prefix_lru.remove(cand_slot)
                    self._osworld_prefix_lru.append(cand_slot)
                    hit_len = k_len
                    break
            if hit_len == 0:
                self._rpc_clone_slot(sys_slot, SLOT_LIVE)

        t_post_eot = _prefill_range(hit_len)
        if hit_len > 0:
            t_post_eot = time.perf_counter()

        use_osw_think = bool((osw_eff in ("low", "high")) or self.protocol == "v2")
        # Always checkpoint pre-assistant `SLOT_LIVE` (`cum_sigs[-1]`) so even when `thinking` is enabled or XML output
        # is syntax-canonicalized below, the next turn still gets a bit-exact `N/(N+2)` KV+GDN+PLE Prefix-LRU hit!
        if cum_sigs:
            _save_osworld_prefix_checkpoint(cum_sigs[-1])

        dummy_sess = DuplexGUISessionTP2(
            session_id="osworld_chat",
            temperature=temp,
            thinking_mode="thinking" if use_osw_think else "non-thinking",
            thinking_effort=(osw_eff if osw_eff in ("low", "high") else "low"),
            thinking_budget=(768 if osw_eff == "high" else 384),
        )
        raw_reply_orig, _, _, n_gen, _, _, _, _ = self._decode_tp2_assistant_turn(
            dummy_sess, max_new_tokens=max_toks, temperature=temp
        )
        raw_reply = raw_reply_orig
        raw_reply = _sanitize_osworld_xml_tool_call(raw_reply)
        post_eot_ms = (time.perf_counter() - t_post_eot) * 1000.0
        tot_ms = (time.perf_counter() - t_req0) * 1000.0
        prompt_toks = max(0, int(self.engine.arena_meta[SLOT_LIVE].computed_len) - n_gen)

        # Save post-assistant `SLOT_LIVE` into full-32K 17-slot static-arena LRU prefix cache (`<0.3 ms`, 0 dynamic VRAM!)
        # only when `SLOT_LIVE` tokens exactly match the returned `non-thinking` reply (`raw_reply == raw_reply_orig`).
        if (not use_osw_think) and (raw_reply == raw_reply_orig):
            canon_reply = canonicalize_assistant_tool_text(raw_reply)
            asst_sig = "A:" + hashlib.sha1(canon_reply.encode("utf-8")).hexdigest()[:16]
            new_full_sig = hashlib.sha1((cum_sigs[-1] + "||" + asst_sig).encode("utf-8")).hexdigest()[:24]
            _save_osworld_prefix_checkpoint(new_full_sig)

        if self.audit_jsonl is not None:
            pure_text_ub = os.environ.get("OSWORLD_PURE_TEXT", "0").strip().lower() in (
                "1",
                "true",
                "yes",
            )
            audit_rec = {
                "ts": round(time.time(), 3),
                "task_id": matched_task_id,
                "modality": "pure_text_upper_bound" if pure_text_ub else "pure_voice_student",
                "voice_wav": matched_wav_path.name if matched_wav_path else None,
                "audio_chunks": int(hear_info["n_chunks"]) if hear_info is not None else 0,
                "zero_text_leak_verified": (not pure_text_ub),
                "kv_cache_hit_msgs": f"{hit_len}/{len(rendered_msgs)}",
                "vis_lru_hits_misses": f"{vis_cache_hits}/{vis_cache_misses}",
                "gen_tokens": n_gen,
                "post_speech_or_step_ms": round(post_eot_ms, 1),
                "total_http_ms": round(tot_ms, 1),
            }
            with self.audit_jsonl.open("a", encoding="utf-8") as af:
                af.write(json.dumps(audit_rec, ensure_ascii=False) + "\n")

        return {
            "id": f"chatcmpl-neo-{uuid.uuid4().hex[:10]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload.get("model", "Skydive-Neo-OSS"),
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
                "prompt_tokens": int(prompt_toks),
                "completion_tokens": int(n_gen),
                "total_tokens": int(prompt_toks + n_gen),
            },
        }


def make_tp2_http_handler(harness: DuplexHarness) -> Any:
    class TP2DuplexHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "tp_size": harness.tp_size,
                        "mtp_draft_k": harness.engine.draft_k,
                        "max_seq_len": harness.engine.max_seq_len,
                    },
                )
            else:
                self._send_json(404, {"error": f"unknown GET endpoint {self.path}"})

        def do_POST(self) -> None:
            try:
                n_bytes = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n_bytes).decode("utf-8")) if n_bytes > 0 else {}
                with harness._lock:
                    if self.path == "/v1/duplex/reset":
                        sess = harness.create_session(
                            session_id=body.get("session_id"),
                            screen_w=int(body.get("screen_w", 1920)),
                            screen_h=int(body.get("screen_h", 1080)),
                            image_max=int(body.get("image_max", 5)),
                            fold_size=int(body.get("fold_size", 3)),
                            enable_reply_tool=bool(body.get("enable_reply_tool", False)),
                        )
                        self._send_json(200, {"session_id": sess.session_id, "status": "reset"})
                    elif self.path == "/v1/duplex/pre_encode_screen":
                        ms = harness.pre_encode_screen_while_listening(
                            session_id=body["session_id"],
                            screenshot=body["screenshot"],
                        )
                        self._send_json(
                            200, {"session_id": body["session_id"], "pre_encode_ms": round(ms, 1)}
                        )
                    elif self.path == "/v1/duplex/step":
                        out = harness.step(
                            session_id=body["session_id"],
                            screenshot=body.get("screenshot"),
                            audio_wav=body.get("audio_wav"),
                            lang=body.get("lang", "en"),
                            simulate_streaming_audio=bool(body.get("simulate_streaming_audio", True)),
                            max_new_tokens=int(body.get("max_new_tokens", 512)),
                        )
                        self._send_json(200, out)
                    elif self.path in ("/v1/chat/completions", "/chat/completions"):
                        out = harness.chat_completions_voice_only(body)
                        self._send_json(200, out)
                    else:
                        self._send_json(404, {"error": f"unknown POST endpoint {self.path}"})
            except Exception as exc:
                self._send_json(500, {"error": type(exc).__name__})

    return TP2DuplexHandler
