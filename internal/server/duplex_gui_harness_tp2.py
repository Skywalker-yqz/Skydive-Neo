#!/usr/bin/env python3
"""Skydive-4T tensor-parallel duplex GUI harness for TP=2, 4 or 8."""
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

from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
from pathlib import Path
import re
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
import torch.distributed as dist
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
from backbone_27b import compute_partial_rope, set_use_fused_prim_ops  # noqa: E402
from bridges_skydive import (  # noqa: E402
    L27B_COUPLED_16_LAYERS,
    R15B_COUPLED_16_LAYERS,
    R15B_STEM_TAP_LAYERS,
    SkydiveBridges,
)
from prompts import (  # noqa: E402
    FULL_QWEN38_SYSTEM_TEXT,
    QWEN38_COMPUTER_USE_TOOL,
    QWEN38_USE_SYSTEM_PROMPT,
)
from causal_cam import CausalCAMExtractor  # noqa: E402
from duplex_gui_harness import (  # noqa: E402
    FULL_V2_SYSTEM_CU_ONLY,
    FULL_V2_SYSTEM_WITH_REPLY,
    UNCHANGED_SCREEN_OBSERVATION_NOTE,
    V2_REPLY_TOOL_SCHEMA,
    V2_USE_RULES_CU_ONLY,
    V2_USE_RULES_WITH_REPLY,
    HistoryStepItem,
    decode_pil_image,
    load_wav_16k_mono,
    parse_qwen38_tool_call,
)
from model_4t_av_gui import (  # noqa: E402
    PIXELS_720P_MAX,
    PIXELS_720P_MIN,
    VLM_DIR_DEFAULT,
    QWEN38_IMAGE_TOKEN_ID,
    QWEN38_IM_END_ID,
    QWEN38_MODEL_DIR_DEFAULT,
    QWEN38_VISION_END_ID,
    QWEN38_VISION_START_ID,
    SLOT_NEUTRAL,
    encode_patchified_images_vit,
    load_frozen_qwen38_vit,
    patch_15b_aut_block_sdpa,
    pil_to_qwen38_patches_720p,
)
from operations import _pack_3frame_chunks  # noqa: E402
from tp2_27b_mtp_engine import (  # noqa: E402
    SLOT_LIVE,
    SLOT_PRE_SCREEN,
    SLOT_SYS,
    SLOT_SYS_REPLY,
    SLOT_TURN0_ANCHOR,
    TP2Sharded27BMTPEngine,
)
from tp_27b_mtp_engine import TPSharded27BMTPEngine  # noqa: E402
import copy


def build_computer_use_tool_schema(*, disable_wait: bool = False) -> Dict[str, Any]:
    """Return `QWEN38_COMPUTER_USE_TOOL` untouched by default, or with `action=wait` & `time` completely stripped."""
    tool = copy.deepcopy(QWEN38_COMPUTER_USE_TOOL)
    if not disable_wait:
        return tool
    fn = tool["function"]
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
    props = fn["parameters"]["properties"]
    act_prop = props["action"]
    act_prop["enum"] = [a for a in act_prop["enum"] if a != "wait"]
    act_prop["description"] = str(act_prop.get("description", "")).replace(
        "\n* `wait`: Wait specified seconds for the change to happen.",
        "",
    )
    props.pop("time", None)
    return tool


QWEN38_COMPUTER_USE_TOOL_NO_WAIT: Dict[str, Any] = build_computer_use_tool_schema(disable_wait=True)

QWEN38_REPLY_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "reply",
        "description": (
            "Reply directly to the user in natural language when the user wants to have a conversation, ask a question "
            "(including asking about what is shown on the current screen, general Q&A, status checks, or casual chat), "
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

LATEST_INSTRUCTION_PRIORITY_RULE = (
    "\n- Latest instruction priority (multi-turn & mid-task voice override): The user may speak a new or updated "
    "instruction at any time, including mid-task while previous actions are still running. ALWAYS prioritize and "
    "execute the user's LATEST spoken instruction rather than merely continuing an earlier instruction. If the user "
    "cancels, modifies, or switches tasks (e.g., 'never mind, open Maps instead'), immediately abandon the old task "
    "and execute ONLY the latest spoken instruction."
)

QWEN38_USE_SYSTEM_PROMPT_WITH_REPLY = """# Response format

You have TWO tools: `reply` (for conversation / answering user questions) and `computer_use` (for mouse/keyboard GUI actions).

1. When the user is chatting, greeting, asking a question (including asking about what is on the screen, math/knowledge Q&A, or status checks), or NOT ordering a mouse/keyboard operation:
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

Rules:
- Output at most ONE <tool_call>...</tool_call> per step, and nothing after </tool_call>.
- NEVER ignore a user's spoken question during an ongoing GUI task: always call `<function=reply>` first to answer them in their language, then continue `<function=computer_use>` on the next step until `terminate`.""" + LATEST_INSTRUCTION_PRIORITY_RULE

FULL_QWEN38_SYSTEM_TEXT_DEFAULT = FULL_QWEN38_SYSTEM_TEXT + LATEST_INSTRUCTION_PRIORITY_RULE

FULL_QWEN38_SYSTEM_TEXT_WITH_REPLY = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    + json.dumps(QWEN38_REPLY_TOOL, ensure_ascii=False)
    + "\n"
    + json.dumps(QWEN38_COMPUTER_USE_TOOL, ensure_ascii=False)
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
    + QWEN38_USE_SYSTEM_PROMPT_WITH_REPLY
)

FULL_QWEN38_SYSTEM_TEXT_NO_WAIT = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    + json.dumps(QWEN38_COMPUTER_USE_TOOL_NO_WAIT, ensure_ascii=False)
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
    + QWEN38_USE_SYSTEM_PROMPT
    + LATEST_INSTRUCTION_PRIORITY_RULE
    + "\n- Never call `action=wait` (it is disabled in this environment); operate directly on visible UI elements."
)

FULL_QWEN38_SYSTEM_TEXT_WITH_REPLY_NO_WAIT = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    + json.dumps(QWEN38_REPLY_TOOL, ensure_ascii=False)
    + "\n"
    + json.dumps(QWEN38_COMPUTER_USE_TOOL_NO_WAIT, ensure_ascii=False)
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
    + QWEN38_USE_SYSTEM_PROMPT_WITH_REPLY
    + "\n- Never call `action=wait` (it is disabled in this environment); operate directly on visible UI elements."
)

FULL_V2_SYSTEM_CU_ONLY_NO_WAIT = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    + json.dumps(QWEN38_COMPUTER_USE_TOOL_NO_WAIT, ensure_ascii=False)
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
    + V2_USE_RULES_CU_ONLY
    + "\n- Never call `action=wait` (it is disabled in this environment); operate directly on visible UI elements."
)

FULL_V2_SYSTEM_WITH_REPLY_NO_WAIT = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    + json.dumps(V2_REPLY_TOOL_SCHEMA, ensure_ascii=False)
    + "\n"
    + json.dumps(QWEN38_COMPUTER_USE_TOOL_NO_WAIT, ensure_ascii=False)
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
CMD_SHUTDOWN = 99


def load_bridges_safetensors_direct(bridges: SkydiveBridges, ckpt_path: Path | str) -> Tuple[int, int]:
    matched = 0
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as sf:
        avail = set(sf.keys())
        tot = len(avail)
        # Auto-instantiate Layer-0 `link_A_L_embed` when loading Skydive-4T v3 checkpoints!
        if "link_A_L_embed.a.weight" in avail and not hasattr(bridges, "link_A_L_embed"):
            from crosslink import LowRankPhasePort

            r_emb = int(sf.get_tensor("link_A_L_embed.a.weight").shape[0])
            p0 = next(bridges.parameters())
            bridges.link_A_L_embed = LowRankPhasePort(
                d_in=bridges.d_side,
                d_out=bridges.d_27b,
                rank=r_emb,
                n_phases=1,
                zero_init_b=True,
                out_scale=1.0,
            ).to(device=p0.device, dtype=p0.dtype)
        sd = bridges.state_dict()
        for k, dst in sd.items():
            if k in avail:
                t = sf.get_tensor(k)
                if tuple(t.shape) == tuple(dst.shape):
                    dst.copy_(t.to(device=dst.device, dtype=dst.dtype))
                    matched += 1
    if matched != len(sd):
        raise ValueError(f"Bridge checkpoint is incomplete or incompatible ({matched}/{len(sd)} matched).")
    return matched, tot


@dataclass
class DuplexGUISessionTP2:
    session_id: str
    screen_w: int = 1920
    screen_h: int = 1080
    image_max: int = 24
    fold_size: int = 16
    temperature: float = 0.0
    thinking_mode: str = "non-thinking"   # "non-thinking" (default) or "thinking"
    thinking_effort: str = "low"          # "low", "medium", "xhigh"
    thinking_budget: int = 100            # default 100 tokens
    enable_reply_tool: bool = False
    disable_wait_tool: bool = False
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


class FourTowerDuplexGUIHarnessTP2:
    """Stateful Skydive-4T inference with native or distilled MTP."""

    def __init__(
        self,
        *,
        ckpt_path: Path | str,
        tp_rank: int,
        tp_size: int,
        tp_group: Any,
        device: torch.device,
        m15_dir: Path = Path(M15_DIR_DEFAULT),
        vlm_dir: Path = VLM_DIR_DEFAULT,
        qwen38_dir: Path = QWEN38_MODEL_DIR_DEFAULT,
        cam_weights: Optional[Path] = None,
        native_mtp_path: Path | str = QWEN38_MODEL_DIR_DEFAULT,
        mtp_draft_k: int = 3,
        max_seq_len: int = 131072,
        protocol: str = "auto",
        use_p2p_engine: Optional[bool] = None,
        enable_p2p: bool = True,
    ) -> None:
        assert tp_size in (2, 4, 8) and 0 <= tp_rank < tp_size
        eff_proto = str(protocol or "auto").strip().lower()
        if eff_proto == "auto":
            eff_proto = infer_protocol(ckpt_path)
        assert eff_proto in ("v1", "v2", "v3"), f"Unsupported protocol: {eff_proto}"
        self.protocol = eff_proto
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.device = device
        torch.cuda.set_device(device)
        set_use_grouped_mm(True)
        set_use_fused_prim_ops(True)

        self.bridges = SkydiveBridges(stage="desktop").to(device=device, dtype=torch.bfloat16).eval()
        matched, tot = load_bridges_safetensors_direct(self.bridges, ckpt_path)
        if tp_rank == 0:
            print(
                f"[TP2-Harness] Loaded {matched}/{tot} bridge tensors from {ckpt_path} "
                f"(protocol={self.protocol}, l0_embed={hasattr(self.bridges, 'link_A_L_embed')})",
                flush=True,
            )

        self.n_stations = len(L27B_COUPLED_16_LAYERS)
        self.l_layer_to_st = {int(ll): si for si, ll in enumerate(L27B_COUPLED_16_LAYERS)}
        self.r_layer_to_st = {int(lr): si for si, lr in enumerate(R15B_COUPLED_16_LAYERS)}
        self.r_stem_set = set(int(x) for x in R15B_STEM_TAP_LAYERS)

        # Build Sharded 27B + Native MTP Engine across all TP ranks (`TP=2/4/8`).
        # Uses `TPSharded27BMTPEngine` (NVSwitch One-Shot P2P AllReduce + fused Res+RMSNorm+RHT128 + M=1..8)
        # automatically for TP=4/8 or when `use_p2p_engine=True` (and keeps legacy TP2 engine if explicitly requested).
        eff_p2p_engine = (tp_size > 2 or mtp_draft_k > 4) if use_p2p_engine is None else bool(use_p2p_engine)
        if eff_p2p_engine:
            self.engine: Any = TPSharded27BMTPEngine(
                vlm_dir=vlm_dir,
                qwen38_dir=native_mtp_path,
                bridges=self.bridges,
                l_layer_to_st=self.l_layer_to_st,
                tp_rank=tp_rank,
                tp_size=tp_size,
                tp_group=tp_group,
                device=device,
                draft_k=mtp_draft_k,
                max_seq_len=max_seq_len,
                enable_p2p=enable_p2p,
            )
        else:
            self.engine = TP2Sharded27BMTPEngine(
                vlm_dir=vlm_dir,
                qwen38_dir=native_mtp_path,
                bridges=self.bridges,
                l_layer_to_st=self.l_layer_to_st,
                tp_rank=tp_rank,
                tp_size=tp_size,
                tp_group=tp_group,
                device=device,
                draft_k=mtp_draft_k,
                max_seq_len=max_seq_len,
            )

        # Compact 24-int64 NVLink RPC packet buffer (`192 bytes`)
        self._cmd_buf = torch.zeros((24,), device=device, dtype=torch.long)

        self.tok_27b = AutoTokenizer.from_pretrained(str(vlm_dir), local_files_only=True)
        if self.protocol == "v2":
            self.sys_prefix_ids_map: Dict[Tuple[bool, bool], List[int]] = {
                (False, False): self.tok_27b.encode(
                    f"<|im_start|>system\n{FULL_V2_SYSTEM_CU_ONLY}<|im_end|>\n", add_special_tokens=False
                ),
                (True, False): self.tok_27b.encode(
                    f"<|im_start|>system\n{FULL_V2_SYSTEM_WITH_REPLY}<|im_end|>\n", add_special_tokens=False
                ),
                (False, True): self.tok_27b.encode(
                    f"<|im_start|>system\n{FULL_V2_SYSTEM_CU_ONLY_NO_WAIT}<|im_end|>\n", add_special_tokens=False
                ),
                (True, True): self.tok_27b.encode(
                    f"<|im_start|>system\n{FULL_V2_SYSTEM_WITH_REPLY_NO_WAIT}<|im_end|>\n", add_special_tokens=False
                ),
            }
        else:
            self.sys_prefix_ids_map = {
                (False, False): self.tok_27b.encode(
                    f"<|im_start|>system\n{FULL_QWEN38_SYSTEM_TEXT_DEFAULT}<|im_end|>\n", add_special_tokens=False
                ),
                (True, False): self.tok_27b.encode(
                    f"<|im_start|>system\n{FULL_QWEN38_SYSTEM_TEXT_WITH_REPLY}<|im_end|>\n", add_special_tokens=False
                ),
                (False, True): self.tok_27b.encode(
                    f"<|im_start|>system\n{FULL_QWEN38_SYSTEM_TEXT_NO_WAIT}<|im_end|>\n", add_special_tokens=False
                ),
                (True, True): self.tok_27b.encode(
                    f"<|im_start|>system\n{FULL_QWEN38_SYSTEM_TEXT_WITH_REPLY_NO_WAIT}<|im_end|>\n", add_special_tokens=False
                ),
            }
        self._cached_sys_disable_wait: bool = False
        self.sys_prefix_ids = self.sys_prefix_ids_map[(False, False)]
        self.sys_reply_prefix_ids = self.sys_prefix_ids_map[(True, False)]
        self.im_start_user = self.tok_27b.encode("<|im_start|>user\n", add_special_tokens=False)
        self.im_start_user_latest_instr = self.tok_27b.encode(
            "<|im_start|>user\nLatest user spoken instruction (HIGHEST PRIORITY — follow this latest instruction; if the user cancels, modifies, or switches away from the previous task, immediately stop the old task and execute ONLY this latest instruction): ",
            add_special_tokens=False,
        )
        self.im_start_user_reply_mode = self.tok_27b.encode(
            "<|im_start|>user\nLatest user spoken message (HIGHEST PRIORITY — if asking a question or chatting, call `reply` in the user's language; if giving a new or changed GUI instruction, immediately stop the old task and execute ONLY this latest instruction): ",
            add_special_tokens=False,
        )
        self.im_end_nl = self.tok_27b.encode("<|im_end|>\n", add_special_tokens=False)
        self.u_prompt_head = self.tok_27b.encode(
            "Please generate the next move according to the UI screenshot, instruction and previous actions.\n\nInstruction: ",
            add_special_tokens=False,
        )
        self.u_prompt_tail = self.tok_27b.encode("\n\nPrevious actions:\nNone", add_special_tokens=False)
        self.u_prompt_tail_reply_mode = self.tok_27b.encode(
            "\n\n(If the user's spoken audio above is a question or conversation rather than a GUI action command, call <function=reply> in the user's language e.g. Chinese; otherwise call <function=computer_use>.)\n\nPrevious actions:\nNone",
            add_special_tokens=False,
        )
        self.mid_user_tail_latest_instr = self.tok_27b.encode(
            "\n(Execute the user's LATEST spoken instruction above. If it overrides or cancels an earlier instruction, abandon the old goal immediately and do NOT continue the superseded task.)",
            add_special_tokens=False,
        )
        self.mid_user_tail_reply_mode = self.tok_27b.encode(
            "\n(Follow the user's LATEST spoken message above: if it is a new or changed GUI instruction, abandon any superseded old goal immediately and execute ONLY this latest instruction via <function=computer_use>; if it is a question or conversation, call <function=reply> in the user's language with continue_previous_task=true/false.)",
            add_special_tokens=False,
        )
        self.mid_user_hdr_v2 = self.tok_27b.encode(
            "<|im_start|>user\n[Live microphone audio]: ",
            add_special_tokens=False,
        )
        self.mid_user_tail_v2_cu = self.tok_27b.encode(
            "\n(Full-duplex rule: If the user modifies, refines, or cancels the task, immediately follow the latest instruction via <function=computer_use>; if the audio is unrelated background broadcast/media/chatter not addressed to the assistant, ignore it and continue the unfinished GUI task via <function=computer_use>.)",
            add_special_tokens=False,
        )
        self.mid_user_tail_v2_reply = self.tok_27b.encode(
            "\n(Full-duplex rule: (1) If the user modifies, refines, or cancels the current task, immediately apply the latest instruction via <function=computer_use>; (2) If the audio is unrelated background broadcast/media/narration not addressed to you, do NOT reply—ignore it and continue the unfinished GUI task via <function=computer_use>; (3) Only if the user directly asks you a question or greets you, call <function=reply> in the user's language, setting continue_previous_task=true if an earlier GUI task is still unfinished.)",
            add_special_tokens=False,
        )
        self.asst_empty_think_hdr = self.tok_27b.encode(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False
        )
        self.asst_think_hdr_low = self.tok_27b.encode(
            "<|im_start|>assistant\n<think>\nBrief check: ", add_special_tokens=False
        )
        self.asst_think_hdr_medium = self.tok_27b.encode(
            "<|im_start|>assistant\n<think>\n", add_special_tokens=False
        )
        self.asst_think_hdr_xhigh = self.tok_27b.encode(
            "<|im_start|>assistant\n<think>\nStep-by-step UI & coordinate analysis:\n1. ",
            add_special_tokens=False,
        )
        self.nl_ids = self.tok_27b.encode("\n", add_special_tokens=False)
        self.nl_nl_ids = self.tok_27b.encode("\n\n", add_special_tokens=False)
        self.think_close_id = int(self.tok_27b.encode("</think>", add_special_tokens=False)[0])
        self.tool_call_close_id = int(self.tok_27b.encode("</tool_call>", add_special_tokens=False)[0])
        self.tr_open = self.tok_27b.encode("<|im_start|>user\n<tool_response>\n", add_special_tokens=False)
        self.tr_close = self.tok_27b.encode("\n</tool_response><|im_end|>\n", add_special_tokens=False)
        self.tr_collapsed = self.tok_27b.encode(
            "<|im_start|>user\n<tool_response>\nThis screenshot has been collapsed.\n</tool_response><|im_end|>\n",
            add_special_tokens=False,
        )
        self.tr_reply_continue_prefix = self.tok_27b.encode(
            "Reply delivered to user. Now continue completing the unfinished computer_use GUI task on the screen below:\n",
            add_special_tokens=False,
        )
        self.tr_reply_done_prefix = self.tok_27b.encode(
            "Reply delivered to user. Current screen:\n",
            add_special_tokens=False,
        )
        self.unchanged_note_ids = self.tok_27b.encode(UNCHANGED_SCREEN_OBSERVATION_NOTE, add_special_tokens=False)

        # Rank 0 also hosts ViT + AuT/CAM++ on `cuda:0` and places Frozen 15B acoustic trunk (`29.5 GiB`) on `cuda:1`
        # (balancing the 56 GiB free HBM on GPU 1 so ALL 64/64 27B layers fit in BF16 cache on BOTH GPUs!)
        if tp_rank == 0:
            self.hear_15b_device = torch.device("cuda:1") if torch.cuda.device_count() >= 2 else device
            self.tok_15b = AcousticPromptTokenizer(m15_dir)
            with torch.cuda.device(self.hear_15b_device):
                self.backbone_15b = Frozen15BBackbone(
                    m15_dir, device=self.hear_15b_device, shard_group=None, load_lm_head=False
                )
            self.frontend_15b = patch_15b_aut_block_sdpa(load_frozen_15b_audio_frontend(str(m15_dir), device=device))
            self.cam_ext = CausalCAMExtractor(weights_path=cam_weights or Path(m15_dir) / "campplus.bin", device=device)
            self.vit = load_frozen_qwen38_vit(qwen38_dir, device=device)
        else:
            self.hear_15b_device = device
            self.tok_15b = None
            self.backbone_15b = None
            self.frontend_15b = None
            self.cam_ext = None
            self.vit = None

        self._lock = threading.Lock()
        self.active_session: Optional[DuplexGUISessionTP2] = None

        # Pre-cache BOTH System Schemas (`SLOT_SYS` 19-tool & `SLOT_SYS_REPLY` 19-tool + `reply`) ONCE at startup!
        dist.barrier(group=self.tp_group)
        if isinstance(self.engine, TPSharded27BMTPEngine):
            self.engine.populate_bf16_prefill_cache(reserve_free_gb=2.4)
        t0 = time.perf_counter()
        self.engine.reset_slot(SLOT_SYS)
        self.engine.prefill_chunk(SLOT_SYS, self.sys_prefix_ids)
        self.engine.reset_slot(SLOT_SYS_REPLY)
        self.engine.prefill_chunk(SLOT_SYS_REPLY, self.sys_reply_prefix_ids)
        torch.cuda.synchronize(device)
        dist.barrier(group=self.tp_group)
        if tp_rank == 0:
            print(
                f"[TP2-Harness] Pre-cached SLOT_SYS ({len(self.sys_prefix_ids)} tok) + SLOT_SYS_REPLY "
                f"({len(self.sys_reply_prefix_ids)} tok) in {(time.perf_counter() - t0) * 1000.0:.1f} ms across {self.tp_size} GPUs.",
                flush=True,
            )

    def _get_sys_slot_and_len(self, d_sess: Optional[DuplexGUISessionTP2] = None) -> Tuple[int, int]:
        if d_sess is not None and bool(getattr(d_sess, "enable_reply_tool", False)):
            return SLOT_SYS_REPLY, len(self.sys_reply_prefix_ids)
        return SLOT_SYS, len(self.sys_prefix_ids)

    def _get_mid_user_hdr_and_tail(self, d_sess: DuplexGUISessionTP2) -> Tuple[List[int], List[int]]:
        """Return `(u_hdr_ids, u_tail_with_im_end_ids)` wrapping mid-task / follow-up User `<N>` audio."""
        if self.protocol == "v3":
            # v3 multi-turn audio was distilled directly on clean native `<|im_start|>user\n<N>...<|im_end|>\n`
            # (system prompt already carries full computer_use / reply tool instructions).
            return self.im_start_user, self.im_end_nl
        if self.protocol == "v2":
            if bool(getattr(d_sess, "enable_reply_tool", False)):
                return self.mid_user_hdr_v2, (self.mid_user_tail_v2_reply + self.im_end_nl)
            return self.mid_user_hdr_v2, (self.mid_user_tail_v2_cu + self.im_end_nl)
        if bool(getattr(d_sess, "enable_reply_tool", False)):
            return self.im_start_user_reply_mode, (self.mid_user_tail_reply_mode + self.im_end_nl)
        return self.im_start_user_latest_instr, (self.mid_user_tail_latest_instr + self.im_end_nl)

    # ------------------------------------------------------------------
    # Lockstep TP=2 Rank-0 <-> Rank-1 RPC Primitives
    # ------------------------------------------------------------------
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
                    vis_emb = torch.empty((n_vis, 5120), device=dev, dtype=torch.bfloat16)
                    dist.broadcast(vis_emb, src=0, group=self.tp_group)

                grids: List[Tuple[int, int, int]] = []
                if n_grids > 0:
                    g_buf = torch.empty((n_grids, 3), device=dev, dtype=torch.long)
                    dist.broadcast(g_buf, src=0, group=self.tp_group)
                    grids = [(int(r[0]), int(r[1]), int(r[2])) for r in g_buf.tolist()]

                a_feats = None
                a_src = None
                if c_aud > 0:
                    af_pack = torch.empty((self.n_stations, c_aud, 13056), device=dev, dtype=torch.bfloat16)
                    a_src = torch.empty((T_c,), device=dev, dtype=torch.long)
                    dist.broadcast(af_pack, src=0, group=self.tp_group)
                    dist.broadcast(a_src, src=0, group=self.tp_group)
                    a_feats = [
                        (
                            af_pack[si, :, :2304],
                            af_pack[si, :, 2304:4608],
                            af_pack[si, :, 4608:6912],
                            af_pack[si, :, 6912:],
                        )
                        for si in range(self.n_stations)
                    ]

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
                self.engine.decode_live_speculative(
                    max_new_tokens=max_new,
                    im_end_id=im_end,
                    tc_close_id=tc_close,
                    temperature=temp_f,
                    rng_seed=r_seed,
                    t1_reference=t1_ref,
                )
            elif cmd == CMD_SNAP_LIVE_RECURRENT:
                self.engine.snapshot_live_recurrent_state()
            elif cmd == CMD_RESTORE_LIVE_RECURRENT:
                self.engine.restore_live_recurrent_state()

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
    def _ensure_sys_slots_for_wait_mode(self, disable_wait: bool) -> bool:
        """Hot-swap pre-cached `SLOT_SYS` and `SLOT_SYS_REPLY` between standard (`wait` included) and `no-wait`
        (`wait` + `time` stripped from `computer_use` schema) across BOTH GPUs with 0 extra arena VRAM slots!"""
        dw = bool(disable_wait)
        if dw == self._cached_sys_disable_wait:
            return False
        self._cached_sys_disable_wait = dw
        self.sys_prefix_ids = self.sys_prefix_ids_map[(False, dw)]
        self.sys_reply_prefix_ids = self.sys_prefix_ids_map[(True, dw)]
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
        a_station_feats: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
        a_src_1d: Optional[torch.Tensor] = None,
    ) -> None:
        T_c = len(chunk_ids)
        meta = self.engine.arena_meta[slot_id]
        # Ultra-fast 1-packet path for `hdr_step` (8 tokens) & `commit_seq` (3-4 tokens) on `SLOT_LIVE`!
        if (
            slot_id == SLOT_LIVE
            and meta.has_pending_mtp
            and 1 <= T_c <= 16
            and vis_embeds is None
            and not grids
            and a_station_feats is None
            and all(t >= 0 and t != QWEN38_IMAGE_TOKEN_ID for t in chunk_ids)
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

        self._cmd_buf.zero_()
        self._cmd_buf[0] = CMD_PREFILL_FULL
        self._cmd_buf[1] = slot_id
        self._cmd_buf[2] = T_c
        self._cmd_buf[3] = n_vis
        self._cmd_buf[4] = n_grids
        self._cmd_buf[5] = c_aud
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
            af_pack = torch.stack(
                [
                    torch.cat([na, aa, n2a, mida], dim=-1)
                    for (na, aa, n2a, mida) in a_station_feats
                ],
                dim=0,
            ).to(device=self.device, dtype=torch.bfloat16).contiguous()
            a_src_c = a_src_1d.to(device=self.device, dtype=torch.long).contiguous()
            dist.broadcast(af_pack, src=0, group=self.tp_group)
            dist.broadcast(a_src_c, src=0, group=self.tp_group)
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
    ) -> Tuple[List[int], bool, Dict[str, Any], float]:
        eff_temp = max(0.0, float(temperature))
        eff_seed = int(rng_seed) if rng_seed else (int(time.time_ns()) & 0x3FFFFFFF)
        eff_stop = int(stop_tok_id) if stop_tok_id is not None else int(self.tool_call_close_id)
        self._cmd_buf.zero_()
        self._cmd_buf[0] = CMD_DECODE_SPEC
        self._cmd_buf[1] = max_new_tokens
        self._cmd_buf[2] = QWEN38_IM_END_ID
        self._cmd_buf[3] = eff_stop
        self._cmd_buf[4] = int(round(eff_temp * 1_000_000.0))
        self._cmd_buf[5] = eff_seed
        self._cmd_buf[6] = 1 if t1_reference else 0
        torch.cuda.synchronize(self.device)
        t_dec0 = time.perf_counter()
        dist.broadcast(self._cmd_buf, src=0, group=self.tp_group)
        gen_ids, stopped_on_tc, stats = self.engine.decode_live_speculative(
            max_new_tokens=max_new_tokens,
            im_end_id=QWEN38_IM_END_ID,
            tc_close_id=eff_stop,
            temperature=eff_temp,
            rng_seed=eff_seed,
            t1_reference=t1_reference,
        )
        torch.cuda.synchronize(self.device)
        pure_dec_ms = (time.perf_counter() - t_dec0) * 1000.0
        return gen_ids, stopped_on_tc, stats, pure_dec_ms

    # ------------------------------------------------------------------
    # Hear Tower (`AuT -> 15B acoustic trunk -> CAM++ -> Causal Audio Adapter`) & Duplex GUI Session
    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode_spoken_audio_hear_tower(self, wav16: np.ndarray, *, lang: str = "en") -> Dict[str, Any]:
        assert self.tp_rank == 0 and self.backbone_15b is not None
        b15 = self.backbone_15b
        br = self.bridges
        dtype = torch.bfloat16

        h_dev = getattr(self, "hear_15b_device", self.device)
        with torch.cuda.device(h_dev):
            feat_aut = encode_wavs_15b_aut_fast(self.frontend_15b, [wav16], pad_to_200_mel=True)[0]
            if int(feat_aut.shape[0]) < 1:
                feat_aut = torch.zeros((1, b15.cfg.hidden_size), dtype=dtype, device=h_dev)
            F_i = int(feat_aut.shape[0])
            C_i = max(1, (F_i + 2) // 3)

            rb_txt = build_15b_r_before_text("generic", lang, generic_prompt=True)
            rb_ids = self.tok_15b.encode(rb_txt, add_special_tokens=False)
            ra_ids = self.tok_15b.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
            ep = b15.embed_ids(torch.tensor([rb_ids], dtype=torch.long))[0].to(device=h_dev, dtype=dtype)
            ea = feat_aut.to(device=h_dev, dtype=dtype)
            eo = b15.embed_ids(torch.tensor([ra_ids], dtype=torch.long))[0].to(device=h_dev, dtype=dtype)
            r_init = torch.cat([ep, ea, eo], dim=0).unsqueeze(0)
            len_r = int(r_init.shape[1])
            r_tap_d = torch.arange(len(rb_ids), len(rb_ids) + F_i, device=h_dev, dtype=torch.long)
            r_spans = [(0, F_i)]

            r_states = [Acoustic15BLayerState() for _ in range(b15.cfg.num_layers)]
            pos_r = torch.arange(len_r, device=h_dev, dtype=torch.long)
            cosR, sinR = compute_full_rope(pos_r, b15.cfg.head_dim, b15.cfg.rope_theta)
            stem_chunks: List[torch.Tensor] = []
            r_station_chunks: List[Any] = [None] * self.n_stations

            hR = r_init.to(h_dev, dtype=dtype)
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
                        qwen_rms_norm(
                            F.linear(n_R, ly_R.q_w).view(B, T, cfg.num_attention_heads, cfg.head_dim),
                            ly_R.q_norm,
                            cfg.rms_norm_eps,
                        ),
                        cosR,
                        sinR,
                    )
                    k = apply_full_rope_bthd(
                        qwen_rms_norm(
                            F.linear(n_R, ly_R.k_w).view(B, T, cfg.num_key_value_heads, cfg.head_dim),
                            ly_R.k_norm,
                            cfg.rms_norm_eps,
                        ),
                        cosR,
                        sinR,
                    )
                    v = F.linear(n_R, ly_R.v_w).view(B, T, cfg.num_key_value_heads, cfg.head_dim)
                    st_r.k, st_r.v = k, v
                    a_R = sdpa_causal_offset_15b(q, k, v, pos_offset=0).reshape(
                        B, T, cfg.num_attention_heads * cfg.head_dim
                    )
                    hR = hR + F.linear(a_R, ly_R.o_w)
                    n2_R = qwen_rms_norm(hR, ly_R.post_norm, cfg.rms_norm_eps)
                    moe_out_R = ly_R.moe(n2_R, prefetched=pf)
                    hR = hR + moe_out_R
                    r_station_chunks[st_idx] = (
                        _pack_3frame_chunks(n_R[0].index_select(0, r_tap_d), r_spans).to(self.device),
                        _pack_3frame_chunks(a_R[0].index_select(0, r_tap_d), r_spans).to(self.device),
                        _pack_3frame_chunks(n2_R[0].index_select(0, r_tap_d), r_spans).to(self.device),
                        _pack_3frame_chunks(moe_out_R[0].index_select(0, r_tap_d), r_spans).to(self.device),
                    )
                else:
                    hR = ly_R.forward_stateful(hR, pos_r, st_r)
                    if li_r in self.r_stem_set:
                        t_f = hR[0].index_select(0, r_tap_d).float()
                        t_n = (t_f * torch.rsqrt(t_f.square().mean(dim=-1, keepdim=True) + 1e-6)).to(dtype)
                        stem_chunks.append(_pack_3frame_chunks(t_n, r_spans).to(self.device))
            torch.cuda.synchronize(h_dev)

        cam_chunks = self.cam_ext.extract_chunk_240ms_512x2([wav16], [C_i]).to(self.device)
        cam_vm_A = torch.ones((C_i,), device=self.device, dtype=torch.bool)
        posA = torch.arange(C_i, device=self.device, dtype=torch.long)
        cuA = torch.tensor([0, C_i], device=self.device, dtype=torch.int32)
        cuA_cpu = [0, C_i]
        cosS, sinS = compute_partial_rope(posA, br.tower_A[0].rot_dim, 10000000.0)

        hA = br.init_emb_A.to(device=self.device, dtype=dtype).view(1, 1, br.d_side).expand(1, C_i, -1).contiguous()
        hA = hA + br.project_cam_in_A(cam_chunks, C_i, cam_valid_mask_A=cam_vm_A, dtype=dtype)
        if len(stem_chunks) == len(R15B_STEM_TAP_LAYERS):
            hA = hA + br.project_r_stem_tap(stem_chunks, dtype=dtype)

        a_station_feats: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for st_idx in range(self.n_stations):
            ly_A = br.tower_A[st_idx]
            lk_RA = br.link_R_A[st_idx]
            rc_n, rc_a, rc_n2, rc_m = r_station_chunks[st_idx]
            n_A = ly_A.pre_attn(hA)
            dq_A, dk_A, dv_A = lk_RA.split_qkv_s(lk_RA.b2s_qkv.forward_pooled(rc_n).unsqueeze(0))
            o_A, a_A = ly_A.forward_mixer(
                n_A, cosS, sinS, cuA, C_i, dq=dq_A, dk=dk_A, dv=dv_A, cu_seqlens_cpu=cuA_cpu
            )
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
            "gate_end_prob": round(gate_end_prob, 4),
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
        compress_threshold_ratio: float = 0.80,
        keep_recent_tool_rounds: int = 20,
    ) -> DuplexGUISessionTP2:
        self._ensure_sys_slots_for_wait_mode(bool(disable_wait_tool))
        sid = session_id or f"skydive_tp2_{uuid.uuid4().hex[:8]}"
        def_mode = "thinking" if self.protocol == "v2" else "non-thinking"
        def_eff = "medium" if self.protocol == "v2" else "low"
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
        setattr(d_sess, "_last_thumb_u8", np.asarray(im.resize((160, 90), Image.BILINEAR), dtype=np.int16))

        t0 = time.perf_counter()
        p_np, g_thw = pil_to_qwen38_patches_720p(im, max_pixels=PIXELS_720P_MAX, min_pixels=PIXELS_720P_MIN)
        vis_emb, _ = encode_patchified_images_vit(self.vit, [p_np], [g_thw], device=self.device)
        n_vis = (g_thw[1] // 2) * (g_thw[2] // 2)

        sys_slot, _ = self._get_sys_slot_and_len(d_sess)
        self._rpc_clone_slot(sys_slot, SLOT_PRE_SCREEN)
        chunk_ids = (
            self.im_start_user
            + [QWEN38_VISION_START_ID]
            + ([QWEN38_IMAGE_TOKEN_ID] * n_vis)
            + [QWEN38_VISION_END_ID]
            + self.u_prompt_head
        )
        self._rpc_prefill(SLOT_PRE_SCREEN, chunk_ids, vis_embeds=vis_emb, grids=[g_thw])
        torch.cuda.synchronize(self.device)
        d_sess.has_pre_screen = True
        return (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def _maybe_fold_distant_images(self, d_sess: DuplexGUISessionTP2) -> bool:
        if (1 + d_sess.active_uncollapsed_tool_images) <= d_sess.image_max:
            return False

        uncollapsed_items = [
            item for item in d_sess.history_items if item.kind == "tool_image" and not item.image_collapsed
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

        # Restore `SLOT_TURN0_ANCHOR -> SLOT_LIVE` in <0.1ms and replay folded history via TP=2 prefill!
        self._rpc_clone_slot(SLOT_TURN0_ANCHOR, SLOT_LIVE)
        pending_ids: List[int] = []
        pending_vis_embs: List[torch.Tensor] = []
        pending_grids: List[Tuple[int, int, int]] = []

        def _flush_pending() -> None:
            nonlocal pending_ids, pending_vis_embs, pending_grids
            if not pending_ids:
                return
            v_emb = torch.cat(pending_vis_embs, dim=0) if pending_vis_embs else None
            self._rpc_prefill(SLOT_LIVE, pending_ids, vis_embeds=v_emb, grids=pending_grids)
            pending_ids = []
            pending_vis_embs = []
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
                    assert item.image_grid_thw is not None
                    n_vis = (item.image_grid_thw[1] // 2) * (item.image_grid_thw[2] // 2)
                    tr_pref = list(getattr(item, "_tr_prefix_ids", None) or [])
                    tr_suf = list(getattr(item, "_tr_suffix_ids", None) or [])
                    pending_ids.extend(
                        self.tr_open
                        + tr_pref
                        + [QWEN38_VISION_START_ID]
                        + ([QWEN38_IMAGE_TOKEN_ID] * n_vis)
                        + [QWEN38_VISION_END_ID]
                        + tr_suf
                        + self.tr_close
                    )
                    c_emb = getattr(item, "_cached_vis_emb", None)
                    if c_emb is None:
                        assert item.image_patches is not None
                        c_emb, _ = encode_patchified_images_vit(
                            self.vit, [item.image_patches], [item.image_grid_thw], device=self.device
                        )
                        setattr(item, "_cached_vis_emb", c_emb)
                    pending_vis_embs.append(c_emb)
                    pending_grids.append(item.image_grid_thw)
            elif item.kind == "tool_text" and item.text_ids:
                pending_ids.extend(item.text_ids)
            elif item.kind == "mid_user_audio" and item.audio_a_feats is not None:
                _flush_pending()
                c_m = item.audio_n_chunks
                u_hdr, u_tail = self._get_mid_user_hdr_and_tail(d_sess)
                m_ids = u_hdr + ([SLOT_NEUTRAL] * c_m) + u_tail
                a_src = torch.tensor(
                    [-1] * len(u_hdr) + list(range(c_m)) + [-1] * len(u_tail),
                    device=self.device,
                    dtype=torch.long,
                )
                self._rpc_prefill(SLOT_LIVE, m_ids, a_station_feats=item.audio_a_feats, a_src_1d=a_src)

        _flush_pending()
        return True

    @torch.no_grad()
    def _decode_tp2_assistant_turn(
        self,
        d_sess: DuplexGUISessionTP2,
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> Tuple[str, List[int], bool, int, float, Dict[str, Any], str, int]:
        """Bit-exact TP=2 assistant turn decode supporting both `non-thinking` (v1) and `thinking` (`<=200` tok, v2)."""
        end_seq = [QWEN38_IM_END_ID] + self.nl_ids
        if str(d_sess.thinking_mode) != "thinking":
            self._rpc_prefill(SLOT_LIVE, self.asst_empty_think_hdr)
            gen_ids, stopped_on_tc, spec_stats, pure_dec_ms = self._rpc_decode_speculative(
                max_new_tokens, temperature=temperature, stop_tok_id=self.tool_call_close_id
            )
            if stopped_on_tc:
                commit_seq = [self.tool_call_close_id] + end_seq
            elif len(gen_ids) >= max_new_tokens and len(gen_ids) > 0:
                commit_seq = [gen_ids[-1]] + end_seq
            else:
                commit_seq = end_seq
            self._rpc_prefill(SLOT_LIVE, commit_seq)
            reply_txt = self.tok_27b.decode(gen_ids, skip_special_tokens=False).strip()
            full_ids = self.asst_empty_think_hdr + gen_ids + end_seq
            return reply_txt, full_ids, True, len(gen_ids), pure_dec_ms, spec_stats, "", 0

        eff_max_act = max(256, int(max_new_tokens))
        cap_th = max(16, int(d_sess.thinking_budget))
        self._rpc_prefill(SLOT_LIVE, self.asst_think_hdr_medium)
        th_ids, hit_th_close, st_th, dec_th_ms = self._rpc_decode_speculative(
            cap_th, temperature=temperature, stop_tok_id=self.think_close_id
        )
        if hit_th_close:
            clean_th_ids = th_ids[:-1]
            close_seq = [self.think_close_id] + self.nl_nl_ids
            th_committed = clean_th_ids + close_seq
        elif len(th_ids) >= cap_th and len(th_ids) > 0:
            clean_th_ids = th_ids
            close_seq = [th_ids[-1]] + self.nl_ids + [self.think_close_id] + self.nl_nl_ids
            th_committed = clean_th_ids + self.nl_ids + [self.think_close_id] + self.nl_nl_ids
        else:
            clean_th_ids = th_ids
            close_seq = self.nl_ids + [self.think_close_id] + self.nl_nl_ids
            th_committed = clean_th_ids + close_seq
        self._rpc_prefill(SLOT_LIVE, close_seq)

        act_ids, stopped_on_tc, st_act, dec_act_ms = self._rpc_decode_speculative(
            eff_max_act, temperature=temperature, stop_tok_id=self.tool_call_close_id
        )
        if stopped_on_tc:
            commit_act = [self.tool_call_close_id] + end_seq
        elif len(act_ids) >= eff_max_act and len(act_ids) > 0:
            commit_act = [act_ids[-1]] + end_seq
        else:
            commit_act = end_seq
        self._rpc_prefill(SLOT_LIVE, commit_act)

        tot_vs = int(st_th.get("verify_steps", 0)) + int(st_act.get("verify_steps", 0))
        tot_dr = int(st_th.get("drafted", 0)) + int(st_act.get("drafted", 0))
        tot_ac = int(st_th.get("accepted", 0)) + int(st_act.get("accepted", 0))
        n_gen_tot = len(th_ids) + len(act_ids)
        comb_stats = {
            "verify_steps": tot_vs,
            "drafted": tot_dr,
            "accepted": tot_ac,
            "accept_rate": round(float(tot_ac) / float(max(1, tot_dr)), 4),
            "tokens_per_verify": round(float(n_gen_tot) / float(max(1, tot_vs)), 3),
        }
        think_txt = self.tok_27b.decode(clean_th_ids, skip_special_tokens=False).strip()
        act_txt = self.tok_27b.decode(act_ids, skip_special_tokens=False).strip()
        full_reply = f"<think>\n{think_txt}\n</think>\n\n{act_txt}"
        full_ids = self.asst_think_hdr_medium + th_committed + act_ids + end_seq
        return full_reply, full_ids, True, n_gen_tot, (dec_th_ms + dec_act_ms), comb_stats, think_txt, len(clean_th_ids)

    def _update_session_tracking_after_parse(self, d_sess: DuplexGUISessionTP2, parsed: Dict[str, Any]) -> None:
        if parsed.get("tool_name") == "reply" or bool(parsed.get("is_reply_tool", False)):
            cont = bool(parsed.get("should_continue_gui", False)) or bool(
                getattr(d_sess, "_has_unfinished_gui_task", False)
                and bool((parsed.get("arguments") or {}).get("continue_previous_task", False))
            )
            setattr(d_sess, "_last_tool_was_reply", True)
            setattr(d_sess, "_last_reply_continue", cont)
            setattr(d_sess, "_last_action_mutating", False)
            return
        setattr(d_sess, "_last_tool_was_reply", False)
        act = str(parsed.get("action_type") or "")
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

        # ------------------------------------------------------------------
        # CASE A: Turn 0 Initial Spoken Command + Desktop Screenshot
        # ------------------------------------------------------------------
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
            t0_tail = (
                self.u_prompt_tail
                if self.protocol in ("v2", "v3")
                else (self.u_prompt_tail_reply_mode if d_sess.enable_reply_tool else self.u_prompt_tail)
            )

            if simulate_streaming_audio and c_main > 2:
                n_pre_eot = c_main - 1
                a_src_pre = torch.arange(0, n_pre_eot, device=self.device, dtype=torch.long)
                self._rpc_prefill(SLOT_LIVE, [SLOT_NEUTRAL] * n_pre_eot, a_station_feats=a_feats, a_src_1d=a_src_pre)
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

            d_sess.history_items.append(
                HistoryStepItem(kind="asst", asst_full_ids=full_ids, asst_includes_hdr=inc_hdr)
            )
            d_sess.step_count += 1
            parsed = parse_qwen38_tool_call(reply_txt, screen_w=d_sess.screen_w, screen_h=d_sess.screen_h)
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

        # ------------------------------------------------------------------
        # CASE B & C: Subsequent GUI Step (with optional Mid-Task Duplex Audio)
        # ------------------------------------------------------------------
        folded_now = False
        screen_prefill_ms = 0.0
        screen_unchanged = False
        consec_unch = int(getattr(d_sess, "_consec_unchanged", 0))
        if screenshot is not None:
            t_sp0 = time.perf_counter()
            im_n = decode_pil_image(screenshot)
            d_sess.screen_w, d_sess.screen_h = im_n.size
            pn_np, gn_thw = pil_to_qwen38_patches_720p(im_n, max_pixels=PIXELS_720P_MAX, min_pixels=PIXELS_720P_MIN)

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
            if (
                prev_thumb is not None
                and prev_thumb.shape == cur_thumb.shape
            ):
                abs_d = np.abs(cur_thumb[5:, :] - prev_thumb[5:, :])
                is_dead_noop = bool(float(abs_d.max()) < 4.0)

            if (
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
                vis_n, _ = encode_patchified_images_vit(self.vit, [pn_np], [gn_thw], device=self.device)
                setattr(it_img, "_cached_vis_emb", vis_n)
                n_vis_n = (gn_thw[1] // 2) * (gn_thw[2] // 2)
                tr_blk = (
                    self.tr_open
                    + tr_pref_ids
                    + [QWEN38_VISION_START_ID]
                    + ([QWEN38_IMAGE_TOKEN_ID] * n_vis_n)
                    + [QWEN38_VISION_END_ID]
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
                a_src_eot = torch.tensor([c_mid - 1] + [-1] * len(u_tail), device=self.device, dtype=torch.long)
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

        eff_temp = max(float(d_sess.temperature), 0.35) if (self.protocol == "v2" and consec_unch >= 2) else float(d_sess.temperature)
        reply_txt, full_ids, inc_hdr, n_gen, pure_dec_ms, spec_stats, think_txt, think_toks = (
            self._decode_tp2_assistant_turn(d_sess, max_new_tokens=max_new_tokens, temperature=eff_temp)
        )
        t_tool_ready = time.perf_counter()
        post_speech_ms = (t_tool_ready - t_eot) * 1000.0

        d_sess.history_items.append(
            HistoryStepItem(kind="asst", asst_full_ids=full_ids, asst_includes_hdr=inc_hdr)
        )
        d_sess.step_count += 1
        parsed = parse_qwen38_tool_call(reply_txt, screen_w=d_sess.screen_w, screen_h=d_sess.screen_h)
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


def make_tp2_http_handler(harness: FourTowerDuplexGUIHarnessTP2) -> Any:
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
                        self._send_json(200, {"session_id": body["session_id"], "pre_encode_ms": round(ms, 1)})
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
                    else:
                        self._send_json(404, {"error": f"unknown POST endpoint {self.path}"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return TP2DuplexHandler


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Skydive-4T tensor-parallel diagnostic server")
    ap.add_argument("--mtp-draft-k", type=int, choices=range(1, 8), default=3, help="MTP speculative draft depth (k=3 TP=2, k=5..6 TP=8)")
    ap.add_argument("--protocol", choices=("auto", "v1", "v2", "v3"), default="auto")
    ap.add_argument("--use-p2p-engine", action="store_true", help="Force TPSharded27BMTPEngine with NVSwitch P2P even on TP=2")
    ap.add_argument("--disable-p2p", action="store_true", help="Disable custom NVSwitch P2P AllReduce (NCCL fallback)")
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--self-test", action="store_true", help="Run TP latency & image-folding self-test and exit")
    args = parse_model_args(ap, mode="tp")

    dist.init_process_group(backend="nccl")
    tp_rank = dist.get_rank()
    tp_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", tp_rank))
    assert tp_size in (2, 4, 8), f"Server requires `--nproc_per_node` in {{2,4,8}}, got world_size={tp_size}"
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    harness = FourTowerDuplexGUIHarnessTP2(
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

    if tp_rank > 0:
        harness.run_worker_daemon_rank1()
        torch.cuda.synchronize(device)
        dist.barrier()
        os._exit(0)

    if args.self_test:
        rng = np.random.default_rng(7)
        im0 = Image.fromarray(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
        im1 = Image.fromarray(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
        w0 = rng.normal(0.0, 0.05, 32000).astype(np.float32)

        sid = "tp2_selftest_01"
        harness.create_session(session_id=sid, screen_w=1280, screen_h=720, image_max=3, fold_size=2)
        pre_ms = harness.pre_encode_screen_while_listening(sid, im0)
        r0 = harness.step(session_id=sid, audio_wav=w0, max_new_tokens=64)
        print(
            f"[TP2 SelfTest Turn0] pre_screen_ms={pre_ms:.1f} "
            f"post_speech_ms={r0['post_speech_to_tool_call_ms']} "
            f"decode_tps={r0['pure_decode_tps']}",
            flush=True,
        )
        for step_i in range(1, 5):
            rk = harness.step(session_id=sid, screenshot=im1, max_new_tokens=64)
            print(
                f"[TP2 SelfTest Step {step_i}] step_ms={rk['post_speech_to_tool_call_ms']} "
                f"decode_tps={rk['pure_decode_tps']} folded={rk['folded_this_step']}",
                flush=True,
            )
        harness.shutdown_workers()
        sys.stdout.flush()
        torch.cuda.synchronize(device)
        dist.barrier()
        os._exit(0)

    srv = ThreadingHTTPServer((args.host, args.port), make_tp2_http_handler(harness))
    print(
        f"[TP2-Harness HTTP] Serving TP={tp_size} (k={args.mtp_draft_k}) Full-Duplex Server on "
        f"http://{args.host}:{args.port}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        harness.shutdown_workers()
        torch.cuda.synchronize(device)
        dist.barrier()
        os._exit(0)


if __name__ == "__main__":
    main()
