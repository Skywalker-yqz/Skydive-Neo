#!/usr/bin/env python3


from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_HOT_HARNESS_CONFIG: Dict[str, Any] = {
    "version": "v1.3-single-tool-hot-reload",
    "defaults": {
        "enable_reply_tool": False,
        "temperature": 0.0,
    },
    "prompts": {
        "custom_full_system_prompt": "",
        "system_rules_single_tool": (
            "# Response format\n\n"
            "You directly hear the user's real spoken voice waveform in user turns (including spoken words, vocal timbre/pitch/pace/emotion, "
            "speaking speed, and ambient sounds) and see the live desktop screenshot.\n\n"
            "1. When the user is greeting, chatting, asking a question (including math/knowledge Q&A, status checks, asking what is shown on the current screen, "
            "or asking to describe/analyze their spoken voice, vocal timbre, tone, speaking speed, emotion, or ambient sound), or NOT explicitly ordering a UI mouse/keyboard operation:\n"
            "   - Do NOT call `computer_use`, and do NOT click or type into a search box, browser, calculator, or app on screen unless explicitly asked to operate the UI.\n"
            "   - Answer the user directly in natural language (in the SAME language the user spoke, e.g. Chinese when the user speaks Chinese) as plain text without calling any tool.\n"
            "   - Never claim you cannot hear microphone audio or ask the user to speak again.\n\n"
            "2. When the user gives an explicit GUI operation command (open an app/website, click, type, press keys, scroll, drag, play a game, edit a file, etc.):\n"
            "   - Output `Action: <one short imperative sentence>` followed immediately by a single `computer_use` tool call.\n"
            "   - Execute GUI commands silently and directly: NEVER output a preliminary acknowledgment turn (such as '好的，我来帮您打开...') without calling `computer_use`.\n"
            "   - During multi-step GUI execution, NEVER stop mid-task to narrate progress, report intermediate errors, or say 'let me try another way' "
            "in plain text; reason inside `<think></think>` and emit the next `computer_use` tool call directly.\n"
            "   - When a GUI operation task is finished, end silently by calling `computer_use` with `action=terminate` and `status=success` "
            "(do NOT output chatty post-action summaries after routine GUI actions).\n\n"
            "3. Use `action=call_user` (`text=...`) ONLY when genuinely blocked on a GUI task and user input or confirmation is required to proceed.\n\n"
            "<audio_cap>说明：当前已开启全模态实时听觉感知模式——请直接聆听用户音频波形中的语音词句、说话人音色语气、语速节奏、背景环境音效与音乐器乐层次，"
            "当用户询问其声音、音色、语速、情绪或环境音时，严格依据真实听到的声学特征直接用自然语言作答（不要调用任何工具，绝不要声称无法听到声音或没有麦克风权限，回复中无需输出 <audio_cap> 标签）。"
        ),
        "turn0_user_head": "Please respond to the user's spoken message or generate the next UI move according to the screenshot and previous actions.\n\nUser spoken message: ",
        "turn0_user_tail_single_tool": (
            "\n\n(Routing note: You directly hear the user's real voice and ambient audio above. "
            "If the user is greeting, chatting, asking a question, asking about the screen, or asking about their voice/timbre/speed/emotion/sound "
            "rather than commanding a mouse/keyboard operation, answer directly in the user's language in plain text without calling any tool—"
            "do NOT click search boxes or apps to answer general questions; only call computer_use when the user commands a UI operation.)"
            "\n\nPrevious actions:\nNone"
        ),
        "turn0_user_tail_audio_cap_single_tool": (
            "\n\n(Live microphone audio note: The audio above IS the user's real spoken voice waveform you directly hear right now—"
            "including spoken words, vocal timbre/pitch/pace/emotion, and ambient sounds. "
            "If the user is asking a question, chatting, or asking about their voice/timbre/tone/background sound rather than "
            "ordering a UI mouse/keyboard action, answer directly in the user's language in plain text without calling any tool—"
            "never claim you cannot hear microphone audio and do NOT click search boxes or recording apps; otherwise call computer_use.)"
            "\n\nPrevious actions:\nNone"
        ),
        "mid_user_header_v3_override": (
            "Latest user spoken message (if the user asks a question, chats, or asks about their voice/sound/screen without commanding a UI mouse/keyboard action, "
            "answer directly in the user's language in plain text without calling any tool; if commanding a new or modified UI operation, execute ONLY this latest instruction via computer_use): "
        ),
        "mid_user_tail_v3_override": (
            "\n(Follow the user's LATEST spoken message above: answer questions/chat directly in plain text without calling any tool, or execute UI operations directly via computer_use.)"
        ),
        "mid_user_tail_audio_cap_single_tool": (
            "\n(Live microphone audio note: Follow the user's LATEST spoken message above—you directly hear their real voice, "
            "vocal timbre/pitch/pace/emotion, and ambient sound in this turn. "
            "If it is a new or changed UI mouse/keyboard command, abandon any superseded goal and execute ONLY this latest instruction via computer_use; "
            "if it is a question, chat, or asks to describe/analyze their voice or sound, answer directly in the user's language in plain text without calling any tool.)"
        ),
        "tr_reply_continue_prefix": (
            "Reply delivered to user. Now continue completing the unfinished computer_use GUI task on the screen below:\n"
        ),
        "tr_autonomous_nudge_prefix": (
            "Continue executing the next GUI action directly via computer_use "
            "(or call action='terminate' with status='success' if the GUI task is already finished). Current screen:\n"
        ),
        "tr_reply_done_prefix": "Reply delivered to user. Current screen:\n",
    },
    "harness_rules": {
        "direct_text_answer_on_voice_turn": True,
        "auto_continue_autonomous_self_talk": True,
        "suppress_autonomous_self_talk_bubble": True,
        "max_autonomous_self_talk_retries": 3,
        "autonomous_continuation_patterns": [
            "让我",
            "我先",
            "我来",
            "我现在",
            "接下来",
            "下面我",
            "换一种",
            "换个",
            "试试",
            "尝试",
            "重新",
            "继续",
            "正在",
            "先把",
            "再试",
            "改用",
            "先点击",
            "先打开",
            "稍等",
            "马上",
            "let me",
            "i will",
            "i'll",
            "next, i",
            "now i",
            "trying to",
        ],
        "voice_cancel_patterns": [
            "已停止",
            "已取消",
            "停止操作",
            "取消操作",
            "好的，不",
            "不用做了",
            "stopped",
            "cancelled",
            "aborted",
        ],
    },
}

_ACTION_PREFIX_STRIP_RE = re.compile(r"^\s*Action\s*:\s*", re.IGNORECASE)


def candidate_hot_harness_json_paths() -> List[Path]:
    here = Path(__file__).resolve().parent
    cands: List[Path] = []
    env_p = os.environ.get("SKYDIVE_HOT_HARNESS_JSON", "").strip()
    if env_p:
        cands.append(Path(env_p))

    cands.append(here.parent.parent / "Config" / "hot_harness.json")
    cands.append(here.parent / "Config" / "hot_harness.json")
    cands.append(here / "hot_harness.json")
    return cands


def deep_merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge_dict(out[k], v)
        elif v is not None:
            out[k] = copy.deepcopy(v)
    return out


def load_effective_hot_policy(
    runtime_override: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], str, str]:
    """Merge `DEFAULT_HOT_HARNESS_CONFIG` <- disk `hot_harness.json` (if present) <- `runtime_override` (from client HTTP).
    Returns `(merged_cfg, sha256_short_hash, source_desc)`."""
    cfg = copy.deepcopy(DEFAULT_HOT_HARNESS_CONFIG)
    src_parts = ["builtin"]
    for p in candidate_hot_harness_json_paths():
        if p.is_file():
            for _attempt in range(2):
                try:
                    with open(os.fspath(p), "r", encoding="utf-8") as fh:
                        disk_obj = json.load(fh)
                    if isinstance(disk_obj, dict):
                        cfg = deep_merge_dict(cfg, disk_obj)
                        src_parts.append(f"file:{p.name}")
                    break
                except OSError as exc:
                    if _attempt == 0 and getattr(exc, "errno", 0) == 116:
                        continue
                    src_parts.append(f"file_err:{p.name}:{type(exc).__name__}")
                except Exception as exc:
                    src_parts.append(f"file_err:{p.name}:{type(exc).__name__}")
                    break
            break
    if isinstance(runtime_override, dict) and runtime_override:
        cfg = deep_merge_dict(cfg, runtime_override)
        src_parts.append("client_http_override")
    canonical = json.dumps(cfg, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return cfg, digest, "+".join(src_parts)


def build_hot_qwen_system_map(
    *,
    policy_cfg: Dict[str, Any],
    cu_tool_enhanced: Dict[str, Any],
    cu_tool_no_wait: Dict[str, Any],
    reply_tool: Dict[str, Any],
    sys_prompt_with_reply: str,
    latest_instr_rule: str,
    wait_cap_rule: str,
) -> Dict[Tuple[bool, bool], str]:
    """Construct `(enable_reply_tool, disable_wait) -> full_system_prompt_str` using hot-reloadable rules."""
    prompts = policy_cfg.get("prompts") or {}
    custom_full = str(prompts.get("custom_full_system_prompt") or "").strip()
    if custom_full:
        return {
            (False, False): custom_full,
            (True, False): custom_full,
            (False, True): custom_full,
            (True, True): custom_full,
        }

    single_rules = str(prompts.get("system_rules_single_tool") or "").strip()
    if not single_rules:
        single_rules = str(DEFAULT_HOT_HARNESS_CONFIG["prompts"]["system_rules_single_tool"])

    tool_call_preamble_tail = (
        "\n</tools>\n\n"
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
    )
    no_wait_line = "\n- Never call `action=wait` (it is disabled in this environment); operate directly on visible UI elements."

    sys_single_default = (
        "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        + json.dumps(cu_tool_enhanced, ensure_ascii=False)
        + tool_call_preamble_tail
        + single_rules
        + latest_instr_rule
        + wait_cap_rule
    )
    sys_single_no_wait = (
        "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        + json.dumps(cu_tool_no_wait, ensure_ascii=False)
        + tool_call_preamble_tail
        + single_rules
        + latest_instr_rule
        + no_wait_line
    )

    sys_with_reply_default = (
        "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        + json.dumps(cu_tool_enhanced, ensure_ascii=False)
        + "\n"
        + json.dumps(reply_tool, ensure_ascii=False)
        + tool_call_preamble_tail
        + sys_prompt_with_reply
        + wait_cap_rule
    )
    sys_with_reply_no_wait = (
        "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        + json.dumps(cu_tool_no_wait, ensure_ascii=False)
        + "\n"
        + json.dumps(reply_tool, ensure_ascii=False)
        + tool_call_preamble_tail
        + sys_prompt_with_reply
        + no_wait_line
    )
    return {
        (False, False): sys_single_default,
        (True, False): sys_with_reply_default,
        (False, True): sys_single_no_wait,
        (True, True): sys_with_reply_no_wait,
    }


def _matches_any_pattern(text: str, patterns: List[str]) -> bool:
    if not text or not patterns:
        return False
    low = text.lower()
    return any(p.lower() in low for p in patterns if p)


def _clean_conversational_text(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    if not txt:
        return ""
    # Strip leading `Action: Reply to the user.` boilerplate if model emitted it before plain text
    txt = re.sub(r"^\s*Action\s*:\s*Reply to the user\.?\s*", "", txt, flags=re.IGNORECASE).strip()
    return txt


def classify_step_output_hot(
    d_sess: Any,
    parsed: Dict[str, Any],
    *,
    has_voice: bool,
    policy_cfg: Dict[str, Any],
    format_concise_cu_fn: Any,
) -> Dict[str, Any]:
    """Hot-reloadable step classifier handling:
    1) Standard `computer_use` GUI tool calls;
    2) Single-tool (`enable_reply_tool=False`) direct natural-language answers on voice turns (`has_voice=True`),
       with automatic GUI task resumption if an unfinished GUI task was interrupted by a mid-task question;
    3) Autonomous (`has_voice=False`) mid-task self-talk guard: prevents premature stopping and suppresses spam bubbles!
    """
    rules = (policy_cfg or {}).get("harness_rules") or {}
    auto_cont_self_talk = bool(rules.get("auto_continue_autonomous_self_talk", True))
    suppress_auto_bubble = bool(rules.get("suppress_autonomous_self_talk_bubble", True))
    direct_qa_on_voice = bool(rules.get("direct_text_answer_on_voice_turn", True))
    max_retries = max(1, int(rules.get("max_autonomous_self_talk_retries", 3)))
    cont_patterns: List[str] = list(rules.get("autonomous_continuation_patterns") or [])
    cancel_patterns: List[str] = list(rules.get("voice_cancel_patterns") or [])

    tname = str(parsed.get("tool_name") or "")
    args = parsed.get("arguments") or {}
    act_raw = str(parsed.get("action_type") or args.get("action") or "").strip().lower()
    was_hybrid_cu_reply = tname == "computer_use" and act_raw == "reply"

    if tname == "reply" or bool(parsed.get("is_reply_tool", False)) or was_hybrid_cu_reply:
        parsed["tool_name"] = "reply"
        r_txt = _clean_conversational_text(
            str(args.get("text", "")).strip() or str(parsed.get("spoken_response") or "").strip()
        )
        has_explicit_cont = "continue_previous_task" in args
        raw_cont = args.get("continue_previous_task", False)
        cont_flag = (
            raw_cont
            if isinstance(raw_cont, bool)
            else (str(raw_cont).strip().lower() in ("true", "1", "yes"))
        )
        has_cont_intent = cont_flag or was_hybrid_cu_reply or _matches_any_pattern(r_txt, cont_patterns)

        if not has_voice:
            # User did NOT speak on this autonomous step!
            streak = int(getattr(d_sess, "_auto_selftalk_streak", 0)) + 1
            if auto_cont_self_talk and has_cont_intent and streak <= max_retries:
                setattr(d_sess, "_auto_selftalk_streak", streak)
                setattr(d_sess, "_has_unfinished_gui_task", True)
                setattr(d_sess, "_last_tool_was_reply", True)
                setattr(d_sess, "_last_reply_continue", True)
                setattr(d_sess, "_last_autonomous_nudge", True)
                setattr(d_sess, "_last_cu_action_desc", "")
                vis_txt = "" if suppress_auto_bubble else r_txt
                parsed["is_reply_tool"] = True
                parsed["silent_auto_continue"] = bool(suppress_auto_bubble)
                parsed["reply_text"] = vis_txt
                parsed["should_continue_gui"] = True
                parsed["osworld_action"] = "REPLY_CONTINUE"
                return {
                    "is_reply_tool": True,
                    "reply_text": vis_txt,
                    "should_continue_gui": True,
                    "silent_auto_continue": bool(suppress_auto_bubble),
                }
            # Final autonomous summary after max retries or with zero continuation intent
            setattr(d_sess, "_auto_selftalk_streak", 0)
            setattr(d_sess, "_has_unfinished_gui_task", False)
            setattr(d_sess, "_last_tool_was_reply", True)
            setattr(d_sess, "_last_reply_continue", False)
            setattr(d_sess, "_last_autonomous_nudge", False)
            setattr(d_sess, "_last_cu_action_desc", "")
            vis_txt = "" if suppress_auto_bubble else r_txt
            parsed["is_reply_tool"] = not suppress_auto_bubble
            parsed["reply_text"] = vis_txt
            parsed["should_continue_gui"] = False
            parsed["osworld_action"] = "DONE" if suppress_auto_bubble else "REPLY_DONE"
            return {
                "is_reply_tool": not suppress_auto_bubble,
                "reply_text": vis_txt,
                "should_continue_gui": False,
                "silent_auto_continue": False,
            }

        # `has_voice == True`: Fix `d7a7087` Turn-1 deadlock — do NOT gate `cont_flag=True` on `_has_unfinished_gui_task`!
        setattr(d_sess, "_auto_selftalk_streak", 0)
        if has_explicit_cont:
            should_cont = bool(cont_flag)
        else:
            should_cont = bool(
                getattr(d_sess, "_has_unfinished_gui_task", False)
                or _matches_any_pattern(r_txt, cont_patterns)
            )
        if _matches_any_pattern(r_txt, cancel_patterns):
            should_cont = False
        setattr(d_sess, "_has_unfinished_gui_task", should_cont)
        setattr(d_sess, "_last_tool_was_reply", True)
        setattr(d_sess, "_last_reply_continue", should_cont)
        setattr(d_sess, "_last_autonomous_nudge", False)
        setattr(d_sess, "_last_cu_action_desc", "")
        parsed["is_reply_tool"] = True
        parsed["silent_auto_continue"] = False
        parsed["reply_text"] = r_txt
        parsed["should_continue_gui"] = should_cont
        parsed["osworld_action"] = "REPLY_CONTINUE" if should_cont else "REPLY_DONE"
        return {
            "is_reply_tool": True,
            "reply_text": r_txt,
            "should_continue_gui": should_cont,
            "silent_auto_continue": False,
        }

    act_t = str(parsed.get("action_type") or "").strip()
    setattr(d_sess, "_last_cu_schema_err", "")
    if parsed.get("has_tool_call") and act_t:
        setattr(d_sess, "_auto_selftalk_streak", 0)
        setattr(d_sess, "_last_autonomous_nudge", False)
        if (
            act_t in ("left_click", "double_click", "triple_click", "mouse_move", "left_click_drag")
            and parsed.get("pixel_coordinate") is None
            and parsed.get("arguments", {}).get("path") is None
            and parsed.get("arguments", {}).get("delta") is None
        ):
            setattr(
                d_sess,
                "_last_cu_schema_err",
                "Invalid parameter 'coordinate' (expected [x, y] 2-integer array); action was not executed.",
            )
        if act_t == "terminate":
            setattr(d_sess, "_has_unfinished_gui_task", False)
            setattr(d_sess, "_last_cu_action_desc", "")
        elif act_t in ("call_user", "screenshot"):
            setattr(d_sess, "_last_cu_action_desc", "")
        else:
            setattr(d_sess, "_has_unfinished_gui_task", True)
            setattr(d_sess, "_last_cu_action_desc", format_concise_cu_fn(act_t, args))
        setattr(d_sess, "_last_tool_was_reply", False)
        setattr(d_sess, "_last_reply_continue", False)
        # If the user spoke on this turn (`has_voice=True`) and the model emitted a genuine natural-language
        # answer BEFORE `<tool_call>` (without `Action:` prefix, e.g. answering a mid-task question while continuing GUI!),
        # surface that conversational answer to `reply_text` so the UI displays the answer bubble while executing the GUI action!
        inline_answer = ""
        raw_prose = str(parsed.get("spoken_response") or parsed.get("action_sentence") or "").strip()
        if (
            has_voice
            and direct_qa_on_voice
            and raw_prose
            and not re.match(r"^\s*Action\s*:", raw_prose, flags=re.IGNORECASE)
            and not re.match(
                r"^\s*(Click|Double-click|Triple-click|Right-click|Move|Drag|Press|Hold|Type|Scroll|Wait|Capture|Terminate)\b",
                raw_prose,
                flags=re.IGNORECASE,
            )
        ):
            inline_answer = _clean_conversational_text(raw_prose)
            if inline_answer:
                parsed["reply_text"] = inline_answer
        return {
            "is_reply_tool": False,
            "reply_text": inline_answer,
            "should_continue_gui": bool(inline_answer),
            "silent_auto_continue": False,
        }

    spoken_fb = _clean_conversational_text(str(parsed.get("spoken_response") or ""))
    setattr(d_sess, "_last_cu_action_desc", "")
    if spoken_fb and "<tool_call>" not in spoken_fb:
        if has_voice and direct_qa_on_voice:
            # Single-tool natural-language Q&A / chat / voice-understanding answer!
            setattr(d_sess, "_auto_selftalk_streak", 0)
            prev_unfinished = bool(getattr(d_sess, "_has_unfinished_gui_task", False))
            has_cont = _matches_any_pattern(spoken_fb, cont_patterns)
            is_cancelled = _matches_any_pattern(spoken_fb, cancel_patterns)
            should_cont_fb = bool((prev_unfinished or has_cont) and not is_cancelled)
            setattr(d_sess, "_has_unfinished_gui_task", should_cont_fb)
            setattr(d_sess, "_last_tool_was_reply", True)
            setattr(d_sess, "_last_reply_continue", should_cont_fb)
            setattr(d_sess, "_last_autonomous_nudge", False)
            parsed["has_tool_call"] = False
            parsed["is_reply_tool"] = True
            parsed["silent_auto_continue"] = False
            parsed["reply_text"] = spoken_fb
            parsed["spoken_response"] = spoken_fb
            parsed["should_continue_gui"] = should_cont_fb
            parsed["osworld_action"] = "REPLY_CONTINUE" if should_cont_fb else "REPLY_DONE"
            return {
                "is_reply_tool": True,
                "reply_text": spoken_fb,
                "should_continue_gui": should_cont_fb,
                "silent_auto_continue": False,
            }

        if not has_voice:
            streak = int(getattr(d_sess, "_auto_selftalk_streak", 0)) + 1
            if (
                auto_cont_self_talk
                and _matches_any_pattern(spoken_fb, cont_patterns)
                and streak <= max_retries
            ):
                # Model emitted mid-task narration without `<tool_call>` on an autonomous step -> silent auto-continue!
                setattr(d_sess, "_auto_selftalk_streak", streak)
                setattr(d_sess, "_has_unfinished_gui_task", True)
                setattr(d_sess, "_last_tool_was_reply", True)
                setattr(d_sess, "_last_reply_continue", True)
                setattr(d_sess, "_last_autonomous_nudge", True)
                vis_txt = "" if suppress_auto_bubble else spoken_fb
                parsed["has_tool_call"] = False
                parsed["is_reply_tool"] = True
                parsed["silent_auto_continue"] = bool(suppress_auto_bubble)
                parsed["reply_text"] = vis_txt
                parsed["should_continue_gui"] = True
                parsed["osworld_action"] = "REPLY_CONTINUE"
                return {
                    "is_reply_tool": True,
                    "reply_text": vis_txt,
                    "should_continue_gui": True,
                    "silent_auto_continue": bool(suppress_auto_bubble),
                }
            # Final natural-language answer after inspecting screen (e.g. "查看蓝牙状态并告诉我") or terminal message
            setattr(d_sess, "_auto_selftalk_streak", 0)
            setattr(d_sess, "_has_unfinished_gui_task", False)
            setattr(d_sess, "_last_tool_was_reply", True)
            setattr(d_sess, "_last_reply_continue", False)
            setattr(d_sess, "_last_autonomous_nudge", False)
            parsed["has_tool_call"] = False
            parsed["is_reply_tool"] = True
            parsed["silent_auto_continue"] = False
            parsed["reply_text"] = spoken_fb
            parsed["spoken_response"] = spoken_fb
            parsed["should_continue_gui"] = False
            parsed["osworld_action"] = "REPLY_DONE"
            return {
                "is_reply_tool": True,
                "reply_text": spoken_fb,
                "should_continue_gui": False,
                "silent_auto_continue": False,
            }

    setattr(d_sess, "_last_tool_was_reply", False)
    setattr(d_sess, "_last_reply_continue", False)
    setattr(d_sess, "_last_autonomous_nudge", False)
    return {
        "is_reply_tool": False,
        "reply_text": "",
        "should_continue_gui": False,
        "silent_auto_continue": False,
    }
