"""Local episodes, exact Qwen4 chat boundaries and paired speech / text alignment."""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
from operations import estimate_au_chunks
from PIL import Image
from qwen4_model import (
    QWEN4_IM_END_ID,
    QWEN4_IMAGE_TOKEN_ID,
    QWEN4_VISION_END_ID,
    QWEN4_VISION_START_ID,
    encode_qwen4_native_asst_body_ids,
    encode_qwen4_native_system_ids,
    extract_inferred_tools_for_qwen4,
)
from torch.utils.data import IterableDataset
from visual_inputs import (
    PIXELS_720P_MAX,
    PIXELS_720P_MIN,
    PIXELS_1080P_MAX,
    PIXELS_1080P_MIN,
    SLOT_NEUTRAL,
    build_varlen_mrope_3d_cpu,
    pil_to_qwen_patches_720p,
)


class LocalWavSource:
    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def load_turn_wav16(self, turn):
        if not turn.get("wav"):
            raise ValueError("Every spoken user turn requires a wav path.")
        path = self.directory / turn["wav"]
        audio, rate = sf.read(path, dtype="float32")
        if rate != 16000 or audio.ndim != 1 or len(audio) < 160 or not np.isfinite(audio).all():
            raise ValueError(f"Expected finite mono 16 kHz speech in {path}")
        return audio


class LazyJsonlEpisodeList:
    """JSONL records indexed by byte offset."""

    def __init__(
        self,
        jsonl_path: Path,
        offsets: Optional[np.ndarray] = None,
        lengths: Optional[np.ndarray] = None,
        domain_counts: Optional[Dict[str, int]] = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self._fd: Optional[int] = None
        self._pid: Optional[int] = None
        self.domain_counts: Dict[str, int] = dict(domain_counts or {})
        if offsets is not None and lengths is not None:
            self.offsets = offsets
            self.lengths = lengths
            return

        offs: List[int] = []
        lens: List[int] = []
        pos = 0
        with self.jsonl_path.open("rb") as bf:
            for raw_ln in bf:
                n = len(raw_ln)
                if raw_ln.strip():
                    offs.append(pos)
                    lens.append(n)
                pos += n
        self.offsets = np.asarray(offs, dtype=np.uint64)
        self.lengths = np.asarray(lens, dtype=np.uint32)

    def _ensure_fd(self) -> int:
        pid = os.getpid()
        if self._fd is None or self._pid != pid:
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except Exception:
                    pass
            self._fd = os.open(str(self.jsonl_path), os.O_RDONLY)
            self._pid = pid
        return self._fd

    def __len__(self) -> int:
        return int(self.offsets.shape[0])

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, slice):
            return LazyJsonlEpisodeList(
                self.jsonl_path,
                offsets=self.offsets[item],
                lengths=self.lengths[item],
                domain_counts=self.domain_counts,
            )
        idx = int(item)
        if idx < 0:
            idx += len(self)
        fd = self._ensure_fd()
        raw = os.pread(fd, int(self.lengths[idx]), int(self.offsets[idx]))
        return json.loads(raw.decode("utf-8"))

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


TEACHER_SYS_SUFFIX_KL_VARIANTS_ZH: Tuple[str, ...] = (
    "\n\n<audio_cap>说明：用户输入音频中 <audio_cap>...</audio_cap> 包裹的内容表示你实时听到的音色语气、背景环境音效或音乐声学特征"
    "（有人声时为“语音转写 + <audio_cap>...</audio_cap>”，无人声时仅为“<audio_cap>...</audio_cap>”）。请像亲耳听到真实声音一样直接自然作答或调用工具，"
    "切勿提及“音频描述”或“<audio_cap>”标签，也不要在你的回复中包裹 <audio_cap>。",
    "\n\n<audio_cap>说明：当前对话已开启 <audio_cap> 全模态听觉感知，用户音频槽位除逐字语音外还通过 <audio_cap>...</audio_cap> 提供实时声学、副语言情绪与环境/音乐线索"
    "（纯非人声音频仅含 <audio_cap>...</audio_cap>）。请结合所听内容直接自然回应或执行工具调用，勿出现“根据描述”等转述字样，回复中无需输出 <audio_cap> 标签。",
    "\n\n<audio_cap>说明：输入侧 <audio_cap>...</audio_cap> 代表麦克风实时捕获的说话人语气音色、环境声景或器乐特征（与语音转写并列或单独出现）。"
    "请以第一人称听觉感知直接回答问题或触发对应工具动作，严禁引用“描述/标签/<audio_cap>”，亦不要用 <audio_cap> 包裹回复。",
)
TEACHER_SYS_SUFFIX_KL_VARIANTS_EN: Tuple[str, ...] = (
    "\n\n<audio_cap> Note: In user audio turns, content inside <audio_cap>...</audio_cap> represents live vocal timbre/emotion, "
    "environmental sounds, or musical features you directly hear (paired with verbatim speech transcript, or alone when no speech is present). "
    "Respond or invoke tools naturally from first-person auditory perception; never mention 'caption', 'description', or '<audio_cap>', and do not wrap your reply in <audio_cap>.",
    "\n\n<audio_cap> Note: Full-modality <audio_cap> auditory perception is enabled on user inputs—<audio_cap>...</audio_cap> conveys real-time "
    "paralinguistic tone, ambient soundscapes, and musical layers alongside any spoken words. Act on what you hear naturally or call the required tool "
    "without meta-referencing the description or outputting <audio_cap> tags.",
    "\n\n<audio_cap> Note: User audio inputs include <audio_cap>...</audio_cap> acoustic perception cues (vocal delivery, background events, or instrumentation, "
    "either following verbatim speech or standalone for non-speech audio). Answer or execute tool calls directly as live hearing without mentioning '<audio_cap>' or 'audio description'.",
)

STUDENT_LIVE_HEAR_SYS_SUFFIX_ZH: Tuple[str, ...] = (
    "\n\n<audio_cap>说明：当前已开启全模态实时听觉感知模式——请直接聆听用户音频波形中的语音词句、说话人音色语气、背景环境音效与音乐器乐层次"
    "（含纯非人声音频或低语/嘈杂场景），严格依据真实听到的声学线索自然作答或调用工具，切勿臆测未听到的声源或输出 <audio_cap> 标签。",
    "\n\n<audio_cap>说明：麦克风全模态听觉已激活——除逐字听清人声外，请同时感知实时声景、瞬态声响、背景噪声与音乐节奏动态，"
    "基于第一人称真实听感直接回应或执行工具动作，不要编造未出现的声音细节，回复中无需包裹 <audio_cap>。",
)
STUDENT_LIVE_HEAR_SYS_SUFFIX_EN: Tuple[str, ...] = (
    "\n\n<audio_cap> Note: Full-modality live auditory perception is active—listen directly to the user's raw audio for spoken words, vocal timbre/emotion, "
    "background environmental sounds, and musical layers (including non-speech or faint/noisy clips). Respond or invoke tools strictly from what is genuinely audible without inventing unheard cues or outputting <audio_cap> tags.",
    "\n\n<audio_cap> Note: Real-time omni-modal hearing is enabled on user audio—perceive speech, paralinguistic delivery, transient sound events, and musical textures directly "
    "from first-person listening, act or answer faithfully without hallucinating absent details, and do not wrap your reply in <audio_cap>.",
)


def rewrite_teacher_sys_to_student_live_hear(sys_txt: str) -> str:
    """Replace `TEACHER_SYS_SUFFIX_KL_VARIANTS_*` on Student `s_sys_ids` (while keeping Stage-1 Pure-CE suffixes intact!)
    so Student NEVER believes `<audio_cap>...</audio_cap>` text tags exist in the user turn."""
    if not sys_txt or "<audio_cap>" not in sys_txt:
        return sys_txt
    out = sys_txt
    for i, sfx in enumerate(TEACHER_SYS_SUFFIX_KL_VARIANTS_ZH):
        s_clean = sfx.strip()
        if s_clean in out:
            rep = STUDENT_LIVE_HEAR_SYS_SUFFIX_ZH[i % len(STUDENT_LIVE_HEAR_SYS_SUFFIX_ZH)].strip()
            return out.replace(s_clean, rep)
    for i, sfx in enumerate(TEACHER_SYS_SUFFIX_KL_VARIANTS_EN):
        s_clean = sfx.strip()
        if s_clean in out:
            rep = STUDENT_LIVE_HEAR_SYS_SUFFIX_EN[i % len(STUDENT_LIVE_HEAR_SYS_SUFFIX_EN)].strip()
            return out.replace(s_clean, rep)
    return out


_THINK_EXTRACT_RE = re.compile(r"^\s*<think>(.*?)</think>\s*$", re.DOTALL)
_TOOL_SPLIT_RE = re.compile(r"(<tool_call>\r?\n?|</tool_call>)")
_THINK_PHANTOM_AUDIOCAP_RE = re.compile(
    r"(?:<audio_cap>|audio_cap|\baudio[\s_-]*cap\b|\baudio\s+caption\b|\baudio\s+description\b|"
    r"\bdescribed\s+audio\b|\bcaption\s+describ(?:es|ing)\b|\bprovided\s+audio\s+description\b|"
    r"\b(?:the|this|given\s+the)\s+(?:audio\s+)?(?:cap|caption|transcript|description)\b|"
    r"\bonly\s+have\s+the\s+cap(?:tion)?\b|\bsince\s+I\s+only\s+have\b|"
    r"\buser\s+(?:gives|provides)\s+an?\s+(?:audio\s+)?cap(?:tion|description)\b|"
    r"\bno\s+actual\s+audio\b|\btranscript\s+plus\s+caption\b|"
    r"音频描述|声学描述|转写标签|不要提标签|不提标签|根据描述)",
    re.IGNORECASE,
)
_CAPTION_BLIND_GUESS_RE = re.compile(
    r"(?:\bonly\s+have\s+the\s+cap(?:tion)?\b|\bsince\s+I\s+only\s+have\b|"
    r"\buser\s+(?:gives|provides)\s+an?\s+(?:audio\s+)?cap(?:tion|description)\b|"
    r"\bwithout\s+more\s+info(?:rmation)?\s*,\s*(?:I'd|I\s+would|we\s+must|we\s+have\s+to|let's)\s+guess\b|"
    r"\bwe\s+must\s+guess\b|\bcap(?:tion)?\s+(?:doesn't|does\s+not)\s+mention\b|"
    r"\bcap(?:tion)?\s+only\s+(?:describes|mentions|lists|states)\b)",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。！？\n])\s+")


def _scrub_phantom_audiocap_think(rsn: str) -> str:
    """Scrub Teacher meta-references (`"The audio cap describes: ..."`, `"described audio"`, etc.) from `<think>` while keeping real acoustic reasoning!"""
    if _CAPTION_BLIND_GUESS_RE.search(rsn):
        return ""
    s = rsn
    s = re.sub(
        r"\b[Tt]he\s+audio[_\s]?cap(?:tion)?\s+(?:describes|says|states|indicates|shows|notes|mentions|lists)\s*[:：]?\s*",
        "In the audio, ",
        s,
    )
    s = re.sub(
        r"\b(?:[Tt]he|[Gg]iven\s+the)\s+(?:audio\s+)?(?:description|caption|cap)\s+(?:explicitly\s+|only\s+)?(?:is|says|states|indicates|shows|notes|mentions|lists|describes)\s*[:：]?\s*",
        "In the audio, ",
        s,
    )
    s = re.sub(
        r"\b(?:based\s+on|from|in)\s+the\s+(?:described|given|provided)\s+audio(?:\s+description|\s+caption)?\b",
        "in the audio",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\bthe\s+(?:described|given)\s+audio\b", "the audio", s, flags=re.IGNORECASE)
    s = re.sub(
        r"(?:根据)?(?:音频描述|声学描述|audio_cap)\s*(?:显示|表明|提到|只描述了|为|是)?\s*[:：]?\s*",
        "音频中听到",
        s,
    )
    kept: List[str] = []
    for seg in _SENT_SPLIT_RE.split(s):
        if not seg.strip():
            continue
        if _THINK_PHANTOM_AUDIOCAP_RE.search(seg):
            continue
        kept.append(seg.strip())
    return " ".join(kept).strip()


class PairedTeacherStudentBuilderQwen4:
    """Builds exact 1-to-1 aligned `(Qwen4 Pure-Text Teacher, Qwen4 Audio <N> Student)` episodes using
    native `Qwen4Tokenizer.tokenize_segment` (C++/Rust `tiktoken` BPE + exact Qwen4 control-token boundaries)."""

    def __init__(
        self,
        tok_qwen4: Any,
        audio_idx: LocalWavSource,
        *,
        max_doc_tokens: int = 20480,
        max_anchor_tokens_per_turn: int = 16,
        qwen4_native_protocol: bool = True,
    ) -> None:
        self.tok = tok_qwen4
        self.audio_idx = audio_idx
        self.max_doc_tokens = int(max_doc_tokens)
        self.max_anchor_tokens_per_turn = int(max_anchor_tokens_per_turn)
        self.qwen4_native_protocol = bool(qwen4_native_protocol)

        self.im_start_sys = self._sp("<|im_start|>system\n")
        self.im_end_nl = self._sp("<|im_end|>\n")
        self.im_start_user = self._sp("<|im_start|>user\n")
        self.im_start_asst_think_open = self._sp("<|im_start|>assistant\n<think>")
        self.think_close_ids = self._sp("</think>")
        self.asst_empty_think_hdr = self._sp("<|im_start|>assistant\n<think></think>")
        # Support both ReAct user-wrapped `<tool_response>` (used by duplex_gui_harness) and native Qwen4 `<|im_start|>tool\n`
        self.tr_user_open = self._sp("<|im_start|>user\n<tool_response>\n")
        self.tr_user_close = self._sp("\n</tool_response><|im_end|>\n")
        self.tr_native_open = self._sp("<|im_start|>tool\n")
        self.tr_native_close = self._sp("\n<|im_end|>\n")
        self.nl_ids = self._sp("\n")

        self.effort_sys_off = (
            self._sp("<|im_start|>system\n")
            + self._dt("Reasoning effort is set to off.")
            + self._sp("<|im_end|>\n")
        )
        self.effort_sys_low = (
            self._sp("<|im_start|>system\n")
            + self._dt("Reasoning effort is set to low.")
            + self._sp("<|im_end|>\n")
        )
        self.effort_sys_high = (
            self._sp("<|im_start|>system\n")
            + self._dt("Reasoning effort is set to high.")
            + self._sp("<|im_end|>\n")
        )
        self._sys_cache: Dict[str, List[int]] = {}
        self._native_sys_cache: Dict[Tuple[str, str], List[int]] = {}

    def _sp(self, text: str) -> List[int]:
        if hasattr(self.tok, "tokenize_segment"):
            return list(self.tok.tokenize_segment(text, allow_special=True))
        return list(self.tok.encode(text))

    def _dt(self, text: str) -> List[int]:
        if not text:
            return []
        if hasattr(self.tok, "tokenize_segment"):
            return list(self.tok.tokenize_segment(text, allow_special=False))
        return list(self.tok.encode(text, allow_special_tokens=False))

    def _encode_asst_body(self, body_txt: str) -> List[int]:
        """Encode assistant body preserving `<tool_call>` (248058) and `</tool_call>` (248059) as true control IDs
        while keeping everything else (including `<function=...>`) as anti-injection data BPE (`encoding_qwen4.py`)."""
        if self.qwen4_native_protocol:
            return encode_qwen4_native_asst_body_ids(body_txt, sp_fn=self._sp, dt_fn=self._dt)
        if "<tool_call>" not in body_txt:
            return self._dt(body_txt)
        out: List[int] = []
        for part in _TOOL_SPLIT_RE.split(body_txt):
            if not part:
                continue
            if part.startswith("<tool_call>") or part == "</tool_call>":
                out.extend(self._sp(part))
            else:
                out.extend(self._dt(part))
        return out

    def _encode_native_sys_header(
        self,
        raw_sys: str,
        effort_mode: str,
        inferred_tools: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[int]:
        inf_sig = json.dumps(inferred_tools, ensure_ascii=False, sort_keys=True) if inferred_tools else ""
        key = (raw_sys + "\x00" + inf_sig, effort_mode)
        cached = self._native_sys_cache.get(key)
        if cached is not None:
            return cached
        ids, _ = encode_qwen4_native_system_ids(
            raw_sys,
            effort_mode,
            inferred_tools=inferred_tools,
            sp_fn=self._sp,
            dt_fn=self._dt,
        )
        if len(self._native_sys_cache) < 512:
            self._native_sys_cache[key] = ids
        return ids

    def _encode_sys(self, sys_text: str) -> List[int]:
        cached = self._sys_cache.get(sys_text)
        if cached is None:
            cached = self.im_start_sys + self._dt(sys_text) + self.im_end_nl
            if len(self._sys_cache) < 256:
                self._sys_cache[sys_text] = cached
        return cached

    def _patchify_images(
        self, img_paths: Sequence[str], img_res: str
    ) -> Optional[Tuple[List[np.ndarray], List[Tuple[int, int, int]], List[int]]]:
        patches: List[np.ndarray] = []
        grids: List[Tuple[int, int, int]] = []
        vis_ids: List[int] = []
        if img_res == "1080p":
            max_px, min_px = (PIXELS_1080P_MAX, PIXELS_1080P_MIN)
        elif img_res == "video_360p":
            max_px, min_px = (384 * 28 * 28, 64 * 28 * 28)
        else:
            max_px, min_px = (PIXELS_720P_MAX, PIXELS_720P_MIN)
        for ip in img_paths:
            try:
                with Image.open(self.audio_idx.directory / ip) as im:
                    p_np, g_thw = pil_to_qwen_patches_720p(im, max_pixels=max_px, min_pixels=min_px)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Cannot patchify image {ip}") from exc
            n_vis = (g_thw[1] // 2) * (g_thw[2] // 2)
            patches.append(p_np)
            grids.append(g_thw)
            vis_ids.extend(
                [QWEN4_VISION_START_ID] + ([QWEN4_IMAGE_TOKEN_ID] * n_vis) + [QWEN4_VISION_END_ID]
            )
        return patches, grids, vis_ids

    @staticmethod
    def _extract_reasoning(prefix_str: str) -> str:
        m = _THINK_EXTRACT_RE.match(prefix_str or "")
        cleaned = (
            m.group(1).strip()
            if m is not None
            else (prefix_str or "").replace("<think>", "").replace("</think>", "").strip()
        )
        if cleaned and _THINK_PHANTOM_AUDIOCAP_RE.search(cleaned):
            cleaned = _scrub_phantom_audiocap_think(cleaned)
        return cleaned

    def build_doc(
        self, rec: Dict[str, Any], rng: random.Random, is_eval: bool = False
    ) -> Optional[Dict[str, Any]]:
        turns = rec.get("turns") or []
        if not isinstance(turns, list) or any(
            not isinstance(t, dict)
            or t.get("role") not in {"user", "user_text", "tool_response", "assistant"}
            for t in turns
        ):
            raise ValueError("Expected turns with user, user_text, tool_response or assistant roles")
        if str(rec.get("loss_mode", "kl")).lower() not in {"ce", "kl"}:
            raise ValueError("Expected ce or kl as loss_mode")
        if not turns:
            return None

        explicit_eff = str(rec.get("effort_mode") or "").strip().lower()
        max_reason_toks = 0
        has_empty_sup_turn = False
        has_nonempty_sup_turn = False
        asst_raw_bodies: List[str] = []
        for trn in turns:
            if trn.get("role") == "assistant":
                b_raw = str(trn.get("body", "") or "").strip()
                if not b_raw:
                    continue
                asst_raw_bodies.append(b_raw)
                rsn = self._extract_reasoning(str(trn.get("prefix", "")))
                if float(trn.get("distill_weight", 1.0)) > 0.0:
                    if rsn:
                        has_nonempty_sup_turn = True
                        rt_len = len(self._dt(rsn))
                        if rt_len > max_reason_toks:
                            max_reason_toks = rt_len
                    else:
                        has_empty_sup_turn = True

        # Prevent partial-`<think>` multi-turn trap (`reasoning`): if any supervised turn lacks `<think>`, run cleanly as `off`!
        if has_empty_sup_turn or not has_nonempty_sup_turn:
            effort_mode = "off"
        elif explicit_eff in ("off", "low", "high", "xhigh"):
            effort_mode = explicit_eff
        else:
            effort_mode = "high" if max_reason_toks >= 64 else "low"

        if effort_mode == "off":
            effort_hdr = self.effort_sys_off
        elif effort_mode == "low":
            effort_hdr = self.effort_sys_low
        else:
            effort_hdr = self.effort_sys_high

        sys_body_txt = str(rec.get("system") or "").strip()

        t_sys_body_txt = sys_body_txt
        s_sys_body_txt = str(
            rec.get("student_system")
            or (
                rewrite_teacher_sys_to_student_live_hear(sys_body_txt)
                if str(rec.get("loss_mode", "kl")).lower() != "ce"
                else sys_body_txt
            )
        )

        if self.qwen4_native_protocol:
            inferred_tools = (
                extract_inferred_tools_for_qwen4(asst_raw_bodies)
                if ("</tools>" not in sys_body_txt and any("<tool_call>" in b for b in asst_raw_bodies))
                else None
            )
            s_sys_ids = list(
                self._encode_native_sys_header(s_sys_body_txt, effort_mode, inferred_tools=inferred_tools)
            )
            t_sys_ids = (
                list(
                    self._encode_native_sys_header(
                        t_sys_body_txt, effort_mode, inferred_tools=inferred_tools
                    )
                )
                if (t_sys_body_txt != s_sys_body_txt)
                else s_sys_ids
            )
        else:
            s_sys_ids = list(effort_hdr) + (
                list(self._encode_sys(s_sys_body_txt)) if s_sys_body_txt else []
            )
            t_sys_ids = (
                (list(effort_hdr) + list(self._encode_sys(t_sys_body_txt)))
                if (t_sys_body_txt != s_sys_body_txt)
                else s_sys_ids
            )

        t_ids: List[int] = list(t_sys_ids)
        s_ids: List[int] = list(s_sys_ids)
        a_src_local: List[int] = [-1] * len(s_sys_ids)

        anchor_t: List[int] = []
        anchor_s: List[int] = []
        anchor_w: List[float] = []

        kl_t: List[int] = []
        kl_s: List[int] = []
        kl_w: List[float] = []
        kl_gt: List[int] = []

        patches_list: List[np.ndarray] = []
        grids_list: List[Tuple[int, int, int]] = []
        wavs_doc: List[np.ndarray] = []
        langs_doc: List[str] = []
        is_speech_doc: List[bool] = []
        ck_cursor = 0

        img_res = str(rec.get("img_res", "720p"))
        use_native_tool_role = (not is_eval) and (not rec.get("desktop", False)) and (rng.random() < 0.5)
        just_had_audio = False
        asst_turn_idx = 0

        def _append_both(chunk: Sequence[int]) -> Tuple[int, int]:
            t0, s0 = len(t_ids), len(s_ids)
            t_ids.extend(chunk)
            s_ids.extend(chunk)
            a_src_local.extend([-1] * len(chunk))
            return t0, s0

        for turn in turns:
            role = turn.get("role", "")
            if role == "user":
                w16 = self.audio_idx.load_turn_wav16(turn)
                if w16 is None:
                    return None
                c_u = estimate_au_chunks(w16.size)
                if c_u <= 0:
                    return None

                _append_both(self.im_start_user)
                imgs = turn.get("images") or ([turn["image"]] if turn.get("image") else [])
                if imgs:
                    res_img = self._patchify_images(imgs, img_res)
                    if res_img is None:
                        return None
                    ps, gs, vis_span = res_img
                    patches_list.extend(ps)
                    grids_list.extend(gs)
                    _append_both(vis_span)

                pref_txt = str(turn.get("text_prefix", "") or "")
                if pref_txt:
                    _append_both(self._dt(pref_txt))

                au_txt = str(turn.get("audio_text", "") or "").strip()
                if not au_txt:
                    return None
                is_sp_turn = bool(turn.get("is_speech", True))
                t_au_txt = au_txt
                au_text_ids = self._dt(t_au_txt)
                if not au_text_ids:
                    return None
                t_ids.extend(au_text_ids)
                s_ids.extend([SLOT_NEUTRAL] * c_u)
                a_src_local.extend(range(ck_cursor, ck_cursor + c_u))
                ck_cursor += c_u
                wavs_doc.append(w16)
                langs_doc.append(str(turn.get("lang") or rec.get("lang") or "zh"))
                is_speech_doc.append(is_sp_turn)

                suf_txt = str(turn.get("text_suffix", "") or "")
                suf_ids = self._dt(suf_txt) if suf_txt else []
                post_chunk = suf_ids + self.im_end_nl
                t_anc0, s_anc0 = _append_both(post_chunk)
                n_tail_anc = min(len(post_chunk), 8)
                off_anc = len(post_chunk) - n_tail_anc
                for k in range(n_tail_anc):
                    anchor_t.append(t_anc0 + off_anc + k)
                    anchor_s.append(s_anc0 + off_anc + k)
                    anchor_w.append(1.0)
                just_had_audio = True

            elif role == "user_text":
                txt_u = str(turn.get("text", "") or "").strip()
                if txt_u:
                    _append_both(self.im_start_user + self._dt(txt_u) + self.im_end_nl)

            elif role == "tool_response":
                t_open = self.tr_native_open if use_native_tool_role else self.tr_user_open
                t_close = self.tr_native_close if use_native_tool_role else self.tr_user_close
                _append_both(t_open)
                imgs = turn.get("images") or []
                if imgs:
                    res_img = self._patchify_images(imgs, img_res)
                    if res_img is None:
                        return None
                    ps, gs, vis_span = res_img
                    patches_list.extend(ps)
                    grids_list.extend(gs)
                    _append_both(vis_span)
                txt_tr = str(turn.get("text", "") or "")
                if txt_tr:
                    _append_both(self._dt(txt_tr))
                _append_both(t_close)

            elif role == "assistant":
                raw_rsn_txt = self._extract_reasoning(str(turn.get("prefix", "<think></think>")))
                # Enforce `reasoning`: zero `<think>` leak when `effort_mode == "off"`!
                rsn_txt = "" if effort_mode == "off" else raw_rsn_txt
                body_txt = str(turn.get("body", "") or "").strip()
                if not body_txt:
                    continue

                rsn_ids: List[int] = []
                if rsn_txt:
                    hdr_ids = self.im_start_asst_think_open
                    rsn_ids = self._dt(rsn_txt)
                    gen_ids = (
                        rsn_ids
                        + self.think_close_ids
                        + self._encode_asst_body(body_txt)
                        + [QWEN4_IM_END_ID]
                    )
                else:
                    hdr_ids = self.asst_empty_think_hdr
                    gen_ids = self._encode_asst_body(body_txt) + [QWEN4_IM_END_ID]

                # Enforce `[P0-1]`: raise per-turn cap to 2048 and NEVER slice mid-turn across `</think>` or `<tool_call>`!
                if len(gen_ids) > 2048:
                    return None

                t_hdr0, s_hdr0 = _append_both(hdr_ids)
                if just_had_audio:
                    n_ha = min(len(hdr_ids), self.max_anchor_tokens_per_turn)
                    for k in range(len(hdr_ids) - n_ha, len(hdr_ids)):
                        anchor_t.append(t_hdr0 + k)
                        anchor_s.append(s_hdr0 + k)
                        anchor_w.append(1.2)
                    just_had_audio = False
                elif (
                    ck_cursor > 0 and asst_turn_idx >= 1 and float(turn.get("distill_weight", 1.0)) > 0.0
                ):
                    n_ha = min(len(hdr_ids), 8)
                    anc_step_w = 0.80 if len(grids_list) >= 2 else 0.50
                    for k in range(len(hdr_ids) - n_ha, len(hdr_ids)):
                        anchor_t.append(t_hdr0 + k)
                        anchor_s.append(s_hdr0 + k)
                        anchor_w.append(anc_step_w)
                asst_turn_idx += 1

                t_b0, s_b0 = _append_both(gen_ids + self.nl_ids)
                n_rsn = len(rsn_ids)
                if n_rsn > 0:
                    # `live hearing` Post-`</think>` hidden-state anchor exiting reasoning into action/answer!
                    anchor_t.append(t_b0 + n_rsn)
                    anchor_s.append(s_b0 + n_rsn)
                    anchor_w.append(1.0)

                dw = float(turn.get("distill_weight", 1.0))

                is_offpolicy_think = (not is_eval) and bool(rec.get("off_policy_reasoning", False))

                rsn_w_scale = 0.65 if effort_mode == "low" else 0.45
                if dw > 0.0:
                    for j, tid in enumerate(gen_ids):
                        in_rsn = j < n_rsn
                        tok_w = (dw * rsn_w_scale) if (in_rsn and not is_eval) else dw
                        kl_t.append(t_b0 - 1 + j)
                        kl_s.append(s_b0 - 1 + j)
                        kl_w.append(tok_w)
                        kl_gt.append(-1 if (in_rsn and is_offpolicy_think) else int(tid))

        if ck_cursor == 0 or not kl_t:
            return None
        if max(len(t_ids), len(s_ids)) > self.max_doc_tokens:
            return None

        return {
            "domain": "desktop" if rec.get("desktop", False) else "general",
            "t_ids": t_ids,
            "s_ids": s_ids,
            "a_src_local": a_src_local,
            "anchor_t": anchor_t,
            "anchor_s": anchor_s,
            "anchor_w": anchor_w,
            "kl_t": kl_t,
            "kl_s": kl_s,
            "kl_w": kl_w,
            "kl_gt": kl_gt,
            "n_chunks": ck_cursor,
            "wavs": wavs_doc,
            "langs": langs_doc,
            "is_speech_utts": is_speech_doc,
            "patches": patches_list,
            "grids": grids_list,
        }


def pack_paired_docs_cpu(docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    t_ids: List[int] = []
    s_ids: List[int] = []
    doc_ids_T: List[int] = []
    doc_ids_S: List[int] = []
    a_src: List[int] = []

    anchor_t: List[int] = []
    anchor_s: List[int] = []
    anchor_w: List[float] = []
    anchor_d: List[int] = []

    kl_t: List[int] = []
    kl_s: List[int] = []
    kl_w: List[float] = []
    kl_d: List[int] = []
    kl_gt: List[int] = []

    wavs_all: List[np.ndarray] = []
    langs_all: List[str] = []
    is_speech_all: List[bool] = []
    patches_all: List[np.ndarray] = []
    grids_all: List[Tuple[int, int, int]] = []
    domains: List[str] = []

    t_base = 0
    s_base = 0
    ck_base = 0
    for d_i, doc in enumerate(docs):
        nt = len(doc["t_ids"])
        ns = len(doc["s_ids"])
        t_ids.extend(doc["t_ids"])
        s_ids.extend(doc["s_ids"])
        doc_ids_T.extend([d_i] * nt)
        doc_ids_S.extend([d_i] * ns)
        a_src.extend([(x + ck_base if x >= 0 else -1) for x in doc["a_src_local"]])

        anchor_t.extend([x + t_base for x in doc["anchor_t"]])
        anchor_s.extend([x + s_base for x in doc["anchor_s"]])
        anchor_w.extend(doc["anchor_w"])
        anchor_d.extend([d_i] * len(doc["anchor_t"]))

        kl_t.extend([x + t_base for x in doc["kl_t"]])
        kl_s.extend([x + s_base for x in doc["kl_s"]])
        kl_w.extend(doc["kl_w"])
        kl_d.extend([d_i] * len(doc["kl_t"]))
        kl_gt.extend(doc["kl_gt"])

        t_base += nt
        s_base += ns
        ck_base += int(doc["n_chunks"])
        wavs_all.extend(doc["wavs"])
        langs_all.extend(doc["langs"])
        is_speech_all.extend(doc.get("is_speech_utts") or ([True] * len(doc["wavs"])))
        patches_all.extend(doc["patches"])
        grids_all.extend(doc["grids"])
        domains.append(doc["domain"])

    pos_3d_T = build_varlen_mrope_3d_cpu(t_ids, doc_ids_T, grids_all)
    pos_3d_S = build_varlen_mrope_3d_cpu(s_ids, doc_ids_S, grids_all)

    return {
        "t_ids": torch.tensor([t_ids], dtype=torch.long),
        "s_ids": torch.tensor([s_ids], dtype=torch.long),
        "doc_ids_T": torch.tensor([doc_ids_T], dtype=torch.long),
        "doc_ids_S": torch.tensor([doc_ids_S], dtype=torch.long),
        "a_src_idx": torch.tensor([a_src], dtype=torch.long),
        "pos_3d_T_cpu": pos_3d_T,
        "pos_3d_S_cpu": pos_3d_S,
        "anchor_t": torch.tensor(anchor_t, dtype=torch.long),
        "anchor_s": torch.tensor(anchor_s, dtype=torch.long),
        "anchor_w": torch.tensor(anchor_w, dtype=torch.float32),
        "anchor_d": torch.tensor(anchor_d, dtype=torch.long),
        "kl_t": torch.tensor(kl_t, dtype=torch.long),
        "kl_s": torch.tensor(kl_s, dtype=torch.long),
        "kl_w": torch.tensor(kl_w, dtype=torch.float32),
        "kl_d": torch.tensor(kl_d, dtype=torch.long),
        "kl_gt": torch.tensor(kl_gt, dtype=torch.long),
        "wavs": wavs_all,
        "langs": langs_all,
        "is_speech_utts": is_speech_all,
        "patches": patches_all,
        "grids": grids_all,
        "n_docs": len(docs),
        "n_tokens_S": len(s_ids),
        "n_tokens_T": len(t_ids),
        "domains": domains,
    }


class Stage1PackDataset(IterableDataset):
    def __init__(
        self,
        records: LazyJsonlEpisodeList,
        builder: PairedTeacherStudentBuilderQwen4,
        *,
        rank: int,
        world: int,
        start_fraction: float = 0.0,
        target_pack_tokens: int = 8192,
        max_pack_tokens: int = 12288,
        max_docs_per_pack: int = 40,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.records = records
        self.builder = builder
        self.rank = int(rank)
        self.world = int(world)
        self.start_fraction = max(0.0, min(0.98, float(start_fraction)))
        self.target_pack_tokens = int(target_pack_tokens)
        self.max_pack_tokens = int(max_pack_tokens)
        self.max_docs_per_pack = int(max_docs_per_pack)
        self.seed = int(seed)

    @staticmethod
    def _finalize_pack(docs: List[Dict[str, Any]], mode: str) -> Dict[str, Any]:
        pk = pack_paired_docs_cpu(docs)
        pk["pack_mode"] = mode
        pk["audio_sec"] = sum(float(sum(w.size for w in d["wavs"])) / 16000.0 for d in docs)
        return pk

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        g_stream = self.rank * nw + wid
        g_tot = self.world * nw
        rng = random.Random(self.seed + g_stream * 313)

        N = len(self.records)
        if N < g_tot:
            raise ValueError("Need at least one training episode per worker on each rank")
        start_idx = int(N * self.start_fraction)
        win_sz = max(g_tot * 32, 4096)

        ce_buf: List[Dict[str, Any]] = []
        kl_buf: List[Dict[str, Any]] = []
        ce_toks = kl_toks = 0
        epoch = 0

        while True:
            cur_start = start_idx if epoch == 0 else 0
            for w0 in range(cur_start, N, win_sz):
                w1 = min(N, w0 + win_sz)
                my_indices = list(range(w0 + g_stream, w1, g_tot))
                rng.shuffle(my_indices)
                for idx in my_indices:
                    rec = self.records[idx]
                    mode = "kl" if str(rec.get("loss_mode", "ce")).lower() == "kl" else "ce"
                    doc = self.builder.build_doc(rec, rng=rng, is_eval=False)

                    if doc is None:
                        raise ValueError(
                            f"Unusable episode at record {idx + 1}. Check lengths, audio_text and assistant body."
                        )

                    d_len = (
                        max(len(doc["t_ids"]), len(doc["s_ids"])) if mode == "kl" else len(doc["s_ids"])
                    )
                    if d_len > self.max_pack_tokens:
                        continue
                    if d_len >= self.target_pack_tokens:
                        yield self._finalize_pack([doc], mode)
                        continue
                    if mode == "ce":
                        if ce_buf and (
                            ce_toks + d_len > self.max_pack_tokens
                            or len(ce_buf) >= self.max_docs_per_pack
                        ):
                            yield self._finalize_pack(ce_buf, "ce")
                            ce_buf, ce_toks = [doc], d_len
                        else:
                            ce_buf.append(doc)
                            ce_toks += d_len
                            if ce_toks >= self.target_pack_tokens:
                                yield self._finalize_pack(ce_buf, "ce")
                                ce_buf, ce_toks = [], 0
                    else:
                        if kl_buf and (
                            kl_toks + d_len > self.max_pack_tokens
                            or len(kl_buf) >= self.max_docs_per_pack
                        ):
                            yield self._finalize_pack(kl_buf, "kl")
                            kl_buf, kl_toks = [doc], d_len
                        else:
                            kl_buf.append(doc)
                            kl_toks += d_len
                            if kl_toks >= self.target_pack_tokens:
                                yield self._finalize_pack(kl_buf, "kl")
                                kl_buf, kl_toks = [], 0
            epoch += 1


class Stage2PackDataset(IterableDataset):
    def __init__(
        self,
        records: LazyJsonlEpisodeList,
        builder: PairedTeacherStudentBuilderQwen4,
        *,
        rank: int,
        world: int,
        target_pack_tokens: int = 12288,
        max_pack_tokens: int = 16384,
        max_docs_per_pack: int = 48,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.records = records
        self.builder = builder
        self.rank = int(rank)
        self.world = int(world)
        self.target_pack_tokens = int(target_pack_tokens)
        self.max_pack_tokens = int(max_pack_tokens)
        self.max_docs_per_pack = int(max_docs_per_pack)
        self.seed = int(seed)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        g_stream = self.rank * nw + wid
        g_tot = self.world * nw
        rng = random.Random(self.seed + g_stream * 997)
        np_rng = np.random.default_rng(self.seed + g_stream * 997)

        N = len(self.records)
        my_idx = np.arange(g_stream, N, g_tot, dtype=np.int64)

        if not my_idx.size:
            raise ValueError("Need at least one training episode per worker on each rank")

        np_rng.shuffle(my_idx)
        buf: List[Dict[str, Any]] = []
        buf_toks = 0
        offset = 0
        while True:
            if offset == len(my_idx):
                np_rng.shuffle(my_idx)
                offset = 0
            rec_i = int(my_idx[offset])
            offset += 1
            rec = self.records[rec_i]
            doc = self.builder.build_doc(rec, rng=rng, is_eval=False)

            if doc is None:
                raise ValueError(
                    f"Unusable episode at record {rec_i + 1}. Check lengths, audio_text and assistant body."
                )
            d_len = max(len(doc["t_ids"]), len(doc["s_ids"]))
            if d_len > self.max_pack_tokens:
                continue
            if d_len >= self.target_pack_tokens:
                pk = pack_paired_docs_cpu([doc])
                pk["pack_mode"] = "kl"
                pk["audio_sec"] = float(sum(w.size for w in doc["wavs"])) / 16000.0
                yield pk
                continue
            if buf and (buf_toks + d_len > self.max_pack_tokens or len(buf) >= self.max_docs_per_pack):
                pk = pack_paired_docs_cpu(buf)
                pk["pack_mode"] = "kl"
                pk["audio_sec"] = sum(float(sum(w.size for w in x["wavs"])) / 16000.0 for x in buf)
                yield pk
                buf, buf_toks = [doc], d_len
            else:
                buf.append(doc)
                buf_toks += d_len
                if buf_toks >= self.target_pack_tokens:
                    pk = pack_paired_docs_cpu(buf)
                    pk["pack_mode"] = "kl"
                    pk["audio_sec"] = sum(float(sum(w.size for w in x["wavs"])) / 16000.0 for x in buf)
                    yield pk
                    buf, buf_toks = [], 0
