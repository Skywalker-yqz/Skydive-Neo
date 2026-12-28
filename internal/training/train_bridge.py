"""Fine-tune the Skydive-Neo bridge on local speech and GUI turns."""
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
import collections
import copy
import glob
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoTokenizer


import soundfile as sf
from skydive_paths import parse_model_args
from aut import AcousticPromptTokenizer
from aut import (  # noqa: E402
    build_15b_r_before_text,
    encode_wavs_15b_aut_fast,
    load_frozen_15b_audio_frontend,
)
from backbone_15b import Frozen15BBackbone, compute_full_rope, qwen_rms_norm, set_use_grouped_mm  # noqa: E402
from backbone_27b import Frozen27BBackbone, compute_partial_rope, set_use_fused_prim_ops  # noqa: E402
from optimizer import IntraNodeZeRO1AdamW, all_reduce_params_bf16_chunked  # noqa: E402
from bridges_skydive import SkydiveBridges  # noqa: E402
from causal_cam import CausalCAMExtractor  # noqa: E402
from operations import _meta_to_device, build_varlen_meta_cpu  # noqa: E402
from operations import _f15b_mixer_split, _f15b_moe_split, _pack_3frame_chunks  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402
from model_4t_av_gui import (  # noqa: E402
    PIXELS_1080P_MAX,
    PIXELS_1080P_MIN,
    PIXELS_720P_MAX,
    PIXELS_720P_MIN,
    QWEN38_IMAGE_TOKEN_ID,
    QWEN38_IM_END_ID,
    QWEN38_VISION_END_ID,
    QWEN38_VISION_START_ID,
    SLOT_NEUTRAL,
    FourTowerAVGUIModel,
    build_varlen_mrope_3d_cpu,
    encode_patchified_images_vit,
    load_frozen_qwen38_vit,
    patch_15b_aut_block_sdpa,
    pil_to_qwen38_patches_720p,
)
from helpers import estimate_au_chunks, set_cosine_lr
from optimizer import setup_dist


class LocalWavSource:
    """Read a user-supplied mono 16 kHz WAV. All relative media paths use the dataset directory."""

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


class PairedTeacherStudentBuilderV3:
    """Builds exact 1-to-1 aligned `(Teacher Pure-Text, Student Audio <N>)` episode dicts on CPU workers."""

    def __init__(
        self,
        tok_27b: Any,
        audio_idx: LocalWavSource,
        *,
        max_doc_tokens: int = 12288,
        max_anchor_tokens_per_turn: int = 16,
    ) -> None:
        self.tok = tok_27b
        self.audio_idx = audio_idx
        self.max_doc_tokens = int(max_doc_tokens)
        self.max_anchor_tokens_per_turn = int(max_anchor_tokens_per_turn)

        self.im_start_sys = self.tok.encode("<|im_start|>system\n", add_special_tokens=False)
        self.im_end_nl = self.tok.encode("<|im_end|>\n", add_special_tokens=False)
        self.im_start_user = self.tok.encode("<|im_start|>user\n", add_special_tokens=False)
        self.im_start_asst = self.tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.tr_open = self.tok.encode("<|im_start|>user\n<tool_response>\n", add_special_tokens=False)
        self.tr_close = self.tok.encode("\n</tool_response><|im_end|>\n", add_special_tokens=False)
        self.nl_ids = self.tok.encode("\n", add_special_tokens=False)
        self._sys_cache: Dict[str, List[int]] = {}

    def _encode_sys(self, sys_text: str) -> List[int]:
        cached = self._sys_cache.get(sys_text)
        if cached is None:
            cached = self.im_start_sys + self.tok.encode(sys_text, add_special_tokens=False) + self.im_end_nl
            if len(self._sys_cache) < 256:
                self._sys_cache[sys_text] = cached
        return cached

    def _patchify_images(self, img_paths: Sequence[str], img_res: str) -> Optional[Tuple[List[np.ndarray], List[Tuple[int, int, int]], List[int]]]:
        patches: List[np.ndarray] = []
        grids: List[Tuple[int, int, int]] = []
        vis_ids: List[int] = []
        if img_res == "1080p":
            max_px, min_px = PIXELS_1080P_MAX, PIXELS_1080P_MIN
        else:
            max_px, min_px = PIXELS_720P_MAX, PIXELS_720P_MIN
        for ip in img_paths:
            try:
                with Image.open(self.audio_idx.directory / ip) as im:
                    p_np, g_thw = pil_to_qwen38_patches_720p(im, max_pixels=max_px, min_pixels=min_px)
            except Exception:
                return None
            n_vis = (g_thw[1] // 2) * (g_thw[2] // 2)
            patches.append(p_np)
            grids.append(g_thw)
            vis_ids.extend([QWEN38_VISION_START_ID] + ([QWEN38_IMAGE_TOKEN_ID] * n_vis) + [QWEN38_VISION_END_ID])
        return patches, grids, vis_ids

    def build_doc(self, rec: Dict[str, Any], rng: random.Random, is_eval: bool = False) -> Optional[Dict[str, Any]]:
        turns = rec.get("turns") or []
        if not turns:
            return None

        sys_ids = list(self._encode_sys(rec.get("system") or "You are a helpful assistant."))
        t_ids: List[int] = list(sys_ids)
        s_ids: List[int] = list(sys_ids)
        a_src_local: List[int] = [-1] * len(sys_ids)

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
        ck_cursor = 0

        img_res = str(rec.get("img_res", "720p"))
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
                    _append_both(self.tok.encode(pref_txt, add_special_tokens=False))

                # DIVERGENCE POINT: Teacher gets EXACT spoken text; Student gets `<N> * c_u`!
                au_txt = str(turn.get("audio_text", "") or "").strip()
                if not au_txt:
                    return None
                au_text_ids = self.tok.encode(au_txt, add_special_tokens=False)
                if not au_text_ids:
                    return None
                t_ids.extend(au_text_ids)
                s_ids.extend([SLOT_NEUTRAL] * c_u)
                a_src_local.extend(range(ck_cursor, ck_cursor + c_u))
                ck_cursor += c_u
                wavs_doc.append(w16)
                langs_doc.append(str(turn.get("lang") or rec.get("lang") or "zh"))

                # Post-Audio Suffix + `<|im_end|>\n` (Anchor positions!)
                suf_txt = str(turn.get("text_suffix", "") or "")
                suf_ids = self.tok.encode(suf_txt, add_special_tokens=False) if suf_txt else []
                post_chunk = suf_ids + self.im_end_nl
                t_anc0, s_anc0 = _append_both(post_chunk)
                # Anchor on last up to 8 tokens of post-audio user suffix (`<|im_end|>\n` + tail)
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
                    _append_both(self.im_start_user + self.tok.encode(txt_u, add_special_tokens=False) + self.im_end_nl)

            elif role == "tool_response":
                _append_both(self.tr_open)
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
                    _append_both(self.tok.encode(txt_tr, add_special_tokens=False))
                _append_both(self.tr_close)

            elif role == "assistant":
                pref_a = str(turn.get("prefix", "<think>\n\n</think>\n\n"))
                hdr_ids = self.im_start_asst + self.tok.encode(pref_a, add_special_tokens=False)
                t_hdr0, s_hdr0 = _append_both(hdr_ids)
                if just_had_audio:
                    # Anchor directly on `<|im_start|>assistant\n<think>\n\n</think>\n\n` (critical pre-generation state!)
                    n_ha = min(len(hdr_ids), self.max_anchor_tokens_per_turn)
                    for k in range(len(hdr_ids) - n_ha, len(hdr_ids)):
                        anchor_t.append(t_hdr0 + k)
                        anchor_s.append(s_hdr0 + k)
                        anchor_w.append(1.2)
                    just_had_audio = False
                elif ck_cursor > 0 and asst_turn_idx >= 1 and float(turn.get("distill_weight", 1.0)) > 0.0:
                    # Long-horizon multi-step / multi-image anchor: prevent GDN/FA recurrent audio-text state drift across 4..18 screenshots!
                    n_ha = min(len(hdr_ids), 8)
                    anc_step_w = 0.80 if len(grids_list) >= 2 else 0.50
                    for k in range(len(hdr_ids) - n_ha, len(hdr_ids)):
                        anchor_t.append(t_hdr0 + k)
                        anchor_s.append(s_hdr0 + k)
                        anchor_w.append(anc_step_w)
                asst_turn_idx += 1

                body_txt = str(turn.get("body", "") or "").strip()
                if not body_txt:
                    continue
                body_ids = self.tok.encode(body_txt, add_special_tokens=False) + [QWEN38_IM_END_ID]
                # Cap single assistant turn distillation tokens for dense multi-doc packing
                if len(body_ids) > 1024:
                    body_ids = body_ids[:1023] + [QWEN38_IM_END_ID]
                t_b0, s_b0 = _append_both(body_ids + self.nl_ids)

                dw = float(turn.get("distill_weight", 1.0))
                if dw > 0.0:
                    # Exact next-token causal shift: position `b0 - 1 + j` predicts `body_ids[j]`!
                    for j, tid in enumerate(body_ids):
                        kl_t.append(t_b0 - 1 + j)
                        kl_s.append(s_b0 - 1 + j)
                        kl_w.append(dw)
                        kl_gt.append(int(tid))

        if ck_cursor == 0 or not kl_t:
            return None
        if max(len(t_ids), len(s_ids)) > self.max_doc_tokens:
            return None

        return {
            "domain": str(rec.get("domain", "general")),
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
        "patches": patches_all,
        "grids": grids_all,
        "n_docs": len(docs),
        "n_tokens_S": len(s_ids),
        "n_tokens_T": len(t_ids),
        "domains": domains,
    }


class PairedStreamDataset(IterableDataset):
    """Shuffle and pack the supplied records across ranks and CPU workers."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        builder: PairedTeacherStudentBuilderV3,
        *,
        rank: int,
        world: int,
        target_pack_tokens: int = 12288,
        max_pack_tokens: int = 16384,
        max_docs_per_pack: int = 24,
        seed: int = 20261218,
    ) -> None:
        super().__init__()
        self.records = records[rank::world] or records
        self.builder = builder
        self.target_pack_tokens = int(target_pack_tokens)
        self.max_pack_tokens = int(max_pack_tokens)
        self.max_docs_per_pack = int(max_docs_per_pack)
        self.seed = int(seed) + rank * 137

    def __iter__(self):
        winfo = torch.utils.data.get_worker_info()
        wid = winfo.id if winfo is not None else 0
        nw = winfo.num_workers if winfo is not None else 1
        my_recs = self.records[wid::nw] or self.records
        rng = random.Random(self.seed + wid * 997)
        order = list(range(len(my_recs)))

        buf: List[Dict[str, Any]] = []
        buf_toks = 0
        while True:
            accepted = False
            rng.shuffle(order)
            for idx in order:
                doc = self.builder.build_doc(my_recs[idx], rng=rng, is_eval=False)
                if doc is None:
                    continue
                d_len = max(len(doc["t_ids"]), len(doc["s_ids"]))
                if d_len > self.max_pack_tokens:
                    continue
                accepted = True
                if d_len >= self.target_pack_tokens:
                    yield pack_paired_docs_cpu([doc])
                    continue
                if buf and (buf_toks + d_len > self.max_pack_tokens or len(buf) >= self.max_docs_per_pack):
                    yield pack_paired_docs_cpu(buf)
                    buf = [doc]
                    buf_toks = d_len
                else:
                    buf.append(doc)
                    buf_toks += d_len
                    if buf_toks >= self.target_pack_tokens:
                        yield pack_paired_docs_cpu(buf)
                        buf = []
                        buf_toks = 0
            if not accepted:
                raise ValueError("No usable turns in this worker. Check WAV, images and token limits.")


def compute_paired_teacher_distill_loss(
    norm_S: torch.Tensor,          # [1, T_S, 5120] bf16 (differentiable Student)
    norm_T: torch.Tensor,          # [1, T_T, 5120] bf16 (frozen Pure-Text Teacher)
    pk: Dict[str, Any],
    lm_head_27b: torch.Tensor,     # [248320, 5120] bf16 (100% frozen!)
    *,
    w_kl: float = 1.0,
    w_asst_hid: float = 0.5,
    w_anchor_hid: float = 1.0,
    w_ce: float = 0.0,
    kl_temp: float = 1.0,
    chunk_size: int = 256,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact Full-Vocab Forward-KL + Post-Audio Anchor & Assistant Hidden-State Alignment (per-doc normalized)."""
    dev = norm_S.device
    hS = norm_S.reshape(-1, norm_S.shape[-1])
    hT = norm_T.detach().reshape(-1, norm_T.shape[-1])
    n_docs = int(pk["n_docs"])

    # 1) Post-Audio Anchor Hidden-State Alignment (Cosine + Smooth-L1)
    anc_t = pk["anchor_t"].to(dev, non_blocking=True)
    anc_s = pk["anchor_s"].to(dev, non_blocking=True)
    anc_w = pk["anchor_w"].to(dev, non_blocking=True)
    anc_d = pk["anchor_d"].to(dev, non_blocking=True)

    anc_loss = hS.sum() * 0.0
    anc_cos_mean = 0.0
    if anc_t.numel() > 0 and w_anchor_hid > 0.0:
        hs_a = hS.index_select(0, anc_s).float()
        ht_a = hT.index_select(0, anc_t).float()
        cos_a = F.cosine_similarity(hs_a, ht_a, dim=-1, eps=1e-6)
        sl1_a = F.smooth_l1_loss(hs_a, ht_a, reduction="none", beta=1.0).mean(dim=-1)
        vec_a = (1.0 - cos_a) + 0.15 * sl1_a
        a_num = torch.zeros((n_docs,), device=dev, dtype=torch.float32)
        a_den = torch.zeros((n_docs,), device=dev, dtype=torch.float32)
        a_num.scatter_add_(0, anc_d, vec_a * anc_w)
        a_den.scatter_add_(0, anc_d, anc_w)
        act_a = a_den > 0.0
        if bool(act_a.any().item()):
            anc_loss = (a_num[act_a] / a_den[act_a]).mean()
            anc_cos_mean = float(cos_a.detach().mean().item())

    # 2) Assistant Reply Exact Chunked Forward-KL + Hidden-State Direction Alignment
    kl_t = pk["kl_t"].to(dev, non_blocking=True)
    kl_s = pk["kl_s"].to(dev, non_blocking=True)
    kl_w = pk["kl_w"].to(dev, non_blocking=True)
    kl_d = pk["kl_d"].to(dev, non_blocking=True)
    kl_gt = pk["kl_gt"].to(dev, non_blocking=True)

    n_kl = int(kl_t.numel())
    if n_kl == 0:
        total = w_anchor_hid * anc_loss
        return total, {
            "loss": float(total.detach().item()),
            "kl": 0.0,
            "anc_hid": float(anc_loss.detach().item()),
            "anc_cos": anc_cos_mean,
            "asst_cos": 0.0,
            "teacher_acc": 0.0,
            "gt_ce": 0.0,
            "n_kl_tokens": 0.0,
        }

    hs_k = hS.index_select(0, kl_s)
    ht_k = hT.index_select(0, kl_t)

    # Assistant hidden-state cosine + smooth-l1
    hs_kf = hs_k.float()
    ht_kf = ht_k.float()
    cos_k = F.cosine_similarity(hs_kf, ht_kf, dim=-1, eps=1e-6)
    sl1_k = F.smooth_l1_loss(hs_kf, ht_kf, reduction="none", beta=1.0).mean(dim=-1)
    asst_hid_vec = (1.0 - cos_k) + 0.10 * sl1_k
    asst_cos_mean = float(cos_k.detach().mean().item())

    doc_kl_num = torch.zeros((n_docs,), device=dev, dtype=torch.float32)
    doc_hid_num = torch.zeros((n_docs,), device=dev, dtype=torch.float32)
    doc_ce_num = torch.zeros((n_docs,), device=dev, dtype=torch.float32)
    doc_den = torch.zeros((n_docs,), device=dev, dtype=torch.float32)

    doc_hid_num.scatter_add_(0, kl_d, asst_hid_vec * kl_w)
    doc_den.scatter_add_(0, kl_d, kl_w)

    inv_temp = 1.0 / max(1e-4, float(kl_temp))
    temp_sq = float(kl_temp) * float(kl_temp)
    teacher_match = 0
    ce_sum = 0.0

    for s in range(0, n_kl, chunk_size):
        e = min(n_kl, s + chunk_size)
        hc_s = hs_k[s:e].to(lm_head_27b.dtype)
        logits_s = F.linear(hc_s, lm_head_27b).float()
        log_ps = F.log_softmax(logits_s * inv_temp, dim=-1)

        with torch.no_grad():
            hc_t = ht_k[s:e].to(lm_head_27b.dtype)
            logits_t = F.linear(hc_t, lm_head_27b).float()
            log_pt = F.log_softmax(logits_t * inv_temp, dim=-1)
            pt = log_pt.exp()
            ent_t = -(pt * log_pt).sum(dim=-1)
            pred_t = logits_t.argmax(dim=-1)
            pred_s = logits_s.detach().argmax(dim=-1)
            teacher_match += int((pred_s == pred_t).sum().item())
            del logits_t, log_pt

        # Forward KL: sum_v p_t(v) * (log p_t(v) - log p_s(v))
        ce_ts = -(pt * log_ps).sum(dim=-1)
        kl_vec = (ce_ts - ent_t).clamp_min(0.0) * temp_sq

        wc = kl_w[s:e]
        dc = kl_d[s:e]
        doc_kl_num.scatter_add_(0, dc, kl_vec * wc)

        # Track GT CE (only backprop if w_ce > 0)
        if w_ce > 0.0:
            ce_vec = F.cross_entropy(logits_s, kl_gt[s:e], reduction="none")
            doc_ce_num.scatter_add_(0, dc, ce_vec * wc)
            ce_sum += float(ce_vec.detach().sum().item())
        else:
            with torch.no_grad():
                ce_sum += float(F.cross_entropy(logits_s.detach(), kl_gt[s:e], reduction="sum").item())
        del pt, logits_s, log_ps

    act_d = doc_den > 0.0
    kl_loss = (doc_kl_num[act_d] / doc_den[act_d]).mean()
    asst_hid_loss = (doc_hid_num[act_d] / doc_den[act_d]).mean()
    ce_loss = (doc_ce_num[act_d] / doc_den[act_d]).mean() if w_ce > 0.0 else (hS.sum() * 0.0)

    total_loss = (
        w_kl * kl_loss
        + w_asst_hid * asst_hid_loss
        + w_anchor_hid * anc_loss
        + w_ce * ce_loss
    )
    return total_loss, {
        "loss": float(total_loss.detach().item()),
        "kl": float(kl_loss.detach().item()),
        "anc_hid": float(anc_loss.detach().item()),
        "anc_cos": anc_cos_mean,
        "asst_cos": asst_cos_mean,
        "teacher_acc": float(teacher_match) / float(n_kl),
        "gt_ce": ce_sum / float(n_kl),
        "n_kl_tokens": float(n_kl),
    }


def _run_adapter_from_r_chunks(
    bridges: SkydiveBridges,
    *,
    r_station_chunks: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    stem_chunks: List[torch.Tensor],
    n_stem_expected: int,
    doc_ids_A: torch.Tensor,
    cam_chunks: torch.Tensor,
    cam_valid: torch.Tensor,
    rope_theta_27b: float,
    device: torch.device,
    do_ckpt: bool,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], Dict[str, torch.Tensor]]:
    """Run 16-station `Causal Audio Adapter` (`tower_A` + `link_R_A` + `r_stem_tap` + `cam_in`) on pre-extracted detached `15B acoustic trunk` chunks."""
    dtype = torch.bfloat16
    T_A = int(doc_ids_A.shape[1])
    mA = build_varlen_meta_cpu(doc_ids_A)
    posA, cuA, _, mlA = _meta_to_device(mA, device)
    cuA_cpu = mA["cu_seqlens"].tolist()
    rot_s = bridges.tower_A[0].rot_dim
    cosS, sinS = compute_partial_rope(posA, rot_s, rope_theta_27b)

    hA = bridges.init_emb_A.to(device=device, dtype=dtype).view(1, 1, bridges.d_side).expand(1, T_A, -1).contiguous()
    hA = hA + bridges.project_cam_in_A(cam_chunks, T_A, cam_valid_mask_A=cam_valid, dtype=dtype)
    if len(stem_chunks) == n_stem_expected:
        hA = hA + bridges.project_r_stem_tap(stem_chunks, dtype=dtype)

    a_station_feats: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def _a_station(st_idx: int, _hA: torch.Tensor):
        ly_A = bridges.tower_A[st_idx]
        lk_RA = bridges.link_R_A[st_idx]
        rc_n, rc_a, rc_n2, rc_m = r_station_chunks[st_idx]

        n_A = ly_A.pre_attn(_hA)
        dq_A, dk_A, dv_A = lk_RA.split_qkv_s(lk_RA.b2s_qkv.forward_pooled(rc_n).unsqueeze(0))
        o_A, a_A = ly_A.forward_mixer(n_A, cosS, sinS, cuA, mlA, dq=dq_A, dk=dk_A, dv=dv_A, cu_seqlens_cpu=cuA_cpu)
        o_A = o_A + lk_RA.b2s_o.forward_pooled(rc_a).unsqueeze(0).to(o_A.dtype)
        _hA = _hA + o_A

        dg_A, du_A = lk_RA.split_gu_s(lk_RA.b2s_ffn_gu.forward_pooled(rc_n2).unsqueeze(0))
        n2_A, mid_A = ly_A.forward_ffn_gu(_hA, dg=dg_A, du=du_A)
        dn_A = ly_A.forward_ffn_down(mid_A)
        if dn_A is not None:
            if lk_RA.b2s_ffn_dn is not None:
                dn_A = dn_A + lk_RA.b2s_ffn_dn.forward_pooled(rc_m).unsqueeze(0).to(dn_A.dtype)
            _hA = _hA + dn_A
        return _hA, n_A[0], a_A[0], n2_A[0], mid_A[0]

    for st_idx in range(bridges.n_stations):
        if do_ckpt and torch.is_grad_enabled():
            hA, na, aa, n2a, mida = checkpoint(
                lambda _x, _s=st_idx: _a_station(_s, _x), hA, use_reentrant=False
            )
        else:
            hA, na, aa, n2a, mida = _a_station(st_idx, hA)
        a_station_feats.append((na, aa, n2a, mida))

    a_heads = bridges.compute_a_heads(hA)
    return a_station_feats, a_heads


def run_hearing_on_pack(
    pk: Dict[str, Any],
    *,
    frontend_15b: Any,
    backbone_15b: Frozen15BBackbone,
    cam_ext: CausalCAMExtractor,
    tok_15b: Any,
    av_model: FourTowerAVGUIModel,
    device: torch.device,
    allow_adapter_grad: bool = False,
    ref_adapter_bridges: Optional[SkydiveBridges] = None,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], torch.Tensor, float]:
    """Run frozen `AuT -> 15B acoustic trunk -> CAM++` ONCE under `torch.no_grad()`, then run `Causal Audio Adapter + link_R_A`
    (differentiable with station checkpointing when `allow_adapter_grad=True`!), plus optional `<2ms`
    full-duplex EOT/SD (`gate_a` + `sd_head`) self-distillation against `ref_adapter_bridges` so EOT never drifts!"""
    wavs: List[np.ndarray] = pk["wavs"]
    langs: List[str] = pk["langs"]
    core = av_model.core
    dtype = torch.bfloat16

    with torch.no_grad():
        feats_aut = [encode_wavs_15b_aut_fast(frontend_15b, [w], pad_to_200_mel=True)[0] for w in wavs]
        r_after = tok_15b.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        eo_emb = backbone_15b.embed_ids(torch.tensor([r_after], dtype=torch.long))[0]

        r_embs: List[torch.Tensor] = []
        doc_ids_R_list: List[int] = []
        r_tap_list: List[int] = []
        r_spans: List[Tuple[int, int]] = []
        doc_ids_A_list: List[int] = []
        kept_chunks: List[int] = []

        r_base = 0
        tap_base = 0
        for u_i, (w_u, ft, lg) in enumerate(zip(wavs, feats_aut, langs)):
            F_i = int(ft.shape[0])
            assert F_i >= 1, f"Empty AuT frames for wav size={w_u.size}"
            C_i = (F_i + 2) // 3
            rb_txt = build_15b_r_before_text("generic", lg, generic_prompt=True)
            rb_ids = tok_15b.encode(rb_txt, add_special_tokens=False)
            rb_emb = backbone_15b.embed_ids(torch.tensor([rb_ids], dtype=torch.long))[0]

            ep_r = torch.cat([rb_emb, ft.to(device=device, dtype=rb_emb.dtype), eo_emb], dim=0)
            len_r = int(ep_r.shape[0])
            r_embs.append(ep_r)
            doc_ids_R_list.extend([u_i] * len_r)

            aud_start = r_base + len(rb_ids)
            r_tap_list.extend(range(aud_start, aud_start + F_i))
            r_spans.append((tap_base, tap_base + F_i))
            tap_base += F_i
            r_base += len_r

            doc_ids_A_list.extend([u_i] * C_i)
            kept_chunks.append(C_i)

        r_init = torch.cat(r_embs, dim=0).unsqueeze(0)
        doc_ids_R = torch.tensor([doc_ids_R_list], dtype=torch.long)
        r_tap_d = torch.tensor(r_tap_list, dtype=torch.long, device=device)
        doc_ids_A = torch.tensor([doc_ids_A_list], dtype=torch.long)
        cam_chunks = cam_ext.extract_chunk_240ms_512x2(wavs, kept_chunks).to(device=device)
        cam_valid = torch.ones((int(doc_ids_A.shape[1]),), dtype=torch.bool, device=device)

        mR = build_varlen_meta_cpu(doc_ids_R)
        posR, cuR, _, mlR = _meta_to_device(mR, device)
        cosR, sinR = compute_full_rope(posR, backbone_15b.cfg.head_dim, backbone_15b.cfg.rope_theta)

        stem_taps_set = set(core.r_stem_tap_layers)
        r_layer_to_st = {lr: si for si, lr in enumerate(core.r_coupled_layers)}
        stem_chunks: List[torch.Tensor] = []
        r_station_chunks: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = [None] * core.n_stations  # type: ignore[list-item]

        hR = r_init.to(device, dtype=dtype)
        for li_r in range(backbone_15b.cfg.num_layers):
            ly_R = backbone_15b.layers[li_r]
            if li_r in r_layer_to_st:
                st_idx = r_layer_to_st[li_r]
                n_R = ly_R.pre_attn_norm(hR)
                o_R, a_R, pf_moe_R = _f15b_mixer_split(ly_R, hR, cosR, sinR, cuR, mlR, n_pre=n_R)
                hR = hR + o_R
                n2_R = qwen_rms_norm(hR, ly_R.post_norm, ly_R.cfg.rms_norm_eps)
                hR, _, moe_out_R = _f15b_moe_split(ly_R, hR, pf_moe_R, dh_extra=None)
                rc_n = _pack_3frame_chunks(n_R[0].index_select(0, r_tap_d), r_spans).detach().clone()
                rc_a = _pack_3frame_chunks(a_R[0].index_select(0, r_tap_d), r_spans).detach().clone()
                rc_n2 = _pack_3frame_chunks(n2_R[0].index_select(0, r_tap_d), r_spans).detach().clone()
                rc_m = _pack_3frame_chunks(moe_out_R[0].index_select(0, r_tap_d), r_spans).detach().clone()
                r_station_chunks[st_idx] = (rc_n, rc_a, rc_n2, rc_m)
            else:
                hR = ly_R.forward_packed(hR, cosR, sinR, cuR, mlR)
                if li_r in stem_taps_set:
                    t_f = hR[0].index_select(0, r_tap_d).float()
                    t_n = (t_f * torch.rsqrt(t_f.square().mean(dim=-1, keepdim=True) + 1e-6)).to(dtype)
                    stem_chunks.append(_pack_3frame_chunks(t_n, r_spans).detach().clone())
        del hR, r_init, r_embs

        ref_heads: Optional[Dict[str, torch.Tensor]] = None
        if ref_adapter_bridges is not None:
            _, ref_heads = _run_adapter_from_r_chunks(
                ref_adapter_bridges,
                r_station_chunks=r_station_chunks,
                stem_chunks=stem_chunks,
                n_stem_expected=len(core.r_stem_tap_layers),
                doc_ids_A=doc_ids_A,
                cam_chunks=cam_chunks,
                cam_valid=cam_valid,
                rope_theta_27b=av_model.backbone_27b.cfg.rope_theta,
                device=device,
                do_ckpt=False,
            )

    use_grad_a = bool(allow_adapter_grad and torch.is_grad_enabled())
    with torch.set_grad_enabled(use_grad_a):
        a_feats, stu_heads = _run_adapter_from_r_chunks(
            av_model.bridges,
            r_station_chunks=r_station_chunks,
            stem_chunks=stem_chunks,
            n_stem_expected=len(core.r_stem_tap_layers),
            doc_ids_A=doc_ids_A,
            cam_chunks=cam_chunks,
            cam_valid=cam_valid,
            rope_theta_27b=av_model.backbone_27b.cfg.rope_theta,
            device=device,
            do_ckpt=use_grad_a,
        )
        a_heads_loss = torch.zeros((), device=device, dtype=torch.float32)
        gate_kl_val = 0.0
        if ref_heads is not None:
            # Preserve exact full-duplex EOT turn-taking (`gate_a_logits`) & speaker diarization (`sd_logits`)!
            ref_lp_g = F.log_softmax(ref_heads["gate_a_logits"].detach().float(), dim=-1)
            stu_lp_g = F.log_softmax(stu_heads["gate_a_logits"].float(), dim=-1)
            kl_g = (ref_lp_g.exp() * (ref_lp_g - stu_lp_g)).sum(dim=-1).clamp_min(0.0).mean()

            ref_lp_sd = F.log_softmax(ref_heads["sd_logits"].detach().float(), dim=-1)
            stu_lp_sd = F.log_softmax(stu_heads["sd_logits"].float(), dim=-1)
            kl_sd = (ref_lp_sd.exp() * (ref_lp_sd - stu_lp_sd)).sum(dim=-1).clamp_min(0.0).mean()

            a_heads_loss = kl_g + 0.25 * kl_sd
            gate_kl_val = float(kl_g.detach().item())

    return a_feats, a_heads_loss, gate_kl_val


@torch.no_grad()
def evaluate_validation_v3(
    val_packs: List[Dict[str, Any]],
    *,
    long_val_packs: Optional[List[Dict[str, Any]]] = None,
    ctrl_val_packs: Optional[List[Dict[str, Any]]] = None,
    ref_adapter_bridges: Optional[SkydiveBridges] = None,
    frontend_15b: Any,
    backbone_15b: Frozen15BBackbone,
    cam_ext: CausalCAMExtractor,
    tok_15b: Any,
    vit: Any,
    av_model: FourTowerAVGUIModel,
    device: torch.device,
) -> Dict[str, float]:
    kl_sum = acc_sum = cos_sum = gate_kl_sum = 0.0
    gui_kl_sum = gui_acc_sum = 0.0
    long_kl_sum = long_acc_sum = 0.0
    ctrl_kl_sum = ctrl_acc_sum = 0.0
    n_all = n_gui = n_long = n_ctrl = 0

    for pk in val_packs:
        a_feats, _, g_kl = run_hearing_on_pack(
            pk, frontend_15b=frontend_15b, backbone_15b=backbone_15b,
            cam_ext=cam_ext, tok_15b=tok_15b, av_model=av_model, device=device,
            allow_adapter_grad=False, ref_adapter_bridges=ref_adapter_bridges,
        )
        vis_emb, _ = encode_patchified_images_vit(vit, pk["patches"], pk["grids"], device=device, chunk_images=16)

        norm_T = av_model.forward_packed_128k(
            l_ids=pk["t_ids"], doc_ids_L=pk["doc_ids_T"], a_src_idx=None, a_station_feats=None,
            pos_3d_cpu=pk["pos_3d_T_cpu"], vis_embeds=vis_emb, station_ckpt=False,
        )
        norm_S = av_model.forward_packed_128k(
            l_ids=pk["s_ids"], doc_ids_L=pk["doc_ids_S"], a_src_idx=pk["a_src_idx"], a_station_feats=a_feats,
            pos_3d_cpu=pk["pos_3d_S_cpu"], vis_embeds=vis_emb, station_ckpt=False,
        )
        _, st = compute_paired_teacher_distill_loss(
            norm_S, norm_T, pk, av_model.backbone_27b.lm_head_L, chunk_size=512
        )
        kl_sum += st["kl"]
        acc_sum += st["teacher_acc"]
        cos_sum += st["asst_cos"]
        gate_kl_sum += g_kl
        n_all += 1
        if any(d == "gui" for d in pk["domains"]):
            gui_kl_sum += st["kl"]
            gui_acc_sum += st["teacher_acc"]
            n_gui += 1

    for lpk in (long_val_packs or []):
        a_feats_l, _, _ = run_hearing_on_pack(
            lpk, frontend_15b=frontend_15b, backbone_15b=backbone_15b,
            cam_ext=cam_ext, tok_15b=tok_15b, av_model=av_model, device=device,
            allow_adapter_grad=False, ref_adapter_bridges=None,
        )
        vis_emb_l, _ = encode_patchified_images_vit(vit, lpk["patches"], lpk["grids"], device=device, chunk_images=16)
        norm_Tl = av_model.forward_packed_128k(
            l_ids=lpk["t_ids"], doc_ids_L=lpk["doc_ids_T"], a_src_idx=None, a_station_feats=None,
            pos_3d_cpu=lpk["pos_3d_T_cpu"], vis_embeds=vis_emb_l, station_ckpt=False,
        )
        norm_Sl = av_model.forward_packed_128k(
            l_ids=lpk["s_ids"], doc_ids_L=lpk["doc_ids_S"], a_src_idx=lpk["a_src_idx"], a_station_feats=a_feats_l,
            pos_3d_cpu=lpk["pos_3d_S_cpu"], vis_embeds=vis_emb_l, station_ckpt=False,
        )
        _, st_l = compute_paired_teacher_distill_loss(
            norm_Sl, norm_Tl, lpk, av_model.backbone_27b.lm_head_L, chunk_size=512
        )
        long_kl_sum += st_l["kl"]
        long_acc_sum += st_l["teacher_acc"]
        n_long += 1

    for cpk in (ctrl_val_packs or []):
        a_feats_c, _, _ = run_hearing_on_pack(
            cpk, frontend_15b=frontend_15b, backbone_15b=backbone_15b,
            cam_ext=cam_ext, tok_15b=tok_15b, av_model=av_model, device=device,
            allow_adapter_grad=False, ref_adapter_bridges=None,
        )
        vis_emb_c, _ = encode_patchified_images_vit(vit, cpk["patches"], cpk["grids"], device=device, chunk_images=16)
        norm_Tc = av_model.forward_packed_128k(
            l_ids=cpk["t_ids"], doc_ids_L=cpk["doc_ids_T"], a_src_idx=None, a_station_feats=None,
            pos_3d_cpu=cpk["pos_3d_T_cpu"], vis_embeds=vis_emb_c, station_ckpt=False,
        )
        norm_Sc = av_model.forward_packed_128k(
            l_ids=cpk["s_ids"], doc_ids_L=cpk["doc_ids_S"], a_src_idx=cpk["a_src_idx"], a_station_feats=a_feats_c,
            pos_3d_cpu=cpk["pos_3d_S_cpu"], vis_embeds=vis_emb_c, station_ckpt=False,
        )
        _, st_c = compute_paired_teacher_distill_loss(
            norm_Sc, norm_Tc, cpk, av_model.backbone_27b.lm_head_L, chunk_size=512
        )
        ctrl_kl_sum += st_c["kl"]
        ctrl_acc_sum += st_c["teacher_acc"]
        n_ctrl += 1

    t_vec = torch.tensor(
        [
            kl_sum, acc_sum, cos_sum, float(n_all),
            gui_kl_sum, gui_acc_sum, float(n_gui),
            long_kl_sum, long_acc_sum, float(n_long),
            gate_kl_sum,
            ctrl_kl_sum, ctrl_acc_sum, float(n_ctrl),
        ],
        device=device,
        dtype=torch.float64,
    )
    if dist.is_initialized():
        dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
    na = max(1.0, float(t_vec[3].item()))
    ng = max(1.0, float(t_vec[6].item()))
    nl = max(1.0, float(t_vec[9].item()))
    nc = max(1.0, float(t_vec[13].item()))
    out_m = {
        "val_kl": float(t_vec[0].item()) / na,
        "val_teacher_acc": float(t_vec[1].item()) / na,
        "val_asst_cos": float(t_vec[2].item()) / na,
        "val_gui_kl": float(t_vec[4].item()) / ng if t_vec[6].item() > 0 else -1.0,
        "val_gui_acc": float(t_vec[5].item()) / ng if t_vec[6].item() > 0 else -1.0,
        "val_gate_kl": float(t_vec[10].item()) / na,
    }
    if t_vec[9].item() > 0:
        out_m["val_long_multiimg_kl"] = float(t_vec[7].item()) / nl
        out_m["val_long_multiimg_acc"] = float(t_vec[8].item()) / nl
    if t_vec[13].item() > 0:
        out_m["val_ctrl_edge_kl"] = float(t_vec[11].item()) / nc
        out_m["val_ctrl_edge_acc"] = float(t_vec[12].item()) / nc
    return out_m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, help="Optional validation JSONL")
    ap.add_argument("--long-val-jsonl", type=Path, help="Optional long-context validation JSONL")
    ap.add_argument("--ctrl-val-jsonl", type=Path, help="Optional control validation JSONL")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hotstart-ckpt", type=Path, help="Initial bridge checkpoint (default MODEL/internal/Skydive-Neo-Internal.safetensors)")
    ap.add_argument("--ref-adapter-ckpt", type=Path, help="Frozen Causal Audio Adapter reference (default MODEL/internal/Skydive-Neo-Internal.safetensors)")

    l0 = ap.add_mutually_exclusive_group()
    l0.add_argument("--enable-l0-embed-bridge", action="store_true", default=True)
    l0.add_argument("--disable-l0-embed-bridge", action="store_false", dest="enable_l0_embed_bridge")
    ap.add_argument("--no-l0-embed-bridge", action="store_false", dest="enable_l0_embed_bridge")
    ap.add_argument("--l0-embed-rank", type=int, default=192)
    ap.add_argument("--freeze-neutral-emb", action="store_true", default=False)
    ap.add_argument("--neutral-emb-lr-scale", type=float, default=0.1)
    adapter = ap.add_mutually_exclusive_group()
    adapter.add_argument("--unfreeze-adapter", action="store_true", default=True)
    adapter.add_argument("--freeze-adapter", action="store_false", dest="unfreeze_adapter")
    ap.add_argument("--adapter-lr-scale", type=float, default=0.35, help="LR multiplier for link_R_A + Causal Audio Adapter tower_A + r_stem_tap + cam_in")
    ap.add_argument("--w-a-heads-kl", type=float, default=0.30, help="Self-distillation KL weight keeping full-duplex EOT gate_a & sd_head locked to base Causal Audio Adapter")

    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--target-pack-tokens", type=int, default=14336)
    ap.add_argument("--max-pack-tokens", type=int, default=24576)
    ap.add_argument("--max-doc-tokens", type=int, default=24576)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--w-kl", type=float, default=1.0)
    ap.add_argument("--w-asst-hid", type=float, default=0.5)
    ap.add_argument("--w-anchor-hid", type=float, default=1.0)
    ap.add_argument("--w-ce", type=float, default=0.0)
    ap.add_argument("--anchor-reg-lambda", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--check", action="store_true", help="Check input paths and arguments on CPU and exit")
    args = parse_model_args(ap, mode="bridge")

    if not (args.dataset_dir / "train.jsonl").is_file():
        ap.error(f"Missing train.jsonl in {args.dataset_dir}")
    if args.num_workers < 0 or min(args.log_every, args.eval_every, args.save_every, args.grad_accum) < 1:
        ap.error("Use nonnegative --num-workers and positive logging, evaluation, save and accumulation intervals")
    for key in ("val_jsonl", "long_val_jsonl", "ctrl_val_jsonl"):
        path = getattr(args, key, None)
        if path is not None and not path.is_file():
            ap.error(f"Missing validation file {path}")
    train_recs = LazyJsonlEpisodeList(args.dataset_dir / "train.jsonl")
    if not len(train_recs):
        ap.error("train.jsonl is empty")
    if args.ref_adapter_ckpt and not args.ref_adapter_ckpt.is_file():
        ap.error("Expected a reference bridge file")

    if args.target_pack_tokens>args.max_pack_tokens or args.lr<=0 or not math.isfinite(args.lr) or args.grad_clip<=0 or not math.isfinite(args.grad_clip) or args.warmup_steps<0:
        ap.error("Check pack limits, learning rate, gradient clip and warmup")
    if args.check:
        print("Skydive-Neo-Internal training paths and arguments OK")
        return
    rank, world, local_rank, dev, shard_group = setup_dist()
    if dist.is_initialized() and shard_group is not None and dist.get_world_size(shard_group) > 8 and (world % 8 == 0):
        # On 16-GPU nodes, partition into two 8-GPU intra-node shard groups (`88 % 8 == 0` for 15B acoustic trunk MoE!)
        my_sub = rank // 8
        for si_g in range(world // 8):
            grp8 = dist.new_group(ranks=list(range(si_g * 8, (si_g + 1) * 8)))
            if si_g == my_sub:
                shard_group = grp8
    random.seed(args.seed + rank * 19)
    np.random.seed((args.seed + rank * 19) % (2**32 - 1))
    torch.manual_seed(args.seed + rank * 19)
    torch.cuda.manual_seed_all(args.seed + rank * 19)
    set_use_grouped_mm(True)
    set_use_fused_prim_ops(True)

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"=== Skydive-Neo Text-Teacher Distillation (ZERO Hard-CE Drift) | "
            f"world={world} steps={args.steps} ga={args.grad_accum} lr={args.lr} "
            f"l0_bridge={args.enable_l0_embed_bridge} w_kl={args.w_kl} w_asst_hid={args.w_asst_hid} "
            f"w_anc={args.w_anchor_hid} w_ce={args.w_ce} anc_reg={args.anchor_reg_lambda} ===",
            flush=True,
        )

    tok_15b = AcousticPromptTokenizer(args.m15_dir)
    tok_27b = AutoTokenizer.from_pretrained(str(args.vlm_dir), local_files_only=True)

    backbone_15b = Frozen15BBackbone(args.m15_dir, device=dev, shard_group=shard_group, load_lm_head=False)
    backbone_27b = Frozen27BBackbone(args.vlm_dir, device=dev, shard_group=shard_group)
    frontend_15b = patch_15b_aut_block_sdpa(load_frozen_15b_audio_frontend(str(args.m15_dir), device=dev))
    cam_ext = CausalCAMExtractor(weights_path=args.cam_weights, device=dev)
    vit = load_frozen_qwen38_vit(args.qwen38_dir, device=dev)

    hash_15_pre = backbone_15b.frozen_hash()
    hash_27_pre = backbone_27b.frozen_L_hash()

    bridges = SkydiveBridges(stage="desktop").to(dev)
    av_model = FourTowerAVGUIModel(
        backbone_27b=backbone_27b,
        bridges=bridges,
        vit=vit,
        backbone_15b=backbone_15b,
        L_bits=8,
        device=dev,
        enable_l0_embed_bridge=args.enable_l0_embed_bridge,
        l0_embed_rank=args.l0_embed_rank,
    )
    hs_path = args.hotstart_ckpt
    assert hs_path.is_file(), f"Hotstart checkpoint not found: {hs_path}"
    matched, tot = av_model.core.load_bridges_partial(hs_path)
    assert matched >= 453, f"Expected >=453 bridge tensors from {hs_path}, got {matched}/{tot}"
    n_trainable, n_frozen_br = av_model.freeze_all_except_link_a_l(
        freeze_neutral_emb=args.freeze_neutral_emb,
        unfreeze_adapter=args.unfreeze_adapter,
    )

    if dist.is_initialized():
        for p in bridges.parameters():
            dist.broadcast(p.data, src=0)
        dist.barrier()

    # Frozen reference Causal Audio Adapter teacher snapshot (~1.8 GB BF16, zero grad) to keep full-duplex EOT `gate_a` & `sd_head` 100% locked!
    ref_adapter_bridges: Optional[SkydiveBridges] = None
    if args.unfreeze_adapter and args.w_a_heads_kl > 0.0:
        from safetensors import safe_open

        ref_adapter_bridges = SkydiveBridges(stage="desktop").to(dev, dtype=torch.bfloat16)
        ref_ckpt_p = args.ref_adapter_ckpt if (args.ref_adapter_ckpt and args.ref_adapter_ckpt.is_file()) else hs_path
        with safe_open(str(ref_ckpt_p), framework="pt", device="cpu") as _rsf:
            ref_sd = {
                k: _rsf.get_tensor(k).to(device=dev, dtype=torch.bfloat16)
                for k in _rsf.keys()
                if not k.startswith("link_A_L")
            }
        ref_adapter_bridges.load_state_dict(ref_sd, strict=False)
        ref_adapter_bridges.eval()
        for p in ref_adapter_bridges.parameters():
            p.requires_grad_(False)

    # Save frozen base reference snapshot of pretrained bridges (`link_A_L.*`, `link_R_A.*`, `tower_A.*`) for L2 anchor regularization
    base_anchor_refs: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    if args.anchor_reg_lambda > 0.0:
        for name, p in bridges.named_parameters():
            if p.requires_grad and (
                name.startswith("link_A_L.") or name.startswith("link_R_A.") or name.startswith("tower_A.")
            ):
                base_anchor_refs.append((p, p.detach().clone()))

    if rank == 0:
        print(
            f"[INIT] Hotstarted {matched}/{tot} clean base keys from {hs_path} | "
            f"trainable={n_trainable/1e6:.2f}M (l0_bridge={args.enable_l0_embed_bridge}, "
            f"unfreeze_adapter={args.unfreeze_adapter}, adapter_lr_scale={args.adapter_lr_scale}, "
            f"w_a_heads_kl={args.w_a_heads_kl}), frozen_bridge={n_frozen_br/1e6:.2f}M",
            flush=True,
        )

    audio_idx = LocalWavSource(args.dataset_dir)
    builder = PairedTeacherStudentBuilderV3(tok_27b, audio_idx, max_doc_tokens=args.max_doc_tokens)
    val_rng = random.Random(args.seed + 777)

    def validation_packs(path):
        if path is None:
            return []
        records = LazyJsonlEpisodeList(path)
        packs = []
        for record in records[rank::world] or records:
            doc = builder.build_doc(record, rng=val_rng, is_eval=True)
            if doc is not None:
                packs.append(pack_paired_docs_cpu([doc]))
        n_packs = torch.tensor([len(packs)], dtype=torch.long, device=dev)
        if dist.is_initialized():
            dist.all_reduce(n_packs, op=dist.ReduceOp.MIN)
        if not n_packs.item():
            raise ValueError(f"No usable validation packs in {path}")
        return packs[:int(n_packs.item())]

    val_packs = validation_packs(args.val_jsonl)
    long_val_packs = validation_packs(args.long_val_jsonl)
    ctrl_val_packs = validation_packs(args.ctrl_val_jsonl)

    ds_train = PairedStreamDataset(
        train_recs, builder, rank=rank, world=world,
        target_pack_tokens=args.target_pack_tokens, max_pack_tokens=args.max_pack_tokens,
        max_docs_per_pack=24, seed=args.seed + 11,
    )
    dl_train = iter(DataLoader(ds_train, batch_size=None, num_workers=args.num_workers, prefetch_factor=4 if args.num_workers else None, persistent_workers=bool(args.num_workers)))

    # Differential parameter groups:
    #   - 1.00x LR: `link_A_L.*` + `link_A_L_embed.*`
    #   - `adapter_lr_scale` (0.35x LR): `link_R_A.*` + `tower_A.*` + `r_stem_tap_*` + `cam_in_*` + `init_emb_A`
    #   - `neutral_emb_lr_scale` (0.10x LR): `neutral_emb_L`
    al_params: List[torch.nn.Parameter] = []
    adapter_params: List[torch.nn.Parameter] = []
    neutral_params: List[torch.nn.Parameter] = []
    for name, p in bridges.named_parameters():
        if not p.requires_grad:
            continue
        if name == "neutral_emb_L":
            neutral_params.append(p)
        elif name.startswith("link_A_L.") or name.startswith("link_A_L_embed."):
            al_params.append(p)
        else:
            adapter_params.append(p)
    trainable_params = al_params + adapter_params + neutral_params

    param_groups = [{"params": al_params, "lr": args.lr, "weight_decay": 0.01, "lr_scale": 1.0}]
    if adapter_params:
        param_groups.append({"params": adapter_params, "lr": args.lr * args.adapter_lr_scale, "weight_decay": 0.01, "lr_scale": float(args.adapter_lr_scale)})
    if neutral_params:
        param_groups.append({"params": neutral_params, "lr": args.lr * args.neutral_emb_lr_scale, "weight_decay": 0.0, "lr_scale": float(args.neutral_emb_lr_scale)})

    opt = IntraNodeZeRO1AdamW(param_groups, shard_group=shard_group)

    def _save_ckpt(tag: str, step_num: int, extra: Optional[Dict[str, Any]] = None) -> None:
        if rank != 0:
            return
        meta = {
            "step": step_num,
            "version": "Skydive-Neo",
            "l0_embed_bridge": bool(args.enable_l0_embed_bridge),
            "trainable_M": round(n_trainable / 1e6, 2),
            **(extra or {}),
        }
        fp_b = av_model.core.save_bridges(args.out_dir, tag, extra_meta=meta)
        msg = f"[SAVE] {fp_b.name}"
        print(msg, flush=True)

    best_val_kl = 1e9
    if val_packs:
        v0 = evaluate_validation_v3(
            val_packs, long_val_packs=long_val_packs, ctrl_val_packs=ctrl_val_packs,
            ref_adapter_bridges=ref_adapter_bridges,
            frontend_15b=frontend_15b, backbone_15b=backbone_15b,
            cam_ext=cam_ext, tok_15b=tok_15b, vit=vit, av_model=av_model, device=dev,
        )
        if rank == 0:
            print(f"[VAL step=0 (clean hotstart)] { {k: round(v, 4) for k, v in v0.items()} }", flush=True)
        best_val_kl = v0["val_kl"]

    metrics_path = args.out_dir / "metrics.jsonl"
    av_model.train()

    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        cur_lr = set_cosine_lr(opt, step, args.steps, args.warmup_steps, args.lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * float(pg.get("lr_scale", 1.0))
        opt.zero_grad(set_to_none=True)

        t_data = t_gpu = 0.0
        toks_step = 0
        docs_step = 0
        kl_acc: List[float] = []
        anc_acc: List[float] = []
        acc_acc: List[float] = []
        cos_acc: List[float] = []
        gate_kl_acc: List[float] = []

        for mi in range(args.grad_accum):
            td0 = time.perf_counter()
            pk = next(dl_train)
            t_data += time.perf_counter() - td0

            tg0 = time.perf_counter()
            # 1) Frozen `15B acoustic trunk` + Differentiable `link_R_A + Causal Audio Adapter` (when unfrozen) + EOT `gate_a` consistency + shared ViT
            a_feats, a_heads_loss, g_kl_val = run_hearing_on_pack(
                pk, frontend_15b=frontend_15b, backbone_15b=backbone_15b,
                cam_ext=cam_ext, tok_15b=tok_15b, av_model=av_model, device=dev,
                allow_adapter_grad=args.unfreeze_adapter,
                ref_adapter_bridges=ref_adapter_bridges,
            )
            vis_emb, _ = encode_patchified_images_vit(vit, pk["patches"], pk["grids"], device=dev, chunk_images=16)

            # 2) Frozen Pure-Text Teacher pass (`torch.no_grad()`, ZERO bridge injection!)
            with torch.no_grad():
                norm_T = av_model.forward_packed_128k(
                    l_ids=pk["t_ids"],
                    doc_ids_L=pk["doc_ids_T"],
                    a_src_idx=None,
                    a_station_feats=None,
                    pos_3d_cpu=pk["pos_3d_T_cpu"],
                    vis_embeds=vis_emb,
                    station_ckpt=False,
                )

            # 3) Audio Student pass (`link_R_A + Causal Audio Adapter + link_A_L + link_A_L_embed` differentiable!)
            norm_S = av_model.forward_packed_128k(
                l_ids=pk["s_ids"],
                doc_ids_L=pk["doc_ids_S"],
                a_src_idx=pk["a_src_idx"],
                a_station_feats=a_feats,
                pos_3d_cpu=pk["pos_3d_S_cpu"],
                vis_embeds=vis_emb,
                station_ckpt=True,
            )

            loss, st = compute_paired_teacher_distill_loss(
                norm_S,
                norm_T,
                pk,
                backbone_27b.lm_head_L,
                w_kl=args.w_kl,
                w_asst_hid=args.w_asst_hid,
                w_anchor_hid=args.w_anchor_hid,
                w_ce=args.w_ce,
                chunk_size=512,
            )
            if args.unfreeze_adapter and args.w_a_heads_kl > 0.0:
                loss = loss + float(args.w_a_heads_kl) * a_heads_loss
            (loss / float(args.grad_accum)).backward()

            toks_step += int(pk["n_tokens_S"])
            docs_step += int(pk["n_docs"])
            kl_acc.append(st["kl"])
            anc_acc.append(st["anc_hid"])
            acc_acc.append(st["teacher_acc"])
            cos_acc.append(st["asst_cos"])
            gate_kl_acc.append(g_kl_val)
            t_gpu += time.perf_counter() - tg0

        if dist.is_initialized() and world > 1:
            for p in trainable_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p.data)
            all_reduce_params_bf16_chunked(trainable_params, world)

        # L2 anchor regularization toward the initial bridge
        if base_anchor_refs and args.anchor_reg_lambda > 0.0:
            lam = float(args.anchor_reg_lambda)
            for p, p0 in base_anchor_refs:
                if p.grad is not None:
                    p.grad.add_(p.data - p0, alpha=lam)

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item())
        opt.step()
        dt = time.perf_counter() - t0

        if rank == 0 and (step % args.log_every == 0 or step == 1 or step == args.steps):
            gpu_busy_pct = 100.0 * t_gpu / max(1e-4, dt)
            mem_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
            rec_log = {
                "step": step,
                "kl": round(sum(kl_acc) / max(1, len(kl_acc)), 4),
                "anc_hid": round(sum(anc_acc) / max(1, len(anc_acc)), 4),
                "teacher_acc": round(sum(acc_acc) / max(1, len(acc_acc)), 4),
                "asst_cos": round(sum(cos_acc) / max(1, len(cos_acc)), 4),
                "gate_kl": round(sum(gate_kl_acc) / max(1, len(gate_kl_acc)), 5),
                "gnorm": round(gnorm, 3),
                "lr": round(cur_lr, 7),
                "docs_r0": docs_step,
                "toks_r0": toks_step,
                "dt_s": round(dt, 2),
                "t_data_s": round(t_data, 2),
                "gpu_busy_pct": round(gpu_busy_pct, 1),
                "max_vram_gb": round(mem_gb, 1),
            }
            print(f"[TRAIN] {rec_log}", flush=True)
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec_log) + "\n")

        if step % args.eval_every == 0 or step == args.steps:
            av_model.eval()
            if val_packs:
                vm = evaluate_validation_v3(
                    val_packs, long_val_packs=long_val_packs, ctrl_val_packs=ctrl_val_packs,
                    ref_adapter_bridges=ref_adapter_bridges,
                    frontend_15b=frontend_15b, backbone_15b=backbone_15b,
                    cam_ext=cam_ext, tok_15b=tok_15b, vit=vit, av_model=av_model, device=dev,
                )
                if rank == 0:
                    print(f"[VAL step={step}] { {k: round(v, 4) for k, v in vm.items()} } (best_kl={best_val_kl:.4f})", flush=True)
                    if vm["val_kl"] < best_val_kl:
                        best_val_kl = vm["val_kl"]
                        _save_ckpt("best", step, {k: round(v, 4) for k, v in vm.items()})
            av_model.train()

        if step % args.save_every == 0 or step == args.steps:
            _save_ckpt(f"s{step:04d}", step)

    assert backbone_15b.frozen_hash() == hash_15_pre, "15B acoustic trunk mutated!"
    assert backbone_27b.frozen_L_hash() == hash_27_pre, "27B L mutated!"
    if rank == 0:
        print("[COMPLETE] Skydive-Neo Distillation finished & frozen hashes verified!", flush=True)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
