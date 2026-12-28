# -*- coding: utf-8 -*-
"""Hard-block attention (Block-B) for the qwen3_omni audio encoder.

Adapted to the
``Qwen3OmniMoeAudioEncoder`` used by the AuT frontend.  Within each block of
``B`` encoder frames attention is bidirectional; across blocks it is purely
causal (past blocks visible, future blocks masked).

Legacy ``pre_encoder`` mode trims native rows to ``floor(L_i/8)`` before
the encoder and retains native attention-window boundaries. AuT
``post_encoder`` mode retains native rows through every encoder layer,
uses a separate causal attention region for each complete sample, then
selects 104-to-100 rows per 8-second window before the output projections.
Both modes produce exactly ``floor(L_i/8)`` output rows per sample.

Block masks are additive and require eager attention; flash_attention_2 / sdpa
ignore custom 4-D masks, so ``apply_block_mask_patch`` forces eager.
"""
from __future__ import annotations

import logging
import types
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers.modeling_outputs import BaseModelOutput

try:
    from .audio_contract import align_packed_hidden_states_12p5hz
except ImportError:
    from audio_contract import align_packed_hidden_states_12p5hz

_LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Frame-length formulas (must stay in sync with modeling.py)
# ---------------------------------------------------------------------------

def _output_lengths_13hz(input_lengths: torch.Tensor) -> torch.Tensor:
    """13 Hz encoder output lengths from mel-frame lengths (official formula).

    Mirrors ``modeling._compute_audio_output_lengths`` with frame_rate 13.
    """
    input_lengths = input_lengths.long()
    leave = input_lengths % 100
    feat = (leave - 1) // 2 + 1
    out = ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13
    return out.to(dtype=torch.long)


def _feat_extract_output_lengths(input_lengths: torch.Tensor) -> torch.Tensor:
    """Whisper-style conv frontend output lengths (3 stride-2 convs, 1 channel conv)."""
    input_lengths = (input_lengths - 1) // 2 + 1
    input_lengths = (input_lengths - 1) // 2 + 1
    input_lengths = (input_lengths - 1) // 2 + 1
    return input_lengths.to(dtype=torch.long)


# ---------------------------------------------------------------------------
# MaskSpec
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BlockMaskSpec:
    """Hard-block attention geometry.

    Parameters
    ----------
    block : int
        Block size B in encoder frames (12.5 Hz grid: 1 frame ≈ 80 ms).
    left : int or None
        Left window size W in encoder frames.  ``None`` means no left
        truncation (see all past blocks).  A finite value caps the visible
        history.
    region : str
        ``"native"`` — respect the cu_seqlens attention windows.
        ``"global"`` — treat the entire sequence as one window.
    """

    block: int
    left: Optional[int] = None
    region: str = "native"

    def __post_init__(self) -> None:
        if self.block < 1:
            raise ValueError(f"block must be >= 1, got {self.block}")
        if self.region not in {"native", "global"}:
            raise ValueError(f"region must be 'native' or 'global', got {self.region!r}")

    def label(self) -> str:
        left = "inf" if self.left is None else str(self.left)
        return f"block_B{self.block}_left{left}_{self.region}"


# ---------------------------------------------------------------------------
# Boolean visibility / mask construction
# ---------------------------------------------------------------------------

def _allow_matrix_block(
    length: int,
    B: int,
    left: Optional[int] = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Boolean visibility matrix (L, L) for a single region with hard blocks.

    Frame *i* (query) can see frame *j* (key) iff *j* belongs to a block ≤ the
    block containing *i* AND *j* is within the left window (if set).
    Returns ``True`` where key is visible to query.
    """
    i = torch.arange(length, device=device).unsqueeze(1)  # (L, 1)
    j = torch.arange(length, device=device).unsqueeze(0)  # (1, L)
    blk_i = i // B
    j_max = (blk_i + 1) * B - 1
    allow = j <= j_max
    if left is not None:
        allow = allow & (j >= i - left + 1)
    return allow


def _region_bounds(cu_seqlens: torch.Tensor, region: str) -> List[tuple[int, int]]:
    """Split *cu_seqlens* into attention regions."""
    if region == "global":
        return [(0, int(cu_seqlens[-1].item()))]
    cu = cu_seqlens.tolist()
    return [(int(cu[k - 1]), int(cu[k])) for k in range(1, len(cu))]


def _build_block_layer_mask(
    spec: BlockMaskSpec,
    cu_seqlens: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Build a single additive mask (1, 1, T, T) shared by every layer."""
    total = int(cu_seqlens[-1].item())
    neg = torch.finfo(dtype).min
    mask = torch.full((total, total), neg, device=device, dtype=dtype)
    for s, e in _region_bounds(cu_seqlens, spec.region):
        length = e - s
        allow = _allow_matrix_block(length, spec.block, spec.left, device=device)
        mask[s:e, s:e] = torch.where(
            allow,
            torch.zeros((), device=device, dtype=dtype),
            torch.full((), neg, device=device, dtype=dtype),
        )
    return mask[None, None, :, :]  # (1, 1, T, T)


# ---------------------------------------------------------------------------
# Conv frontend (replica of official, per-sample 12.5 Hz trim)
# ---------------------------------------------------------------------------

def _conv_frontend(
    audio_tower: nn.Module,
    input_features: torch.Tensor,
    feature_lens: torch.Tensor,
    align_80ms: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Official Qwen3-Omni conv frontend.

    Returns ``(hidden_states, cu_seqlens)`` where *hidden_states* has shape
    ``(T_enc, d_model)`` and *cu_seqlens* is an int32 tensor of region
    boundaries.

    With ``align_80ms=True`` the 13 Hz padding frames are trimmed per sample
    to the exact 12.5 Hz grid (``floor(L_i/8)`` frames for sample ``i``) and
    the attention windows are rebuilt on that grid (8 s =
    ``n_window_infer // 8`` = 100 frames, not the official 13 Hz ``13*8=104``
    which would leak an extra 320 ms of future context per window).  Sample
    boundaries always coincide with region boundaries.
    """
    # 3 stride-2 convs (see _feat_extract_output_lengths); transformers 4.57.x
    # `_get_feat_extract_output_lengths` only models 2 convs and returns a
    # tuple, which mismatches this encoder's actual conv stack.
    aftercnn_lens = _feat_extract_output_lengths(feature_lens)
    n_win2 = audio_tower.n_window * 2
    chunk_num = torch.ceil(feature_lens / n_win2).long()
    chunk_lengths = torch.tensor(
        [n_win2] * int(chunk_num.sum()),
        dtype=torch.long,
        device=feature_lens.device,
    )
    tail_chunk_index = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
    chunk_lengths[tail_chunk_index] = feature_lens % n_win2
    chunk_lengths[chunk_lengths == 0] = n_win2

    chunk_list = input_features.T.split(chunk_lengths.tolist(), dim=0)
    padded_feature = nn.utils.rnn.pad_sequence(chunk_list, batch_first=True).transpose(1, 2)
    feature_lens_after_cnn = _feat_extract_output_lengths(chunk_lengths)
    padded_mask_after_cnn = nn.utils.rnn.pad_sequence(
        [torch.ones(int(length), dtype=torch.bool, device=padded_feature.device)
         for length in feature_lens_after_cnn],
        batch_first=True,
    )
    padded_feature = padded_feature.unsqueeze(1)
    padded_embeds = []
    for chunk in padded_feature.split(audio_tower.conv_chunksize, dim=0):
        e = F.gelu(audio_tower.conv2d1(chunk))
        e = F.gelu(audio_tower.conv2d2(e))
        e = F.gelu(audio_tower.conv2d3(e))
        padded_embeds.append(e)
    padded_embed = torch.cat(padded_embeds, dim=0)
    b, c, f, t = padded_embed.size()
    padded_embed = audio_tower.conv_out(
        padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
    )
    positional_embedding = (
        audio_tower.positional_embedding.positional_embedding[: padded_embed.shape[1], :]
        .unsqueeze(0)
        .to(padded_embed.dtype)
    )
    padded_embed = padded_embed + positional_embedding
    hidden_states = padded_embed[padded_mask_after_cnn]

    if align_80ms:
        # Per-sample trim: sample i contributes exactly floor(L_i / 8) frames.
        # Its 13 Hz output segment length is n13_i; floor(L_i/8) <= n13_i
        # always holds (13 Hz emits >= 1 frame per 8 mel frames).
        lens = feature_lens.long().tolist()
        n13_list = _output_lengths_13hz(feature_lens).tolist()
        target_per_sample = [L // 8 for L in lens]
        pieces = []
        offset = 0
        for n13, t_i in zip(n13_list, target_per_sample):
            pieces.append(hidden_states[offset : offset + t_i])
            offset += n13
        hidden_states = torch.cat(pieces, dim=0)

        window_aftercnn = audio_tower.n_window_infer // 8
        cu_chunk_lens = [0]
        for t_i in target_per_sample:
            cu_chunk_lens += [window_aftercnn] * (t_i // window_aftercnn)
            remainder = t_i % window_aftercnn
            if remainder != 0:
                cu_chunk_lens += [remainder]
        cu_seqlens = torch.tensor(cu_chunk_lens, device=hidden_states.device).cumsum(
            -1, dtype=torch.int32
        )
        return hidden_states, cu_seqlens

    cu_chunk_lens = [0]
    window_aftercnn = padded_mask_after_cnn.shape[-1] * (
        audio_tower.n_window_infer // n_win2
    )
    for cnn_len in aftercnn_lens:
        cu_chunk_lens += [window_aftercnn] * (int(cnn_len) // window_aftercnn)
        remainder = int(cnn_len) % window_aftercnn
        if remainder != 0:
            cu_chunk_lens += [remainder]
    cu_seqlens = torch.tensor(cu_chunk_lens, device=hidden_states.device).cumsum(
        -1, dtype=torch.int32
    )
    return hidden_states, cu_seqlens


def _head_project(audio_tower: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Bridge projection: ln_post → proj1 → act → proj2."""
    hidden_states = audio_tower.ln_post(hidden_states)
    hidden_states = audio_tower.proj1(hidden_states)
    hidden_states = audio_tower.act(hidden_states)
    hidden_states = audio_tower.proj2(hidden_states)
    return hidden_states


# ---------------------------------------------------------------------------
# Patched forward
# ---------------------------------------------------------------------------

def make_block_forward(audio_tower: nn.Module, spec: BlockMaskSpec, align_80ms: bool = False,
                       frame_align_position: str = 'pre_encoder', block_region: str = 'native'):
    """Build a replacement ``forward`` for the audio encoder applying
    hard-block attention masks (with optional 12.5 Hz per-sample trim)."""

    def forward(self, input_features, feature_lens=None, aftercnn_lens=None):
        hidden_states, cu_seqlens = _conv_frontend(
            self, input_features, feature_lens,
            align_80ms=align_80ms and frame_align_position == 'pre_encoder'
        )

        if frame_align_position == 'post_encoder':
            source_lens = _output_lengths_13hz(feature_lens).long()
            mask_cu_seqlens = F.pad(source_lens.cumsum(0), (1, 0)).to(torch.int32)
        else:
            mask_cu_seqlens = cu_seqlens

        # Build the block mask once (all layers share the same geometry).
        block_mask = _build_block_layer_mask(
            spec,
            mask_cu_seqlens,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        masks = [block_mask] * len(self.layers)

        for layer_idx, encoder_layer in enumerate(self.layers):
            layer_outputs = encoder_layer(
                hidden_states,
                cu_seqlens,
                attention_mask=masks[layer_idx],
            )
            hidden_states = layer_outputs[0]

        if frame_align_position == 'post_encoder':
            native_window = int(_output_lengths_13hz(feature_lens.new_tensor([self.n_window_infer]))[0])
            hidden_states = align_packed_hidden_states_12p5hz(
                hidden_states, source_lens, feature_lens.long() // 8,
                source_window_frames=native_window, target_window_frames=self.n_window_infer // 8)
        hidden_states = _head_project(self, hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states)

    return forward


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def apply_block_mask_patch(
    audio_tower: nn.Module,
    *,
    B: int,
    left: Optional[int] = None,
    align_80ms: bool = False,
    frame_align_position: str = 'pre_encoder',
    block_region: Optional[str] = None,
) -> BlockMaskSpec:
    """Monkey-patch ``audio_tower.forward`` to use hard-block attention with block size *B*.

    Parameters
    ----------
    audio_tower : nn.Module
        The ``Qwen3OmniMoeAudioEncoder`` module.
    B : int
        Block size in encoder frames (12.5 Hz grid: B=2 → 160 ms blocks).
    left : int or None
        Left window size.  ``None`` (default) means no truncation — every
        block can see all past blocks.
    align_80ms : bool
        Produce the exact 12.5 Hz grid per sample (one frame per 80 ms).
    frame_align_position : str
        ``pre_encoder`` retains legacy trimming. ``post_encoder`` selects
        rows after all encoder layers and before ln_post/proj1/proj2.
    block_region : str or None
        Legacy ``native`` windows, or complete ``sample`` regions in post mode.

    Returns
    -------
    BlockMaskSpec
        The resolved spec (for logging / inspection).
    """
    if frame_align_position not in ('pre_encoder', 'post_encoder'):
        raise ValueError(f'Unsupported audio frame alignment: {frame_align_position}')
    block_region = block_region or ('sample' if frame_align_position == 'post_encoder' else 'native')
    if frame_align_position == 'post_encoder' and (not align_80ms or block_region != 'sample'):
        raise ValueError('Post-encoder alignment requires align_80ms and sample attention regions')
    if frame_align_position == 'pre_encoder' and block_region != 'native':
        raise ValueError('Legacy pre-encoder alignment requires native attention regions')
    spec = BlockMaskSpec(block=B, left=left, region="native")

    # Block masks are additive and require eager attention; flash_attention_2
    # and sdpa ignore custom 4-D masks.
    audio_tower.config._attn_implementation = "eager"
    audio_tower.forward = types.MethodType(
        make_block_forward(audio_tower, spec, align_80ms=align_80ms,
                           frame_align_position=frame_align_position, block_region=block_region), audio_tower
    )
    audio_tower.audio_frame_align_position = frame_align_position
    audio_tower.audio_block_region = block_region

    num_layers = len(audio_tower.layers)
    _LOGGER.info(
        "Applied block-B attention mask | B=%d left=%s layers=%d region=%s align_80ms=%s",
        B,
        "inf" if left is None else str(left),
        num_layers,
        spec.region,
        align_80ms,
    )
    return spec
