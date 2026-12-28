"""Image patchification, token layout and three-axis rotary positions."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np
import torch
from PIL import Image

QWEN_IMAGE_TOKEN_ID = 248056
QWEN_VIDEO_TOKEN_ID = 248057
QWEN_VISION_START_ID = 248053
QWEN_VISION_END_ID = 248054
QWEN_IM_START_ID = 248045
QWEN_IM_END_ID = 248046
QWEN_THINK_OPEN_ID = 248068
QWEN_THINK_CLOSE_ID = 248069
SLOT_NEUTRAL = -1

# 720P pixel budget aligned to 32x32 (`patch_size=16 * merge_size=2 = 32`):
# 1280x720 -> smart_resize -> 1280x704 (880 toks) or 1280x736 (920 toks).
PIXELS_720P_MIN = 256 * 32 * 32  # 262,144
PIXELS_720P_MAX = 40 * 23 * 32 * 32  # 942,080 (1280x736 = 920 visual tokens max per frame)

PIXELS_1080P_MIN = 64 * 32 * 32  # 65,536
PIXELS_1080P_MAX = 60 * 34 * 32 * 32  # 2,088,960 (1920x1088 = 2040 visual tokens max per frame)


def smart_resize_32(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = PIXELS_720P_MIN,
    max_pixels: int = PIXELS_720P_MAX,
) -> Tuple[int, int]:
    """Exact Qwen2VL/Qwen3VL `smart_resize` aligning (H, W) to multiples of `factor=32` within `[min_pixels, max_pixels]`."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / float(max_pixels))
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / max(1.0, float(height * width)))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def pil_to_qwen_patches_720p(
    im: Image.Image,
    *,
    max_pixels: int = PIXELS_720P_MAX,
    min_pixels: int = PIXELS_720P_MIN,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Fast pure-NumPy/PIL Qwen3VL image patchifier (`mean=0.5, std=0.5`, `temporal_patch_size=2` frame pair)
    usable inside multi-process CPU DataLoader workers with ZERO HuggingFace processor lock contention!

    Returns:
      - `patches`: `float32` array of shape `[grid_t * grid_h * grid_w, C * temporal_patch_size * patch_size * patch_size]`
                   (`= [N_patches, 1536]`) matching `Qwen2VLImageProcessorFast` bit-for-bit!
      - `grid_thw`: `(1, grid_h, grid_w)` where visual LLM tokens = `(grid_h // 2) * (grid_w // 2)`.
    """
    rgb = im.convert("RGB")
    w_orig, h_orig = rgb.size
    factor = patch_size * merge_size
    r_h, r_w = smart_resize_32(h_orig, w_orig, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
    if (w_orig, h_orig) != (r_w, r_h):
        rgb = rgb.resize((r_w, r_h), resample=Image.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    # Normalize with mean=0.5, std=0.5 -> (x - 0.5) / 0.5 = 2*x - 1
    arr = arr * 2.0 - 1.0  # [H, W, 3]
    arr_chw = np.transpose(arr, (2, 0, 1))  # [3, H, W]
    # Single image duplicated across `temporal_patch_size=2` -> [2, 3, H, W]
    patches_tchw = np.stack([arr_chw] * temporal_patch_size, axis=0)
    grid_t = 1
    grid_h = r_h // patch_size
    grid_w = r_w // patch_size
    c = 3
    # Exact Qwen2VL/Qwen3VL patch permutation:
    # [grid_t, temporal_patch_size, C, grid_h//merge, merge, patch_h, grid_w//merge, merge, patch_w]
    # -> transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    reshaped = patches_tchw.reshape(
        grid_t,
        temporal_patch_size,
        c,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    perm = reshaped.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flat = perm.reshape(grid_t * grid_h * grid_w, c * temporal_patch_size * patch_size * patch_size)
    return np.ascontiguousarray(flat, dtype=np.float16), (grid_t, grid_h, grid_w)


def build_varlen_mrope_3d_cpu(
    l_ids_1d: Sequence[int] | torch.Tensor,
    doc_ids_1d: Sequence[int] | torch.Tensor,
    grid_thw_all: Sequence[Tuple[int, int, int]] | torch.Tensor,
    *,
    image_token_id: int = QWEN_IMAGE_TOKEN_ID,
    spatial_merge_size: int = 2,
) -> torch.Tensor:
    """Exact Qwen3.5/3.8 `get_rope_index` across varlen packed documents (`[3, 1, T_L]` LongTensor on CPU).

    - Non-image tokens (`text` and `SLOT_NEUTRAL = -1` `<N>` slots) receive `(p, p, p)` and advance `p += seg_len`.
    - Contiguous `image_token_id` blocks consume `grid_thw = (t, h, w)` from `grid_thw_all` in order,
      receiving `(pos_t, pos_h, pos_w)` and advancing `p += max(h, w) // spatial_merge_size`.
    """
    ids = l_ids_1d.tolist() if isinstance(l_ids_1d, torch.Tensor) else list(l_ids_1d)
    docs = doc_ids_1d.tolist() if isinstance(doc_ids_1d, torch.Tensor) else list(doc_ids_1d)
    grids = grid_thw_all.tolist() if isinstance(grid_thw_all, torch.Tensor) else list(grid_thw_all)

    T_L = len(ids)
    assert len(docs) == T_L
    pos_3d = torch.zeros((3, 1, T_L), dtype=torch.long)
    g_iter = iter(grids)

    idx = 0
    while idx < T_L:
        d_cur = docs[idx]
        d_end = idx + 1
        while d_end < T_L and docs[d_end] == d_cur:
            d_end += 1

        # Process document `[idx : d_end]` starting at `current_pos = 0`
        current_pos = 0
        p = idx
        while p < d_end:
            is_img = ids[p] == image_token_id
            if not is_img:
                q = p + 1
                while q < d_end and ids[q] != image_token_id:
                    q += 1
                seg_len = q - p
                ar = torch.arange(current_pos, current_pos + seg_len, dtype=torch.long)
                pos_3d[0, 0, p:q] = ar
                pos_3d[1, 0, p:q] = ar
                pos_3d[2, 0, p:q] = ar
                current_pos += seg_len
                p = q
            else:
                t_g, h_g, w_g = next(g_iter)
                llm_t = int(t_g)
                llm_h = int(h_g) // spatial_merge_size
                llm_w = int(w_g) // spatial_merge_size
                n_vis = llm_t * llm_h * llm_w
                q = p + n_vis
                assert q <= d_end, f"Image token span overflow: {q} > {d_end}"
                # Verify all tokens in [p:q] are image_token_id
                pos_w = (torch.arange(llm_w, dtype=torch.long) + current_pos).repeat(llm_h * llm_t)
                pos_h = (
                    (torch.arange(llm_h, dtype=torch.long) + current_pos)
                    .repeat_interleave(llm_w)
                    .repeat(llm_t)
                )
                pos_t = torch.arange(llm_t, dtype=torch.long).repeat_interleave(llm_h * llm_w) + current_pos
                pos_3d[0, 0, p:q] = pos_t
                pos_3d[1, 0, p:q] = pos_h
                pos_3d[2, 0, p:q] = pos_w
                current_pos += max(int(h_g), int(w_g)) // spatial_merge_size
                p = q
        idx = d_end

    # Ensure every grid_thw was consumed
    try:
        extra = next(g_iter)
        raise AssertionError(f"Unconsumed grid_thw left over: {extra}")
    except StopIteration:
        pass
    return pos_3d


def compute_interleaved_mrope_cos_sin(
    pos_3d: torch.Tensor,  # [3, B, T] long
    rot_dim: int = 64,
    theta: float = 10000000.0,
    mrope_section: Tuple[int, int, int] = (11, 11, 10),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen3.5/3.8 Interleaved M-RoPE producing `(cos [B, T, 1, 32], sin [B, T, 1, 32])` fp32
    compatible with `language_backbone.apply_partial_rope_bthd` & `_FusedPartialRopeBF16Fn`!"""
    dev = pos_3d.device
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rot_dim, 2, device=dev, dtype=torch.float32) / float(rot_dim))
    )
    # pos_3d: [3, B, T] -> freqs: [3, B, T, 32]
    freqs = pos_3d.float().unsqueeze(-1) * inv_freq.view(1, 1, 1, -1)
    freqs_t = freqs[0].clone()
    for dim, offset in enumerate((1, 2), start=1):  # H (dim=1), W (dim=2)
        length = mrope_section[dim] * 3
        sl = slice(offset, length, 3)
        freqs_t[..., sl] = freqs[dim, ..., sl]
    cos = freqs_t.cos().unsqueeze(2).contiguous()
    sin = freqs_t.sin().unsqueeze(2).contiguous()
    return cos, sin
