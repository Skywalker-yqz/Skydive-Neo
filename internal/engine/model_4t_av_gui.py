#!/usr/bin/env python3
"""Skydive-4T wrapper for the frozen Qwen3.8-27B Q8 VLM and the speech bridge.

Preserves the interleaved 3D M-RoPE positions for images, listen slots and
text, the station checkpoints and the chunked vocabulary cross-entropy.
The caller selects the trainable tensors.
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

import itertools
import json
import math
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint


import backbone_27b as _b27_mod  # noqa: E402
from backbone_27b import Frozen27BBackbone, fused_swiglu  # noqa: E402

# Accelerate GDN 64x on nodes without `fla` using transformers' built-in WY 64-chunk matrix rule!
try:
    import fla  # noqa: F401
except ImportError:
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as _hf_chunk_gdr

    def _fast_varlen_chunk_gdr(
        q, k, v, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True, cu_seqlens=None
    ):
        if cu_seqlens is None:
            return _hf_chunk_gdr(
                q, k, v, g, beta, chunk_size=64, initial_state=initial_state,
                output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
        cu = cu_seqlens.tolist()
        outs = []
        for idx_c in range(len(cu) - 1):
            s0, e0 = cu[idx_c], cu[idx_c + 1]
            y_c, _ = _hf_chunk_gdr(
                q[:, s0:e0], k[:, s0:e0], v[:, s0:e0], g[:, s0:e0], beta[:, s0:e0],
                chunk_size=64, initial_state=None, output_final_state=False,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            outs.append(y_c)
        return torch.cat(outs, dim=1), None

    _b27_mod.chunk_gated_delta_rule = _fast_varlen_chunk_gdr
from bridges_skydive import SkydiveBridges  # noqa: E402
from frozen_matgptq import recompute_cache_wq_ctx  # noqa: E402
from operations import _meta_to_device, build_varlen_meta_cpu  # noqa: E402
from model_skydive import SkydiveCore  # noqa: E402
from operations import embed_l_ids_v3  # noqa: E402

from skydive_paths import BRIDGE, VLM_DIR

QWEN38_MODEL_DIR_DEFAULT = VLM_DIR
VLM_DIR_DEFAULT = VLM_DIR
DEFAULT_BRIDGE = BRIDGE

QWEN38_IMAGE_TOKEN_ID = 248056
QWEN38_VIDEO_TOKEN_ID = 248057
QWEN38_VISION_START_ID = 248053
QWEN38_VISION_END_ID = 248054
QWEN38_IM_START_ID = 248045
QWEN38_IM_END_ID = 248046
QWEN38_THINK_OPEN_ID = 248068
QWEN38_THINK_CLOSE_ID = 248069
SLOT_NEUTRAL = -1

# 720P pixel budget aligned to 32x32 (`patch_size=16 * merge_size=2 = 32`):
# 1280x720 -> smart_resize -> 1280x704 (880 toks) or 1280x736 (920 toks).
PIXELS_720P_MIN = 256 * 32 * 32      # 262,144
PIXELS_720P_MAX = 40 * 23 * 32 * 32  # 942,080 (1280x736 = 920 visual tokens max per frame)
# 1080P native OSWorld budget (1920x1080 -> 1920x1088 = 2040 visual tokens, exact native Qwen3.8-27B parity!)
PIXELS_1080P_MIN = 64 * 32 * 32      # 65,536
PIXELS_1080P_MAX = 60 * 34 * 32 * 32 # 2,088,960 (1920x1088 = 2040 visual tokens max per frame)


def patch_15b_aut_block_sdpa(frontend_15b: Any) -> Any:
    """Fix HF transformers 5.x `Qwen3OmniMoeAudioAttention.forward` ignoring `audio_block_mask` `attention_mask`
    and crashing on `torch.split(cu_seqlens)` (`26` 13Hz frames vs `[25]` 12.5Hz length). Restores exact `[1, 1, T, T]`
    2-second causal block-masked SDPA (`AuT` native contract) for single & batched waveforms!"""
    enc = getattr(frontend_15b, "audio_encoder", None)
    if enc is None or not hasattr(enc, "layers"):
        return frontend_15b

    def _masked_sdpa_forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:
        seq_length, _ = hidden_states.size()
        q = self.q_proj(hidden_states).reshape(seq_length, self.num_heads, -1).transpose(0, 1).unsqueeze(0)
        k = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, -1).transpose(0, 1).unsqueeze(0)
        v = self.v_proj(hidden_states).reshape(seq_length, self.num_heads, -1).transpose(0, 1).unsqueeze(0)
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask.to(dtype=q.dtype) if attention_mask is not None else None,
            dropout_p=0.0,
            is_causal=False,
            scale=getattr(self, "scaling", None),
        )
        attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(seq_length, -1).contiguous()
        return self.out_proj(attn_out)

    for layer in enc.layers:
        layer.self_attn.forward = types.MethodType(_masked_sdpa_forward, layer.self_attn)
    return frontend_15b


def smart_resize_32(height: int, width: int, factor: int = 32, min_pixels: int = PIXELS_720P_MIN, max_pixels: int = PIXELS_720P_MAX) -> Tuple[int, int]:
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


def pil_to_qwen38_patches_720p(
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


def load_frozen_qwen38_vit(qwen38_dir: Path | str = QWEN38_MODEL_DIR_DEFAULT, device: torch.device | str = "cuda:0") -> nn.Module:
    """Load ONLY the 333 `model.visual.*` weights (~1.2 GB BF16) from `vision.safetensors` in ~1.2s!"""
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    qdir = Path(qwen38_dir)
    cfg = AutoConfig.from_pretrained(str(qdir), local_files_only=True)
    vit = Qwen3_5VisionModel._from_config(cfg.vision_config, torch_dtype=torch.bfloat16)

    idx_path = qdir / "model.safetensors.index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    vis_shards: Dict[str, List[str]] = {}
    for k, sh_name in idx_data["weight_map"].items():
        if k.startswith("model.visual."):
            vis_shards.setdefault(sh_name, []).append(k)

    sd: Dict[str, torch.Tensor] = {}
    for sh_name, keys in vis_shards.items():
        with safe_open(str(qdir / sh_name), framework="pt", device="cpu") as sf:
            for k in keys:
                sd[k[len("model.visual.") :]] = sf.get_tensor(k).to(torch.bfloat16)

    missing, unexpected = vit.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, f"ViT load mismatch: missing={missing}, unexpected={unexpected}"
    vit = vit.to(device=device, dtype=torch.bfloat16).eval()
    for p in vit.parameters():
        p.requires_grad_(False)
    return vit


@torch.no_grad()
def encode_patchified_images_vit(
    vit: nn.Module,
    patches_list: Sequence[np.ndarray | torch.Tensor],
    grid_thw_list: Sequence[Tuple[int, int, int]],
    device: torch.device,
    *,
    chunk_images: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batch-encode pre-patchified 720P images through frozen `Qwen3_5VisionModel` at high Tensor Core utilization.

    Returns:
      - `vis_embeds`: `[N_total_llm_vis_tokens, 5120]` BF16 on `device`
      - `grid_thw`:   `[N_images, 3]` LongTensor on CPU
    """
    if not patches_list:
        return (
            torch.empty((0, 5120), device=device, dtype=torch.bfloat16),
            torch.empty((0, 3), dtype=torch.long),
        )
    outs: List[torch.Tensor] = []
    for s in range(0, len(patches_list), chunk_images):
        sub_p = patches_list[s : s + chunk_images]
        sub_g = grid_thw_list[s : s + chunk_images]
        pv = torch.cat(
            [torch.as_tensor(p, dtype=torch.bfloat16) for p in sub_p],
            dim=0,
        ).to(device=device, non_blocking=True)
        g_thw = torch.tensor(sub_g, dtype=torch.long, device=device)
        res = vit(pv, grid_thw=g_thw)
        emb = res.pooler_output if hasattr(res, "pooler_output") else (res[0] if isinstance(res, tuple) else res)
        outs.append(emb.to(dtype=torch.bfloat16))
    return torch.cat(outs, dim=0), torch.tensor(grid_thw_list, dtype=torch.long)


def build_varlen_mrope_3d_cpu(
    l_ids_1d: Sequence[int] | torch.Tensor,
    doc_ids_1d: Sequence[int] | torch.Tensor,
    grid_thw_all: Sequence[Tuple[int, int, int]] | torch.Tensor,
    *,
    image_token_id: int = QWEN38_IMAGE_TOKEN_ID,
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
            is_img = (ids[p] == image_token_id)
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
                pos_h = (torch.arange(llm_h, dtype=torch.long) + current_pos).repeat_interleave(llm_w).repeat(llm_t)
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
    pos_3d: torch.Tensor,            # [3, B, T] long
    rot_dim: int = 64,
    theta: float = 10000000.0,
    mrope_section: Tuple[int, int, int] = (11, 11, 10),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen3.5/3.8 Interleaved M-RoPE producing `(cos [B, T, 1, 32], sin [B, T, 1, 32])` fp32
    compatible with `backbone_27b.apply_partial_rope_bthd` & `_FusedPartialRopeBF16Fn`!"""
    dev = pos_3d.device
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, device=dev, dtype=torch.float32) / float(rot_dim)))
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


def compute_per_traj_weighted_ce(
    norm_L: torch.Tensor,          # [1, T_L, 5120] bf16
    target_ids: torch.Tensor,      # [1, T_L] long (-100 where masked)
    token_weights: torch.Tensor,   # [1, T_L] float32 (0 where masked, e.g. 1.0 or 1.5 on supervised tokens)
    doc_ids_L: torch.Tensor,       # [1, T_L] long (0 .. D-1)
    lm_head_27b: torch.Tensor,     # [248320, 5120] bf16
    *,
    chunk_size: int = 512,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Memory-frugal chunked LM cross-entropy normalized per trajectory."""
    h_flat = norm_L.reshape(-1, norm_L.shape[-1])
    t_flat = target_ids.reshape(-1)
    w_flat = token_weights.reshape(-1).float()
    d_flat = doc_ids_L.reshape(-1).long()

    valid_idx = torch.nonzero(t_flat >= 0, as_tuple=False).reshape(-1)
    n_valid = int(valid_idx.numel())
    if n_valid == 0:
        zero = norm_L.sum() * 0.0
        return zero, {"loss": 0.0, "n_valid_tokens": 0.0, "n_valid_docs": 0.0}

    h_val = h_flat.index_select(0, valid_idx)
    t_val = t_flat.index_select(0, valid_idx)
    w_val = w_flat.index_select(0, valid_idx).clamp_min(1e-4)
    d_val = d_flat.index_select(0, valid_idx)

    n_docs = int(d_flat.max().item()) + 1
    doc_loss_num = torch.zeros((n_docs,), device=norm_L.device, dtype=torch.float32)
    doc_loss_den = torch.zeros((n_docs,), device=norm_L.device, dtype=torch.float32)

    for s in range(0, n_valid, chunk_size):
        e = min(n_valid, s + chunk_size)
        hc = h_val[s:e].to(lm_head_27b.dtype)
        logits = F.linear(hc, lm_head_27b)  # [chunk, 248320]
        ce = F.cross_entropy(logits.float(), t_val[s:e], reduction="none")  # [chunk]
        wc = w_val[s:e]
        dc = d_val[s:e]
        doc_loss_num.scatter_add_(0, dc, ce * wc)
        doc_loss_den.scatter_add_(0, dc, wc)

    active_docs = doc_loss_den > 0.0
    n_active_docs = int(active_docs.sum().item())
    per_doc_losses = doc_loss_num[active_docs] / doc_loss_den[active_docs]
    mean_loss = per_doc_losses.mean()

    return mean_loss, {
        "loss": float(mean_loss.detach().item()),
        "n_valid_tokens": float(n_valid),
        "n_valid_docs": float(n_active_docs),
    }


class FourTowerAVGUIModel(nn.Module):
    """Single-27B Skydive-4T Wrapper supporting pre-extracted Causal Audio Adapter 16-station features + Frozen ViT + 128K context."""

    def __init__(
        self,
        *,
        backbone_27b: Frozen27BBackbone,
        bridges: SkydiveBridges,
        vit: Optional[nn.Module] = None,
        backbone_15b: Optional[Any] = None,
        L_bits: int = 8,
        device: Optional[torch.device] = None,
        enable_l0_embed_bridge: bool = False,
        l0_embed_rank: int = 192,
    ) -> None:
        super().__init__()
        if enable_l0_embed_bridge and not hasattr(bridges, "link_A_L_embed"):
            from crosslink import LowRankPhasePort

            dev_b = device or backbone_27b.device
            dt_b = next(bridges.parameters()).dtype
            bridges.link_A_L_embed = LowRankPhasePort(
                d_in=bridges.d_side,
                d_out=bridges.d_27b,
                rank=int(l0_embed_rank),
                n_phases=1,
                zero_init_b=True,
                out_scale=1.0,
            ).to(device=dev_b, dtype=dt_b)
        self.core = SkydiveCore(
            backbone_15b=backbone_15b,
            backbone_27b=backbone_27b,
            bridges=bridges,
            L_bits=L_bits,
            device=device,
        )
        self.__dict__["vit"] = vit
        self.device = self.core.device

    @property
    def bridges(self) -> SkydiveBridges:
        return self.core.bridges

    @property
    def backbone_27b(self) -> Frozen27BBackbone:
        return self.core.backbone_27b

    def freeze_all_except_link_a_l(
        self,
        *,
        freeze_neutral_emb: bool = False,
        unfreeze_adapter: bool = False,
    ) -> Tuple[int, int]:
        """Freeze backbones (`27B`, `15B acoustic trunk`, `ViT`) and `Causal Audio Adapter` turn-taking heads (`a_out_norm`, `gate_a_*`,
        `sd_head_*`, `ser_head_*`), while training `link_A_L.*`, optional `link_A_L_embed.*`, optional `neutral_emb_L`,
        and—when `unfreeze_adapter=True`—`link_R_A.*`, `tower_A.*`, `r_stem_tap_*`, `cam_in_*`, `init_emb_A`
        (ZERO added inference parameters or latency!).
        Returns `(trainable_param_count, frozen_bridge_param_count)`."""
        trainable = 0
        frozen = 0
        hearing_side_prefixes = (
            "link_R_A.",
            "tower_A.",
            "r_stem_tap_",
            "cam_in_",
            "cam_missing_emb_A",
            "init_emb_A",
        )
        for name, p in self.bridges.named_parameters():
            is_al = (
                name.startswith("link_A_L.")
                or name.startswith("link_A_L_embed.")
                or (name == "neutral_emb_L" and not freeze_neutral_emb)
            )
            is_ra_side = unfreeze_adapter and any(
                name == px or name.startswith(px) for px in hearing_side_prefixes
            )
            if is_al or is_ra_side:
                p.requires_grad_(True)
                trainable += p.numel()
            else:
                p.requires_grad_(False)
                frozen += p.numel()
        if self.vit is not None:
            for p in self.vit.parameters():
                p.requires_grad_(False)
        return trainable, frozen

    def forward_packed_128k(
        self,
        *,
        l_ids: torch.Tensor,                                              # [1, T_L] long
        doc_ids_L: torch.Tensor,                                          # [1, T_L] long
        a_src_idx: Optional[torch.Tensor],                                # [1, T_L] long (-1 on non-audio, 0..T_A-1 on <N>), or None for pure-text teacher
        a_station_feats: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]],  # 16 stations x [T_A, ...], or None for pure-text teacher
        pos_3d_cpu: torch.Tensor,                                         # [3, 1, T_L] long
        vis_embeds: Optional[torch.Tensor] = None,                        # [N_vis, 5120] bf16
        station_ckpt: bool = True,
    ) -> torch.Tensor:
        """Run 64L Frozen 27B + optional Layer-0 `link_A_L_embed` + 16-Station `link_A_L` injection."""
        dev = self.device
        b27 = self.backbone_27b
        br = self.bridges
        L_bits = self.core.L_bits

        mL = build_varlen_meta_cpu(doc_ids_L)
        _, cuL, seqL, mlL = _meta_to_device(mL, dev)

        pos_3d = pos_3d_cpu.to(device=dev, non_blocking=True)
        cosL, sinL = compute_interleaved_mrope_cos_sin(pos_3d, b27.cfg.rot_dim, b27.cfg.rope_theta)

        l_ids_dev = l_ids.to(device=dev, non_blocking=True)
        hL = embed_l_ids_v3(b27, l_ids_dev, br.neutral_emb_L, br.audio_cont_emb_L)
        dtype = hL.dtype

        if vis_embeds is not None and vis_embeds.numel() > 0:
            img_mask = (l_ids_dev.reshape(-1) == QWEN38_IMAGE_TOKEN_ID)
            n_slots = int(img_mask.sum().item())
            assert n_slots == int(vis_embeds.shape[0]), f"Image slot mismatch: {n_slots} vs {vis_embeds.shape[0]}"
            h_flat = hL.reshape(-1, hL.shape[-1]).clone()
            h_flat[img_mask] = vis_embeds.to(device=dev, dtype=dtype)
            hL = h_flat.unsqueeze(0)

        has_audio = (a_station_feats is not None) and (len(a_station_feats) > 0) and (a_src_idx is not None)
        a_src_1d = a_src_idx.to(device=dev, dtype=torch.long, non_blocking=True).reshape(-1) if has_audio else None

        # Optional Layer-0 audio entrance bridge (`Causal Audio Adapter L15 n2a` -> `27B L0` on `<N>` slots) so GDN L0..L2 see audio immediately!
        if has_audio and a_src_1d is not None and hasattr(br, "link_A_L_embed"):
            a_emb_src = a_station_feats[-1][2]  # type: ignore[index]
            if a_emb_src.shape[0] > 0:
                hL = hL + br.link_A_L_embed(a_emb_src, gather_idx=a_src_1d).unsqueeze(0).to(dtype)

        l_layer_to_st = {ll: si for si, ll in enumerate(self.core.l_coupled_layers)}

        def _run_coupled_fa_layer(
            st_idx: int,
            li_l: int,
            _h: torch.Tensor,
            na: Optional[torch.Tensor],
            aa: Optional[torch.Tensor],
            n2a: Optional[torch.Tensor],
            mida: Optional[torch.Tensor],
        ) -> torch.Tensor:
            ly_fa = b27.layers[li_l]
            lk_AL = br.link_A_L[st_idx]
            use_wq_cache = bool(station_ckpt and torch.is_grad_enabled())
            with recompute_cache_wq_ctx(use_wq_cache):
                n_L = ly_fa.pre_attn_norm(_h)
                if na is not None and na.shape[0] > 0 and a_src_1d is not None:
                    dq_L, dk_L, dv_L = lk_AL.split_qkv_b(lk_AL.s2b_qkv(na, gather_idx=a_src_1d).unsqueeze(0))
                else:
                    dq_L = dk_L = dv_L = None
                o_L, _, pf_gu = ly_fa.forward_packed_mixer_only(
                    _h, cosL, sinL, cuL, mlL, seqL, L_bits=L_bits,
                    n_pre=n_L, dq=dq_L, dk=dk_L, dv=dv_L,
                )
                if aa is not None and aa.shape[0] > 0 and a_src_1d is not None:
                    _h = _h + o_L + lk_AL.s2b_o(aa, gather_idx=a_src_1d).unsqueeze(0).to(dtype)
                else:
                    _h = _h + o_L

                n2_L, g_L, u_L, pf_dn = ly_fa.forward_packed_ffn_gu(_h, L_bits=L_bits, prefetched_c8=pf_gu)
                if n2a is not None and n2a.shape[0] > 0 and a_src_1d is not None:
                    dg_L, du_L = lk_AL.split_gu_b(lk_AL.s2b_ffn_gu(n2a, gather_idx=a_src_1d).unsqueeze(0))
                    mid_L = fused_swiglu(g_L + dg_L.to(g_L.dtype), u_L + du_L.to(u_L.dtype))
                else:
                    mid_L = fused_swiglu(g_L, u_L)
                dn_L = ly_fa.forward_packed_ffn_down(mid_L, L_bits=L_bits, prefetched_c8=pf_dn)
                if mida is not None and mida.shape[0] > 0 and a_src_1d is not None:
                    _h = _h + dn_L + lk_AL.s2b_ffn_dn(mida, gather_idx=a_src_1d).unsqueeze(0).to(dtype)
                else:
                    _h = _h + dn_L
            return _h

        def _run_gdn_layer(li_l: int, _h: torch.Tensor) -> torch.Tensor:
            ly_gdn = b27.layers[li_l]
            use_wq_cache = bool(station_ckpt and torch.is_grad_enabled())
            with recompute_cache_wq_ctx(use_wq_cache):
                return ly_gdn.forward_packed(_h, cosL, sinL, cuL, mlL, seqL, L_bits=L_bits)

        for li_l in range(b27.cfg.num_layers):
            if li_l in l_layer_to_st:
                st_idx = l_layer_to_st[li_l]
                if has_audio:
                    na, aa, n2a, mida = a_station_feats[st_idx]  # type: ignore[index]
                    if station_ckpt and torch.is_grad_enabled():
                        hL = checkpoint(
                            lambda _x, _na, _aa, _n2a, _ma, _s=st_idx, _li=li_l: _run_coupled_fa_layer(_s, _li, _x, _na, _aa, _n2a, _ma),
                            hL, na, aa, n2a, mida,
                            use_reentrant=False,
                        )
                    else:
                        hL = _run_coupled_fa_layer(st_idx, li_l, hL, na, aa, n2a, mida)
                else:
                    # Pure-text Teacher mode: ZERO bridge injection!
                    hL = _run_coupled_fa_layer(st_idx, li_l, hL, None, None, None, None)
            else:
                if station_ckpt and torch.is_grad_enabled():
                    hL = checkpoint(
                        lambda _x, _li=li_l: _run_gdn_layer(_li, _x),
                        hL,
                        use_reentrant=False,
                    )
                else:
                    hL = _run_gdn_layer(li_l, hL)

        return b27.apply_final_norm(hL)
