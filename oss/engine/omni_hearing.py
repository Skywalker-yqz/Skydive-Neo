"""Streaming AuT, the 24-layer Qwen3-Omni Thinker path and 16 audio injection stations."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from qwen4_model import (
    QWEN4_A_STATION_MAP_16,
    QWEN4_COUPLED_16_LAYERS,
    QWEN4_QSA_LAYER_SET,
    AudioStationFeatsList,
    LowRankPhasePort,
    Qwen4FullAToLLink,
)
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

try:
    from flash_attn import flash_attn_varlen_func as _fa_varlen_func
except Exception:
    try:
        from vllm_flash_attn.flash_attn_interface import (
            flash_attn_varlen_func as _fa_varlen_func,  # type: ignore[no-redef]
        )
    except Exception:
        try:
            from vllm_flash_attn import flash_attn_varlen_func as _fa_varlen_func  # type: ignore[no-redef]
        except Exception:
            try:
                from vllm.vllm_flash_attn.flash_attn_interface import (
                    flash_attn_varlen_func as _fa_varlen_func,  # type: ignore[no-redef]
                )
            except Exception:
                _fa_varlen_func = None

from skydive_paths import QWEN3_OMNI_DIR_DEFAULT

# Native Qwen3-Omni `<|im_start|>user\n<|audio_start|>` 4-token prefix before streaming audio embeddings
QWEN3_OMNI_AUDIO_PREFIX_IDS: Tuple[int, ...] = (151644, 872, 198, 151669)

# 16 evenly spaced layers across 32L AuT (`0..31`), 24L Thinker (`0..23`), and Full 48L Thinker (`0..47`)
AUT_16_TAP_LAYERS: Tuple[int, ...] = tuple(2 * i + 1 for i in range(16))
THINKER_24L_16_TAP_LAYERS: Tuple[int, ...] = (1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19, 20, 22, 23)
THINKER_48L_16_TAP_LAYERS: Tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47)


_FAST_Q4_EXT_CACHE: Any = False


def _get_fast_q4_ext() -> Any:
    global _FAST_Q4_EXT_CACHE
    if _FAST_Q4_EXT_CACHE is not False:
        return _FAST_Q4_EXT_CACHE
    try:
        from fast_qwen4_kernels import get_qwen4_fast_ext

        _FAST_Q4_EXT_CACHE = get_qwen4_fast_ext()
    except Exception:
        _FAST_Q4_EXT_CACHE = None
    return _FAST_Q4_EXT_CACHE


def _rms_norm_fp32(
    x: torch.Tensor, weight: Optional[torch.Tensor] = None, eps: float = 1e-6
) -> torch.Tensor:

    if not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.bfloat16 and (x.shape[-1] % 4 == 0):
        ext = _get_fast_q4_ext()
        if ext is not None and hasattr(ext, "qwen4_std_rmsnorm_bf16"):
            w_opt = weight.to(dtype=torch.bfloat16).contiguous() if weight is not None else None
            return ext.qwen4_std_rmsnorm_bf16(x.contiguous(), w_opt, float(eps), 1.0)
    xf = x.float()
    yn = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
    return (yn * weight.to(x.dtype)) if weight is not None else yn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _compute_1d_rope_cos_sin(
    pos_1d: torch.Tensor,
    head_dim: int,
    rope_theta: float,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = pos_1d.device
    inv_freq = 1.0 / (
        float(rope_theta)
        ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / float(head_dim))
    )
    freqs = torch.outer(pos_1d.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _apply_1d_rope_thd(
    q: torch.Tensor,  # [T, Hq, D]
    k: torch.Tensor,  # [T, Hkv, D]
    cos: torch.Tensor,  # [T, D]
    sin: torch.Tensor,  # [T, D]
) -> Tuple[torch.Tensor, torch.Tensor]:
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    qo = (q * c) + (_rotate_half(q) * s)
    ko = (k * c) + (_rotate_half(k) * s)
    return qo, ko


# ============================================================================


# ============================================================================
def _as_1d_f32_cpu_tensor(w: Any) -> torch.Tensor:
    if isinstance(w, torch.Tensor):
        return w.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    return torch.from_numpy(np.asarray(w, dtype=np.float32)).reshape(-1)


def _wav_numel(w: Any) -> int:
    return int(w.numel()) if isinstance(w, torch.Tensor) else int(np.asarray(w).size)


class Qwen3OmniWhisperMelFrontend:
    def __init__(
        self,
        qwen3_omni_dir: Path | str = QWEN3_OMNI_DIR_DEFAULT,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from transformers import WhisperFeatureExtractor

        self.device = device
        self.dtype = dtype
        fe = WhisperFeatureExtractor.from_pretrained(str(qwen3_omni_dir))
        self.n_fft = int(fe.n_fft)  # 400
        self.hop_length = int(fe.hop_length)
        self.hann_win = torch.hann_window(self.n_fft, device=device, dtype=torch.float32)
        self.mel_filters_T = (
            torch.from_numpy(np.asarray(fe.mel_filters, dtype=np.float32)).to(device=device).T.contiguous()
        )  # [128, 201]

    @torch.no_grad()
    def extract_global_mels_bidirectional(self, wavs: Sequence[Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return concatenated `(input_features [128, sum_mel], feature_lens [B])` matching HF `Qwen3OmniMoeAudioEncoder`."""
        B = len(wavs)
        assert B > 0
        wav_lens = [max(480, _wav_numel(w)) for w in wavs]
        mel_lens = [max(3, L // self.hop_length) for L in wav_lens]
        max_wav = max(max(wav_lens), (max(mel_lens) + 1) * self.hop_length)

        wav_cpu = torch.zeros((B, max_wav), dtype=torch.float32)
        for i, w in enumerate(wavs):
            wt = _as_1d_f32_cpu_tensor(w)
            if wt.numel() > 0:
                n_cp = min(int(wt.numel()), max_wav)
                wav_cpu[i, :n_cp] = wt[:n_cp]
        wav_gpu = wav_cpu.to(self.device, non_blocking=True)

        stft = torch.stft(wav_gpu, self.n_fft, self.hop_length, window=self.hann_win, return_complex=True)
        mags = stft[..., :-1].abs().square()
        mel_spec = torch.matmul(self.mel_filters_T, mags)  # [B, 128, T_stft]
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()

        pieces: List[torch.Tensor] = []
        valid_lens: List[int] = []
        for i, ml in enumerate(mel_lens):
            eff_ml = min(ml, int(log_spec.shape[-1]))
            sub = log_spec[i, :, :eff_ml]
            mx = sub.max()
            normed = ((torch.maximum(sub, mx - 8.0) + 4.0) * 0.25).to(self.dtype)
            pieces.append(normed)
            valid_lens.append(eff_ml)
        cat_feats = torch.cat(pieces, dim=-1).contiguous()
        feat_lens = torch.tensor(valid_lens, device=self.device, dtype=torch.long)
        return cat_feats, feat_lens

    @torch.no_grad()
    def extract_incremental_causal_240ms_chunk_mels(
        self,
        wav16: np.ndarray,
        prev_c: int,
        target_c: int,
        prev_causal_mx: Optional[float] = None,
    ) -> Tuple[torch.Tensor, float]:
        """O(1) bit-exact incremental `240ms (+80ms)` mel extractor for chunks `[prev_c : target_c]`.
        Matches `extract_causal_240ms_chunk_mels([wav16], [target_c])[prev_c:target_c]` to `0.0` diff!"""
        d_c = int(target_c) - int(prev_c)
        assert d_c > 0
        if prev_c <= 0 or prev_causal_mx is None:
            full_m = self.extract_causal_240ms_chunk_mels([wav16], [target_c])
            wt = _as_1d_f32_cpu_tensor(wav16)
            req_w = (target_c * 24 + 9) * self.hop_length
            w_pad = torch.zeros((1, req_w), dtype=torch.float32)
            if wt.numel() > 0:
                n_cp = min(int(wt.numel()), req_w)
                w_pad[0, :n_cp] = wt[:n_cp]
            w_gpu = w_pad.to(self.device, non_blocking=True)
            stft0 = torch.stft(
                w_gpu, self.n_fft, self.hop_length, window=self.hann_win, return_complex=True
            )
            log0 = torch.clamp(
                torch.matmul(self.mel_filters_T, stft0[..., :-1].abs().square()), min=1e-10
            ).log10()[0]
            need0 = target_c * 24 + 8
            sub0 = log0[:, : min(need0, int(log0.shape[-1]))]
            if sub0.shape[-1] < need0:
                sub0 = F.pad(sub0, (0, need0 - int(sub0.shape[-1])), value=-10.0)
            win0 = sub0.unfold(dimension=-1, size=32, step=24).permute(1, 0, 2)
            mx_val = float(win0.amax().clamp_min(-1.5).item())
            return full_m, mx_val

        # Exact centered STFT slice: frame `m >= 24` reads ONLY `wav[m*160 - 200 : m*160 + 200]`!
        m_first = prev_c * 24
        need_m_end = target_c * 24 + 8  # exclusive frame index (`m_first .. need_m_end - 1`)
        req_wav_full = (need_m_end + 1) * self.hop_length
        wt = _as_1d_f32_cpu_tensor(wav16)
        s_beg = m_first * self.hop_length - (self.n_fft // 2)
        s_end = (need_m_end - 1) * self.hop_length + (self.n_fft // 2)
        slice_len = s_end - s_beg
        w_slice = torch.zeros((1, slice_len), dtype=torch.float32)
        if wt.numel() > s_beg:
            valid_end = min(int(wt.numel()), req_wav_full, s_end)
            if valid_end > s_beg:
                w_slice[0, : (valid_end - s_beg)] = wt[s_beg:valid_end]
        w_gpu = w_slice.to(self.device, non_blocking=True)
        stft = torch.stft(
            w_gpu, self.n_fft, self.hop_length, window=self.hann_win, center=False, return_complex=True
        )
        mags = stft.abs().square()  # [1, 201, d_c*24 + 8]
        log_spec = torch.clamp(torch.matmul(self.mel_filters_T, mags), min=1e-10).log10()[
            0
        ]  # [128, d_c*24 + 8]
        need_local = d_c * 24 + 8
        if int(log_spec.shape[-1]) < need_local:
            log_spec = F.pad(log_spec, (0, need_local - int(log_spec.shape[-1])), value=-10.0)
        else:
            log_spec = log_spec[:, :need_local]
        win = (
            log_spec.unfold(dimension=-1, size=32, step=24).permute(1, 0, 2).contiguous()
        )  # [d_c, 128, 32]
        chunk_peaks = win.amax(dim=(1, 2)).clamp_min(float(prev_causal_mx))
        causal_mx = torch.cummax(chunk_peaks, dim=0).values
        new_mx = float(causal_mx[-1].item())
        cm_view = causal_mx.view(d_c, 1, 1)
        norm_win = (
            ((torch.maximum(win, cm_view - 8.0) + 4.0) * 0.25).to(self.dtype).unsqueeze(1).contiguous()
        )
        return norm_win, new_mx

    @torch.no_grad()
    def extract_causal_240ms_chunk_mels(
        self,
        wavs: Sequence[np.ndarray],
        chunk_counts: Sequence[int],
    ) -> torch.Tensor:

        B = len(wavs)
        assert B == len(chunk_counts) and B > 0
        req_mel_lens = [int(c_n) * 24 + 8 for c_n in chunk_counts]
        req_wav_lens = [(ml + 1) * self.hop_length for ml in req_mel_lens]

        # Process utterances in length-bounded micro-slices (`<= 1,920,000` padded samples per STFT call)
        # so a single 60-90s clip never pads 70+ short clips to 90s or triggers multi-GiB raw cuFFT workspace allocs!
        MAX_STFT_BATCH_ELEMS = 1_920_000
        all_chunks: List[torch.Tensor] = []
        s_idx = 0
        while s_idx < B:
            e_idx = s_idx + 1
            slice_max_wav = req_wav_lens[s_idx]
            while e_idx < B:
                cand_max = max(slice_max_wav, req_wav_lens[e_idx])
                if (e_idx - s_idx + 1) * cand_max > MAX_STFT_BATCH_ELEMS:
                    break
                slice_max_wav = cand_max
                e_idx += 1

            sb = e_idx - s_idx
            wav_cpu = torch.zeros((sb, slice_max_wav), dtype=torch.float32)
            for loc_i, gi in enumerate(range(s_idx, e_idx)):
                wt = _as_1d_f32_cpu_tensor(wavs[gi])
                if wt.numel() > 0:
                    n_cp = min(int(wt.numel()), req_wav_lens[gi])
                    wav_cpu[loc_i, :n_cp] = wt[:n_cp]
            wav_gpu = wav_cpu.to(self.device, non_blocking=True)

            stft = torch.stft(
                wav_gpu, self.n_fft, self.hop_length, window=self.hann_win, return_complex=True
            )
            mags = stft[..., :-1].abs().square()
            del stft, wav_gpu
            mel_spec = torch.matmul(self.mel_filters_T, mags)
            del mags
            log_spec = torch.clamp(mel_spec, min=1e-10).log10()  # [sb, 128, T_mel]
            del mel_spec

            avail_m = int(log_spec.shape[-1])
            for loc_i, gi in enumerate(range(s_idx, e_idx)):
                c_n = int(chunk_counts[gi])
                if c_n <= 0:
                    continue
                need_m = c_n * 24 + 8
                sub = log_spec[loc_i, :, : min(need_m, avail_m)]
                if sub.shape[-1] < need_m:
                    sub = F.pad(sub, (0, need_m - int(sub.shape[-1])), value=-10.0)
                # Unfold `[128, c_n*24 + 8]` with size=32, step=24 -> `[128, c_n, 32]` -> `[c_n, 128, 32]`
                win = (
                    sub.unfold(dimension=-1, size=32, step=24).permute(1, 0, 2).contiguous()
                )  # [c_n, 128, 32]
                # Strictly causal cumulative peak across chunks `0..c` (floored at -1.5 so silence never amplifies noise!)
                chunk_peaks = win.amax(dim=(1, 2)).clamp_min(-1.5)  # [c_n]
                causal_mx = torch.cummax(chunk_peaks, dim=0).values.view(c_n, 1, 1)  # [c_n, 1, 1]
                norm_win = ((torch.maximum(win, causal_mx - 8.0) + 4.0) * 0.25).to(self.dtype)
                all_chunks.append(norm_win.unsqueeze(1))  # [c_n, 1, 128, 32]
            del log_spec
            s_idx = e_idx
        return torch.cat(all_chunks, dim=0).contiguous()


# ============================================================================


# ============================================================================
class _AuTLinearWithOptionalLoRA(nn.Module):
    """Fused-ready Linear layer supporting temporary Stage-0 LoRA training & zero-overhead in-place merge."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features)))
        self.bias = nn.Parameter(torch.empty((self.out_features,))) if bias else None
        self.lora_a: Optional[nn.Parameter] = None
        self.lora_b: Optional[nn.Parameter] = None
        self.lora_scale: float = 1.0

    def enable_lora(self, rank: int = 32, alpha: float = 64.0) -> None:
        dev, dt = self.weight.device, self.weight.dtype
        self.lora_a = nn.Parameter(torch.empty((rank, self.in_features), device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros((self.out_features, rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.lora_scale = float(alpha) / float(rank)

    @torch.no_grad()
    def merge_lora_(self) -> None:
        if self.lora_a is not None and self.lora_b is not None:
            delta = torch.matmul(self.lora_b.float(), self.lora_a.float()) * self.lora_scale
            self.weight.data.copy_((self.weight.data.float() + delta).to(self.weight.dtype))
            self.lora_a = None
            self.lora_b = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if self.lora_a is not None and self.lora_b is not None:
            out = out + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.lora_scale
        return out


class _Qwen3OmniAuTLayer(nn.Module):
    def __init__(self, d_model: int = 1280, n_heads: int = 20, ffn_dim: int = 5120) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.self_attn_layer_norm = nn.LayerNorm(self.d_model)
        self.q_proj = _AuTLinearWithOptionalLoRA(self.d_model, self.d_model, bias=True)
        self.k_proj = _AuTLinearWithOptionalLoRA(self.d_model, self.d_model, bias=True)
        self.v_proj = _AuTLinearWithOptionalLoRA(self.d_model, self.d_model, bias=True)
        self.out_proj = _AuTLinearWithOptionalLoRA(self.d_model, self.d_model, bias=True)
        self.final_layer_norm = nn.LayerNorm(self.d_model)
        self.fc1 = _AuTLinearWithOptionalLoRA(self.d_model, int(ffn_dim), bias=True)
        self.fc2 = _AuTLinearWithOptionalLoRA(int(ffn_dim), self.d_model, bias=True)

    def forward(
        self,
        h: torch.Tensor,  # [T, 1280] bf16
        cu_seqlens: torch.Tensor,  # [B+1] int32
        max_seqlen: int,
        *,
        causal: bool,
        window_left: int = -1,
    ) -> torch.Tensor:
        T = int(h.shape[0])
        n1 = self.self_attn_layer_norm(h)
        q = self.q_proj(n1).view(T, self.n_heads, self.head_dim)
        k = self.k_proj(n1).view(T, self.n_heads, self.head_dim)
        v = self.v_proj(n1).view(T, self.n_heads, self.head_dim)

        if _fa_varlen_func is not None and q.is_cuda:
            win = (int(window_left), 0) if (causal and window_left > 0) else (-1, -1)
            attn_out = _fa_varlen_func(
                q,
                k,
                v,
                cu_seqlens,
                cu_seqlens,
                int(max_seqlen),
                int(max_seqlen),
                dropout_p=0.0,
                causal=bool(causal),
                window_size=win,
            ).reshape(T, self.d_model)
        else:
            lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
            outs: List[torch.Tensor] = []
            off = 0
            for ln in lens:
                L = int(ln)
                qi = q[off : off + L].transpose(0, 1).unsqueeze(0)
                ki = k[off : off + L].transpose(0, 1).unsqueeze(0)
                vi = v[off : off + L].transpose(0, 1).unsqueeze(0)
                if causal and window_left > 0:
                    idx_w = torch.arange(L, device=h.device)
                    m_w = (idx_w.unsqueeze(1) >= idx_w.unsqueeze(0)) & (
                        (idx_w.unsqueeze(1) - idx_w.unsqueeze(0)) <= int(window_left)
                    )
                    oi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=m_w.view(1, 1, L, L))
                else:
                    oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=bool(causal))
                outs.append(oi[0].transpose(0, 1).contiguous().view(L, self.d_model))
                off += L
            attn_out = torch.cat(outs, dim=0)

        h = h + self.out_proj(attn_out)
        n2 = self.final_layer_norm(h)
        h = h + self.fc2(F.gelu(self.fc1(n2)))
        return h


class StreamingQwen3OmniAudioTower(nn.Module):
    """`Qwen3-Omni-30B-A3B` 32-Layer `0.65B` Audio Tower (`128-mel`, `d=1280 -> 2048`) supporting:
    1) Exact native bidirectional offline inference (`forward_bidirectional_teacher`, for Stage-0 Teacher);
    2) Strictly causal `240ms (+80ms)` `O(1)` `8.32s`-window streaming (`forward_streaming_causal`), producing
       EXACTLY `3` `2048`-dim tokens per `240ms` `<N>` slot + `16` multi-depth layer taps!
    """

    def __init__(
        self,
        qwen3_omni_dir: Path | str = QWEN3_OMNI_DIR_DEFAULT,
        *,
        merged_streaming_ckpt: Optional[Path | str] = None,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.dtype = dtype
        self.d_model = 1280
        self.output_dim = 2048
        self.n_layers = 32
        self.n_heads = 20
        self.ffn_dim = 5120
        self.n_window = 50
        self.n_window_infer = 800
        self.downsample_hidden = 480

        self.conv2d1 = nn.Conv2d(1, self.downsample_hidden, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(self.downsample_hidden, self.downsample_hidden, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(self.downsample_hidden, self.downsample_hidden, 3, 2, padding=1)
        self.conv_out = nn.Linear(self.downsample_hidden * 16, self.d_model, bias=False)
        self.layers = nn.ModuleList(
            [_Qwen3OmniAuTLayer(self.d_model, self.n_heads, self.ffn_dim) for _ in range(self.n_layers)]
        )
        self.ln_post = nn.LayerNorm(self.d_model)
        self.proj1 = nn.Linear(self.d_model, self.d_model, bias=True)
        self.proj2 = nn.Linear(self.d_model, self.output_dim, bias=True)

        # Sinusoidal positional embedding `[1500, 1280]` matching `SinusoidsPositionEmbedding`
        log_inc = np.log(10000.0) / (self.d_model // 2 - 1)
        inv_ts = torch.exp(-log_inc * torch.arange(self.d_model // 2, dtype=torch.float32))
        sc_t = torch.arange(1500, dtype=torch.float32).unsqueeze(1) * inv_ts.unsqueeze(0)
        pos_emb = torch.cat([torch.sin(sc_t), torch.cos(sc_t)], dim=1).to(dtype)
        self.register_buffer("pos_emb", pos_emb, persistent=False)

        self._load_weights(Path(qwen3_omni_dir), merged_streaming_ckpt)
        self.to(device=self.device, dtype=self.dtype)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def _load_weights(self, q3_dir: Path, merged_ckpt: Optional[Path | str]) -> None:
        if merged_ckpt is not None and Path(merged_ckpt).is_file():
            sd: Dict[str, torch.Tensor] = {}
            with safe_open(str(merged_ckpt), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    clean_k = (
                        k[len("thinker.audio_tower.") :] if k.startswith("thinker.audio_tower.") else k
                    )
                    clean_k = clean_k.replace(".self_attn.", ".")
                    sd[clean_k] = sf.get_tensor(k)
            missing, unexpected = self.load_state_dict(sd, strict=False)
            assert not missing, f"Missing keys in merged streaming AuT {merged_ckpt}: {missing[:8]}"
            return

        wm = json.loads((q3_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        handles: Dict[str, Any] = {}
        sd = {}
        for full_k, shard_name in wm.items():
            if not full_k.startswith("thinker.audio_tower."):
                continue
            if shard_name not in handles:
                handles[shard_name] = safe_open(str(q3_dir / shard_name), framework="pt", device="cpu")
            sub_k = full_k[len("thinker.audio_tower.") :].replace(".self_attn.", ".")
            sd[sub_k] = handles[shard_name].get_tensor(full_k)
        handles.clear()
        missing, _ = self.load_state_dict(sd, strict=False)
        assert not missing, f"Missing Qwen3-Omni AuT keys: {missing[:8]}"

    def setup_stage0_lora_training(self, rank: int = 32, alpha: float = 64.0) -> List[nn.Parameter]:
        """Enable Stage-0 streaming causal alignment (`LoRA r=32` on all 32 attention+FFN blocks + `conv_out/ln_post/proj1/proj2`)."""
        for p in self.parameters():
            p.requires_grad_(False)
        for ly in self.layers:
            for lin in (ly.q_proj, ly.k_proj, ly.v_proj, ly.out_proj, ly.fc1, ly.fc2):
                lin.enable_lora(rank=rank, alpha=alpha)
            for p_ln in (ly.self_attn_layer_norm.parameters(), ly.final_layer_norm.parameters()):
                for p in p_ln:
                    p.requires_grad_(True)
        for mod in (self.conv_out, self.ln_post, self.proj1, self.proj2):
            for p in mod.parameters():
                p.requires_grad_(True)
        self.train()
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def export_merged_safetensors(
        self, out_path: Path | str, extra_meta: Optional[Dict[str, str]] = None
    ) -> Path:
        import os

        for ly in self.layers:
            for lin in (ly.q_proj, ly.k_proj, ly.v_proj, ly.out_proj, ly.fc1, ly.fc2):
                lin.merge_lora_()
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(".tmp.safetensors")
        tensors = {
            k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            for k, v in self.state_dict().items()
        }
        md = {"arch": "qwen3_omni_streaming_aut_240ms_merged", **(extra_meta or {})}
        save_file(tensors, str(tmp_p), metadata=md)
        os.replace(tmp_p, out_p)
        return out_p

    def frozen_hash(self) -> str:
        h = hashlib.sha256()
        for t in (self.conv2d1.weight, self.layers[0].q_proj.weight[:8], self.proj2.weight[:8]):
            h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()[:16]

    @staticmethod
    def _feat_extract_out_lens(in_lens: torch.Tensor, n_window: int = 50) -> torch.Tensor:
        chunk_len = n_window * 2
        leave = in_lens % chunk_len
        feat = (leave - 1) // 2 + 1
        return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (in_lens // chunk_len) * 13

    @torch.no_grad()
    def forward_bidirectional_teacher(
        self,
        wavs: Sequence[np.ndarray],
        chunk_counts: Sequence[int],
        mel_fe: Qwen3OmniWhisperMelFrontend,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run exact native bidirectional `Qwen3OmniMoeAudioEncoder` and resample each utterance's outputs
        onto the exact `[3 * C_i]` `240ms` frame grid for Stage-0 self-distillation."""
        input_features, feature_lens = mel_fe.extract_global_mels_bidirectional(wavs)
        chunk_len = self.n_window * 2  # 100 mel frames = 1.0s
        chunk_num = torch.ceil(feature_lens.float() / float(chunk_len)).long()
        chunk_lengths = torch.full(
            (int(chunk_num.sum().item()),), chunk_len, dtype=torch.long, device=self.device
        )
        tail_idx = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
        rem = feature_lens % chunk_len
        chunk_lengths[tail_idx] = torch.where(rem == 0, torch.full_like(rem, chunk_len), rem)

        chunk_list = input_features.T.split(chunk_lengths.tolist(), dim=0)
        padded_feat = (
            nn.utils.rnn.pad_sequence(chunk_list, batch_first=True)
            .transpose(1, 2)
            .unsqueeze(1)
            .to(self.dtype)
        )

        x_list = []
        for sub in padded_feat.split(500, dim=0):
            z = F.gelu(self.conv2d1(sub))
            z = F.gelu(self.conv2d2(z))
            z = F.gelu(self.conv2d3(z))
            x_list.append(z)
        x = torch.cat(x_list, dim=0)
        b, c, f, t = x.shape
        x = self.conv_out(x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
        x = x + self.pos_emb[:t].unsqueeze(0).to(x.dtype)

        lens_after = self._feat_extract_out_lens(chunk_lengths, self.n_window)
        max_after = int(lens_after.max().item())
        mask = torch.arange(max_after, device=self.device) < lens_after.unsqueeze(1)
        valid_idx = mask.flatten().nonzero().squeeze(-1)
        h = torch.index_select(x.reshape(-1, self.d_model), 0, valid_idx)

        utt_after = self._feat_extract_out_lens(feature_lens, self.n_window)
        win_after = max_after * (self.n_window_infer // chunk_len)
        cu_lens = [0]
        for u_len in utt_after.tolist():
            u_l = int(u_len)
            cu_lens += [win_after] * (u_l // win_after)
            if u_l % win_after != 0:
                cu_lens.append(u_l % win_after)
        cu = torch.tensor(cu_lens, device=self.device, dtype=torch.int32).cumsum(-1, dtype=torch.int32)
        mx_s = int((cu[1:] - cu[:-1]).max().item())

        tap_set = {7, 15, 23, 31}
        raw_taps: Dict[int, torch.Tensor] = {}
        for li, ly in enumerate(self.layers):
            h = ly(h, cu, mx_s, causal=False)
            if li in tap_set:
                raw_taps[li] = h
        out_2048 = self.proj2(F.gelu(self.proj1(self.ln_post(h))))

        # Resample per utterance `[u_len, D] -> [3 * C_i, D]` so frame grids align 1-to-1 with 240ms streaming chunks
        utt_lens_list = [int(v) for v in utt_after.tolist()]
        target_lens = [3 * int(c_i) for c_i in chunk_counts]

        def _resample_per_utt(tensor_2d: torch.Tensor) -> torch.Tensor:
            parts = tensor_2d.split(utt_lens_list, dim=0)
            aligned: List[torch.Tensor] = []
            for p_u, tgt_l in zip(parts, target_lens):
                if int(p_u.shape[0]) == tgt_l:
                    aligned.append(p_u)
                else:
                    # [1, D, T_src] -> [1, D, tgt_l] -> [tgt_l, D]
                    r_u = (
                        F.interpolate(
                            p_u.float().transpose(0, 1).unsqueeze(0),
                            size=tgt_l,
                            mode="linear",
                            align_corners=False if tgt_l > 1 else None,
                        )[0]
                        .transpose(0, 1)
                        .to(self.dtype)
                    )
                    aligned.append(r_u)
            return torch.cat(aligned, dim=0).contiguous()

        aligned_out = _resample_per_utt(out_2048)
        aligned_taps = [_resample_per_utt(raw_taps[li]) for li in (7, 15, 23, 31)]
        return aligned_out, aligned_taps

    def forward_streaming_causal(
        self,
        wavs: Sequence[np.ndarray],
        chunk_counts: Sequence[int],
        mel_fe: Qwen3OmniWhisperMelFrontend,
        *,
        return_stage0_taps: bool = False,
        grad_ckpt: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run strictly causal `240ms (+80ms)` `O(1)` `8.32s`-window `AuT`:
        - `chunk_mels`: `[Total_Chunks, 1, 128, 32]` -> `conv2d1/2/3` -> `[:, :, :, :3]` (`3` frames / `240ms`!)
        - Cyclic positional embedding within `1.0s` / `8.32s` local receptive field + causal `window_size=(104, 0)`
        - Returns:
            * `out_3f`: `[Total_Chunks, 3, 2048]` (or `[3 * Total_Chunks, 2048]` if `return_stage0_taps=True`)
            * `taps`: `16` layer taps `[Total_Chunks, 3 * 1280]` from `AUT_16_TAP_LAYERS` (or 4 taps `[3*Total_Chunks, 1280]` for Stage-0).
        """
        chunk_mels = mel_fe.extract_causal_240ms_chunk_mels(wavs, chunk_counts)  # [T_C, 1, 128, 32]
        T_C = int(chunk_mels.shape[0])

        x_list = []
        for sub in chunk_mels.split(256, dim=0):
            z = F.gelu(self.conv2d1(sub))
            z = F.gelu(self.conv2d2(z))
            z = F.gelu(self.conv2d3(z))[
                :, :, :, :3
            ]  # [sb, 480, 16, 3] (strictly first 3 causal frames = 240ms!)
            sb, sc, sf, _ = z.shape
            x_list.append(self.conv_out(z.permute(0, 3, 1, 2).contiguous().view(sb, 3, sc * sf)))
            del z
        del chunk_mels
        x = torch.cat(x_list, dim=0)  # [T_C, 3, 1280]
        del x_list

        # Per-utterance local sinusoidal phase cycling every 4 chunks (12 frames ~ 13-frame pretrained CNN block)
        pos_idx_list: List[int] = []
        cu_list: List[int] = [0]
        acc_f = 0
        for c_i_raw in chunk_counts:
            c_i = int(c_i_raw)
            if c_i <= 0:
                continue
            f_i = 3 * c_i
            pos_idx_list.extend((k % 12) for k in range(f_i))
            acc_f += f_i
            cu_list.append(acc_f)

        pos_idx_t = torch.tensor(pos_idx_list, device=self.device, dtype=torch.long)
        h = x.reshape(3 * T_C, self.d_model) + self.pos_emb.index_select(0, pos_idx_t).to(x.dtype)
        cu = torch.tensor(cu_list, device=self.device, dtype=torch.int32)
        mx_s = max(3, max(3 * int(c) for c in chunk_counts))

        tap_16_set = set(AUT_16_TAP_LAYERS)
        s0_set = {7, 15, 23, 31}
        taps_16: List[torch.Tensor] = []
        taps_s0: List[torch.Tensor] = []

        for li, ly in enumerate(self.layers):
            if grad_ckpt and torch.is_grad_enabled():
                h = checkpoint(
                    lambda _h, _ly=ly: _ly(_h, cu, mx_s, causal=True, window_left=104),
                    h,
                    use_reentrant=False,
                )
            else:
                h = ly(h, cu, mx_s, causal=True, window_left=104)
            if return_stage0_taps:
                if li in s0_set:
                    taps_s0.append(h)
            elif li in tap_16_set:
                taps_16.append(h.reshape(T_C, 3 * self.d_model))

        out_2048 = self.proj2(F.gelu(self.proj1(self.ln_post(h))))
        if return_stage0_taps:
            return out_2048, taps_s0
        return out_2048.reshape(T_C, 3, self.output_dim), taps_16

    @torch.no_grad()
    def advance_streaming_causal_kv(
        self,
        wav16: np.ndarray,
        target_c: int,
        mel_fe: Qwen3OmniWhisperMelFrontend,
        state: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], Dict[str, Any]]:
        """Incremental stateful KV-cached `240ms (+80ms)` causal `AuT` streaming step (`O(1)` `104`-frame sliding KV!).
        Advances from `prev_c = state['chunks']` to `target_c` (`d_c = target_c - prev_c` chunks = `3 * d_c` tokens),
        returning full `[target_c, 3, 2048]` `out_3f`, `16` full `[target_c, 3 * 1280]` `taps_16`, and updated `state`."""
        target_c = max(1, int(target_c))
        if state is None or int(state.get("chunks", 0)) <= 0 or int(state.get("chunks", 0)) > target_c:
            state = {
                "chunks": 0,
                "causal_mx": None,
                "k_win": [None] * len(self.layers),
                "v_win": [None] * len(self.layers),
                "out_chunks": [],
                "taps_chunks": [[] for _ in range(len(AUT_16_TAP_LAYERS))],
            }
        prev_c = int(state["chunks"])
        if target_c == prev_c:
            full_out = state.get("_cat_out")
            full_taps = state.get("_cat_taps")
            if full_out is None or full_taps is None:
                full_out = torch.cat(state["out_chunks"], dim=0)
                full_taps = [torch.cat(tl, dim=0) for tl in state["taps_chunks"]]
                state["_cat_out"] = full_out
                state["_cat_taps"] = full_taps
            return full_out, full_taps, state

        d_c = target_c - prev_c
        new_mels, new_mx = mel_fe.extract_incremental_causal_240ms_chunk_mels(
            wav16, prev_c, target_c, prev_causal_mx=state.get("causal_mx")
        )
        state["causal_mx"] = new_mx

        x_list = []
        for sub in new_mels.split(512, dim=0):
            z = F.gelu(self.conv2d1(sub))
            z = F.gelu(self.conv2d2(z))
            z = F.gelu(self.conv2d3(z))[:, :, :, :3]
            x_list.append(z)
        x = torch.cat(x_list, dim=0)
        b, c, f, _ = x.shape
        x = self.conv_out(x.permute(0, 3, 1, 2).contiguous().view(b, 3, c * f))  # [d_c, 3, 1280]

        L_q = 3 * d_c
        prev_f = 3 * prev_c
        pos_idx_t = torch.tensor(
            [(prev_f + k) % 12 for k in range(L_q)], device=self.device, dtype=torch.long
        )
        h = x.reshape(L_q, self.d_model) + self.pos_emb.index_select(0, pos_idx_t).to(x.dtype)

        tap_map = {ly_i: ti for ti, ly_i in enumerate(AUT_16_TAP_LAYERS)}
        cu_q = torch.tensor([0, L_q], device=self.device, dtype=torch.int32)

        for li, ly in enumerate(self.layers):
            n1 = ly.self_attn_layer_norm(h)
            q_new = ly.q_proj(n1).view(L_q, ly.n_heads, ly.head_dim)
            k_new = ly.k_proj(n1).view(L_q, ly.n_heads, ly.head_dim)
            v_new = ly.v_proj(n1).view(L_q, ly.n_heads, ly.head_dim)

            k_prev = state["k_win"][li]
            v_prev = state["v_win"][li]
            if k_prev is not None and v_prev is not None:
                k_win = torch.cat([k_prev, k_new], dim=0)
                v_win = torch.cat([v_prev, v_new], dim=0)
                L_prev = int(k_prev.shape[0])
            else:
                k_win = k_new
                v_win = v_new
                L_prev = 0
            L_k = int(k_win.shape[0])

            if _fa_varlen_func is not None and q_new.is_cuda:
                cu_k = torch.tensor([0, L_k], device=self.device, dtype=torch.int32)
                attn_o = _fa_varlen_func(
                    q_new,
                    k_win,
                    v_win,
                    cu_q,
                    cu_k,
                    L_q,
                    L_k,
                    dropout_p=0.0,
                    causal=True,
                    window_size=(104, 0),
                ).reshape(L_q, ly.d_model)
            else:
                pos_q = torch.arange(L_prev, L_k, device=self.device).unsqueeze(1)
                pos_k = torch.arange(0, L_k, device=self.device).unsqueeze(0)
                m_w = (pos_q >= pos_k) & ((pos_q - pos_k) <= 104)
                qi = q_new.transpose(0, 1).unsqueeze(0)
                ki = k_win.transpose(0, 1).unsqueeze(0)
                vi = v_win.transpose(0, 1).unsqueeze(0)
                attn_o = (
                    F.scaled_dot_product_attention(qi, ki, vi, attn_mask=m_w.view(1, 1, L_q, L_k))[0]
                    .transpose(0, 1)
                    .contiguous()
                    .view(L_q, ly.d_model)
                )

            state["k_win"][li] = k_win[-104:].contiguous()
            state["v_win"][li] = v_win[-104:].contiguous()

            h = h + ly.out_proj(attn_o)
            n2 = ly.final_layer_norm(h)
            h = h + ly.fc2(F.gelu(ly.fc1(n2)))

            if li in tap_map:
                state["taps_chunks"][tap_map[li]].append(h.reshape(d_c, 3 * self.d_model).contiguous())

        out_new = (
            self.proj2(F.gelu(self.proj1(self.ln_post(h)))).reshape(d_c, 3, self.output_dim).contiguous()
        )
        state["out_chunks"].append(out_new)
        state["chunks"] = target_c

        full_out = torch.cat(state["out_chunks"], dim=0)
        full_taps = [torch.cat(tl, dim=0) for tl in state["taps_chunks"]]
        state["_cat_out"] = full_out
        state["_cat_taps"] = full_taps
        return full_out, full_taps, state


# ============================================================================


# ============================================================================
@dataclass
class _ThinkerLayerWeights:
    in_norm: torch.Tensor  # [2048] bf16
    qkv_w: torch.Tensor  # [4096 + 512 + 512 = 5120, 2048] bf16
    o_w: torch.Tensor  # [2048, 4096] bf16
    q_norm: torch.Tensor  # [128] bf16
    k_norm: torch.Tensor  # [128] bf16
    post_norm: torch.Tensor  # [2048] bf16
    router_w: torch.Tensor  # [128, 2048] bf16
    # In 8-GPU sharded BF16 mode (`E_local = 128 // shard_world`):
    #   `gu_t`: `[E_local, 2048, 1536]` bf16, `dn_t`: `[E_local, 768, 2048]` bf16
    # In single-GPU FP8 mode (`E_local = 128`) or TP-split FP8 mode (`dev_i = device2` for layers >= `split_layer`):
    #   `gu_fp8`: `[128, 1536, 2048]` float8_e4m3fn + `gu_scale`: `[128, 1536, 1]` fp16/bf16
    #   `dn_fp8`: `[128, 2048, 768]` float8_e4m3fn + `dn_scale`: `[128, 2048, 1]` fp16/bf16
    gu_t: Optional[torch.Tensor] = None
    dn_t: Optional[torch.Tensor] = None
    gu_fp8: Optional[torch.Tensor] = None
    gu_scale: Optional[torch.Tensor] = None
    dn_fp8: Optional[torch.Tensor] = None
    dn_scale: Optional[torch.Tensor] = None
    dev: Optional[torch.device] = None


class FrozenQwen3OmniThinker24L(nn.Module):
    def __init__(
        self,
        qwen3_omni_dir: Path | str = QWEN3_OMNI_DIR_DEFAULT,
        *,
        num_layers: int = 24,
        tap_layers: Optional[Sequence[int]] = None,
        device: torch.device | str = "cuda:0",
        device2: Optional[torch.device | str] = None,
        split_layer: int = 999,
        layer_devices: Optional[Sequence[torch.device | str]] = None,
        shard_group: Optional[Any] = None,
        fp8_infer: bool = False,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.device2 = torch.device(device2) if device2 is not None else self.device
        self.split_layer = int(split_layer)
        self.dtype = torch.bfloat16
        self.num_layers = int(num_layers)
        if layer_devices is not None and len(layer_devices) > 0:
            _devs = [torch.device(d) for d in layer_devices]
            self._per_layer_devs: Optional[List[torch.device]] = [
                _devs[min(len(_devs) - 1, (li * len(_devs)) // max(1, self.num_layers))]
                for li in range(self.num_layers)
            ]
        else:
            self._per_layer_devs = None
        if tap_layers is not None:
            self.tap_layers: Tuple[int, ...] = tuple(int(x) for x in tap_layers)
        else:
            self.tap_layers = (
                THINKER_48L_16_TAP_LAYERS if self.num_layers >= 48 else THINKER_24L_16_TAP_LAYERS
            )
        assert len(self.tap_layers) == 16 and max(self.tap_layers) < self.num_layers
        self.hidden_size = 2048
        self.n_q = 32
        self.n_kv = 4
        self.head_dim = 128
        self.num_experts = 128
        self.top_k = 8
        self.moe_inter = 768
        self.rope_theta = 1000000.0
        self.eps = 1e-6

        self.shard_group = shard_group if (shard_group is not None and not fp8_infer) else None
        if self.shard_group is not None and dist.is_initialized():
            self.shard_rank = dist.get_rank(self.shard_group)
            self.shard_world = dist.get_world_size(self.shard_group)
        else:
            self.shard_rank = 0
            self.shard_world = 1
        assert self.num_experts % self.shard_world == 0
        self.exp_per_rank = self.num_experts // self.shard_world
        self.exp_start = self.shard_rank * self.exp_per_rank
        self.exp_end = self.exp_start + self.exp_per_rank
        self.fp8_infer = bool(fp8_infer and self.shard_world == 1)

        q3_dir = Path(qwen3_omni_dir)
        wm = json.loads((q3_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        handles: Dict[str, Any] = {}

        def _get(k: str) -> torch.Tensor:
            sh = wm[k]
            if sh not in handles:
                handles[sh] = safe_open(str(q3_dir / sh), framework="pt", device="cpu")
            return handles[sh].get_tensor(k)

        # Only need prefix token embeddings `[4, 2048]` (`<|im_start|>user\n<|audio_start|>`) — saves `600 MB` embed table!
        emb_w = _get("thinker.model.embed_tokens.weight")
        pref_idx = torch.tensor(list(QWEN3_OMNI_AUDIO_PREFIX_IDS), dtype=torch.long)
        self.register_buffer(
            "audio_prefix_embeds",
            emb_w.index_select(0, pref_idx).to(device=self.device, dtype=self.dtype).contiguous(),
            persistent=False,
        )
        del emb_w

        if self.num_layers >= 48 and "thinker.model.norm.weight" in wm:
            _fn_dev = (
                self._per_layer_devs[self.num_layers - 1]
                if self._per_layer_devs is not None
                else (self.device2 if (self.num_layers - 1) >= self.split_layer else self.device)
            )
            self.register_buffer(
                "final_norm",
                _get("thinker.model.norm.weight").to(device=_fn_dev, dtype=self.dtype).contiguous(),
                persistent=False,
            )
        else:
            self.final_norm = None

        self.layer_weights: List[_ThinkerLayerWeights] = []
        for li in range(self.num_layers):
            ly_dev = (
                self._per_layer_devs[li]
                if self._per_layer_devs is not None
                else (self.device2 if li >= self.split_layer else self.device)
            )
            px = f"thinker.model.layers.{li}"
            in_norm = _get(f"{px}.input_layernorm.weight").to(device=ly_dev, dtype=self.dtype)
            qw = _get(f"{px}.self_attn.q_proj.weight")
            kw = _get(f"{px}.self_attn.k_proj.weight")
            vw = _get(f"{px}.self_attn.v_proj.weight")
            qkv_w = torch.cat([qw, kw, vw], dim=0).to(device=ly_dev, dtype=self.dtype).contiguous()
            del qw, kw, vw
            o_w = _get(f"{px}.self_attn.o_proj.weight").to(device=ly_dev, dtype=self.dtype)
            q_norm = _get(f"{px}.self_attn.q_norm.weight").to(device=ly_dev, dtype=self.dtype)
            k_norm = _get(f"{px}.self_attn.k_norm.weight").to(device=ly_dev, dtype=self.dtype)
            post_norm = _get(f"{px}.post_attention_layernorm.weight").to(device=ly_dev, dtype=self.dtype)
            router_w = _get(f"{px}.mlp.gate.weight").to(device=ly_dev, dtype=self.dtype)

            gu_list: List[torch.Tensor] = []
            dn_list: List[torch.Tensor] = []

            if f"{px}.mlp.experts.gate_up_proj" in wm:
                gu_all = _get(f"{px}.mlp.experts.gate_up_proj")[self.exp_start : self.exp_end]
                dn_all = _get(f"{px}.mlp.experts.down_proj")[self.exp_start : self.exp_end]
            else:
                for ei in range(self.exp_start, self.exp_end):
                    gw = _get(f"{px}.mlp.experts.{ei}.gate_proj.weight")
                    uw = _get(f"{px}.mlp.experts.{ei}.up_proj.weight")
                    dw = _get(f"{px}.mlp.experts.{ei}.down_proj.weight")
                    gu_list.append(torch.cat([gw, uw], dim=0))
                    dn_list.append(dw)
                gu_all = torch.stack(gu_list, dim=0)  # [E_local, 1536, 2048]
                dn_all = torch.stack(dn_list, dim=0)  # [E_local, 2048, 768]
                gu_list.clear()
                dn_list.clear()

            if self.fp8_infer:
                # Quantize on CPU and store PRE-TRANSPOSED `[E, K, N]` contiguous FP8 + `[E, 1, N]` BF16 scales
                # so runtime `_run_moe` performs ZERO `.transpose(1, 2).contiguous()`, ZERO `torch.unique` CPU sync,
                # and ONE single Hopper `torch._grouped_mm` per projection (~0.8ms/layer = ~20ms for 24 layers!).
                gu_sc_cpu = (
                    gu_all.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0
                ).contiguous()
                gu_q_cpu = (gu_all.float() / gu_sc_cpu).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                del gu_all
                gu_q = (
                    gu_q_cpu.transpose(1, 2).contiguous().to(device=ly_dev, non_blocking=True)
                )  # [128, 2048, 1536]
                gu_sc = (
                    gu_sc_cpu.transpose(1, 2)
                    .to(torch.bfloat16)
                    .contiguous()
                    .to(device=ly_dev, non_blocking=True)
                )  # [128, 1, 1536]
                del gu_q_cpu, gu_sc_cpu

                dn_sc_cpu = (
                    dn_all.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0
                ).contiguous()
                dn_q_cpu = (dn_all.float() / dn_sc_cpu).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                del dn_all
                dn_q = (
                    dn_q_cpu.transpose(1, 2).contiguous().to(device=ly_dev, non_blocking=True)
                )  # [128, 768, 2048]
                dn_sc = (
                    dn_sc_cpu.transpose(1, 2)
                    .to(torch.bfloat16)
                    .contiguous()
                    .to(device=ly_dev, non_blocking=True)
                )  # [128, 1, 2048]
                del dn_q_cpu, dn_sc_cpu

                self.layer_weights.append(
                    _ThinkerLayerWeights(
                        in_norm=in_norm,
                        qkv_w=qkv_w,
                        o_w=o_w,
                        q_norm=q_norm,
                        k_norm=k_norm,
                        post_norm=post_norm,
                        router_w=router_w,
                        gu_fp8=gu_q,
                        gu_scale=gu_sc,
                        dn_fp8=dn_q,
                        dn_scale=dn_sc,
                        dev=ly_dev,
                    )
                )
            else:
                # Store pre-transposed contiguous views for zero-copy Hopper `torch._grouped_mm`!
                gu_t = (
                    gu_all.to(device=ly_dev, dtype=self.dtype).transpose(1, 2).contiguous()
                )  # [E_loc, 2048, 1536]
                dn_t = (
                    dn_all.to(device=ly_dev, dtype=self.dtype).transpose(1, 2).contiguous()
                )  # [E_loc, 768, 2048]
                del gu_all, dn_all
                self.layer_weights.append(
                    _ThinkerLayerWeights(
                        in_norm=in_norm,
                        qkv_w=qkv_w,
                        o_w=o_w,
                        q_norm=q_norm,
                        k_norm=k_norm,
                        post_norm=post_norm,
                        router_w=router_w,
                        gu_t=gu_t,
                        dn_t=dn_t,
                        dev=ly_dev,
                    )
                )
        handles.clear()
        self.eval()

    def frozen_hash(self) -> str:
        h = hashlib.sha256()
        lw0 = self.layer_weights[0]
        lw_last = self.layer_weights[-1]
        for t in (self.audio_prefix_embeds, lw0.qkv_w[:8], lw0.router_w[:8], lw_last.router_w[:8]):
            h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()[:16]

    def _run_moe(self, lw: _ThinkerLayerWeights, x: torch.Tensor) -> torch.Tensor:
        T, H = x.shape
        router_logits = F.linear(x, lw.router_w)
        probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        rw, sel_exp = torch.topk(probs, self.top_k, dim=-1)
        rw = (rw / rw.sum(dim=-1, keepdim=True)).to(self.dtype)

        if self.fp8_infer:
            assert (
                lw.gu_fp8 is not None
                and lw.gu_scale is not None
                and lw.dn_fp8 is not None
                and lw.dn_scale is not None
            )
            # Zero-host-sync, zero-transpose Hopper `_grouped_mm` on pre-transposed `[128, K, N]` FP8 weights:
            # Peak reusable workspace is strictly 768 MiB (`gu_act_t` freed before `dn_act_t`), running 24 layers in ~20ms!
            flat_e = sel_exp.reshape(-1)
            sort_idx = torch.argsort(flat_e, stable=False)
            sorted_e = flat_e.index_select(0, sort_idx)
            tok_idx = torch.div(sort_idx, self.top_k, rounding_mode="floor")
            sorted_w = rw.reshape(-1).index_select(0, sort_idx)
            offs_i32 = torch.bincount(sorted_e, minlength=self.num_experts).cumsum(dim=0).to(torch.int32)

            xs = x.index_select(0, tok_idx).contiguous()
            gu_act_t = lw.gu_fp8.to(self.dtype)
            gu_act_t.mul_(lw.gu_scale)
            gu = torch._grouped_mm(xs, gu_act_t, offs=offs_i32)
            del gu_act_t, xs
            g_p, u_p = gu.split(self.moe_inter, dim=-1)
            act = (F.silu(g_p) * u_p).contiguous()
            del gu, g_p, u_p

            dn_act_t = lw.dn_fp8.to(self.dtype)
            dn_act_t.mul_(lw.dn_scale)
            ys = torch._grouped_mm(act, dn_act_t, offs=offs_i32)
            del dn_act_t, act
            yw = (ys * sorted_w.unsqueeze(-1)).to(self.dtype)
            del ys
            out = torch.zeros_like(x)
            out.index_add_(0, tok_idx, yw)
            return out

        assert lw.gu_t is not None and lw.dn_t is not None
        if self.shard_group is not None and self.shard_world > 1:
            gu_full = torch.empty(
                (self.num_experts, lw.gu_t.shape[1], lw.gu_t.shape[2]),
                device=x.device,
                dtype=lw.gu_t.dtype,
            )
            dn_full = torch.empty(
                (self.num_experts, lw.dn_t.shape[1], lw.dn_t.shape[2]),
                device=x.device,
                dtype=lw.dn_t.dtype,
            )
            dist.all_gather_into_tensor(gu_full, lw.gu_t, group=self.shard_group)
            dist.all_gather_into_tensor(dn_full, lw.dn_t, group=self.shard_group)
        else:
            gu_full = lw.gu_t
            dn_full = lw.dn_t

        flat_e = sel_exp.reshape(-1)
        sort_idx = torch.argsort(flat_e, stable=False)
        sorted_e = flat_e.index_select(0, sort_idx)
        tok_idx = torch.div(sort_idx, self.top_k, rounding_mode="floor")
        sorted_w = rw.reshape(-1).index_select(0, sort_idx)
        offs_i32 = torch.bincount(sorted_e, minlength=self.num_experts).cumsum(dim=0).to(torch.int32)

        xs = x.index_select(0, tok_idx).contiguous()
        gu = torch._grouped_mm(xs, gu_full, offs=offs_i32)
        g_p, u_p = gu.split(self.moe_inter, dim=-1)
        act = (F.silu(g_p) * u_p).contiguous()
        ys = torch._grouped_mm(act, dn_full, offs=offs_i32)
        yw = (ys * sorted_w.unsqueeze(-1)).to(self.dtype)
        out_full = torch.zeros_like(x)
        out_full.index_add_(0, tok_idx, yw)
        if self.shard_group is not None and self.shard_world > 1:
            del gu_full, dn_full
        return out_full

    @torch.no_grad()
    def forward_packed_audio(
        self,
        aut_out_3f: torch.Tensor,  # [T_C, 3, 2048] bf16
        chunk_counts: Sequence[int],  # per-utterance C_i (sum == T_C)
    ) -> List[torch.Tensor]:
        """Run 24-layer causal `Qwen3-Omni Thinker` on packed `[<|im_start|>user\\n<|audio_start|> + 3*C_i AuT_embeds]`
        and return `16` depth-aligned tensors `[T_C, 3 * 2048]` from `THINKER_24L_16_TAP_LAYERS`."""
        T_C = int(aut_out_3f.shape[0])
        pref = self.audio_prefix_embeds  # [4, 2048]
        p_len = int(pref.shape[0])

        seqs: List[torch.Tensor] = []
        pos_list: List[int] = []
        cu_list: List[int] = [0]
        tap_idx_list: List[int] = []
        c_off = 0
        tok_off = 0
        max_s = 1

        for c_i_raw in chunk_counts:
            c_i = int(c_i_raw)
            if c_i <= 0:
                continue
            f_i = 3 * c_i
            u_aut = aut_out_3f[c_off : c_off + c_i].reshape(f_i, self.hidden_size)
            u_seq = torch.cat([pref, u_aut], dim=0)
            u_len = p_len + f_i
            seqs.append(u_seq)
            pos_list.extend(range(u_len))
            tap_idx_list.extend(range(tok_off + p_len, tok_off + u_len))
            tok_off += u_len
            cu_list.append(tok_off)
            if u_len > max_s:
                max_s = u_len
            c_off += c_i

        h = torch.cat(seqs, dim=0).contiguous()  # [T_tot, 2048]
        T_tot = int(h.shape[0])
        pos_t = torch.tensor(pos_list, device=self.device, dtype=torch.long)
        cu = torch.tensor(cu_list, device=self.device, dtype=torch.int32)
        tap_t = torch.tensor(tap_idx_list, device=self.device, dtype=torch.long)
        cos, sin = _compute_1d_rope_cos_sin(pos_t, self.head_dim, self.rope_theta, dtype=self.dtype)

        tap_set = set(self.tap_layers)
        taps_16: List[torch.Tensor] = []
        q_dim = self.n_q * self.head_dim
        kv_dim = self.n_kv * self.head_dim

        for li, lw in enumerate(self.layer_weights):
            ly_dev = lw.dev if lw.dev is not None else self.device
            if h.device != ly_dev:
                h = h.to(ly_dev)
                cu = cu.to(ly_dev)
                cos = cos.to(ly_dev)
                sin = sin.to(ly_dev)
            with torch.cuda.device(ly_dev):
                n1 = _rms_norm_fp32(h, lw.in_norm, self.eps)
                qkv = F.linear(n1, lw.qkv_w)
                q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
                q = _rms_norm_fp32(q.view(T_tot, self.n_q, self.head_dim), lw.q_norm, self.eps)
                k = _rms_norm_fp32(k.view(T_tot, self.n_kv, self.head_dim), lw.k_norm, self.eps)
                v = v.view(T_tot, self.n_kv, self.head_dim)
                q, k = _apply_1d_rope_thd(q, k, cos, sin)

                if _fa_varlen_func is not None:
                    attn_o = _fa_varlen_func(
                        q, k, v, cu, cu, int(max_s), int(max_s), dropout_p=0.0, causal=True
                    ).reshape(T_tot, q_dim)
                else:
                    lens = (cu[1:] - cu[:-1]).tolist()
                    outs: List[torch.Tensor] = []
                    off = 0
                    for ln in lens:
                        L = int(ln)
                        qi = q[off : off + L].transpose(0, 1).unsqueeze(0)
                        ki = (
                            k[off : off + L]
                            .transpose(0, 1)
                            .repeat_interleave(self.n_q // self.n_kv, dim=0)
                            .unsqueeze(0)
                        )
                        vi = (
                            v[off : off + L]
                            .transpose(0, 1)
                            .repeat_interleave(self.n_q // self.n_kv, dim=0)
                            .unsqueeze(0)
                        )
                        oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True)
                        outs.append(oi[0].transpose(0, 1).contiguous().view(L, q_dim))
                        off += L
                    attn_o = torch.cat(outs, dim=0)

                h = h + F.linear(attn_o, lw.o_w)
                n2 = _rms_norm_fp32(h, lw.post_norm, self.eps)
                h = h + self._run_moe(lw, n2)

                if li in tap_set:
                    h_src = (
                        _rms_norm_fp32(h, self.final_norm, self.eps)
                        if (self.final_norm is not None and li == self.num_layers - 1)
                        else h
                    )
                    tap_loc = tap_t if tap_t.device == ly_dev else tap_t.to(ly_dev)
                    aud_h = (
                        h_src.index_select(0, tap_loc)
                        .reshape(T_C, 3 * self.hidden_size)
                        .to(self.device)
                        .contiguous()
                    )
                    taps_16.append(aud_h)

        return taps_16

    @torch.no_grad()
    def advance_streaming_kv(
        self,
        new_aut_3f: torch.Tensor,  # [d_c, 3, 2048] bf16 (ONLY the newly arrived chunks!)
        state: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[torch.Tensor], Dict[str, Any]]:
        """Incremental KV-cached 24-layer `Qwen3-Omni Thinker` streaming step (`<2.8 ms` for 2 tail chunks at EOT!).
        Prepends `<|im_start|>user\\n<|audio_start|>` on chunk 0, caches per-layer `(K, V)` and `16` tap streams,
        and processes ONLY `3 * d_c` new frames per call."""
        d_c = int(new_aut_3f.shape[0])
        if state is None or int(state.get("chunks", 0)) <= 0:
            state = {
                "chunks": 0,
                "pos_offset": 0,
                "k_cache": [None] * self.num_layers,
                "v_cache": [None] * self.num_layers,
                "taps_chunks": [[] for _ in range(len(self.tap_layers))],
            }
        if d_c <= 0:
            return [torch.cat(tl, dim=0) for tl in state["taps_chunks"]], state

        pref = self.audio_prefix_embeds  # [4, 2048]
        u_aut = new_aut_3f.reshape(3 * d_c, self.hidden_size)
        if int(state["chunks"]) == 0:
            h = torch.cat([pref, u_aut], dim=0).contiguous()
            tap_off = int(pref.shape[0])
        else:
            h = u_aut.contiguous()
            tap_off = 0

        L_q = int(h.shape[0])
        pos_off = int(state["pos_offset"])
        pos_t = torch.arange(pos_off, pos_off + L_q, device=self.device, dtype=torch.long)
        cos, sin = _compute_1d_rope_cos_sin(pos_t, self.head_dim, self.rope_theta, dtype=self.dtype)

        q_dim = self.n_q * self.head_dim
        kv_dim = self.n_kv * self.head_dim
        cu_q = torch.tensor([0, L_q], device=self.device, dtype=torch.int32)
        tap_map = {ly_i: ti for ti, ly_i in enumerate(self.tap_layers)}

        for li, lw in enumerate(self.layer_weights):
            ly_dev = lw.dev if lw.dev is not None else self.device
            if h.device != ly_dev:
                h = h.to(ly_dev)
                cu_q = cu_q.to(ly_dev)
                cos = cos.to(ly_dev)
                sin = sin.to(ly_dev)
            with torch.cuda.device(ly_dev):
                n1 = _rms_norm_fp32(h, lw.in_norm, self.eps)
                qkv = F.linear(n1, lw.qkv_w)
                q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
                q = _rms_norm_fp32(q.view(L_q, self.n_q, self.head_dim), lw.q_norm, self.eps)
                k = _rms_norm_fp32(k.view(L_q, self.n_kv, self.head_dim), lw.k_norm, self.eps)
                v = v.view(L_q, self.n_kv, self.head_dim)
                q, k = _apply_1d_rope_thd(q, k, cos, sin)

                k_prev = state["k_cache"][li]
                v_prev = state["v_cache"][li]
                if k_prev is not None and v_prev is not None:
                    k_all = torch.cat([k_prev, k], dim=0)
                    v_all = torch.cat([v_prev, v], dim=0)
                    L_prev = int(k_prev.shape[0])
                else:
                    k_all = k
                    v_all = v
                    L_prev = 0
                L_k = int(k_all.shape[0])
                state["k_cache"][li] = k_all
                state["v_cache"][li] = v_all

                if _fa_varlen_func is not None and q.is_cuda:
                    cu_k = torch.tensor([0, L_k], device=ly_dev, dtype=torch.int32)
                    attn_o = _fa_varlen_func(
                        q, k_all, v_all, cu_q, cu_k, L_q, L_k, dropout_p=0.0, causal=True
                    ).reshape(L_q, q_dim)
                else:
                    pos_q = torch.arange(L_prev, L_k, device=ly_dev).unsqueeze(1)
                    pos_k = torch.arange(0, L_k, device=ly_dev).unsqueeze(0)
                    m_c = pos_q >= pos_k
                    qi = q.transpose(0, 1).unsqueeze(0)
                    ki = k_all.transpose(0, 1).repeat_interleave(self.n_q // self.n_kv, dim=0).unsqueeze(0)
                    vi = v_all.transpose(0, 1).repeat_interleave(self.n_q // self.n_kv, dim=0).unsqueeze(0)
                    attn_o = (
                        F.scaled_dot_product_attention(qi, ki, vi, attn_mask=m_c.view(1, 1, L_q, L_k))[0]
                        .transpose(0, 1)
                        .contiguous()
                        .view(L_q, q_dim)
                    )

                h = h + F.linear(attn_o, lw.o_w)
                n2 = _rms_norm_fp32(h, lw.post_norm, self.eps)
                h = h + self._run_moe(lw, n2)

                if li in tap_map:
                    h_src = (
                        _rms_norm_fp32(h, self.final_norm, self.eps)
                        if (self.final_norm is not None and li == self.num_layers - 1)
                        else h
                    )
                    aud_h = h_src[tap_off:].reshape(d_c, 3 * self.hidden_size).to(self.device).contiguous()
                    state["taps_chunks"][tap_map[li]].append(aud_h)

        state["pos_offset"] = pos_off + L_q
        state["chunks"] = int(state["chunks"]) + d_c
        full_taps = [torch.cat(tl, dim=0) for tl in state["taps_chunks"]]
        return full_taps, state


# ============================================================================


# ============================================================================
class L0ChunkMerger(nn.Module):
    """2-Layer Full-Rank GELU MLP (`d_in -> 2048 -> 2048`, `fc2 = 0` at Step 0) writing `240ms` audio chunks + `CAM++`
    directly into `Qwen4` Layer-0 `<N>` embeddings (analogous to `ViT` PatchMerger -> `Qwen4` `<image>`!)."""

    def __init__(self, d_in: int, d_out: int = 2048) -> None:
        super().__init__()
        self.in_norm = nn.Parameter(torch.ones(int(d_in)))
        self.fc1 = nn.Linear(int(d_in), int(d_out), bias=True)
        self.fc2 = nn.Linear(int(d_out), int(d_out), bias=False)
        self.md_res: Optional[nn.Module] = None
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, x_chunk: torch.Tensor, gather_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        d0 = int(self.in_norm.shape[0])
        x_base = x_chunk[:, :d0] if x_chunk.shape[-1] > d0 else x_chunk
        xn = _rms_norm_fp32(x_base, self.in_norm)
        y = self.fc2(F.gelu(self.fc1(xn)))  # [T_C, 2048]
        if self.md_res is not None and x_chunk.shape[-1] > d0:
            y = y + self.md_res(x_chunk[:, d0:])
        if gather_idx is None:
            return y
        valid = gather_idx >= 0
        safe = gather_idx.clamp(min=0)
        picked = y.index_select(0, safe)
        return picked * valid.unsqueeze(-1).to(picked.dtype)


class BottleneckL0ChunkMerger(nn.Module):
    def __init__(self, d_in: int, d_mid: int = 2048, d_out: int = 5120) -> None:
        super().__init__()
        self.in_norm = nn.Parameter(torch.ones(int(d_in)))
        self.fc1 = nn.Linear(int(d_in), int(d_mid), bias=True)
        self.mid_norm = nn.Parameter(torch.ones(int(d_mid)))
        self.fc2 = nn.Linear(int(d_mid), int(d_out), bias=False)
        self.md_res: Optional[nn.Module] = None
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, x_chunk: torch.Tensor, gather_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        d0 = int(self.in_norm.shape[0])
        x_base = x_chunk[:, :d0] if x_chunk.shape[-1] > d0 else x_chunk
        xn = _rms_norm_fp32(x_base, self.in_norm)
        hm = _rms_norm_fp32(F.gelu(self.fc1(xn)), self.mid_norm)
        y = self.fc2(hm)
        if self.md_res is not None and x_chunk.shape[-1] > d0:
            y = y + self.md_res(x_chunk[:, d0:])
        if gather_idx is None:
            return y
        valid = gather_idx >= 0
        safe = gather_idx.clamp(min=0)
        picked = y.index_select(0, safe)
        return picked * valid.unsqueeze(-1).to(picked.dtype)


class ElasticXKVStationAdapter(nn.Module):
    """Causal Cross/Self-Attention Station Adapter (`window_chunks<=0` -> full-utterance causal; `>0` -> sliding window)
    with optional 16-station Vertical Residual Highway (`h_{s-1} -> h_s`), optional per-utterance causal `k=3` (`720ms`)
    local phoneme/onset depthwise convolution, and optional `direct_out` bypassing legacy `2304/6144` projections.
    """

    def __init__(
        self,
        d_tap: int,
        d_xkv: int = 512,
        n_heads: int = 8,
        window_chunks: int = 34,
        *,
        ffn_dim: int = 1536,
        enable_vertical_highway: bool = False,
        direct_out: bool = False,
        causal_conv_k: int = 0,
        enable_causal_ema: bool = False,
    ) -> None:
        super().__init__()
        self.d_tap = int(d_tap)
        self.d_xkv = int(d_xkv)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_xkv // self.n_heads
        assert self.n_heads * self.head_dim == self.d_xkv
        self.window_chunks = int(window_chunks)
        self.ffn_dim = int(ffn_dim)
        self.enable_vertical_highway = bool(enable_vertical_highway)
        self.direct_out = bool(direct_out)
        self.causal_conv_k = int(causal_conv_k)
        self.enable_causal_ema = bool(enable_causal_ema)

        self.in_norm = nn.Parameter(torch.ones(self.d_tap))
        self.in_proj = nn.Linear(self.d_tap, self.d_xkv, bias=False)
        if self.enable_vertical_highway:
            self.vert_norm: Optional[nn.Parameter] = nn.Parameter(torch.ones(self.d_xkv))
            self.vert_gate: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.d_xkv))
        else:
            self.vert_norm = None
            self.vert_gate = None
        if self.causal_conv_k == 3:
            self.conv_norm: Optional[nn.Parameter] = nn.Parameter(torch.ones(self.d_xkv))
            self.conv_w0: Optional[nn.Parameter] = nn.Parameter(torch.empty(self.d_xkv))
            self.conv_w1: Optional[nn.Parameter] = nn.Parameter(torch.empty(self.d_xkv))
            self.conv_w2: Optional[nn.Parameter] = nn.Parameter(torch.empty(self.d_xkv))
            self.conv_bias: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.d_xkv))
            self.conv_gate: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.d_xkv))
            nn.init.normal_(self.conv_w0, mean=0.0, std=0.02)
            nn.init.normal_(self.conv_w1, mean=0.0, std=0.02)
            nn.init.normal_(self.conv_w2, mean=0.0, std=0.02)
        else:
            self.conv_norm = None
            self.conv_w0 = None
            self.conv_w1 = None
            self.conv_w2 = None
            self.conv_bias = None
            self.conv_gate = None
        if self.enable_causal_ema:
            self.ema_norm: Optional[nn.Parameter] = nn.Parameter(torch.ones(self.d_xkv))
            self.ema_logit: Optional[nn.Parameter] = nn.Parameter(torch.linspace(1.2, 3.4, self.d_xkv))
            self.ema_gate: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.d_xkv))
        else:
            self.ema_norm = None
            self.ema_logit = None
            self.ema_gate = None
        self.qkv = nn.Linear(self.d_xkv, 3 * self.d_xkv, bias=False)
        self.o_proj = nn.Linear(self.d_xkv, self.d_xkv, bias=False)
        self.ffn_norm = nn.Parameter(torch.ones(self.d_xkv))
        self.gate_up = nn.Linear(self.d_xkv, 2 * self.ffn_dim, bias=False)
        self.down = nn.Linear(self.ffn_dim, self.d_xkv, bias=False)

        init_mods: List[nn.Linear] = [self.in_proj, self.qkv, self.o_proj, self.gate_up, self.down]
        if not self.direct_out:
            # Compact factored projections into `(na, aa, n2a, mida)` (`2304, 2304, 2304, 6144`)
            self.to_na: Optional[nn.Linear] = nn.Linear(self.d_xkv, 2304, bias=False)
            self.to_aa: Optional[nn.Linear] = nn.Linear(self.d_xkv, 2304, bias=False)
            self.to_n2a: Optional[nn.Linear] = nn.Linear(self.d_xkv, 2304, bias=False)
            self.to_mida: Optional[nn.Linear] = nn.Linear(self.ffn_dim, 6144, bias=False)
            init_mods.extend([self.to_na, self.to_aa, self.to_n2a, self.to_mida])
        else:
            self.to_na = None
            self.to_aa = None
            self.to_n2a = None
            self.to_mida = None

        for m in init_mods:
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        tap_3f_cat: torch.Tensor,  # [T_C, d_tap] bf16
        cu_chunks: torch.Tensor,  # [N_utts+1] int32
        max_chunks: int,
        cos_c: torch.Tensor,  # [T_C, head_dim]
        sin_c: torch.Tensor,  # [T_C, head_dim]
        chunk_counts_py: Optional[Sequence[int]] = None,
        h_prev: Optional[torch.Tensor] = None,
        pos_in_utt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T_C = int(tap_3f_cat.shape[0])
        h = self.in_proj(_rms_norm_fp32(tap_3f_cat, self.in_norm))
        if (
            self.enable_vertical_highway
            and h_prev is not None
            and self.vert_norm is not None
            and self.vert_gate is not None
        ):
            h = h + self.vert_gate.to(h.dtype) * _rms_norm_fp32(h_prev, self.vert_norm)
        if (
            self.causal_conv_k == 3
            and T_C > 0
            and self.conv_norm is not None
            and self.conv_w0 is not None
            and self.conv_w1 is not None
            and self.conv_w2 is not None
            and self.conv_bias is not None
            and self.conv_gate is not None
        ):
            # Vectorized zero-leakage packed 3-chunk (`720ms`) causal depthwise conv (`0` cross-utterance bleed!)
            hn_c = _rms_norm_fp32(h, self.conv_norm)
            if pos_in_utt is None:
                pos_in_utt = torch.arange(T_C, device=h.device, dtype=torch.long)
            m1 = (pos_in_utt >= 1).unsqueeze(-1)
            m2 = (pos_in_utt >= 2).unsqueeze(-1)
            h_p1 = (
                torch.cat([hn_c.new_zeros((1, self.d_xkv)), hn_c[:-1]], dim=0)
                if T_C > 1
                else torch.zeros_like(hn_c)
            )
            h_p2 = (
                torch.cat([hn_c.new_zeros((2, self.d_xkv)), hn_c[:-2]], dim=0)
                if T_C > 2
                else torch.zeros_like(hn_c)
            )
            h_m1 = torch.where(m1, h_p1, torch.zeros_like(hn_c))
            h_m2 = torch.where(m2, h_p2, torch.zeros_like(hn_c))
            cy = (
                hn_c.float() * self.conv_w0.float()
                + h_m1.float() * self.conv_w1.float()
                + h_m2.float() * self.conv_w2.float()
                + self.conv_bias.float()
            ).to(h.dtype)
            h = h + torch.tanh(self.conv_gate.float()).to(h.dtype) * F.silu(cy)
        if (
            self.enable_causal_ema
            and T_C > 0
            and self.ema_norm is not None
            and self.ema_logit is not None
            and self.ema_gate is not None
        ):
            # O(log2(max_chunks)) parallel-doubling per-utterance causal EMA scene summary (`0` cross-utterance bleed!)
            hn_e = _rms_norm_fp32(h, self.ema_norm).float()
            a_e = torch.sigmoid(self.ema_logit.float()).unsqueeze(0)  # [1, d_xkv]
            if pos_in_utt is None:
                pos_in_utt = torch.arange(T_C, device=h.device, dtype=torch.long)
            v_e = torch.where((pos_in_utt == 0).unsqueeze(-1), hn_e, (1.0 - a_e) * hn_e)
            d_e = a_e.expand(T_C, self.d_xkv)
            step_k = 1
            mx_k = max(1, int(max_chunks))
            while step_k < mx_k and step_k < T_C:
                m_k = (pos_in_utt >= step_k).unsqueeze(-1)
                v_prev = torch.cat([v_e.new_zeros((step_k, self.d_xkv)), v_e[:-step_k]], dim=0)
                d_prev = torch.cat([d_e.new_ones((step_k, self.d_xkv)), d_e[:-step_k]], dim=0)
                v_e = torch.where(m_k, v_e + d_e * v_prev, v_e)
                d_e = torch.where(m_k, d_e * d_prev, d_e)
                step_k *= 2
            h = h + torch.tanh(self.ema_gate.float()).to(h.dtype) * v_e.to(h.dtype)
        qkv = self.qkv(h).view(T_C, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q, k = _apply_1d_rope_thd(q, k, cos_c, sin_c)

        win_sz = (-1, -1) if self.window_chunks <= 0 else (self.window_chunks, 0)
        if _fa_varlen_func is not None and q.is_cuda:
            attn_o = _fa_varlen_func(
                q,
                k,
                v,
                cu_chunks,
                cu_chunks,
                int(max_chunks),
                int(max_chunks),
                dropout_p=0.0,
                causal=True,
                window_size=win_sz,
            ).reshape(T_C, self.d_xkv)
        else:
            lens = (
                [int(c) for c in chunk_counts_py if int(c) > 0]
                if chunk_counts_py is not None
                else (cu_chunks[1:] - cu_chunks[:-1]).tolist()
            )
            outs: List[torch.Tensor] = []
            off = 0
            for ln in lens:
                L = int(ln)
                qi = q[off : off + L].transpose(0, 1).unsqueeze(0)
                ki = k[off : off + L].transpose(0, 1).unsqueeze(0)
                vi = v[off : off + L].transpose(0, 1).unsqueeze(0)
                if self.window_chunks <= 0:
                    oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True)
                else:
                    idx = torch.arange(L, device=h.device)
                    m_w = (idx.unsqueeze(1) >= idx.unsqueeze(0)) & (
                        (idx.unsqueeze(1) - idx.unsqueeze(0)) <= self.window_chunks
                    )
                    oi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=m_w.view(1, 1, L, L))
                outs.append(oi[0].transpose(0, 1).contiguous().view(L, self.d_xkv))
                off += L
            attn_o = torch.cat(outs, dim=0)

        a_ctx = self.o_proj(attn_o)
        h2 = h + a_ctx
        n2 = _rms_norm_fp32(h2, self.ffn_norm)
        g, u = self.gate_up(n2).chunk(2, dim=-1)
        mid = F.silu(g) * u  # [T_C, ffn_dim]
        h3 = h2 + self.down(mid)

        if self.direct_out:
            return _rms_norm_fp32(h), _rms_norm_fp32(a_ctx), _rms_norm_fp32(h3), mid, h3
        assert (
            self.to_na is not None
            and self.to_aa is not None
            and self.to_n2a is not None
            and self.to_mida is not None
        )
        na = _rms_norm_fp32(self.to_na(h))
        aa = _rms_norm_fp32(self.to_aa(a_ctx))
        n2a = _rms_norm_fp32(self.to_n2a(h3))
        mida = self.to_mida(mid)
        return na, aa, n2a, mida, h3


class CausalDuplexHead(nn.Module):
    """`~8.2M` Hearing-Side Full-Duplex Outpost Micro-Head (`<0.18 ms / 240ms` during LLM decoding!):
    Fuses top hearing features (`AuT` in Scheme 1; `Thinker L23` semantic + `AuT` acoustic in Scheme 2) + `CAM++`
    across a 2-layer causal RoPE micro-transformer (`d=512`) to predict:
      - `gate_a_logits [T_C, 2]`: `(0=HOLD, 1=SPEECH_EOT)`
      - `duplex_4way_logits [T_C, 4]`: `(0=SPEECH_HOLD, 1=SPEECH_EOT, 2=NON_SPEECH_MUSIC_BG, 3=BARGE_IN_INTERRUPT)`
      - `sd_logits [T_C, 2]`: `(0=BYSTANDER_OR_NOISE, 1=TARGET_SPEAKER)`
      - `duplex_ctx [T_C, 512]`: summary state passed to `BrainDuplexGate`!
    """

    def __init__(self, d_in: int, d_hid: int = 512, n_heads: int = 8) -> None:
        super().__init__()
        self.d_hid = int(d_hid)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_hid // self.n_heads
        self.in_norm = nn.Parameter(torch.ones(int(d_in)))
        self.in_proj = nn.Linear(int(d_in), self.d_hid, bias=False)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "n1": nn.LayerNorm(self.d_hid),
                        "qkv": nn.Linear(self.d_hid, 3 * self.d_hid, bias=False),
                        "o": nn.Linear(self.d_hid, self.d_hid, bias=False),
                        "n2": nn.LayerNorm(self.d_hid),
                        "gu": nn.Linear(self.d_hid, 2 * 1536, bias=False),
                        "dn": nn.Linear(1536, self.d_hid, bias=False),
                    }
                )
                for _ in range(2)
            ]
        )
        self.out_norm = nn.LayerNorm(self.d_hid)
        self.gate_a_head = nn.Linear(self.d_hid, 2, bias=True)
        self.duplex_4way_head = nn.Linear(self.d_hid, 4, bias=True)
        self.sd_head = nn.Linear(self.d_hid, 2, bias=True)

    def forward(
        self,
        x_in: torch.Tensor,  # [T_C, d_in]
        cu_chunks: torch.Tensor,  # [N_utts+1] int32
        max_chunks: int,
        cos_c: torch.Tensor,
        sin_c: torch.Tensor,
        chunk_counts_py: Optional[Sequence[int]] = None,
    ) -> Dict[str, torch.Tensor]:
        T_C = int(x_in.shape[0])
        h = self.in_proj(_rms_norm_fp32(x_in, self.in_norm))
        for blk in self.blocks:
            n1 = blk["n1"](h)
            qkv = blk["qkv"](n1).view(T_C, 3, self.n_heads, self.head_dim)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            q, k = _apply_1d_rope_thd(q, k, cos_c, sin_c)
            if _fa_varlen_func is not None and q.is_cuda:
                ao = _fa_varlen_func(
                    q,
                    k,
                    v,
                    cu_chunks,
                    cu_chunks,
                    int(max_chunks),
                    int(max_chunks),
                    dropout_p=0.0,
                    causal=True,
                    window_size=(48, 0),
                ).reshape(T_C, self.d_hid)
            else:
                lens = (
                    [int(c) for c in chunk_counts_py if int(c) > 0]
                    if chunk_counts_py is not None
                    else (cu_chunks[1:] - cu_chunks[:-1]).tolist()
                )
                outs: List[torch.Tensor] = []
                off = 0
                for ln in lens:
                    L = int(ln)
                    qi = q[off : off + L].transpose(0, 1).unsqueeze(0)
                    ki = k[off : off + L].transpose(0, 1).unsqueeze(0)
                    vi = v[off : off + L].transpose(0, 1).unsqueeze(0)
                    idx_w = torch.arange(L, device=h.device)
                    m_w = (idx_w.unsqueeze(1) >= idx_w.unsqueeze(0)) & (
                        (idx_w.unsqueeze(1) - idx_w.unsqueeze(0)) <= 48
                    )
                    oi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=m_w.view(1, 1, L, L))
                    outs.append(oi[0].transpose(0, 1).contiguous().view(L, self.d_hid))
                    off += L
                ao = torch.cat(outs, dim=0)
            h = h + blk["o"](ao)
            n2 = blk["n2"](h)
            g, u = blk["gu"](n2).chunk(2, dim=-1)
            h = h + blk["dn"](F.silu(g) * u)

        hn = self.out_norm(h)
        return {
            "gate_a_logits": self.gate_a_head(hn),
            "duplex_4way_logits": self.duplex_4way_head(hn),
            "sd_logits": self.sd_head(hn),
            "duplex_ctx": hn,
        }


class BrainDuplexGate(nn.Module):
    """`~5.8M` Brain-Top Semantic EOT vs Mid-Sentence Pause Gate on `Qwen4` Final Mixer `norm_L [d=2048]` + `duplex_ctx [512]`."""

    def __init__(self, d_brain: int = 2048, d_aud_ctx: int = 512, d_mid: int = 1536) -> None:
        super().__init__()
        self.norm_b = nn.LayerNorm(int(d_brain))
        self.norm_a = nn.LayerNorm(int(d_aud_ctx))
        self.fc1 = nn.Linear(int(d_brain) + int(d_aud_ctx), int(d_mid), bias=True)
        self.fc2 = nn.Linear(int(d_mid), int(d_mid // 2), bias=True)
        self.head = nn.Linear(
            int(d_mid // 2), 2, bias=True
        )  # 0=SEMANTIC_PAUSE_HOLD, 1=SEMANTIC_EOT_COMPLETE

    def forward(self, brain_h: torch.Tensor, aud_ctx: torch.Tensor) -> torch.Tensor:
        w_dt = self.norm_b.weight.dtype
        nb = self.norm_b(brain_h.to(w_dt))
        na = self.norm_a(aud_ctx.to(w_dt))
        z = F.gelu(self.fc1(torch.cat([nb, na], dim=-1)))
        z = F.gelu(self.fc2(z))
        return self.head(z)


class OmniHearingBridges(nn.Module):
    def __init__(
        self,
        *,
        scheme: str = "long_ema",
        target_llm: str = "qwen4",
        rank_al: int = 384,
        ple_rank: int = 256,
        xkv_dim: Optional[int] = None,
        xkv_window_chunks: Optional[int] = None,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if scheme.strip() != "long_ema" or target_llm != "qwen4":
            raise ValueError("Skydive-Neo-OSS requires the long EMA bridge and Qwen4")
        self.scheme = scheme
        self.target_llm = target_llm
        self.n_stations = 16
        self.d_language = 2048
        self.l_coupled_layers = QWEN4_COUPLED_16_LAYERS
        self.a_station_map = QWEN4_A_STATION_MAP_16

        self.neutral_emb_L = nn.Parameter(torch.randn(self.d_language) * 0.02)
        self.audio_cont_emb_L = nn.Parameter(torch.randn(self.d_language) * 0.02)

        default_xkv = 512
        eff_xkv_dim = int(xkv_dim) if xkv_dim is not None else default_xkv
        eff_xkv_heads = eff_xkv_dim // 64
        assert eff_xkv_heads * 64 == eff_xkv_dim, f"xkv_dim={eff_xkv_dim} must be a multiple of head_dim=64"
        eff_xkv_ffn = eff_xkv_dim * 3
        eff_xkv_win = int(xkv_window_chunks) if xkv_window_chunks is not None else 0
        eff_vert_hw = True
        eff_conv_k = 3
        eff_ema = True
        self.thinker_num_layers = 24
        self.engram_tap_stations: Tuple[int, int] = (-1, -1)

        # Input dims per 240ms chunk:
        #   AuT final 3f = 3*2048 = 6144; AuT layer tap 3f = 3*1280 = 3840; CAM++ = 1024; Thinker layer tap 3f = 3*2048 = 6144
        self.l0_dyn_gate: Optional[nn.Linear] = None
        self.d_l0_in = (
            6144 + 6144 + 1024
        )  # Thinker (4-depth fused or L23 = 6144) + AuT (6144) + CAM++ (1024) = 13312
        self.d_station_tap = (
            6144 + 3840 + 1024
        )  # Thinker tap_s (6144) + AuT tap_s (3840) + CAM++ (1024) = 11008
        self.l0_depth_logits = None

        d_n2a_port = 2304
        self.link_AuT_L_embed = L0ChunkMerger(self.d_l0_in, self.d_language)
        self.link_A_L_embed = LowRankPhasePort(
            d_n2a_port, self.d_language, rank=256, n_phases=1, zero_init_b=True, out_scale=1.0
        )
        self.link_AuT_L_engram: Optional[nn.ModuleList] = None
        self.link_A_L_ple = LowRankPhasePort(
            2304, self.d_language, rank=int(ple_rank), n_phases=1, zero_init_b=True, out_scale=1.0
        )
        # Zero-init `fc2 = 0` Bottleneck Layer-1 PLE acoustic/timbre grounding (`13312 -> 1024 -> 2048`)
        self.link_AuT_L_ple = BottleneckL0ChunkMerger(self.d_l0_in, 1024, self.d_language)

        # Qwen4 Full-Attention Stations `(4, 7, 10, 13, 15)` -> Qwen4 FA Layers `(11, 19, 27, 35, 39)`:
        # feeds `[AuT (6144) || Thinker_L3 (6144) || Thinker_L23_norm (6144)] = 18,432` directly into `(na, n2a)` (`2 x 2304`),

        self.deep_lex_stations: Tuple[int, ...] = ()
        self.deep_lex_res: Optional[nn.ModuleDict] = None
        self.xkv_adapters = nn.ModuleList(
            [
                ElasticXKVStationAdapter(
                    self.d_station_tap,
                    d_xkv=eff_xkv_dim,
                    n_heads=eff_xkv_heads,
                    window_chunks=eff_xkv_win,
                    ffn_dim=eff_xkv_ffn,
                    enable_vertical_highway=(eff_vert_hw and (st_i > 0)),
                    direct_out=False,
                    causal_conv_k=eff_conv_k,
                    enable_causal_ema=eff_ema,
                )
                for st_i in range(self.n_stations)
            ]
        )
        # CSA2 KV-Compressor source layers `[2, 8, 14, 20]` + top semantic/DSpark layers `[36, 38, 39]`
        _csa2_top_layers = {2, 8, 14, 20, 36, 38, 39}
        station_ranks: List[int] = []
        station_ranks = [int(rank_al)] * len(self.l_coupled_layers)
        self.link_A_L = nn.ModuleList(
            [
                Qwen4FullAToLLink(is_qsa=(ll in QWEN4_QSA_LAYER_SET), rank=int(rank_al))
                for ll in self.l_coupled_layers
            ]
        )

        self.duplex_head = CausalDuplexHead(self.d_l0_in, d_hid=512, n_heads=8)
        self.brain_duplex_gate = BrainDuplexGate(d_brain=self.d_language, d_aud_ctx=512, d_mid=1536)

        self.spec: Dict[str, Any] = {
            "arch_version": "Skydive-Neo-OSS",
            "backbone_L": "Qwen4-35B-A3B",
            "target_llm": target_llm,
            "d_L": int(self.d_language),
            "bridge_arch": f"omni_{scheme}",
            "scheme": scheme,
            "omni_hearing": True,
            "direct_xkv": False,
            "gated_csa2": False,
            "causal_conv_k": int(eff_conv_k),
            "engram_tap_stations": list(self.engram_tap_stations),
            "station_ranks": station_ranks,
            "thinker_num_layers": int(self.thinker_num_layers),
            "rank_al": int(rank_al),
            "ple_embed_rank": int(ple_rank),
            "engram_embed_rank": 0,
            "xkv_dim": int(eff_xkv_dim),
            "xkv_ffn_dim": int(eff_xkv_ffn),
            "xkv_window_chunks": int(eff_xkv_win),
            "vertical_highway": bool(eff_vert_hw),
            "d_l0_in": int(self.d_l0_in),
            "l_coupled_layers": list(self.l_coupled_layers),
            "a_station_map": list(self.a_station_map),
        }
        self.to(device=torch.device(device), dtype=dtype)

    def build_station_feats_and_duplex(
        self,
        *,
        aut_out_3f: torch.Tensor,  # [T_C, 3, 2048]
        aut_16_taps: Sequence[torch.Tensor],  # 16 x [T_C, 3840]
        thinker_16_taps: Optional[Sequence[torch.Tensor]],  # 16 x [T_C, 6144] (Scheme 2) or None (Scheme 1)
        cam_chunks: torch.Tensor,  # [T_C, 1024]
        chunk_counts: Sequence[int],
        grad_ckpt: bool = False,
        start_pos_offset: int = 0,
    ) -> Tuple[AudioStationFeatsList, Dict[str, torch.Tensor]]:
        dtype = aut_out_3f.dtype
        dev = aut_out_3f.device
        T_C = int(aut_out_3f.shape[0])

        z_aut = _rms_norm_fp32(aut_out_3f.reshape(T_C, 6144)).to(dtype)
        z_cam = (_rms_norm_fp32(cam_chunks[:T_C].reshape(T_C, 1024).to(dev)) * 1.41421356).to(dtype)
        assert thinker_16_taps is not None and len(thinker_16_taps) == 16
        z_th_top = _rms_norm_fp32(thinker_16_taps[-1].reshape(T_C, 6144)).to(dtype)
        l0_cat = torch.cat([z_th_top, z_aut, z_cam], dim=-1).contiguous()  # [T_C, 13312]

        pos_list: List[int] = []
        pos_utt_local_list: List[int] = []
        cu_list: List[int] = [0]
        acc = 0
        max_c = 1
        s_off = max(0, int(start_pos_offset))
        for c_i_raw in chunk_counts:
            c_i = int(c_i_raw)
            if c_i <= 0:
                continue
            pos_list.extend(range(s_off, s_off + c_i))
            pos_utt_local_list.extend(range(c_i))
            acc += c_i
            cu_list.append(acc)
            if c_i > max_c:
                max_c = c_i
        pos_c = torch.tensor(pos_list, device=dev, dtype=torch.long)
        pos_utt_local = torch.tensor(pos_utt_local_list, device=dev, dtype=torch.long)
        cu_c = torch.tensor(cu_list, device=dev, dtype=torch.int32)
        xkv_hd = int(self.xkv_adapters[0].head_dim)
        cos_xkv, sin_xkv = _compute_1d_rope_cos_sin(pos_c, xkv_hd, 100000.0, dtype=dtype)
        cos_c, sin_c = (
            (cos_xkv, sin_xkv)
            if xkv_hd == 64
            else _compute_1d_rope_cos_sin(pos_c, 64, 100000.0, dtype=dtype)
        )

        z_dl_in: Optional[torch.Tensor] = None
        if self.deep_lex_res is not None:
            assert thinker_16_taps is not None and len(thinker_16_taps) == 16
            z_dl_l3 = _rms_norm_fp32(thinker_16_taps[2].reshape(T_C, 6144)).to(dtype)
            z_dl_top = _rms_norm_fp32(thinker_16_taps[-1].reshape(T_C, 6144)).to(dtype)
            z_dl_in = torch.cat([z_aut, z_dl_l3, z_dl_top], dim=-1).contiguous()  # [T_C, 18432]

        a_feats = AudioStationFeatsList()
        h_vert: Optional[torch.Tensor] = None
        for st_idx in range(self.n_stations):
            z_aut_s = _rms_norm_fp32(aut_16_taps[st_idx].reshape(T_C, 3840)).to(dtype)
            assert thinker_16_taps is not None
            z_th_s = _rms_norm_fp32(thinker_16_taps[st_idx].reshape(T_C, 6144)).to(dtype)
            tap_cat = torch.cat([z_th_s, z_aut_s, z_cam], dim=-1)
            adp = self.xkv_adapters[st_idx]
            if grad_ckpt and torch.is_grad_enabled():
                if h_vert is None:
                    na, aa, n2a, mida, h_vert = checkpoint(
                        lambda _tc, _adp=adp: _adp(
                            _tc, cu_c, max_c, cos_xkv, sin_xkv, chunk_counts, None, pos_utt_local
                        ),
                        tap_cat,
                        use_reentrant=False,
                    )
                else:
                    na, aa, n2a, mida, h_vert = checkpoint(
                        lambda _tc, _hp, _adp=adp: _adp(
                            _tc, cu_c, max_c, cos_xkv, sin_xkv, chunk_counts, _hp, pos_utt_local
                        ),
                        tap_cat,
                        h_vert,
                        use_reentrant=False,
                    )
            else:
                na, aa, n2a, mida, h_vert = adp(
                    tap_cat, cu_c, max_c, cos_xkv, sin_xkv, chunk_counts, h_vert, pos_utt_local
                )
            if self.deep_lex_res is not None and z_dl_in is not None and str(st_idx) in self.deep_lex_res:
                d_na, d_n2a = self.deep_lex_res[str(st_idx)](z_dl_in).chunk(2, dim=-1)
                na = na + d_na.to(na.dtype)
                n2a = n2a + d_n2a.to(n2a.dtype)
            a_feats.append((na, aa, n2a, mida))
        a_feats.ac_bypass = l0_cat
        dup_out = self.duplex_head(l0_cat, cu_c, max_c, cos_c, sin_c, chunk_counts)
        return a_feats, dup_out


def compute_omni_duplex_loss(
    dup_out: Dict[str, torch.Tensor],
    chunk_counts: Sequence[int],
    is_speech_utts: Optional[Sequence[bool]],
    *,
    brain_duplex_gate: Optional[BrainDuplexGate] = None,
    norm_S: Optional[torch.Tensor] = None,
    a_src_idx: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """4-Quadrant Full-Duplex Supervision for `CausalDuplexHead` (`8.2M`) + `BrainDuplexGate` (`5.8M`):
    1) Speech utterances (`is_speech=True`):
       - Interior chunks `0 .. C_i - 2` -> `HOLD (0)` (mid-utterance & mid-sentence pause hold);
       - Final tail chunk `C_i - 1`     -> `EOT (1)` (end-of-turn trigger), label-smoothed (`0.05`);
    2) Non-speech music / environmental audio (`is_speech=False`):
       - ALL chunks `0 .. C_i - 1`      -> `HOLD (0)` on `gate_a` AND `NON_SPEECH_MUSIC_BG (2)` on `duplex_4way`!
    3) `BrainDuplexGate` (when `norm_S` & `a_src_idx` provided):
       - Supervised on midpoint `<N>` chunk (`HOLD=0`) vs final `<N>` chunk (`EOT=1`) of every speech turn!
    """
    gate_logits = dup_out["gate_a_logits"].float()  # [T_C, 2]
    way4_logits = dup_out["duplex_4way_logits"].float()  # [T_C, 4]
    sd_logits = dup_out["sd_logits"].float()  # [T_C, 2]
    dup_ctx = dup_out["duplex_ctx"]  # [T_C, 512]
    dev = gate_logits.device
    T_C = int(gate_logits.shape[0])
    if T_C <= 0:
        return gate_logits.sum() * 0.0, 0.0

    flags = (
        list(is_speech_utts)
        if (is_speech_utts is not None and len(is_speech_utts) == len(chunk_counts))
        else ([True] * len(chunk_counts))
    )
    tgt_gate = torch.zeros((T_C,), device=dev, dtype=torch.long)
    tgt_4way = torch.zeros((T_C,), device=dev, dtype=torch.long)
    tgt_sd = torch.zeros((T_C,), device=dev, dtype=torch.long)
    weights = torch.ones((T_C,), device=dev, dtype=torch.float32)

    mid_chunks: List[int] = []
    end_chunks: List[int] = []
    off = 0
    for c_i_raw, is_sp in zip(chunk_counts, flags):
        c_i = int(c_i_raw)
        if c_i <= 0:
            continue
        if bool(is_sp):
            tgt_sd[off : off + c_i] = 1
            tgt_gate[off + c_i - 1] = 1
            tgt_4way[off + c_i - 1] = 1
            # Upweight EOT boundary chunk so 1-of-C_i positive class is well-calibrated!
            weights[off + c_i - 1] = min(8.0, max(2.0, float(c_i) * 0.35))
            end_chunks.append(off + c_i - 1)
            if c_i >= 4:
                mid_chunks.append(off + (c_i // 2))
        else:
            # Pure music / ambient background: 0% EOT trigger!
            tgt_4way[off : off + c_i] = 2
            tgt_sd[off : off + c_i] = 0
            weights[off : off + c_i] = 1.5
        off += c_i

    ce_g = F.cross_entropy(gate_logits, tgt_gate, reduction="none", label_smoothing=0.03)
    ce_4 = F.cross_entropy(way4_logits, tgt_4way, reduction="none", label_smoothing=0.03)
    ce_s = F.cross_entropy(sd_logits, tgt_sd, reduction="none", label_smoothing=0.02)
    loss_h = ((ce_g + 0.6 * ce_4 + 0.3 * ce_s) * weights).sum() / weights.sum().clamp_min(1.0)

    loss_b = gate_logits.sum() * 0.0
    if brain_duplex_gate is not None and norm_S is not None and a_src_idx is not None and end_chunks:
        a1d = a_src_idx.reshape(-1).to(dev)
        h_flat = norm_S.reshape(-1, norm_S.shape[-1])
        # Map chunk index -> Student token position where `a_src_idx == chunk_idx`
        aud_pos = (a1d >= 0).nonzero().squeeze(-1)
        if int(aud_pos.numel()) == T_C:
            cand_c = end_chunks + mid_chunks
            cand_y = ([1] * len(end_chunks)) + ([0] * len(mid_chunks))
            c_t = torch.tensor(cand_c, device=dev, dtype=torch.long)
            y_t = torch.tensor(cand_y, device=dev, dtype=torch.long)
            s_pos = aud_pos.index_select(0, c_t)
            b_logits = brain_duplex_gate(
                h_flat.index_select(0, s_pos), dup_ctx.index_select(0, c_t)
            ).float()
            loss_b = F.cross_entropy(b_logits, y_t, label_smoothing=0.03)

    tot = loss_h + 0.5 * loss_b
    return tot, float(tot.detach().item())
