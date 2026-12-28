#!/usr/bin/env python3
"""Skydive-Neo live service with streaming speech, screen prefill and verified MTP decoding.

Start with torchrun on 2, 4 or 8 CUDA GPUs. The Mac client connects over HTTP.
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

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.machinery
import io
import json
import os
from pathlib import Path
from skydive_paths import CACHE
import queue
import struct
import sys
import threading
import time
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple
import wave

import numpy as np
import torch

from skydive_paths import parse_model_args

try:
    import scipy.signal as _scipy_sig  # noqa: F401
except ImportError:
    _scipy_mod = types.ModuleType("scipy")
    _scipy_mod.__spec__ = importlib.machinery.ModuleSpec("scipy", loader=None, is_package=True)
    _scipy_mod.__path__ = []
    _scipy_sig_mod = types.ModuleType("scipy.signal")
    _scipy_sig_mod.__spec__ = importlib.machinery.ModuleSpec("scipy.signal", loader=None)

    def _shim_resample_poly(x: np.ndarray, up: int, down: int, axis: int = 0) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if up == down:
            return arr
        t = torch.from_numpy(arr).reshape(1, 1, -1)
        n_out = max(1, int(round(arr.shape[0] * float(up) / float(down))))
        out = torch.nn.functional.interpolate(t, size=n_out, mode="linear", align_corners=False)
        return out.reshape(-1).numpy()

    _scipy_opt_mod = types.ModuleType("scipy.optimize")
    _scipy_opt_mod.__spec__ = importlib.machinery.ModuleSpec("scipy.optimize", loader=None)
    _scipy_opt_mod.linear_sum_assignment = lambda *a, **kw: (np.array([], dtype=np.int64), np.array([], dtype=np.int64))  # type: ignore[attr-defined]

    _scipy_sig_mod.resample_poly = _shim_resample_poly  # type: ignore[attr-defined]
    _scipy_mod.signal = _scipy_sig_mod  # type: ignore[attr-defined]
    _scipy_mod.optimize = _scipy_opt_mod  # type: ignore[attr-defined]
    sys.modules["scipy"] = _scipy_mod
    sys.modules["scipy.signal"] = _scipy_sig_mod
    sys.modules["scipy.optimize"] = _scipy_opt_mod

try:
    import soundfile as _sf  # noqa: F401
except ImportError:
    _sf_shim = types.ModuleType("soundfile")
    _sf_shim.__spec__ = importlib.machinery.ModuleSpec("soundfile", loader=None)
    _sf_shim.__version__ = "0.12.1"

    def _shim_read(file_obj: Any, dtype: str = "float32") -> Tuple[np.ndarray, int]:
        if isinstance(file_obj, (str, Path)):
            with open(file_obj, "rb") as f_in:
                raw_bytes = f_in.read()
        else:
            raw_bytes = file_obj.read()

        if len(raw_bytes) >= 44 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
            pos = 12
            fmt_tag, channels, sample_rate, bits_per_sample = 1, 1, 16000, 16
            data_bytes = b""
            while pos + 8 <= len(raw_bytes):
                cid = raw_bytes[pos : pos + 4]
                csz = struct.unpack_from("<I", raw_bytes, pos + 4)[0]
                cbody = raw_bytes[pos + 8 : pos + 8 + csz]
                if cid == b"fmt " and len(cbody) >= 16:
                    fmt_tag, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from("<HHIIHH", cbody, 0)
                elif cid == b"data":
                    data_bytes = cbody
                    break
                pos += 8 + csz + (csz & 1)

            if fmt_tag == 3 and bits_per_sample == 32:
                arr = np.frombuffer(data_bytes, dtype="<f4").astype(np.float32)
            elif bits_per_sample == 16:
                arr = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
            elif bits_per_sample == 32:
                arr = np.frombuffer(data_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
            else:
                with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                    sample_rate = wf.getframerate()
                    channels = wf.getnchannels()
                    arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
            if channels > 1:
                arr = arr.reshape(-1, channels)
            return arr.astype(dtype), int(sample_rate)

        import torchaudio

        t_wav, sr = torchaudio.load(io.BytesIO(raw_bytes))
        arr = t_wav.transpose(0, 1).contiguous().numpy()
        if arr.shape[1] == 1:
            arr = arr[:, 0]
        return arr.astype(dtype), int(sr)

    def _shim_write(file_obj: Any, data: np.ndarray, samplerate: int, format: str = "WAV", subtype: str = "PCM_16") -> None:
        arr = np.asarray(data, dtype=np.float32)
        pcm16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
        with wave.open(file_obj, "wb") as wf:
            wf.setnchannels(1 if pcm16.ndim == 1 else pcm16.shape[1])
            wf.setsampwidth(2)
            wf.setframerate(int(samplerate))
            wf.writeframes(pcm16.tobytes())

    _sf_shim.read = _shim_read  # type: ignore[attr-defined]
    _sf_shim.write = _shim_write  # type: ignore[attr-defined]
    _sf_shim.available_formats = lambda: {"WAV": "WAV"}  # type: ignore[attr-defined]
    sys.modules["soundfile"] = _sf_shim

try:
    import transformers.processing_utils as _tpu

    _orig_gpdm = _tpu.ProcessorMixin.get_possibly_dynamic_module
    _DummyUninstalledBackend = type("_DummyUninstalledBackend", (), {})

    def _safe_gpdm(module_name: str) -> Any:
        try:
            return _orig_gpdm(module_name)
        except ModuleNotFoundError:
            return _DummyUninstalledBackend

    _tpu.ProcessorMixin.get_possibly_dynamic_module = staticmethod(_safe_gpdm)
except Exception:
    pass

# ---------------------------------------------------------------------------
# 2. SM90 `flash_attn` Bridge: Hopper `vllm_flash_attn` + Split-KV=8 GQA KV-Cache
# ---------------------------------------------------------------------------
_GQA_SPLITKV_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

constexpr int NUM_SPLITS = 8;

__global__ void kv_append_d256_bf16_kernel(
    __nv_bfloat16* __restrict__ k_cache,       // [1, MAX_S, N_KV, 256]
    __nv_bfloat16* __restrict__ v_cache,       // [1, MAX_S, N_KV, 256]
    const __nv_bfloat16* __restrict__ k_new,   // [1, M, N_KV, 256]
    const __nv_bfloat16* __restrict__ v_new,   // [1, M, N_KV, 256]
    const int32_t* __restrict__ cache_seqlens, // [1]
    int M,
    int N_KV,
    int max_seq
) {
    const int m = blockIdx.x;
    const int hkv = blockIdx.y;
    const int d = threadIdx.x;
    if (m >= M || hkv >= N_KV || d >= 256) return;
    const int dst_s = cache_seqlens[0] + m;
    if (dst_s >= 0 && dst_s < max_seq) {
        const int64_t dst_idx = (((int64_t)dst_s * N_KV + hkv) << 8) + d;
        const int64_t src_idx = (((int64_t)m * N_KV + hkv) << 8) + d;
        k_cache[dst_idx] = k_new[src_idx];
        v_cache[dst_idx] = v_new[src_idx];
    }
}

__global__ void gqa_splitkv_part_d256_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,   // [1, M, N_Q, 256]
    const __nv_bfloat16* __restrict__ k_cache, // [1, MAX_S, N_KV, 256]
    const __nv_bfloat16* __restrict__ v_cache, // [1, MAX_S, N_KV, 256]
    const int32_t* __restrict__ cache_seqlens, // [1]
    float* __restrict__ part_m,                // [M * N_Q * NUM_SPLITS]
    float* __restrict__ part_l,                // [M * N_Q * NUM_SPLITS]
    float* __restrict__ part_out,              // [M * N_Q * NUM_SPLITS * 256]
    int M,
    int N_Q,
    int N_KV,
    int max_seq,
    bool causal
) {
    const int hq = blockIdx.x;
    const int m = blockIdx.y;
    const int sp = blockIdx.z;
    if (hq >= N_Q || m >= M || sp >= NUM_SPLITS) return;

    const int part_idx = (m * N_Q + hq) * NUM_SPLITS + sp;
    const int L_prev = cache_seqlens[0];
    int S_len = causal ? (L_prev + m + 1) : (L_prev + M);
    if (S_len > max_seq) S_len = max_seq;

    const int chunk = (S_len > 0) ? ((S_len + NUM_SPLITS - 1) / NUM_SPLITS) : 0;
    const int s_begin = sp * chunk;
    const int s_end = (s_begin + chunk < S_len) ? (s_begin + chunk) : S_len;

    if (S_len <= 0 || s_begin >= s_end) {
        if (threadIdx.x == 0) {
            part_m[part_idx] = -1e30f;
            part_l[part_idx] = 0.0f;
        }
        return;
    }

    const int rep = N_Q / N_KV;
    const int hkv = hq / rep;
    const int warp_id = threadIdx.x >> 5;  // 0..3 (128 threads = 4 warps)
    const int lane = threadIdx.x & 31;     // 0..31
    const int d_base = lane << 3;          // 0, 8, ..., 248

    constexpr float scale = 0.0625f; // 1 / sqrt(256)
    const uint4 q_u4 = *reinterpret_cast<const uint4*>(q_ptr + (((int64_t)m * N_Q + hq) << 8) + d_base);
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&q_u4);
    float q_r[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_r[i] = __bfloat162float(qb[i]) * scale;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int s = s_begin + warp_id; s < s_end; s += 4) {
        const int64_t kv_off = (((int64_t)s * N_KV + hkv) << 8) + d_base;
        const uint4 k_u4 = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off));
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&k_u4);

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot += q_r[i] * __bfloat162float(kb[i]);
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, mask);
        }

        const float m_new = fmaxf(m_i, dot);
        const float alpha = expf(m_i - m_new);
        const float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        const uint4 v_u4 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off));
        const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&v_u4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * alpha + p * __bfloat162float(vb[i]);
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];

    if (lane == 0) {
        s_m[warp_id] = m_i;
        s_l[warp_id] = l_i;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[warp_id][d_base + i] = acc[i];
    }
    __syncthreads();

    float m_blk = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) m_blk = fmaxf(m_blk, s_m[w]);
    }
    float ws_arr[4];
    float l_blk = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) {
            ws_arr[w] = expf(s_m[w] - m_blk);
            l_blk += s_l[w] * ws_arr[w];
        } else {
            ws_arr[w] = 0.0f;
        }
    }
    if (threadIdx.x == 0) {
        part_m[part_idx] = m_blk;
        part_l[part_idx] = l_blk;
    }
    // 128 threads write 256 floats (2 floats per thread)
    float* dst_out = part_out + ((int64_t)part_idx << 8);
    for (int d = threadIdx.x; d < 256; d += 128) {
        dst_out[d] = s_acc[0][d] * ws_arr[0]
                   + s_acc[1][d] * ws_arr[1]
                   + s_acc[2][d] * ws_arr[2]
                   + s_acc[3][d] * ws_arr[3];
    }
}

__global__ void gqa_splitkv_reduce_d256_bf16_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_out,
    __nv_bfloat16* __restrict__ out_ptr,
    int M,
    int N_Q
) {
    const int hq = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (hq >= N_Q || m >= M || d >= 256) return;

    const int base_idx = (m * N_Q + hq) * NUM_SPLITS;
    float m_max = -1e30f;
    float ms[NUM_SPLITS];
    float ls[NUM_SPLITS];
    #pragma unroll
    for (int sp = 0; sp < NUM_SPLITS; ++sp) {
        ms[sp] = part_m[base_idx + sp];
        ls[sp] = part_l[base_idx + sp];
        if (ls[sp] > 0.0f) m_max = fmaxf(m_max, ms[sp]);
    }
    float l_sum = 0.0f;
    float acc_d = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < NUM_SPLITS; ++sp) {
        if (ls[sp] > 0.0f) {
            const float w = expf(ms[sp] - m_max);
            l_sum += ls[sp] * w;
            acc_d += part_out[((int64_t)(base_idx + sp) << 8) + d] * w;
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out_ptr[(((int64_t)m * N_Q + hq) << 8) + d] = __float2bfloat16(acc_d * inv_l);
}

torch::Tensor gqa_splitkv8_with_kvcache_d256_bf16(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor k_new,
    torch::Tensor v_new,
    torch::Tensor cache_seqlens,
    torch::Tensor scratch_m,
    torch::Tensor scratch_l,
    torch::Tensor scratch_out,
    bool causal
) {
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream();

    auto qc = q.contiguous();
    auto kn = k_new.contiguous();
    auto vn = v_new.contiguous();
    auto cs = cache_seqlens.contiguous();

    const int M = (int)qc.size(1);
    const int N_Q = (int)qc.size(2);
    const int max_seq = (int)k_cache.size(1);
    const int N_KV = (int)k_cache.size(2);
    auto out = torch::empty_like(qc);

    kv_append_d256_bf16_kernel<<<dim3(M, N_KV), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(k_cache.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(v_cache.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(kn.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(vn.data_ptr<at::BFloat16>()),
        cs.data_ptr<int32_t>(),
        M, N_KV, max_seq
    );
    gqa_splitkv_part_d256_bf16_kernel<<<dim3(N_Q, M, NUM_SPLITS), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v_cache.data_ptr<at::BFloat16>()),
        cs.data_ptr<int32_t>(),
        scratch_m.data_ptr<float>(),
        scratch_l.data_ptr<float>(),
        scratch_out.data_ptr<float>(),
        M, N_Q, N_KV, max_seq, causal
    );
    gqa_splitkv_reduce_d256_bf16_kernel<<<dim3(N_Q, M), 256, 0, stream>>>(
        scratch_m.data_ptr<float>(),
        scratch_l.data_ptr<float>(),
        scratch_out.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M, N_Q
    );
    return out;
}
"""
_GQA_SPLITKV_CPP_DECL = (
    "torch::Tensor gqa_splitkv8_with_kvcache_d256_bf16("
    "torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, "
    "torch::Tensor k_new, torch::Tensor v_new, torch::Tensor cache_seqlens, "
    "torch::Tensor scratch_m, torch::Tensor scratch_l, torch::Tensor scratch_out, bool causal);"
)


def _ensure_flash_attn_module() -> Any:
    try:
        import flash_attn as _real_fa  # noqa: F401

        return _real_fa
    except ImportError:
        pass

    import vllm.vllm_flash_attn.flash_attn_interface as _vfai
    from torch.utils.cpp_extension import load_inline

    shared_dir = os.environ.get("SKYDIVE_CUDA_SHARED_DIR", "").strip()
    bdir = Path(shared_dir) / "gqa_splitkv8_d256_sm90" if shared_dir else (CACHE / f"gqa_splitkv8_d256_{os.getuid()}")
    bdir.mkdir(parents=True, exist_ok=True)
    gqa_ext = load_inline(
        name="gqa_splitkv8_d256_cuda_ext",
        cpp_sources=[_GQA_SPLITKV_CPP_DECL],
        cuda_sources=[_GQA_SPLITKV_CUDA_SRC],
        functions=["gqa_splitkv8_with_kvcache_d256_bf16"],
        build_directory=str(bdir),
        extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++20"],
        verbose=False,
    )

    _dev_scratch: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_scratch(dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        sc = _dev_scratch.get(idx)
        if sc is None:
            # Supports up to M <= 16, N_Q <= 32, NUM_SPLITS = 8 (`4.1 MB` L2-resident FP32)
            max_parts = 16 * 32 * 8
            sm = torch.empty((max_parts,), device=dev, dtype=torch.float32)
            sl = torch.empty((max_parts,), device=dev, dtype=torch.float32)
            so = torch.empty((max_parts * 256,), device=dev, dtype=torch.float32)
            sc = (sm, sl, so)
            _dev_scratch[idx] = sc
        return sc

    def _flash_attn_varlen_func(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        dropout_p: float = 0.0,
        softmax_scale: Optional[float] = None,
        causal: bool = False,
        window_size: Tuple[int, int] = (-1, -1),
        softcap: float = 0.0,
        alibi_slopes: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        return_attn_probs: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        ws = list(window_size) if window_size is not None and tuple(window_size) != (-1, -1) else None
        return _vfai.flash_attn_varlen_func(
            q,
            k,
            v,
            int(max_seqlen_q),
            cu_seqlens_q,
            int(max_seqlen_k),
            cu_seqlens_k=cu_seqlens_k,
            dropout_p=float(dropout_p),
            softmax_scale=softmax_scale,
            causal=bool(causal),
            window_size=ws,
            softcap=float(softcap),
            alibi_slopes=alibi_slopes,
            deterministic=bool(deterministic),
            return_attn_probs=bool(return_attn_probs),
        )

    def _flash_attn_with_kvcache(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
        rotary_cos: Optional[torch.Tensor] = None,
        rotary_sin: Optional[torch.Tensor] = None,
        cache_seqlens: Optional[torch.Tensor] = None,
        cache_batch_idx: Optional[torch.Tensor] = None,
        block_table: Optional[torch.Tensor] = None,
        softmax_scale: Optional[float] = None,
        causal: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        assert k is not None and v is not None and cache_seqlens is not None
        sm, sl, so = _get_scratch(q.device)
        return gqa_ext.gqa_splitkv8_with_kvcache_d256_bf16(
            q, k_cache, v_cache, k, v, cache_seqlens, sm, sl, so, bool(causal)
        )

    fa_mod = types.ModuleType("flash_attn")
    fa_mod.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)
    fa_mod.__version__ = "2.7.4.vllm_sm90_splitkv8"
    fa_mod.flash_attn_varlen_func = _flash_attn_varlen_func  # type: ignore[attr-defined]
    fa_mod.flash_attn_with_kvcache = _flash_attn_with_kvcache  # type: ignore[attr-defined]
    sys.modules["flash_attn"] = fa_mod
    return fa_mod


if torch.cuda.is_available() and not ({"-h", "--help"} & set(sys.argv)):
    _ensure_flash_attn_module()

from PIL import Image  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from aut import _causal_mel_1shot, build_15b_r_before_text, encode_wavs_15b_aut_fast  # noqa: E402
from backbone_15b import (  # noqa: E402
    Acoustic15BLayerState,
    apply_full_rope_bthd,
    compute_full_rope,
    qwen_rms_norm,
    sdpa_causal_offset_15b,
)
from backbone_27b import compute_partial_rope  # noqa: E402
from bridges_skydive import R15B_STEM_TAP_LAYERS  # noqa: E402
from duplex_gui_harness import (  # noqa: E402
    HistoryStepItem,
    decode_pil_image,
    load_wav_16k_mono,
    parse_qwen38_tool_call,
)
from duplex_gui_harness_tp2 import (  # noqa: E402
    DuplexGUISessionTP2,
    FourTowerDuplexGUIHarnessTP2,
)
from model_4t_av_gui import (  # noqa: E402
    PIXELS_720P_MAX,
    PIXELS_720P_MIN,
    QWEN38_IMAGE_TOKEN_ID,
    QWEN38_IM_END_ID,
    QWEN38_VISION_END_ID,
    QWEN38_VISION_START_ID,
    SLOT_NEUTRAL,
    encode_patchified_images_vit,
    pil_to_qwen38_patches_720p,
    smart_resize_32,
)
from operations import _pack_3frame_chunks  # noqa: E402
from tp2_27b_mtp_engine import (  # noqa: E402
    SLOT_LIVE,
    SLOT_PRE_SCREEN,
    SLOT_SYS,
    SLOT_SYS_REPLY,
    SLOT_TURN0_ANCHOR,
    TP2Sharded27BMTPEngine,
    _fa_varlen_func as _tp2_fa_varlen,
)


def _patch_tp2_engine_fast_m5_prefill() -> None:
    """Accelerate `TP2Sharded27BMTPEngine.prefill_chunk` for `1 <= T <= 5` multimodal audio `<N>` tails
    by dispatching all 48 GDN layers through the already-verified SM90 register kernels
    (`conv1d_k4_mstep_silu_bf16` + `gdn_mstep_recurrent_snap_bf16`, `~8ms` total vs `~145ms` Python loop!)."""
    orig_prefill = TP2Sharded27BMTPEngine.prefill_chunk

    @torch.no_grad()
    def _fast_m5_prefill_chunk(
        self: TP2Sharded27BMTPEngine,
        slot_id: int,
        chunk_ids: Sequence[int],
        *,
        vis_embeds: Optional[torch.Tensor] = None,
        grids: Sequence[Tuple[int, int, int]] = (),
        a_station_feats: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
        a_src_1d: Optional[torch.Tensor] = None,
    ) -> None:
        T = len(chunk_ids)
        if T > 5 or vis_embeds is not None or grids:
            return orig_prefill(
                self,
                slot_id,
                chunk_ids,
                vis_embeds=vis_embeds,
                grids=grids,
                a_station_feats=a_station_feats,
                a_src_1d=a_src_1d,
            )
        meta = self.arena_meta[slot_id]
        if (
            slot_id == SLOT_LIVE
            and meta.has_pending_mtp
            and a_station_feats is None
            and all(t >= 0 and t != self.QWEN38_IMAGE_TOKEN_ID for t in chunk_ids)
            and max(meta.computed_len, meta.mrope_pos) + T + 8 < self.max_seq_len
        ):
            self.prefill_small_live_graphed(chunk_ids)
            return

        pos_3d, next_pos = self._build_chunk_mrope_pos_3d(meta.mrope_pos, chunk_ids, ())
        cosL, sinL = self.compute_interleaved_mrope_cos_sin(pos_3d, self.rot_dim, self.rope_theta)
        ids_t = torch.tensor([list(chunk_ids)], dtype=torch.long, device=self.device)
        from operations import embed_l_ids_v3

        hL = embed_l_ids_v3(self, ids_t, self.bridges.neutral_emb_L, self.bridges.audio_cont_emb_L)
        has_audio = a_station_feats is not None and a_src_1d is not None and len(a_station_feats) > 0
        if has_audio and hasattr(self.bridges, "link_A_L_embed"):
            a_emb_src = a_station_feats[-1][2]  # type: ignore[index]
            if a_emb_src.shape[0] > 0:
                hL = hL + self.bridges.link_A_L_embed(a_emb_src, gather_idx=a_src_1d).unsqueeze(0).to(torch.bfloat16)
        h_embed = hL
        r = self.tp_rank
        start_len = meta.computed_len
        end_len = start_len + T

        cuq = torch.tensor([0, T], device=self.device, dtype=torch.int32)
        cuk = torch.tensor([0, end_len], device=self.device, dtype=torch.int32)
        lut = self.lut_l8
        ext_prim = self.ext_prim
        ext = self.ext_tp2
        C_qkv = self.C_qkv_local
        z_off = C_qkv
        a_off = C_qkv + self.gdn_v_local * 128
        b_off = a_off + self.gdn_v_local

        for li, ly in enumerate(self.layers):
            slot = ly.slot_idx
            n_rot = ext.gemma_rmsnorm_rht128_bf16(hL, ly.in_norm, ly.su_in, self.eps)
            if ly.layer_type == "full_attention":
                qkv = ext.c8_g128_u2_splitk4_gemv_bf16(n_rot, ly.qkv_c8, ly.qkv_sc, lut, self.gemv_scratch_f32, 8)
                qg = qkv[..., :6144].view(1, T, 12, 512)
                q = qg[..., :256]
                gate = qg[..., 256:]
                k = qkv[..., 6144:6656].view(1, T, 2, 256)
                v = qkv[..., 6656:].view(1, T, 2, 256)

                st_idx = self.l_layer_to_st.get(li, -1) if has_audio else -1
                if st_idx >= 0:
                    lk_AL = self.bridges.link_A_L[st_idx]
                    na, aa, n2a, mida = a_station_feats[st_idx]  # type: ignore[index]
                    dq_f, dk_f, dv_f = lk_AL.split_qkv_b(lk_AL.s2b_qkv(na, gather_idx=a_src_1d).unsqueeze(0))
                    q = q + dq_f.to(torch.bfloat16).view(1, T, 24, 256)[:, :, r * 12 : (r + 1) * 12, :]
                    k = k + dk_f.to(torch.bfloat16).view(1, T, 4, 256)[:, :, r * 2 : (r + 1) * 2, :]
                    v = v + dv_f.to(torch.bfloat16).view(1, T, 4, 256)[:, :, r * 2 : (r + 1) * 2, :]

                q = ext_prim.partial_rope_bf16(self._rms_norm(q.contiguous(), ly.q_norm), cosL, sinL, 64, False)
                k = ext_prim.partial_rope_bf16(self._rms_norm(k.contiguous(), ly.k_norm), cosL, sinL, 64, False)

                self.k_arena[slot_id][slot, :, start_len:end_len].copy_(k)
                self.v_arena[slot_id][slot, :, start_len:end_len].copy_(v)
                a_fa = _tp2_fa_varlen(
                    q.reshape(T, 12, 256),
                    self.k_arena[slot_id][slot, :, :end_len].reshape(end_len, 2, 256),
                    self.v_arena[slot_id][slot, :, :end_len].reshape(end_len, 2, 256),
                    cu_seqlens_q=cuq,
                    cu_seqlens_k=cuk,
                    max_seqlen_q=T,
                    max_seqlen_k=end_len,
                    causal=True,
                ).view(1, T, 12, 256)

                a = (a_fa * torch.sigmoid(gate)).reshape(1, T, 3072)
                a_rot = ext_prim.rht128_fused_bf16(a.contiguous(), ly.su_out_local, True)
                o_part = ext.c8_g128_u2_splitk4_gemv_bf16(a_rot, ly.o_c8, ly.o_sc, lut, self.gemv_scratch_f32, 8)
                dist.all_reduce(o_part, group=self.tp_group)
                if st_idx >= 0:
                    o_part = o_part + lk_AL.s2b_o(aa, gather_idx=a_src_1d).unsqueeze(0).to(torch.bfloat16)
                hL = hL + o_part

                n2_rot = ext.gemma_rmsnorm_rht128_bf16(hL, ly.post_norm, ly.su_mlp, self.eps)
                gu = ext.c8_g128_u2_splitk4_gemv_bf16(n2_rot, ly.gu_c8, ly.gu_sc, lut, self.gemv_scratch_f32, 8)
                if st_idx >= 0:
                    g_L, u_L = gu[..., :8704], gu[..., 8704:]
                    dg_f, du_f = lk_AL.split_gu_b(lk_AL.s2b_ffn_gu(n2a, gather_idx=a_src_1d).unsqueeze(0))
                    g_L = g_L + dg_f[..., r * 8704 : (r + 1) * 8704].to(torch.bfloat16)
                    u_L = u_L + du_f[..., r * 8704 : (r + 1) * 8704].to(torch.bfloat16)
                    mid = ext_prim.swiglu_bf16_fwd(g_L.contiguous(), u_L.contiguous())
                    mid_rot = ext_prim.rht128_fused_bf16(mid, ly.su_dn_local, True)
                else:
                    mid_rot = ext.swiglu_rht128_bf16(gu, ly.su_dn_local)
                dn_part = ext.c8_g128_u2_splitk4_gemv_bf16(mid_rot, ly.dn_c8, ly.dn_sc, lut, self.gemv_scratch_f32, 8)
                dist.all_reduce(dn_part, group=self.tp_group)
                if st_idx >= 0:
                    dn_part = dn_part + lk_AL.s2b_ffn_dn(mida, gather_idx=a_src_1d).unsqueeze(0).to(torch.bfloat16)
                hL = hL + dn_part
            else:
                qzab = ext.c8_g128_u2_splitk4_gemv_bf16(n_rot, ly.qzab_c8, ly.qzab_sc, lut, self.gemv_scratch_f32, 8)
                qkv_c = ext.conv1d_k4_mstep_silu_bf16(
                    qzab, ly.conv1d_w, self.conv_arena[slot_id, slot], None, C_qkv, slot, self.n_gdn, False
                )
                y_gdn = ext.gdn_mstep_recurrent_snap_bf16(
                    qkv_c,
                    qzab,
                    ly.A_log,
                    ly.dt_bias,
                    self.gdn_arena[slot_id, slot],
                    None,
                    self.gdn_k_local,
                    self.gdn_v_local,
                    a_off,
                    b_off,
                    slot,
                    self.n_gdn,
                    False,
                    self.gdn_state_is_vk,
                )
                a_rot = ext.gated_rmsnorm_rht128_bf16(y_gdn, qzab, ly.gdn_norm, ly.su_out_local, z_off, self.eps)
                o_part = ext.c8_g128_u2_splitk4_gemv_bf16(a_rot, ly.gdn_o_c8, ly.gdn_o_sc, lut, self.gemv_scratch_f32, 8)
                dist.all_reduce(o_part, group=self.tp_group)
                hL = hL + o_part

                n2_rot = ext.gemma_rmsnorm_rht128_bf16(hL, ly.post_norm, ly.su_mlp, self.eps)
                gu = ext.c8_g128_u2_splitk4_gemv_bf16(n2_rot, ly.gu_c8, ly.gu_sc, lut, self.gemv_scratch_f32, 8)
                mid_rot = ext.swiglu_rht128_bf16(gu, ly.su_dn_local)
                dn_part = ext.c8_g128_u2_splitk4_gemv_bf16(mid_rot, ly.dn_c8, ly.dn_sc, lut, self.gemv_scratch_f32, 8)
                dist.all_reduce(dn_part, group=self.tp_group)
                hL = hL + dn_part

        meta.computed_len = end_len
        meta.mrope_pos = next_pos
        h_norm_all = self._rms_norm(hL, self.final_norm_L)
        self.last_hidden_arena[slot_id].copy_(h_norm_all[:, -1:, :])
        if not meta.has_pending_mtp:
            if T > 1:
                self.mtp.forward_prefill_large(
                    inputs_embeds=h_embed[:, 1:, :],
                    hidden_states=h_norm_all[:, :-1, :],
                    cos=cosL[:, :-1, :, :],
                    sin=sinL[:, :-1, :, :],
                    k_cache=self.mtp_k_arena[slot_id],
                    v_cache=self.mtp_v_arena[slot_id],
                    start_len=meta.mtp_computed_len,
                    kv_only=True,
                )
                meta.mtp_computed_len += T - 1
        else:
            hid_cat = torch.cat([self.pending_mtp_hidden_arena[slot_id], h_norm_all[:, :-1, :]], dim=1)
            cos_cat = torch.cat([self.pending_mtp_cos_arena[slot_id], cosL[:, :-1, :, :]], dim=1)
            sin_cat = torch.cat([self.pending_mtp_sin_arena[slot_id], sinL[:, :-1, :, :]], dim=1)
            self.mtp.forward_prefill_large(
                inputs_embeds=h_embed,
                hidden_states=hid_cat,
                cos=cos_cat,
                sin=sin_cat,
                k_cache=self.mtp_k_arena[slot_id],
                v_cache=self.mtp_v_arena[slot_id],
                start_len=meta.mtp_computed_len,
                kv_only=True,
            )
            meta.mtp_computed_len += T
        self.pending_mtp_hidden_arena[slot_id].copy_(h_norm_all[:, -1:, :])
        self.pending_mtp_cos_arena[slot_id].copy_(cosL[:, -1:, :, :])
        self.pending_mtp_sin_arena[slot_id].copy_(sinL[:, -1:, :, :])
        meta.has_pending_mtp = True

    TP2Sharded27BMTPEngine.prefill_chunk = _fast_m5_prefill_chunk  # type: ignore[method-assign]


_patch_tp2_engine_fast_m5_prefill()


class MainThreadGPUExecutor:
    """Dispatches 100% of Rank-0 GPU + NCCL RPC work onto the single warmed Main Thread."""

    def __init__(self) -> None:
        self._q: "queue.Queue[Tuple[Any, Tuple[Any, ...], Dict[str, Any], Optional[threading.Event], Dict[str, Any]]]" = queue.Queue()

    def submit_sync(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        ev = threading.Event()
        box: Dict[str, Any] = {}
        self._q.put((fn, args, kwargs, ev, box))
        ev.wait()
        if "err" in box:
            raise box["err"]
        return box.get("res")

    def submit_fire_and_forget(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        self._q.put((fn, args, kwargs, None, {}))

    def serve_forever_on_main_thread(self) -> None:
        while True:
            fn, args, kwargs, ev, box = self._q.get()
            try:
                box["res"] = fn(*args, **kwargs)
            except Exception as exc:
                box["err"] = exc
                if ev is None:
                    import traceback

                    traceback.print_exc()
            finally:
                if ev is not None:
                    ev.set()


class IncrementalAuTStream:
    """Exact Incremental Block-B=2 (`160ms`) Causal Streaming `AuT` (`post_encoder` contract).

    Eliminates full-utterance re-running of `AuT` at EOT:
      1. Incrementally computes and caches finalized CausalMel frames (`[128, M_safe]`, 320ms warmup + running cummax);
      2. Incrementally runs 3-layer Conv2d frontend ONLY on newly completed `100`-mel (`1.0s` = `13` 13Hz token) chunks;
      3. Caches 24-layer `AuT` `(K, V)` states across all closed `B=2` (`160ms`) 13Hz blocks (`mel_needed <= M_safe`),
         advancing during `0.72s` (`3` `<N>`) streaming ticks;
      4. At EOT (`finalize_eot`), runs Mel + Conv2d + 24-layer `AuT` + `ln_post/proj1/proj2/audio_adapter` ONLY on the
         final `< 0.85s` tail.
    """

    def __init__(self, frontend: Any) -> None:
        self.fe = frontend
        self.enc = frontend.audio_encoder
        self.dev = frontend.device
        self.dtype = frontend.dtype
        if not hasattr(frontend, "_mel_filters_dev"):
            frontend._mel_filters_dev = torch.from_numpy(
                np.asarray(frontend.feature_extractor.mel_filters, dtype=np.float32)
            ).to(self.dev)
            frontend._hann_dev = torch.hann_window(400, device=self.dev, dtype=torch.float32)
        self.safe_mel: Optional[torch.Tensor] = None
        self.running_peak_last: float = -1e30
        self.conv_13hz_chunks: List[torch.Tensor] = []
        self.kv_cache: List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = [
            (None, None) for _ in range(len(self.enc.layers))
        ]
        self.closed_13_len: int = 0
        self.final_12p5_feats: List[torch.Tensor] = []
        self.final_12p5_len: int = 0

    @staticmethod
    def idx_13_for_12p5(t: int) -> int:
        r = t % 25
        return (t // 25) * 26 + r + (1 if r >= 12 else 0)

    @staticmethod
    def mel_needed_for_closed_13(n_closed_13: int) -> int:
        if n_closed_13 <= 0:
            return 0
        i_last = n_closed_13 - 1
        k_blk = i_last // 13
        u_rem = i_last % 13
        return min(100 * k_blk + 99, 100 * k_blk + 8 * u_rem + 7) + 1

    def _conv_100mel_chunks(self, mel_128_x_100k: torch.Tensor) -> torch.Tensor:
        K = int(mel_128_x_100k.shape[-1]) // 100
        chunks = mel_128_x_100k.T.reshape(K, 100, 128).transpose(1, 2).unsqueeze(1).contiguous()
        e = F.gelu(self.enc.conv2d1(chunks))
        e = F.gelu(self.enc.conv2d2(e))
        e = F.gelu(self.enc.conv2d3(e))
        b, c, f, t = e.size()
        out = self.enc.conv_out(e.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
        pos = self.enc.positional_embedding.positional_embedding[:t, :].unsqueeze(0).to(out.dtype)
        return (out + pos).reshape(K * t, -1)

    def _advance_aut_layers(self, x_new_13: torch.Tensor, *, commit_kv: bool) -> torch.Tensor:
        L_new = int(x_new_13.shape[0])
        L_pre = self.closed_13_len
        i = torch.arange(L_new, device=self.dev).unsqueeze(1)
        j = torch.arange(L_new, device=self.dev).unsqueeze(0)
        allow_tail = j <= ((i // 2) * 2 + 1)
        neg = torch.finfo(self.dtype).min
        tail_mask = torch.where(
            allow_tail,
            torch.zeros((), device=self.dev, dtype=self.dtype),
            torch.full((), neg, device=self.dev, dtype=self.dtype),
        )
        if L_pre > 0:
            pre_zeros = torch.zeros((L_new, L_pre), device=self.dev, dtype=self.dtype)
            attn_mask = torch.cat([pre_zeros, tail_mask], dim=1)[None, None, :, :]
        else:
            attn_mask = tail_mask[None, None, :, :]

        h = x_new_13
        for li, ly in enumerate(self.enc.layers):
            res = h
            hn = ly.self_attn_layer_norm(h)
            sa = ly.self_attn
            q = sa.q_proj(hn).reshape(L_new, sa.num_heads, -1).transpose(0, 1).unsqueeze(0)
            k = sa.k_proj(hn).reshape(L_new, sa.num_heads, -1).transpose(0, 1).unsqueeze(0)
            v = sa.v_proj(hn).reshape(L_new, sa.num_heads, -1).transpose(0, 1).unsqueeze(0)
            kp, vp = self.kv_cache[li]
            k_all = k if kp is None else torch.cat([kp, k], dim=2)
            v_all = v if vp is None else torch.cat([vp, v], dim=2)
            if commit_kv:
                self.kv_cache[li] = (k_all, v_all)
            ao = F.scaled_dot_product_attention(
                q,
                k_all,
                v_all,
                attn_mask=attn_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=getattr(sa, "scaling", None),
            )
            ao = ao.squeeze(0).transpose(0, 1).reshape(L_new, -1).contiguous()
            h = res + sa.out_proj(ao)
            res2 = h
            h2 = ly.final_layer_norm(h)
            h = res2 + ly.fc2(ly.activation_fn(ly.fc1(h2)))
        if commit_kv:
            self.closed_13_len += L_new
        return h

    def _project_12p5_slice(self, enc_13_slice: torch.Tensor, start_13: int, t_start: int, t_end: int) -> torch.Tensor:
        if t_end <= t_start:
            return torch.zeros((0, 2048), device=self.dev, dtype=torch.bfloat16)
        idxs = [self.idx_13_for_12p5(t) - start_13 for t in range(t_start, t_end)]
        idx_t = torch.tensor(idxs, device=self.dev, dtype=torch.long)
        sel = enc_13_slice.index_select(0, idx_t)
        hp = self.enc.proj2(self.enc.act(self.enc.proj1(self.enc.ln_post(sel))))
        return self.fe.audio_adapter(hp).to(torch.bfloat16)

    def _update_safe_mel_and_closed_prefix(self, w_arr: np.ndarray) -> None:
        n_samp = int(w_arr.size)
        if n_samp < 5160:
            return
        n_safe = (n_samp - 200) // 160 + 1
        prev_safe = 0 if self.safe_mel is None else int(self.safe_mel.shape[-1])
        if n_safe > prev_safe:
            if prev_safe == 0:
                x = torch.from_numpy(w_arr[: (n_safe - 1) * 160 + 200]).to(self.dev)
                buf = torch.cat([x[1:201].flip(0), x], dim=0)
                frames = buf[: (n_safe - 1) * 160 + 400].unfold(0, 400, 160) * self.fe._hann_dev
                mag = torch.fft.rfft(frames, n=400, dim=-1).abs().pow(2).T
                logs = torch.clamp(self.fe._mel_filters_dev.T @ mag, min=1e-10).log10()
                peak = logs.amax(dim=0, keepdim=True)
                w_peak = peak[:, :32].amax(dim=-1, keepdim=True)
                if n_safe <= 32:
                    running = w_peak.expand(1, n_safe)
                else:
                    run_tail = torch.maximum(peak[:, 32:].cummax(dim=-1).values, w_peak)
                    running = torch.cat([w_peak.expand(1, 32), run_tail], dim=-1)
                self.running_peak_last = float(running[0, -1].item())
                self.safe_mel = (torch.maximum(logs, running - 8.0) + 4.0) / 4.0
            else:
                s0 = prev_safe * 160 - 200
                s1 = (n_safe - 1) * 160 + 200
                seg = torch.from_numpy(w_arr[s0:s1]).to(self.dev)
                frames = seg.unfold(0, 400, 160) * self.fe._hann_dev
                mag = torch.fft.rfft(frames, n=400, dim=-1).abs().pow(2).T
                logs = torch.clamp(self.fe._mel_filters_dev.T @ mag, min=1e-10).log10()
                peak = logs.amax(dim=0, keepdim=True)
                prev_max = torch.full((1, 1), self.running_peak_last, device=self.dev, dtype=torch.float32)
                running = torch.maximum(peak.cummax(dim=-1).values, prev_max)
                self.running_peak_last = float(running[0, -1].item())
                mel_new = (torch.maximum(logs, running - 8.0) + 4.0) / 4.0
                assert self.safe_mel is not None
                self.safe_mel = torch.cat([self.safe_mel, mel_new], dim=-1)

        total_safe = 0 if self.safe_mel is None else int(self.safe_mel.shape[-1])
        done_100 = len(self.conv_13hz_chunks)
        avail_100 = total_safe // 100
        if avail_100 > done_100 and self.safe_mel is not None:
            mel_sub = self.safe_mel[:, done_100 * 100 : avail_100 * 100].to(self.dtype)
            c_out = self._conv_100mel_chunks(mel_sub)
            for k in range(avail_100 - done_100):
                self.conv_13hz_chunks.append(c_out[k * 13 : (k + 1) * 13])

        max_closed_13 = self.closed_13_len
        while self.mel_needed_for_closed_13(max_closed_13 + 2) <= total_safe:
            max_closed_13 += 2

        if max_closed_13 > self.closed_13_len and self.safe_mel is not None:
            need_100 = (max_closed_13 + 12) // 13
            parts = list(self.conv_13hz_chunks[: min(len(self.conv_13hz_chunks), need_100)])
            if need_100 > len(self.conv_13hz_chunks):
                rem_start = len(self.conv_13hz_chunks) * 100
                tail_safe = self.safe_mel[:, rem_start:total_safe].to(self.dtype)
                pad_c = F.pad(tail_safe, (0, 100 - int(tail_safe.shape[-1])))
                parts.append(self._conv_100mel_chunks(pad_c))
            cat_13 = torch.cat(parts, dim=0)
            x_inc = cat_13[self.closed_13_len : max_closed_13]
            old_closed = self.closed_13_len
            enc_inc = self._advance_aut_layers(x_inc, commit_kv=True)
            new_t_end = self.final_12p5_len
            while self.idx_13_for_12p5(new_t_end) < self.closed_13_len:
                new_t_end += 1
            if new_t_end > self.final_12p5_len:
                f_inc = self._project_12p5_slice(enc_inc, old_closed, self.final_12p5_len, new_t_end)
                self.final_12p5_feats.append(f_inc)
                self.final_12p5_len = new_t_end

    @torch.no_grad()
    def step_streaming_safe(self, w_arr: np.ndarray) -> torch.Tensor:
        self._update_safe_mel_and_closed_prefix(w_arr)
        if not self.final_12p5_feats:
            return torch.zeros((0, 2048), device=self.dev, dtype=torch.bfloat16)
        return torch.cat(self.final_12p5_feats, dim=0)

    @torch.no_grad()
    def finalize_eot(self, w_arr: np.ndarray) -> torch.Tensor:
        n_real_mel = int(w_arr.size) // 160
        if n_real_mel <= 0:
            return torch.zeros((1, 2048), device=self.dev, dtype=torch.bfloat16)
        f_real = max(1, n_real_mel // 8)
        pad_mel = ((max(n_real_mel, 48) + 199) // 200) * 200
        need_samp = pad_mel * 160
        w_pad = np.pad(w_arr, (0, need_samp - w_arr.size), mode="constant") if w_arr.size < need_samp else w_arr[:need_samp]

        prev_safe = 0 if self.safe_mel is None else int(self.safe_mel.shape[-1])
        if prev_safe == 0:
            mel_all = _causal_mel_1shot(self.fe, w_pad).to(self.dtype)
            c_all = self._conv_100mel_chunks(mel_all)
            enc_tail = self._advance_aut_layers(c_all, commit_kv=False)
            return self._project_12p5_slice(enc_tail, 0, 0, f_real)

        s0 = prev_safe * 160 - 200
        s1 = (pad_mel - 1) * 160 + 200
        if s1 <= w_pad.size:
            seg = torch.from_numpy(w_pad[s0:s1]).to(self.dev)
        else:
            x_t = torch.from_numpy(w_pad[s0:]).to(self.dev)
            k = s1 - w_pad.size
            seg = torch.cat([x_t, x_t[-k - 1 : -1].flip(0)], dim=0)
        n_tail_mel = pad_mel - prev_safe
        frames = seg[: (n_tail_mel - 1) * 160 + 400].unfold(0, 400, 160) * self.fe._hann_dev
        mag = torch.fft.rfft(frames, n=400, dim=-1).abs().pow(2).T
        logs = torch.clamp(self.fe._mel_filters_dev.T @ mag, min=1e-10).log10()
        peak = logs.amax(dim=0, keepdim=True)
        prev_max = torch.full((1, 1), self.running_peak_last, device=self.dev, dtype=torch.float32)
        running = torch.maximum(peak.cummax(dim=-1).values, prev_max)
        mel_tail = ((torch.maximum(logs, running - 8.0) + 4.0) / 4.0).to(self.dtype)

        done_100 = len(self.conv_13hz_chunks)
        assert self.safe_mel is not None
        if prev_safe > done_100 * 100:
            mel_rem = torch.cat([self.safe_mel[:, done_100 * 100 :].to(self.dtype), mel_tail], dim=-1)
        else:
            mel_rem = mel_tail
        c_rem = self._conv_100mel_chunks(mel_rem)
        start_rem_13 = done_100 * 13
        if self.closed_13_len <= start_rem_13:
            pre_13 = torch.cat(self.conv_13hz_chunks, dim=0)[self.closed_13_len:] if self.conv_13hz_chunks else c_rem[:0]
            x_tail_13 = torch.cat([pre_13, c_rem], dim=0)
        else:
            x_tail_13 = c_rem[self.closed_13_len - start_rem_13 :]

        enc_tail = self._advance_aut_layers(x_tail_13, commit_kv=False)
        feats = list(self.final_12p5_feats)
        if f_real > self.final_12p5_len:
            feats.append(self._project_12p5_slice(enc_tail, self.closed_13_len, self.final_12p5_len, f_real))
        out = torch.cat(feats, dim=0) if feats else torch.zeros((1, 2048), device=self.dev, dtype=torch.bfloat16)
        return out[:f_real]


@torch.no_grad()
def pil_to_qwen38_vit_embeds_720p_fast(
    vit: Any,
    im: Image.Image,
    device: torch.device,
    *,
    max_pixels: int = PIXELS_720P_MAX,
    min_pixels: int = PIXELS_720P_MIN,
) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
    """100% bit-exact GPU-accelerated equivalent of `pil_to_qwen38_patches_720p` + `encode_patchified_images_vit`
    (`max_diff == 0.0`! Moves 2.7MB uint8 RGB directly to GPU and performs float32->fp16->bf16 normalization &
    9D patch permutation on GPU in 0.12ms instead of 28ms single-core CPU NumPy)."""
    rgb = im.convert("RGB")
    w_orig, h_orig = rgb.size
    r_h, r_w = smart_resize_32(h_orig, w_orig, factor=32, min_pixels=min_pixels, max_pixels=max_pixels)
    if (w_orig, h_orig) != (r_w, r_h):
        rgb = rgb.resize((r_w, r_h), resample=Image.BICUBIC)
    u8 = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8).to(device=device, non_blocking=True).view(r_h, r_w, 3)
    arr_chw = ((u8.to(torch.float32) / 255.0) * 2.0 - 1.0).to(torch.float16).to(torch.bfloat16).permute(2, 0, 1)
    patches_tchw = torch.stack((arr_chw, arr_chw), dim=0)
    grid_h = r_h // 16
    grid_w = r_w // 16
    pv = (
        patches_tchw.view(1, 2, 3, grid_h // 2, 2, 16, grid_w // 2, 2, 16)
        .permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        .reshape(grid_h * grid_w, 1536)
        .contiguous()
    )
    g_thw = (1, grid_h, grid_w)
    res = vit(pv, grid_thw=torch.tensor([g_thw], dtype=torch.long, device=device))
    emb = res.pooler_output if hasattr(res, "pooler_output") else (res[0] if isinstance(res, tuple) else res)
    return emb.to(dtype=torch.bfloat16), g_thw


@torch.no_grad()
def pil_to_qwen38_vit_embeds_and_u8_720p_fast(
    vit: Any,
    im: Image.Image,
    device: torch.device,
    *,
    max_pixels: int = PIXELS_720P_MAX,
    min_pixels: int = PIXELS_720P_MIN,
) -> Tuple[torch.Tensor, Tuple[int, int, int], torch.Tensor]:
    """Same bit-exact GPU ViT encoder, also returning the resized `[r_h, r_w, 3]` `uint8` GPU pixel tensor for `<0.05ms` exact screen-unchanged detection."""
    rgb = im.convert("RGB")
    w_orig, h_orig = rgb.size
    r_h, r_w = smart_resize_32(h_orig, w_orig, factor=32, min_pixels=min_pixels, max_pixels=max_pixels)
    if (w_orig, h_orig) != (r_w, r_h):
        rgb = rgb.resize((r_w, r_h), resample=Image.BICUBIC)
    u8 = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8).to(device=device, non_blocking=True).view(r_h, r_w, 3)
    arr_chw = ((u8.to(torch.float32) / 255.0) * 2.0 - 1.0).to(torch.float16).to(torch.bfloat16).permute(2, 0, 1)
    patches_tchw = torch.stack((arr_chw, arr_chw), dim=0)
    grid_h = r_h // 16
    grid_w = r_w // 16
    pv = (
        patches_tchw.view(1, 2, 3, grid_h // 2, 2, 16, grid_w // 2, 2, 16)
        .permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        .reshape(grid_h * grid_w, 1536)
        .contiguous()
    )
    g_thw = (1, grid_h, grid_w)
    res = vit(pv, grid_thw=torch.tensor([g_thw], dtype=torch.long, device=device))
    emb = res.pooler_output if hasattr(res, "pooler_output") else (res[0] if isinstance(res, tuple) else res)
    return emb.to(dtype=torch.bfloat16), g_thw, u8


class LiveStreamingSkydive4THarnessTP2(FourTowerDuplexGUIHarnessTP2):
    """Streaming Skydive-4T inference with tensor parallelism and MTP."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._r_prompt_cache: Dict[str, Tuple[int, List[Acoustic15BLayerState]]] = {}
        if self.tp_rank == 0:
            for lg in ("zh", "en"):
                self._r_prompt_cache[lg] = self._build_15b_prompt_kv(lg)
            print("[LiveServer-TP2] Pre-cached 15B acoustic trunk system audio prompt KV for zh/en.", flush=True)
        # Lockstep across Rank 0 & Rank 1: pre-cache maximum 27B BF16 weights into free HBM!
        self.engine.populate_bf16_prefill_cache(reserve_free_gb=2.4)

    @torch.no_grad()
    def _build_15b_prompt_kv(self, lang: str) -> Tuple[int, List[Acoustic15BLayerState]]:
        assert self.tp_rank == 0 and self.backbone_15b is not None and self.tok_15b is not None
        dev15 = getattr(self, "hear_15b_device", self.device)
        b15 = self.backbone_15b
        rb_txt = build_15b_r_before_text("generic", lang, generic_prompt=True)
        rb_ids = self.tok_15b.encode(rb_txt, add_special_tokens=False)
        with torch.cuda.device(dev15):
            ep = b15.embed_ids(torch.tensor([rb_ids], dtype=torch.long)).to(dev15, dtype=torch.bfloat16)
            pos_p = torch.arange(len(rb_ids), device=dev15, dtype=torch.long)
            states = [Acoustic15BLayerState() for _ in range(b15.cfg.num_layers)]
            hR = ep
            for li_r in range(b15.cfg.num_layers):
                hR = b15.layers[li_r].forward_stateful(hR, pos_p, states[li_r])
            torch.cuda.synchronize(dev15)
        return len(rb_ids), states

    @torch.no_grad()
    def _advance_15b_r_frames(
        self,
        feat_slice: torch.Tensor,  # [F_seg, 2048] bf16
        start_frame_idx: int,
        prompt_len: int,
        r_states: List[Acoustic15BLayerState],
        raw_taps: List[List[torch.Tensor]],   # [n_stations][4] lists of [F_seg, D]
        raw_stems: List[List[torch.Tensor]],  # [n_stems] list of [F_seg, 2048]
    ) -> None:
        """Advance stateful `15B acoustic trunk` across `feat_slice` (`F_seg` new AuT frames) using fixed 32-frame causal bucketing
        so `torch._grouped_mm` never triggers Triton JIT recompilation on variable speech tail lengths!"""
        F_total_seg = int(feat_slice.shape[0])
        if F_total_seg <= 0:
            return
        if F_total_seg > 32:
            for s_off in range(0, F_total_seg, 32):
                sub = feat_slice[s_off : s_off + 32]
                self._advance_15b_r_frames(sub, start_frame_idx + s_off, prompt_len, r_states, raw_taps, raw_stems)
            return

        F_seg = F_total_seg
        B_PAD = 4 if F_seg <= 4 else (6 if F_seg <= 6 else (10 if F_seg <= 10 else (18 if F_seg <= 18 else 32)))
        assert self.backbone_15b is not None
        dev15 = getattr(self, "hear_15b_device", self.device)
        b15 = self.backbone_15b
        dtype = torch.bfloat16
        loc_taps: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        loc_stems: List[Tuple[int, torch.Tensor]] = []

        with torch.cuda.device(dev15):
            f_dev = feat_slice.to(device=dev15, dtype=dtype)
            if F_seg < B_PAD:
                f_pad = torch.cat([f_dev, f_dev[-1:].expand(B_PAD - F_seg, -1)], dim=0)
            else:
                f_pad = f_dev
            pos_r = torch.arange(
                prompt_len + start_frame_idx, prompt_len + start_frame_idx + B_PAD, device=dev15, dtype=torch.long
            )
            cosR, sinR = compute_full_rope(pos_r, b15.cfg.head_dim, b15.cfg.rope_theta)

            hR = f_pad.unsqueeze(0)
            stem_slot = 0
            for li_r in range(b15.cfg.num_layers):
                ly_R = b15.layers[li_r]
                st_r = r_states[li_r]
                pos_off = 0 if st_r.k is None else int(st_r.k.shape[1])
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
                    k_all = k if st_r.k is None else torch.cat([st_r.k, k], dim=1)
                    v_all = v if st_r.v is None else torch.cat([st_r.v, v], dim=1)
                    a_R = sdpa_causal_offset_15b(q, k_all, v_all, pos_offset=pos_off).reshape(
                        B, T, cfg.num_attention_heads * cfg.head_dim
                    )
                    st_r.k = k_all[:, : pos_off + F_seg].contiguous()
                    st_r.v = v_all[:, : pos_off + F_seg].contiguous()
                    hR = hR + F.linear(a_R, ly_R.o_w)
                    n2_R = qwen_rms_norm(hR, ly_R.post_norm, cfg.rms_norm_eps)
                    moe_out_R = ly_R.moe(n2_R, prefetched=pf)
                    hR = hR + moe_out_R
                    loc_taps.append(
                        (
                            st_idx,
                            n_R[0, :F_seg].contiguous(),
                            a_R[0, :F_seg].contiguous(),
                            n2_R[0, :F_seg].contiguous(),
                            moe_out_R[0, :F_seg].contiguous(),
                        )
                    )
                else:
                    hR = ly_R.forward_stateful(hR, pos_r, st_r)
                    if st_r.k is not None:
                        st_r.k = st_r.k[:, : pos_off + F_seg].contiguous()
                    if st_r.v is not None:
                        st_r.v = st_r.v[:, : pos_off + F_seg].contiguous()
                    if li_r in self.r_stem_set:
                        t_f = hR[0, :F_seg].float()
                        t_n = (t_f * torch.rsqrt(t_f.square().mean(dim=-1, keepdim=True) + 1e-6)).to(dtype)
                        loc_stems.append((stem_slot, t_n.contiguous()))
                        stem_slot += 1
            if dev15 != self.device:
                torch.cuda.synchronize(dev15)

        for st_idx, t0, t1, t2, t3 in loc_taps:
            raw_taps[st_idx][0].append(t0.to(self.device))
            raw_taps[st_idx][1].append(t1.to(self.device))
            raw_taps[st_idx][2].append(t2.to(self.device))
            raw_taps[st_idx][3].append(t3.to(self.device))
        for stem_slot, ts in loc_stems:
            raw_stems[stem_slot].append(ts.to(self.device))

    @torch.no_grad()
    def _extract_cam_incremental(
        self,
        wav16_slice: np.ndarray,
        C_i: int,
        cam_pre: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Incremental bit-exact `CAM++` extraction using its exact 4-chunk (`0.96s` = `15,360` sample) causal lookback."""
        prev_cam_c = int(cam_pre.shape[0]) if (cam_pre is not None and cam_pre.numel() > 0) else 0
        if prev_cam_c >= C_i and cam_pre is not None:
            return cam_pre[:C_i]
        if prev_cam_c >= 4 and cam_pre is not None:
            ctx_start_c = prev_cam_c - 4
            w_tail = wav16_slice[ctx_start_c * 3840 :]
            rem_with_ctx = C_i - ctx_start_c
            cam_tail = self.cam_ext.extract_chunk_240ms_512x2([w_tail], [rem_with_ctx]).to(self.device)[4:]
            return torch.cat([cam_pre, cam_tail], dim=0)
        return self.cam_ext.extract_chunk_240ms_512x2([wav16_slice], [C_i]).to(self.device)

    @torch.no_grad()
    def _run_adapter_from_taps(
        self,
        wav16_slice: np.ndarray,
        F_total: int,
        raw_taps: List[List[torch.Tensor]],
        raw_stems: List[List[torch.Tensor]],
        *,
        cam_pre: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        br = self.bridges
        dtype = torch.bfloat16
        C_i = max(1, (F_total + 2) // 3)
        r_spans = [(0, F_total)]

        r_station_chunks = []
        for st_idx in range(self.n_stations):
            r_station_chunks.append(
                (
                    _pack_3frame_chunks(torch.cat(raw_taps[st_idx][0], dim=0), r_spans),
                    _pack_3frame_chunks(torch.cat(raw_taps[st_idx][1], dim=0), r_spans),
                    _pack_3frame_chunks(torch.cat(raw_taps[st_idx][2], dim=0), r_spans),
                    _pack_3frame_chunks(torch.cat(raw_taps[st_idx][3], dim=0), r_spans),
                )
            )
        stem_chunks = [_pack_3frame_chunks(torch.cat(s_list, dim=0), r_spans) for s_list in raw_stems if s_list]

        cam_chunks = self._extract_cam_incremental(wav16_slice, C_i, cam_pre)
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
            o_A, a_A = ly_A.forward_mixer(n_A, cosS, sinS, cuA, C_i, dq=dq_A, dk=dk_A, dv=dv_A, cu_seqlens_cpu=cuA_cpu)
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
            "cam_chunks": cam_chunks,
            "gate_end_prob": round(gate_end_prob, 4),
        }

    def _new_hear_stream_state(self, stream_id: str, lang: str) -> Dict[str, Any]:
        lg_key = "zh" if str(lang).lower().startswith("zh") else "en"
        p_len, p_states = self._r_prompt_cache[lg_key]
        return {
            "stream_id": stream_id,
            "lang": lg_key,
            "pcm_buf": bytearray(),
            "aut_stream": IncrementalAuTStream(self.frontend_15b),
            "prompt_len": p_len,
            "r_states": [st.clone() for st in p_states],
            "raw_taps": [[[], [], [], []] for _ in range(self.n_stations)],
            "raw_stems": [[] for _ in range(len(self.r_stem_set))],
            "cam_pre": None,
            "processed_frames": 0,
            "committed_chunks": 0,
            "slot_live_initialized": False,
            "is_turn0": False,
            "base_step_count": -1,
            "frame_id": "",
        }

    @torch.no_grad()
    def _rpc_prefill_fast_chunked(
        self,
        slot_id: int,
        chunk_ids: Sequence[int],
        *,
        a_station_feats: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
        a_src_1d: Optional[torch.Tensor] = None,
    ) -> None:
        """Slice medium audio `<N>` spans (`T <= 64`) into `<= 5`-token batches so `_fast_m5_prefill_chunk` executes
        all 48 GDN layers in SM90 hardware registers (`~8ms / 5 toks` instead of `~145ms` Python loop)!"""
        T = len(chunk_ids)
        if T == 0:
            return
        if T <= 5 or T > 64:
            self._rpc_prefill(slot_id, chunk_ids, a_station_feats=a_station_feats, a_src_1d=a_src_1d)
            return
        for off in range(0, T, 5):
            sub_ids = chunk_ids[off : off + 5]
            sub_src = a_src_1d[off : off + 5] if a_src_1d is not None else None
            self._rpc_prefill(slot_id, sub_ids, a_station_feats=a_station_feats, a_src_1d=sub_src)

    @staticmethod
    def _normalize_thinking_config(
        mode: Optional[str],
        effort: Optional[str],
        budget: Optional[int],
        cur_mode: str = "non-thinking",
        cur_effort: str = "low",
        cur_budget: int = 100,
    ) -> Tuple[str, str, int]:
        eff_m = cur_mode
        eff_e = cur_effort
        eff_b = cur_budget
        if mode is not None:
            m_low = str(mode).strip().lower()
            if m_low in ("non-thinking", "none", "off", "false", "0"):
                eff_m = "non-thinking"
            elif m_low in ("low", "medium", "xhigh"):
                eff_m = "thinking"
                eff_e = m_low
            elif m_low in ("thinking", "on", "true", "1"):
                eff_m = "thinking"
        if effort is not None:
            e_low = str(effort).strip().lower()
            if e_low == "non-thinking":
                eff_m = "non-thinking"
            elif e_low in ("low", "medium", "xhigh"):
                eff_e = e_low
        if budget is not None:
            eff_b = max(16, min(2048, int(budget)))
        return eff_m, eff_e, eff_b

    def create_session(
        self,
        *,
        session_id: Optional[str] = None,
        screen_w: int = 1920,
        screen_h: int = 1080,
        image_max: int = 24,
        fold_size: int = 16,
        temperature: float = 0.0,
        thinking_mode: str = "non-thinking",
        thinking_effort: str = "low",
        thinking_budget: int = 100,
        enable_reply_tool: bool = False,
        disable_wait_tool: bool = False,
        compress_threshold_ratio: float = 0.80,
        keep_recent_tool_rounds: int = 20,
    ) -> DuplexGUISessionTP2:
        norm_m, norm_e, norm_b = self._normalize_thinking_config(thinking_mode, thinking_effort, thinking_budget)
        sess = super().create_session(
            session_id=session_id,
            screen_w=screen_w,
            screen_h=screen_h,
            image_max=image_max,
            fold_size=fold_size,
            temperature=temperature,
            thinking_mode=norm_m,
            thinking_effort=norm_e,
            thinking_budget=norm_b,
            enable_reply_tool=bool(enable_reply_tool),
            disable_wait_tool=bool(disable_wait_tool),
            compress_threshold_ratio=compress_threshold_ratio,
            keep_recent_tool_rounds=keep_recent_tool_rounds,
        )
        setattr(sess, "_pending_commit_seq", None)
        setattr(sess, "_pre_turn0_frame_id", "")
        setattr(sess, "_pre_mid_bundle", None)
        setattr(sess, "_last_mid_bundle_backup", None)
        setattr(sess, "_prefolded_slot", None)
        setattr(sess, "_hear_stream", None)
        setattr(sess, "_hear_streams", {})
        setattr(sess, "_turn0_audio", None)
        setattr(sess, "_turn0_vis", None)
        setattr(sess, "_pre_turn0_u8", None)
        setattr(sess, "_last_screen_u8", None)
        setattr(sess, "_last_cu_action_desc", "")
        setattr(sess, "_turn0_img_folded", False)
        setattr(sess, "_has_unfinished_gui_task", False)
        setattr(sess, "_last_tool_was_reply", False)
        setattr(sess, "_last_reply_continue", False)
        return sess

    @staticmethod
    def _format_concise_cu_call(act_t: str, args: Dict[str, Any]) -> str:
        parts: List[str] = [act_t]
        if "coordinate" in args and args["coordinate"] is not None:
            parts.append(f"coordinate={args['coordinate']}")
        if "start_coordinate" in args and args["start_coordinate"] is not None:
            parts.append(f"start_coordinate={args['start_coordinate']}")
        if "keys" in args and args["keys"] is not None:
            parts.append(f"keys={json.dumps(args['keys'], ensure_ascii=False)}")
        if "text" in args and args["text"] is not None:
            short_t = str(args["text"])
            if len(short_t) > 32:
                short_t = short_t[:29] + "..."
            parts.append(f"text={json.dumps(short_t, ensure_ascii=False)}")
        if "pixels" in args and args["pixels"] is not None:
            parts.append(f"pixels={args['pixels']}")
        return f"computer_use({', '.join(parts)})"

    @torch.no_grad()
    def _build_unchanged_screen_suffix(
        self, d_sess: DuplexGUISessionTP2, curr_u8: Optional[torch.Tensor]
    ) -> Tuple[List[int], str]:
        """If the previous step executed a non-reply `computer_use` GUI action and screen pixels did not change at all,
        return a concise English `<tool_response>` suffix notifying the model."""
        last_cu = str(getattr(d_sess, "_last_cu_action_desc", "") or "")
        prev_u8: Optional[torch.Tensor] = getattr(d_sess, "_last_screen_u8", None)
        if not last_cu or prev_u8 is None or curr_u8 is None or prev_u8.shape != curr_u8.shape:
            return [], ""
        # Exact GPU pixel diff across 1280x720 (<0.05ms): <= 12 pixels with |delta| > 16 absorbs JPEG 4:2:0 subsampling
        # while catching even a single typed character (>= 35+ changed pixels) as a real change!
        max_ch_diff = (prev_u8.to(torch.int16) - curr_u8.to(torch.int16)).abs().amax(dim=-1)
        changed_px = int((max_ch_diff > 16).sum().item())
        if changed_px > 12:
            return [], ""
        msg = f"\nNote: The screen did not change after {last_cu}."
        return self.tok_27b.encode(msg, add_special_tokens=False), msg.strip()

    def _classify_reply_and_track_gui(self, d_sess: DuplexGUISessionTP2, parsed: Dict[str, Any]) -> Dict[str, Any]:
        """Track unfinished `computer_use` task state across turns & parse `reply` tool calls cleanly."""
        tname = str(parsed.get("tool_name") or "")
        args = parsed.get("arguments") or {}
        if tname == "reply":
            r_txt = str(args.get("text", "")).strip() or str(parsed.get("spoken_response") or "").strip()
            raw_cont = args.get("continue_previous_task", False)
            if isinstance(raw_cont, bool):
                cont_flag = raw_cont
            else:
                cont_flag = str(raw_cont).strip().lower() in ("true", "1", "yes")
            should_cont = bool(cont_flag or getattr(d_sess, "_has_unfinished_gui_task", False))
            setattr(d_sess, "_last_tool_was_reply", True)
            setattr(d_sess, "_last_reply_continue", should_cont)
            setattr(d_sess, "_last_cu_action_desc", "")  # Never emit screen-unchanged notice after `reply`!
            parsed["is_reply_tool"] = True
            parsed["reply_text"] = r_txt
            parsed["should_continue_gui"] = should_cont
            return {
                "is_reply_tool": True,
                "reply_text": r_txt,
                "should_continue_gui": should_cont,
            }

        act_t = str(parsed.get("action_type") or "").strip()
        if parsed.get("has_tool_call") and act_t:
            if act_t == "terminate":
                setattr(d_sess, "_has_unfinished_gui_task", False)
                setattr(d_sess, "_last_cu_action_desc", "")
            elif act_t in ("call_user", "screenshot"):
                setattr(d_sess, "_last_cu_action_desc", "")
            else:
                setattr(d_sess, "_has_unfinished_gui_task", True)
                setattr(d_sess, "_last_cu_action_desc", self._format_concise_cu_call(act_t, args))
        else:
            setattr(d_sess, "_last_cu_action_desc", "")
        setattr(d_sess, "_last_tool_was_reply", False)
        setattr(d_sess, "_last_reply_continue", False)
        return {
            "is_reply_tool": False,
            "reply_text": "",
            "should_continue_gui": False,
        }

    def _context_telemetry(self, d_sess: DuplexGUISessionTP2, *, rule_compressed_now: bool = False) -> Dict[str, Any]:
        pend: Optional[List[int]] = getattr(d_sess, "_pending_commit_seq", None)
        cur_ctx = int(self.engine.arena_meta[SLOT_LIVE].computed_len) + (len(pend) if pend else 0)
        max_ctx = int(self.engine.max_seq_len)
        _, sys_len = self._get_sys_slot_and_len(d_sess)
        eff_ctx = cur_ctx if d_sess.turn0_ready else int(sys_len)
        return {
            "context_tokens": eff_ctx,
            "max_context_tokens": max_ctx,
            "context_usage_ratio": round(eff_ctx / float(max(1, max_ctx)), 4),
            "active_images": int(d_sess.active_uncollapsed_tool_images) + (
                1 if (d_sess.turn0_ready and not getattr(d_sess, "_turn0_img_folded", False)) else 0
            ),
            "total_folded_images": int(d_sess.total_folded_images),
            "image_max": int(d_sess.image_max),
            "fold_size": int(d_sess.fold_size),
            "temperature": round(float(d_sess.temperature), 4),
            "thinking_mode": str(d_sess.thinking_mode),
            "thinking_effort": str(d_sess.thinking_effort),
            "thinking_budget": int(d_sess.thinking_budget),
            "enable_reply_tool": bool(d_sess.enable_reply_tool),
            "disable_wait_tool": bool(d_sess.disable_wait_tool),
            "system_prompt_tokens": int(sys_len),
            "user_turn_count": int(d_sess.user_turn_count),
            "has_unfinished_gui_task": bool(getattr(d_sess, "_has_unfinished_gui_task", False)),
            "compress_threshold_ratio": round(float(d_sess.compress_threshold_ratio), 4),
            "keep_recent_tool_rounds": int(d_sess.keep_recent_tool_rounds),
            "rule_compressed_this_step": bool(rule_compressed_now),
            "total_rule_compressions": int(d_sess.total_rule_compressions),
        }

    @torch.no_grad()
    def _rebuild_slots_on_sys_toggle(self, d_sess: DuplexGUISessionTP2) -> None:
        """Hot-swap `SLOT_SYS` <-> `SLOT_SYS_REPLY` even mid-session without losing any conversation turns!"""
        self._ensure_committed(d_sess)
        setattr(d_sess, "_prefolded_slot", None)
        setattr(d_sess, "_pre_mid_bundle", None)
        setattr(d_sess, "_last_mid_bundle_backup", None)
        setattr(d_sess, "_hear_stream", None)
        setattr(d_sess, "_hear_streams", {})
        if not d_sess.turn0_ready:
            d_sess.has_pre_screen = False
            setattr(d_sess, "_pre_turn0_frame_id", "")
            return
        t0_aud: Optional[Tuple[Any, int]] = getattr(d_sess, "_turn0_audio", None)
        if t0_aud is None:
            return
        af0, c0 = t0_aud
        sys_slot, _ = self._get_sys_slot_and_len(d_sess)
        self._rpc_clone_slot(sys_slot, SLOT_TURN0_ANCHOR)
        t0_vis: Optional[Tuple[torch.Tensor, Tuple[int, int, int]]] = getattr(d_sess, "_turn0_vis", None)
        if t0_vis is not None and not getattr(d_sess, "_turn0_img_folded", False):
            v0_emb, g0_thw = t0_vis
            n_v0 = (g0_thw[1] // 2) * (g0_thw[2] // 2)
            c0_ids = (
                self.im_start_user
                + [QWEN38_VISION_START_ID]
                + ([QWEN38_IMAGE_TOKEN_ID] * n_v0)
                + [QWEN38_VISION_END_ID]
                + self.u_prompt_head
            )
            self._rpc_prefill(SLOT_TURN0_ANCHOR, c0_ids, vis_embeds=v0_emb, grids=[g0_thw])
        else:
            t0_col = self.tok_27b.encode("This screenshot has been collapsed.\n", add_special_tokens=False)
            self._rpc_prefill(SLOT_TURN0_ANCHOR, self.im_start_user + t0_col + self.u_prompt_head)
        if c0 > 0:
            a_src0 = torch.arange(0, c0, device=self.device, dtype=torch.long)
            self._rpc_prefill_fast_chunked(SLOT_TURN0_ANCHOR, [SLOT_NEUTRAL] * c0, a_station_feats=af0, a_src_1d=a_src0)
        t0_tail = (
            self.u_prompt_tail
            if self.protocol == "v3"
            else (self.u_prompt_tail_reply_mode if d_sess.enable_reply_tool else self.u_prompt_tail)
        )
        self._rpc_prefill(SLOT_TURN0_ANCHOR, t0_tail + self.im_end_nl)

        self._rpc_clone_slot(SLOT_TURN0_ANCHOR, SLOT_LIVE)
        pending_ids: List[int] = []
        pending_vis_embs: List[torch.Tensor] = []
        pending_grids: List[Tuple[int, int, int]] = []

        def _flush_rb() -> None:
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
                _flush_rb()
                c_m = item.audio_n_chunks
                u_hdr, u_tail = self._get_mid_user_hdr_and_tail(d_sess)
                self._rpc_prefill(SLOT_LIVE, u_hdr)
                if c_m > 0:
                    a_src_m = torch.arange(0, c_m, device=self.device, dtype=torch.long)
                    self._rpc_prefill_fast_chunked(
                        SLOT_LIVE, [SLOT_NEUTRAL] * c_m, a_station_feats=item.audio_a_feats, a_src_1d=a_src_m
                    )
                self._rpc_prefill(SLOT_LIVE, u_tail)
        _flush_rb()
        torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def _rollback_unexecuted_gui_step(self, d_sess: DuplexGUISessionTP2, target_step: int) -> bool:
        """Roll back an in-flight pure-ReAct GUI step `target_step` that finished on GPU while the user was speaking
        and whose OS action was discarded locally on Mac (`discarding stale click!`), restoring `SLOT_LIVE` (KV + 48L GDN
        + MTP) and `history_items` cleanly to `target_step - 1` so `<tool_call> <-> <tool_response>` never desyncs!"""
        if (
            target_step <= 1
            or not d_sess.turn0_ready
            or d_sess.step_count != target_step
            or len(d_sess.history_items) < 2
            or d_sess.history_items[-1].kind != "asst"
        ):
            return False
        last_asst = d_sess.history_items[-1]
        if getattr(last_asst, "_had_voice_turn", False):
            return False  # Never roll back a user voice turn; only roll back discarded autonomous ReAct steps!

        setattr(d_sess, "_pending_commit_seq", None)
        setattr(d_sess, "_prefolded_slot", None)
        discarded_asst = d_sess.history_items.pop()
        setattr(d_sess, "_last_cu_action_desc", getattr(discarded_asst, "_prev_cu_action_desc", ""))
        setattr(d_sess, "_last_screen_u8", getattr(discarded_asst, "_prev_screen_u8", None))
        setattr(d_sess, "_has_unfinished_gui_task", bool(getattr(discarded_asst, "_prev_has_unfinished_gui", True)))
        setattr(d_sess, "_last_tool_was_reply", bool(getattr(discarded_asst, "_prev_last_tool_was_reply", False)))
        setattr(d_sess, "_last_reply_continue", bool(getattr(discarded_asst, "_prev_last_reply_continue", False)))

        # Pop the intermediate `tool_image` observation that triggered that discarded ReAct step (returning to `asst_{K-1}`)
        if d_sess.history_items and d_sess.history_items[-1].kind == "tool_image":
            discarded_img = d_sess.history_items.pop()
            if not discarded_img.image_collapsed:
                d_sess.active_uncollapsed_tool_images = max(0, d_sess.active_uncollapsed_tool_images - 1)

        d_sess.step_count = max(1, d_sess.step_count - 1)

        # Invalidate any `SLOT_LIVE` pre-commits in active audio streams while keeping AuT/15B acoustic trunk/CAM++ features 100% cached!
        hs_map: Dict[str, Dict[str, Any]] = getattr(d_sess, "_hear_streams", {})
        for hs_v in hs_map.values():
            hs_v["slot_live_initialized"] = False
            hs_v["committed_chunks"] = 0
        hs_single = getattr(d_sess, "_hear_stream", None)
        if isinstance(hs_single, dict):
            hs_single["slot_live_initialized"] = False
            hs_single["committed_chunks"] = 0

        # Fast-path (<0.08ms even at 20K+ multi-turn context!): append-only prefix KV `0..L_prev` is untouched unless
        # `target_step` folded/compressed prefix images, so restoring the 38.5 MB in-VRAM 48L GDN/Conv/MTP snapshot
        # rewinds all 64 layers across both GPUs with ZERO history prefill replay!
        if int(getattr(d_sess, "_live_snap_for_step", -1)) == target_step:
            setattr(d_sess, "_live_snap_for_step", -1)
            if self._rpc_restore_live_recurrent():
                torch.cuda.synchronize(self.device)
                return True

        # Fallback (only when `target_step` itself folded/compressed prefix KV): replay from `SLOT_TURN0_ANCHOR`
        self._rpc_clone_slot(SLOT_TURN0_ANCHOR, SLOT_LIVE)
        pending_ids: List[int] = []
        pending_vis_embs: List[torch.Tensor] = []
        pending_grids: List[Tuple[int, int, int]] = []

        def _flush_rb2() -> None:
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
                _flush_rb2()
                c_m = item.audio_n_chunks
                u_hdr, u_tail = self._get_mid_user_hdr_and_tail(d_sess)
                self._rpc_prefill(SLOT_LIVE, u_hdr)
                if c_m > 0:
                    a_src_m = torch.arange(0, c_m, device=self.device, dtype=torch.long)
                    self._rpc_prefill_fast_chunked(
                        SLOT_LIVE, [SLOT_NEUTRAL] * c_m, a_station_feats=item.audio_a_feats, a_src_1d=a_src_m
                    )
                self._rpc_prefill(SLOT_LIVE, u_tail)
        _flush_rb2()
        torch.cuda.synchronize(self.device)
        return True

    @torch.no_grad()
    def update_session_config(
        self,
        *,
        session_id: Optional[str] = None,
        temperature: Optional[float] = None,
        thinking_mode: Optional[str] = None,
        thinking_effort: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        enable_reply_tool: Optional[bool] = None,
        disable_wait_tool: Optional[bool] = None,
        image_max: Optional[int] = None,
        fold_size: Optional[int] = None,
        compress_threshold_ratio: Optional[float] = None,
        keep_recent_tool_rounds: Optional[int] = None,
    ) -> Dict[str, Any]:
        d_sess = self.active_session
        if d_sess is None or (session_id and d_sess.session_id != session_id):
            d_sess = self.create_session(
                session_id=session_id,
                enable_reply_tool=bool(enable_reply_tool or False),
                disable_wait_tool=bool(disable_wait_tool or False),
            )
        sys_changed = False
        if disable_wait_tool is not None:
            new_dw = bool(disable_wait_tool)
            if new_dw != d_sess.disable_wait_tool:
                d_sess.disable_wait_tool = new_dw
                sys_changed = True
        if enable_reply_tool is not None:
            new_rep = bool(enable_reply_tool)
            if new_rep != d_sess.enable_reply_tool:
                d_sess.enable_reply_tool = new_rep
                sys_changed = True
        if self._ensure_sys_slots_for_wait_mode(d_sess.disable_wait_tool):
            sys_changed = True
        if sys_changed:
            self._rebuild_slots_on_sys_toggle(d_sess)
        if temperature is not None:
            d_sess.temperature = max(0.0, min(2.0, float(temperature)))
        if thinking_mode is not None or thinking_effort is not None or thinking_budget is not None:
            nm, ne, nb = self._normalize_thinking_config(
                thinking_mode,
                thinking_effort,
                thinking_budget,
                cur_mode=d_sess.thinking_mode,
                cur_effort=d_sess.thinking_effort,
                cur_budget=d_sess.thinking_budget,
            )
            d_sess.thinking_mode = nm
            d_sess.thinking_effort = ne
            d_sess.thinking_budget = nb
        if image_max is not None:
            new_imax = max(4, min(64, int(image_max)))
            if new_imax != d_sess.image_max:
                d_sess.image_max = new_imax
                setattr(d_sess, "_prefolded_slot", None)
        if fold_size is not None:
            new_fsize = max(1, min(64, int(fold_size)))
            if new_fsize != d_sess.fold_size:
                d_sess.fold_size = new_fsize
                setattr(d_sess, "_prefolded_slot", None)
        if compress_threshold_ratio is not None:
            d_sess.compress_threshold_ratio = max(0.01, min(0.98, float(compress_threshold_ratio)))
        if keep_recent_tool_rounds is not None:
            d_sess.keep_recent_tool_rounds = max(1, min(100, int(keep_recent_tool_rounds)))
        out = {"session_id": d_sess.session_id, "status": "updated"}
        out.update(self._context_telemetry(d_sess))
        return out

    @torch.no_grad()
    def _maybe_rule_compress_over_threshold(self, d_sess: DuplexGUISessionTP2, *, reserve_tokens: int = 160) -> bool:
        """Rule-based context compression when `context > 80%` (`compress_threshold_ratio * max_seq_len`):
        1. Visual fold (`直接进行视觉fold`): collapse Turn-0 screenshot + all older tool screenshots (keeping only the latest active screenshot);
        2. Keep ONLY the most recent 20 tool-call rounds (`keep_recent_tool_rounds=20`) + ALL user inputs (`Turn-0` + all `mid_user_audio`) + `System Prompt`!"""
        if not d_sess.turn0_ready:
            return False
        cur_len = int(self.engine.arena_meta[SLOT_LIVE].computed_len)
        thresh_tokens = int(float(d_sess.compress_threshold_ratio) * float(self.engine.max_seq_len))
        if (cur_len + reserve_tokens) <= thresh_tokens:
            return False

        setattr(d_sess, "_prefolded_slot", None)
        # 1) Fold Turn-0 initial screenshot in `SLOT_TURN0_ANCHOR` while 100% preserving System Prompt + Turn-0 User Voice Input!
        t0_aud: Optional[Tuple[Any, int]] = getattr(d_sess, "_turn0_audio", None)
        if t0_aud is not None and not getattr(d_sess, "_turn0_img_folded", False):
            af0, c0 = t0_aud
            sys_slot, _ = self._get_sys_slot_and_len(d_sess)
            self._rpc_clone_slot(sys_slot, SLOT_TURN0_ANCHOR)
            t0_collapsed_img = self.tok_27b.encode("This screenshot has been collapsed.\n", add_special_tokens=False)
            self._rpc_prefill(SLOT_TURN0_ANCHOR, self.im_start_user + t0_collapsed_img + self.u_prompt_head)
            if c0 > 0:
                a_src0 = torch.arange(0, c0, device=self.device, dtype=torch.long)
                self._rpc_prefill_fast_chunked(
                    SLOT_TURN0_ANCHOR, [SLOT_NEUTRAL] * c0, a_station_feats=af0, a_src_1d=a_src0
                )
            self._rpc_prefill(SLOT_TURN0_ANCHOR, self.u_prompt_tail + self.im_end_nl)
            setattr(d_sess, "_turn0_img_folded", True)
            d_sess.total_folded_images += 1

        # 2) Group `history_items` into chronological entries:
        #    - `("user", [mid_user_audio])` -> ALWAYS kept (100% of user inputs!)
        #    - `("tool_round", [asst_item, optional_tool_resp])` -> keep ONLY the last `keep_recent_tool_rounds` (default 20)!
        #    - `("trailing_obs", [tool_image_or_text])` -> current step's live observation before `asst` decode -> ALWAYS kept!
        entries: List[Tuple[str, List[HistoryStepItem]]] = []
        items = d_sess.history_items
        idx = 0
        n_items = len(items)
        while idx < n_items:
            it = items[idx]
            if it.kind == "mid_user_audio":
                entries.append(("user", [it]))
                idx += 1
            elif it.kind == "asst":
                grp = [it]
                if (idx + 1) < n_items and items[idx + 1].kind in ("tool_image", "tool_text"):
                    grp.append(items[idx + 1])
                    idx += 2
                else:
                    idx += 1
                entries.append(("tool_round", grp))
            else:
                entries.append(("trailing_obs", [it]))
                idx += 1

        round_indices = [ei for ei, (ek, _) in enumerate(entries) if ek == "tool_round"]
        keep_k = int(d_sess.keep_recent_tool_rounds)
        drop_round_set = set(round_indices[:-keep_k]) if len(round_indices) > keep_k else set()

        new_history: List[HistoryStepItem] = []
        for ei, (_, grp) in enumerate(entries):
            if ei in drop_round_set:
                for dropped_it in grp:
                    if dropped_it.kind == "tool_image":
                        setattr(dropped_it, "_cached_vis_emb", None)
                        dropped_it.image_patches = None
                continue
            new_history.extend(grp)

        # 3) Direct visual fold on all retained `tool_image` items except the single latest active observation!
        uncollapsed_retained = [it for it in new_history if it.kind == "tool_image" and not it.image_collapsed]
        if len(uncollapsed_retained) > 1:
            for fit in uncollapsed_retained[:-1]:
                fit.image_collapsed = True
                fit.image_patches = None
                setattr(fit, "_cached_vis_emb", None)
                d_sess.total_folded_images += 1

        d_sess.history_items = new_history
        d_sess.active_uncollapsed_tool_images = sum(
            1 for it in d_sess.history_items if it.kind == "tool_image" and not it.image_collapsed
        )

        # 4) Rebuild `SLOT_LIVE` cleanly from `SLOT_TURN0_ANCHOR` (`System Prompt` + `Turn-0 User Input`) + retained entries!
        self._rpc_clone_slot(SLOT_TURN0_ANCHOR, SLOT_LIVE)
        pending_ids: List[int] = []
        pending_vis_embs: List[torch.Tensor] = []
        pending_grids: List[Tuple[int, int, int]] = []

        def _flush_c() -> None:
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
                _flush_c()
                c_m = item.audio_n_chunks
                u_hdr, u_tail = self._get_mid_user_hdr_and_tail(d_sess)
                self._rpc_prefill(SLOT_LIVE, u_hdr)
                if c_m > 0:
                    a_src_m = torch.arange(0, c_m, device=self.device, dtype=torch.long)
                    self._rpc_prefill_fast_chunked(
                        SLOT_LIVE, [SLOT_NEUTRAL] * c_m, a_station_feats=item.audio_a_feats, a_src_1d=a_src_m
                    )
                self._rpc_prefill(SLOT_LIVE, u_tail)

        _flush_c()
        d_sess.total_rule_compressions += 1
        return True

    def _ensure_committed(self, d_sess: DuplexGUISessionTP2) -> None:
        pend: Optional[List[int]] = getattr(d_sess, "_pending_commit_seq", None)
        if pend:
            setattr(d_sess, "_pending_commit_seq", None)
            self._rpc_prefill(SLOT_LIVE, pend)
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def _prepare_background_prefold_if_needed(self, d_sess: DuplexGUISessionTP2) -> None:
        """When the NEXT ReAct screenshot will trigger 10-image folding (`1 + active + 1 > image_max`),
        pre-compute the folded prefix into `SLOT_PRE_SCREEN` asynchronously right after sending the HTTP response!"""
        if not d_sess.turn0_ready:
            return
        if (1 + d_sess.active_uncollapsed_tool_images + 1) <= d_sess.image_max:
            return
        uncollapsed_now = [
            it for it in d_sess.history_items if it.kind == "tool_image" and not it.image_collapsed
        ]
        # On the next step, 1 more uncollapsed tool_image will be appended (`total_uncollapsed = len(uncollapsed_now) + 1`),
        # and `_maybe_fold_distant_images` keeps `keep_recent = 2` (meaning `uncollapsed_now[-1]` + the new image),
        # folding up to `d_sess.fold_size` items from `uncollapsed_now[:-1]`.
        if len(uncollapsed_now) < 2:
            return
        cands = uncollapsed_now[:-1]
        to_fold = cands[: d_sess.fold_size]
        if not to_fold:
            return
        fold_id_set = {id(it) for it in to_fold}

        self._rpc_clone_slot(SLOT_TURN0_ANCHOR, SLOT_PRE_SCREEN)
        pending_ids: List[int] = []
        pending_vis_embs: List[torch.Tensor] = []
        pending_grids: List[Tuple[int, int, int]] = []

        def _flush_pre() -> None:
            nonlocal pending_ids, pending_vis_embs, pending_grids
            if not pending_ids:
                return
            v_emb = torch.cat(pending_vis_embs, dim=0) if pending_vis_embs else None
            self._rpc_prefill(SLOT_PRE_SCREEN, pending_ids, vis_embeds=v_emb, grids=pending_grids)
            pending_ids = []
            pending_vis_embs = []
            pending_grids = []

        for item in d_sess.history_items:
            if item.kind == "asst" and item.asst_full_ids:
                pending_ids.extend(self.asst_empty_think_hdr + item.asst_full_ids)
            elif item.kind == "tool_image":
                if item.image_collapsed or (id(item) in fold_id_set):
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
                _flush_pre()
                c_m = item.audio_n_chunks
                u_hdr, u_tail = self._get_mid_user_hdr_and_tail(d_sess)
                m_ids = u_hdr + ([SLOT_NEUTRAL] * c_m) + u_tail
                a_src = torch.tensor(
                    [-1] * len(u_hdr) + list(range(c_m)) + [-1] * len(u_tail),
                    device=self.device,
                    dtype=torch.long,
                )
                self._rpc_prefill(SLOT_PRE_SCREEN, m_ids, a_station_feats=item.audio_a_feats, a_src_1d=a_src)

        _flush_pre()
        torch.cuda.synchronize(self.device)
        setattr(
            d_sess,
            "_prefolded_slot",
            {
                "base_step_count": d_sess.step_count,
                "to_fold": to_fold,
            },
        )

    @torch.no_grad()
    def flush_pending_session_commit(self, session_id: str) -> None:
        d_sess = self.active_session
        if d_sess is not None and d_sess.session_id == session_id:
            self._ensure_committed(d_sess)
            self._prepare_background_prefold_if_needed(d_sess)

    @torch.no_grad()
    def pre_encode_screen_while_listening(
        self,
        session_id: str,
        screenshot: Any,
    ) -> float:
        d_sess = self.active_session
        if d_sess is None or d_sess.session_id != session_id:
            d_sess = self.create_session(session_id=session_id)
        im = decode_pil_image(screenshot)
        d_sess.screen_w, d_sess.screen_h = im.size
        t0 = time.perf_counter()
        vis_emb, g_thw, u8_0 = pil_to_qwen38_vit_embeds_and_u8_720p_fast(self.vit, im, self.device)
        setattr(d_sess, "_turn0_vis", (vis_emb, g_thw))
        setattr(d_sess, "_pre_turn0_u8", u8_0)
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
    def pre_encode_screen_any_turn(
        self,
        *,
        session_id: str,
        screenshot: Any,
        frame_id: str = "",
    ) -> Dict[str, Any]:
        d_sess = self.active_session
        if d_sess is None or d_sess.session_id != session_id:
            d_sess = self.create_session(session_id=session_id)
        self._ensure_committed(d_sess)
        setattr(d_sess, "_prefolded_slot", None)

        t0 = time.perf_counter()
        if not d_sess.turn0_ready:
            ms = self.pre_encode_screen_while_listening(session_id, screenshot)
            setattr(d_sess, "_pre_turn0_frame_id", frame_id)
            return {"session_id": session_id, "turn_mode": "turn0", "frame_id": frame_id, "pre_encode_ms": round(ms, 1)}

        im = decode_pil_image(screenshot)
        d_sess.screen_w, d_sess.screen_h = im.size
        vis_emb, g_thw, u8_mid = pil_to_qwen38_vit_embeds_and_u8_720p_fast(self.vit, im, self.device)
        n_vis = (g_thw[1] // 2) * (g_thw[2] // 2)

        will_fold = (1 + d_sess.active_uncollapsed_tool_images + 1) > d_sess.image_max
        in_slot = False
        tr_pref_mid: List[int] = []
        if getattr(d_sess, "_last_tool_was_reply", False):
            tr_pref_mid = (
                list(self.tr_reply_continue_prefix)
                if getattr(d_sess, "_last_reply_continue", False)
                else list(self.tr_reply_done_prefix)
            )
        tr_suf_mid, tr_suf_txt_mid = self._build_unchanged_screen_suffix(d_sess, u8_mid)
        if not will_fold:
            self._rpc_clone_slot(SLOT_LIVE, SLOT_PRE_SCREEN)
            tr_blk = (
                self.tr_open
                + tr_pref_mid
                + [QWEN38_VISION_START_ID]
                + ([QWEN38_IMAGE_TOKEN_ID] * n_vis)
                + [QWEN38_VISION_END_ID]
                + tr_suf_mid
                + self.tr_close
            )
            self._rpc_prefill(SLOT_PRE_SCREEN, tr_blk, vis_embeds=vis_emb, grids=[g_thw])
            in_slot = True
        torch.cuda.synchronize(self.device)
        mid_bundle_obj = {
            "frame_id": frame_id,
            "base_step_count": d_sess.step_count,
            "p_np": None,
            "g_thw": g_thw,
            "vis_emb": vis_emb,
            "u8": u8_mid,
            "tr_prefix_ids": tr_pref_mid,
            "tr_suffix_ids": tr_suf_mid,
            "tr_suffix_text": tr_suf_txt_mid,
            "in_pre_screen_slot": in_slot,
        }
        setattr(d_sess, "_pre_mid_bundle", mid_bundle_obj)
        setattr(d_sess, "_last_mid_bundle_backup", mid_bundle_obj)
        ms = (time.perf_counter() - t0) * 1000.0
        return {"session_id": session_id, "turn_mode": "mid", "frame_id": frame_id, "pre_encode_ms": round(ms, 1)}

    def _get_or_create_hear_stream(self, d_sess: DuplexGUISessionTP2, stream_id: str, lang: str) -> Dict[str, Any]:
        hs_map: Dict[str, Dict[str, Any]] = getattr(d_sess, "_hear_streams", None)
        if hs_map is None:
            hs_map = {}
            setattr(d_sess, "_hear_streams", hs_map)
        hs = hs_map.get(stream_id)
        if hs is None:
            hs = self._new_hear_stream_state(stream_id, lang)
            hs_map[stream_id] = hs
            while len(hs_map) > 6:
                oldest_k = next(iter(hs_map))
                if oldest_k == stream_id:
                    break
                hs_map.pop(oldest_k, None)
        setattr(d_sess, "_hear_stream", hs)
        return hs

    def _peek_hear_stream(self, d_sess: DuplexGUISessionTP2, stream_id: str) -> Optional[Dict[str, Any]]:
        if not stream_id:
            return None
        hs_map: Optional[Dict[str, Dict[str, Any]]] = getattr(d_sess, "_hear_streams", None)
        if hs_map and stream_id in hs_map:
            return hs_map[stream_id]
        hs = getattr(d_sess, "_hear_stream", None)
        if hs is not None and hs.get("stream_id") == stream_id:
            return hs
        return None

    def _pop_hear_stream(self, d_sess: DuplexGUISessionTP2, stream_id: str) -> None:
        hs_map: Optional[Dict[str, Dict[str, Any]]] = getattr(d_sess, "_hear_streams", None)
        if hs_map and stream_id:
            hs_map.pop(stream_id, None)
        hs = getattr(d_sess, "_hear_stream", None)
        if hs is not None and (not stream_id or hs.get("stream_id") == stream_id):
            setattr(d_sess, "_hear_stream", None)

    @torch.no_grad()
    def pre_stream_audio_blocks(
        self,
        *,
        session_id: str,
        stream_id: str,
        pcm16_16k_b64: Optional[str] = None,
        pcm16_delta_b64: Optional[str] = None,
        offset_bytes: int = 0,
        lang: str = "zh",
    ) -> Dict[str, Any]:
        """Buffer incremental PCM16 deltas AND pre-commit completed `0.72s` (`3` `<N>` = `9` 12.5Hz frame) blocks
        through incremental `AuT -> 15B acoustic trunk -> CAM++ -> Causal Audio Adapter -> TP=2 SLOT_LIVE`, leaving only `1~3` `<N>` (`< 0.85s`)
        at EOT with ZERO full-utterance re-computation of `AuT` or `CAM++`!"""
        d_sess = self.active_session
        if d_sess is None or d_sess.session_id != session_id:
            return {"session_id": session_id, "committed_chunks": 0, "acked_bytes": 0, "status": "no_session"}
        self._ensure_committed(d_sess)

        hs = self._get_or_create_hear_stream(d_sess, stream_id, lang)

        if pcm16_delta_b64 is not None:
            raw_delta = base64.b64decode(pcm16_delta_b64)
            if offset_bytes == 0:
                hs["pcm_buf"] = bytearray(raw_delta)
                hs["aut_stream"] = IncrementalAuTStream(self.frontend_15b)
            elif len(hs["pcm_buf"]) == offset_bytes:
                hs["pcm_buf"].extend(raw_delta)
        elif pcm16_16k_b64 is not None:
            raw_full = base64.b64decode(pcm16_16k_b64)
            if len(raw_full) > len(hs["pcm_buf"]):
                hs["pcm_buf"] = bytearray(raw_full)

        acked_bytes = len(hs["pcm_buf"])
        n_samples = acked_bytes // 2
        # First 2 `<N>` chunks (6 12.5Hz frames, closed B=2 13Hz block 0..5 -> 48 mel frames) require >= 7,720 samples (0.4825s)
        if n_samples < 7720:
            return {"session_id": session_id, "committed_chunks": hs["committed_chunks"], "acked_bytes": acked_bytes, "status": "buffered"}

        t0 = time.perf_counter()
        w_cur = np.frombuffer(bytes(hs["pcm_buf"]), dtype="<i2").astype(np.float32) / 32768.0
        aut_st: IncrementalAuTStream = hs["aut_stream"]
        feat_aut_pre = aut_st.step_streaming_safe(w_cur)

        # Commit all newly closed `<N>` chunks (`>= 2` `<N>` = `0.48s`..`0.72s`) so EOT always has only 1~2 `<N>` left!
        target_c = int(feat_aut_pre.shape[0]) // 3
        prev_c_check = int(hs["processed_frames"]) // 3
        if target_c - prev_c_check < 2:
            return {"session_id": session_id, "committed_chunks": hs["committed_chunks"], "acked_bytes": acked_bytes, "status": "buffered"}
        safe_frames = target_c * 3
        prev_f = int(hs["processed_frames"])

        self._advance_15b_r_frames(
            feat_aut_pre[prev_f:safe_frames],
            prev_f,
            int(hs["prompt_len"]),
            hs["r_states"],
            hs["raw_taps"],
            hs["raw_stems"],
        )
        hs["processed_frames"] = safe_frames

        prev_c = int(hs["committed_chunks"])
        if target_c > prev_c:
            can_commit_27b = False
            if not d_sess.turn0_ready and d_sess.has_pre_screen:
                if not hs["slot_live_initialized"]:
                    self._rpc_clone_slot(SLOT_PRE_SCREEN, SLOT_LIVE)
                    hs["slot_live_initialized"] = True
                    hs["is_turn0"] = True
                    hs["frame_id"] = getattr(d_sess, "_pre_turn0_frame_id", "")
                can_commit_27b = hs["is_turn0"]
            elif d_sess.turn0_ready:
                mid_b = getattr(d_sess, "_pre_mid_bundle", None)
                if mid_b and mid_b.get("in_pre_screen_slot") and mid_b.get("base_step_count") == d_sess.step_count:
                    if not hs["slot_live_initialized"]:
                        self._rpc_clone_slot(SLOT_PRE_SCREEN, SLOT_LIVE)
                        hs["slot_live_initialized"] = True
                        hs["is_turn0"] = False
                        hs["base_step_count"] = d_sess.step_count
                        hs["frame_id"] = str(mid_b.get("frame_id", ""))
                    can_commit_27b = (not hs["is_turn0"]) and (hs["base_step_count"] == d_sess.step_count)

            if can_commit_27b:
                side_out = self._run_adapter_from_taps(
                    w_cur, safe_frames, hs["raw_taps"], hs["raw_stems"], cam_pre=hs.get("cam_pre")
                )
                hs["cam_pre"] = side_out["cam_chunks"]
                a_feats = side_out["a_station_feats"]
                new_c = target_c - prev_c
                if (not hs["is_turn0"]) and prev_c == 0:
                    u_hdr, _ = self._get_mid_user_hdr_and_tail(d_sess)
                    self._rpc_prefill(SLOT_LIVE, u_hdr)
                ids_inc = [SLOT_NEUTRAL] * new_c
                src_inc = torch.arange(prev_c, target_c, device=self.device, dtype=torch.long)
                self._rpc_prefill_fast_chunked(SLOT_LIVE, ids_inc, a_station_feats=a_feats, a_src_1d=src_inc)
                hs["committed_chunks"] = target_c
            else:
                hs["cam_pre"] = self._extract_cam_incremental(w_cur, target_c, hs.get("cam_pre"))

        torch.cuda.synchronize(self.device)
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "session_id": session_id,
            "committed_chunks": hs["committed_chunks"],
            "processed_frames": hs["processed_frames"],
            "acked_bytes": acked_bytes,
            "pre_stream_ms": round(ms, 1),
            "status": "committed",
        }

    def _finalize_voice_waveform_and_hear(
        self,
        d_sess: DuplexGUISessionTP2,
        *,
        stream_id: str,
        pcm16_16k_b64: Optional[str],
        pcm16_delta_b64: Optional[str],
        pcm16_offset_bytes: int,
        audio_wav: Optional[Any],
        lang: str,
    ) -> Tuple[np.ndarray, Dict[str, Any], Optional[Dict[str, Any]]]:
        hs: Optional[Dict[str, Any]] = self._peek_hear_stream(d_sess, stream_id)
        use_hs = bool(stream_id and hs is not None and hs.get("stream_id") == stream_id)

        if pcm16_delta_b64 is not None and (
            (use_hs and hs is not None and len(hs["pcm_buf"]) == pcm16_offset_bytes)
            or (pcm16_offset_bytes == 0 and pcm16_16k_b64 is None)
        ):
            raw_delta = base64.b64decode(pcm16_delta_b64)
            if use_hs and hs is not None and len(hs["pcm_buf"]) == pcm16_offset_bytes:
                hs["pcm_buf"].extend(raw_delta)
                raw_pcm = bytes(hs["pcm_buf"])
            else:
                raw_pcm = raw_delta
                use_hs = False
            w16 = np.frombuffer(raw_pcm, dtype="<i2").astype(np.float32) / 32768.0
        elif pcm16_16k_b64 is not None:
            raw_pcm = base64.b64decode(pcm16_16k_b64)
            w16 = np.frombuffer(raw_pcm, dtype="<i2").astype(np.float32) / 32768.0
            if not (use_hs and hs is not None and len(raw_pcm) >= len(hs["pcm_buf"])):
                use_hs = False
        elif pcm16_delta_b64 is not None:
            # Graceful fallback if an overlapping barge-in reset `hs` while only delta bytes were sent (never 500!)
            raw_pcm = base64.b64decode(pcm16_delta_b64)
            w16 = np.frombuffer(raw_pcm, dtype="<i2").astype(np.float32) / 32768.0
            use_hs = False
        else:
            assert audio_wav is not None
            w16 = load_wav_16k_mono(audio_wav)
            use_hs = False

        if w16.size < 4800:
            w16 = np.pad(w16, (0, 4800 - w16.size), mode="constant")

        if not use_hs:
            hs = self._new_hear_stream_state(stream_id or "_oneshot", lang)

        assert hs is not None
        prev_f = int(hs["processed_frames"])
        n_real_mel = int(w16.size) // 160
        expected_f = max(1, n_real_mel // 8)
        if expected_f < prev_f:
            hs = self._new_hear_stream_state(stream_id or "_reset", lang)
            prev_f = 0

        # Run AuT ONLY on the remaining < 0.85s tail (cached prefix Mel + Conv + 24L AuT KV + final_12p5_feats reused!)
        aut_st: IncrementalAuTStream = hs["aut_stream"]
        feat_aut = aut_st.finalize_eot(w16)
        if int(feat_aut.shape[0]) < 1:
            feat_aut = torch.zeros((1, 2048), dtype=torch.bfloat16, device=self.device)
        F_i = int(feat_aut.shape[0])

        if F_i > prev_f:
            # Overlap CAM++ (`cuda:0`, ~190 ms) in parallel with 15B acoustic trunk (`cuda:1`, ~195 ms) — 100% bit-exact, ~185 ms Voice TTFT savings!
            C_i_fin = max(1, (F_i + 2) // 3)
            cam_pre_in = hs.get("cam_pre")
            cam_fut = None
            if getattr(self, "hear_15b_device", self.device) != self.device:
                if not hasattr(self, "_cam_overlap_pool"):
                    from concurrent.futures import ThreadPoolExecutor
                    self._cam_overlap_pool = ThreadPoolExecutor(max_workers=1)
                def _run_cam_bg():
                    with torch.no_grad(), torch.cuda.device(self.device):
                        return self._extract_cam_incremental(w16, C_i_fin, cam_pre_in)
                cam_fut = self._cam_overlap_pool.submit(_run_cam_bg)

            self._advance_15b_r_frames(
                feat_aut[prev_f:F_i],
                prev_f,
                int(hs["prompt_len"]),
                hs["r_states"],
                hs["raw_taps"],
                hs["raw_stems"],
            )
            hs["processed_frames"] = F_i
            if cam_fut is not None:
                hs["cam_pre"] = cam_fut.result()

        hear_out = self._run_adapter_from_taps(w16, F_i, hs["raw_taps"], hs["raw_stems"], cam_pre=hs.get("cam_pre"))
        return w16, hear_out, (hs if use_hs else None)

    @torch.no_grad()
    def _prefill_and_decode_assistant_turn(
        self,
        d_sess: DuplexGUISessionTP2,
        *,
        max_new_tokens: int,
        eff_temp: float,
        t_pf0: float,
    ) -> Tuple[List[int], bool, Dict[str, Any], float, float, str, int]:
        """Execute assistant header prefill + speculative decode:
        - Default `non-thinking`: `<think>\\n\\n</think>\\n\\n` -> 0 thinking tokens, 0.000ms extra latency!
        - `thinking` (`low` / `medium` / `xhigh` + `thinking_budget`, default 100 tokens): Two-phase budgeted
          speculative `<think>` decode followed by guaranteed `</think>\\n\\n` closure & `Action + <tool_call>` decode!"""
        if str(d_sess.thinking_mode) != "thinking":
            self._rpc_prefill(SLOT_LIVE, self.asst_empty_think_hdr)
            torch.cuda.synchronize(self.device)
            prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
            gen_ids, stopped_on_tc, spec_stats, pure_dec_ms = self._rpc_decode_speculative(
                max_new_tokens, temperature=eff_temp
            )
            return gen_ids, stopped_on_tc, spec_stats, prefill_ms, pure_dec_ms, "", 0

        eff_effort = str(d_sess.thinking_effort).lower()
        raw_budget = max(16, int(d_sess.thinking_budget))
        cap = raw_budget  # Always honor the user's full thinking_budget ceiling (never halve 100 -> 50!)
        if eff_effort == "low":
            hdr = self.asst_think_hdr_medium
            prefix_txt = ""
            # Low effort: stop cleanly after the first concise reasoning paragraph (`\n`) or up to full `thinking_budget`!
            stop_think_id = int(self.nl_ids[0])
        elif eff_effort == "xhigh":
            hdr = self.asst_think_hdr_xhigh
            prefix_txt = "1. "
            stop_think_id = int(self.think_close_id)
        else:
            hdr = self.asst_think_hdr_medium
            prefix_txt = ""
            stop_think_id = int(self.think_close_id)

        self._rpc_prefill(SLOT_LIVE, hdr)
        torch.cuda.synchronize(self.device)
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        th_ids, hit_th_stop, st_th, dec_th_ms = self._rpc_decode_speculative(
            cap, temperature=eff_temp, stop_tok_id=stop_think_id
        )
        # Strip trailing `</think>` or `\n` stop token if present before appending guaranteed `</think>\n\n` closure
        if self.think_close_id in th_ids:
            tc_pos = th_ids.index(self.think_close_id)
            clean_th_ids = th_ids[:tc_pos]
            # Already generated `</think>` inside `SLOT_LIVE` if it was the exact stop token
            hit_exact_think_close = (hit_th_stop and stop_think_id == self.think_close_id and tc_pos == len(th_ids) - 1)
        elif hit_th_stop and th_ids and th_ids[-1] == stop_think_id:
            clean_th_ids = th_ids[:-1]
            hit_exact_think_close = False
        else:
            clean_th_ids = th_ids
            hit_exact_think_close = False

        close_seq = (
            ([self.think_close_id] + self.nl_nl_ids)
            if hit_exact_think_close
            else (
                ([th_ids[-1]] + self.nl_ids + [self.think_close_id] + self.nl_nl_ids)
                if (not hit_th_stop and len(th_ids) >= cap and len(th_ids) > 0)
                else (self.nl_ids + [self.think_close_id] + self.nl_nl_ids)
            )
        )
        self._rpc_prefill(SLOT_LIVE, close_seq)

        act_ids, stopped_on_tc, st_act, dec_act_ms = self._rpc_decode_speculative(
            max_new_tokens, temperature=eff_temp, stop_tok_id=self.tool_call_close_id
        )
        tot_vs = int(st_th.get("verify_steps", 0)) + int(st_act.get("verify_steps", 0))
        tot_dr = int(st_th.get("drafted", 0)) + int(st_act.get("drafted", 0))
        tot_ac = int(st_th.get("accepted", 0)) + int(st_act.get("accepted", 0))
        tot_toks = len(th_ids) + len(act_ids)
        comb_stats = {
            "verify_steps": tot_vs,
            "drafted": tot_dr,
            "accepted": tot_ac,
            "accept_rate": round(float(tot_ac) / float(max(1, tot_dr)), 4),
            "tokens_per_verify": round(float(tot_toks) / float(max(1, tot_vs)), 3),
        }
        think_txt = (prefix_txt + self.tok_27b.decode(clean_th_ids, skip_special_tokens=False)).strip()
        return act_ids, stopped_on_tc, comb_stats, prefill_ms, (dec_th_ms + dec_act_ms), think_txt, len(clean_th_ids)

    @torch.no_grad()
    def step_live(
        self,
        *,
        session_id: str,
        screenshot: Optional[Any] = None,
        frame_id: str = "",
        pcm16_16k_b64: Optional[str] = None,
        pcm16_delta_b64: Optional[str] = None,
        pcm16_offset_bytes: int = 0,
        audio_wav: Optional[Any] = None,
        stream_id: str = "",
        lang: str = "zh",
        fast_direct_tool_call: Optional[bool] = None,
        max_new_tokens: int = 96,
        temperature: Optional[float] = None,
        thinking_mode: Optional[str] = None,
        thinking_effort: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        enable_reply_tool: Optional[bool] = None,
        disable_wait_tool: Optional[bool] = None,
        rollback_unexecuted_step: Optional[int] = None,
        synthesize_voice_reply: bool = False,
    ) -> Dict[str, Any]:
        d_sess = self.active_session
        if d_sess is None or d_sess.session_id != session_id:
            d_sess = self.create_session(
                session_id=session_id,
                enable_reply_tool=bool(enable_reply_tool),
                disable_wait_tool=bool(disable_wait_tool),
            )
        else:
            sys_changed = False
            if disable_wait_tool is not None and bool(disable_wait_tool) != d_sess.disable_wait_tool:
                d_sess.disable_wait_tool = bool(disable_wait_tool)
                sys_changed = True
            if enable_reply_tool is not None and bool(enable_reply_tool) != d_sess.enable_reply_tool:
                d_sess.enable_reply_tool = bool(enable_reply_tool)
                sys_changed = True
            if self._ensure_sys_slots_for_wait_mode(d_sess.disable_wait_tool):
                sys_changed = True
            if sys_changed:
                self._rebuild_slots_on_sys_toggle(d_sess)
        if d_sess.enable_reply_tool and max_new_tokens < 160:
            max_new_tokens = 160
        if temperature is not None:
            d_sess.temperature = max(0.0, min(2.0, float(temperature)))
        if thinking_mode is not None or thinking_effort is not None or thinking_budget is not None:
            nm, ne, nb = self._normalize_thinking_config(
                thinking_mode,
                thinking_effort,
                thinking_budget,
                cur_mode=d_sess.thinking_mode,
                cur_effort=d_sess.thinking_effort,
                cur_budget=d_sess.thinking_budget,
            )
            d_sess.thinking_mode = nm
            d_sess.thinking_effort = ne
            d_sess.thinking_budget = nb
        eff_temp = float(d_sess.temperature)
        self._ensure_committed(d_sess)

        t_eot_wall = time.perf_counter()
        has_voice = bool(pcm16_delta_b64 is not None or pcm16_16k_b64 or audio_wav is not None)

        # ------------------------------------------------------------------
        # CASE A: Turn 0 Initial Pure-Voice Command
        # ------------------------------------------------------------------
        if not d_sess.turn0_ready:
            assert has_voice, "Turn 0 strictly requires spoken audio waveform input (0% text shortcut)!"
            t_hear0 = time.perf_counter()
            _, hear, hs_used = self._finalize_voice_waveform_and_hear(
                d_sess,
                stream_id=stream_id,
                pcm16_16k_b64=pcm16_16k_b64,
                pcm16_delta_b64=pcm16_delta_b64,
                pcm16_offset_bytes=pcm16_offset_bytes,
                audio_wav=audio_wav,
                lang=lang,
            )
            torch.cuda.synchronize(self.device)
            hear_ms = (time.perf_counter() - t_hear0) * 1000.0
            self._pop_hear_stream(d_sess, stream_id)
            d_sess.user_turn_count += 1

            inline_screen_ms = 0.0
            used_stream_chunks = 0
            if (
                hs_used is not None
                and hs_used.get("slot_live_initialized")
                and hs_used.get("is_turn0")
                and d_sess.has_pre_screen
                and (not frame_id or hs_used.get("frame_id") in ("", frame_id) or screenshot is None)
            ):
                used_stream_chunks = int(hs_used["committed_chunks"])
            else:
                if not d_sess.has_pre_screen or (
                    frame_id and getattr(d_sess, "_pre_turn0_frame_id", "") not in ("", frame_id) and screenshot is not None
                ):
                    assert screenshot is not None, "Turn 0 requires screenshot when pre_encode_screen was not called!"
                    inline_screen_ms = self.pre_encode_screen_while_listening(session_id, screenshot)
                self._rpc_clone_slot(SLOT_PRE_SCREEN, SLOT_LIVE)

            c_main = int(hear["n_chunks"])
            a_feats = hear["a_station_feats"]
            rem_start = min(used_stream_chunks, c_main)
            rem_c = c_main - rem_start

            t_pf0 = time.perf_counter()
            if rem_c > 0:
                a_src_rem = torch.arange(rem_start, c_main, device=self.device, dtype=torch.long)
                self._rpc_prefill_fast_chunked(SLOT_LIVE, [SLOT_NEUTRAL] * rem_c, a_station_feats=a_feats, a_src_1d=a_src_rem)
            t0_tail = (
                self.u_prompt_tail
                if self.protocol == "v3"
                else (self.u_prompt_tail_reply_mode if d_sess.enable_reply_tool else self.u_prompt_tail)
            )
            self._rpc_prefill(SLOT_LIVE, t0_tail + self.im_end_nl)
            self._rpc_clone_slot(SLOT_LIVE, SLOT_TURN0_ANCHOR)
            setattr(d_sess, "_turn0_audio", (a_feats, c_main))
            setattr(d_sess, "_last_screen_u8", getattr(d_sess, "_pre_turn0_u8", None))
            setattr(d_sess, "_turn0_img_folded", False)
            d_sess.turn0_ready = True

            gen_ids, stopped_on_tc, spec_stats, prefill_ms, pure_dec_ms, think_txt, think_toks = (
                self._prefill_and_decode_assistant_turn(
                    d_sess, max_new_tokens=max_new_tokens, eff_temp=eff_temp, t_pf0=t_pf0
                )
            )
            t_tool_ready = time.perf_counter()
            wall_eot_ms = (t_tool_ready - t_eot_wall) * 1000.0

            end_seq = [QWEN38_IM_END_ID] + self.nl_ids
            if stopped_on_tc:
                commit_seq = [self.tool_call_close_id] + end_seq
            elif len(gen_ids) >= max_new_tokens and len(gen_ids) > 0:
                commit_seq = [gen_ids[-1]] + end_seq
            else:
                commit_seq = end_seq
            setattr(d_sess, "_pending_commit_seq", commit_seq)

            reply_txt = self.tok_27b.decode(gen_ids, skip_special_tokens=False).strip()
            asst_full_ids = gen_ids + end_seq
            it_asst0 = HistoryStepItem(kind="asst", asst_full_ids=asst_full_ids)
            setattr(it_asst0, "_had_voice_turn", True)
            d_sess.history_items.append(it_asst0)
            d_sess.step_count += 1

            parsed = parse_qwen38_tool_call(reply_txt, screen_w=d_sess.screen_w, screen_h=d_sess.screen_h)
            reply_meta = self._classify_reply_and_track_gui(d_sess, parsed)
            tot_gen_t = len(gen_ids) + think_toks
            res0 = {
                "session_id": d_sess.session_id,
                "step": d_sess.step_count,
                "user_turn": d_sess.user_turn_count,
                "rolled_back_unexecuted_step": False,
                "raw_output": reply_txt,
                "thinking_text": think_txt,
                "thinking_tokens": think_toks,
                "parsed": parsed,
                "is_reply_tool": reply_meta["is_reply_tool"],
                "reply_text": reply_meta["reply_text"],
                "should_continue_gui": reply_meta["should_continue_gui"],
                "screen_unchanged": False,
                "screen_unchanged_notice": "",
                "gate_end_prob": hear["gate_end_prob"],
                "audio_chunks": c_main,
                "pre_streamed_audio_chunks": used_stream_chunks,
                "gen_tokens": tot_gen_t,
                "pure_decode_ms": round(pure_dec_ms, 2),
                "pure_decode_tps": round(tot_gen_t / max(1e-6, pure_dec_ms / 1000.0), 2),
                "server_wall_eot_to_tool_ms": round(wall_eot_ms, 1),
                "post_speech_to_tool_call_ms": round(wall_eot_ms, 1),
                "hear_tower_ms": round(hear_ms, 1),
                "prefill_ms": round(prefill_ms, 1),
                "decode_ms": round(pure_dec_ms, 1),
                "inline_screen_ms": round(inline_screen_ms, 1),
                "screen_pre_encoded": (inline_screen_ms == 0.0),
                "folded_this_step": False,
                "total_folded_images": d_sess.total_folded_images,
                "mtp_spec_stats": spec_stats,
                "voice_reply_wav_b64": None,
            }
            res0.update(self._context_telemetry(d_sess, rule_compressed_now=False))
            return res0

        # ------------------------------------------------------------------
        # CASE B & C: Subsequent GUI Step OR Mid-Task Full-Duplex Voice Interrupt!
        # ------------------------------------------------------------------
        rolled_back_step = False
        rollback_ms = 0.0
        if rollback_unexecuted_step is not None and int(rollback_unexecuted_step) > 0:
            t_rb0 = time.perf_counter()
            rolled_back_step = self._rollback_unexecuted_gui_step(d_sess, int(rollback_unexecuted_step))
            rollback_ms = (time.perf_counter() - t_rb0) * 1000.0

        # Snapshot 48-layer GDN + Conv + MTP + ArenaMeta in <0.05ms right before any pure-ReAct GUI step mutates `SLOT_LIVE`!
        if not has_voice:
            self._rpc_snapshot_live_recurrent()
            setattr(d_sess, "_live_snap_for_step", d_sess.step_count + 1)
        else:
            setattr(d_sess, "_live_snap_for_step", -1)

        prev_u8_before_step = getattr(d_sess, "_last_screen_u8", None)
        prev_cu_desc_before_step = str(getattr(d_sess, "_last_cu_action_desc", "") or "")
        prev_has_unfin_before_step = bool(getattr(d_sess, "_has_unfinished_gui_task", False))
        prev_was_rep_before_step = bool(getattr(d_sess, "_last_tool_was_reply", False))
        prev_rep_cont_before_step = bool(getattr(d_sess, "_last_reply_continue", False))

        folded_now = False
        inline_screen_ms = 0.0
        used_pre_mid = False
        used_stream_chunks = 0
        mid_b: Optional[Dict[str, Any]] = getattr(d_sess, "_pre_mid_bundle", None)
        mid_b_backup: Optional[Dict[str, Any]] = getattr(d_sess, "_last_mid_bundle_backup", None)
        hs_peek: Optional[Dict[str, Any]] = self._peek_hear_stream(d_sess, stream_id)
        setattr(d_sess, "_pre_mid_bundle", None)

        # Check if `pre_stream_audio` ALREADY cloned `SLOT_PRE_SCREEN -> SLOT_LIVE` and committed prefix `<N>` chunks!
        mid_live_already_streamed = bool(
            has_voice
            and (not rolled_back_step)
            and stream_id
            and hs_peek is not None
            and hs_peek.get("stream_id") == stream_id
            and hs_peek.get("slot_live_initialized")
            and (not hs_peek.get("is_turn0"))
            and hs_peek.get("base_step_count") == d_sess.step_count
            and int(hs_peek.get("committed_chunks", 0)) > 0
            and mid_b is not None
            and mid_b.get("base_step_count") == d_sess.step_count
            and (not frame_id or hs_peek.get("frame_id") in ("", frame_id))
            and (1 + d_sess.active_uncollapsed_tool_images + 1) <= d_sess.image_max
        )

        tr_pref_step: List[int] = []
        if getattr(d_sess, "_last_tool_was_reply", False):
            tr_pref_step = (
                list(self.tr_reply_continue_prefix)
                if (not has_voice and getattr(d_sess, "_last_reply_continue", False))
                else list(self.tr_reply_done_prefix)
            )
            setattr(d_sess, "_last_tool_was_reply", False)

        eff_mid_b = mid_b if mid_b is not None else (mid_b_backup if screenshot is None else None)
        unchanged_notice_txt = ""
        if mid_live_already_streamed and mid_b is not None:
            setattr(d_sess, "_prefolded_slot", None)
            it_m = HistoryStepItem(
                kind="tool_image",
                image_patches=mid_b["p_np"],
                image_grid_thw=mid_b["g_thw"],
                image_collapsed=False,
            )
            setattr(it_m, "_cached_vis_emb", mid_b["vis_emb"])
            if mid_b.get("tr_prefix_ids"):
                setattr(it_m, "_tr_prefix_ids", list(mid_b["tr_prefix_ids"]))
            if mid_b.get("tr_suffix_ids"):
                setattr(it_m, "_tr_suffix_ids", list(mid_b["tr_suffix_ids"]))
                unchanged_notice_txt = str(mid_b.get("tr_suffix_text") or "")
            if mid_b.get("u8") is not None:
                setattr(d_sess, "_last_screen_u8", mid_b["u8"])
            d_sess.history_items.append(it_m)
            d_sess.active_uncollapsed_tool_images += 1
            used_pre_mid = True
        elif (
            eff_mid_b is not None
            and (
                (frame_id and eff_mid_b.get("frame_id") == frame_id and screenshot is None)
                or (frame_id and eff_mid_b.get("frame_id") == frame_id and eff_mid_b.get("base_step_count") == d_sess.step_count)
                or (screenshot is None and eff_mid_b.get("frame_id"))
            )
        ):
            # NOTE: Even if an overlapping in-flight ReAct step changed `d_sess.step_count` after `pre_encode_screen` ran,
            # `eff_mid_b["vis_emb"]` is 100% valid — we simply prefill `tr_blk` onto `SLOT_LIVE` instead of `clone_slot`,
            # guaranteeing `<tool_call>` NEVER misses its `<tool_response><image>`!
            setattr(d_sess, "_prefolded_slot", None)
            pn_np = eff_mid_b["p_np"]
            gn_thw = eff_mid_b["g_thw"]
            vis_n = eff_mid_b["vis_emb"]
            u8_b = eff_mid_b.get("u8")
            tr_suf_step, tr_suf_txt_step = self._build_unchanged_screen_suffix(d_sess, u8_b)
            b_pref = list(eff_mid_b.get("tr_prefix_ids") or [])
            b_suf = list(eff_mid_b.get("tr_suffix_ids") or [])
            same_base_step = (not rolled_back_step) and (eff_mid_b is mid_b) and (eff_mid_b.get("base_step_count") == d_sess.step_count)
            can_reuse_slot = bool(
                same_base_step
                and eff_mid_b.get("in_pre_screen_slot")
                and (b_pref == tr_pref_step)
                and (b_suf == tr_suf_step)
            )
            eff_pref = b_pref if can_reuse_slot else tr_pref_step
            eff_suf = b_suf if can_reuse_slot else tr_suf_step
            unchanged_notice_txt = str(eff_mid_b.get("tr_suffix_text") or "") if can_reuse_slot else tr_suf_txt_step
            it_m = HistoryStepItem(kind="tool_image", image_patches=pn_np, image_grid_thw=gn_thw, image_collapsed=False)
            setattr(it_m, "_cached_vis_emb", vis_n)
            if eff_pref:
                setattr(it_m, "_tr_prefix_ids", eff_pref)
            if eff_suf:
                setattr(it_m, "_tr_suffix_ids", eff_suf)
            if u8_b is not None:
                setattr(d_sess, "_last_screen_u8", u8_b)
            d_sess.history_items.append(it_m)
            d_sess.active_uncollapsed_tool_images += 1
            used_pre_mid = True
            if can_reuse_slot and (1 + d_sess.active_uncollapsed_tool_images) <= d_sess.image_max:
                self._rpc_clone_slot(SLOT_PRE_SCREEN, SLOT_LIVE)
            else:
                folded_now = self._maybe_fold_distant_images(d_sess)
                if not folded_now:
                    n_vis_n = (gn_thw[1] // 2) * (gn_thw[2] // 2)
                    tr_blk = (
                        self.tr_open
                        + eff_pref
                        + [QWEN38_VISION_START_ID]
                        + ([QWEN38_IMAGE_TOKEN_ID] * n_vis_n)
                        + [QWEN38_VISION_END_ID]
                        + eff_suf
                        + self.tr_close
                    )
                    self._rpc_prefill(SLOT_LIVE, tr_blk, vis_embeds=vis_n, grids=[gn_thw])
        elif screenshot is not None:
            t_sp0 = time.perf_counter()
            im_n = decode_pil_image(screenshot)
            d_sess.screen_w, d_sess.screen_h = im_n.size
            vis_n, gn_thw, u8_n = pil_to_qwen38_vit_embeds_and_u8_720p_fast(self.vit, im_n, self.device)
            tr_suf_n, unchanged_notice_txt = self._build_unchanged_screen_suffix(d_sess, u8_n)
            setattr(d_sess, "_last_screen_u8", u8_n)
            it_n = HistoryStepItem(kind="tool_image", image_patches=None, image_grid_thw=gn_thw, image_collapsed=False)
            setattr(it_n, "_cached_vis_emb", vis_n)
            if tr_pref_step:
                setattr(it_n, "_tr_prefix_ids", tr_pref_step)
            if tr_suf_n:
                setattr(it_n, "_tr_suffix_ids", tr_suf_n)
            d_sess.history_items.append(it_n)
            d_sess.active_uncollapsed_tool_images += 1

            pf_slot: Optional[Dict[str, Any]] = getattr(d_sess, "_prefolded_slot", None)
            setattr(d_sess, "_prefolded_slot", None)
            if (1 + d_sess.active_uncollapsed_tool_images) > d_sess.image_max:
                if pf_slot is not None and pf_slot.get("base_step_count") == d_sess.step_count:
                    to_fold_list: List[HistoryStepItem] = pf_slot["to_fold"]
                    for fit in to_fold_list:
                        fit.image_collapsed = True
                        fit.image_patches = None
                        setattr(fit, "_cached_vis_emb", None)
                        d_sess.active_uncollapsed_tool_images -= 1
                        d_sess.total_folded_images += 1
                    self._rpc_clone_slot(SLOT_PRE_SCREEN, SLOT_LIVE)
                    n_vis_n = (gn_thw[1] // 2) * (gn_thw[2] // 2)
                    tr_blk = (
                        self.tr_open
                        + tr_pref_step
                        + [QWEN38_VISION_START_ID]
                        + ([QWEN38_IMAGE_TOKEN_ID] * n_vis_n)
                        + [QWEN38_VISION_END_ID]
                        + tr_suf_n
                        + self.tr_close
                    )
                    self._rpc_prefill(SLOT_LIVE, tr_blk, vis_embeds=vis_n, grids=[gn_thw])
                    folded_now = True
                else:
                    folded_now = self._maybe_fold_distant_images(d_sess)
            if not folded_now:
                n_vis_n = (gn_thw[1] // 2) * (gn_thw[2] // 2)
                tr_blk = (
                    self.tr_open
                    + tr_pref_step
                    + [QWEN38_VISION_START_ID]
                    + ([QWEN38_IMAGE_TOKEN_ID] * n_vis_n)
                    + [QWEN38_VISION_END_ID]
                    + tr_suf_n
                    + self.tr_close
                )
                self._rpc_prefill(SLOT_LIVE, tr_blk, vis_embeds=vis_n, grids=[gn_thw])
            torch.cuda.synchronize(self.device)
            inline_screen_ms = (time.perf_counter() - t_sp0) * 1000.0
        elif (not d_sess.history_items) or (d_sess.history_items[-1].kind == "asst"):
            # Ironclad protocol invariant: NEVER allow an assistant `<tool_call>` to go unpaired without `<tool_response>`!
            it_fb = HistoryStepItem(kind="tool_image", image_patches=None, image_grid_thw=None, image_collapsed=True)
            d_sess.history_items.append(it_fb)
            self._rpc_prefill(SLOT_LIVE, self.tr_collapsed)

        gate_prob = None
        c_mid = 0
        hear_ms = 0.0
        t_pf0 = time.perf_counter()
        if has_voice:
            th0 = time.perf_counter()
            _, hear_mid, hs_mid = self._finalize_voice_waveform_and_hear(
                d_sess,
                stream_id=stream_id,
                pcm16_16k_b64=pcm16_16k_b64,
                pcm16_delta_b64=pcm16_delta_b64,
                pcm16_offset_bytes=pcm16_offset_bytes,
                audio_wav=audio_wav,
                lang=lang,
            )
            torch.cuda.synchronize(self.device)
            hear_ms = (time.perf_counter() - th0) * 1000.0
            self._pop_hear_stream(d_sess, stream_id)
            d_sess.user_turn_count += 1

            c_mid = int(hear_mid["n_chunks"])
            af_mid = hear_mid["a_station_feats"]
            gate_prob = hear_mid["gate_end_prob"]
            d_sess.history_items.append(
                HistoryStepItem(kind="mid_user_audio", audio_a_feats=af_mid, audio_n_chunks=c_mid)
            )

            t_pf0 = time.perf_counter()
            u_hdr, u_mid_tail = self._get_mid_user_hdr_and_tail(d_sess)
            if mid_live_already_streamed and hs_mid is not None:
                used_stream_chunks = min(int(hs_mid["committed_chunks"]), c_mid)
                rem_c = c_mid - used_stream_chunks
                if rem_c > 0:
                    a_src_rem = torch.arange(used_stream_chunks, c_mid, device=self.device, dtype=torch.long)
                    self._rpc_prefill_fast_chunked(SLOT_LIVE, [SLOT_NEUTRAL] * rem_c, a_station_feats=af_mid, a_src_1d=a_src_rem)
                self._rpc_prefill(SLOT_LIVE, u_mid_tail)
            else:
                self._rpc_prefill(SLOT_LIVE, u_hdr)
                if c_mid > 0:
                    a_src_all = torch.arange(0, c_mid, device=self.device, dtype=torch.long)
                    self._rpc_prefill_fast_chunked(SLOT_LIVE, [SLOT_NEUTRAL] * c_mid, a_station_feats=af_mid, a_src_1d=a_src_all)
                self._rpc_prefill(SLOT_LIVE, u_mid_tail)

        rule_compressed_now = self._maybe_rule_compress_over_threshold(
            d_sess,
            reserve_tokens=max_new_tokens + (int(d_sess.thinking_budget) if d_sess.thinking_mode == "thinking" else 0) + 64,
        )
        if rule_compressed_now:
            folded_now = True
        if folded_now:
            # Folding/compression rewrote prefix KV `0..L_prev`, so invalidate fast GDN-only pointer rewind for this step
            setattr(d_sess, "_live_snap_for_step", -1)

        gen_ids, stopped_on_tc, spec_stats, prefill_ms, pure_dec_ms, think_txt, think_toks = (
            self._prefill_and_decode_assistant_turn(
                d_sess, max_new_tokens=max_new_tokens, eff_temp=eff_temp, t_pf0=t_pf0
            )
        )
        t_tool_ready = time.perf_counter()
        wall_eot_ms = (t_tool_ready - t_eot_wall) * 1000.0

        end_seq = [QWEN38_IM_END_ID] + self.nl_ids
        if stopped_on_tc:
            commit_seq = [self.tool_call_close_id] + end_seq
        elif len(gen_ids) >= max_new_tokens and len(gen_ids) > 0:
            commit_seq = [gen_ids[-1]] + end_seq
        else:
            commit_seq = end_seq
        setattr(d_sess, "_pending_commit_seq", commit_seq)

        reply_txt = self.tok_27b.decode(gen_ids, skip_special_tokens=False).strip()
        asst_full_ids = gen_ids + end_seq
        it_asst_n = HistoryStepItem(kind="asst", asst_full_ids=asst_full_ids)
        setattr(it_asst_n, "_had_voice_turn", bool(has_voice))
        setattr(it_asst_n, "_prev_screen_u8", prev_u8_before_step)
        setattr(it_asst_n, "_prev_cu_action_desc", prev_cu_desc_before_step)
        setattr(it_asst_n, "_prev_has_unfinished_gui", prev_has_unfin_before_step)
        setattr(it_asst_n, "_prev_last_tool_was_reply", prev_was_rep_before_step)
        setattr(it_asst_n, "_prev_last_reply_continue", prev_rep_cont_before_step)
        d_sess.history_items.append(it_asst_n)
        d_sess.step_count += 1

        parsed = parse_qwen38_tool_call(reply_txt, screen_w=d_sess.screen_w, screen_h=d_sess.screen_h)
        reply_meta = self._classify_reply_and_track_gui(d_sess, parsed)
        tot_gen_n = len(gen_ids) + think_toks
        res_n = {
            "session_id": d_sess.session_id,
            "step": d_sess.step_count,
            "user_turn": d_sess.user_turn_count,
            "rolled_back_unexecuted_step": rolled_back_step,
            "rollback_ms": round(rollback_ms, 3),
            "raw_output": reply_txt,
            "thinking_text": think_txt,
            "thinking_tokens": think_toks,
            "parsed": parsed,
            "is_reply_tool": reply_meta["is_reply_tool"],
            "reply_text": reply_meta["reply_text"],
            "should_continue_gui": reply_meta["should_continue_gui"],
            "screen_unchanged": bool(unchanged_notice_txt),
            "screen_unchanged_notice": unchanged_notice_txt,
            "gate_end_prob": gate_prob,
            "audio_chunks": c_mid,
            "pre_streamed_audio_chunks": used_stream_chunks,
            "gen_tokens": tot_gen_n,
            "pure_decode_ms": round(pure_dec_ms, 2),
            "pure_decode_tps": round(tot_gen_n / max(1e-6, pure_dec_ms / 1000.0), 2),
            "server_wall_eot_to_tool_ms": round(wall_eot_ms, 1),
            "post_speech_to_tool_call_ms": round(wall_eot_ms, 1),
            "hear_tower_ms": round(hear_ms, 1),
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms": round(pure_dec_ms, 1),
            "inline_screen_ms": round(inline_screen_ms, 1),
            "screen_pre_encoded": used_pre_mid,
            "folded_this_step": folded_now,
            "total_folded_images": d_sess.total_folded_images,
            "mtp_spec_stats": spec_stats,
            "voice_reply_wav_b64": None,
        }
        res_n.update(self._context_telemetry(d_sess, rule_compressed_now=rule_compressed_now))
        return res_n

    @torch.no_grad()
    def compare_accel_trace(
        self,
        *,
        screenshots_b64: List[str],
        pcm16_b64: str,
        lang: str = "zh",
        max_new_tokens: int = 96,
        thinking_mode: str = "non-thinking",
        thinking_effort: str = "low",
        thinking_budget: int = 100,
    ) -> Dict[str, Any]:
        """Exact apples-to-apples multi-step Agent Trace accuracy & numerical parity comparison between:
          1) `ref_unaccel`: 1-shot `AuT` + unbucketed `15B acoustic trunk` + 1-shot `CAM++` + CPU NumPy `ViT` + full `orig_prefill` + `T=1` `c8` Non-MTP Greedy Decode;
          2) `accel_full_mtp`: `pre_encode_screen` (GPU fast `ViT`) + `0.72s` streaming `IncrementalAuTStream`/`15B acoustic trunk`/`CAM++` + `_fast_m5_prefill_chunk` + `MTP k=3` `verify_graph(M=4)`.
        """
        import uuid

        raw_pcm = base64.b64decode(pcm16_b64)
        w16 = np.frombuffer(raw_pcm, dtype="<i2").astype(np.float32) / 32768.0
        if w16.size < 4800:
            w16 = np.pad(w16, (0, 4800 - w16.size), mode="constant")

        # --- A. Numerical Feature Parity (`AuT`, `Causal Audio Adapter`, `ViT`) ---
        feat_aut_ref = encode_wavs_15b_aut_fast(
            self.frontend_15b, [w16], pad_to_200_mel=True
        )[0].float().cpu()

        aut_inc = IncrementalAuTStream(self.frontend_15b)
        step_b = 23040  # 0.72s = 11,520 samples = 23,040 bytes
        for off_b in range(31360, len(raw_pcm) - 17600, step_b):
            w_sub = np.frombuffer(raw_pcm[:off_b], dtype="<i2").astype(np.float32) / 32768.0
            _ = aut_inc.step_streaming_safe(w_sub)
        feat_aut_inc = aut_inc.finalize_eot(w16).float().cpu()

        min_f = min(int(feat_aut_ref.shape[0]), int(feat_aut_inc.shape[0]))
        aut_cos = float(
            F.cosine_similarity(
                feat_aut_ref[:min_f].reshape(1, -1),
                feat_aut_inc[:min_f].reshape(1, -1),
            ).item()
        )
        aut_max_diff = float((feat_aut_ref[:min_f] - feat_aut_inc[:min_f]).abs().max().item())

        hear_ref = self.encode_spoken_audio_hear_tower(w16, lang=lang)
        im0 = decode_pil_image(screenshots_b64[0])
        p0_cpu, g0_cpu = pil_to_qwen38_patches_720p(im0, max_pixels=PIXELS_720P_MAX, min_pixels=PIXELS_720P_MIN)
        vis0_ref, _ = encode_patchified_images_vit(self.vit, [p0_cpu], [g0_cpu], device=self.device)
        vis0_fast, g0_fast = pil_to_qwen38_vit_embeds_720p_fast(self.vit, im0, self.device)
        vit_cos = float(
            F.cosine_similarity(vis0_ref.float().cpu().reshape(1, -1), vis0_fast.float().cpu().reshape(1, -1)).item()
        )
        vit_max_diff = float((vis0_ref.float().cpu() - vis0_fast.float().cpu()).abs().max().item())

        # Helper to decode a step under `t1_reference=True` vs `t1_reference=False`
        def _decode_turn_mode(d_s: DuplexGUISessionTP2, *, t1_ref: bool) -> Tuple[str, str, int, Dict[str, Any], float]:
            t0_d = time.perf_counter()
            if str(d_s.thinking_mode) != "thinking":
                self._rpc_prefill(SLOT_LIVE, self.asst_empty_think_hdr)
                g_ids, stop_tc, st, _ = self._rpc_decode_speculative(max_new_tokens, temperature=0.0, t1_reference=t1_ref)
                dt_ms = (time.perf_counter() - t0_d) * 1000.0
                end_s = [QWEN38_IM_END_ID] + self.nl_ids
                c_seq = ([self.tool_call_close_id] + end_s) if stop_tc else end_s
                self._rpc_prefill(SLOT_LIVE, c_seq)
                txt = self.tok_27b.decode(g_ids, skip_special_tokens=False).strip()
                return txt, "", 0, st, dt_ms

            eff_e = str(d_s.thinking_effort).lower()
            cap_b = max(16, int(d_s.thinking_budget))
            hdr = self.asst_think_hdr_xhigh if eff_e == "xhigh" else self.asst_think_hdr_medium
            p_txt = "1. " if eff_e == "xhigh" else ""
            stop_id = int(self.nl_ids[0]) if eff_e == "low" else int(self.think_close_id)
            self._rpc_prefill(SLOT_LIVE, hdr)
            th_i, hit_s, st1, _ = self._rpc_decode_speculative(
                cap_b, temperature=0.0, stop_tok_id=stop_id, t1_reference=t1_ref
            )
            if self.think_close_id in th_i:
                pos_c = th_i.index(self.think_close_id)
                cl_th = th_i[:pos_c]
                exact_c = (hit_s and stop_id == self.think_close_id and pos_c == len(th_i) - 1)
            elif hit_s and th_i and th_i[-1] == stop_id:
                cl_th = th_i[:-1]
                exact_c = False
            else:
                cl_th = th_i
                exact_c = False
            c_th = ([self.think_close_id] + self.nl_nl_ids) if exact_c else (self.nl_ids + [self.think_close_id] + self.nl_nl_ids)
            self._rpc_prefill(SLOT_LIVE, c_th)
            ac_i, stop_tc, st2, _ = self._rpc_decode_speculative(
                max_new_tokens, temperature=0.0, stop_tok_id=self.tool_call_close_id, t1_reference=t1_ref
            )
            dt_ms = (time.perf_counter() - t0_d) * 1000.0
            end_s = [QWEN38_IM_END_ID] + self.nl_ids
            c_seq = ([self.tool_call_close_id] + end_s) if stop_tc else end_s
            self._rpc_prefill(SLOT_LIVE, c_seq)
            txt = self.tok_27b.decode(ac_i, skip_special_tokens=False).strip()
            th_str = (p_txt + self.tok_27b.decode(cl_th, skip_special_tokens=False)).strip()
            return txt, th_str, len(cl_th), st2, dt_ms

        # --- B1. Run Unaccelerated 1-Shot Reference + `T=1` `c8` Non-MTP Greedy across all trace steps ---
        sid_ref = f"_cmp_ref_{uuid.uuid4().hex[:6]}"
        s_ref = self.create_session(
            session_id=sid_ref,
            screen_w=1920,
            screen_h=1080,
            thinking_mode=thinking_mode,
            thinking_effort=thinking_effort,
            thinking_budget=thinking_budget,
        )
        t_ref_0 = time.perf_counter()
        self._rpc_clone_slot(SLOT_SYS, SLOT_LIVE)
        n_v0 = (g0_cpu[1] // 2) * (g0_cpu[2] // 2)
        c_ref = int(hear_ref["n_chunks"])
        af_ref = hear_ref["a_station_feats"]
        # Single unsplit Turn-0 prefill (`T > 5` -> bypasses `_fast_m5_prefill_chunk`, runs `orig_prefill`!)
        u0_ids = (
            self.im_start_user
            + [QWEN38_VISION_START_ID]
            + ([QWEN38_IMAGE_TOKEN_ID] * n_v0)
            + [QWEN38_VISION_END_ID]
            + self.u_prompt_head
        )
        self._rpc_prefill(SLOT_LIVE, u0_ids, vis_embeds=vis0_ref, grids=[g0_cpu])
        aud_tail_ids = ([SLOT_NEUTRAL] * c_ref) + self.u_prompt_tail + self.im_end_nl
        a_src_full = torch.tensor(
            list(range(c_ref)) + ([-1] * (len(self.u_prompt_tail) + len(self.im_end_nl))),
            device=self.device,
            dtype=torch.long,
        )
        self._rpc_prefill(SLOT_LIVE, aud_tail_ids, a_station_feats=af_ref, a_src_1d=a_src_full)
        h_ref_t0 = self.engine.last_hidden_arena[SLOT_LIVE].detach().float().clone()

        ref_steps: List[Dict[str, Any]] = []
        txt0_r, th0_r, th_tok0_r, st0_r, _ = _decode_turn_mode(s_ref, t1_reference_flag := True) if False else _decode_turn_mode(s_ref, t1_ref=True)
        t_ref_step0_ms = (time.perf_counter() - t_ref_0) * 1000.0
        ref_steps.append(
            {
                "step": 1,
                "raw_output": txt0_r,
                "thinking_text": th0_r,
                "thinking_tokens": th_tok0_r,
                "parsed": parse_qwen38_tool_call(txt0_r, screen_w=1920, screen_h=1080),
                "wall_ms": round(t_ref_step0_ms, 1),
            }
        )
        for si in range(1, len(screenshots_b64)):
            ts_i = time.perf_counter()
            im_i = decode_pil_image(screenshots_b64[si])
            pi_cpu, gi_cpu = pil_to_qwen38_patches_720p(im_i, max_pixels=PIXELS_720P_MAX, min_pixels=PIXELS_720P_MIN)
            visi_ref, _ = encode_patchified_images_vit(self.vit, [pi_cpu], [gi_cpu], device=self.device)
            n_vi = (gi_cpu[1] // 2) * (gi_cpu[2] // 2)
            tr_b = (
                self.tr_open
                + [QWEN38_VISION_START_ID]
                + ([QWEN38_IMAGE_TOKEN_ID] * n_vi)
                + [QWEN38_VISION_END_ID]
                + self.tr_close
            )
            self._rpc_prefill(SLOT_LIVE, tr_b, vis_embeds=visi_ref, grids=[gi_cpu])
            txt_i, th_i_s, th_tok_i, _, _ = _decode_turn_mode(s_ref, t1_ref=True)
            ref_steps.append(
                {
                    "step": si + 1,
                    "raw_output": txt_i,
                    "thinking_text": th_i_s,
                    "thinking_tokens": th_tok_i,
                    "parsed": parse_qwen38_tool_call(txt_i, screen_w=1920, screen_h=1080),
                    "wall_ms": round((time.perf_counter() - ts_i) * 1000.0, 1),
                }
            )

        # --- B2. Run Full Production Accelerated Pipeline (`pre_encode_screen` + `0.72s pre_stream_audio` + `MTP k=3`) ---
        sid_acc = f"_cmp_acc_{uuid.uuid4().hex[:6]}"
        self.create_session(
            session_id=sid_acc,
            screen_w=1920,
            screen_h=1080,
            thinking_mode=thinking_mode,
            thinking_effort=thinking_effort,
            thinking_budget=thinking_budget,
        )
        self.pre_encode_screen_any_turn(session_id=sid_acc, screenshot=screenshots_b64[0], frame_id="f0")
        stream_id = f"st_{uuid.uuid4().hex[:6]}"
        sent_off = 0
        for end_off in range(31360, len(raw_pcm) - 17600, step_b):
            self.pre_stream_audio_blocks(
                session_id=sid_acc,
                stream_id=stream_id,
                pcm16_delta_b64=base64.b64encode(raw_pcm[sent_off:end_off]).decode("ascii"),
                offset_bytes=sent_off,
                lang=lang,
            )
            sent_off = end_off

        d_acc = self.active_session
        assert d_acc is not None
        acc_steps: List[Dict[str, Any]] = []
        out0_a = self.step_live(
            session_id=sid_acc,
            frame_id="f0",
            stream_id=stream_id,
            pcm16_delta_b64=base64.b64encode(raw_pcm[sent_off:]).decode("ascii"),
            pcm16_offset_bytes=sent_off,
            lang=lang,
            max_new_tokens=max_new_tokens,
            thinking_mode=thinking_mode,
            thinking_effort=thinking_effort,
            thinking_budget=thinking_budget,
        )
        t0_aud = getattr(d_acc, "_turn0_audio", None)
        if t0_aud is not None:
            af_inc0 = t0_aud[0][0][0].float().cpu()
            af_ref0 = af_ref[0][0].float().cpu()
            mc_a = min(int(af_inc0.shape[0]), int(af_ref0.shape[0]))
            adapter_cos = float(F.cosine_similarity(af_ref0[:mc_a].reshape(1, -1), af_inc0[:mc_a].reshape(1, -1)).item())
        else:
            adapter_cos = 1.0
        self.flush_pending_session_commit(sid_acc)
        acc_steps.append(
            {
                "step": 1,
                "raw_output": out0_a["raw_output"],
                "thinking_text": out0_a.get("thinking_text", ""),
                "thinking_tokens": out0_a.get("thinking_tokens", 0),
                "parsed": parse_qwen38_tool_call(out0_a["raw_output"], screen_w=1920, screen_h=1080),
                "wall_ms": out0_a["server_wall_eot_to_tool_ms"],
                "mtp_spec_stats": out0_a["mtp_spec_stats"],
                "pre_streamed_chunks": out0_a.get("pre_streamed_audio_chunks", 0),
            }
        )
        for si in range(1, len(screenshots_b64)):
            out_i = self.step_live(
                session_id=sid_acc,
                screenshot=screenshots_b64[si],
                frame_id=f"f{si}",
                lang=lang,
                max_new_tokens=max_new_tokens,
                thinking_mode=thinking_mode,
                thinking_effort=thinking_effort,
                thinking_budget=thinking_budget,
            )
            self.flush_pending_session_commit(sid_acc)
            acc_steps.append(
                {
                    "step": si + 1,
                    "raw_output": out_i["raw_output"],
                    "thinking_text": out_i.get("thinking_text", ""),
                    "thinking_tokens": out_i.get("thinking_tokens", 0),
                    "parsed": parse_qwen38_tool_call(out_i["raw_output"], screen_w=1920, screen_h=1080),
                    "wall_ms": out_i["server_wall_eot_to_tool_ms"],
                    "mtp_spec_stats": out_i["mtp_spec_stats"],
                }
            )

        # --- C. Step-by-Step Action & Coordinate Comparison ---
        step_comparisons: List[Dict[str, Any]] = []
        for rs, as_ in zip(ref_steps, acc_steps):
            pr = rs["parsed"]
            pa = as_["parsed"]
            act_match = (pr.get("action_type") == pa.get("action_type"))
            exact_raw = (rs["raw_output"] == as_["raw_output"])
            cr = pr.get("pixel_coordinate")
            ca = pa.get("pixel_coordinate")
            coord_l1 = None
            if isinstance(cr, (list, tuple)) and isinstance(ca, (list, tuple)) and len(cr) == 2 and len(ca) == 2:
                coord_l1 = abs(int(cr[0]) - int(ca[0])) + abs(int(cr[1]) - int(ca[1]))
            arg_r = pr.get("arguments") or {}
            arg_a = pa.get("arguments") or {}
            text_keys_match = (arg_r.get("text") == arg_a.get("text")) and (arg_r.get("keys") == arg_a.get("keys"))
            step_comparisons.append(
                {
                    "step": rs["step"],
                    "exact_raw_match": exact_raw,
                    "action_type_match": act_match,
                    "text_keys_match": text_keys_match,
                    "coord_l1_px": coord_l1,
                    "ref_action": pr.get("action_type"),
                    "acc_action": pa.get("action_type"),
                    "ref_coord": cr,
                    "acc_coord": ca,
                    "ref_ms": rs["wall_ms"],
                    "acc_ms": as_["wall_ms"],
                }
            )

        return {
            "feature_parity": {
                "aut_cos_sim": round(aut_cos, 6),
                "aut_max_abs_diff": round(aut_max_diff, 6),
                "adapter_cos_sim": round(adapter_cos, 6),
                "vit_cos_sim": round(vit_cos, 6),
                "vit_max_abs_diff": round(vit_max_diff, 6),
            },
            "ref_steps": ref_steps,
            "acc_steps": acc_steps,
            "step_comparisons": step_comparisons,
        }


def make_keepalive_handler(
    harness: LiveStreamingSkydive4THarnessTP2,
    gpu_exec: MainThreadGPUExecutor,
    meta_info: Dict[str, Any],
):
    import socket
    from pathlib import Path
    import sys
    code_root = str(Path(__file__).resolve().parents[2])
    if code_root not in sys.path:
        sys.path.insert(0,code_root)
    from shared.duplex_http import dispatch_binary

    class KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            try:
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass
            super().setup()

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            reason = self.responses.get(code, ("OK", ""))[0]
            hdr = (
                f"HTTP/1.1 {code} {reason}\r\n"
                f"Content-Type: application/json; charset=utf-8\r\n"
                f"Content-Length: {len(raw)}\r\n"
                f"Connection: keep-alive\r\n\r\n"
            ).encode("latin-1")
            self.wfile.write(hdr + raw)
            self.wfile.flush()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, meta_info)
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            try:
                if dispatch_binary(self,harness,gpu_exec,oss=False):
                    return
                body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
                if self.path == "/v1/duplex/reset":
                    sess = gpu_exec.submit_sync(
                        harness.create_session,
                        session_id=body.get("session_id"),
                        screen_w=int(body.get("screen_w", 1920)),
                        screen_h=int(body.get("screen_h", 1080)),
                        image_max=int(body.get("image_max", 24)),
                        fold_size=int(body.get("fold_size", 16)),
                        temperature=float(body.get("temperature", 0.0)),
                        thinking_mode=str(body.get("thinking_mode", "non-thinking")),
                        thinking_effort=str(body.get("thinking_effort", "low")),
                        thinking_budget=int(body.get("thinking_budget", 100)),
                        enable_reply_tool=bool(body.get("enable_reply_tool", False)),
                        disable_wait_tool=bool(body.get("disable_wait_tool", False)),
                        compress_threshold_ratio=float(body.get("compress_threshold_ratio", 0.80)),
                        keep_recent_tool_rounds=int(body.get("keep_recent_tool_rounds", 20)),
                    )
                    rst_out = {"session_id": sess.session_id, "status": "reset"}
                    rst_out.update(harness._context_telemetry(sess))
                    self._send_json(200, rst_out)
                elif self.path == "/v1/duplex/config":
                    res = gpu_exec.submit_sync(
                        harness.update_session_config,
                        session_id=body.get("session_id"),
                        temperature=body.get("temperature"),
                        thinking_mode=body.get("thinking_mode"),
                        thinking_effort=body.get("thinking_effort"),
                        thinking_budget=body.get("thinking_budget"),
                        enable_reply_tool=body.get("enable_reply_tool"),
                        disable_wait_tool=body.get("disable_wait_tool"),
                        image_max=body.get("image_max"),
                        fold_size=body.get("fold_size"),
                        compress_threshold_ratio=body.get("compress_threshold_ratio"),
                        keep_recent_tool_rounds=body.get("keep_recent_tool_rounds"),
                    )
                    self._send_json(200, res)
                elif self.path == "/v1/duplex/pre_encode_screen":
                    res = gpu_exec.submit_sync(
                        harness.pre_encode_screen_any_turn,
                        session_id=body["session_id"],
                        screenshot=body["screenshot"],
                        frame_id=str(body.get("frame_id", "")),
                    )
                    self._send_json(200, res)
                elif self.path == "/v1/duplex/pre_stream_audio":
                    res = gpu_exec.submit_sync(
                        harness.pre_stream_audio_blocks,
                        session_id=body["session_id"],
                        stream_id=str(body["stream_id"]),
                        pcm16_16k_b64=body.get("pcm16_16k_b64"),
                        pcm16_delta_b64=body.get("pcm16_delta_b64"),
                        offset_bytes=int(body.get("offset_bytes", 0)),
                        lang=str(body.get("lang", "zh")),
                    )
                    self._send_json(200, res)
                elif self.path in ("/v1/duplex/step_live", "/v1/duplex/step"):
                    sid = body["session_id"]
                    res = gpu_exec.submit_sync(
                        harness.step_live,
                        session_id=sid,
                        screenshot=body.get("screenshot"),
                        frame_id=str(body.get("frame_id", "")),
                        pcm16_16k_b64=body.get("pcm16_16k_b64"),
                        pcm16_delta_b64=body.get("pcm16_delta_b64"),
                        pcm16_offset_bytes=int(body.get("pcm16_offset_bytes", 0)),
                        audio_wav=body.get("audio_wav"),
                        stream_id=str(body.get("stream_id", "")),
                        lang=str(body.get("lang", "zh")),
                        fast_direct_tool_call=body.get("fast_direct_tool_call"),
                        max_new_tokens=int(body.get("max_new_tokens", 96)),
                        temperature=body.get("temperature"),
                        thinking_mode=body.get("thinking_mode"),
                        thinking_effort=body.get("thinking_effort"),
                        thinking_budget=body.get("thinking_budget"),
                        enable_reply_tool=body.get("enable_reply_tool"),
                        disable_wait_tool=body.get("disable_wait_tool"),
                        rollback_unexecuted_step=body.get("rollback_unexecuted_step"),
                        synthesize_voice_reply=bool(body.get("synthesize_voice_reply", False)),
                    )
                    self._send_json(200, res)
                    gpu_exec.submit_fire_and_forget(harness.flush_pending_session_commit, sid)
                elif self.path == "/v1/duplex/compare_accel":
                    res = gpu_exec.submit_sync(
                        harness.compare_accel_trace,
                        screenshots_b64=list(body["screenshots_b64"]),
                        pcm16_b64=str(body["pcm16_b64"]),
                        lang=str(body.get("lang", "zh")),
                        max_new_tokens=int(body.get("max_new_tokens", 96)),
                        thinking_mode=str(body.get("thinking_mode", "non-thinking")),
                        thinking_effort=str(body.get("thinking_effort", "low")),
                        thinking_budget=int(body.get("thinking_budget", 100)),
                    )
                    self._send_json(200, res)
                else:
                    self._send_json(404, {"error": f"unknown endpoint {self.path}"})
            except Exception as exc:
                import traceback

                traceback.print_exc()
                self._send_json(500, {"error": type(exc).__name__})

    return KeepAliveHandler


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--protocol", choices=("auto", "v1", "v2", "v3"), default="auto")
    ap.add_argument("--mtp-draft-k", type=int, choices=range(1, 8), default=3)
    ap.add_argument("--use-p2p-engine", action="store_true", help="Force TPSharded27BMTPEngine with NVSwitch P2P")
    ap.add_argument("--disable-p2p", action="store_true", help="Disable custom NVSwitch P2P AllReduce")
    ap.add_argument("--max-seq-len", type=int, default=131072, help="KV cache capacity per live session")
    ap.add_argument("--host", default="127.0.0.1", help="HTTP bind address")
    ap.add_argument("--port", type=int, default=18086)
    ap.add_argument("--precompile-only", action="store_true")
    ap.add_argument("--check", action="store_true", help="Validate paths and exit before GPU setup")
    args = parse_model_args(ap, mode="tp")
    if args.check:
        if args.precompile_only:
            ap.error("Do not combine --check with --precompile-only")
        print("Skydive-Neo-Internal paths and arguments OK")
        return
    if args.precompile_only:
        import frozen_matgptq as _fmg
        import fast_tp2_27b_kernels as _ftk
        import fast_tp_27b_kernels as _ftk8

        assert _fmg.get_skydive_cuda_ext() is not None
        assert _ftk.get_tp2_fast_ext() is not None
        assert _ftk8.get_tp_fast_ext() is not None
        print("[Precompile] Built SM90 CUDA extensions (primitives + TP2 + TP8-P2P) OK!", flush=True)
        return

    import datetime
    t_boot = time.perf_counter()
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=48))
    tp_rank = dist.get_rank()
    tp_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", tp_rank))
    assert tp_size in (2, 4, 8), f"Live Server requires world_size in {{2,4,8}}, got {tp_size}"
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    harness = LiveStreamingSkydive4THarnessTP2(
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

    # ---------------- Rank 0: Verify IncrementalAuTStream Parity + Warmup All Buckets ----------------
    print("[LiveServer-TP2] Verifying IncrementalAuTStream (0.72s streaming + tail-only EOT) GPU parity & warming buckets...", flush=True)
    rng = np.random.default_rng(42)
    w_chk = rng.normal(0.0, 0.06, int(5.35 * 16000)).astype(np.float32)
    ref_aut = encode_wavs_15b_aut_fast(harness.frontend_15b, [w_chk], pad_to_200_mel=True)[0].to(device)
    st_chk = IncrementalAuTStream(harness.frontend_15b)
    _p = 13120
    while _p < w_chk.size - 4000:
        _ = st_chk.step_streaming_safe(w_chk[:_p])
        _p += 11520
    torch.cuda.synchronize(device)
    _t_aut0 = time.perf_counter()
    got_aut = st_chk.finalize_eot(w_chk)
    torch.cuda.synchronize(device)
    aut_tail_ms = (time.perf_counter() - _t_aut0) * 1000.0
    _t_aut1 = time.perf_counter()
    _ = encode_wavs_15b_aut_fast(harness.frontend_15b, [w_chk], pad_to_200_mel=True)[0]
    torch.cuda.synchronize(device)
    aut_full_ms = (time.perf_counter() - _t_aut1) * 1000.0
    aut_cos_vec = F.cosine_similarity(got_aut.float(), ref_aut.float(), dim=-1)
    aut_cos = float(aut_cos_vec.min().item())
    aut_mean_cos = float(aut_cos_vec.mean().item())
    aut_diff = float((got_aut.float() - ref_aut.float()).abs().max().item())
    assert aut_cos > 0.990 and aut_mean_cos > 0.999, (
        f"IncrementalAuTStream parity failed: min_cos={aut_cos}, mean_cos={aut_mean_cos}"
    )
    print(
        f"[LiveServer-TP2] IncrementalAuTStream verified! mean_cos={aut_mean_cos:.6f}, min_cos={aut_cos:.6f}, "
        f"max_diff={aut_diff:.5f}, EOT tail AuT={aut_tail_ms:.2f}ms vs full AuT={aut_full_ms:.2f}ms",
        flush=True,
    )

    im_w = Image.fromarray(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
    # Explicitly warm ALL 5 exact `15B acoustic trunk` Triton MoE `B_PAD` buckets: `(4, 6, 10, 18, 32)` so ZERO JIT ever occurs at runtime!
    _p_len_w, _p_st_w = harness._r_prompt_cache["zh"]
    for _b_exact in (4, 6, 10, 18, 32):
        _df = torch.randn((_b_exact, 2048), device=harness.device, dtype=torch.bfloat16)
        _dtaps = [[[], [], [], []] for _ in range(harness.n_stations)]
        _dstems = [[] for _ in range(len(harness.r_stem_set))]
        harness._advance_15b_r_frames(_df, 0, _p_len_w, [s.clone() for s in _p_st_w], _dtaps, _dstems)
    for _pre_b, _tail_samps in ((26240, 3200), (26240, 11520)):
        tot_samps = (_pre_b // 2) + _tail_samps
        raw_w = (rng.normal(0.0, 0.03, tot_samps) * 32767).astype("<i2").tobytes()
        harness.create_session(session_id="_warmup", screen_w=1280, screen_h=720)
        harness.pre_encode_screen_any_turn(session_id="_warmup", screenshot=im_w, frame_id="w0")
        if _pre_b > 0:
            d0 = base64.b64encode(raw_w[:_pre_b]).decode("ascii")
            harness.pre_stream_audio_blocks(session_id="_warmup", stream_id="sw0", pcm16_delta_b64=d0, offset_bytes=0, lang="zh")
        d1 = base64.b64encode(raw_w[_pre_b:]).decode("ascii")
        r_w = harness.step_live(
            session_id="_warmup",
            frame_id="w0",
            stream_id="sw0" if _pre_b > 0 else "",
            pcm16_delta_b64=d1,
            pcm16_offset_bytes=_pre_b,
            max_new_tokens=64,
        )
        harness.flush_pending_session_commit("_warmup")
    harness.active_session = None

    print(
        f"[LiveServer-TP2] Warmup complete in {time.perf_counter() - t_boot:.1f}s! "
        f"eot_ms={r_w['server_wall_eot_to_tool_ms']}ms (hear={r_w['hear_tower_ms']}ms, "
        f"pf={r_w['prefill_ms']}ms, dec={r_w['decode_ms']}ms, tps={r_w['pure_decode_tps']} tok/s, toks={r_w['gen_tokens']})",
        flush=True,
    )

    mtp_tag = "native_mtp" if Path(args.mtp_ckpt).is_dir() else "trained_mtp"
    meta_info = {
        "status": "ok",
        "ready": True,
        "architecture": "Skydive-Neo-Internal",
        "supports_hot_reload": False,
        "supports_reuse_last_screen": False,
        "model": "Skydive-Neo-Internal",
        "protocol": harness.protocol,
        "l0_embed": hasattr(harness.bridges, "link_A_L_embed"),
        "p2p_allreduce": bool(getattr(getattr(harness.engine, "p2p", None), "enabled", False)),
        "tp_size": int(harness.tp_size),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "bridges_ckpt": args.ckpt.name,
        "mtp_ckpt": args.mtp_ckpt.name,
        "mtp_draft_k": int(args.mtp_draft_k),
        "max_seq_len": int(harness.engine.max_seq_len),
        "default_image_max": 24,
        "default_fold_size": 16,
        "default_temperature": 0.0,
        "default_thinking_mode": "non-thinking",
        "default_thinking_effort": "low",
        "default_thinking_budget": 100,
        "compress_threshold_ratio": 0.80,
        "keep_recent_tool_rounds": 20,
        "cuda_graph_mtp_enabled": True,
        "warmup_eot_ms": r_w["server_wall_eot_to_tool_ms"],
        "warmup_decode_tps": r_w["pure_decode_tps"],
    }

    gpu_exec = MainThreadGPUExecutor()
    srv = ThreadingHTTPServer((args.host, args.port), make_keepalive_handler(harness, gpu_exec, meta_info))
    http_thread = threading.Thread(target=srv.serve_forever, name="skydive4t-tp2-http", daemon=True)
    http_thread.start()
    print(f"[LiveServer] Serving Skydive-Neo + {mtp_tag} (TP={tp_size}, k={args.mtp_draft_k}, SplitKV8) on {args.host}:{args.port}", flush=True)
    gpu_exec.serve_forever_on_main_thread()


if __name__ == "__main__":
    main()
