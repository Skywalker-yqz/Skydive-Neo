#!/usr/bin/env python3
"""Fused SM80/SM90 Split-K=4 CUDA Decode Accelerator (`c8_g128` Split-K GEMV + `K=4 T=1` Conv1d-SiLU + Direct No-Grad Ops).

Uses four-way split-K GEMV, depthwise convolution with SiLU and direct inference dispatch.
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

import os
from pathlib import Path
from skydive_paths import CACHE
from typing import Any, Optional, Tuple

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

template <int M_FIXED>
__global__ void c8_g128_splitk_gemv_f32_kernel(
    const __nv_bfloat16* __restrict__ x_rot,  // [M, K]
    const uint8_t* __restrict__ c8,           // [N, K]
    const __half* __restrict__ sc,            // [N, K >> 7]
    const float* __restrict__ lut_g,          // [1 << bits]
    float* __restrict__ out_f32,              // [M, N] zero-initialized fp32
    int M_rt,
    int64_t N,
    int64_t K,
    int shift,
    int lut_len,
    int64_t groups_per_split
) {
    __shared__ float s_lut[256];
    for (int i = threadIdx.x; i < lut_len; i += blockDim.x) {
        s_lut[i] = lut_g[i];
    }
    __syncthreads();

    const int64_t warp_id = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t n0 = warp_id * 2;
    if (n0 >= N) return;
    const int64_t n1 = n0 + 1;
    const bool has_n1 = (n1 < N);

    const int64_t n_groups = K >> 7;
    const int64_t g_start = (int64_t)blockIdx.y * groups_per_split;
    if (g_start >= n_groups) return;
    const int64_t g_end = (g_start + groups_per_split < n_groups) ? (g_start + groups_per_split) : n_groups;

    const int M = (M_FIXED > 0) ? M_FIXED : M_rt;
    constexpr int ARR_LEN = (M_FIXED > 0) ? M_FIXED : 24;

    float acc0[ARR_LEN];
    float acc1[ARR_LEN];
    #pragma unroll
    for (int i = 0; i < ARR_LEN; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }

    const uint8_t* c8_r0 = c8 + n0 * K;
    const uint8_t* c8_r1 = has_n1 ? (c8 + n1 * K) : c8_r0;
    const __half* sc_r0 = sc + n0 * n_groups;
    const __half* sc_r1 = has_n1 ? (sc + n1 * n_groups) : sc_r0;

    if constexpr (M_FIXED == 1) {
        int64_t g = g_start;
        for (; g + 3 < g_end; g += 4) {
            const int64_t c0 = ((g + 0) << 7) + (lane << 2);
            const int64_t c1 = ((g + 1) << 7) + (lane << 2);
            const int64_t c2 = ((g + 2) << 7) + (lane << 2);
            const int64_t c3 = ((g + 3) << 7) + (lane << 2);

            const uint32_t p0_0 = __ldg(reinterpret_cast<const uint32_t*>(c8_r0 + c0));
            const uint32_t p0_1 = __ldg(reinterpret_cast<const uint32_t*>(c8_r0 + c1));
            const uint32_t p0_2 = __ldg(reinterpret_cast<const uint32_t*>(c8_r0 + c2));
            const uint32_t p0_3 = __ldg(reinterpret_cast<const uint32_t*>(c8_r0 + c3));

            const uint32_t p1_0 = has_n1 ? __ldg(reinterpret_cast<const uint32_t*>(c8_r1 + c0)) : 0u;
            const uint32_t p1_1 = has_n1 ? __ldg(reinterpret_cast<const uint32_t*>(c8_r1 + c1)) : 0u;
            const uint32_t p1_2 = has_n1 ? __ldg(reinterpret_cast<const uint32_t*>(c8_r1 + c2)) : 0u;
            const uint32_t p1_3 = has_n1 ? __ldg(reinterpret_cast<const uint32_t*>(c8_r1 + c3)) : 0u;

            const uint2 xu0 = __ldg(reinterpret_cast<const uint2*>(x_rot + c0));
            const uint2 xu1 = __ldg(reinterpret_cast<const uint2*>(x_rot + c1));
            const uint2 xu2 = __ldg(reinterpret_cast<const uint2*>(x_rot + c2));
            const uint2 xu3 = __ldg(reinterpret_cast<const uint2*>(x_rot + c3));

            const float s0_0 = __half2float(__ldg(sc_r0 + g + 0));
            const float s0_1 = __half2float(__ldg(sc_r0 + g + 1));
            const float s0_2 = __half2float(__ldg(sc_r0 + g + 2));
            const float s0_3 = __half2float(__ldg(sc_r0 + g + 3));

            const float s1_0 = has_n1 ? __half2float(__ldg(sc_r1 + g + 0)) : 0.f;
            const float s1_1 = has_n1 ? __half2float(__ldg(sc_r1 + g + 1)) : 0.f;
            const float s1_2 = has_n1 ? __half2float(__ldg(sc_r1 + g + 2)) : 0.f;
            const float s1_3 = has_n1 ? __half2float(__ldg(sc_r1 + g + 3)) : 0.f;

            #define ACC_STEP(P0, P1, S0, S1, XU) do { \
                const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&(XU)); \
                const float x0 = __bfloat162float(xb[0]); \
                const float x1 = __bfloat162float(xb[1]); \
                const float x2 = __bfloat162float(xb[2]); \
                const float x3 = __bfloat162float(xb[3]); \
                acc0[0] += __bfloat162float(__float2bfloat16((S0) * s_lut[((P0) & 0xFFu) >> shift])) * x0 \
                         + __bfloat162float(__float2bfloat16((S0) * s_lut[(((P0) >> 8) & 0xFFu) >> shift])) * x1 \
                         + __bfloat162float(__float2bfloat16((S0) * s_lut[(((P0) >> 16) & 0xFFu) >> shift])) * x2 \
                         + __bfloat162float(__float2bfloat16((S0) * s_lut[(((P0) >> 24) & 0xFFu) >> shift])) * x3; \
                if (has_n1) { \
                    acc1[0] += __bfloat162float(__float2bfloat16((S1) * s_lut[((P1) & 0xFFu) >> shift])) * x0 \
                             + __bfloat162float(__float2bfloat16((S1) * s_lut[(((P1) >> 8) & 0xFFu) >> shift])) * x1 \
                             + __bfloat162float(__float2bfloat16((S1) * s_lut[(((P1) >> 16) & 0xFFu) >> shift])) * x2 \
                             + __bfloat162float(__float2bfloat16((S1) * s_lut[(((P1) >> 24) & 0xFFu) >> shift])) * x3; \
                } \
            } while (0)

            ACC_STEP(p0_0, p1_0, s0_0, s1_0, xu0);
            ACC_STEP(p0_1, p1_1, s0_1, s1_1, xu1);
            ACC_STEP(p0_2, p1_2, s0_2, s1_2, xu2);
            ACC_STEP(p0_3, p1_3, s0_3, s1_3, xu3);
            #undef ACC_STEP
        }
        for (; g < g_end; ++g) {
            const int64_t col = (g << 7) + (lane << 2);
            const float s0 = __half2float(__ldg(sc_r0 + g));
            const uint32_t p0 = __ldg(reinterpret_cast<const uint32_t*>(c8_r0 + col));
            const uint2 xu = __ldg(reinterpret_cast<const uint2*>(x_rot + col));
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xu);
            const float x0 = __bfloat162float(xb[0]), x1 = __bfloat162float(xb[1]), x2 = __bfloat162float(xb[2]), x3 = __bfloat162float(xb[3]);
            acc0[0] += __bfloat162float(__float2bfloat16(s0 * s_lut[(p0 & 0xFFu) >> shift])) * x0
                     + __bfloat162float(__float2bfloat16(s0 * s_lut[((p0 >> 8) & 0xFFu) >> shift])) * x1
                     + __bfloat162float(__float2bfloat16(s0 * s_lut[((p0 >> 16) & 0xFFu) >> shift])) * x2
                     + __bfloat162float(__float2bfloat16(s0 * s_lut[((p0 >> 24) & 0xFFu) >> shift])) * x3;
            if (has_n1) {
                const float s1 = __half2float(__ldg(sc_r1 + g));
                const uint32_t p1 = __ldg(reinterpret_cast<const uint32_t*>(c8_r1 + col));
                acc1[0] += __bfloat162float(__float2bfloat16(s1 * s_lut[(p1 & 0xFFu) >> shift])) * x0
                         + __bfloat162float(__float2bfloat16(s1 * s_lut[((p1 >> 8) & 0xFFu) >> shift])) * x1
                         + __bfloat162float(__float2bfloat16(s1 * s_lut[((p1 >> 16) & 0xFFu) >> shift])) * x2
                         + __bfloat162float(__float2bfloat16(s1 * s_lut[((p1 >> 24) & 0xFFu) >> shift])) * x3;
            }
        }
    } else {
        for (int64_t g = g_start; g < g_end; ++g) {
            const int64_t col = (g << 7) + (lane << 2);
            const float s0 = __half2float(__ldg(sc_r0 + g));
            const uint32_t p0 = __ldg(reinterpret_cast<const uint32_t*>(c8_r0 + col));
            const float w0_0 = __bfloat162float(__float2bfloat16(s0 * s_lut[(p0 & 0xFFu) >> shift]));
            const float w0_1 = __bfloat162float(__float2bfloat16(s0 * s_lut[((p0 >> 8) & 0xFFu) >> shift]));
            const float w0_2 = __bfloat162float(__float2bfloat16(s0 * s_lut[((p0 >> 16) & 0xFFu) >> shift]));
            const float w0_3 = __bfloat162float(__float2bfloat16(s0 * s_lut[((p0 >> 24) & 0xFFu) >> shift]));

            float w1_0 = 0.f, w1_1 = 0.f, w1_2 = 0.f, w1_3 = 0.f;
            if (has_n1) {
                const float s1 = __half2float(__ldg(sc_r1 + g));
                const uint32_t p1 = __ldg(reinterpret_cast<const uint32_t*>(c8_r1 + col));
                w1_0 = __bfloat162float(__float2bfloat16(s1 * s_lut[(p1 & 0xFFu) >> shift]));
                w1_1 = __bfloat162float(__float2bfloat16(s1 * s_lut[((p1 >> 8) & 0xFFu) >> shift]));
                w1_2 = __bfloat162float(__float2bfloat16(s1 * s_lut[((p1 >> 16) & 0xFFu) >> shift]));
                w1_3 = __bfloat162float(__float2bfloat16(s1 * s_lut[((p1 >> 24) & 0xFFu) >> shift]));
            }
            for (int m = 0; m < M; ++m) {
                const uint2 xu = __ldg(reinterpret_cast<const uint2*>(x_rot + (int64_t)m * K + col));
                const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xu);
                const float x0 = __bfloat162float(xb[0]), x1 = __bfloat162float(xb[1]), x2 = __bfloat162float(xb[2]), x3 = __bfloat162float(xb[3]);
                acc0[m] += w0_0 * x0 + w0_1 * x1 + w0_2 * x2 + w0_3 * x3;
                if (has_n1) {
                    acc1[m] += w1_0 * x0 + w1_1 * x1 + w1_2 * x2 + w1_3 * x3;
                }
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        if constexpr (M_FIXED == 1) {
            acc0[0] += __shfl_down_sync(0xffffffffu, acc0[0], offset);
            acc1[0] += __shfl_down_sync(0xffffffffu, acc1[0], offset);
        } else {
            for (int m = 0; m < M; ++m) {
                acc0[m] += __shfl_down_sync(0xffffffffu, acc0[m], offset);
                acc1[m] += __shfl_down_sync(0xffffffffu, acc1[m], offset);
            }
        }
    }

    if (lane == 0) {
        if constexpr (M_FIXED == 1) {
            atomicAdd(&out_f32[n0], acc0[0]);
            if (has_n1) atomicAdd(&out_f32[n1], acc1[0]);
        } else {
            for (int m = 0; m < M; ++m) {
                atomicAdd(&out_f32[(int64_t)m * N + n0], acc0[m]);
                if (has_n1) atomicAdd(&out_f32[(int64_t)m * N + n1], acc1[m]);
            }
        }
    }
}

__global__ void conv1d_k4_t1_silu_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,      // [1, 1, C]
    const __nv_bfloat16* __restrict__ w_bf16,    // [C, 1, 4]
    const __nv_bfloat16* __restrict__ past_in,   // [1, C, 3] or nullptr
    __nv_bfloat16* __restrict__ y_out,           // [1, 1, C]
    __nv_bfloat16* __restrict__ state_out,       // [1, C, 3]
    int64_t C
) {
    const int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    __nv_bfloat16 b0 = __float2bfloat16(0.f);
    __nv_bfloat16 b1 = __float2bfloat16(0.f);
    __nv_bfloat16 b2 = __float2bfloat16(0.f);
    if (past_in != nullptr) {
        const __nv_bfloat16* ps = past_in + c * 3;
        b0 = ps[0];
        b1 = ps[1];
        b2 = ps[2];
    }
    const __nv_bfloat16 bx = x_in[c];

    const __nv_bfloat16* wp = w_bf16 + c * 4;
    const float s = __bfloat162float(b0) * __bfloat162float(wp[0])
                  + __bfloat162float(b1) * __bfloat162float(wp[1])
                  + __bfloat162float(b2) * __bfloat162float(wp[2])
                  + __bfloat162float(bx) * __bfloat162float(wp[3]);
    const float y = s / (1.0f + expf(-s));
    y_out[c] = __float2bfloat16(y);

    __nv_bfloat16* dst = state_out + c * 3;
    dst[0] = b1;
    dst[1] = b2;
    dst[2] = bx;
}

torch::Tensor c8_g128_gemv_bf16(
    torch::Tensor x_rot,
    torch::Tensor c8,
    torch::Tensor scale_fp16,
    torch::Tensor lut,
    int bits
) {
    TORCH_CHECK(x_rot.is_cuda() && c8.is_cuda() && scale_fp16.is_cuda() && lut.is_cuda(), "All inputs must be CUDA");
    TORCH_CHECK(x_rot.is_contiguous() && c8.is_contiguous() && scale_fp16.is_contiguous() && lut.is_contiguous(), "Contiguous required");
    TORCH_CHECK(x_rot.scalar_type() == torch::kBFloat16, "x_rot must be bf16");
    TORCH_CHECK(c8.scalar_type() == torch::kUInt8, "c8 must be uint8");
    TORCH_CHECK(scale_fp16.scalar_type() == torch::kHalf, "scale_fp16 must be fp16");
    TORCH_CHECK(lut.scalar_type() == torch::kFloat32, "lut must be fp32");

    const c10::cuda::CUDAGuard device_guard(c8.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    const int64_t K = c8.size(1);
    const int64_t N = c8.size(0);
    TORCH_CHECK((K & 127) == 0 && x_rot.size(-1) == K, "K mismatch");
    const int64_t M = x_rot.numel() / K;
    TORCH_CHECK(M >= 1 && M <= 24, "M must be in [1, 24]");

    std::vector<int64_t> out_shape(x_rot.sizes().begin(), x_rot.sizes().end() - 1);
    out_shape.push_back(N);
    auto out_f32 = torch::zeros(out_shape, x_rot.options().dtype(torch::kFloat32));

    const int shift = 8 - bits;
    const int lut_len = 1 << bits;
    const int64_t n_groups = K >> 7;
    const int split_k = (n_groups >= 32) ? 4 : 1;
    const int64_t groups_per_split = (n_groups + split_k - 1) / split_k;

    const int64_t total_warps = (N + 1) / 2;
    const int warps_per_block = 8;
    const int threads = warps_per_block * 32;
    const dim3 blocks((unsigned int)((total_warps + warps_per_block - 1) / warps_per_block), (unsigned int)split_k);

    if (M == 1) {
        c8_g128_splitk_gemv_f32_kernel<1><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_rot.data_ptr<at::BFloat16>()),
            c8.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(scale_fp16.data_ptr<at::Half>()),
            lut.data_ptr<float>(),
            out_f32.data_ptr<float>(),
            1, N, K, shift, lut_len, groups_per_split
        );
    } else if (M == 2) {
        c8_g128_splitk_gemv_f32_kernel<2><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_rot.data_ptr<at::BFloat16>()),
            c8.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(scale_fp16.data_ptr<at::Half>()),
            lut.data_ptr<float>(),
            out_f32.data_ptr<float>(),
            2, N, K, shift, lut_len, groups_per_split
        );
    } else if (M == 3) {
        c8_g128_splitk_gemv_f32_kernel<3><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_rot.data_ptr<at::BFloat16>()),
            c8.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(scale_fp16.data_ptr<at::Half>()),
            lut.data_ptr<float>(),
            out_f32.data_ptr<float>(),
            3, N, K, shift, lut_len, groups_per_split
        );
    } else if (M == 4) {
        c8_g128_splitk_gemv_f32_kernel<4><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_rot.data_ptr<at::BFloat16>()),
            c8.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(scale_fp16.data_ptr<at::Half>()),
            lut.data_ptr<float>(),
            out_f32.data_ptr<float>(),
            4, N, K, shift, lut_len, groups_per_split
        );
    } else {
        c8_g128_splitk_gemv_f32_kernel<0><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_rot.data_ptr<at::BFloat16>()),
            c8.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(scale_fp16.data_ptr<at::Half>()),
            lut.data_ptr<float>(),
            out_f32.data_ptr<float>(),
            (int)M, N, K, shift, lut_len, groups_per_split
        );
    }
    return out_f32.to(torch::kBFloat16);
}

std::vector<torch::Tensor> conv1d_k4_t1_silu_bf16(
    torch::Tensor x_btc,
    torch::Tensor w_bf16,
    c10::optional<torch::Tensor> conv_state
) {
    const c10::cuda::CUDAGuard device_guard(x_btc.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t C = x_btc.size(2);
    auto y_out = torch::empty_like(x_btc);
    auto st_out = torch::empty({1, C, 3}, x_btc.options());

    const __nv_bfloat16* past_ptr = nullptr;
    torch::Tensor past_contig;
    if (conv_state.has_value() && conv_state.value().defined()) {
        past_contig = conv_state.value().to(torch::kBFloat16).contiguous();
        past_ptr = reinterpret_cast<const __nv_bfloat16*>(past_contig.data_ptr<at::BFloat16>());
    }
    const int threads = 256;
    const int blocks = (int)((C + threads - 1) / threads);
    conv1d_k4_t1_silu_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_btc.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr<at::BFloat16>()),
        past_ptr,
        reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(st_out.data_ptr<at::BFloat16>()),
        C
    );
    return {y_out, st_out};
}
"""

_CPP_DECL = r"""
torch::Tensor c8_g128_gemv_bf16(torch::Tensor x_rot, torch::Tensor c8, torch::Tensor scale_fp16, torch::Tensor lut, int bits);
std::vector<torch::Tensor> conv1d_k4_t1_silu_bf16(torch::Tensor x_btc, torch::Tensor w_bf16, c10::optional<torch::Tensor> conv_state);
"""

_GEMV_EXT: Any = None
_PATCHED_CLASSES: bool = False


def get_c8_gemv_ext() -> Optional[Any]:
    global _GEMV_EXT
    if _GEMV_EXT is not None:
        return _GEMV_EXT
    if not torch.cuda.is_available():
        return None
    if torch.version.cuda is None:
        return None
    shared_dir = os.environ.get("SKYDIVE_CUDA_SHARED_DIR", "").strip()
    bdir = Path(shared_dir) / "c8_gemv_splitk4_sm90" if shared_dir else (CACHE / f"c8_gemv_splitk4_ext_{os.getpid()}")
    bdir.mkdir(parents=True, exist_ok=True)
    _GEMV_EXT = load_inline(
        name="c8_gemv_splitk4_cuda_ext",
        cpp_sources=[_CPP_DECL],
        cuda_sources=[_CUDA_SRC],
        functions=["c8_g128_gemv_bf16", "conv1d_k4_t1_silu_bf16"],
        build_directory=str(bdir),
        extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++20"],
        verbose=False,
    )
    return _GEMV_EXT


def enable_fast_c8_gemv_for_27b() -> bool:
    """Patch `FrozenMatGPTQLinear`, `FrozenMatGPTQFusedGroup`, & `backbone_27b` no-grad primitives for `< 1.0s` decode."""
    global _PATCHED_CLASSES
    if _PATCHED_CLASSES:
        return True
    try:
        ext_gemv = get_c8_gemv_ext()
        if ext_gemv is None:
            return False
        import backbone_27b as b27_mod
        import frozen_matgptq as fmg

        ext_prim = fmg.get_skydive_cuda_ext()
        orig_lin_fwd = fmg.FrozenMatGPTQLinear.forward
        orig_grp_rot = fmg.FrozenMatGPTQFusedGroup.rotate_input
        orig_grp_prerot = fmg.FrozenMatGPTQFusedGroup.forward_prerot

        def _fast_grp_rot(self: Any, x: torch.Tensor) -> torch.Tensor:
            if not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.bfloat16:
                return ext_prim.rht128_fused_bf16(x.contiguous(), self.su_bf16, True)
            return orig_grp_rot(self, x)

        def _fast_lin_fwd(
            self: Any,
            x: torch.Tensor,
            profile_override: Optional[int] = None,
            prefetched_c8: Optional[Tuple[torch.Tensor, Any]] = None,
        ) -> torch.Tensor:
            if (
                not torch.is_grad_enabled()
                and self.shard_group is None
                and not self.neg_rht_flip_sign
                and self.neg_scale_perturb == 0.0
                and x.is_cuda
                and x.dtype == torch.bfloat16
            ):
                k_dim = self.in_features
                m_rows = x.numel() // k_dim
                if 1 <= m_rows <= 24:
                    eff_b = max(int(profile_override if profile_override is not None else self.active_profile), self.min_bits)
                    tdev = fmg.get_g8_tables(self.c8.device)
                    x_rot = ext_prim.rht128_fused_bf16(x.contiguous(), self.su_bf16, True)
                    return ext_gemv.c8_g128_gemv_bf16(x_rot, self.c8, self.scale_fp16, tdev[f"L{eff_b}"], eff_b)
            return orig_lin_fwd(self, x, profile_override=profile_override, prefetched_c8=prefetched_c8)

        def _fast_grp_prerot(
            self: Any,
            x_rot: torch.Tensor,
            bits: int,
            prefetched_c8: Optional[Tuple[torch.Tensor, Any]] = None,
        ) -> Tuple[torch.Tensor, ...]:
            if (
                not torch.is_grad_enabled()
                and self.eff_shard_group is None
                and self.ws == 1
                and x_rot.is_cuda
                and x_rot.dtype == torch.bfloat16
            ):
                k_dim = self.in_features
                m_rows = x_rot.numel() // k_dim
                if 1 <= m_rows <= 24:
                    eff_b = max(int(bits), self.min_bits)
                    tdev = fmg.get_g8_tables(self.packed_c8_local.device)
                    y_packed = ext_gemv.c8_g128_gemv_bf16(
                        x_rot.contiguous(), self.packed_c8_local, self.packed_scale_fp16, tdev[f"L{eff_b}"], eff_b
                    )
                    return tuple(t.contiguous() for t in y_packed.split(self.local_splits, dim=-1))
            return orig_grp_prerot(self, x_rot, bits, prefetched_c8=prefetched_c8)

        fmg.FrozenMatGPTQFusedGroup.rotate_input = _fast_grp_rot
        fmg.FrozenMatGPTQLinear.forward = _fast_lin_fwd
        fmg.FrozenMatGPTQFusedGroup.forward_prerot = _fast_grp_prerot

        orig_gemma_rn = b27_mod.gemma_rms_norm
        orig_gated_rn = b27_mod.gated_rms_norm
        orig_swiglu = b27_mod.fused_swiglu
        orig_prope = b27_mod.apply_partial_rope_bthd
        orig_conv_step = b27_mod.causal_conv1d_diff_step

        def _fast_gemma_rn(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
            if not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.bfloat16:
                return ext_prim.gemma_rms_norm_fwd(x.contiguous(), weight.contiguous(), float(eps))[0]
            return orig_gemma_rn(x, weight, eps)

        def _fast_gated_rn(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
            if not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.bfloat16 and z.dtype == torch.bfloat16:
                return ext_prim.gated_rms_norm_fwd(x.contiguous(), z.contiguous(), weight.contiguous(), float(eps))[0]
            return orig_gated_rn(x, z, weight, eps)

        def _fast_swiglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
            if not torch.is_grad_enabled() and g.is_cuda and g.dtype == torch.bfloat16 and u.dtype == torch.bfloat16 and (g.numel() & 3) == 0:
                return ext_prim.swiglu_bf16_fwd(g.contiguous(), u.contiguous())
            return orig_swiglu(g, u)

        def _fast_prope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_dim: int = 64) -> torch.Tensor:
            if not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 4 and cos.dtype == torch.float32:
                return ext_prim.partial_rope_bf16(x.contiguous(), cos.contiguous(), sin.contiguous(), int(rot_dim), False)
            return orig_prope(x, cos, sin, rot_dim)

        def _fast_conv_step(
            x_btc: torch.Tensor, weight: torch.Tensor, conv_state: Optional[torch.Tensor]
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            if (
                not torch.is_grad_enabled()
                and x_btc.is_cuda
                and x_btc.dtype == torch.bfloat16
                and x_btc.shape[0] == 1
                and x_btc.shape[1] == 1
                and weight.shape[-1] == 4
            ):
                w_bf = weight if (weight.dtype == torch.bfloat16 and weight.is_contiguous()) else weight.to(torch.bfloat16).contiguous()
                y_o, st_o = ext_gemv.conv1d_k4_t1_silu_bf16(x_btc.contiguous(), w_bf, conv_state)
                return y_o, st_o
            return orig_conv_step(x_btc, weight, conv_state)

        b27_mod.gemma_rms_norm = _fast_gemma_rn
        b27_mod.gated_rms_norm = _fast_gated_rn
        b27_mod.fused_swiglu = _fast_swiglu
        b27_mod.apply_partial_rope_bthd = _fast_prope
        b27_mod.causal_conv1d_diff_step = _fast_conv_step

        _PATCHED_CLASSES = True
        print("[FastC8GEMV-SplitK4] Enabled SM90 Split-K=4 4x-unrolled GEMV + K4-Conv1d-SiLU + Direct No-Grad kernels!", flush=True)
        return True
    except Exception as exc:
        print(f"[FastC8GEMV-SplitK4] Fallback to standard MatGPTQ linear ({exc})", flush=True)
        return False
