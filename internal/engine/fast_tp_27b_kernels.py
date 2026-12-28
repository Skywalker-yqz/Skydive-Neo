#!/usr/bin/env python3
"""Ultra-Fast Lossless SM90 Fused Kernels + One-Shot NVSwitch P2P AllReduce for `TP=2/4/8` `Qwen3.8-27B` + Native MTP.

Zero pruning (full 64 layers, full 248,320 vocab, full 720P vision, exact `c8_g128` BF16 math).
Includes:
  1. `gemma_rmsnorm_rht128_bf16`                : Fused `GemmaRMSNorm` + 128-pt FWHT * `su`;
  2. `c8_g128_u2_splitk4_gemv_bf16`             : SM90 `SPLIT_K=4` `uint2` GEMV specialized for `M = 1..8`
                                                  (zero-bank-conflict `s_lut16[256][16]`, vectorized `bfloat162`);
  3. `i8_rowscale_gemv_t1_bf16`                 : 128-bit `int4` GEMV specialized for `M = 1..8` (MTP & draft `lm_head`);
  4. `fa_qkv_norm_rope_split_bf16_tp`           : Generalized `(n_q_local, n_kv_local)` Q/K/V split + RMSNorm + PartialRoPE(64);
  5. `swiglu_rht128_bf16`                       : Strided `[gate, up]` SwiGLU + 128-pt FWHT * `su_dn`;
  6. `conv1d_k4_mstep_silu_bf16`                : Strided `M`-step (`M = 1..8`) causal conv1d + SiLU + snapshot;
  7. `gdn_mstep_recurrent_snap_bf16`            : Register-resident `M`-step (`M = 1..8`) Gated-DeltaNet + snapshot;
  8. `gated_rmsnorm_rht128_bf16`                : Strided `z` GatedRMSNorm (`D=128`) + 128-pt FWHT * `su_out`;
  9. `attn_gate_rht128_bf16`                    : Strided `a_fa * sigmoid(gate)` + 128-pt FWHT * `su_out`;
 10. `p2p_allreduce_bf16`                       : CUDA-Graph-safe One-Shot NVSwitch P2P AllReduce (`M <= 16`, `K = 5120`);
 11. `p2p_allreduce_res_rmsnorm_rht128_bf16`    : Fused P2P AllReduce + Residual Add + GemmaRMSNorm + 128-pt RHT in 1 kernel!;
 12. `p2p_allreduce_res_rmsnorm_bf16`           : Fused P2P AllReduce + Residual Add + Final GemmaRMSNorm in 1 kernel!;
 13. `p2p_argmax_m_i64`                         : CUDA-Graph-safe One-Shot NVSwitch P2P `TP`-rank global argmax (`~2 us`).
"""
from __future__ import annotations

import os
from pathlib import Path
from skydive_paths import CACHE
from typing import Any, List, Optional

import torch
import torch.distributed as dist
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
#include <cstring>
#include <vector>

static constexpr int P2P_MAX_M = 16;
static constexpr int P2P_MAX_TP = 8;

__device__ __forceinline__ void st_release_sys_u64(uint64_t* addr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* addr) {
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(addr) : "memory");
    return val;
}

__device__ __forceinline__ uint2 ld_cv_u2(const void* addr) {
    uint2 v;
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(addr));
    return v;
}

__device__ __forceinline__ uint4 ld_cv_u4(const void* addr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(addr));
    return v;
}

__device__ __forceinline__ uint64_t ld_cv_u64(const void* addr) {
    uint64_t v;
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(v) : "l"(addr));
    return v;
}

__device__ __forceinline__ void warp_fwht128_inplace(
    float& v0, float& v1, float& v2, float& v3,
    float s0, float s1, float s2, float s3,
    int lane
) {
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
    {
        const float a0 = v0 + v1, a1 = v0 - v1;
        const float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2;
        v1 = a1 + a3; v3 = a1 - a3;
    }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        const bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    v0 *= INV_SQRT128;
    v1 *= INV_SQRT128;
    v2 *= INV_SQRT128;
    v3 *= INV_SQRT128;
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ============================================================================
// 1. Fused GemmaRMSNorm + 128-pt RHT (exact BF16 intermediate rounding)
// ============================================================================
__global__ void gemma_rmsnorm_rht128_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ su,
    __nv_bfloat16* __restrict__ out_rot,
    int K,
    float eps
) {
    __shared__ float s_warp_sq[20];
    __shared__ float s_inv_rms;

    const int m = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blks = K >> 7;
    const __nv_bfloat16* row_in = inp + (int64_t)m * K;
    __nv_bfloat16* row_out = out_rot + (int64_t)m * K;

    float local_sq = 0.0f;
    for (int blk = warp_id; blk < n_blks; blk += 20) {
        const int col = (blk << 7) + (lane << 2);
        const uint2 ux = __ldg(reinterpret_cast<const uint2*>(row_in + col));
        const __nv_bfloat162* bx2 = reinterpret_cast<const __nv_bfloat162*>(&ux);
        const float2 f01 = __bfloat1622float2(bx2[0]);
        const float2 f23 = __bfloat1622float2(bx2[1]);
        local_sq += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, offset);
    }
    if (lane == 0) s_warp_sq[warp_id] = local_sq;
    __syncthreads();

    if (warp_id == 0) {
        float w_sq = (lane < 20) ? s_warp_sq[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            w_sq += __shfl_down_sync(0xFFFFFFFFu, w_sq, offset);
        }
        if (lane == 0) s_inv_rms = rsqrtf(w_sq / (float)K + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    for (int blk = warp_id; blk < n_blks; blk += 20) {
        const int col = (blk << 7) + (lane << 2);
        const uint2 ux = __ldg(reinterpret_cast<const uint2*>(row_in + col));
        const uint2 uw = __ldg(reinterpret_cast<const uint2*>(norm_w + col));
        const uint2 us = __ldg(reinterpret_cast<const uint2*>(su + col));
        const __nv_bfloat162* bx2 = reinterpret_cast<const __nv_bfloat162*>(&ux);
        const __nv_bfloat162* bw2 = reinterpret_cast<const __nv_bfloat162*>(&uw);
        const __nv_bfloat162* bs2 = reinterpret_cast<const __nv_bfloat162*>(&us);
        const float2 x01 = __bfloat1622float2(bx2[0]);
        const float2 x23 = __bfloat1622float2(bx2[1]);
        const float2 w01 = __bfloat1622float2(bw2[0]);
        const float2 w23 = __bfloat1622float2(bw2[1]);
        const float2 s01 = __bfloat1622float2(bs2[0]);
        const float2 s23 = __bfloat1622float2(bs2[1]);

        float v0 = __bfloat162float(__float2bfloat16(x01.x * inv_rms * (1.0f + w01.x)));
        float v1 = __bfloat162float(__float2bfloat16(x01.y * inv_rms * (1.0f + w01.y)));
        float v2 = __bfloat162float(__float2bfloat16(x23.x * inv_rms * (1.0f + w23.x)));
        float v3 = __bfloat162float(__float2bfloat16(x23.y * inv_rms * (1.0f + w23.y)));

        warp_fwht128_inplace(v0, v1, v2, v3, s01.x, s01.y, s23.x, s23.y, lane);

        uint2 uo;
        __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
        bo2[0] = __floats2bfloat162_rn(v0, v1);
        bo2[1] = __floats2bfloat162_rn(v2, v3);
        *reinterpret_cast<uint2*>(row_out + col) = uo;
    }
}

// ============================================================================
// 2. Single-Kernel In-Block `SPLIT_K = 4` `uint2` GEMV specialized for `M = 1..8`
// ============================================================================
template <int M_FIXED>
__global__ __launch_bounds__(128, 6) void c8_g128_u2_inblock_sk4_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_rot,  // [M, K]
    const uint8_t* __restrict__ c8,           // [N, K]
    const __half* __restrict__ sc,            // [N, K >> 7]
    const float* __restrict__ lut_g,          // [256]
    __nv_bfloat16* __restrict__ out_bf16,     // [M, N]
    int M_rt,
    int64_t N,
    int64_t K,
    int shift,
    int lut_len,
    int64_t groups_per_split
) {
    __shared__ float s_lut16[256][16];
    __shared__ float s_part[2][4][16];
    for (int i = threadIdx.x; i < lut_len; i += 128) {
        const float v = lut_g[i];
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            s_lut16[i][b] = v;
        }
    }
    __syncthreads();

    const int hw_id = threadIdx.x >> 4;
    const int hlane = threadIdx.x & 15;
    const int row_in_blk = hw_id >> 2;
    const int sp_id = hw_id & 3;
    const int64_t row = ((int64_t)blockIdx.x << 1) + row_in_blk;

    const int64_t n_groups = K >> 7;
    const int64_t g_start = (int64_t)sp_id * groups_per_split;
    const int64_t g_end = (g_start + groups_per_split < n_groups) ? (g_start + groups_per_split) : n_groups;

    const int M = (M_FIXED > 0) ? M_FIXED : M_rt;
    constexpr int ARR_LEN = (M_FIXED > 0) ? M_FIXED : 16;
    float acc[ARR_LEN];
    #pragma unroll
    for (int m = 0; m < ARR_LEN; ++m) acc[m] = 0.0f;

    if (row < N && g_start < n_groups) {
        const uint8_t* c8_row = c8 + row * K;
        const __half* sc_row = sc + row * n_groups;
        const int lane_col = hlane << 3;

        #define ACCUM_GROUP_U2(PW_U2, SCALE_F, G_IDX) do { \
            const uint32_t lo = (PW_U2).x; \
            const uint32_t hi = (PW_U2).y; \
            const float w0 = __bfloat162float(__float2bfloat16((SCALE_F) * s_lut16[(lo & 0xFFu) >> shift][hlane])); \
            const float w1 = __bfloat162float(__float2bfloat16((SCALE_F) * s_lut16[((lo >> 8) & 0xFFu) >> shift][hlane])); \
            const float w2 = __bfloat162float(__float2bfloat16((SCALE_F) * s_lut16[((lo >> 16) & 0xFFu) >> shift][hlane])); \
            const float w3 = __bfloat162float(__float2bfloat16((SCALE_F) * s_lut16[((lo >> 24) & 0xFFu) >> shift][hlane])); \
            const float w4 = __bfloat162float(__float2bfloat16((SCALE_F) * s_lut16[(hi & 0xFFu) >> shift][hlane])); \
            const float w5 = __bfloat162float(__float2bfloat16((SCALE_F) * s_lut16[((hi >> 8) & 0xFFu) >> shift][hlane])); \
            const float w6 = __bfloat162float(__float2bfloat16((SCALE_F) * s_lut16[((hi >> 16) & 0xFFu) >> shift][hlane])); \
            const float w7 = __bfloat162float(__float2bfloat16((SCALE_F) * s_lut16[((hi >> 24) & 0xFFu) >> shift][hlane])); \
            const int64_t x_col = ((int64_t)(G_IDX) << 7) + lane_col; \
            if constexpr (M_FIXED > 0) { \
                _Pragma("unroll") \
                for (int m = 0; m < M_FIXED; ++m) { \
                    const uint4 ux = __ldg(reinterpret_cast<const uint4*>(x_rot + (int64_t)m * K + x_col)); \
                    const __nv_bfloat162* bx2 = reinterpret_cast<const __nv_bfloat162*>(&ux); \
                    const float2 f01 = __bfloat1622float2(bx2[0]); \
                    const float2 f23 = __bfloat1622float2(bx2[1]); \
                    const float2 f45 = __bfloat1622float2(bx2[2]); \
                    const float2 f67 = __bfloat1622float2(bx2[3]); \
                    acc[m] = fmaf(w0, f01.x, acc[m]); \
                    acc[m] = fmaf(w1, f01.y, acc[m]); \
                    acc[m] = fmaf(w2, f23.x, acc[m]); \
                    acc[m] = fmaf(w3, f23.y, acc[m]); \
                    acc[m] = fmaf(w4, f45.x, acc[m]); \
                    acc[m] = fmaf(w5, f45.y, acc[m]); \
                    acc[m] = fmaf(w6, f67.x, acc[m]); \
                    acc[m] = fmaf(w7, f67.y, acc[m]); \
                } \
            } else { \
                for (int m = 0; m < M; ++m) { \
                    const uint4 ux = __ldg(reinterpret_cast<const uint4*>(x_rot + (int64_t)m * K + x_col)); \
                    const __nv_bfloat162* bx2 = reinterpret_cast<const __nv_bfloat162*>(&ux); \
                    const float2 f01 = __bfloat1622float2(bx2[0]); \
                    const float2 f23 = __bfloat1622float2(bx2[1]); \
                    const float2 f45 = __bfloat1622float2(bx2[2]); \
                    const float2 f67 = __bfloat1622float2(bx2[3]); \
                    acc[m] = fmaf(w0, f01.x, acc[m]); \
                    acc[m] = fmaf(w1, f01.y, acc[m]); \
                    acc[m] = fmaf(w2, f23.x, acc[m]); \
                    acc[m] = fmaf(w3, f23.y, acc[m]); \
                    acc[m] = fmaf(w4, f45.x, acc[m]); \
                    acc[m] = fmaf(w5, f45.y, acc[m]); \
                    acc[m] = fmaf(w6, f67.x, acc[m]); \
                    acc[m] = fmaf(w7, f67.y, acc[m]); \
                } \
            } \
        } while (0)

        int64_t g = g_start;
        for (; g + 1 < g_end; g += 2) {
            const uint2 p0 = __ldg(reinterpret_cast<const uint2*>(c8_row + ((g + 0) << 7) + lane_col));
            const uint2 p1 = __ldg(reinterpret_cast<const uint2*>(c8_row + ((g + 1) << 7) + lane_col));
            const float s0 = __half2float(__ldg(sc_row + g + 0));
            const float s1 = __half2float(__ldg(sc_row + g + 1));
            ACCUM_GROUP_U2(p0, s0, g + 0);
            ACCUM_GROUP_U2(p1, s1, g + 1);
        }
        for (; g < g_end; ++g) {
            const uint2 p0 = __ldg(reinterpret_cast<const uint2*>(c8_row + (g << 7) + lane_col));
            const float s0 = __half2float(__ldg(sc_row + g));
            ACCUM_GROUP_U2(p0, s0, g);
        }
        #undef ACCUM_GROUP_U2
    }

    // IMPORTANT: All 32 lanes of every warp MUST execute __shfl_down_sync(0xFFFFFFFFu, ...)
    // unconditionally (e.g. on TP=8 where K=768 -> n_groups=6, sp_id=3 has g_start=6 >= n_groups
    // while sp_id=2 in the same warp has g_start=4 < 6!).
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        if constexpr (M_FIXED > 0) {
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], offset);
            }
        } else {
            for (int m = 0; m < M; ++m) {
                acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], offset);
            }
        }
    }

    if (hlane == 0) {
        if constexpr (M_FIXED > 0) {
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                s_part[row_in_blk][sp_id][m] = (row < N && g_start < n_groups) ? acc[m] : 0.0f;
            }
        } else {
            for (int m = 0; m < M; ++m) {
                s_part[row_in_blk][sp_id][m] = (row < N && g_start < n_groups) ? acc[m] : 0.0f;
            }
        }
    }
    __syncthreads();

    const int total_items = 2 * M;
    for (int idx = threadIdx.x; idx < total_items; idx += 128) {
        const int r = idx / M;
        const int m = idx - r * M;
        const int64_t gr = ((int64_t)blockIdx.x << 1) + r;
        if (gr < N) {
            const float sum = (s_part[r][0][m] + s_part[r][1][m]) + (s_part[r][2][m] + s_part[r][3][m]);
            out_bf16[(int64_t)m * N + gr] = __float2bfloat16(sum);
        }
    }
}

// ============================================================================
// 3. Full-Vocab / MTP 128-bit `int4` GEMV for `M in [1..8]`
// ============================================================================
template <int M_FIXED>
__global__ void i8_rowscale_gemv_m_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [M, K]
    const int8_t* __restrict__ w_i8,          // [N, K]
    const float* __restrict__ row_scale,      // [N]
    __nv_bfloat16* __restrict__ out_bf16,     // [M, N]
    int M_rt,
    int64_t N,
    int64_t K
) {
    const int hw = threadIdx.x >> 4;
    const int hlane = threadIdx.x & 15;
    const int64_t row = ((int64_t)blockIdx.x << 3) + hw;

    const int M = (M_FIXED > 0) ? M_FIXED : M_rt;
    constexpr int ARR_LEN = (M_FIXED > 0) ? M_FIXED : 8;
    float acc[ARR_LEN];
    #pragma unroll
    for (int m = 0; m < ARR_LEN; ++m) acc[m] = 0.0f;

    if (row < N) {
        const int8_t* w_row = w_i8 + row * K;
        const int64_t base = (int64_t)hlane << 4;
        for (int64_t c = 0; c < K; c += 256) {
            const int64_t col = c + base;
            if (col >= K) break;
            const int4 qw = __ldg(reinterpret_cast<const int4*>(w_row + col));
            const int8_t* bw = reinterpret_cast<const int8_t*>(&qw);
            if constexpr (M_FIXED > 0) {
                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    const uint4 ux0 = __ldg(reinterpret_cast<const uint4*>(x_bf16 + (int64_t)m * K + col));
                    const uint4 ux1 = __ldg(reinterpret_cast<const uint4*>(x_bf16 + (int64_t)m * K + col + 8));
                    const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&ux0);
                    const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&ux1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __bfloat1622float2(bx0[i]);
                        acc[m] = fmaf((float)bw[2 * i], f.x, acc[m]);
                        acc[m] = fmaf((float)bw[2 * i + 1], f.y, acc[m]);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __bfloat1622float2(bx1[i]);
                        acc[m] = fmaf((float)bw[8 + 2 * i], f.x, acc[m]);
                        acc[m] = fmaf((float)bw[8 + 2 * i + 1], f.y, acc[m]);
                    }
                }
            } else {
                for (int m = 0; m < M; ++m) {
                    const uint4 ux0 = __ldg(reinterpret_cast<const uint4*>(x_bf16 + (int64_t)m * K + col));
                    const uint4 ux1 = __ldg(reinterpret_cast<const uint4*>(x_bf16 + (int64_t)m * K + col + 8));
                    const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&ux0);
                    const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&ux1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __bfloat1622float2(bx0[i]);
                        acc[m] = fmaf((float)bw[2 * i], f.x, acc[m]);
                        acc[m] = fmaf((float)bw[2 * i + 1], f.y, acc[m]);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __bfloat1622float2(bx1[i]);
                        acc[m] = fmaf((float)bw[8 + 2 * i], f.x, acc[m]);
                        acc[m] = fmaf((float)bw[8 + 2 * i + 1], f.y, acc[m]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        if constexpr (M_FIXED > 0) {
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], offset);
        } else {
            for (int m = 0; m < M; ++m) acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }
    if (row < N && hlane == 0) {
        const float sc_f = __ldg(row_scale + row);
        if constexpr (M_FIXED > 0) {
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) out_bf16[(int64_t)m * N + row] = __float2bfloat16(acc[m] * sc_f);
        } else {
            for (int m = 0; m < M; ++m) out_bf16[(int64_t)m * N + row] = __float2bfloat16(acc[m] * sc_f);
        }
    }
}

// ============================================================================
// 4. Generalized TP Full-Attention Q/K/V Split + GemmaRMSNorm(Q,K) + PartialRoPE(64)
//    Grid: (M, n_q + 2*n_kv), Block: 32 threads (1 warp/head)
// ============================================================================
__global__ void fa_qkv_norm_rope_split_bf16_tp_kernel(
    const __nv_bfloat16* __restrict__ qkv_packed, // [1, M, n_q*512 + n_kv*512]
    const __nv_bfloat16* __restrict__ q_norm_w,   // [256]
    const __nv_bfloat16* __restrict__ k_norm_w,   // [256]
    const float* __restrict__ cos_f32,            // [1, M, 1, 32]
    const float* __restrict__ sin_f32,            // [1, M, 1, 32]
    __nv_bfloat16* __restrict__ q_out,            // [1, M, n_q, 256]
    __nv_bfloat16* __restrict__ k_out,            // [1, M, n_kv, 256]
    __nv_bfloat16* __restrict__ v_out,            // [1, M, n_kv, 256]
    int n_q,
    int n_kv,
    float eps
) {
    const int m = blockIdx.x;
    const int hslot = blockIdx.y;
    const int lane = threadIdx.x;
    const int k_off = n_q * 512;
    const int v_off = k_off + n_kv * 256;
    const int row_stride = v_off + n_kv * 256;
    const __nv_bfloat16* row_in = qkv_packed + (int64_t)m * row_stride;

    if (hslot >= n_q + n_kv) {
        const int vh = hslot - (n_q + n_kv);
        const __nv_bfloat16* src_v = row_in + v_off + (vh << 8);
        __nv_bfloat16* dst_v = v_out + ((int64_t)m * n_kv + vh) * 256;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            dst_v[(k << 5) + lane] = src_v[(k << 5) + lane];
        }
        return;
    }

    const bool is_q = (hslot < n_q);
    const int h_idx = is_q ? hslot : (hslot - n_q);
    const __nv_bfloat16* src = is_q ? (row_in + (h_idx << 9)) : (row_in + k_off + (h_idx << 8));
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    __nv_bfloat16* dst = is_q
        ? (q_out + ((int64_t)m * n_q + h_idx) * 256)
        : (k_out + ((int64_t)m * n_kv + h_idx) * 256);

    float xv[8];
    float wv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int d = (k << 5) + lane;
        xv[k] = __bfloat162float(src[d]);
        wv[k] = __bfloat162float(nw[d]);
        sq += xv[k] * xv[k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }
    const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);

    float nv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        nv[k] = __bfloat162float(__float2bfloat16(xv[k] * inv_rms * (1.0f + wv[k])));
    }

    const float c = cos_f32[m * 32 + lane];
    const float s = sin_f32[m * 32 + lane];
    dst[lane] = __float2bfloat16(nv[0] * c - nv[1] * s);
    dst[lane + 32] = __float2bfloat16(nv[1] * c + nv[0] * s);
    #pragma unroll
    for (int k = 2; k < 8; ++k) {
        dst[(k << 5) + lane] = __float2bfloat16(nv[k]);
    }
}

// ============================================================================
// 5-9. SwiGLU+RHT128, Conv1d, GDN M-step, GatedRMSNorm+RHT128, AttnGate+RHT128
// ============================================================================
__global__ void swiglu_rht128_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu_packed,
    const __nv_bfloat16* __restrict__ su_dn,
    __nv_bfloat16* __restrict__ out_rot,
    int M,
    int F
) {
    const int blks_per_row = F >> 7;
    const int warp_id = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= M * blks_per_row) return;

    const int m = warp_id / blks_per_row;
    const int blk = warp_id % blks_per_row;
    const int col = (blk << 7) + (lane << 2);

    const __nv_bfloat16* row_gu = gu_packed + (int64_t)m * (2 * F);
    const uint2 ug = __ldg(reinterpret_cast<const uint2*>(row_gu + col));
    const uint2 uu = __ldg(reinterpret_cast<const uint2*>(row_gu + F + col));
    const uint2 us = __ldg(reinterpret_cast<const uint2*>(su_dn + col));

    const __nv_bfloat162* bg2 = reinterpret_cast<const __nv_bfloat162*>(&ug);
    const __nv_bfloat162* bu2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
    const __nv_bfloat162* bs2 = reinterpret_cast<const __nv_bfloat162*>(&us);
    const float2 g01 = __bfloat1622float2(bg2[0]);
    const float2 g23 = __bfloat1622float2(bg2[1]);
    const float2 u01 = __bfloat1622float2(bu2[0]);
    const float2 u23 = __bfloat1622float2(bu2[1]);
    const float2 s01 = __bfloat1622float2(bs2[0]);
    const float2 s23 = __bfloat1622float2(bs2[1]);

    float v0 = __bfloat162float(__float2bfloat16(fast_silu(g01.x) * u01.x));
    float v1 = __bfloat162float(__float2bfloat16(fast_silu(g01.y) * u01.y));
    float v2 = __bfloat162float(__float2bfloat16(fast_silu(g23.x) * u23.x));
    float v3 = __bfloat162float(__float2bfloat16(fast_silu(g23.y) * u23.y));

    warp_fwht128_inplace(v0, v1, v2, v3, s01.x, s01.y, s23.x, s23.y, lane);

    uint2 uo;
    __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
    bo2[0] = __floats2bfloat162_rn(v0, v1);
    bo2[1] = __floats2bfloat162_rn(v2, v3);
    *reinterpret_cast<uint2*>(out_rot + (int64_t)m * F + col) = uo;
}

__global__ void conv1d_k4_mstep_silu_bf16_kernel(
    const __nv_bfloat16* __restrict__ qzab_packed,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ conv_buf_slot,
    __nv_bfloat16* __restrict__ conv_snap,
    __nv_bfloat16* __restrict__ y_out,
    int M,
    int C_qkv,
    int stride_qzab,
    int slot_idx,
    int n_gdn,
    bool save_snap
) {
    const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C_qkv) return;

    const __nv_bfloat16* ps = conv_buf_slot + c * 3;
    __nv_bfloat16 b0 = ps[0];
    __nv_bfloat16 b1 = ps[1];
    __nv_bfloat16 b2 = ps[2];

    const uint2 uw = __ldg(reinterpret_cast<const uint2*>(w_bf16 + c * 4));
    const __nv_bfloat162* bw2 = reinterpret_cast<const __nv_bfloat162*>(&uw);
    const float2 w01 = __bfloat1622float2(bw2[0]);
    const float2 w23 = __bfloat1622float2(bw2[1]);
    const float w0 = w01.x;
    const float w1 = w01.y;
    const float w2 = w23.x;
    const float w3 = w23.y;

    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16 bx = __ldg(qzab_packed + (int64_t)m * stride_qzab + c);
        const float s = __bfloat162float(b0) * w0
                      + __bfloat162float(b1) * w1
                      + __bfloat162float(b2) * w2
                      + __bfloat162float(bx) * w3;
        y_out[(int64_t)m * C_qkv + c] = __float2bfloat16(fast_silu(s));
        b0 = b1;
        b1 = b2;
        b2 = bx;
        if (save_snap && conv_snap != nullptr) {
            __nv_bfloat16* dst = conv_snap + (((int64_t)m * n_gdn + slot_idx) * C_qkv + c) * 3;
            dst[0] = b0;
            dst[1] = b1;
            dst[2] = b2;
        }
    }
    if (!save_snap) {
        __nv_bfloat16* dst = conv_buf_slot + c * 3;
        dst[0] = b0;
        dst[1] = b1;
        dst[2] = b2;
    }
}

__global__ void gdn_mstep_recurrent_snap_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ qzab_packed,
    const float* __restrict__ A_log_f32,
    const float* __restrict__ dt_bias_f32,
    float* __restrict__ gdn_buf_slot,
    float* __restrict__ gdn_snap,
    __nv_bfloat16* __restrict__ y_out,
    int M,
    int H_k,
    int H_v,
    int stride_qzab,
    int a_offset,
    int b_offset,
    int slot_idx,
    int n_gdn,
    bool save_snap,
    bool state_is_vk
) {
    const int hv = blockIdx.x;
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v_grp = ((int)blockIdx.y << 2) + warp_in_blk;
    if (hv >= H_v || v_grp >= 32) return;

    const int v_base = v_grp << 2;
    const int k_base = lane << 2;
    const int rep = H_v / H_k;
    const int hk = hv / rep;
    const int C_qkv = (2 * H_k + H_v) << 7;
    const int dk_total = H_k << 7;

    float* head_state = gdn_buf_slot + (int64_t)hv * 16384;
    float s[4][4];
    if (!state_is_vk) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f4 = *reinterpret_cast<const float4*>(head_state + (k_base + i) * 128 + v_base);
            s[i][0] = f4.x; s[i][1] = f4.y; s[i][2] = f4.z; s[i][3] = f4.w;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k_idx = k_base + i;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[i][j] = head_state[(v_base + j) * 128 + k_idx];
            }
        }
    }

    const float neg_A = -expf(A_log_f32[hv]);
    const float dt_b = dt_bias_f32[hv];

    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16* row_qkv = qkv_conv + (int64_t)m * C_qkv;
        const uint2 uq = __ldg(reinterpret_cast<const uint2*>(row_qkv + (hk << 7) + k_base));
        const uint2 uk = __ldg(reinterpret_cast<const uint2*>(row_qkv + dk_total + (hk << 7) + k_base));
        const __nv_bfloat162* bq2 = reinterpret_cast<const __nv_bfloat162*>(&uq);
        const __nv_bfloat162* bk2 = reinterpret_cast<const __nv_bfloat162*>(&uk);
        const float2 q01 = __bfloat1622float2(bq2[0]);
        const float2 q23 = __bfloat1622float2(bq2[1]);
        const float2 k01 = __bfloat1622float2(bk2[0]);
        const float2 k23 = __bfloat1622float2(bk2[1]);

        float qr[4] = {q01.x, q01.y, q23.x, q23.y};
        float kr[4] = {k01.x, k01.y, k23.x, k23.y};

        float sq = qr[0] * qr[0] + qr[1] * qr[1] + qr[2] * qr[2] + qr[3] * qr[3];
        float sk = kr[0] * kr[0] + kr[1] * kr[1] + kr[2] * kr[2] + kr[3] * kr[3];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            sk += __shfl_xor_sync(0xFFFFFFFFu, sk, off);
        }
        const float inv_q = rsqrtf(sq + 1e-6f) * 0.08838834764831845f;
        const float inv_k = rsqrtf(sk + 1e-6f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            qr[i] *= inv_q;
            kr[i] *= inv_k;
        }

        const uint2 uv = __ldg(reinterpret_cast<const uint2*>(row_qkv + 2 * dk_total + (hv << 7) + v_base));
        const __nv_bfloat162* bv2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const float2 v01 = __bfloat1622float2(bv2[0]);
        const float2 v23 = __bfloat1622float2(bv2[1]);
        const float vr[4] = {v01.x, v01.y, v23.x, v23.y};

        const __nv_bfloat16* row_qzab = qzab_packed + (int64_t)m * stride_qzab;
        const float a_val = __bfloat162float(__ldg(row_qzab + a_offset + hv));
        const float b_val = __bfloat162float(__ldg(row_qzab + b_offset + hv));
        const float g_exp = expf(neg_A * fast_softplus(a_val + dt_b));
        const float beta_m = 1.0f / (1.0f + expf(-b_val));

        float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[i][j] *= g_exp;
                kv[j] = fmaf(s[i][j], kr[i], kv[j]);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) kv[j] += __shfl_xor_sync(0xFFFFFFFFu, kv[j], off);
        }

        const float d0 = (vr[0] - kv[0]) * beta_m;
        const float d1 = (vr[1] - kv[1]) * beta_m;
        const float d2 = (vr[2] - kv[2]) * beta_m;
        const float d3 = (vr[3] - kv[3]) * beta_m;

        float* snap_hv = (save_snap && gdn_snap != nullptr)
            ? (gdn_snap + (((int64_t)m * n_gdn + slot_idx) * H_v + hv) * 16384)
            : nullptr;

        float yv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i][0] = fmaf(kr[i], d0, s[i][0]);
            s[i][1] = fmaf(kr[i], d1, s[i][1]);
            s[i][2] = fmaf(kr[i], d2, s[i][2]);
            s[i][3] = fmaf(kr[i], d3, s[i][3]);
            yv[0] = fmaf(s[i][0], qr[i], yv[0]);
            yv[1] = fmaf(s[i][1], qr[i], yv[1]);
            yv[2] = fmaf(s[i][2], qr[i], yv[2]);
            yv[3] = fmaf(s[i][3], qr[i], yv[3]);
            if (snap_hv != nullptr) {
                const int k_idx = k_base + i;
                if (!state_is_vk) {
                    *reinterpret_cast<float4*>(snap_hv + k_idx * 128 + v_base) = make_float4(s[i][0], s[i][1], s[i][2], s[i][3]);
                } else {
                    snap_hv[(v_base + 0) * 128 + k_idx] = s[i][0];
                    snap_hv[(v_base + 1) * 128 + k_idx] = s[i][1];
                    snap_hv[(v_base + 2) * 128 + k_idx] = s[i][2];
                    snap_hv[(v_base + 3) * 128 + k_idx] = s[i][3];
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) yv[j] += __shfl_xor_sync(0xFFFFFFFFu, yv[j], off);
        }
        if (lane == 0) {
            uint2 uo;
            __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
            bo2[0] = __floats2bfloat162_rn(yv[0], yv[1]);
            bo2[1] = __floats2bfloat162_rn(yv[2], yv[3]);
            *reinterpret_cast<uint2*>(y_out + ((int64_t)m * H_v + hv) * 128 + v_base) = uo;
        }
    }

    if (!save_snap) {
        if (!state_is_vk) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<float4*>(head_state + (k_base + i) * 128 + v_base) = make_float4(s[i][0], s[i][1], s[i][2], s[i][3]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k_idx = k_base + i;
                head_state[(v_base + 0) * 128 + k_idx] = s[i][0];
                head_state[(v_base + 1) * 128 + k_idx] = s[i][1];
                head_state[(v_base + 2) * 128 + k_idx] = s[i][2];
                head_state[(v_base + 3) * 128 + k_idx] = s[i][3];
            }
        }
    }
}

__global__ void gated_rmsnorm_rht128_bf16_kernel(
    const __nv_bfloat16* __restrict__ y_gdn,
    const __nv_bfloat16* __restrict__ qzab_packed,
    const float* __restrict__ norm_w_f32,
    const __nv_bfloat16* __restrict__ su_out,
    __nv_bfloat16* __restrict__ out_rot,
    int M,
    int H_v,
    int stride_qzab,
    int z_offset,
    float eps
) {
    const int warp_id = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= M * H_v) return;

    const int m = warp_id / H_v;
    const int hv = warp_id % H_v;
    const int col_d = lane << 2;
    const int col_hv = (hv << 7) + col_d;

    const uint2 uy = __ldg(reinterpret_cast<const uint2*>(y_gdn + (int64_t)m * (H_v << 7) + col_hv));
    const uint2 uz = __ldg(reinterpret_cast<const uint2*>(qzab_packed + (int64_t)m * stride_qzab + z_offset + col_hv));
    const uint2 us = __ldg(reinterpret_cast<const uint2*>(su_out + col_hv));
    const float4 uw = __ldg(reinterpret_cast<const float4*>(norm_w_f32 + col_d));

    const __nv_bfloat162* by2 = reinterpret_cast<const __nv_bfloat162*>(&uy);
    const __nv_bfloat162* bz2 = reinterpret_cast<const __nv_bfloat162*>(&uz);
    const __nv_bfloat162* bs2 = reinterpret_cast<const __nv_bfloat162*>(&us);
    const float2 y01 = __bfloat1622float2(by2[0]);
    const float2 y23 = __bfloat1622float2(by2[1]);
    const float2 z01 = __bfloat1622float2(bz2[0]);
    const float2 z23 = __bfloat1622float2(bz2[1]);
    const float2 s01 = __bfloat1622float2(bs2[0]);
    const float2 s23 = __bfloat1622float2(bs2[1]);

    float sq = y01.x * y01.x + y01.y * y01.y + y23.x * y23.x + y23.y * y23.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float v0 = __bfloat162float(__float2bfloat16(y01.x * inv_rms * uw.x * fast_silu(z01.x)));
    float v1 = __bfloat162float(__float2bfloat16(y01.y * inv_rms * uw.y * fast_silu(z01.y)));
    float v2 = __bfloat162float(__float2bfloat16(y23.x * inv_rms * uw.z * fast_silu(z23.x)));
    float v3 = __bfloat162float(__float2bfloat16(y23.y * inv_rms * uw.w * fast_silu(z23.y)));

    warp_fwht128_inplace(v0, v1, v2, v3, s01.x, s01.y, s23.x, s23.y, lane);

    uint2 uo;
    __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
    bo2[0] = __floats2bfloat162_rn(v0, v1);
    bo2[1] = __floats2bfloat162_rn(v2, v3);
    *reinterpret_cast<uint2*>(out_rot + (int64_t)m * (H_v << 7) + col_hv) = uo;
}

__global__ void attn_gate_rht128_bf16_kernel(
    const __nv_bfloat16* __restrict__ a_fa,
    const __nv_bfloat16* __restrict__ qkv_packed,
    const __nv_bfloat16* __restrict__ su_out,
    __nv_bfloat16* __restrict__ out_rot,
    int M,
    int n_q,
    int stride_qkv
) {
    const int blks_per_tok = n_q << 1;
    const int warp_id = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= M * blks_per_tok) return;

    const int m = warp_id / blks_per_tok;
    const int hb = warp_id % blks_per_tok;
    const int h = hb >> 1;
    const int half_idx = hb & 1;
    const int d_off = (half_idx << 7) + (lane << 2);
    const int out_col = (h << 8) + d_off;

    const uint2 ua = __ldg(reinterpret_cast<const uint2*>(a_fa + (int64_t)m * (n_q << 8) + out_col));
    const uint2 ug = __ldg(reinterpret_cast<const uint2*>(qkv_packed + (int64_t)m * stride_qkv + (h << 9) + 256 + d_off));
    const uint2 us = __ldg(reinterpret_cast<const uint2*>(su_out + out_col));

    const __nv_bfloat162* ba2 = reinterpret_cast<const __nv_bfloat162*>(&ua);
    const __nv_bfloat162* bg2 = reinterpret_cast<const __nv_bfloat162*>(&ug);
    const __nv_bfloat162* bs2 = reinterpret_cast<const __nv_bfloat162*>(&us);
    const float2 a01 = __bfloat1622float2(ba2[0]);
    const float2 a23 = __bfloat1622float2(ba2[1]);
    const float2 g01 = __bfloat1622float2(bg2[0]);
    const float2 g23 = __bfloat1622float2(bg2[1]);
    const float2 s01 = __bfloat1622float2(bs2[0]);
    const float2 s23 = __bfloat1622float2(bs2[1]);

    auto sig = [](float x) { return 1.0f / (1.0f + expf(-x)); };
    float v0 = __bfloat162float(__float2bfloat16(a01.x * sig(g01.x)));
    float v1 = __bfloat162float(__float2bfloat16(a01.y * sig(g01.y)));
    float v2 = __bfloat162float(__float2bfloat16(a23.x * sig(g23.x)));
    float v3 = __bfloat162float(__float2bfloat16(a23.y * sig(g23.y)));

    warp_fwht128_inplace(v0, v1, v2, v3, s01.x, s01.y, s23.x, s23.y, lane);

    uint2 uo;
    __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
    bo2[0] = __floats2bfloat162_rn(v0, v1);
    bo2[1] = __floats2bfloat162_rn(v2, v3);
    *reinterpret_cast<uint2*>(out_rot + (int64_t)m * (n_q << 8) + out_col) = uo;
}

// ============================================================================
// 10-12. CUDA-Graph-Safe One-Shot NVSwitch P2P AllReduce (+ Fused Residual + RMSNorm + RHT128)
//        MODE 0: Pure AllReduce -> out_h
//        MODE 1: AllReduce + Residual -> out_h, AND GemmaRMSNorm + 128-pt RHT -> out_rot (1 kernel!)
//        MODE 2: AllReduce + Residual -> out_h, AND Final GemmaRMSNorm -> out_rot (no RHT)
// ============================================================================
template <int MODE, int WORLD_SIZE>
__global__ void p2p_allreduce_fused_bf16_kernel(
    const __nv_bfloat16* __restrict__ partial_in,  // [M, K]
    const __nv_bfloat16* __restrict__ residual_in, // [M, K] (MODE 1/2)
    const __nv_bfloat16* __restrict__ norm_w,      // [K]    (MODE 1/2)
    const __nv_bfloat16* __restrict__ su,          // [K]    (MODE 1)
    __nv_bfloat16* __restrict__ out_h,             // [M, K]
    __nv_bfloat16* __restrict__ out_rot,           // [M, K] (MODE 1/2)
    const int64_t* __restrict__ peer_buf_ptrs,     // [WORLD_SIZE] -> bf16[2, P2P_MAX_M, K]
    const int64_t* __restrict__ peer_sig_ptrs,     // [WORLD_SIZE] -> u64[2, P2P_MAX_M, P2P_MAX_TP]
    uint64_t* __restrict__ d_step,                 // [P2P_MAX_M]
    int my_rank,
    int K,
    float eps
) {
    __shared__ float s_warp_sq[20];
    __shared__ float s_inv_rms;

    const int m = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blks = K >> 7;  // 40 for K=5120 -> 2 iters per warp across 20 warps (640 threads)

    const uint64_t step = d_step[m];
    const int phase = (int)(step & 1ULL);
    const int64_t buf_off = ((int64_t)phase * P2P_MAX_M + m) * K;
    const int sig_base = (phase * P2P_MAX_M + m) * P2P_MAX_TP;

    // 1. Publish local partial into my IPC ping-pong buffer as packed 16-byte uint4 (col0+col1 per thread!)
    //    AND cache in registers (no self-readback + 50% fewer remote NVLink transactions!)
    uint4* my_buf_u4 = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(peer_buf_ptrs[my_rank]) + buf_off);
    const __nv_bfloat16* p_row = partial_in + (int64_t)m * K;
    const int col0 = (warp_id << 7) + (lane << 2);
    const int col1 = ((warp_id + 20) << 7) + (lane << 2);
    const uint2 my_u0 = *reinterpret_cast<const uint2*>(p_row + col0);
    const uint2 my_u1 = *reinterpret_cast<const uint2*>(p_row + col1);
    const uint4 my_u4 = make_uint4(my_u0.x, my_u0.y, my_u1.x, my_u1.y);
    my_buf_u4[threadIdx.x] = my_u4;

    // 2. System-scope release signal to remote peers + acquire spin-wait (skip self!)
    __syncthreads();
    if (threadIdx.x < WORLD_SIZE && (int)threadIdx.x != my_rank) {
        uint64_t* dst_sig = reinterpret_cast<uint64_t*>(peer_sig_ptrs[threadIdx.x]) + sig_base + my_rank;
        st_release_sys_u64(dst_sig, step);
    }
    if (threadIdx.x < WORLD_SIZE && (int)threadIdx.x != my_rank) {
        const uint64_t* my_sig = reinterpret_cast<const uint64_t*>(peer_sig_ptrs[my_rank]) + sig_base + threadIdx.x;
        while (ld_acquire_sys_u64(my_sig) < step) {
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        d_step[m] = step + 1ULL;
    }

    // 3. Issue ALL remote 16-byte NVLink loads concurrently (7 loads total instead of 14!)
    uint4 u4_arr[WORLD_SIZE];
    #pragma unroll
    for (int p = 0; p < WORLD_SIZE; ++p) {
        if (p == my_rank) {
            u4_arr[p] = my_u4;
        } else {
            const uint4* peer_u4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(peer_buf_ptrs[p]) + buf_off
            );
            u4_arr[p] = ld_cv_u4(peer_u4 + threadIdx.x);
        }
    }

    // 4. Deterministic order (0 .. WORLD_SIZE-1) FP32 reduction (+ optional residual & RMSNorm)
    float vals[2][4];
    float local_sq = 0.0f;
    __nv_bfloat16* h_row = out_h + (int64_t)m * K;
    const __nv_bfloat16* r_row = (MODE != 0 && MODE != 3) ? (residual_in + (int64_t)m * K) : nullptr;

    const int cols[2] = {col0, col1};
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int col = cols[iter];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int p = 0; p < WORLD_SIZE; ++p) {
            const uint2 up = (iter == 0) ? make_uint2(u4_arr[p].x, u4_arr[p].y) : make_uint2(u4_arr[p].z, u4_arr[p].w);
            const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&up);
            const float2 f01 = __bfloat1622float2(bp2[0]);
            const float2 f23 = __bfloat1622float2(bp2[1]);
            a0 += f01.x; a1 += f01.y; a2 += f23.x; a3 += f23.y;
        }
        const __nv_bfloat162 s01 = __floats2bfloat162_rn(a0, a1);
        const __nv_bfloat162 s23 = __floats2bfloat162_rn(a2, a3);
        if constexpr (MODE == 0) {
            uint2 uo;
            __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
            bo2[0] = s01;
            bo2[1] = s23;
            *reinterpret_cast<uint2*>(h_row + col) = uo;
        } else if constexpr (MODE == 3) {
            uint2 uh;
            __nv_bfloat162* bh2 = reinterpret_cast<__nv_bfloat162*>(&uh);
            bh2[0] = s01;
            bh2[1] = s23;
            *reinterpret_cast<uint2*>(h_row + col) = uh;

            const float2 h01 = __bfloat1622float2(s01);
            const float2 h23 = __bfloat1622float2(s23);
            vals[iter][0] = h01.x;
            vals[iter][1] = h01.y;
            vals[iter][2] = h23.x;
            vals[iter][3] = h23.y;
            local_sq += h01.x * h01.x + h01.y * h01.y + h23.x * h23.x + h23.y * h23.y;
        } else {
            const uint2 ur = __ldg(reinterpret_cast<const uint2*>(r_row + col));
            const __nv_bfloat162* br2 = reinterpret_cast<const __nv_bfloat162*>(&ur);
            const float2 r01 = __bfloat1622float2(br2[0]);
            const float2 r23 = __bfloat1622float2(br2[1]);
            const float2 p01 = __bfloat1622float2(s01);
            const float2 p23 = __bfloat1622float2(s23);

            const __nv_bfloat162 h01_b = __floats2bfloat162_rn(r01.x + p01.x, r01.y + p01.y);
            const __nv_bfloat162 h23_b = __floats2bfloat162_rn(r23.x + p23.x, r23.y + p23.y);
            uint2 uh;
            __nv_bfloat162* bh2 = reinterpret_cast<__nv_bfloat162*>(&uh);
            bh2[0] = h01_b;
            bh2[1] = h23_b;
            *reinterpret_cast<uint2*>(h_row + col) = uh;

            const float2 h01 = __bfloat1622float2(h01_b);
            const float2 h23 = __bfloat1622float2(h23_b);
            vals[iter][0] = h01.x;
            vals[iter][1] = h01.y;
            vals[iter][2] = h23.x;
            vals[iter][3] = h23.y;
            local_sq += h01.x * h01.x + h01.y * h01.y + h23.x * h23.x + h23.y * h23.y;
        }
    }

    if constexpr (MODE != 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, offset);
        }
        if (lane == 0) s_warp_sq[warp_id] = local_sq;
        __syncthreads();

        if (warp_id == 0) {
            float w_sq = (lane < 20) ? s_warp_sq[lane] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                w_sq += __shfl_down_sync(0xFFFFFFFFu, w_sq, offset);
            }
            if (lane == 0) s_inv_rms = rsqrtf(w_sq / (float)K + eps);
        }
        __syncthreads();

        const float inv_rms = s_inv_rms;
        __nv_bfloat16* rot_row = out_rot + (int64_t)m * K;
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int col = cols[iter];
            const uint2 uw = __ldg(reinterpret_cast<const uint2*>(norm_w + col));
            const __nv_bfloat162* bw2 = reinterpret_cast<const __nv_bfloat162*>(&uw);
            const float2 w01 = __bfloat1622float2(bw2[0]);
            const float2 w23 = __bfloat1622float2(bw2[1]);

            float v0 = __bfloat162float(__float2bfloat16(vals[iter][0] * inv_rms * (1.0f + w01.x)));
            float v1 = __bfloat162float(__float2bfloat16(vals[iter][1] * inv_rms * (1.0f + w01.y)));
            float v2 = __bfloat162float(__float2bfloat16(vals[iter][2] * inv_rms * (1.0f + w23.x)));
            float v3 = __bfloat162float(__float2bfloat16(vals[iter][3] * inv_rms * (1.0f + w23.y)));

            if constexpr (MODE == 1) {
                const uint2 us = __ldg(reinterpret_cast<const uint2*>(su + col));
                const __nv_bfloat162* bs2 = reinterpret_cast<const __nv_bfloat162*>(&us);
                const float2 s01 = __bfloat1622float2(bs2[0]);
                const float2 s23 = __bfloat1622float2(bs2[1]);
                warp_fwht128_inplace(v0, v1, v2, v3, s01.x, s01.y, s23.x, s23.y, lane);
            }

            uint2 uo;
            __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
            bo2[0] = __floats2bfloat162_rn(v0, v1);
            bo2[1] = __floats2bfloat162_rn(v2, v3);
            *reinterpret_cast<uint2*>(rot_row + col) = uo;
        }
    }
}

// ============================================================================
// 13. CUDA-Graph-Safe One-Shot NVSwitch P2P Global Argmax across `WORLD_SIZE`
//     Input: loc_vals [M] fp32, loc_idxs [M] int64 -> Output: global_idxs [M] int64
// ============================================================================
struct ArgmaxPair {
    float val;
    int32_t idx;
};

template <int WORLD_SIZE>
__global__ void p2p_argmax_m_i64_kernel(
    const float* __restrict__ loc_vals,
    const int64_t* __restrict__ loc_idxs,
    int64_t* __restrict__ out_idxs,
    const int64_t* __restrict__ peer_arg_ptrs, // [WORLD_SIZE] -> ArgmaxPair[2, P2P_MAX_M]
    const int64_t* __restrict__ peer_sig_ptrs, // [WORLD_SIZE] -> u64[2, P2P_MAX_M, P2P_MAX_TP]
    uint64_t* __restrict__ d_step,             // [P2P_MAX_M]
    int my_rank,
    int32_t vocab_offset,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;

    const uint64_t step = d_step[m];
    const int phase = (int)(step & 1ULL);
    const int arg_off = phase * P2P_MAX_M + m;
    const int sig_base = (phase * P2P_MAX_M + m) * P2P_MAX_TP;

    if (tid == 0) {
        ArgmaxPair* my_arg = reinterpret_cast<ArgmaxPair*>(peer_arg_ptrs[my_rank]) + arg_off;
        my_arg->val = loc_vals[m];
        my_arg->idx = (int32_t)loc_idxs[m] + vocab_offset;
    }
    __syncthreads();

    if (tid < WORLD_SIZE) {
        uint64_t* dst_sig = reinterpret_cast<uint64_t*>(peer_sig_ptrs[tid]) + sig_base + my_rank;
        st_release_sys_u64(dst_sig, step);
    }
    if (tid < WORLD_SIZE) {
        const uint64_t* my_sig = reinterpret_cast<const uint64_t*>(peer_sig_ptrs[my_rank]) + sig_base + tid;
        while (ld_acquire_sys_u64(my_sig) < step) {
        }
    }
    __syncthreads();

    if (tid == 0) {
        float best_v = -1e38f;
        int32_t best_i = 0;
        #pragma unroll
        for (int p = 0; p < WORLD_SIZE; ++p) {
            const uint64_t raw = ld_cv_u64(reinterpret_cast<const ArgmaxPair*>(peer_arg_ptrs[p]) + arg_off);
            ArgmaxPair ap;
            static_assert(sizeof(ArgmaxPair) == sizeof(uint64_t), "ArgmaxPair must be 8 bytes");
            memcpy(&ap, &raw, sizeof(uint64_t));
            if (p == 0 || ap.val > best_v) {
                best_v = ap.val;
                best_i = ap.idx;
            }
        }
        out_idxs[m] = (int64_t)best_i;
        d_step[m] = step + 1ULL;
    }
}

// ============================================================================
// 14. Round-2 Super-Kernels (TP=8 GQA Shared-KV Split-KV, Fused DP4A INT8 LM+Argmax,
//     Fused MTP NormSlice / AttnGate / SwiGLU, 1-Kernel Decode Step Prep)
// ============================================================================
__global__ void gqa_kv_append_d256_vec_kernel(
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
    const int lane = threadIdx.x; // 0..31 -> 8 bf16 (16B uint4) per lane
    if (m >= M || hkv >= N_KV || lane >= 32) return;
    const int dst_s = cache_seqlens[0] + m;
    if (dst_s >= 0 && dst_s < max_seq) {
        const int64_t dst_off = (((int64_t)dst_s * N_KV + hkv) << 8) + (lane << 3);
        const int64_t src_off = (((int64_t)m * N_KV + hkv) << 8) + (lane << 3);
        *reinterpret_cast<uint4*>(k_cache + dst_off) = *reinterpret_cast<const uint4*>(k_new + src_off);
        *reinterpret_cast<uint4*>(v_cache + dst_off) = *reinterpret_cast<const uint4*>(v_new + src_off);
    }
}

template <int G, int NUM_SPLITS>
__global__ void gqa_shared_kv_part_d256_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,   // [1, M, N_KV*G, 256]
    const __nv_bfloat16* __restrict__ k_cache, // [1, MAX_S, N_KV, 256]
    const __nv_bfloat16* __restrict__ v_cache, // [1, MAX_S, N_KV, 256]
    const int32_t* __restrict__ cache_seqlens, // [1]
    float* __restrict__ part_m,                // [M * N_Q * NUM_SPLITS]
    float* __restrict__ part_l,                // [M * N_Q * NUM_SPLITS]
    float* __restrict__ part_out,              // [M * N_Q * NUM_SPLITS * 256]
    int M,
    int N_KV,
    int max_seq,
    bool causal
) {
    const int hkv = blockIdx.x;
    const int m = blockIdx.y;
    const int sp = blockIdx.z;
    const int N_Q = N_KV * G;
    if (hkv >= N_KV || m >= M || sp >= NUM_SPLITS) return;

    const int L_prev = cache_seqlens[0];
    int S_len = causal ? (L_prev + m + 1) : (L_prev + M);
    if (S_len > max_seq) S_len = max_seq;

    const int chunk = (S_len > 0) ? ((S_len + NUM_SPLITS - 1) / NUM_SPLITS) : 0;
    const int s_begin = sp * chunk;
    const int s_end = (s_begin + chunk < S_len) ? (s_begin + chunk) : S_len;

    if (S_len <= 0 || s_begin >= s_end) {
        if (threadIdx.x < G) {
            const int hq = hkv * G + threadIdx.x;
            const int p_idx = (m * N_Q + hq) * NUM_SPLITS + sp;
            part_m[p_idx] = -1e30f;
            part_l[p_idx] = 0.0f;
        }
        return;
    }

    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;     // 0..31
    const int d_base = lane << 3;          // 0, 8, ..., 248

    constexpr float scale = 0.0625f; // 1 / sqrt(256)
    float q_r[G][8];
    float m_i[G];
    float l_i[G];
    float acc[G][8];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const int hq = hkv * G + g;
        const uint4 q_u4 = __ldg(reinterpret_cast<const uint4*>(q_ptr + (((int64_t)m * N_Q + hq) << 8) + d_base));
        const __nv_bfloat162* qb2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(qb2[i]);
            q_r[g][2 * i] = f.x * scale;
            q_r[g][2 * i + 1] = f.y * scale;
        }
        m_i[g] = -1e30f;
        l_i[g] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    }

    for (int s = s_begin + warp_id; s < s_end; s += 4) {
        const int64_t kv_off = (((int64_t)s * N_KV + hkv) << 8) + d_base;
        const uint4 k_u4 = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off));
        const uint4 v_u4 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off));
        const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&k_u4);
        const __nv_bfloat162* vb2 = reinterpret_cast<const __nv_bfloat162*>(&v_u4);

        float kf[8], vf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fk = __bfloat1622float2(kb2[i]);
            const float2 fv = __bfloat1622float2(vb2[i]);
            kf[2 * i] = fk.x; kf[2 * i + 1] = fk.y;
            vf[2 * i] = fv.x; vf[2 * i + 1] = fv.y;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q_r[g][i], kf[i], dot);
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
            const float m_new = fmaxf(m_i[g], dot);
            const float alpha = expf(m_i[g] - m_new);
            const float p = expf(dot - m_new);
            l_i[g] = l_i[g] * alpha + p;
            m_i[g] = m_new;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(p, vf[i], acc[g][i] * alpha);
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];

    #pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane == 0) {
            s_m[warp_id] = m_i[g];
            s_l[warp_id] = l_i[g];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_acc[warp_id][d_base + i] = acc[g][i];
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
        const int hq = hkv * G + g;
        const int p_idx = (m * N_Q + hq) * NUM_SPLITS + sp;
        if (threadIdx.x == 0) {
            part_m[p_idx] = m_blk;
            part_l[p_idx] = l_blk;
        }
        float* dst_out = part_out + ((int64_t)p_idx << 8);
        for (int d = threadIdx.x; d < 256; d += 128) {
            dst_out[d] = s_acc[0][d] * ws_arr[0]
                       + s_acc[1][d] * ws_arr[1]
                       + s_acc[2][d] * ws_arr[2]
                       + s_acc[3][d] * ws_arr[3];
        }
        if (g + 1 < G) __syncthreads();
    }
}

template <int NUM_SPLITS>
__global__ void gqa_shared_kv_reduce_d256_bf16_kernel(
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

// Fused INT8 DP4A Activation Quantizer + GEMV + Local Block Argmax for `M=1` Draft LM Head
__global__ void quant_x_bf16_to_i8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [K]
    int8_t* __restrict__ x_i8,                // [K]
    float* __restrict__ x_scale,              // [1]
    int K
) {
    __shared__ float s_wmax[8];
    __shared__ float s_inv_sc;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float amax = 0.0f;
    for (int c = tid * 4; c < K; c += 256 * 4) {
        const uint2 ux = __ldg(reinterpret_cast<const uint2*>(x_bf16 + c));
        const __nv_bfloat162* bx2 = reinterpret_cast<const __nv_bfloat162*>(&ux);
        const float2 f01 = __bfloat1622float2(bx2[0]);
        const float2 f23 = __bfloat1622float2(bx2[1]);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, off));
    if (lane == 0) s_wmax[warp_id] = amax;
    __syncthreads();
    if (warp_id == 0) {
        float w = (lane < 8) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w = fmaxf(w, __shfl_down_sync(0xFFFFFFFFu, w, off));
        if (lane == 0) {
            const float sc = fmaxf(w / 127.0f, 1e-8f);
            x_scale[0] = sc;
            s_inv_sc = 1.0f / sc;
        }
    }
    __syncthreads();
    const float inv_sc = s_inv_sc;
    for (int c = tid * 4; c < K; c += 256 * 4) {
        const uint2 ux = __ldg(reinterpret_cast<const uint2*>(x_bf16 + c));
        const __nv_bfloat162* bx2 = reinterpret_cast<const __nv_bfloat162*>(&ux);
        const float2 f01 = __bfloat1622float2(bx2[0]);
        const float2 f23 = __bfloat1622float2(bx2[1]);
        int8_t q0 = (int8_t)fmaxf(-127.0f, fminf(127.0f, rintf(f01.x * inv_sc)));
        int8_t q1 = (int8_t)fmaxf(-127.0f, fminf(127.0f, rintf(f01.y * inv_sc)));
        int8_t q2 = (int8_t)fmaxf(-127.0f, fminf(127.0f, rintf(f23.x * inv_sc)));
        int8_t q3 = (int8_t)fmaxf(-127.0f, fminf(127.0f, rintf(f23.y * inv_sc)));
        uint32_t packed = ((uint32_t)(uint8_t)q0)
                        | ((uint32_t)(uint8_t)q1 << 8)
                        | ((uint32_t)(uint8_t)q2 << 16)
                        | ((uint32_t)(uint8_t)q3 << 24);
        *reinterpret_cast<uint32_t*>(x_i8 + c) = packed;
    }
}

__global__ void i8_dp4a_gemv_blk_argmax_kernel(
    const int8_t* __restrict__ x_i8,          // [K]
    const float* __restrict__ x_scale,        // [1]
    const int8_t* __restrict__ w_i8,          // [N, K]
    const float* __restrict__ row_scale,      // [N]
    float* __restrict__ blk_val,              // [n_blks]
    int32_t* __restrict__ blk_idx,            // [n_blks]
    int64_t N,
    int64_t K
) {
    __shared__ float s_val[16];
    __shared__ int32_t s_idx[16];

    const int hw = threadIdx.x >> 4;
    const int hlane = threadIdx.x & 15;
    const int64_t row = ((int64_t)blockIdx.x << 4) + hw;

    int32_t acc = 0;
    if (row < N) {
        const int8_t* w_row = w_i8 + row * K;
        const int64_t base = (int64_t)hlane << 4;
        for (int64_t c = 0; c < K; c += 256) {
            const int64_t col = c + base;
            if (col >= K) break;
            const int4 qw = __ldg(reinterpret_cast<const int4*>(w_row + col));
            const int4 qx = __ldg(reinterpret_cast<const int4*>(x_i8 + col));
            acc = __dp4a(qw.x, qx.x, acc);
            acc = __dp4a(qw.y, qx.y, acc);
            acc = __dp4a(qw.z, qx.z, acc);
            acc = __dp4a(qw.w, qx.w, acc);
        }
    }

    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }

    if (hlane == 0) {
        if (row < N) {
            s_val[hw] = (float)acc * __ldg(row_scale + row) * x_scale[0];
            s_idx[hw] = (int32_t)row;
        } else {
            s_val[hw] = -1e30f;
            s_idx[hw] = 0;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = s_val[0];
        int32_t bi = s_idx[0];
        #pragma unroll
        for (int r = 1; r < 16; ++r) {
            if (s_val[r] > bv) {
                bv = s_val[r];
                bi = s_idx[r];
            }
        }
        blk_val[blockIdx.x] = bv;
        blk_idx[blockIdx.x] = bi;
    }
}

__global__ void blk_argmax_finalize_kernel(
    const float* __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    float* __restrict__ out_val,
    int64_t* __restrict__ out_idx,
    int n_blks
) {
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float bv = -1e30f;
    int32_t bi = 0;
    for (int b = tid; b < n_blks; b += 256) {
        const float v = blk_val[b];
        const int32_t idx = blk_idx[b];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        s_v[warp_id] = bv;
        s_i[warp_id] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = s_v[0];
        int32_t fi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) {
                fv = s_v[w];
                fi = s_i[w];
            }
        }
        out_val[0] = fv;
        out_idx[0] = (int64_t)fi;
    }
}

// Fused GemmaRMSNorm + Contiguous Slice [col_off : col_off + col_w] (for MTP pre_fc_norm!)
__global__ void gemma_rmsnorm_slice_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,    // [M, K]
    const __nv_bfloat16* __restrict__ norm_w, // [K]
    __nv_bfloat16* __restrict__ out_slice,    // [M, col_w]
    int K,
    int col_off,
    int col_w,
    float eps
) {
    __shared__ float s_warp_sq[20];
    __shared__ float s_inv_rms;
    const int m = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col0 = (warp_id << 7) + (lane << 2);
    const int col1 = ((warp_id + 20) << 7) + (lane << 2);
    const __nv_bfloat16* x_row = inp + (int64_t)m * K;

    const uint2 u0 = __ldg(reinterpret_cast<const uint2*>(x_row + col0));
    const uint2 u1 = __ldg(reinterpret_cast<const uint2*>(x_row + col1));
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    const float2 f00 = __bfloat1622float2(b0[0]);
    const float2 f01 = __bfloat1622float2(b0[1]);
    const float2 f10 = __bfloat1622float2(b1[0]);
    const float2 f11 = __bfloat1622float2(b1[1]);

    float sq = f00.x * f00.x + f00.y * f00.y + f01.x * f01.x + f01.y * f01.y
             + f10.x * f10.x + f10.y * f10.y + f11.x * f11.x + f11.y * f11.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_warp_sq[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float w = (lane < 20) ? s_warp_sq[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) w += __shfl_down_sync(0xFFFFFFFFu, w, off);
        if (lane == 0) s_inv_rms = rsqrtf(w / (float)K + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    __nv_bfloat16* out_row = out_slice + (int64_t)m * col_w;
    auto write_if_in = [&](int col, float2 fa, float2 fb) {
        if (col >= col_off && col < col_off + col_w) {
            const uint2 uw = __ldg(reinterpret_cast<const uint2*>(norm_w + col));
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&uw);
            const float2 w0 = __bfloat1622float2(bw[0]);
            const float2 w1 = __bfloat1622float2(bw[1]);
            uint2 uo;
            __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo);
            bo[0] = __floats2bfloat162_rn(fa.x * inv_rms * (1.0f + w0.x), fa.y * inv_rms * (1.0f + w0.y));
            bo[1] = __floats2bfloat162_rn(fb.x * inv_rms * (1.0f + w1.x), fb.y * inv_rms * (1.0f + w1.y));
            *reinterpret_cast<uint2*>(out_row + (col - col_off)) = uo;
        }
    };
    write_if_in(col0, f00, f01);
    write_if_in(col1, f10, f11);
}

// Fused MTP Attn Gate (no RHT): out[m, h, d] = a_fa[m, h, d] * sigmoid(qkv[m, h*512 + 256 + d])
__global__ void attn_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ a_fa,
    const __nv_bfloat16* __restrict__ qkv_packed,
    __nv_bfloat16* __restrict__ out_bf16,
    int M,
    int n_q,
    int stride_qkv
) {
    const int idx = ((int)blockIdx.x * blockDim.x + threadIdx.x);
    const int total_vecs = M * n_q * 64;
    if (idx >= total_vecs) return;
    const int d4 = (idx & 63) << 2;
    const int mh = idx >> 6;
    const int m = mh / n_q;
    const int h = mh % n_q;
    const int out_col = (h << 8) + d4;

    const uint2 ua = __ldg(reinterpret_cast<const uint2*>(a_fa + (int64_t)m * (n_q << 8) + out_col));
    const uint2 ug = __ldg(reinterpret_cast<const uint2*>(qkv_packed + (int64_t)m * stride_qkv + (h << 9) + 256 + d4));
    const __nv_bfloat162* ba2 = reinterpret_cast<const __nv_bfloat162*>(&ua);
    const __nv_bfloat162* bg2 = reinterpret_cast<const __nv_bfloat162*>(&ug);
    const float2 a01 = __bfloat1622float2(ba2[0]);
    const float2 a23 = __bfloat1622float2(ba2[1]);
    const float2 g01 = __bfloat1622float2(bg2[0]);
    const float2 g23 = __bfloat1622float2(bg2[1]);
    auto sig = [](float x) { return 1.0f / (1.0f + expf(-x)); };
    uint2 uo;
    __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
    bo2[0] = __floats2bfloat162_rn(a01.x * sig(g01.x), a01.y * sig(g01.y));
    bo2[1] = __floats2bfloat162_rn(a23.x * sig(g23.x), a23.y * sig(g23.y));
    *reinterpret_cast<uint2*>(out_bf16 + (int64_t)m * (n_q << 8) + out_col) = uo;
}

// Fused MTP SwiGLU (no RHT, zero contiguous copy!): out[m, f] = silu(gu[m, f]) * gu[m, F + f]
__global__ void swiglu_packed_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu_packed,
    __nv_bfloat16* __restrict__ out_bf16,
    int M,
    int F
) {
    const int idx = ((int)blockIdx.x * blockDim.x + threadIdx.x);
    const int F4 = F >> 2;
    if (idx >= M * F4) return;
    const int m = idx / F4;
    const int col = (idx % F4) << 2;
    const __nv_bfloat16* row_gu = gu_packed + (int64_t)m * (2 * F);
    const uint2 ug = __ldg(reinterpret_cast<const uint2*>(row_gu + col));
    const uint2 uu = __ldg(reinterpret_cast<const uint2*>(row_gu + F + col));
    const __nv_bfloat162* bg2 = reinterpret_cast<const __nv_bfloat162*>(&ug);
    const __nv_bfloat162* bu2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
    const float2 g01 = __bfloat1622float2(bg2[0]);
    const float2 g23 = __bfloat1622float2(bg2[1]);
    const float2 u01 = __bfloat1622float2(bu2[0]);
    const float2 u23 = __bfloat1622float2(bu2[1]);
    uint2 uo;
    __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
    bo2[0] = __floats2bfloat162_rn(fast_silu(g01.x) * u01.x, fast_silu(g01.y) * u01.y);
    bo2[1] = __floats2bfloat162_rn(fast_silu(g23.x) * u23.x, fast_silu(g23.y) * u23.y);
    *reinterpret_cast<uint2*>(out_bf16 + (int64_t)m * F + col) = uo;
}

// 1-Kernel Speculative Next-Step Buffer Prep (replaces 14 eager PyTorch fills/adds/copies!)
__global__ void prep_spec_step_kernel(
    int32_t* __restrict__ draft_mtp_len_i32,
    int64_t* __restrict__ draft_self_mrope_buf, // [8]
    int64_t* __restrict__ verify_in_toks_buf,   // [M]
    int64_t* __restrict__ verify_mrope_vec_buf, // [M]
    int32_t* __restrict__ verify_kv_len_i32,
    int64_t* __restrict__ draft_p_toks_buf,     // [M]
    __nv_bfloat16* __restrict__ draft_p_hiddens_buf, // [M, 5120]
    float* __restrict__ draft_p_cos_buf,        // [M, 32]
    float* __restrict__ draft_p_sin_buf,        // [M, 32]
    const __nv_bfloat16* __restrict__ verify_hidden_buf, // [M, 5120]
    const float* __restrict__ cos_table,        // [MAX_S, 32]
    const float* __restrict__ sin_table,        // [MAX_S, 32]
    int32_t cur_len,
    int32_t cur_mrope,
    int32_t mtp_len,
    int32_t prev_mrope,
    int32_t p_len,
    int32_t M_w,
    int64_t t_cur,
    int64_t tok0, int64_t tok1, int64_t tok2, int64_t tok3,
    int64_t tok4, int64_t tok5, int64_t tok6, int64_t tok7,
    bool copy_pending
) {
    const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) {
        draft_mtp_len_i32[0] = mtp_len;
        verify_kv_len_i32[0] = cur_len;
        verify_in_toks_buf[0] = t_cur;
    }
    if (tid < 8) {
        draft_self_mrope_buf[tid] = (int64_t)(cur_mrope + tid);
    }
    if (tid < M_w) {
        verify_mrope_vec_buf[tid] = (int64_t)(cur_mrope + tid);
    }
    if (copy_pending) {
        if (tid < p_len) {
            const int64_t toks[8] = {tok0, tok1, tok2, tok3, tok4, tok5, tok6, tok7};
            draft_p_toks_buf[tid] = toks[tid];
        }
        if (tid < p_len * 32) {
            const int p = tid >> 5;
            const int d = tid & 31;
            const int src_row = prev_mrope + p;
            draft_p_cos_buf[tid] = cos_table[(int64_t)src_row * 32 + d];
            draft_p_sin_buf[tid] = sin_table[(int64_t)src_row * 32 + d];
        }
        const int total_u4 = p_len * 640;
        const int stride = (int)gridDim.x * blockDim.x;
        for (int u = tid; u < total_u4; u += stride) {
            reinterpret_cast<uint4*>(draft_p_hiddens_buf)[u] = reinterpret_cast<const uint4*>(verify_hidden_buf)[u];
        }
    }
}

// ============================================================================
// IPC Setup & Host Wrappers
// ============================================================================
bool enable_peer_access(int peer_dev) {
    int cur = 0;
    cudaGetDevice(&cur);
    if (cur == peer_dev) return true;
    int can = 0;
    cudaDeviceCanAccessPeer(&can, cur, peer_dev);
    if (!can) return false;
    cudaError_t err = cudaDeviceEnablePeerAccess(peer_dev, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        return true;
    }
    return err == cudaSuccess;
}

std::tuple<int64_t, std::vector<uint8_t>> alloc_ipc_buffer(int64_t nbytes) {
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, (size_t)nbytes);
    TORCH_CHECK(err == cudaSuccess, "cudaMalloc for IPC buffer failed: ", cudaGetErrorString(err));
    err = cudaMemset(ptr, 0, (size_t)nbytes);
    TORCH_CHECK(err == cudaSuccess, "cudaMemset for IPC buffer failed: ", cudaGetErrorString(err));
    cudaIpcMemHandle_t h;
    err = cudaIpcGetMemHandle(&h, ptr);
    TORCH_CHECK(err == cudaSuccess, "cudaIpcGetMemHandle failed: ", cudaGetErrorString(err));
    std::vector<uint8_t> out(sizeof(cudaIpcMemHandle_t));
    std::memcpy(out.data(), &h, sizeof(cudaIpcMemHandle_t));
    return std::make_tuple(reinterpret_cast<int64_t>(ptr), out);
}

void free_ipc_buffer(int64_t ptr_i64) {
    if (ptr_i64 == 0) return;
    cudaFree(reinterpret_cast<void*>(ptr_i64));
}

std::vector<uint8_t> get_ipc_handle(torch::Tensor t) {
    const c10::cuda::CUDAGuard guard(t.device());
    cudaIpcMemHandle_t h;
    cudaError_t err = cudaIpcGetMemHandle(&h, t.data_ptr());
    TORCH_CHECK(err == cudaSuccess, "cudaIpcGetMemHandle failed: ", cudaGetErrorString(err));
    std::vector<uint8_t> out(sizeof(cudaIpcMemHandle_t));
    std::memcpy(out.data(), &h, sizeof(cudaIpcMemHandle_t));
    return out;
}

int64_t open_ipc_handle(std::vector<uint8_t> h_bytes) {
    TORCH_CHECK(h_bytes.size() == sizeof(cudaIpcMemHandle_t), "Invalid IPC handle size");
    cudaIpcMemHandle_t h;
    std::memcpy(&h, h_bytes.data(), sizeof(cudaIpcMemHandle_t));
    void* ptr = nullptr;
    cudaError_t err = cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess);
    TORCH_CHECK(err == cudaSuccess, "cudaIpcOpenMemHandle failed: ", cudaGetErrorString(err));
    return reinterpret_cast<int64_t>(ptr);
}

void close_ipc_handle(int64_t ptr_i64) {
    if (ptr_i64 == 0) return;
    cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr_i64));
}

torch::Tensor gemma_rmsnorm_rht128_bf16(torch::Tensor inp, torch::Tensor norm_w, torch::Tensor su, double eps) {
    const c10::cuda::CUDAGuard guard(inp.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int K = (int)inp.size(-1);
    const int M = (int)(inp.numel() / K);
    auto out = torch::empty_like(inp);
    gemma_rmsnorm_rht128_bf16_kernel<<<M, 640, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(su.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        K, (float)eps
    );
    return out;
}

torch::Tensor c8_g128_u2_splitk4_gemv_bf16(
    torch::Tensor x_rot, torch::Tensor c8, torch::Tensor scale_fp16,
    torch::Tensor lut, torch::Tensor scratch_f32, int bits
) {
    (void)scratch_f32;
    const c10::cuda::CUDAGuard guard(c8.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t K = c8.size(1);
    const int64_t N = c8.size(0);
    const int M = (int)(x_rot.numel() / K);
    TORCH_CHECK(M >= 1 && M <= 16, "M must be in [1, 16]");

    std::vector<int64_t> out_shape(x_rot.sizes().begin(), x_rot.sizes().end() - 1);
    out_shape.push_back(N);
    auto out_bf16 = torch::empty(out_shape, x_rot.options().dtype(torch::kBFloat16));

    const int shift = 8 - bits;
    const int lut_len = 1 << bits;
    const int64_t n_groups = K >> 7;
    const int64_t groups_per_split = (n_groups + 3) >> 2;
    const unsigned int blocks = (unsigned int)((N + 1) / 2);

    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_rot.data_ptr<at::BFloat16>());
    const auto* cp = c8.data_ptr<uint8_t>();
    const auto* sp = reinterpret_cast<const __half*>(scale_fp16.data_ptr<at::Half>());
    const auto* lp = lut.data_ptr<float>();
    auto* op = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr<at::BFloat16>());

    switch (M) {
        case 1: c8_g128_u2_inblock_sk4_bf16_kernel<1><<<blocks, 128, 0, stream>>>(xp, cp, sp, lp, op, 1, N, K, shift, lut_len, groups_per_split); break;
        case 2: c8_g128_u2_inblock_sk4_bf16_kernel<2><<<blocks, 128, 0, stream>>>(xp, cp, sp, lp, op, 2, N, K, shift, lut_len, groups_per_split); break;
        case 3: c8_g128_u2_inblock_sk4_bf16_kernel<3><<<blocks, 128, 0, stream>>>(xp, cp, sp, lp, op, 3, N, K, shift, lut_len, groups_per_split); break;
        case 4: c8_g128_u2_inblock_sk4_bf16_kernel<4><<<blocks, 128, 0, stream>>>(xp, cp, sp, lp, op, 4, N, K, shift, lut_len, groups_per_split); break;
        case 5: c8_g128_u2_inblock_sk4_bf16_kernel<5><<<blocks, 128, 0, stream>>>(xp, cp, sp, lp, op, 5, N, K, shift, lut_len, groups_per_split); break;
        case 6: c8_g128_u2_inblock_sk4_bf16_kernel<6><<<blocks, 128, 0, stream>>>(xp, cp, sp, lp, op, 6, N, K, shift, lut_len, groups_per_split); break;
        case 7: c8_g128_u2_inblock_sk4_bf16_kernel<7><<<blocks, 128, 0, stream>>>(xp, cp, sp, lp, op, 7, N, K, shift, lut_len, groups_per_split); break;
        case 8: c8_g128_u2_inblock_sk4_bf16_kernel<8><<<blocks, 128, 0, stream>>>(xp, cp, sp, lp, op, 8, N, K, shift, lut_len, groups_per_split); break;
        default: c8_g128_u2_inblock_sk4_bf16_kernel<0><<<blocks, 128, 0, stream>>>(xp, cp, sp, lp, op, M, N, K, shift, lut_len, groups_per_split); break;
    }
    return out_bf16;
}

torch::Tensor i8_rowscale_gemv_t1_bf16(torch::Tensor x_bf16, torch::Tensor w_i8, torch::Tensor row_scale) {
    const c10::cuda::CUDAGuard guard(w_i8.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t N = w_i8.size(0);
    const int64_t K = w_i8.size(1);
    const int M = (int)(x_bf16.numel() / K);
    TORCH_CHECK(M >= 1 && M <= 8, "i8_rowscale_gemv M must be in [1, 8]");
    auto out = torch::empty({M, N}, x_bf16.options().dtype(torch::kBFloat16));
    const int blocks = (int)((N + 7) / 8);
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr<at::BFloat16>());
    const auto* wp = w_i8.data_ptr<int8_t>();
    const auto* sp = row_scale.data_ptr<float>();
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    switch (M) {
        case 1: i8_rowscale_gemv_m_bf16_kernel<1><<<blocks, 128, 0, stream>>>(xp, wp, sp, op, 1, N, K); break;
        case 2: i8_rowscale_gemv_m_bf16_kernel<2><<<blocks, 128, 0, stream>>>(xp, wp, sp, op, 2, N, K); break;
        case 3: i8_rowscale_gemv_m_bf16_kernel<3><<<blocks, 128, 0, stream>>>(xp, wp, sp, op, 3, N, K); break;
        case 4: i8_rowscale_gemv_m_bf16_kernel<4><<<blocks, 128, 0, stream>>>(xp, wp, sp, op, 4, N, K); break;
        case 5: i8_rowscale_gemv_m_bf16_kernel<5><<<blocks, 128, 0, stream>>>(xp, wp, sp, op, 5, N, K); break;
        case 6: i8_rowscale_gemv_m_bf16_kernel<6><<<blocks, 128, 0, stream>>>(xp, wp, sp, op, 6, N, K); break;
        case 7: i8_rowscale_gemv_m_bf16_kernel<7><<<blocks, 128, 0, stream>>>(xp, wp, sp, op, 7, N, K); break;
        case 8: i8_rowscale_gemv_m_bf16_kernel<8><<<blocks, 128, 0, stream>>>(xp, wp, sp, op, 8, N, K); break;
        default: i8_rowscale_gemv_m_bf16_kernel<0><<<blocks, 128, 0, stream>>>(xp, wp, sp, op, M, N, K); break;
    }
    return out;
}

std::vector<torch::Tensor> fa_qkv_norm_rope_split_bf16_tp(
    torch::Tensor qkv_packed, torch::Tensor q_norm_w, torch::Tensor k_norm_w,
    torch::Tensor cos_f32, torch::Tensor sin_f32, int n_q, int n_kv, double eps
) {
    const c10::cuda::CUDAGuard guard(qkv_packed.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)qkv_packed.size(1);
    auto q_out = torch::empty({1, M, n_q, 256}, qkv_packed.options());
    auto k_out = torch::empty({1, M, n_kv, 256}, qkv_packed.options());
    auto v_out = torch::empty({1, M, n_kv, 256}, qkv_packed.options());
    const dim3 blocks((unsigned int)M, (unsigned int)(n_q + 2 * n_kv));
    fa_qkv_norm_rope_split_bf16_tp_kernel<<<blocks, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_packed.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_w.data_ptr<at::BFloat16>()),
        cos_f32.data_ptr<float>(),
        sin_f32.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr<at::BFloat16>()),
        n_q, n_kv, (float)eps
    );
    return {q_out, k_out, v_out};
}

torch::Tensor swiglu_rht128_bf16(torch::Tensor gu_packed, torch::Tensor su_dn) {
    const c10::cuda::CUDAGuard guard(gu_packed.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int two_F = (int)gu_packed.size(-1);
    const int F = two_F >> 1;
    const int M = (int)(gu_packed.numel() / two_F);
    std::vector<int64_t> out_shape(gu_packed.sizes().begin(), gu_packed.sizes().end() - 1);
    out_shape.push_back(F);
    auto out = torch::empty(out_shape, gu_packed.options());
    const int total_warps = M * (F >> 7);
    const int blocks = (total_warps * 32 + 255) / 256;
    swiglu_rht128_bf16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu_packed.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(su_dn.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M, F
    );
    return out;
}

torch::Tensor conv1d_k4_mstep_silu_bf16(
    torch::Tensor qzab_packed, torch::Tensor w_bf16, torch::Tensor conv_buf_slot,
    c10::optional<torch::Tensor> conv_snap, int C_qkv, int slot_idx, int n_gdn, bool save_snap
) {
    const c10::cuda::CUDAGuard guard(qzab_packed.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_qzab = (int)qzab_packed.size(-1);
    const int M = (int)(qzab_packed.numel() / stride_qzab);
    auto y_out = torch::empty({1, M, C_qkv}, qzab_packed.options());
    __nv_bfloat16* snap_ptr = (save_snap && conv_snap.has_value() && conv_snap.value().defined())
        ? reinterpret_cast<__nv_bfloat16*>(conv_snap.value().data_ptr<at::BFloat16>())
        : nullptr;
    const int blocks = (C_qkv + 255) / 256;
    conv1d_k4_mstep_silu_bf16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qzab_packed.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(conv_buf_slot.data_ptr<at::BFloat16>()),
        snap_ptr,
        reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()),
        M, C_qkv, stride_qzab, slot_idx, n_gdn, save_snap
    );
    return y_out;
}

torch::Tensor gdn_mstep_recurrent_snap_bf16(
    torch::Tensor qkv_conv, torch::Tensor qzab_packed, torch::Tensor A_log_f32,
    torch::Tensor dt_bias_f32, torch::Tensor gdn_buf_slot, c10::optional<torch::Tensor> gdn_snap,
    int H_k, int H_v, int a_offset, int b_offset, int slot_idx, int n_gdn, bool save_snap, bool state_is_vk
) {
    const c10::cuda::CUDAGuard guard(qkv_conv.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_qzab = (int)qzab_packed.size(-1);
    const int M = (int)(qzab_packed.numel() / stride_qzab);
    auto y_out = torch::empty({1, M, H_v, 128}, qkv_conv.options());
    float* snap_ptr = (save_snap && gdn_snap.has_value() && gdn_snap.value().defined())
        ? gdn_snap.value().data_ptr<float>()
        : nullptr;
    const dim3 blocks((unsigned int)H_v, 8u);
    gdn_mstep_recurrent_snap_bf16_kernel<<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_conv.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(qzab_packed.data_ptr<at::BFloat16>()),
        A_log_f32.data_ptr<float>(),
        dt_bias_f32.data_ptr<float>(),
        gdn_buf_slot.data_ptr<float>(),
        snap_ptr,
        reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()),
        M, H_k, H_v, stride_qzab, a_offset, b_offset, slot_idx, n_gdn, save_snap, state_is_vk
    );
    return y_out;
}

torch::Tensor gated_rmsnorm_rht128_bf16(
    torch::Tensor y_gdn, torch::Tensor qzab_packed, torch::Tensor norm_w_f32,
    torch::Tensor su_out, int z_offset, double eps
) {
    const c10::cuda::CUDAGuard guard(y_gdn.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_qzab = (int)qzab_packed.size(-1);
    const int M = (int)(qzab_packed.numel() / stride_qzab);
    const int H_v = (int)y_gdn.size(2);
    auto out = torch::empty({1, M, H_v * 128}, y_gdn.options());
    const int total_warps = M * H_v;
    const int blocks = (total_warps * 32 + 255) / 256;
    gated_rmsnorm_rht128_bf16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(y_gdn.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(qzab_packed.data_ptr<at::BFloat16>()),
        norm_w_f32.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(su_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M, H_v, stride_qzab, z_offset, (float)eps
    );
    return out;
}

torch::Tensor attn_gate_rht128_bf16(torch::Tensor a_fa, torch::Tensor qkv_packed, torch::Tensor su_out) {
    const c10::cuda::CUDAGuard guard(a_fa.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_qkv = (int)qkv_packed.size(-1);
    const int M = (int)(qkv_packed.numel() / stride_qkv);
    const int n_q = (int)a_fa.size(2);
    auto out = torch::empty({1, M, n_q * 256}, a_fa.options());
    const int total_warps = M * (n_q * 2);
    const int blocks = (total_warps * 32 + 255) / 256;
    attn_gate_rht128_bf16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a_fa.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(qkv_packed.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(su_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M, n_q, stride_qkv
    );
    return out;
}

template <int MODE>
static void dispatch_p2p_ar(
    torch::Tensor partial_in,
    const __nv_bfloat16* res_ptr,
    const __nv_bfloat16* nw_ptr,
    const __nv_bfloat16* su_ptr,
    torch::Tensor out_h,
    __nv_bfloat16* out_rot_ptr,
    torch::Tensor peer_buf_ptrs,
    torch::Tensor peer_sig_ptrs,
    torch::Tensor d_step,
    int my_rank,
    int world_size,
    double eps
) {
    const c10::cuda::CUDAGuard guard(partial_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int K = (int)partial_in.size(-1);
    const int M = (int)(partial_in.numel() / K);
    TORCH_CHECK(M >= 1 && M <= P2P_MAX_M && K == 5120, "P2P AllReduce requires M in [1,16] and K=5120");
    const auto* pp = reinterpret_cast<const __nv_bfloat16*>(partial_in.data_ptr<at::BFloat16>());
    auto* hp = reinterpret_cast<__nv_bfloat16*>(out_h.data_ptr<at::BFloat16>());
    const auto* bp = peer_buf_ptrs.data_ptr<int64_t>();
    const auto* sp = peer_sig_ptrs.data_ptr<int64_t>();
    auto* stp = reinterpret_cast<uint64_t*>(d_step.data_ptr<int64_t>());

    if (world_size == 8) {
        p2p_allreduce_fused_bf16_kernel<MODE, 8><<<M, 640, 0, stream>>>(pp, res_ptr, nw_ptr, su_ptr, hp, out_rot_ptr, bp, sp, stp, my_rank, K, (float)eps);
    } else if (world_size == 4) {
        p2p_allreduce_fused_bf16_kernel<MODE, 4><<<M, 640, 0, stream>>>(pp, res_ptr, nw_ptr, su_ptr, hp, out_rot_ptr, bp, sp, stp, my_rank, K, (float)eps);
    } else if (world_size == 2) {
        p2p_allreduce_fused_bf16_kernel<MODE, 2><<<M, 640, 0, stream>>>(pp, res_ptr, nw_ptr, su_ptr, hp, out_rot_ptr, bp, sp, stp, my_rank, K, (float)eps);
    } else {
        TORCH_CHECK(false, "P2P AllReduce supports world_size in {2, 4, 8}");
    }
}

torch::Tensor p2p_allreduce_bf16(
    torch::Tensor partial_in, torch::Tensor peer_buf_ptrs, torch::Tensor peer_sig_ptrs,
    torch::Tensor d_step, int my_rank, int world_size
) {
    auto out_h = torch::empty_like(partial_in);
    dispatch_p2p_ar<0>(partial_in, nullptr, nullptr, nullptr, out_h, nullptr, peer_buf_ptrs, peer_sig_ptrs, d_step, my_rank, world_size, 1e-6);
    return out_h;
}

std::vector<torch::Tensor> p2p_allreduce_res_rmsnorm_rht128_bf16(
    torch::Tensor partial_in, torch::Tensor residual_in, torch::Tensor norm_w, torch::Tensor su,
    torch::Tensor peer_buf_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step,
    int my_rank, int world_size, double eps
) {
    auto out_h = torch::empty_like(partial_in);
    auto out_rot = torch::empty_like(partial_in);
    dispatch_p2p_ar<1>(
        partial_in,
        reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(su.data_ptr<at::BFloat16>()),
        out_h,
        reinterpret_cast<__nv_bfloat16*>(out_rot.data_ptr<at::BFloat16>()),
        peer_buf_ptrs, peer_sig_ptrs, d_step, my_rank, world_size, eps
    );
    return {out_h, out_rot};
}

std::vector<torch::Tensor> p2p_allreduce_res_rmsnorm_bf16(
    torch::Tensor partial_in, torch::Tensor residual_in, torch::Tensor norm_w,
    torch::Tensor peer_buf_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step,
    int my_rank, int world_size, double eps
) {
    auto out_h = torch::empty_like(partial_in);
    auto out_norm = torch::empty_like(partial_in);
    dispatch_p2p_ar<2>(
        partial_in,
        reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr<at::BFloat16>()),
        nullptr,
        out_h,
        reinterpret_cast<__nv_bfloat16*>(out_norm.data_ptr<at::BFloat16>()),
        peer_buf_ptrs, peer_sig_ptrs, d_step, my_rank, world_size, eps
    );
    return {out_h, out_norm};
}

std::vector<torch::Tensor> p2p_allreduce_rmsnorm_nores_bf16(
    torch::Tensor partial_in, torch::Tensor norm_w,
    torch::Tensor peer_buf_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step,
    int my_rank, int world_size, double eps
) {
    auto out_h = torch::empty_like(partial_in);
    auto out_norm = torch::empty_like(partial_in);
    dispatch_p2p_ar<3>(
        partial_in,
        nullptr,
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr<at::BFloat16>()),
        nullptr,
        out_h,
        reinterpret_cast<__nv_bfloat16*>(out_norm.data_ptr<at::BFloat16>()),
        peer_buf_ptrs, peer_sig_ptrs, d_step, my_rank, world_size, eps
    );
    return {out_h, out_norm};
}

torch::Tensor gqa_shared_kv_with_kvcache_d256_bf16(
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor k_new, torch::Tensor v_new, torch::Tensor cache_seqlens,
    torch::Tensor scratch_m, torch::Tensor scratch_l, torch::Tensor scratch_out,
    bool causal
) {
    const c10::cuda::CUDAGuard guard(q.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)q.size(1);
    const int N_Q = (int)q.size(2);
    const int max_seq = (int)k_cache.size(1);
    const int N_KV = (int)k_cache.size(2);
    const int G = N_Q / N_KV;
    auto out = torch::empty_like(q);

    auto* kc_p = reinterpret_cast<__nv_bfloat16*>(k_cache.data_ptr<at::BFloat16>());
    auto* vc_p = reinterpret_cast<__nv_bfloat16*>(v_cache.data_ptr<at::BFloat16>());
    const auto* kn_p = reinterpret_cast<const __nv_bfloat16*>(k_new.data_ptr<at::BFloat16>());
    const auto* vn_p = reinterpret_cast<const __nv_bfloat16*>(v_new.data_ptr<at::BFloat16>());
    const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    const int32_t* cs_p = cache_seqlens.data_ptr<int32_t>();
    float* sm_p = scratch_m.data_ptr<float>();
    float* sl_p = scratch_l.data_ptr<float>();
    float* so_p = scratch_out.data_ptr<float>();

    gqa_kv_append_d256_vec_kernel<<<dim3(M, N_KV), 32, 0, stream>>>(kc_p, vc_p, kn_p, vn_p, cs_p, M, N_KV, max_seq);

    if (M == 1) {
        constexpr int SP = 64;
        if (G == 3) {
            gqa_shared_kv_part_d256_bf16_kernel<3, SP><<<dim3(N_KV, M, SP), 128, 0, stream>>>(qp, kc_p, vc_p, cs_p, sm_p, sl_p, so_p, M, N_KV, max_seq, causal);
        } else if (G == 6) {
            gqa_shared_kv_part_d256_bf16_kernel<6, SP><<<dim3(N_KV, M, SP), 128, 0, stream>>>(qp, kc_p, vc_p, cs_p, sm_p, sl_p, so_p, M, N_KV, max_seq, causal);
        } else {
            TORCH_CHECK(false, "gqa_shared_kv supports G in {3, 6}");
        }
        gqa_shared_kv_reduce_d256_bf16_kernel<SP><<<dim3(N_Q, M), 256, 0, stream>>>(sm_p, sl_p, so_p, op, M, N_Q);
    } else {
        constexpr int SP = 32;
        if (G == 3) {
            gqa_shared_kv_part_d256_bf16_kernel<3, SP><<<dim3(N_KV, M, SP), 128, 0, stream>>>(qp, kc_p, vc_p, cs_p, sm_p, sl_p, so_p, M, N_KV, max_seq, causal);
        } else if (G == 6) {
            gqa_shared_kv_part_d256_bf16_kernel<6, SP><<<dim3(N_KV, M, SP), 128, 0, stream>>>(qp, kc_p, vc_p, cs_p, sm_p, sl_p, so_p, M, N_KV, max_seq, causal);
        } else {
            TORCH_CHECK(false, "gqa_shared_kv supports G in {3, 6}");
        }
        gqa_shared_kv_reduce_d256_bf16_kernel<SP><<<dim3(N_Q, M), 256, 0, stream>>>(sm_p, sl_p, so_p, op, M, N_Q);
    }
    return out;
}

std::vector<torch::Tensor> i8_dp4a_gemv_argmax_t1_bf16(
    torch::Tensor x_bf16, torch::Tensor w_i8, torch::Tensor row_scale,
    torch::Tensor x_i8_buf, torch::Tensor x_scale_buf,
    torch::Tensor blk_val_buf, torch::Tensor blk_idx_buf
) {
    const c10::cuda::CUDAGuard guard(x_bf16.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t N = w_i8.size(0);
    const int64_t K = w_i8.size(1);
    const int n_blks = (int)((N + 15) / 16);
    auto out_val = torch::empty({1}, x_bf16.options().dtype(torch::kFloat32));
    auto out_idx = torch::empty({1}, x_bf16.options().dtype(torch::kInt64));

    quant_x_bf16_to_i8_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr<at::BFloat16>()),
        x_i8_buf.data_ptr<int8_t>(),
        x_scale_buf.data_ptr<float>(),
        (int)K
    );
    i8_dp4a_gemv_blk_argmax_kernel<<<n_blks, 256, 0, stream>>>(
        x_i8_buf.data_ptr<int8_t>(),
        x_scale_buf.data_ptr<float>(),
        w_i8.data_ptr<int8_t>(),
        row_scale.data_ptr<float>(),
        blk_val_buf.data_ptr<float>(),
        blk_idx_buf.data_ptr<int32_t>(),
        N, K
    );
    blk_argmax_finalize_kernel<<<1, 256, 0, stream>>>(
        blk_val_buf.data_ptr<float>(),
        blk_idx_buf.data_ptr<int32_t>(),
        out_val.data_ptr<float>(),
        out_idx.data_ptr<int64_t>(),
        n_blks
    );
    return {out_val, out_idx};
}

torch::Tensor gemma_rmsnorm_slice_bf16(
    torch::Tensor inp, torch::Tensor norm_w, int col_off, int col_w, double eps
) {
    const c10::cuda::CUDAGuard guard(inp.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int K = (int)inp.size(-1);
    const int M = (int)(inp.numel() / K);
    TORCH_CHECK(K == 5120 && (col_off % 4 == 0) && (col_w % 4 == 0), "gemma_rmsnorm_slice requires K=5120");
    auto out = torch::empty({1, M, col_w}, inp.options());
    gemma_rmsnorm_slice_bf16_kernel<<<M, 640, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        K, col_off, col_w, (float)eps
    );
    return out;
}

torch::Tensor attn_gate_bf16(torch::Tensor a_fa, torch::Tensor qkv_packed) {
    const c10::cuda::CUDAGuard guard(a_fa.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_qkv = (int)qkv_packed.size(-1);
    const int M = (int)(qkv_packed.numel() / stride_qkv);
    const int n_q = (int)a_fa.size(2);
    auto out = torch::empty({1, M, n_q * 256}, a_fa.options());
    const int total_vecs = M * n_q * 64;
    const int blocks = (total_vecs + 255) / 256;
    attn_gate_bf16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a_fa.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(qkv_packed.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M, n_q, stride_qkv
    );
    return out;
}

torch::Tensor swiglu_packed_bf16(torch::Tensor gu_packed) {
    const c10::cuda::CUDAGuard guard(gu_packed.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int two_F = (int)gu_packed.size(-1);
    const int F = two_F >> 1;
    const int M = (int)(gu_packed.numel() / two_F);
    auto out = torch::empty({1, M, F}, gu_packed.options());
    const int total_vecs = M * (F >> 2);
    const int blocks = (total_vecs + 255) / 256;
    swiglu_packed_bf16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu_packed.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M, F
    );
    return out;
}

void prep_spec_step_buffers(
    torch::Tensor draft_mtp_len_i32,
    torch::Tensor draft_self_mrope_buf,
    torch::Tensor verify_in_toks_buf,
    torch::Tensor verify_mrope_vec_buf,
    torch::Tensor verify_kv_len_i32,
    torch::Tensor draft_p_toks_buf,
    torch::Tensor draft_p_hiddens_buf,
    torch::Tensor draft_p_cos_buf,
    torch::Tensor draft_p_sin_buf,
    torch::Tensor verify_hidden_buf,
    torch::Tensor cos_table,
    torch::Tensor sin_table,
    int cur_len, int cur_mrope, int mtp_len, int prev_mrope, int p_len, int M_w,
    int64_t t_cur,
    int64_t tok0, int64_t tok1, int64_t tok2, int64_t tok3,
    int64_t tok4, int64_t tok5, int64_t tok6, int64_t tok7,
    bool copy_pending
) {
    const c10::cuda::CUDAGuard guard(draft_mtp_len_i32.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = copy_pending ? 16 : 1;
    prep_spec_step_kernel<<<blocks, 256, 0, stream>>>(
        draft_mtp_len_i32.data_ptr<int32_t>(),
        draft_self_mrope_buf.data_ptr<int64_t>(),
        verify_in_toks_buf.data_ptr<int64_t>(),
        verify_mrope_vec_buf.data_ptr<int64_t>(),
        verify_kv_len_i32.data_ptr<int32_t>(),
        draft_p_toks_buf.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16*>(draft_p_hiddens_buf.data_ptr<at::BFloat16>()),
        draft_p_cos_buf.data_ptr<float>(),
        draft_p_sin_buf.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(verify_hidden_buf.data_ptr<at::BFloat16>()),
        cos_table.data_ptr<float>(),
        sin_table.data_ptr<float>(),
        cur_len, cur_mrope, mtp_len, prev_mrope, p_len, M_w,
        t_cur, tok0, tok1, tok2, tok3, tok4, tok5, tok6, tok7, copy_pending
    );
}

torch::Tensor p2p_argmax_m_i64(
    torch::Tensor loc_vals, torch::Tensor loc_idxs,
    torch::Tensor peer_arg_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step,
    int my_rank, int world_size, int vocab_offset
) {
    const c10::cuda::CUDAGuard guard(loc_vals.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)loc_vals.numel();
    TORCH_CHECK(M >= 1 && M <= P2P_MAX_M, "p2p_argmax_m_i64 requires M in [1,16]");
    auto out_idxs = torch::empty({M}, loc_idxs.options().dtype(torch::kInt64));
    const auto* vp = loc_vals.data_ptr<float>();
    const auto* ip = loc_idxs.data_ptr<int64_t>();
    auto* op = out_idxs.data_ptr<int64_t>();
    const auto* ap = peer_arg_ptrs.data_ptr<int64_t>();
    const auto* sp = peer_sig_ptrs.data_ptr<int64_t>();
    auto* stp = reinterpret_cast<uint64_t*>(d_step.data_ptr<int64_t>());

    if (world_size == 8) {
        p2p_argmax_m_i64_kernel<8><<<M, 32, 0, stream>>>(vp, ip, op, ap, sp, stp, my_rank, vocab_offset, M);
    } else if (world_size == 4) {
        p2p_argmax_m_i64_kernel<4><<<M, 32, 0, stream>>>(vp, ip, op, ap, sp, stp, my_rank, vocab_offset, M);
    } else if (world_size == 2) {
        p2p_argmax_m_i64_kernel<2><<<M, 32, 0, stream>>>(vp, ip, op, ap, sp, stp, my_rank, vocab_offset, M);
    } else {
        TORCH_CHECK(false, "p2p_argmax supports world_size in {2, 4, 8}");
    }
    return out_idxs;
}
"""

_CPP_DECL = r"""
bool enable_peer_access(int peer_dev);
std::tuple<int64_t, std::vector<uint8_t>> alloc_ipc_buffer(int64_t nbytes);
void free_ipc_buffer(int64_t ptr_i64);
std::vector<uint8_t> get_ipc_handle(torch::Tensor t);
int64_t open_ipc_handle(std::vector<uint8_t> h_bytes);
void close_ipc_handle(int64_t ptr_i64);
torch::Tensor gemma_rmsnorm_rht128_bf16(torch::Tensor inp, torch::Tensor norm_w, torch::Tensor su, double eps);
torch::Tensor c8_g128_u2_splitk4_gemv_bf16(torch::Tensor x_rot, torch::Tensor c8, torch::Tensor scale_fp16, torch::Tensor lut, torch::Tensor scratch_f32, int bits);
torch::Tensor i8_rowscale_gemv_t1_bf16(torch::Tensor x_bf16, torch::Tensor w_i8, torch::Tensor row_scale);
std::vector<torch::Tensor> fa_qkv_norm_rope_split_bf16_tp(torch::Tensor qkv_packed, torch::Tensor q_norm_w, torch::Tensor k_norm_w, torch::Tensor cos_f32, torch::Tensor sin_f32, int n_q, int n_kv, double eps);
torch::Tensor swiglu_rht128_bf16(torch::Tensor gu_packed, torch::Tensor su_dn);
torch::Tensor conv1d_k4_mstep_silu_bf16(torch::Tensor qzab_packed, torch::Tensor w_bf16, torch::Tensor conv_buf_slot, c10::optional<torch::Tensor> conv_snap, int C_qkv, int slot_idx, int n_gdn, bool save_snap);
torch::Tensor gdn_mstep_recurrent_snap_bf16(torch::Tensor qkv_conv, torch::Tensor qzab_packed, torch::Tensor A_log_f32, torch::Tensor dt_bias_f32, torch::Tensor gdn_buf_slot, c10::optional<torch::Tensor> gdn_snap, int H_k, int H_v, int a_offset, int b_offset, int slot_idx, int n_gdn, bool save_snap, bool state_is_vk);
torch::Tensor gated_rmsnorm_rht128_bf16(torch::Tensor y_gdn, torch::Tensor qzab_packed, torch::Tensor norm_w_f32, torch::Tensor su_out, int z_offset, double eps);
torch::Tensor attn_gate_rht128_bf16(torch::Tensor a_fa, torch::Tensor qkv_packed, torch::Tensor su_out);
torch::Tensor p2p_allreduce_bf16(torch::Tensor partial_in, torch::Tensor peer_buf_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step, int my_rank, int world_size);
std::vector<torch::Tensor> p2p_allreduce_res_rmsnorm_rht128_bf16(torch::Tensor partial_in, torch::Tensor residual_in, torch::Tensor norm_w, torch::Tensor su, torch::Tensor peer_buf_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step, int my_rank, int world_size, double eps);
std::vector<torch::Tensor> p2p_allreduce_res_rmsnorm_bf16(torch::Tensor partial_in, torch::Tensor residual_in, torch::Tensor norm_w, torch::Tensor peer_buf_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step, int my_rank, int world_size, double eps);
std::vector<torch::Tensor> p2p_allreduce_rmsnorm_nores_bf16(torch::Tensor partial_in, torch::Tensor norm_w, torch::Tensor peer_buf_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step, int my_rank, int world_size, double eps);
torch::Tensor p2p_argmax_m_i64(torch::Tensor loc_vals, torch::Tensor loc_idxs, torch::Tensor peer_arg_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step, int my_rank, int world_size, int vocab_offset);
torch::Tensor gqa_shared_kv_with_kvcache_d256_bf16(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_new, torch::Tensor v_new, torch::Tensor cache_seqlens, torch::Tensor scratch_m, torch::Tensor scratch_l, torch::Tensor scratch_out, bool causal);
std::vector<torch::Tensor> i8_dp4a_gemv_argmax_t1_bf16(torch::Tensor x_bf16, torch::Tensor w_i8, torch::Tensor row_scale, torch::Tensor x_i8_buf, torch::Tensor x_scale_buf, torch::Tensor blk_val_buf, torch::Tensor blk_idx_buf);
torch::Tensor gemma_rmsnorm_slice_bf16(torch::Tensor inp, torch::Tensor norm_w, int col_off, int col_w, double eps);
torch::Tensor attn_gate_bf16(torch::Tensor a_fa, torch::Tensor qkv_packed);
torch::Tensor swiglu_packed_bf16(torch::Tensor gu_packed);
void prep_spec_step_buffers(torch::Tensor draft_mtp_len_i32, torch::Tensor draft_self_mrope_buf, torch::Tensor verify_in_toks_buf, torch::Tensor verify_mrope_vec_buf, torch::Tensor verify_kv_len_i32, torch::Tensor draft_p_toks_buf, torch::Tensor draft_p_hiddens_buf, torch::Tensor draft_p_cos_buf, torch::Tensor draft_p_sin_buf, torch::Tensor verify_hidden_buf, torch::Tensor cos_table, torch::Tensor sin_table, int cur_len, int cur_mrope, int mtp_len, int prev_mrope, int p_len, int M_w, int64_t t_cur, int64_t tok0, int64_t tok1, int64_t tok2, int64_t tok3, int64_t tok4, int64_t tok5, int64_t tok6, int64_t tok7, bool copy_pending);
"""

_TP_EXT: Any = None


def get_tp_fast_ext() -> Optional[Any]:
    global _TP_EXT
    if _TP_EXT is not None:
        return _TP_EXT
    if not torch.cuda.is_available():
        return None
    if torch.version.cuda is None:
        return None
    shared_dir = os.environ.get("SKYDIVE_CUDA_SHARED_DIR", "").strip()
    bdir = (
        Path(shared_dir) / "skydive_tp_sm90_p2p"
        if shared_dir
        else (CACHE / f"skydive_tp_sm90_p2p_{os.getuid()}")
    )
    bdir.mkdir(parents=True, exist_ok=True)
    _TP_EXT = load_inline(
        name="skydive_tp_sm90_p2p_ext",
        cpp_sources=[_CPP_DECL],
        cuda_sources=[_CUDA_SRC],
        functions=[
            "enable_peer_access",
            "alloc_ipc_buffer",
            "free_ipc_buffer",
            "get_ipc_handle",
            "open_ipc_handle",
            "close_ipc_handle",
            "gemma_rmsnorm_rht128_bf16",
            "c8_g128_u2_splitk4_gemv_bf16",
            "i8_rowscale_gemv_t1_bf16",
            "fa_qkv_norm_rope_split_bf16_tp",
            "swiglu_rht128_bf16",
            "conv1d_k4_mstep_silu_bf16",
            "gdn_mstep_recurrent_snap_bf16",
            "gated_rmsnorm_rht128_bf16",
            "attn_gate_rht128_bf16",
            "p2p_allreduce_bf16",
            "p2p_allreduce_res_rmsnorm_rht128_bf16",
            "p2p_allreduce_res_rmsnorm_bf16",
            "p2p_allreduce_rmsnorm_nores_bf16",
            "p2p_argmax_m_i64",
            "gqa_shared_kv_with_kvcache_d256_bf16",
            "i8_dp4a_gemv_argmax_t1_bf16",
            "gemma_rmsnorm_slice_bf16",
            "attn_gate_bf16",
            "swiglu_packed_bf16",
            "prep_spec_step_buffers",
        ],
        build_directory=str(bdir),
        extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++20"],
        verbose=False,
    )
    return _TP_EXT


class NVSwitchP2PGroup:
    """Single-node CUDA-IPC One-Shot NVSwitch P2P AllReduce & Global Argmax manager (`TP=2/4/8`)."""

    def __init__(self, *, tp_rank: int, tp_size: int, tp_group: Any, device: torch.device, ext: Any) -> None:
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        self.device = device
        self.ext = ext
        self.enabled = False
        self._opened_handles: List[int] = []

        if self.tp_size not in (2, 4, 8) or ext is None:
            return

        # 1. Verify full-mesh P2P peer access on this node
        local_ok = True
        for p in range(self.tp_size):
            if p != self.tp_rank:
                if not ext.enable_peer_access(p):
                    local_ok = False
        ok_t = torch.tensor([1 if local_ok else 0], device=device, dtype=torch.int32)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=tp_group)
        if int(ok_t.item()) != 1:
            return

        # 2. Allocate ONE contiguous raw cudaMalloc IPC block per rank (immune to PYTORCH_ALLOC_CONF=expandable_segments!)
        #    All sub-buffer offsets are 256-byte aligned:
        #      ar_buf:  [2, 16, 5120] bf16 = 327,680 B (off 0)
        #      ar_sig:  [2, 16, 8]    u64  =   2,048 B (off 327,680)
        #      arg_buf: [2, 16, 2]    u32  =     256 B (off 329,728)
        #      arg_sig: [2, 16, 8]    u64  =   2,048 B (off 329,984)
        OFF_AR_BUF = 0
        OFF_AR_SIG = 327680
        OFF_ARG_BUF = 329728
        OFF_ARG_SIG = 329984
        TOTAL_IPC_BYTES = 332032

        self._ar_step = torch.ones((16,), device=device, dtype=torch.int64).contiguous()
        self._arg_step = torch.ones((16,), device=device, dtype=torch.int64).contiguous()

        my_base_ptr, my_handle = ext.alloc_ipc_buffer(TOTAL_IPC_BYTES)
        self._my_ipc_base = int(my_base_ptr)
        torch.cuda.synchronize(device)

        all_handles: List[Any] = [None] * self.tp_size
        dist.all_gather_object(all_handles, list(my_handle), group=tp_group)

        base_ptrs: List[int] = []
        for p in range(self.tp_size):
            if p == self.tp_rank:
                base_ptrs.append(self._my_ipc_base)
            else:
                p_base = int(ext.open_ipc_handle(all_handles[p]))
                self._opened_handles.append(p_base)
                base_ptrs.append(p_base)

        ar_buf_ptrs = [b + OFF_AR_BUF for b in base_ptrs]
        ar_sig_ptrs = [b + OFF_AR_SIG for b in base_ptrs]
        arg_buf_ptrs = [b + OFF_ARG_BUF for b in base_ptrs]
        arg_sig_ptrs = [b + OFF_ARG_SIG for b in base_ptrs]

        self.peer_ar_buf_ptrs = torch.tensor(ar_buf_ptrs, device=device, dtype=torch.int64)
        self.peer_ar_sig_ptrs = torch.tensor(ar_sig_ptrs, device=device, dtype=torch.int64)
        self.peer_arg_buf_ptrs = torch.tensor(arg_buf_ptrs, device=device, dtype=torch.int64)
        self.peer_arg_sig_ptrs = torch.tensor(arg_sig_ptrs, device=device, dtype=torch.int64)
        dist.barrier(group=tp_group)
        self.enabled = True

    def allreduce_bf16(self, partial: torch.Tensor) -> torch.Tensor:
        if self.enabled and 1 <= (partial.numel() // 5120) <= 16 and partial.size(-1) == 5120:
            return self.ext.p2p_allreduce_bf16(
                partial.contiguous(),
                self.peer_ar_buf_ptrs,
                self.peer_ar_sig_ptrs,
                self._ar_step,
                self.tp_rank,
                self.tp_size,
            )
        dist.all_reduce(partial, group=self.tp_group)
        return partial

    def allreduce_res_rmsnorm_rht128(
        self, partial: torch.Tensor, residual: torch.Tensor, norm_w: torch.Tensor, su: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.enabled and 1 <= (partial.numel() // 5120) <= 16 and partial.size(-1) == 5120:
            h_out, n_rot = self.ext.p2p_allreduce_res_rmsnorm_rht128_bf16(
                partial.contiguous(),
                residual.contiguous(),
                norm_w,
                su,
                self.peer_ar_buf_ptrs,
                self.peer_ar_sig_ptrs,
                self._ar_step,
                self.tp_rank,
                self.tp_size,
                eps,
            )
            return h_out, n_rot
        dist.all_reduce(partial, group=self.tp_group)
        h_out = residual + partial
        n_rot = self.ext.gemma_rmsnorm_rht128_bf16(h_out, norm_w, su, eps)
        return h_out, n_rot

    def allreduce_res_rmsnorm(
        self, partial: torch.Tensor, residual: torch.Tensor, norm_w: torch.Tensor, ext_prim: Any, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.enabled and 1 <= (partial.numel() // 5120) <= 16 and partial.size(-1) == 5120:
            h_out, h_norm = self.ext.p2p_allreduce_res_rmsnorm_bf16(
                partial.contiguous(),
                residual.contiguous(),
                norm_w,
                self.peer_ar_buf_ptrs,
                self.peer_ar_sig_ptrs,
                self._ar_step,
                self.tp_rank,
                self.tp_size,
                eps,
            )
            return h_out, h_norm
        dist.all_reduce(partial, group=self.tp_group)
        h_out = residual + partial
        h_norm = ext_prim.gemma_rms_norm_fwd(h_out.contiguous(), norm_w, eps)[0]
        return h_out, h_norm

    def allreduce_rmsnorm_nores(
        self, partial: torch.Tensor, norm_w: torch.Tensor, ext_prim: Any, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.enabled and 1 <= (partial.numel() // 5120) <= 16 and partial.size(-1) == 5120:
            h_out, h_norm = self.ext.p2p_allreduce_rmsnorm_nores_bf16(
                partial.contiguous(),
                norm_w,
                self.peer_ar_buf_ptrs,
                self.peer_ar_sig_ptrs,
                self._ar_step,
                self.tp_rank,
                self.tp_size,
                eps,
            )
            return h_out, h_norm
        dist.all_reduce(partial, group=self.tp_group)
        h_norm = ext_prim.gemma_rms_norm_fwd(partial.contiguous(), norm_w, eps)[0]
        return partial, h_norm

    def argmax_global(self, loc_vals: torch.Tensor, loc_idxs: torch.Tensor, vocab_offset: int) -> torch.Tensor:
        return self.ext.p2p_argmax_m_i64(
            loc_vals.float().contiguous(),
            loc_idxs.to(torch.int64).contiguous(),
            self.peer_arg_buf_ptrs,
            self.peer_arg_sig_ptrs,
            self._arg_step,
            self.tp_rank,
            self.tp_size,
            int(vocab_offset),
        )
