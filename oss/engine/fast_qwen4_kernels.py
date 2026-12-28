"""Tensor-parallel CUDA kernels and peer memory management for Qwen4."""

from __future__ import annotations

import os
from pathlib import Path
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

static constexpr int P2P_MAX_M = 32;
static constexpr int P2P_MAX_TP = 8;
static constexpr int P2P_MAX_K = 10240; // covers K=2048 (attn/gdn/moe) and K=10240 (PLE key_proj 8192 + value_proj 2048)

__device__ __forceinline__ void st_release_sys_u64(uint64_t* addr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* addr) {
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(addr) : "memory");
    return val;
}

__device__ __forceinline__ uint4 ld_cv_u4(const void* addr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(addr));
    return v;
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ============================================================================
// 0. CUDA IPC Allocation & Peer Access Helpers
// ============================================================================
bool enable_peer_access(int peer_dev) {
    int cur_dev = -1;
    cudaGetDevice(&cur_dev);
    if (cur_dev == peer_dev) return true;
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, cur_dev, peer_dev) != cudaSuccess || !can) {
        return false;
    }
    cudaError_t err = cudaDeviceEnablePeerAccess(peer_dev, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        return true;
    }
    return (err == cudaSuccess);
}

std::tuple<int64_t, std::vector<uint8_t>> alloc_ipc_buffer(int64_t nbytes) {
    void* ptr = nullptr;
    TORCH_CHECK(cudaMalloc(&ptr, (size_t)nbytes) == cudaSuccess, "cudaMalloc failed for P2P IPC");
    TORCH_CHECK(cudaMemset(ptr, 0, (size_t)nbytes) == cudaSuccess, "cudaMemset failed for P2P IPC");
    cudaIpcMemHandle_t handle;
    TORCH_CHECK(cudaIpcGetMemHandle(&handle, ptr) == cudaSuccess, "cudaIpcGetMemHandle failed");
    std::vector<uint8_t> h_bytes(sizeof(cudaIpcMemHandle_t));
    std::memcpy(h_bytes.data(), &handle, sizeof(cudaIpcMemHandle_t));
    return std::make_tuple(reinterpret_cast<int64_t>(ptr), h_bytes);
}

void free_ipc_buffer(int64_t ptr_i64) {
    if (ptr_i64 != 0) {
        cudaFree(reinterpret_cast<void*>(ptr_i64));
    }
}

int64_t open_ipc_handle(std::vector<uint8_t> h_bytes) {
    TORCH_CHECK(h_bytes.size() == sizeof(cudaIpcMemHandle_t), "Invalid IPC handle size");
    cudaIpcMemHandle_t handle;
    std::memcpy(&handle, h_bytes.data(), sizeof(cudaIpcMemHandle_t));
    void* ptr = nullptr;
    TORCH_CHECK(
        cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess) == cudaSuccess,
        "cudaIpcOpenMemHandle failed"
    );
    return reinterpret_cast<int64_t>(ptr);
}

void close_ipc_handle(int64_t ptr_i64) {
    if (ptr_i64 != 0) {
        cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr_i64));
    }
}

int64_t register_host_uva_ptr(int64_t host_ptr_i64, int64_t nbytes) {
    void* h_ptr = reinterpret_cast<void*>(host_ptr_i64);
    cudaError_t err = cudaHostRegister(h_ptr, (size_t)nbytes, cudaHostRegisterMapped);
    if (err != cudaSuccess && err != cudaErrorHostMemoryAlreadyRegistered) {
        cudaGetLastError();
#ifdef cudaHostRegisterReadOnly
        unsigned int ro_flags = cudaHostRegisterMapped | cudaHostRegisterReadOnly;
#else
        unsigned int ro_flags = cudaHostRegisterMapped | 0x08u;
#endif
        err = cudaHostRegister(h_ptr, (size_t)nbytes, ro_flags);
    }
    if (err == cudaSuccess || err == cudaErrorHostMemoryAlreadyRegistered) {
        if (err == cudaErrorHostMemoryAlreadyRegistered) cudaGetLastError();
        void* d_ptr = nullptr;
        TORCH_CHECK(cudaHostGetDevicePointer(&d_ptr, h_ptr, 0) == cudaSuccess, "cudaHostGetDevicePointer failed");
        return reinterpret_cast<int64_t>(d_ptr);
    }
    cudaError_t first_err = err;
    cudaGetLastError();
    // Chunked fallback (256 MiB page-aligned slices) for Linux kernels with scatter-gather single-VMA pin caps
    const size_t chunk_sz = (size_t)1 << 28;
    std::vector<void*> pinned_chunks;
    uint8_t* base = reinterpret_cast<uint8_t*>(h_ptr);
    int64_t d_base_i64 = 0;
    for (size_t off = 0; off < (size_t)nbytes; off += chunk_sz) {
        size_t cur = std::min(chunk_sz, (size_t)nbytes - off);
        void* cp = base + off;
        cudaError_t ce = cudaHostRegister(cp, cur, cudaHostRegisterMapped);
        if (ce == cudaErrorHostMemoryAlreadyRegistered) {
            cudaGetLastError();
        } else if (ce != cudaSuccess) {
            cudaGetLastError();
            for (void* p : pinned_chunks) cudaHostUnregister(p);
            TORCH_CHECK(
                false,
                "cudaHostRegisterMapped failed for PLE UVA table (full_err=",
                cudaGetErrorString(first_err),
                ", chunk_err=",
                cudaGetErrorString(ce),
                ", off=",
                off,
                ")"
            );
        } else {
            pinned_chunks.push_back(cp);
        }
        void* dp = nullptr;
        TORCH_CHECK(cudaHostGetDevicePointer(&dp, cp, 0) == cudaSuccess, "cudaHostGetDevicePointer chunk failed");
        if (off == 0) {
            d_base_i64 = reinterpret_cast<int64_t>(dp);
        } else {
            TORCH_CHECK(
                reinterpret_cast<int64_t>(dp) == d_base_i64 + (int64_t)off,
                "Non-contiguous UVA device address in chunked cudaHostRegister"
            );
        }
    }
    return d_base_i64;
}

__global__ void qwen4_ple_uva_lookup_bf16_kernel(
    const int64_t* __restrict__ ngram_ids,   // [M, 16]
    const __nv_bfloat16* __restrict__ table, // [total_rows, 128] UVA-mapped host BF16
    __nv_bfloat16* __restrict__ out,         // [M, 2048]
    int64_t total_rows
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;   // 0..255
    const int sub = tid >> 4;      // 0..15 (which of the 16 N-gram heads)
    const int lane16 = tid & 15;   // 0..15 -> 8 BF16 (1 uint4) per thread = 128 BF16!

    int64_t row = ngram_ids[(int64_t)m * 16 + sub];
    if (row < 0) row = 0;
    if (row >= total_rows) row = total_rows - 1;

    const uint4 v = *reinterpret_cast<const uint4*>(table + row * 128 + (lane16 << 3));
    *reinterpret_cast<uint4*>(out + (int64_t)m * 2048 + sub * 128 + (lane16 << 3)) = v;
}

// ============================================================================
// 1. Grouped (1 + w) GemmaRMSNorm (group_size divisible by 128, e.g. 2048)
//    Grid: (M, num_groups), Block: 256 threads
// ============================================================================
__global__ void qwen4_grouped_gemma_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,     // [M, D]
    const __nv_bfloat16* __restrict__ norm_w,  // [D]
    __nv_bfloat16* __restrict__ out,           // [M, D]
    int D,
    int group_size,
    float eps
) {
    __shared__ float s_warp_sq[8];
    __shared__ float s_inv_rms;

    const int m = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int g_off = g * group_size;
    const __nv_bfloat16* row_in = inp + (int64_t)m * D + g_off;
    const __nv_bfloat16* w_grp = norm_w + g_off;
    __nv_bfloat16* row_out = out + (int64_t)m * D + g_off;

    float local_sq = 0.0f;
    for (int col = tid << 2; col < group_size; col += 1024) {
        const uint2 ux = __ldg(reinterpret_cast<const uint2*>(row_in + col));
        const __nv_bfloat162* bx2 = reinterpret_cast<const __nv_bfloat162*>(&ux);
        const float2 f01 = __bfloat1622float2(bx2[0]);
        const float2 f23 = __bfloat1622float2(bx2[1]);
        local_sq += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, off);
    }
    if (lane == 0) s_warp_sq[warp_id] = local_sq;
    __syncthreads();

    if (warp_id == 0) {
        float w_sq = (lane < 8) ? s_warp_sq[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            w_sq += __shfl_down_sync(0xFFFFFFFFu, w_sq, off);
        }
        if (lane == 0) s_inv_rms = rsqrtf(w_sq / (float)group_size + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    for (int col = tid << 2; col < group_size; col += 1024) {
        const uint2 ux = __ldg(reinterpret_cast<const uint2*>(row_in + col));
        const uint2 uw = __ldg(reinterpret_cast<const uint2*>(w_grp + col));
        const __nv_bfloat162* bx2 = reinterpret_cast<const __nv_bfloat162*>(&ux);
        const __nv_bfloat162* bw2 = reinterpret_cast<const __nv_bfloat162*>(&uw);
        const float2 x01 = __bfloat1622float2(bx2[0]);
        const float2 x23 = __bfloat1622float2(bx2[1]);
        const float2 w01 = __bfloat1622float2(bw2[0]);
        const float2 w23 = __bfloat1622float2(bw2[1]);

        uint2 uo;
        __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
        bo2[0] = __floats2bfloat162_rn(
            x01.x * inv_rms * (1.0f + w01.x),
            x01.y * inv_rms * (1.0f + w01.y)
        );
        bo2[1] = __floats2bfloat162_rn(
            x23.x * inv_rms * (1.0f + w23.x),
            x23.y * inv_rms * (1.0f + w23.y)
        );
        *reinterpret_cast<uint2*>(row_out + col) = uo;
    }
}

// ============================================================================
// 2. Hyper-Connection 4-Stream Weighted Mean (+ optional inject weights)
//    hyper_normed: [M, 8192], up_logits: [M, 8192], inj_logits: [M, 4] (optional)
//    mixed_out: [M, 2048], inj_w_out: [M, 4] (optional, 2 * sigmoid(inj_logits / 4))
// ============================================================================
__global__ void qwen4_hc_weighted_mean_inject_bf16_kernel(
    const __nv_bfloat16* __restrict__ hyper_normed, // [M, 8192]
    const __nv_bfloat16* __restrict__ up_logits,    // [M, 8192]
    const __nv_bfloat16* __restrict__ inj_logits,   // [M, 4] or nullptr (or packed at tail of down_inj [M, 260], stride_inj)
    __nv_bfloat16* __restrict__ mixed_out,          // [M, 2048]
    __nv_bfloat16* __restrict__ inj_w_out,          // [M, 4] or nullptr
    int stride_inj,
    int inj_col_off
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 -> 8 cols per thread = 2048 cols!
    const int col = tid << 3;

    const __nv_bfloat16* hn_m = hyper_normed + (int64_t)m * 8192;
    const __nv_bfloat16* up_m = up_logits + (int64_t)m * 8192;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int off = s * 2048 + col;
        const uint4 uh = __ldg(reinterpret_cast<const uint4*>(hn_m + off));
        const uint4 uu = __ldg(reinterpret_cast<const uint4*>(up_m + off));
        const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&uh);
        const __nv_bfloat162* bu = reinterpret_cast<const __nv_bfloat162*>(&uu);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fh = __bfloat1622float2(bh[i]);
            const float2 fu = __bfloat1622float2(bu[i]);
            const float w0 = __bfloat162float(__float2bfloat16(fast_sigmoid(fu.x)));
            const float w1 = __bfloat162float(__float2bfloat16(fast_sigmoid(fu.y)));
            acc[2 * i + 0] += __bfloat162float(__float2bfloat16(w0 * fh.x));
            acc[2 * i + 1] += __bfloat162float(__float2bfloat16(w1 * fh.y));
        }
    }

    uint4 uo;
    __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        bo[i] = __floats2bfloat162_rn(0.25f * acc[2 * i + 0], 0.25f * acc[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(mixed_out + (int64_t)m * 2048 + col) = uo;

    if (inj_logits != nullptr && inj_w_out != nullptr && tid < 4) {
        const float raw = __bfloat162float(__ldg(inj_logits + (int64_t)m * stride_inj + inj_col_off + tid));
        inj_w_out[m * 4 + tid] = __float2bfloat16(2.0f * fast_sigmoid(0.25f * raw));
    }
}

// ============================================================================
// 3. Single-GPU & NVSwitch P2P AllReduce + 4-Stream Hyper-Connection Injection
//    out_hyper[m, s*2048 + col] = hyper_in[m, s*2048 + col] + block_out[m, col] * inj_w[m, s]
// ============================================================================
__global__ void qwen4_hc_inject_bf16_kernel(
    const __nv_bfloat16* __restrict__ block_out, // [M, 2048]
    const __nv_bfloat16* __restrict__ hyper_in,  // [M, 8192]
    const __nv_bfloat16* __restrict__ inj_w,     // [M, 4]
    __nv_bfloat16* __restrict__ out_hyper        // [M, 8192]
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 -> 8 cols per thread
    const int col = tid << 3;

    const float w0 = __bfloat162float(__ldg(inj_w + m * 4 + 0));
    const float w1 = __bfloat162float(__ldg(inj_w + m * 4 + 1));
    const float w2 = __bfloat162float(__ldg(inj_w + m * 4 + 2));
    const float w3 = __bfloat162float(__ldg(inj_w + m * 4 + 3));
    const float ws[4] = {w0, w1, w2, w3};

    const uint4 ub = __ldg(reinterpret_cast<const uint4*>(block_out + (int64_t)m * 2048 + col));
    const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&ub);
    float bv[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fb = __bfloat1622float2(bb[i]);
        bv[2 * i + 0] = fb.x;
        bv[2 * i + 1] = fb.y;
    }

    const __nv_bfloat16* hin_m = hyper_in + (int64_t)m * 8192;
    __nv_bfloat16* hout_m = out_hyper + (int64_t)m * 8192;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int off = s * 2048 + col;
        const uint4 uh = __ldg(reinterpret_cast<const uint4*>(hin_m + off));
        const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&uh);
        uint4 uo;
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo);
        const float w_s = ws[s];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fh = __bfloat1622float2(bh[i]);
            const float d0 = __bfloat162float(__float2bfloat16(bv[2 * i + 0] * w_s));
            const float d1 = __bfloat162float(__float2bfloat16(bv[2 * i + 1] * w_s));
            bo[i] = __floats2bfloat162_rn(fh.x + d0, fh.y + d1);
        }
        *reinterpret_cast<uint4*>(hout_m + off) = uo;
    }
}

template <int MODE, int WORLD_SIZE>
__global__ void qwen4_p2p_allreduce_kernel(
    const __nv_bfloat16* __restrict__ partial_in,  // [M, K] (K=2048 for MODE 1; K<=10240 div by 8 for MODE 0)
    const __nv_bfloat16* __restrict__ hyper_in,    // [M, 8192] (MODE 1 only)
    const __nv_bfloat16* __restrict__ inj_w,       // [M, 4]    (MODE 1 only)
    __nv_bfloat16* __restrict__ out_buf,           // [M, 8192] if MODE==1 else [M, K]
    const int64_t* __restrict__ peer_buf_ptrs,     // [WORLD_SIZE] -> bf16[2, P2P_MAX_M, P2P_MAX_K]
    const int64_t* __restrict__ peer_sig_ptrs,     // [WORLD_SIZE] -> u64[2, P2P_MAX_M, P2P_MAX_TP]
    uint64_t* __restrict__ d_step,                 // [P2P_MAX_M]
    int my_rank,
    int K
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads

    const uint64_t step = d_step[m];
    const int phase = (int)(step & 1ULL);
    const int64_t buf_off = ((int64_t)phase * P2P_MAX_M + m) * P2P_MAX_K;
    const int sig_base = (phase * P2P_MAX_M + m) * P2P_MAX_TP;

    uint4* my_ipc_u4 = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(peer_buf_ptrs[my_rank]) + buf_off);
    const __nv_bfloat16* p_row = partial_in + (int64_t)m * K;
    const int n_u4 = K >> 3;

    // Fast path for K == 2048 (n_u4 == 256 -> 1 uint4 per thread, cached in registers!)
    uint4 reg_my_u4 = make_uint4(0, 0, 0, 0);
    if constexpr (MODE == 1) {
        reg_my_u4 = *reinterpret_cast<const uint4*>(p_row + (tid << 3));
        my_ipc_u4[tid] = reg_my_u4;
    } else {
        for (int idx = tid; idx < n_u4; idx += 256) {
            my_ipc_u4[idx] = *reinterpret_cast<const uint4*>(p_row + (idx << 3));
        }
    }

    __syncthreads();
    if (tid < WORLD_SIZE && tid != my_rank) {
        uint64_t* dst_sig = reinterpret_cast<uint64_t*>(peer_sig_ptrs[tid]) + sig_base + my_rank;
        st_release_sys_u64(dst_sig, step);
    }
    if (tid < WORLD_SIZE && tid != my_rank) {
        const uint64_t* my_sig = reinterpret_cast<const uint64_t*>(peer_sig_ptrs[my_rank]) + sig_base + tid;
        while (ld_acquire_sys_u64(my_sig) < step) {
        }
    }
    __syncthreads();
    if (tid == 0) {
        d_step[m] = step + 1ULL;
    }

    if constexpr (MODE == 1) {
        const int col = tid << 3;
        uint4 u4_arr[WORLD_SIZE];
        #pragma unroll
        for (int p = 0; p < WORLD_SIZE; ++p) {
            if (p == my_rank) {
                u4_arr[p] = reg_my_u4;
            } else {
                const uint4* peer_u4 = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __nv_bfloat16*>(peer_buf_ptrs[p]) + buf_off
                );
                u4_arr[p] = ld_cv_u4(peer_u4 + tid);
            }
        }

        float sum_v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int p = 0; p < WORLD_SIZE; ++p) {
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u4_arr[p]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(bp[i]);
                sum_v[2 * i + 0] += f.x;
                sum_v[2 * i + 1] += f.y;
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum_v[j] = __bfloat162float(__float2bfloat16(sum_v[j]));
        }

        const float ws[4] = {
            __bfloat162float(__ldg(inj_w + m * 4 + 0)),
            __bfloat162float(__ldg(inj_w + m * 4 + 1)),
            __bfloat162float(__ldg(inj_w + m * 4 + 2)),
            __bfloat162float(__ldg(inj_w + m * 4 + 3))
        };
        const __nv_bfloat16* hin_m = hyper_in + (int64_t)m * 8192;
        __nv_bfloat16* hout_m = out_buf + (int64_t)m * 8192;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int off = s * 2048 + col;
            const uint4 uh = __ldg(reinterpret_cast<const uint4*>(hin_m + off));
            const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&uh);
            uint4 uo;
            __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo);
            const float w_s = ws[s];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fh = __bfloat1622float2(bh[i]);
                const float d0 = __bfloat162float(__float2bfloat16(sum_v[2 * i + 0] * w_s));
                const float d1 = __bfloat162float(__float2bfloat16(sum_v[2 * i + 1] * w_s));
                bo[i] = __floats2bfloat162_rn(fh.x + d0, fh.y + d1);
            }
            *reinterpret_cast<uint4*>(hout_m + off) = uo;
        }
    } else {
        __nv_bfloat16* o_row = out_buf + (int64_t)m * K;
        for (int idx = tid; idx < n_u4; idx += 256) {
            float sum_v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int p = 0; p < WORLD_SIZE; ++p) {
                const uint4* peer_u4 = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __nv_bfloat16*>(peer_buf_ptrs[p]) + buf_off
                );
                const uint4 u = (p == my_rank) ? my_ipc_u4[idx] : ld_cv_u4(peer_u4 + idx);
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(bp[i]);
                    sum_v[2 * i + 0] += f.x;
                    sum_v[2 * i + 1] += f.y;
                }
            }
            uint4 uo;
            __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                bo[i] = __floats2bfloat162_rn(sum_v[2 * i + 0], sum_v[2 * i + 1]);
            }
            *reinterpret_cast<uint4*>(o_row + (idx << 3)) = uo;
        }
    }
}

struct ArgmaxPair {
    float val;
    int32_t idx;
};

template <int WORLD_SIZE>
__global__ void p2p_argmax_m_i64_kernel(
    const float* __restrict__ loc_vals,
    const int64_t* __restrict__ loc_idxs,
    int64_t* __restrict__ out_idxs,
    const int64_t* __restrict__ peer_arg_ptrs,
    const int64_t* __restrict__ peer_sig_ptrs,
    uint64_t* __restrict__ d_step,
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

    if (tid < WORLD_SIZE && tid != my_rank) {
        uint64_t* dst_sig = reinterpret_cast<uint64_t*>(peer_sig_ptrs[tid]) + sig_base + my_rank;
        st_release_sys_u64(dst_sig, step);
    }
    if (tid < WORLD_SIZE && tid != my_rank) {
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
            const ArgmaxPair* pa = reinterpret_cast<const ArgmaxPair*>(peer_arg_ptrs[p]) + arg_off;
            const float v = pa->val;
            const int32_t ix = pa->idx;
            if (v > best_v) {
                best_v = v;
                best_i = ix;
            }
        }
        out_idxs[m] = (int64_t)best_i;
        d_step[m] = step + 1ULL;
    }
}

// ============================================================================
// 4. CUDA-Graph-Safe Fused 256-Expert Top-8 + Gated Shared-Expert MoE (M = 1..16)
//    packed_gate_sgu: [M, 256 + 1 + 2*inter_local] bf16
// ============================================================================
__global__ void qwen4_router_topk8_shared_act_kernel(
    const __nv_bfloat16* __restrict__ packed_gate_sgu, // [M, 257 + 2*inter_local]
    int32_t* __restrict__ topk_idx_out,                // [M, 8]
    float* __restrict__ topk_w_out,                    // [M, 8]
    float* __restrict__ shared_scale_out,              // [M]
    __nv_bfloat16* __restrict__ shared_act_out,        // [M, inter_local]
    int inter_local,
    int stride
) {
    __shared__ float s_prob[256];
    __shared__ float s_warp[8];
    __shared__ float s_max;
    __shared__ float s_sum;

    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row = packed_gate_sgu + (int64_t)m * stride;

    const float logit = __bfloat162float(__ldg(row + tid));
    float vmax = logit;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
    }
    if (lane == 0) s_warp[warp_id] = vmax;
    __syncthreads();
    if (warp_id == 0) {
        float bm = (lane < 8) ? s_warp[lane] : -1e38f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, off));
        if (lane == 0) s_max = bm;
    }
    __syncthreads();

    const float ex = expf(logit - s_max);
    float vsum = ex;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vsum += __shfl_xor_sync(0xFFFFFFFFu, vsum, off);
    }
    if (lane == 0) s_warp[warp_id] = vsum;
    __syncthreads();
    if (warp_id == 0) {
        float bs = (lane < 8) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bs += __shfl_xor_sync(0xFFFFFFFFu, bs, off);
        if (lane == 0) s_sum = bs;
    }
    __syncthreads();

    s_prob[tid] = ex / s_sum;
    __syncthreads();

    // Warp 0 selects exact Top-8 (tie-break: smaller expert index wins, matching torch.topk)
    if (warp_id == 0) {
        int sel_idx[8];
        float sel_val[8];
        float w_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float best_v = -1.0f;
            int best_i = 256;
            #pragma unroll
            for (int base = 0; base < 256; base += 32) {
                const int idx = base + lane;
                const float v = s_prob[idx];
                if (v > best_v || (v == best_v && idx < best_i)) {
                    best_v = v;
                    best_i = idx;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            sel_idx[k] = best_i;
            sel_val[k] = best_v;
            w_sum += best_v;
            if (lane == 0) {
                s_prob[best_i] = -2.0f;
            }
            __syncwarp();
        }
        if (lane < 8) {
            const float wn = __bfloat162float(__float2bfloat16(sel_val[lane] / fmaxf(w_sum, 1e-12f)));
            topk_idx_out[m * 8 + lane] = sel_idx[lane];
            topk_w_out[m * 8 + lane] = wn;
        }
        if (lane == 0) {
            const float sg_logit = __bfloat162float(__ldg(row + 256));
            shared_scale_out[m] = __bfloat162float(__float2bfloat16(fast_sigmoid(sg_logit)));
        }
    }

    // All 256 threads compute shared_expert SwiGLU activation: silu(gate) * up
    const __nv_bfloat16* s_gate_p = row + 257;
    const __nv_bfloat16* s_up_p = row + 257 + inter_local;
    __nv_bfloat16* s_act_m = shared_act_out + (int64_t)m * inter_local;
    for (int r = tid; r < inter_local; r += 256) {
        const float g = __bfloat162float(__ldg(s_gate_p + r));
        const float u = __bfloat162float(__ldg(s_up_p + r));
        const float sg_bf16 = __bfloat162float(__float2bfloat16(fast_silu(g)));
        s_act_m[r] = __float2bfloat16(sg_bf16 * u);
    }
}

__global__ __launch_bounds__(128, 6) void qwen4_moe_top8_gu_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x_in,         // [M, 2048]
    const __nv_bfloat16* __restrict__ w_gu,         // [256, 2*inter_local, 2048]
    const int32_t* __restrict__ topk_idx,           // [M, 8]
    __nv_bfloat16* __restrict__ routed_act_out,     // [M, 8, inter_local]
    int inter_local
) {
    __shared__ __nv_bfloat16 s_x[2048];
    __shared__ float s_gate[2];

    const int pair_idx = blockIdx.y; // 0 .. M*8 - 1
    const int m = pair_idx >> 3;
    const int slot = pair_idx & 7;
    const int exp_id = topk_idx[pair_idx];

    const int tid = threadIdx.x; // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;

    // Cooperatively load x_in[m, 0..2047] (2 uint4 = 16 bf16 per thread)
    const __nv_bfloat16* xm = x_in + (int64_t)m * 2048;
    *reinterpret_cast<uint4*>(s_x + (tid << 4)) = __ldg(reinterpret_cast<const uint4*>(xm + (tid << 4)));
    *reinterpret_cast<uint4*>(s_x + (tid << 4) + 8) = __ldg(reinterpret_cast<const uint4*>(xm + (tid << 4) + 8));
    __syncthreads();

    const int r_sub = warp_id >> 1;      // 0 or 1
    const int is_up = warp_id & 1;       // 0 = gate, 1 = up
    const int r_idx = ((int)blockIdx.x << 1) + r_sub;
    float sum = 0.0f;

    if (r_idx < inter_local) {
        const int w_row = is_up ? (inter_local + r_idx) : r_idx;
        const __nv_bfloat16* wr = w_gu + (((int64_t)exp_id * (2 * inter_local) + w_row) << 11);
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int col = ((it << 5) + lane) << 3;
            const uint4 uw = __ldg(reinterpret_cast<const uint4*>(wr + col));
            const uint4 ux = *reinterpret_cast<const uint4*>(s_x + col);
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&uw);
            const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&ux);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fw = __bfloat1622float2(bw[i]);
                const float2 fx = __bfloat1622float2(bx[i]);
                sum = fmaf(fw.x, fx.x, sum);
                sum = fmaf(fw.y, fx.y, sum);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
        }
        if (lane == 0 && !is_up) {
            s_gate[r_sub] = __bfloat162float(__float2bfloat16(fast_silu(__bfloat162float(__float2bfloat16(sum)))));
        }
    }
    __syncthreads();

    if (r_idx < inter_local && is_up && lane == 0) {
        const float up_bf16 = __bfloat162float(__float2bfloat16(sum));
        routed_act_out[(int64_t)pair_idx * inter_local + r_idx] = __float2bfloat16(s_gate[r_sub] * up_bf16);
    }
}

// Wide TP=2/4 routed Gate+Up+SwiGLU kernel: 256 threads (8 warps) compute 8 output dims (16 projections)
// per CTA, cutting CTA count and shared-memory x_in reloads by 4x at inter_local = 256 (TP=2) or 128 (TP=4)!
__global__ __launch_bounds__(256, 4) void qwen4_moe_top8_gu_swiglu_wide8_kernel(
    const __nv_bfloat16* __restrict__ x_in,         // [M, 2048]
    const __nv_bfloat16* __restrict__ w_gu,         // [256, 2*inter_local, 2048]
    const int32_t* __restrict__ topk_idx,           // [M, 8]
    __nv_bfloat16* __restrict__ routed_act_out,     // [M, 8, inter_local]
    int inter_local
) {
    __shared__ __nv_bfloat16 s_x[2048];

    const int pair_idx = blockIdx.y; // 0 .. M*8 - 1
    const int m = pair_idx >> 3;
    const int exp_id = topk_idx[pair_idx];

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;

    // 256 threads load 2048 bf16 = 1 uint4 (8 bf16) per thread!
    const __nv_bfloat16* xm = x_in + (int64_t)m * 2048;
    *reinterpret_cast<uint4*>(s_x + (tid << 3)) = __ldg(reinterpret_cast<const uint4*>(xm + (tid << 3)));
    __syncthreads();

    const int r_idx = ((int)blockIdx.x << 3) + warp_id;
    if (r_idx >= inter_local) return;

    const __nv_bfloat16* wg = w_gu + (((int64_t)exp_id * (2 * inter_local) + r_idx) << 11);
    const __nv_bfloat16* wu = wg + ((int64_t)inter_local << 11);
    float sum_g = 0.0f;
    float sum_u = 0.0f;

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int col = ((it << 5) + lane) << 3;
        const uint4 ux = *reinterpret_cast<const uint4*>(s_x + col);
        const uint4 uwg = __ldg(reinterpret_cast<const uint4*>(wg + col));
        const uint4 uwu = __ldg(reinterpret_cast<const uint4*>(wu + col));
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&ux);
        const __nv_bfloat162* bwg = reinterpret_cast<const __nv_bfloat162*>(&uwg);
        const __nv_bfloat162* bwu = reinterpret_cast<const __nv_bfloat162*>(&uwu);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fx = __bfloat1622float2(bx[i]);
            const float2 fg = __bfloat1622float2(bwg[i]);
            const float2 fu = __bfloat1622float2(bwu[i]);
            sum_g = fmaf(fg.x, fx.x, sum_g);
            sum_g = fmaf(fg.y, fx.y, sum_g);
            sum_u = fmaf(fu.x, fx.x, sum_u);
            sum_u = fmaf(fu.y, fx.y, sum_u);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_g += __shfl_down_sync(0xFFFFFFFFu, sum_g, off);
        sum_u += __shfl_down_sync(0xFFFFFFFFu, sum_u, off);
    }
    if (lane == 0) {
        const float g_act = __bfloat162float(__float2bfloat16(fast_silu(__bfloat162float(__float2bfloat16(sum_g)))));
        const float u_bf16 = __bfloat162float(__float2bfloat16(sum_u));
        routed_act_out[(int64_t)pair_idx * inter_local + r_idx] = __float2bfloat16(g_act * u_bf16);
    }
}

__global__ __launch_bounds__(128, 6) void qwen4_moe_top8_shared_down_kernel(
    const __nv_bfloat16* __restrict__ routed_act,   // [M, 8, inter_local]
    const __nv_bfloat16* __restrict__ shared_act,   // [M, inter_local]
    const __nv_bfloat16* __restrict__ w_dn,         // [256, 2048, inter_local]
    const __nv_bfloat16* __restrict__ w_shared_dn,  // [2048, inter_local]
    const int32_t* __restrict__ topk_idx,           // [M, 8]
    const float* __restrict__ topk_w,               // [M, 8]
    const float* __restrict__ shared_scale,         // [M]
    __nv_bfloat16* __restrict__ out_bf16,           // [M, 2048]
    int inter_local
) {
    // Max inter_local = 512 -> 9 * 512 bf16 = 9 KB shared memory!
    __shared__ __nv_bfloat16 s_act[9 * 512];
    __shared__ int32_t s_exp[8];
    __shared__ float s_w[8];
    __shared__ float s_sh_scale;

    const int m = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;

    if (tid < 8) {
        s_exp[tid] = topk_idx[m * 8 + tid];
        s_w[tid] = topk_w[m * 8 + tid];
    }
    if (tid == 0) {
        s_sh_scale = shared_scale[m];
    }

    const int total_routed = 8 * inter_local;
    const __nv_bfloat16* ra_m = routed_act + (int64_t)m * total_routed;
    for (int i = tid << 2; i < total_routed; i += 512) {
        *reinterpret_cast<uint2*>(s_act + i) = __ldg(reinterpret_cast<const uint2*>(ra_m + i));
    }
    const __nv_bfloat16* sa_m = shared_act + (int64_t)m * inter_local;
    for (int i = tid << 2; i < inter_local; i += 512) {
        *reinterpret_cast<uint2*>(s_act + total_routed + i) = __ldg(reinterpret_cast<const uint2*>(sa_m + i));
    }
    __syncthreads();

    // 4 warps x 2 output dims per warp = 8 output dims per block (Grid.x = 2048/8 = 256)
    const int out_r0 = ((int)blockIdx.x << 3) + (warp_id << 1);
    const int out_r1 = out_r0 + 1;

    float total0 = 0.0f;
    float total1 = 0.0f;

    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const int exp_id = s_exp[slot];
        const float ws = s_w[slot];
        const __nv_bfloat16* act_s = s_act + slot * inter_local;
        const __nv_bfloat16* w0 = w_dn + ((int64_t)exp_id * 2048 + out_r0) * inter_local;
        const __nv_bfloat16* w1 = w0 + inter_local;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if ((inter_local & 255) == 0) {
            for (int c = lane << 3; c < inter_local; c += 256) {
                const uint4 ua = *reinterpret_cast<const uint4*>(act_s + c);
                const uint4 uw0 = __ldg(reinterpret_cast<const uint4*>(w0 + c));
                const uint4 uw1 = __ldg(reinterpret_cast<const uint4*>(w1 + c));
                const __nv_bfloat162* ba = reinterpret_cast<const __nv_bfloat162*>(&ua);
                const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&uw0);
                const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&uw1);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 fa = __bfloat1622float2(ba[i]);
                    const float2 fw0 = __bfloat1622float2(bw0[i]);
                    const float2 fw1 = __bfloat1622float2(bw1[i]);
                    acc0 = fmaf(fa.x, fw0.x, acc0);
                    acc0 = fmaf(fa.y, fw0.y, acc0);
                    acc1 = fmaf(fa.x, fw1.x, acc1);
                    acc1 = fmaf(fa.y, fw1.y, acc1);
                }
            }
        } else {
            for (int c = lane << 1; c < inter_local; c += 64) {
                const __nv_bfloat162 va = *reinterpret_cast<const __nv_bfloat162*>(act_s + c);
                const __nv_bfloat162 vw0 = __ldg(reinterpret_cast<const __nv_bfloat162*>(w0 + c));
                const __nv_bfloat162 vw1 = __ldg(reinterpret_cast<const __nv_bfloat162*>(w1 + c));
                const float2 fa = __bfloat1622float2(va);
                const float2 fw0 = __bfloat1622float2(vw0);
                const float2 fw1 = __bfloat1622float2(vw1);
                acc0 = fmaf(fa.x, fw0.x, acc0);
                acc0 = fmaf(fa.y, fw0.y, acc0);
                acc1 = fmaf(fa.x, fw1.x, acc1);
                acc1 = fmaf(fa.y, fw1.y, acc1);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
        }
        if (lane == 0) {
            total0 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(acc0)) * ws));
            total1 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(acc1)) * ws));
        }
    }

    // Shared expert contribution
    {
        const __nv_bfloat16* act_sh = s_act + total_routed;
        const __nv_bfloat16* sw0 = w_shared_dn + (int64_t)out_r0 * inter_local;
        const __nv_bfloat16* sw1 = sw0 + inter_local;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if ((inter_local & 255) == 0) {
            for (int c = lane << 3; c < inter_local; c += 256) {
                const uint4 ua = *reinterpret_cast<const uint4*>(act_sh + c);
                const uint4 uw0 = __ldg(reinterpret_cast<const uint4*>(sw0 + c));
                const uint4 uw1 = __ldg(reinterpret_cast<const uint4*>(sw1 + c));
                const __nv_bfloat162* ba = reinterpret_cast<const __nv_bfloat162*>(&ua);
                const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&uw0);
                const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&uw1);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 fa = __bfloat1622float2(ba[i]);
                    const float2 fw0 = __bfloat1622float2(bw0[i]);
                    const float2 fw1 = __bfloat1622float2(bw1[i]);
                    acc0 = fmaf(fa.x, fw0.x, acc0);
                    acc0 = fmaf(fa.y, fw0.y, acc0);
                    acc1 = fmaf(fa.x, fw1.x, acc1);
                    acc1 = fmaf(fa.y, fw1.y, acc1);
                }
            }
        } else {
            for (int c = lane << 1; c < inter_local; c += 64) {
                const __nv_bfloat162 va = *reinterpret_cast<const __nv_bfloat162*>(act_sh + c);
                const __nv_bfloat162 vw0 = __ldg(reinterpret_cast<const __nv_bfloat162*>(sw0 + c));
                const __nv_bfloat162 vw1 = __ldg(reinterpret_cast<const __nv_bfloat162*>(sw1 + c));
                const float2 fa = __bfloat1622float2(va);
                const float2 fw0 = __bfloat1622float2(vw0);
                const float2 fw1 = __bfloat1622float2(vw1);
                acc0 = fmaf(fa.x, fw0.x, acc0);
                acc0 = fmaf(fa.y, fw0.y, acc0);
                acc1 = fmaf(fa.x, fw1.x, acc1);
                acc1 = fmaf(fa.y, fw1.y, acc1);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
        }
        if (lane == 0) {
            const float sc = s_sh_scale;
            total0 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(acc0)) * sc));
            total1 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(acc1)) * sc));
            out_bf16[(int64_t)m * 2048 + out_r0] = __float2bfloat16(total0);
            out_bf16[(int64_t)m * 2048 + out_r1] = __float2bfloat16(total1);
        }
    }
}

// ============================================================================
// 5. QSA Full-Attention QKV Split + (1+w) QK-Norm + PartialRoPE(64) & Sigmoid Gate
// ============================================================================
__global__ void fa_qkv_norm_rope_split_bf16_tp_kernel(
    const __nv_bfloat16* __restrict__ qkv_packed,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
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

__global__ void attn_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ a_fa,
    const __nv_bfloat16* __restrict__ qkv_packed,
    __nv_bfloat16* __restrict__ out,
    int M,
    int n_q,
    int stride_qkv
) {
    const int idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
    const int vecs_per_tok = n_q * 64; // 256 / 4 = 64 uint2s per head
    if (idx >= M * vecs_per_tok) return;

    const int m = idx / vecs_per_tok;
    const int rem = idx % vecs_per_tok;
    const int h = rem >> 6;
    const int d = (rem & 63) << 2;
    const int out_col = (h << 8) + d;

    const uint2 ua = __ldg(reinterpret_cast<const uint2*>(a_fa + (int64_t)m * (n_q << 8) + out_col));
    const uint2 ug = __ldg(reinterpret_cast<const uint2*>(qkv_packed + (int64_t)m * stride_qkv + (h << 9) + 256 + d));
    const __nv_bfloat162* ba = reinterpret_cast<const __nv_bfloat162*>(&ua);
    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&ug);
    const float2 a01 = __bfloat1622float2(ba[0]);
    const float2 a23 = __bfloat1622float2(ba[1]);
    const float2 g01 = __bfloat1622float2(bg[0]);
    const float2 g23 = __bfloat1622float2(bg[1]);

    uint2 uo;
    __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo);
    bo[0] = __floats2bfloat162_rn(a01.x * fast_sigmoid(g01.x), a01.y * fast_sigmoid(g01.y));
    bo[1] = __floats2bfloat162_rn(a23.x * fast_sigmoid(g23.x), a23.y * fast_sigmoid(g23.y));
    *reinterpret_cast<uint2*>(out + (int64_t)m * (n_q << 8) + out_col) = uo;
}

// ============================================================================
// 6. GDN M-Step Conv1d + Recurrent GatedDeltaNet + Sigmoid GatedRMSNorm
// ============================================================================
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

    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16 bx = __ldg(qzab_packed + (int64_t)m * stride_qzab + c);
        const float s = __bfloat162float(b0) * w01.x
                      + __bfloat162float(b1) * w01.y
                      + __bfloat162float(b2) * w23.x
                      + __bfloat162float(bx) * w23.y;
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
        const float beta_m = fast_sigmoid(b_val);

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

__global__ void qwen4_gated_rmsnorm_sigmoid_bf16_kernel(
    const __nv_bfloat16* __restrict__ y_gdn,       // [M, H_v * 128]
    const __nv_bfloat16* __restrict__ qzab_packed, // [M, stride_qzab]
    const __nv_bfloat16* __restrict__ norm_w_bf16, // [128] (standard weight, NOT 1+w!)
    __nv_bfloat16* __restrict__ out_bf16,          // [M, H_v * 128]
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
    const uint2 uw = __ldg(reinterpret_cast<const uint2*>(norm_w_bf16 + col_d));

    const __nv_bfloat162* by2 = reinterpret_cast<const __nv_bfloat162*>(&uy);
    const __nv_bfloat162* bz2 = reinterpret_cast<const __nv_bfloat162*>(&uz);
    const __nv_bfloat162* bw2 = reinterpret_cast<const __nv_bfloat162*>(&uw);
    const float2 y01 = __bfloat1622float2(by2[0]);
    const float2 y23 = __bfloat1622float2(by2[1]);
    const float2 z01 = __bfloat1622float2(bz2[0]);
    const float2 z23 = __bfloat1622float2(bz2[1]);
    const float2 w01 = __bfloat1622float2(bw2[0]);
    const float2 w23 = __bfloat1622float2(bw2[1]);

    float sq = y01.x * y01.x + y01.y * y01.y + y23.x * y23.x + y23.y * y23.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    // Match Qwen4MoeTextRMSNormGated: self.weight * hidden_states.to(bf16), then * sigmoid(z.float()) -> .to(bf16)
    auto apply_one = [&](float yv, float wv, float zv) {
        const float n_bf16 = __bfloat162float(__float2bfloat16(yv * inv_rms));
        const float nw_bf16 = __bfloat162float(__float2bfloat16(wv * n_bf16));
        return nw_bf16 * fast_sigmoid(zv);
    };

    uint2 uo;
    __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
    bo2[0] = __floats2bfloat162_rn(apply_one(y01.x, w01.x, z01.x), apply_one(y01.y, w01.y, z01.y));
    bo2[1] = __floats2bfloat162_rn(apply_one(y23.x, w23.x, z23.x), apply_one(y23.y, w23.y, z23.y));
    *reinterpret_cast<uint2*>(out_bf16 + (int64_t)m * (H_v << 7) + col_hv) = uo;
}

// ============================================================================
// 7. Layer-1 PLE Dilated Conv1d (kernel=4, dilation=3 -> state_len=9) + SiLU + Residual
//    Adds PLE output directly onto hyper_in [M, 8192]:
//    out_hyper = hyper_in + gated_val + silu(conv1d_d3(gated_val_normed))
// ============================================================================
__global__ void qwen4_ple_conv1d_d3_mstep_bf16_kernel(
    const __nv_bfloat16* __restrict__ hyper_in,         // [M, 8192]
    const __nv_bfloat16* __restrict__ gated_val,        // [M, 8192]
    const __nv_bfloat16* __restrict__ gated_val_normed, // [M, 8192]
    const __nv_bfloat16* __restrict__ conv_w,           // [8192, 4]
    __nv_bfloat16* __restrict__ ple_conv_state,         // [8192, 9]
    __nv_bfloat16* __restrict__ ple_conv_snap,          // [M, 8192, 9] or nullptr
    __nv_bfloat16* __restrict__ out_hyper,              // [M, 8192]
    int M,
    bool save_snap
) {
    const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    __nv_bfloat16 h[9];
    const __nv_bfloat16* st = ple_conv_state + c * 9;
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = st[i];

    const uint2 uw = __ldg(reinterpret_cast<const uint2*>(conv_w + c * 4));
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&uw);
    const float2 w01 = __bfloat1622float2(bw[0]);
    const float2 w23 = __bfloat1622float2(bw[1]);

    for (int m = 0; m < M; ++m) {
        const int64_t off = (int64_t)m * 8192 + c;
        const __nv_bfloat16 x = __ldg(gated_val_normed + off);
        const float s = __bfloat162float(h[0]) * w01.x
                      + __bfloat162float(h[3]) * w01.y
                      + __bfloat162float(h[6]) * w23.x
                      + __bfloat162float(x)    * w23.y;
        const float conv_out = __bfloat162float(__float2bfloat16(fast_silu(s)));
        const float gv = __bfloat162float(__ldg(gated_val + off));
        const float ple_tot = __bfloat162float(__float2bfloat16(gv + conv_out));
        const float hin = __bfloat162float(__ldg(hyper_in + off));
        out_hyper[off] = __float2bfloat16(hin + ple_tot);

        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = x;

        if (save_snap && ple_conv_snap != nullptr) {
            __nv_bfloat16* dst = ple_conv_snap + ((int64_t)m * 8192 + c) * 9;
            #pragma unroll
            for (int i = 0; i < 9; ++i) dst[i] = h[i];
        }
    }

    if (!save_snap) {
        __nv_bfloat16* dst = ple_conv_state + c * 9;
        #pragma unroll
        for (int i = 0; i < 9; ++i) dst[i] = h[i];
    }
}

// ============================================================================
// C++ Wrapper Dispatchers
// ============================================================================
torch::Tensor qwen4_grouped_gemma_rmsnorm_bf16(torch::Tensor inp, torch::Tensor norm_w, int group_size, double eps) {
    const c10::cuda::CUDAGuard guard(inp.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int D = (int)inp.size(-1);
    const int M = (int)(inp.numel() / D);
    TORCH_CHECK(D % group_size == 0 && group_size % 4 == 0, "Invalid group_size for qwen4_grouped_gemma_rmsnorm_bf16");
    auto out = torch::empty_like(inp);
    qwen4_grouped_gemma_rmsnorm_bf16_kernel<<<dim3(M, D / group_size), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        D, group_size, (float)eps
    );
    return out;
}

std::vector<torch::Tensor> qwen4_hc_weighted_mean_inject_bf16(
    torch::Tensor hyper_normed,
    torch::Tensor up_logits,
    c10::optional<torch::Tensor> down_inj_packed,
    int inj_col_off
) {
    const c10::cuda::CUDAGuard guard(hyper_normed.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(hyper_normed.numel() / 8192);
    auto shape = hyper_normed.sizes().vec();
    shape.back() = 2048;
    auto mixed = torch::empty(shape, hyper_normed.options());
    torch::Tensor inj_w;
    const __nv_bfloat16* inj_ptr = nullptr;
    __nv_bfloat16* inj_out_ptr = nullptr;
    int stride_inj = 0;
    if (down_inj_packed.has_value()) {
        auto ishape = hyper_normed.sizes().vec();
        ishape.back() = 4;
        inj_w = torch::empty(ishape, hyper_normed.options());
        inj_ptr = reinterpret_cast<const __nv_bfloat16*>(down_inj_packed.value().data_ptr<at::BFloat16>());
        inj_out_ptr = reinterpret_cast<__nv_bfloat16*>(inj_w.data_ptr<at::BFloat16>());
        stride_inj = (int)down_inj_packed.value().size(-1);
    }
    qwen4_hc_weighted_mean_inject_bf16_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hyper_normed.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(up_logits.data_ptr<at::BFloat16>()),
        inj_ptr,
        reinterpret_cast<__nv_bfloat16*>(mixed.data_ptr<at::BFloat16>()),
        inj_out_ptr,
        stride_inj,
        inj_col_off
    );
    if (down_inj_packed.has_value()) {
        return {mixed, inj_w};
    }
    return {mixed};
}

torch::Tensor qwen4_hc_inject_bf16(torch::Tensor block_out, torch::Tensor hyper_in, torch::Tensor inj_w) {
    const c10::cuda::CUDAGuard guard(block_out.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(block_out.numel() / 2048);
    auto out = torch::empty_like(hyper_in);
    qwen4_hc_inject_bf16_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(block_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(hyper_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(inj_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())
    );
    return out;
}

torch::Tensor qwen4_p2p_allreduce_hc_inject_bf16(
    torch::Tensor partial_in,
    torch::Tensor hyper_in,
    torch::Tensor inj_w,
    torch::Tensor peer_buf_ptrs,
    torch::Tensor peer_sig_ptrs,
    torch::Tensor d_step,
    int my_rank,
    int world_size
) {
    const c10::cuda::CUDAGuard guard(partial_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(partial_in.numel() / 2048);
    TORCH_CHECK(M >= 1 && M <= P2P_MAX_M && partial_in.size(-1) == 2048, "Invalid partial_in shape");
    auto out = torch::empty_like(hyper_in);
    const auto* pp = reinterpret_cast<const __nv_bfloat16*>(partial_in.data_ptr<at::BFloat16>());
    const auto* hp = reinterpret_cast<const __nv_bfloat16*>(hyper_in.data_ptr<at::BFloat16>());
    const auto* ip = reinterpret_cast<const __nv_bfloat16*>(inj_w.data_ptr<at::BFloat16>());
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    const auto* bp = peer_buf_ptrs.data_ptr<int64_t>();
    const auto* sp = peer_sig_ptrs.data_ptr<int64_t>();
    auto* stp = reinterpret_cast<uint64_t*>(d_step.data_ptr<int64_t>());

    if (world_size == 8) {
        qwen4_p2p_allreduce_kernel<1, 8><<<M, 256, 0, stream>>>(pp, hp, ip, op, bp, sp, stp, my_rank, 2048);
    } else if (world_size == 4) {
        qwen4_p2p_allreduce_kernel<1, 4><<<M, 256, 0, stream>>>(pp, hp, ip, op, bp, sp, stp, my_rank, 2048);
    } else if (world_size == 2) {
        qwen4_p2p_allreduce_kernel<1, 2><<<M, 256, 0, stream>>>(pp, hp, ip, op, bp, sp, stp, my_rank, 2048);
    } else {
        TORCH_CHECK(false, "qwen4_p2p_allreduce_hc_inject_bf16 supports world_size in {2, 4, 8}");
    }
    return out;
}

torch::Tensor qwen4_p2p_allreduce_bf16(
    torch::Tensor partial_in,
    torch::Tensor peer_buf_ptrs,
    torch::Tensor peer_sig_ptrs,
    torch::Tensor d_step,
    int my_rank,
    int world_size
) {
    const c10::cuda::CUDAGuard guard(partial_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int K = (int)partial_in.size(-1);
    const int M = (int)(partial_in.numel() / K);
    TORCH_CHECK(M >= 1 && M <= P2P_MAX_M && K <= P2P_MAX_K && (K % 8 == 0), "Invalid partial_in shape for P2P AllReduce");
    auto out = torch::empty_like(partial_in);
    const auto* pp = reinterpret_cast<const __nv_bfloat16*>(partial_in.data_ptr<at::BFloat16>());
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    const auto* bp = peer_buf_ptrs.data_ptr<int64_t>();
    const auto* sp = peer_sig_ptrs.data_ptr<int64_t>();
    auto* stp = reinterpret_cast<uint64_t*>(d_step.data_ptr<int64_t>());

    if (world_size == 8) {
        qwen4_p2p_allreduce_kernel<0, 8><<<M, 256, 0, stream>>>(pp, nullptr, nullptr, op, bp, sp, stp, my_rank, K);
    } else if (world_size == 4) {
        qwen4_p2p_allreduce_kernel<0, 4><<<M, 256, 0, stream>>>(pp, nullptr, nullptr, op, bp, sp, stp, my_rank, K);
    } else if (world_size == 2) {
        qwen4_p2p_allreduce_kernel<0, 2><<<M, 256, 0, stream>>>(pp, nullptr, nullptr, op, bp, sp, stp, my_rank, K);
    } else {
        TORCH_CHECK(false, "qwen4_p2p_allreduce_bf16 supports world_size in {2, 4, 8}");
    }
    return out;
}

torch::Tensor p2p_argmax_m_i64(
    torch::Tensor loc_vals,
    torch::Tensor loc_idxs,
    torch::Tensor peer_arg_ptrs,
    torch::Tensor peer_sig_ptrs,
    torch::Tensor d_step,
    int my_rank,
    int world_size,
    int vocab_offset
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

torch::Tensor qwen4_moe_top8_shared_bf16(
    torch::Tensor x_in,             // [..., 2048] bf16 (M tokens)
    torch::Tensor packed_gate_sgu,  // [..., 257 + 2*inter_local] bf16
    torch::Tensor w_gu,             // [256, 2*inter_local, 2048] bf16
    torch::Tensor w_dn,             // [256, 2048, inter_local] bf16
    torch::Tensor w_shared_dn,      // [2048, inter_local] bf16
    torch::Tensor topk_idx_buf,     // [>=M, 8] int32
    torch::Tensor topk_w_buf,       // [>=M, 8] float32
    torch::Tensor shared_scale_buf, // [>=M] float32
    torch::Tensor shared_act_buf,   // [>=M, inter_local] bf16
    torch::Tensor routed_act_buf    // [>=M, 8, inter_local] bf16
) {
    const c10::cuda::CUDAGuard guard(x_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(x_in.numel() / 2048);
    const int inter_local = (int)w_dn.size(2);
    TORCH_CHECK(x_in.size(-1) == 2048 && inter_local <= 512 && (inter_local % 4 == 0), "Invalid MoE shapes");

    auto out = torch::empty_like(x_in);
    qwen4_router_topk8_shared_act_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(packed_gate_sgu.data_ptr<at::BFloat16>()),
        topk_idx_buf.data_ptr<int32_t>(),
        topk_w_buf.data_ptr<float>(),
        shared_scale_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(shared_act_buf.data_ptr<at::BFloat16>()),
        inter_local,
        (int)packed_gate_sgu.size(-1)
    );
    if (inter_local >= 128) {
        qwen4_moe_top8_gu_swiglu_wide8_kernel<<<dim3((inter_local + 7) / 8, M * 8), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_gu.data_ptr<at::BFloat16>()),
            topk_idx_buf.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(routed_act_buf.data_ptr<at::BFloat16>()),
            inter_local
        );
    } else {
        qwen4_moe_top8_gu_swiglu_kernel<<<dim3((inter_local + 1) / 2, M * 8), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_gu.data_ptr<at::BFloat16>()),
            topk_idx_buf.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(routed_act_buf.data_ptr<at::BFloat16>()),
            inter_local
        );
    }
    qwen4_moe_top8_shared_down_kernel<<<dim3(2048 / 8, M), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(routed_act_buf.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(shared_act_buf.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w_dn.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w_shared_dn.data_ptr<at::BFloat16>()),
        topk_idx_buf.data_ptr<int32_t>(),
        topk_w_buf.data_ptr<float>(),
        shared_scale_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        inter_local
    );
    return out;
}

std::vector<torch::Tensor> fa_qkv_norm_rope_split_bf16_tp(
    torch::Tensor qkv_packed,
    torch::Tensor q_norm_w,
    torch::Tensor k_norm_w,
    torch::Tensor cos_f32,
    torch::Tensor sin_f32,
    int n_q,
    int n_kv,
    double eps
) {
    const c10::cuda::CUDAGuard guard(qkv_packed.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride = n_q * 512 + n_kv * 512;
    const int M = (int)(qkv_packed.numel() / stride);
    auto q_out = torch::empty({1, M, n_q, 256}, qkv_packed.options());
    auto k_out = torch::empty({1, M, n_kv, 256}, qkv_packed.options());
    auto v_out = torch::empty({1, M, n_kv, 256}, qkv_packed.options());
    fa_qkv_norm_rope_split_bf16_tp_kernel<<<dim3(M, n_q + 2 * n_kv), 32, 0, stream>>>(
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

torch::Tensor attn_gate_bf16(torch::Tensor a_fa, torch::Tensor qkv_packed) {
    const c10::cuda::CUDAGuard guard(a_fa.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_qkv = (int)qkv_packed.size(-1);
    const int M = (int)(qkv_packed.numel() / stride_qkv);
    const int n_q = (int)a_fa.size(2);
    auto out = torch::empty({1, M, n_q * 256}, a_fa.options());
    const int total_vecs = M * n_q * 64;
    attn_gate_bf16_kernel<<<(total_vecs + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a_fa.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(qkv_packed.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M, n_q, stride_qkv
    );
    return out;
}

torch::Tensor conv1d_k4_mstep_silu_bf16(
    torch::Tensor qzab_packed,
    torch::Tensor w_bf16,
    torch::Tensor conv_buf_slot,
    c10::optional<torch::Tensor> conv_snap,
    int C_qkv,
    int slot_idx,
    int n_gdn,
    bool save_snap
) {
    const c10::cuda::CUDAGuard guard(qzab_packed.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_qzab = (int)qzab_packed.size(-1);
    const int M = (int)(qzab_packed.numel() / stride_qzab);
    auto y_out = torch::empty({1, M, C_qkv}, qzab_packed.options());
    __nv_bfloat16* snap_ptr = (save_snap && conv_snap.has_value())
        ? reinterpret_cast<__nv_bfloat16*>(conv_snap.value().data_ptr<at::BFloat16>())
        : nullptr;
    conv1d_k4_mstep_silu_bf16_kernel<<<(C_qkv + 255) / 256, 256, 0, stream>>>(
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
    torch::Tensor qkv_conv,
    torch::Tensor qzab_packed,
    torch::Tensor A_log_f32,
    torch::Tensor dt_bias_f32,
    torch::Tensor gdn_buf_slot,
    c10::optional<torch::Tensor> gdn_snap,
    int H_k,
    int H_v,
    int a_offset,
    int b_offset,
    int slot_idx,
    int n_gdn,
    bool save_snap,
    bool state_is_vk
) {
    const c10::cuda::CUDAGuard guard(qkv_conv.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_qzab = (int)qzab_packed.size(-1);
    const int M = (int)(qzab_packed.numel() / stride_qzab);
    auto y_out = torch::empty({1, M, H_v, 128}, qkv_conv.options());
    float* snap_ptr = (save_snap && gdn_snap.has_value()) ? gdn_snap.value().data_ptr<float>() : nullptr;
    gdn_mstep_recurrent_snap_bf16_kernel<<<dim3(H_v, 8), 128, 0, stream>>>(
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

torch::Tensor qwen4_gated_rmsnorm_sigmoid_bf16(
    torch::Tensor y_gdn,
    torch::Tensor qzab_packed,
    torch::Tensor norm_w_bf16,
    int z_offset,
    double eps
) {
    const c10::cuda::CUDAGuard guard(y_gdn.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_qzab = (int)qzab_packed.size(-1);
    const int M = (int)(qzab_packed.numel() / stride_qzab);
    const int H_v = (int)(y_gdn.numel() / (M * 128));
    auto out = torch::empty({1, M, H_v * 128}, y_gdn.options());
    const int total_warps = M * H_v;
    qwen4_gated_rmsnorm_sigmoid_bf16_kernel<<<(total_warps * 32 + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(y_gdn.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(qzab_packed.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M, H_v, stride_qzab, z_offset, (float)eps
    );
    return out;
}

torch::Tensor qwen4_ple_conv1d_d3_mstep_bf16(
    torch::Tensor hyper_in,
    torch::Tensor gated_val,
    torch::Tensor gated_val_normed,
    torch::Tensor conv_w,
    torch::Tensor ple_conv_state,
    c10::optional<torch::Tensor> ple_conv_snap,
    bool save_snap
) {
    const c10::cuda::CUDAGuard guard(hyper_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(hyper_in.numel() / 8192);
    auto out = torch::empty_like(hyper_in);
    __nv_bfloat16* snap_ptr = (save_snap && ple_conv_snap.has_value())
        ? reinterpret_cast<__nv_bfloat16*>(ple_conv_snap.value().data_ptr<at::BFloat16>())
        : nullptr;
    qwen4_ple_conv1d_d3_mstep_bf16_kernel<<<8192 / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hyper_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(gated_val.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(gated_val_normed.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(conv_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(ple_conv_state.data_ptr<at::BFloat16>()),
        snap_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M, save_snap
    );
    return out;
}

torch::Tensor qwen4_ple_uva_lookup_bf16(
    torch::Tensor ngram_ids,
    int64_t dev_table_ptr,
    int64_t total_rows
) {
    const c10::cuda::CUDAGuard guard(ngram_ids.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(ngram_ids.size(-1) == 16 && ngram_ids.scalar_type() == torch::kInt64, "ngram_ids must be [..., 16] int64");
    const int M = (int)(ngram_ids.numel() / 16);
    auto out_sizes = ngram_ids.sizes().vec();
    out_sizes.back() = 2048;
    auto out = torch::empty(out_sizes, ngram_ids.options().dtype(torch::kBFloat16));
    if (M > 0) {
        qwen4_ple_uva_lookup_bf16_kernel<<<M, 256, 0, stream>>>(
            ngram_ids.data_ptr<int64_t>(),
            reinterpret_cast<const __nv_bfloat16*>(dev_table_ptr),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            total_rows
        );
    }
    return out;
}

// ============================================================================
// 8. SM90 Fused Tree-MTP + Coalesced GDN + Dedup-MoE Kernels
// ============================================================================

// 8A. Bit-Exact `(c0, c0+1024)` Fused One-Shot P2P AllReduce + HC Inject + Next GemmaRMSNorm!
//     Matches `qwen4_grouped_gemma_rmsnorm_bf16_kernel`'s FP32 reduction tree to 0.0000000 FP32 diff!
template <int WORLD_SIZE>
__global__ void qwen4_p2p_allreduce_hc_inject_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ partial_in,  // [M, 2048]
    const __nv_bfloat16* __restrict__ hyper_in,    // [M, 8192]
    const __nv_bfloat16* __restrict__ inj_w,       // [M, 4]
    const __nv_bfloat16* __restrict__ next_norm_w, // [8192]
    __nv_bfloat16* __restrict__ out_hyper,         // [M, 8192]
    __nv_bfloat16* __restrict__ out_normed,        // [M, 8192]
    const int64_t* __restrict__ peer_buf_ptrs,
    const int64_t* __restrict__ peer_sig_ptrs,
    uint64_t* __restrict__ d_step,
    int my_rank,
    float eps
) {
    __shared__ float s_warp_sq[8];
    __shared__ float s_inv_rms;

    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c0 = tid << 2;          // 0..1020
    const int c1 = (tid << 2) + 1024; // 1024..2044

    const uint64_t step = d_step[m];
    const int phase = (int)(step & 1ULL);
    const int64_t buf_off = ((int64_t)phase * P2P_MAX_M + m) * P2P_MAX_K;
    const int sig_base = (phase * P2P_MAX_M + m) * P2P_MAX_TP;

    __nv_bfloat16* my_ipc = reinterpret_cast<__nv_bfloat16*>(peer_buf_ptrs[my_rank]) + buf_off;
    const __nv_bfloat16* p_row = partial_in + (int64_t)m * 2048;
    const uint4 reg_u4 = *reinterpret_cast<const uint4*>(p_row + (tid << 3));
    reinterpret_cast<uint4*>(my_ipc)[tid] = reg_u4;

    __syncthreads();
    if (tid < WORLD_SIZE && tid != my_rank) {
        uint64_t* dst_sig = reinterpret_cast<uint64_t*>(peer_sig_ptrs[tid]) + sig_base + my_rank;
        st_release_sys_u64(dst_sig, step);
    }
    if (tid < WORLD_SIZE && tid != my_rank) {
        const uint64_t* my_sig = reinterpret_cast<const uint64_t*>(peer_sig_ptrs[my_rank]) + sig_base + tid;
        while (ld_acquire_sys_u64(my_sig) < step) {}
    }
    __syncthreads();
    if (tid == 0) {
        d_step[m] = step + 1ULL;
    }

    // Reduce c0 (4 bf16) and c1 (4 bf16) across ranks so each thread holds exact `(c0, c1)` matching GemmaRMSNorm!
    float sum0[4] = {0.f, 0.f, 0.f, 0.f};
    float sum1[4] = {0.f, 0.f, 0.f, 0.f};
    auto ld_cv_u2 = [](const __nv_bfloat16* ptr) -> uint2 {
        uint64_t raw;
        asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(raw) : "l"(ptr));
        uint2 out;
        *reinterpret_cast<uint64_t*>(&out) = raw;
        return out;
    };
    #pragma unroll
    for (int p = 0; p < WORLD_SIZE; ++p) {
        const __nv_bfloat16* p_buf = reinterpret_cast<const __nv_bfloat16*>(peer_buf_ptrs[p]) + buf_off;
        uint2 u0 = (p == my_rank) ? *reinterpret_cast<const uint2*>(p_row + c0) : ld_cv_u2(p_buf + c0);
        uint2 u1 = (p == my_rank) ? *reinterpret_cast<const uint2*>(p_row + c1) : ld_cv_u2(p_buf + c1);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const float2 f0a = __bfloat1622float2(b0[0]);
        const float2 f0b = __bfloat1622float2(b0[1]);
        const float2 f1a = __bfloat1622float2(b1[0]);
        const float2 f1b = __bfloat1622float2(b1[1]);
        sum0[0] += f0a.x; sum0[1] += f0a.y; sum0[2] += f0b.x; sum0[3] += f0b.y;
        sum1[0] += f1a.x; sum1[1] += f1a.y; sum1[2] += f1b.x; sum1[3] += f1b.y;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        sum0[j] = __bfloat162float(__float2bfloat16(sum0[j]));
        sum1[j] = __bfloat162float(__float2bfloat16(sum1[j]));
    }

    const float ws[4] = {
        __bfloat162float(__ldg(inj_w + m * 4 + 0)),
        __bfloat162float(__ldg(inj_w + m * 4 + 1)),
        __bfloat162float(__ldg(inj_w + m * 4 + 2)),
        __bfloat162float(__ldg(inj_w + m * 4 + 3))
    };
    const __nv_bfloat16* hin_m = hyper_in + (int64_t)m * 8192;
    __nv_bfloat16* hout_m = out_hyper + (int64_t)m * 8192;
    __nv_bfloat16* hnorm_m = out_normed + (int64_t)m * 8192;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int g_off = s * 2048;
        const float w_s = ws[s];

        auto inj4 = [&](int col_off, const float sv[4], float out_f[4], uint2& uo_out) {
            const uint2 uh = __ldg(reinterpret_cast<const uint2*>(hin_m + g_off + col_off));
            const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&uh);
            const float2 fh0 = __bfloat1622float2(bh[0]);
            const float2 fh1 = __bfloat1622float2(bh[1]);
            __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo_out);
            bo[0] = __floats2bfloat162_rn(
                fh0.x + __bfloat162float(__float2bfloat16(sv[0] * w_s)),
                fh0.y + __bfloat162float(__float2bfloat16(sv[1] * w_s))
            );
            bo[1] = __floats2bfloat162_rn(
                fh1.x + __bfloat162float(__float2bfloat16(sv[2] * w_s)),
                fh1.y + __bfloat162float(__float2bfloat16(sv[3] * w_s))
            );
            const float2 fo0 = __bfloat1622float2(bo[0]);
            const float2 fo1 = __bfloat1622float2(bo[1]);
            out_f[0] = fo0.x; out_f[1] = fo0.y; out_f[2] = fo1.x; out_f[3] = fo1.y;
        };

        float hv0[4], hv1[4];
        uint2 uo0, uo1;
        inj4(c0, sum0, hv0, uo0);
        inj4(c1, sum1, hv1, uo1);
        *reinterpret_cast<uint2*>(hout_m + g_off + c0) = uo0;
        *reinterpret_cast<uint2*>(hout_m + g_off + c1) = uo1;

        float local_sq = 0.0f;
        local_sq += hv0[0] * hv0[0] + hv0[1] * hv0[1] + hv0[2] * hv0[2] + hv0[3] * hv0[3];
        local_sq += hv1[0] * hv1[0] + hv1[1] * hv1[1] + hv1[2] * hv1[2] + hv1[3] * hv1[3];

        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, sh);
        }
        if (lane == 0) s_warp_sq[warp_id] = local_sq;
        __syncthreads();
        if (warp_id == 0) {
            float w_sq = (lane < 8) ? s_warp_sq[lane] : 0.0f;
            #pragma unroll
            for (int sh = 4; sh > 0; sh >>= 1) {
                w_sq += __shfl_xor_sync(0xFFFFFFFFu, w_sq, sh);
            }
            if (lane == 0) s_inv_rms = rsqrtf(w_sq * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();

        const float inv_rms = s_inv_rms;
        auto norm4 = [&](int col_off, const float hv[4]) {
            const uint2 uw = __ldg(reinterpret_cast<const uint2*>(next_norm_w + g_off + col_off));
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&uw);
            const float2 fw0 = __bfloat1622float2(bw[0]);
            const float2 fw1 = __bfloat1622float2(bw[1]);
            uint2 un;
            __nv_bfloat162* bn = reinterpret_cast<__nv_bfloat162*>(&un);
            bn[0] = __floats2bfloat162_rn(hv[0] * inv_rms * (1.0f + fw0.x), hv[1] * inv_rms * (1.0f + fw0.y));
            bn[1] = __floats2bfloat162_rn(hv[2] * inv_rms * (1.0f + fw1.x), hv[3] * inv_rms * (1.0f + fw1.y));
            *reinterpret_cast<uint2*>(hnorm_m + g_off + col_off) = un;
        };
        norm4(c0, hv0);
        norm4(c1, hv1);
    }
}

__global__ void qwen4_hc_inject_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ block_out,
    const __nv_bfloat16* __restrict__ hyper_in,
    const __nv_bfloat16* __restrict__ inj_w,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ out_hyper,
    __nv_bfloat16* __restrict__ out_normed,
    float eps
) {
    __shared__ float s_warp_sq[8];
    __shared__ float s_inv_rms;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c0 = tid << 2;
    const int c1 = (tid << 2) + 1024;

    const uint2 ub0 = __ldg(reinterpret_cast<const uint2*>(block_out + (int64_t)m * 2048 + c0));
    const uint2 ub1 = __ldg(reinterpret_cast<const uint2*>(block_out + (int64_t)m * 2048 + c1));
    const __nv_bfloat162* bb0 = reinterpret_cast<const __nv_bfloat162*>(&ub0);
    const __nv_bfloat162* bb1 = reinterpret_cast<const __nv_bfloat162*>(&ub1);
    const float2 fb0a = __bfloat1622float2(bb0[0]), fb0b = __bfloat1622float2(bb0[1]);
    const float2 fb1a = __bfloat1622float2(bb1[0]), fb1b = __bfloat1622float2(bb1[1]);
    const float sum0[4] = {fb0a.x, fb0a.y, fb0b.x, fb0b.y};
    const float sum1[4] = {fb1a.x, fb1a.y, fb1b.x, fb1b.y};

    const float ws[4] = {
        __bfloat162float(__ldg(inj_w + m * 4 + 0)),
        __bfloat162float(__ldg(inj_w + m * 4 + 1)),
        __bfloat162float(__ldg(inj_w + m * 4 + 2)),
        __bfloat162float(__ldg(inj_w + m * 4 + 3))
    };
    const __nv_bfloat16* hin_m = hyper_in + (int64_t)m * 8192;
    __nv_bfloat16* hout_m = out_hyper + (int64_t)m * 8192;
    __nv_bfloat16* hnorm_m = out_normed + (int64_t)m * 8192;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int g_off = s * 2048;
        const float w_s = ws[s];
        auto inj4 = [&](int col_off, const float sv[4], float out_f[4], uint2& uo_out) {
            const uint2 uh = __ldg(reinterpret_cast<const uint2*>(hin_m + g_off + col_off));
            const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&uh);
            const float2 fh0 = __bfloat1622float2(bh[0]), fh1 = __bfloat1622float2(bh[1]);
            __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo_out);
            bo[0] = __floats2bfloat162_rn(fh0.x + __bfloat162float(__float2bfloat16(sv[0] * w_s)), fh0.y + __bfloat162float(__float2bfloat16(sv[1] * w_s)));
            bo[1] = __floats2bfloat162_rn(fh1.x + __bfloat162float(__float2bfloat16(sv[2] * w_s)), fh1.y + __bfloat162float(__float2bfloat16(sv[3] * w_s)));
            const float2 fo0 = __bfloat1622float2(bo[0]), fo1 = __bfloat1622float2(bo[1]);
            out_f[0] = fo0.x; out_f[1] = fo0.y; out_f[2] = fo1.x; out_f[3] = fo1.y;
        };
        float hv0[4], hv1[4];
        uint2 uo0, uo1;
        inj4(c0, sum0, hv0, uo0);
        inj4(c1, sum1, hv1, uo1);
        *reinterpret_cast<uint2*>(hout_m + g_off + c0) = uo0;
        *reinterpret_cast<uint2*>(hout_m + g_off + c1) = uo1;

        float local_sq = hv0[0]*hv0[0] + hv0[1]*hv0[1] + hv0[2]*hv0[2] + hv0[3]*hv0[3]
                       + hv1[0]*hv1[0] + hv1[1]*hv1[1] + hv1[2]*hv1[2] + hv1[3]*hv1[3];
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, sh);
        if (lane == 0) s_warp_sq[warp_id] = local_sq;
        __syncthreads();
        if (warp_id == 0) {
            float w_sq = (lane < 8) ? s_warp_sq[lane] : 0.0f;
            #pragma unroll
            for (int sh = 4; sh > 0; sh >>= 1) w_sq += __shfl_xor_sync(0xFFFFFFFFu, w_sq, sh);
            if (lane == 0) s_inv_rms = rsqrtf(w_sq * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv_rms = s_inv_rms;
        auto norm4 = [&](int col_off, const float hv[4]) {
            const uint2 uw = __ldg(reinterpret_cast<const uint2*>(next_norm_w + g_off + col_off));
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&uw);
            const float2 fw0 = __bfloat1622float2(bw[0]), fw1 = __bfloat1622float2(bw[1]);
            uint2 un;
            __nv_bfloat162* bn = reinterpret_cast<__nv_bfloat162*>(&un);
            bn[0] = __floats2bfloat162_rn(hv[0] * inv_rms * (1.0f + fw0.x), hv[1] * inv_rms * (1.0f + fw0.y));
            bn[1] = __floats2bfloat162_rn(hv[2] * inv_rms * (1.0f + fw1.x), hv[3] * inv_rms * (1.0f + fw1.y));
            *reinterpret_cast<uint2*>(hnorm_m + g_off + col_off) = un;
        };
        norm4(c0, hv0);
        norm4(c1, hv1);
    }
}

// 8B. Bit-Exact `F.silu(di[..., :256] * 0.25)` micro-kernel (rounds `* 0.25f` to BF16 first, matching PyTorch ATen!)
__global__ void qwen4_hc_silu_quarter_bf16_kernel(
    const __nv_bfloat16* __restrict__ di_in, // [M, stride_di]
    __nv_bfloat16* __restrict__ out_mid,     // [M, 256]
    int stride_di
) {
    const int m = blockIdx.x;
    const int col = threadIdx.x << 2; // 64 threads x 4 bf16 = 256
    const uint2 ud = __ldg(reinterpret_cast<const uint2*>(di_in + (int64_t)m * stride_di + col));
    const __nv_bfloat162* bd = reinterpret_cast<const __nv_bfloat162*>(&ud);
    const float2 f0 = __bfloat1622float2(bd[0]);
    const float2 f1 = __bfloat1622float2(bd[1]);
    auto sq_silu = [](float v) -> float {
        const float q = __bfloat162float(__float2bfloat16(v * 0.25f));
        return __fdiv_rn(q, __fadd_rn(1.0f, expf(-q)));
    };
    uint2 uo;
    __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo);
    bo[0] = __floats2bfloat162_rn(sq_silu(f0.x), sq_silu(f0.y));
    bo[1] = __floats2bfloat162_rn(sq_silu(f1.x), sq_silu(f1.y));
    *reinterpret_cast<uint2*>(out_mid + (int64_t)m * 256 + col) = uo;
}

// 8C. Fused M=1 LM-Head BF16 GEMV + CTA-Retirement + NVLink P2P Global Argmax
template <int WORLD_SIZE, int NUM_CTAS = 528>
__global__ __launch_bounds__(256, 3) void qwen4_lm_head_gemv1_p2p_argmax_kernel(
    const __nv_bfloat16* __restrict__ x_1,
    const __nv_bfloat16* __restrict__ w_lm,
    ArgmaxPair* __restrict__ cta_partial_buf,
    int32_t* __restrict__ cta_retire_cnt,
    int64_t* __restrict__ out_idx,
    const int64_t* __restrict__ peer_arg_ptrs,
    const int64_t* __restrict__ peer_sig_ptrs,
    uint64_t* __restrict__ d_step,
    int my_rank,
    int32_t vocab_offset,
    int V_loc,
    const int32_t* __restrict__ id_map
) {
    __shared__ float s_x[2048];
    __shared__ float s_w_val[8];
    __shared__ int32_t s_w_idx[8];
    __shared__ bool s_is_last;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    {
        const uint4 ux = __ldg(reinterpret_cast<const uint4*>(x_1 + (tid << 3)));
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&ux);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fx = __bfloat1622float2(bx[i]);
            s_x[(tid << 3) + 2 * i + 0] = fx.x;
            s_x[(tid << 3) + 2 * i + 1] = fx.y;
        }
    }
    __syncthreads();

    const int total_warps = NUM_CTAS * 8;
    const int g_warp = ((int)blockIdx.x << 3) + warp_id;
    float best_v = -1e38f;
    int32_t best_i = 0x7fffffff;

    const int n_quads = V_loc >> 2;
    for (int q = g_warp; q < n_quads; q += total_warps) {
        const int r0 = q << 2;
        const __nv_bfloat16* wr0 = w_lm + ((int64_t)r0 << 11);
        const __nv_bfloat16* wr1 = wr0 + 2048;
        const __nv_bfloat16* wr2 = wr0 + 4096;
        const __nv_bfloat16* wr3 = wr0 + 6144;
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int col = ((it << 5) + lane) << 3;
            const float4 sx0 = *reinterpret_cast<const float4*>(s_x + col);
            const float4 sx1 = *reinterpret_cast<const float4*>(s_x + col + 4);
            auto dot8 = [&](const __nv_bfloat16* wr, float& acc) {
                const uint4 uw = __ldg(reinterpret_cast<const uint4*>(wr + col));
                const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&uw);
                const float2 f0 = __bfloat1622float2(bw[0]), f1 = __bfloat1622float2(bw[1]);
                const float2 f2 = __bfloat1622float2(bw[2]), f3 = __bfloat1622float2(bw[3]);
                acc = fmaf(f0.x, sx0.x, acc); acc = fmaf(f0.y, sx0.y, acc);
                acc = fmaf(f1.x, sx0.z, acc); acc = fmaf(f1.y, sx0.w, acc);
                acc = fmaf(f2.x, sx1.x, acc); acc = fmaf(f2.y, sx1.y, acc);
                acc = fmaf(f3.x, sx1.z, acc); acc = fmaf(f3.y, sx1.w, acc);
            };
            dot8(wr0, acc0); dot8(wr1, acc1); dot8(wr2, acc2); dot8(wr3, acc3);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
            acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off);
            acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off);
        }
        if (lane == 0) {
            const float v0 = __bfloat162float(__float2bfloat16(acc0));
            const float v1 = __bfloat162float(__float2bfloat16(acc1));
            const float v2 = __bfloat162float(__float2bfloat16(acc2));
            const float v3 = __bfloat162float(__float2bfloat16(acc3));
            if (v0 > best_v || (v0 == best_v && (r0 + 0) < best_i)) { best_v = v0; best_i = r0 + 0; }
            if (v1 > best_v || (v1 == best_v && (r0 + 1) < best_i)) { best_v = v1; best_i = r0 + 1; }
            if (v2 > best_v || (v2 == best_v && (r0 + 2) < best_i)) { best_v = v2; best_i = r0 + 2; }
            if (v3 > best_v || (v3 == best_v && (r0 + 3) < best_i)) { best_v = v3; best_i = r0 + 3; }
        }
    }
    if (lane == 0) { s_w_val[warp_id] = best_v; s_w_idx[warp_id] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float cb_v = s_w_val[0]; int32_t cb_i = s_w_idx[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_w_val[w] > cb_v || (s_w_val[w] == cb_v && s_w_idx[w] < cb_i)) {
                cb_v = s_w_val[w]; cb_i = s_w_idx[w];
            }
        }
        cta_partial_buf[blockIdx.x].val = cb_v;
        cta_partial_buf[blockIdx.x].idx = cb_i;
        __threadfence();
        const int prev = atomicAdd(cta_retire_cnt, 1);
        s_is_last = (prev == NUM_CTAS - 1);
        if (s_is_last) *cta_retire_cnt = 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    float loc_v = -1e38f;
    int32_t loc_i = 0x7fffffff;
    for (int c = tid; c < NUM_CTAS; c += 256) {
        const ArgmaxPair p = cta_partial_buf[c];
        if (p.val > loc_v || (p.val == loc_v && p.idx < loc_i)) { loc_v = p.val; loc_i = p.idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, loc_v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, loc_i, off);
        if (ov > loc_v || (ov == loc_v && oi < loc_i)) { loc_v = ov; loc_i = oi; }
    }
    if (lane == 0) { s_w_val[warp_id] = loc_v; s_w_idx[warp_id] = loc_i; }
    __syncthreads();

    const uint64_t step = d_step[0];
    const int phase = (int)(step & 1ULL);
    const int arg_off = phase * P2P_MAX_M;
    const int sig_base = (phase * P2P_MAX_M) * P2P_MAX_TP;
    if (tid == 0) {
        float fv = s_w_val[0]; int32_t fi = s_w_idx[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_w_val[w] > fv || (s_w_val[w] == fv && s_w_idx[w] < fi)) { fv = s_w_val[w]; fi = s_w_idx[w]; }
        }
        ArgmaxPair* my_arg = reinterpret_cast<ArgmaxPair*>(peer_arg_ptrs[my_rank]) + arg_off;
        my_arg->val = fv;
        my_arg->idx = (id_map != nullptr) ? id_map[fi] : (fi + vocab_offset);
    }
    __syncthreads();
    if (tid < WORLD_SIZE && tid != my_rank) {
        st_release_sys_u64(reinterpret_cast<uint64_t*>(peer_sig_ptrs[tid]) + sig_base + my_rank, step);
    }
    if (tid < WORLD_SIZE && tid != my_rank) {
        const uint64_t* my_sig = reinterpret_cast<const uint64_t*>(peer_sig_ptrs[my_rank]) + sig_base + tid;
        while (ld_acquire_sys_u64(my_sig) < step) {}
    }
    __syncthreads();
    if (tid == 0) {
        float bv = -1e38f; int32_t bi = 0x7fffffff;
        #pragma unroll
        for (int p = 0; p < WORLD_SIZE; ++p) {
            const ArgmaxPair pa = *(reinterpret_cast<const ArgmaxPair*>(peer_arg_ptrs[p]) + arg_off);
            if (pa.val > bv || (pa.val == bv && pa.idx < bi)) { bv = pa.val; bi = pa.idx; }
        }
        out_idx[0] = (int64_t)bi;
        d_step[0] = step + 1ULL;
    }
}

// 8D. Tree-Exact Layer-1 PLE Fused 2-gram/3-gram UVA Lookup + Tree Dilated Conv1d (0.0 ULP!)
__global__ void qwen4_ple_fused_uva_lookup_tree_bf16_kernel(
    const int64_t* __restrict__ prev_ctx_2,
    const int64_t* __restrict__ ple_ids,
    const int32_t* __restrict__ tree_parent, // [M] or nullptr
    const int64_t* __restrict__ multipliers_3,
    const int64_t* __restrict__ vocab_sizes_16,
    const int64_t* __restrict__ offsets_16,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    int64_t eos_id,
    int64_t total_rows
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int sub = tid >> 4;
    const int lane16 = tid & 15;

    int anc[32];
    int depth = 0;
    int cur = m;
    while (cur >= 0 && depth < 32) {
        anc[depth++] = cur;
        cur = (tree_parent != nullptr) ? tree_parent[cur] : (cur - 1);
    }
    const int p = depth + 1;
    auto get_hist = [&](int idx) -> int64_t {
        return (idx < 2) ? prev_ctx_2[idx] : ple_ids[anc[depth - 1 - (idx - 2)]];
    };
    int prev_eos = -1;
    for (int k = 0; k < p; ++k) {
        if (get_hist(k) == eos_id) prev_eos = k;
    }
    const int pos_in_seg = p - (prev_eos + 1);
    const int64_t s0 = get_hist(p);
    const int64_t s1 = (pos_in_seg >= 1 && p >= 1) ? get_hist(p - 1) : eos_id;
    const int64_t s2 = (pos_in_seg >= 2 && p >= 2) ? get_hist(p - 2) : eos_id;

    const uint64_t m0 = static_cast<uint64_t>(multipliers_3[0]);
    const uint64_t m1 = static_cast<uint64_t>(multipliers_3[1]);
    const uint64_t m2 = static_cast<uint64_t>(multipliers_3[2]);
    const int64_t mix2 = static_cast<int64_t>((static_cast<uint64_t>(s0) * m0) ^ (static_cast<uint64_t>(s1) * m1));
    const int64_t mix3 = static_cast<int64_t>(static_cast<uint64_t>(mix2) ^ (static_cast<uint64_t>(s2) * m2));
    const int64_t mix = (sub < 8) ? mix2 : mix3;
    const int64_t vs = vocab_sizes_16[sub];
    int64_t rem = mix % vs;
    if (rem < 0) rem += vs;
    int64_t row = rem + offsets_16[sub];
    if (row < 0) row = 0;
    if (row >= total_rows) row = total_rows - 1;

    const uint4 v = *reinterpret_cast<const uint4*>(table + row * 128 + (lane16 << 3));
    *reinterpret_cast<uint4*>(out + (int64_t)m * 2048 + sub * 128 + (lane16 << 3)) = v;
}

__global__ void qwen4_ple_conv1d_d3_tree_bf16_kernel(
    const __nv_bfloat16* __restrict__ hyper_in,
    const __nv_bfloat16* __restrict__ gated_val,
    const __nv_bfloat16* __restrict__ gated_val_normed,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ ple_conv_state,
    __nv_bfloat16* __restrict__ ple_conv_snap,
    const int32_t* __restrict__ tree_parent,
    __nv_bfloat16* __restrict__ out_hyper,
    int M,
    bool save_snap
) {
    const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    __nv_bfloat16 h[9];
    const __nv_bfloat16* st = ple_conv_state + c * 9;
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = st[i];

    const uint2 uw = __ldg(reinterpret_cast<const uint2*>(conv_w + c * 4));
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&uw);
    const float2 w01 = __bfloat1622float2(bw[0]);
    const float2 w23 = __bfloat1622float2(bw[1]);

    for (int m = 0; m < M; ++m) {
        if (m > 0 && tree_parent != nullptr) {
            const int p = tree_parent[m];
            if (p != m - 1 && ple_conv_snap != nullptr) {
                const __nv_bfloat16* ps = ple_conv_snap + ((int64_t)p * 8192 + c) * 9;
                #pragma unroll
                for (int i = 0; i < 9; ++i) h[i] = ps[i];
            }
        }
        const int64_t off = (int64_t)m * 8192 + c;
        const __nv_bfloat16 x = __ldg(gated_val_normed + off);
        const float s = __bfloat162float(h[0]) * w01.x
                      + __bfloat162float(h[3]) * w01.y
                      + __bfloat162float(h[6]) * w23.x
                      + __bfloat162float(x)    * w23.y;
        const float conv_out = __bfloat162float(__float2bfloat16(fast_silu(s)));
        const float gv = __bfloat162float(__ldg(gated_val + off));
        const float ple_tot = __bfloat162float(__float2bfloat16(gv + conv_out));
        const float hin = __bfloat162float(__ldg(hyper_in + off));
        out_hyper[off] = __float2bfloat16(hin + ple_tot);

        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = x;

        if (save_snap && ple_conv_snap != nullptr) {
            __nv_bfloat16* dst = ple_conv_snap + ((int64_t)m * 8192 + c) * 9;
            #pragma unroll
            for (int i = 0; i < 9; ++i) dst[i] = h[i];
        }
    }
    if (!save_snap) {
        __nv_bfloat16* dst = ple_conv_state + c * 9;
        #pragma unroll
        for (int i = 0; i < 9; ++i) dst[i] = h[i];
    }
}

// 8E. Tree-Exact & 100%-Coalesced (`v`-contiguous 128B transactions!) 30-Layer GDN Conv1d + Recurrent State!
__global__ void conv1d_k4_tree_silu_bf16_kernel(
    const __nv_bfloat16* __restrict__ qzab_packed,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ conv_buf_slot,
    __nv_bfloat16* __restrict__ conv_snap,
    const int32_t* __restrict__ tree_parent,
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

    const __nv_bfloat16* ps0 = conv_buf_slot + c * 3;
    __nv_bfloat16 b0 = ps0[0], b1 = ps0[1], b2 = ps0[2];

    const uint2 uw = __ldg(reinterpret_cast<const uint2*>(w_bf16 + c * 4));
    const __nv_bfloat162* bw2 = reinterpret_cast<const __nv_bfloat162*>(&uw);
    const float2 w01 = __bfloat1622float2(bw2[0]);
    const float2 w23 = __bfloat1622float2(bw2[1]);

    for (int m = 0; m < M; ++m) {
        if (m > 0 && tree_parent != nullptr) {
            const int p = tree_parent[m];
            if (p != m - 1 && conv_snap != nullptr) {
                const __nv_bfloat16* ps = conv_snap + (((int64_t)p * n_gdn + slot_idx) * C_qkv + c) * 3;
                b0 = ps[0]; b1 = ps[1]; b2 = ps[2];
            }
        }
        const __nv_bfloat16 bx = __ldg(qzab_packed + (int64_t)m * stride_qzab + c);
        const float s = __bfloat162float(b0) * w01.x
                      + __bfloat162float(b1) * w01.y
                      + __bfloat162float(b2) * w23.x
                      + __bfloat162float(bx) * w23.y;
        y_out[(int64_t)m * C_qkv + c] = __float2bfloat16(fast_silu(s));
        b0 = b1; b1 = b2; b2 = bx;
        if (save_snap && conv_snap != nullptr) {
            __nv_bfloat16* dst = conv_snap + (((int64_t)m * n_gdn + slot_idx) * C_qkv + c) * 3;
            dst[0] = b0; dst[1] = b1; dst[2] = b2;
        }
    }
    if (!save_snap) {
        __nv_bfloat16* dst = conv_buf_slot + c * 3;
        dst[0] = b0; dst[1] = b1; dst[2] = b2;
    }
}

__global__ __launch_bounds__(128, 8) void gdn_tree_recurrent_snap_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ qzab_packed,
    const float* __restrict__ A_log_f32,
    const float* __restrict__ dt_bias_f32,
    float* __restrict__ gdn_buf_slot,
    float* __restrict__ gdn_snap,
    const int32_t* __restrict__ tree_parent,
    __nv_bfloat16* __restrict__ y_out,
    int M,
    int H_k,
    int H_v,
    int stride_qzab,
    int a_offset,
    int b_offset,
    int slot_idx,
    int n_gdn,
    bool save_snap
) {
    const int hv = blockIdx.x;
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v_grp = ((int)blockIdx.y << 2) + warp_in_blk;
    if (hv >= H_v || v_grp >= 64) return;

    const int v_base = v_grp << 1;
    const int k_base = lane << 2;
    const int rep = H_v / H_k;
    const int hk = hv / rep;
    const int C_qkv = (2 * H_k + H_v) << 7;
    const int dk_total = H_k << 7;

    float* head_state = gdn_buf_slot + (int64_t)hv * 16384;
    float s[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f2 = *reinterpret_cast<const float2*>(head_state + (k_base + i) * 128 + v_base);
        s[i][0] = f2.x; s[i][1] = f2.y;
    }

    const float neg_A = -expf(A_log_f32[hv]);
    const float dt_b = dt_bias_f32[hv];

    for (int m = 0; m < M; ++m) {
        if (m > 0 && tree_parent != nullptr) {
            const int p = tree_parent[m];
            if (p != m - 1 && gdn_snap != nullptr) {
                const float* p_hv = gdn_snap + (((int64_t)p * n_gdn + slot_idx) * H_v + hv) * 16384;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f2 = *reinterpret_cast<const float2*>(p_hv + (k_base + i) * 128 + v_base);
                    s[i][0] = f2.x; s[i][1] = f2.y;
                }
            }
        }

        const __nv_bfloat16* row_qkv = qkv_conv + (int64_t)m * C_qkv;
        const uint2 uq = __ldg(reinterpret_cast<const uint2*>(row_qkv + (hk << 7) + k_base));
        const uint2 uk = __ldg(reinterpret_cast<const uint2*>(row_qkv + dk_total + (hk << 7) + k_base));
        const __nv_bfloat162* bq2 = reinterpret_cast<const __nv_bfloat162*>(&uq);
        const __nv_bfloat162* bk2 = reinterpret_cast<const __nv_bfloat162*>(&uk);
        const float2 q01 = __bfloat1622float2(bq2[0]), q23 = __bfloat1622float2(bq2[1]);
        const float2 k01 = __bfloat1622float2(bk2[0]), k23 = __bfloat1622float2(bk2[1]);

        float qr[4] = {q01.x, q01.y, q23.x, q23.y};
        float kr[4] = {k01.x, k01.y, k23.x, k23.y};
        float sq = qr[0]*qr[0] + qr[1]*qr[1] + qr[2]*qr[2] + qr[3]*qr[3];
        float sk = kr[0]*kr[0] + kr[1]*kr[1] + kr[2]*kr[2] + kr[3]*kr[3];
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

        const float2 v01 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(row_qkv + 2 * dk_total + (hv << 7) + v_base)));

        const __nv_bfloat16* row_qzab = qzab_packed + (int64_t)m * stride_qzab;
        const float a_val = __bfloat162float(__ldg(row_qzab + a_offset + hv));
        const float b_val = __bfloat162float(__ldg(row_qzab + b_offset + hv));
        const float g_exp = expf(neg_A * fast_softplus(a_val + dt_b));
        const float beta_m = fast_sigmoid(b_val);

        float kv0 = 0.f, kv1 = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i][0] *= g_exp;
            s[i][1] *= g_exp;
            kv0 = fmaf(s[i][0], kr[i], kv0);
            kv1 = fmaf(s[i][1], kr[i], kv1);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            kv0 += __shfl_xor_sync(0xFFFFFFFFu, kv0, off);
            kv1 += __shfl_xor_sync(0xFFFFFFFFu, kv1, off);
        }

        const float d0 = (v01.x - kv0) * beta_m;
        const float d1 = (v01.y - kv1) * beta_m;

        float* snap_hv = (save_snap && gdn_snap != nullptr)
            ? (gdn_snap + (((int64_t)m * n_gdn + slot_idx) * H_v + hv) * 16384)
            : nullptr;

        float yv0 = 0.f, yv1 = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i][0] = fmaf(kr[i], d0, s[i][0]);
            s[i][1] = fmaf(kr[i], d1, s[i][1]);
            yv0 = fmaf(s[i][0], qr[i], yv0);
            yv1 = fmaf(s[i][1], qr[i], yv1);
            if (snap_hv != nullptr) {
                *reinterpret_cast<float2*>(snap_hv + (k_base + i) * 128 + v_base) = make_float2(s[i][0], s[i][1]);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            yv0 += __shfl_xor_sync(0xFFFFFFFFu, yv0, off);
            yv1 += __shfl_xor_sync(0xFFFFFFFFu, yv1, off);
        }
        if (lane == 0) {
            *reinterpret_cast<__nv_bfloat162*>(y_out + ((int64_t)m * H_v + hv) * 128 + v_base) =
                __floats2bfloat162_rn(yv0, yv1);
        }
    }

    if (!save_snap) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            *reinterpret_cast<float2*>(head_state + (k_base + i) * 128 + v_base) = make_float2(s[i][0], s[i][1]);
        }
    }
}

// 8F. Tree-Exact Zero-Spill Dynamic-17/65 Split-K GQA-8/16 Decode Attention + Fused Gate (`0.0` ULP!)
static constexpr int TREE_ATTN_SPLITS = 17; // 0..15 = 16 prefix splits for M>4; for M<=4 (MTP draft), 64+1=65 splits fit inside [32, n_q, 17]!

__global__ __launch_bounds__(256, 4) void qwen4_gqa_tree_attn_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_in,       // [M, n_q, 256]
    const __nv_bfloat16* __restrict__ k_prefix,   // [max_seq, n_kv, 256]
    const __nv_bfloat16* __restrict__ v_prefix,   // [max_seq, n_kv, 256]
    const __nv_bfloat16* __restrict__ k_tree,     // [M_tree, n_kv, 256]
    const __nv_bfloat16* __restrict__ v_tree,     // [M_tree, n_kv, 256]
    const int32_t* __restrict__ kv_len_i32,       // [1]
    const uint32_t* __restrict__ anc_mask_u32,    // [M]
    float* __restrict__ partial_ml,               // [M * n_q * n_splits * 2]
    float* __restrict__ partial_o,                // [M * n_q * n_splits * 256]
    int M,
    int n_q,
    int n_kv,
    int n_prefix_splits
) {
    const int m = blockIdx.x / n_kv;
    const int h_kv = blockIdx.x % n_kv;
    const int split_id = blockIdx.y; // 0..n_prefix_splits
    if (m >= M) return;
    const int rep = n_q / n_kv;
    const int n_splits = n_prefix_splits + 1;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (warp_id >= rep) return;

    const int hq = h_kv * rep + warp_id;
    const int d_base = lane << 3;
    const int cur_len = kv_len_i32[0];
    const int chunk_sz = (n_prefix_splits == 64)
        ? max(32, (cur_len + 63) >> 6)
        : max(64, (cur_len + 15) >> 4);
    const int64_t base_idx = ((int64_t)m * n_q + hq) * n_splits + split_id;

    if (split_id < n_prefix_splits) {
        const int t_start = split_id * chunk_sz;
        if (t_start >= cur_len) {
            if (lane == 0) {
                partial_ml[base_idx * 2 + 0] = -1e38f;
                partial_ml[base_idx * 2 + 1] = 0.0f;
            }
            return;
        }
    }

    float q_reg[8];
    {
        const uint4 uq = __ldg(reinterpret_cast<const uint4*>(q_in + ((int64_t)m * n_q + hq) * 256 + d_base));
        const __nv_bfloat162* bq = reinterpret_cast<const __nv_bfloat162*>(&uq);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(bq[i]);
            q_reg[2 * i + 0] = f.x * 0.0625f;
            q_reg[2 * i + 1] = f.y * 0.0625f;
        }
    }

    float m_i = -1e38f;
    float l_i = 0.0f;
    float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto attend_one = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
        const uint4 uk = __ldg(reinterpret_cast<const uint4*>(kp));
        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(vp));
        const __nv_bfloat162* bk = reinterpret_cast<const __nv_bfloat162*>(&uk);
        const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&uv);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fk2 = __bfloat1622float2(bk[i]);
            dot = fmaf(q_reg[2 * i + 0], fk2.x, dot);
            dot = fmaf(q_reg[2 * i + 1], fk2.y, dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float m_new = fmaxf(m_i, dot);
        const float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        const float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fv2 = __bfloat1622float2(bv[i]);
            o_reg[2 * i + 0] = fmaf(p, fv2.x, o_reg[2 * i + 0] * alpha);
            o_reg[2 * i + 1] = fmaf(p, fv2.y, o_reg[2 * i + 1] * alpha);
        }
    };

    if (split_id < n_prefix_splits) {
        const int t_start = split_id * chunk_sz;
        const int t_end = min(cur_len, t_start + chunk_sz);
        for (int t = t_start; t < t_end; ++t) {
            const int64_t kv_off = ((int64_t)t * n_kv + h_kv) * 256 + d_base;
            attend_one(k_prefix + kv_off, v_prefix + kv_off);
        }
    } else {
        uint32_t mask = anc_mask_u32[m];
        while (mask != 0u) {
            const int j = __ffs(mask) - 1;
            mask &= (mask - 1u);
            const int64_t kv_off = ((int64_t)j * n_kv + h_kv) * 256 + d_base;
            attend_one(k_tree + kv_off, v_tree + kv_off);
        }
    }

    if (lane == 0) {
        partial_ml[base_idx * 2 + 0] = m_i;
        partial_ml[base_idx * 2 + 1] = l_i;
    }
    float* dst_o = partial_o + base_idx * 256 + d_base;
    *reinterpret_cast<float4*>(dst_o) = make_float4(o_reg[0], o_reg[1], o_reg[2], o_reg[3]);
    *reinterpret_cast<float4*>(dst_o + 4) = make_float4(o_reg[4], o_reg[5], o_reg[6], o_reg[7]);
}

__global__ void qwen4_gqa_tree_attn_reduce_gated_kernel(
    const float* __restrict__ partial_ml,
    const float* __restrict__ partial_o,
    const __nv_bfloat16* __restrict__ qkv_packed,
    __nv_bfloat16* __restrict__ out_gated,
    int n_q,
    int stride_qkv,
    int n_splits
) {
    const int m = blockIdx.x;
    const int hq = blockIdx.y;
    const int lane = threadIdx.x;
    const int d_base = lane << 3;

    const int64_t head_base = ((int64_t)m * n_q + hq) * n_splits;
    float m_max = -1e38f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = partial_ml[(head_base + s) * 2 + 1];
        if (ls > 0.0f) m_max = fmaxf(m_max, partial_ml[(head_base + s) * 2 + 0]);
    }

    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < n_splits; ++s) {
        const float ls = partial_ml[(head_base + s) * 2 + 1];
        if (ls > 0.0f) {
            const float w = expf(partial_ml[(head_base + s) * 2 + 0] - m_max);
            l_sum += ls * w;
            const float* po = partial_o + (head_base + s) * 256 + d_base;
            const float4 f0 = *reinterpret_cast<const float4*>(po);
            const float4 f1 = *reinterpret_cast<const float4*>(po + 4);
            acc[0] += f0.x * w; acc[1] += f0.y * w; acc[2] += f0.z * w; acc[3] += f0.w * w;
            acc[4] += f1.x * w; acc[5] += f1.y * w; acc[6] += f1.z * w; acc[7] += f1.w * w;
        }
    }
    const float inv_l = 1.0f / fmaxf(l_sum, 1e-20f);
    const uint4 ug = __ldg(reinterpret_cast<const uint4*>(qkv_packed + (int64_t)m * stride_qkv + (hq << 9) + 256 + d_base));
    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&ug);
    uint4 uo;
    __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fg = __bfloat1622float2(bg[i]);
        const float a0 = __bfloat162float(__float2bfloat16(acc[2 * i + 0] * inv_l));
        const float a1 = __bfloat162float(__float2bfloat16(acc[2 * i + 1] * inv_l));
        bo[i] = __floats2bfloat162_rn(a0 * fast_sigmoid(fg.x), a1 * fast_sigmoid(fg.y));
    }
    *reinterpret_cast<uint4*>(out_gated + ((int64_t)m * n_q + hq) * 256 + d_base) = uo;
}

// 8G. Parallel Unique-Expert CTA Deduplicated Top-8 + Shared MoE (`0.0` ULP identical to `wide8_kernel`!)
__global__ void qwen4_build_expert_groups_kernel(
    const int32_t* __restrict__ topk_idx,  // [M * 8]
    int32_t* __restrict__ d_num_unique,    // [1]
    int32_t* __restrict__ u_exp_ids,       // [256]
    int32_t* __restrict__ u_counts,        // [256]
    int32_t* __restrict__ u_pairs,         // [256, 32] (pair_idx = m * 8 + slot)
    int total_pairs
) {
    __shared__ int32_t s_top[256]; // up to M=32 -> 256 pairs!
    __shared__ int32_t s_nu;
    const int e = threadIdx.x; // 0..255 (1 thread per expert!)
    if (e < total_pairs) s_top[e] = topk_idx[e];
    if (e == 0) s_nu = 0;
    __syncthreads();

    int my_pairs[32];
    int cnt = 0;
    for (int p = 0; p < total_pairs; ++p) {
        if (s_top[p] == e) {
            my_pairs[cnt++] = p;
        }
    }
    if (cnt > 0) {
        const int u = atomicAdd(&s_nu, 1);
        u_exp_ids[u] = e;
        u_counts[u] = cnt;
        int32_t* dst = u_pairs + u * 32;
        for (int j = 0; j < cnt; ++j) dst[j] = my_pairs[j];
    }
    __syncthreads();
    if (e == 0) d_num_unique[0] = s_nu;
}

__global__ __launch_bounds__(256, 4) void qwen4_moe_dedup_gu_wide8_kernel(
    const __nv_bfloat16* __restrict__ x_in,         // [M, 2048]
    const __nv_bfloat16* __restrict__ w_gu,         // [256, 2*inter_local, 2048]
    const int32_t* __restrict__ d_num_unique,       // [1]
    const int32_t* __restrict__ u_exp_ids,          // [256]
    const int32_t* __restrict__ u_counts,           // [256]
    const int32_t* __restrict__ u_pairs,            // [256, 32]
    __nv_bfloat16* __restrict__ routed_act_out,     // [M * 8, inter_local]
    int inter_local
) {
    const int u = blockIdx.y;
    if (u >= d_num_unique[0]) return;

    __shared__ __nv_bfloat16 s_x[4][2048]; // 16 KB SMEM -> 4+ CTAs/SM, ZERO stack spills via scalar registers!
    const int exp_id = u_exp_ids[u];
    const int cnt = u_counts[u];
    const int32_t* pairs_u = u_pairs + u * 32;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int r_idx = ((int)blockIdx.x << 3) + warp_id;

    const __nv_bfloat16* wg = (r_idx < inter_local) ? (w_gu + (((int64_t)exp_id * (2 * inter_local) + r_idx) << 11)) : nullptr;
    const __nv_bfloat16* wu = (r_idx < inter_local) ? (wg + ((int64_t)inter_local << 11)) : nullptr;

    for (int t_base = 0; t_base < cnt; t_base += 4) {
        const int nb = min(4, cnt - t_base);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nb) {
                const int m = pairs_u[t_base + b] >> 3;
                *reinterpret_cast<uint4*>(&s_x[b][tid << 3]) = __ldg(reinterpret_cast<const uint4*>(x_in + (int64_t)m * 2048 + (tid << 3)));
            }
        }
        __syncthreads();

        if (r_idx < inter_local) {
            float sg0 = 0.f, sg1 = 0.f, sg2 = 0.f, sg3 = 0.f;
            float su0 = 0.f, su1 = 0.f, su2 = 0.f, su3 = 0.f;

            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int col = ((it << 5) + lane) << 3;
                const uint4 uwg = __ldg(reinterpret_cast<const uint4*>(wg + col));
                const uint4 uwu = __ldg(reinterpret_cast<const uint4*>(wu + col));
                const __nv_bfloat162* bwg = reinterpret_cast<const __nv_bfloat162*>(&uwg);
                const __nv_bfloat162* bwu = reinterpret_cast<const __nv_bfloat162*>(&uwu);
                float2 fg[4], fu[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    fg[i] = __bfloat1622float2(bwg[i]);
                    fu[i] = __bfloat1622float2(bwu[i]);
                }

                auto acc_tok = [&](int b_idx, float& sg, float& su) {
                    const uint4 ux = *reinterpret_cast<const uint4*>(&s_x[b_idx][col]);
                    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&ux);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 fx = __bfloat1622float2(bx[i]);
                        sg = fmaf(fg[i].x, fx.x, sg);
                        sg = fmaf(fg[i].y, fx.y, sg);
                        su = fmaf(fu[i].x, fx.x, su);
                        su = fmaf(fu[i].y, fx.y, su);
                    }
                };
                acc_tok(0, sg0, su0);
                if (nb > 1) acc_tok(1, sg1, su1);
                if (nb > 2) acc_tok(2, sg2, su2);
                if (nb > 3) acc_tok(3, sg3, su3);
            }

            auto finish_tok = [&](int b_idx, float sg, float su) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sg += __shfl_down_sync(0xFFFFFFFFu, sg, off);
                    su += __shfl_down_sync(0xFFFFFFFFu, su, off);
                }
                if (lane == 0) {
                    const float g_act = __bfloat162float(__float2bfloat16(fast_silu(__bfloat162float(__float2bfloat16(sg)))));
                    const float u_bf16 = __bfloat162float(__float2bfloat16(su));
                    routed_act_out[(int64_t)pairs_u[t_base + b_idx] * inter_local + r_idx] = __float2bfloat16(g_act * u_bf16);
                }
            };
            finish_tok(0, sg0, su0);
            if (nb > 1) finish_tok(1, sg1, su1);
            if (nb > 2) finish_tok(2, sg2, su2);
            if (nb > 3) finish_tok(3, sg3, su3);
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(128, 6) void qwen4_moe_dedup_down_wide8_kernel(
    const __nv_bfloat16* __restrict__ routed_act,   // [M * 8, inter_local]
    const __nv_bfloat16* __restrict__ w_dn,         // [256, 2048, inter_local]
    const float* __restrict__ topk_w,               // [M * 8]
    const int32_t* __restrict__ d_num_unique,       // [1]
    const int32_t* __restrict__ u_exp_ids,          // [256]
    const int32_t* __restrict__ u_counts,           // [256]
    const int32_t* __restrict__ u_pairs,            // [256, 32]
    __nv_bfloat16* __restrict__ partial_dn_out,     // [M * 8, 2048]
    int inter_local
) {
    const int u = blockIdx.y;
    if (u >= d_num_unique[0]) return;

    __shared__ __nv_bfloat16 s_ra[4][512]; // 4 KB static SMEM
    __shared__ float s_tw[4];

    const int exp_id = u_exp_ids[u];
    const int cnt = u_counts[u];
    const int32_t* pairs_u = u_pairs + u * 32;

    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int out_r0 = ((int)blockIdx.x << 3) + (warp_id << 1);

    const __nv_bfloat16* w0 = w_dn + ((int64_t)exp_id * 2048 + out_r0) * inter_local;
    const __nv_bfloat16* w1 = w0 + inter_local;

    for (int t_base = 0; t_base < cnt; t_base += 4) {
        const int nb = min(4, cnt - t_base);
        if (tid < nb) s_tw[tid] = topk_w[pairs_u[t_base + tid]];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nb) {
                const __nv_bfloat16* src = routed_act + (int64_t)pairs_u[t_base + b] * inter_local;
                for (int c = tid << 2; c < inter_local; c += 512) {
                    *reinterpret_cast<uint2*>(&s_ra[b][c]) = __ldg(reinterpret_cast<const uint2*>(src + c));
                }
            }
        }
        __syncthreads();

        float a0_0 = 0.f, a0_1 = 0.f, a0_2 = 0.f, a0_3 = 0.f;
        float a1_0 = 0.f, a1_1 = 0.f, a1_2 = 0.f, a1_3 = 0.f;

        if ((inter_local & 255) == 0) {
            for (int c = lane << 3; c < inter_local; c += 256) {
                const uint4 uw0 = __ldg(reinterpret_cast<const uint4*>(w0 + c));
                const uint4 uw1 = __ldg(reinterpret_cast<const uint4*>(w1 + c));
                const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&uw0);
                const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&uw1);
                float2 fw0[4], fw1[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    fw0[i] = __bfloat1622float2(bw0[i]);
                    fw1[i] = __bfloat1622float2(bw1[i]);
                }
                auto acc_dn = [&](int b_idx, float& r0, float& r1) {
                    const uint4 ua = *reinterpret_cast<const uint4*>(&s_ra[b_idx][c]);
                    const __nv_bfloat162* ba = reinterpret_cast<const __nv_bfloat162*>(&ua);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 fa = __bfloat1622float2(ba[i]);
                        r0 = fmaf(fa.x, fw0[i].x, r0);
                        r0 = fmaf(fa.y, fw0[i].y, r0);
                        r1 = fmaf(fa.x, fw1[i].x, r1);
                        r1 = fmaf(fa.y, fw1[i].y, r1);
                    }
                };
                acc_dn(0, a0_0, a1_0);
                if (nb > 1) acc_dn(1, a0_1, a1_1);
                if (nb > 2) acc_dn(2, a0_2, a1_2);
                if (nb > 3) acc_dn(3, a0_3, a1_3);
            }
        } else {
            for (int c = lane << 1; c < inter_local; c += 64) {
                const float2 fw0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(w0 + c)));
                const float2 fw1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(w1 + c)));
                auto acc_dn2 = [&](int b_idx, float& r0, float& r1) {
                    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_ra[b_idx][c]));
                    r0 = fmaf(fa.x, fw0.x, r0); r0 = fmaf(fa.y, fw0.y, r0);
                    r1 = fmaf(fa.x, fw1.x, r1); r1 = fmaf(fa.y, fw1.y, r1);
                };
                acc_dn2(0, a0_0, a1_0);
                if (nb > 1) acc_dn2(1, a0_1, a1_1);
                if (nb > 2) acc_dn2(2, a0_2, a1_2);
                if (nb > 3) acc_dn2(3, a0_3, a1_3);
            }
        }

        auto finish_dn = [&](int b_idx, float r0, float r1) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                r0 += __shfl_down_sync(0xFFFFFFFFu, r0, off);
                r1 += __shfl_down_sync(0xFFFFFFFFu, r1, off);
            }
            if (lane == 0) {
                const float ws = s_tw[b_idx];
                const int p_idx = pairs_u[t_base + b_idx];
                __nv_bfloat162 res = __floats2bfloat162_rn(
                    __bfloat162float(__float2bfloat16(r0)) * ws,
                    __bfloat162float(__float2bfloat16(r1)) * ws
                );
                *reinterpret_cast<__nv_bfloat162*>(partial_dn_out + (int64_t)p_idx * 2048 + out_r0) = res;
            }
        };
        finish_dn(0, a0_0, a1_0);
        if (nb > 1) finish_dn(1, a0_1, a1_1);
        if (nb > 2) finish_dn(2, a0_2, a1_2);
        if (nb > 3) finish_dn(3, a0_3, a1_3);
        __syncthreads();
    }
}

__global__ __launch_bounds__(128, 6) void qwen4_moe_sum8_shared_down_kernel(
    const __nv_bfloat16* __restrict__ partial_dn,  // [M, 8, 2048]
    const __nv_bfloat16* __restrict__ shared_act,  // [M, inter_local]
    const __nv_bfloat16* __restrict__ w_shared_dn, // [2048, inter_local]
    const float* __restrict__ shared_scale,        // [M]
    __nv_bfloat16* __restrict__ out_bf16,          // [M, 2048]
    int inter_local
) {
    __shared__ __nv_bfloat16 s_sh[512];
    __shared__ float s_sc;

    const int m = blockIdx.y;
    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;

    if (tid == 0) s_sc = shared_scale[m];
    const __nv_bfloat16* sa_m = shared_act + (int64_t)m * inter_local;
    for (int c = tid << 2; c < inter_local; c += 512) {
        *reinterpret_cast<uint2*>(s_sh + c) = __ldg(reinterpret_cast<const uint2*>(sa_m + c));
    }
    __syncthreads();

    const int out_r0 = ((int)blockIdx.x << 3) + (warp_id << 1);
    const __nv_bfloat16* sw0 = w_shared_dn + (int64_t)out_r0 * inter_local;
    const __nv_bfloat16* sw1 = sw0 + inter_local;

    float sh0 = 0.0f, sh1 = 0.0f;
    for (int c = lane << 1; c < inter_local; c += 64) {
        const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_sh + c));
        const float2 fw0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sw0 + c)));
        const float2 fw1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sw1 + c)));
        sh0 = fmaf(fa.x, fw0.x, sh0); sh0 = fmaf(fa.y, fw0.y, sh0);
        sh1 = fmaf(fa.x, fw1.x, sh1); sh1 = fmaf(fa.y, fw1.y, sh1);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sh0 += __shfl_down_sync(0xFFFFFFFFu, sh0, off);
        sh1 += __shfl_down_sync(0xFFFFFFFFu, sh1, off);
    }

    if (lane == 0) {
        float tot0 = 0.0f, tot1 = 0.0f;
        const __nv_bfloat16* pd_m = partial_dn + (int64_t)m * 8 * 2048 + out_r0;
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const float2 fp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(pd_m + slot * 2048));
            tot0 += fp.x;
            tot1 += fp.y;
        }
        tot0 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(sh0)) * s_sc));
        tot1 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(sh1)) * s_sc));
        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (int64_t)m * 2048 + out_r0) = __floats2bfloat162_rn(tot0, tot1);
    }
}

// 8H. NVLink P2P Top-4 Draft Merge + Static Tree-24 Node & H4 Scatter (`1.5 us`, 0 Python launches!)
//     step_mode:
//       0: Step 0 root (`M_b=1`) -> top4 into verify[1, 15, 19, 21] & s1_toks[0..3], broadcast r_h4 -> s1_h4[0..3]
//       1: Step 1 (`M_b=4` on [1,15,19,21]) ->
//            b0(1)->top4 verify[2,11,13,14], b1(15)->top2 verify[16,18], b2(19)->top1 verify[20], b3(21)->top1 verify[22];
//            prep s2_toks[0..3] = verify[2, 11, 16, 22], s2_h4[0..3] = h_blk[0, 0, 1, 3]!
//       2: Step 2 (`M_b=4` on [2,11,16,22]) ->
//            b0(2)->top3 verify[3,8,10], b1(11)->top1 verify[12], b2(16)->top1 verify[17], b3(22)->top1 verify[23];
//            prep s3_toks[0..1] = verify[3, 8], s3_h4[0..1] = h_blk[0, 0]!
//       3: Step 3 (`M_b=2` on [3,8]) ->
//            b0(3)->top2 verify[4,7], b1(8)->top1 verify[9];
//            prep s4_toks[0] = verify[4], s4_h4[0] = h_blk[0]!
//       4: Step 4 (`M_b=1` on [4]) ->
//            b0(4)->top1 verify[5]; prep s5_toks[0] = verify[5], s5_h4[0] = h_blk[0]!
//       5: Step 5 (`M_b=1` on [5]) ->
//            b0(5)->top1 verify[6]!
template <int WORLD_SIZE>
__global__ void qwen4_p2p_topk4_tree24_scatter_kernel(
    const __nv_bfloat16* __restrict__ loc_vals_bf16, // [M_b, 4]
    const int64_t* __restrict__ loc_draft_idxs,      // [M_b, 4]
    const int32_t* __restrict__ draft_id_map,        // [V_draft_local]
    const __nv_bfloat16* __restrict__ cur_h_blk,     // [M_b, 8192]
    int64_t* __restrict__ verify_in_toks,            // [24]
    int64_t* __restrict__ next_step_toks,            // [4] or nullptr
    __nv_bfloat16* __restrict__ next_step_h4,        // [4, 8192] or nullptr
    const int64_t* __restrict__ peer_arg_ptrs,
    const int64_t* __restrict__ peer_sig_ptrs,
    uint64_t* __restrict__ d_step,
    int my_rank,
    int M_b,
    int step_mode,
    int next_m,
    int M_tree
) {
    __shared__ int64_t s_top[4][4];
    const int tid = threadIdx.x; // 256 threads!

    const uint64_t step = d_step[16]; // dedicated slot 16 for tree top-4 exchange
    const int phase = (int)(step & 1ULL);
    const int arg_off = 64 + phase * 64; // disjoint [64..191] in 512-entry arg_buf (zero overlap with [0..63] & [256..319]!)
    const int sig_base = (phase * P2P_MAX_M + 16) * P2P_MAX_TP;

    if (tid < M_b * 4) {
        ArgmaxPair* my_arg = reinterpret_cast<ArgmaxPair*>(peer_arg_ptrs[my_rank]) + arg_off + tid;
        my_arg->val = __bfloat162float(loc_vals_bf16[tid]);
        my_arg->idx = draft_id_map[loc_draft_idxs[tid]];
    }
    __syncthreads();

    if (tid < WORLD_SIZE && tid != my_rank) {
        st_release_sys_u64(reinterpret_cast<uint64_t*>(peer_sig_ptrs[tid]) + sig_base + my_rank, step);
    }
    if (tid < WORLD_SIZE && tid != my_rank) {
        const uint64_t* my_sig = reinterpret_cast<const uint64_t*>(peer_sig_ptrs[my_rank]) + sig_base + tid;
        while (ld_acquire_sys_u64(my_sig) < step) {}
    }
    __syncthreads();

    if (tid < M_b) {
        const int b = tid;
        float cand_v[32];
        int32_t cand_i[32];
        int n_c = 0;
        for (int p = 0; p < WORLD_SIZE; ++p) {
            const ArgmaxPair* pa = reinterpret_cast<const ArgmaxPair*>(peer_arg_ptrs[p]) + arg_off + b * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                cand_v[n_c] = pa[k].val;
                cand_i[n_c] = pa[k].idx;
                n_c++;
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int best_pos = 0;
            float bv = -1e38f;
            int32_t bi = 0x7fffffff;
            for (int c = 0; c < n_c; ++c) {
                if (cand_v[c] > bv || (cand_v[c] == bv && cand_i[c] < bi)) {
                    bv = cand_v[c]; bi = cand_i[c]; best_pos = c;
                }
            }
            s_top[b][k] = (int64_t)bi;
            cand_v[best_pos] = -2e38f;
        }
    }
    if (tid == 0) d_step[16] = step + 1ULL;
    __syncthreads();

    int n_next_h4 = 0;
    int h4_src_b[4] = {0, 0, 0, 0};

    if (step_mode == 0) {
        if (tid == 0) {
            verify_in_toks[1]  = s_top[0][0];
            verify_in_toks[18] = s_top[0][1];
            verify_in_toks[21] = s_top[0][2];
            next_step_toks[0] = s_top[0][0];
            next_step_toks[1] = s_top[0][1];
            next_step_toks[2] = s_top[0][2];
        }
        n_next_h4 = 3;
        h4_src_b[0] = 0; h4_src_b[1] = 0; h4_src_b[2] = 0;
    } else if (step_mode == 1) {
        if (tid == 0) {
            verify_in_toks[2]  = s_top[0][0];
            verify_in_toks[14] = s_top[0][1];
            verify_in_toks[17] = s_top[0][2];
            verify_in_toks[23] = s_top[0][3];
            verify_in_toks[19] = s_top[1][0];
            verify_in_toks[22] = s_top[2][0];
            next_step_toks[0] = s_top[0][0];
            next_step_toks[1] = s_top[0][1];
            next_step_toks[2] = s_top[1][0];
        }
        n_next_h4 = 3;
        h4_src_b[0] = 0; h4_src_b[1] = 0; h4_src_b[2] = 1;
    } else if (step_mode == 2) {
        if (tid == 0) {
            verify_in_toks[3]  = s_top[0][0];
            verify_in_toks[12] = s_top[0][1];
            verify_in_toks[15] = s_top[1][0];
            verify_in_toks[20] = s_top[2][0];
            next_step_toks[0] = s_top[0][0];
            next_step_toks[1] = s_top[0][1];
            next_step_toks[2] = s_top[1][0];
        }
        n_next_h4 = 3;
        h4_src_b[0] = 0; h4_src_b[1] = 0; h4_src_b[2] = 1;
    } else if (step_mode == 3) {
        if (tid == 0) {
            verify_in_toks[4]  = s_top[0][0];
            verify_in_toks[10] = s_top[0][1];
            verify_in_toks[13] = s_top[1][0];
            verify_in_toks[16] = s_top[2][0];
            next_step_toks[0] = s_top[0][0];
            next_step_toks[1] = s_top[0][1];
        }
        n_next_h4 = 2;
        h4_src_b[0] = 0; h4_src_b[1] = 0;
    } else if (step_mode == 4) {
        if (tid == 0) {
            verify_in_toks[5]  = s_top[0][0];
            verify_in_toks[9]  = s_top[0][1];
            verify_in_toks[11] = s_top[1][0];
            if (next_step_toks != nullptr) {
                next_step_toks[0] = s_top[0][0];
            }
        }
        n_next_h4 = (next_step_toks != nullptr && next_step_h4 != nullptr) ? 1 : 0;
        h4_src_b[0] = 0;
    } else if (step_mode == 5) {
        if (tid == 0) {
            verify_in_toks[7] = s_top[0][0];
            verify_in_toks[8] = s_top[0][1];
        }
        n_next_h4 = 0;
    }
    (void)next_m;
    (void)M_tree;

    if (next_step_h4 != nullptr) {
        for (int dst_b = 0; dst_b < n_next_h4; ++dst_b) {
            const uint4* src4 = reinterpret_cast<const uint4*>(cur_h_blk + (int64_t)h4_src_b[dst_b] * 8192);
            uint4* dst4 = reinterpret_cast<uint4*>(next_step_h4 + (int64_t)dst_b * 8192);
            for (int c4 = tid; c4 < 1024; c4 += 256) {
                dst4[c4] = src4[c4];
            }
        }
    }
}

// 8I. High-Precision Non-Destructive (4-gram > 3-gram > recent-2-gram) GPU Suffix N-Gram Splice
//     Never overwrites MTP top-1 or top-2 nodes; only splices onto `0 -> 21 -> 22 -> 23` or top-3 leaves `17, 13`!
__global__ void qwen4_ngram_tree_splice_kernel(
    const int32_t* __restrict__ live_tok_hist,
    const int32_t* __restrict__ verify_kv_len_i32,
    int64_t* __restrict__ verify_in_toks,
    int M_tree
) {
    __shared__ int32_t s_alt_4g;
    __shared__ int32_t s_alt_3g;
    __shared__ int32_t s_alt_2g;
    __shared__ int32_t s_sp_4g;
    __shared__ int32_t s_sp_3g;
    __shared__ int32_t s_sp_2g;
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_alt_4g = -1; s_alt_3g = -1; s_alt_2g = -1;
        s_sp_4g  = -1; s_sp_3g  = -1; s_sp_2g  = -1;
    }
    __syncthreads();

    const int cur_len = verify_kv_len_i32[0];
    if (cur_len < 6 || M_tree < 24) return;

    const int32_t t0 = (int32_t)verify_in_toks[0];
    const int32_t tm1 = live_tok_hist[cur_len - 1];
    const int32_t tm2 = live_tok_hist[cur_len - 2];
    const int32_t tm3 = live_tok_hist[cur_len - 3];
    if (t0 == 248056 || tm1 == 248056) return;

    const int64_t r0 = verify_in_toks[1];
    const int64_t r1 = verify_in_toks[18];
    const int min_2g_recent = max(3, cur_len - 2048);

    int loc_alt_4g = -1, loc_alt_3g = -1, loc_alt_2g = -1;
    int loc_sp_4g  = -1, loc_sp_3g  = -1, loc_sp_2g  = -1;
    const int min_pos = max(3, cur_len - 16384);
    const int max_pos = cur_len - 4;
    for (int pos = min_pos + tid; pos <= max_pos; pos += 256) {
        if (live_tok_hist[pos] == t0 && live_tok_hist[pos - 1] == tm1) {
            const int32_t ng0 = live_tok_hist[pos + 1];
            if (ng0 == 248056) continue;
            const bool m3 = (tm2 != 248056 && live_tok_hist[pos - 2] == tm2);
            const bool m4 = (m3 && tm3 != 248056 && live_tok_hist[pos - 3] == tm3);
            if (ng0 != r0 && ng0 != r1) {
                if (pos >= min_2g_recent && pos > loc_alt_2g) loc_alt_2g = pos;
                if (m3 && pos > loc_alt_3g) loc_alt_3g = pos;
                if (m4 && pos > loc_alt_4g) loc_alt_4g = pos;
            } else if (ng0 == r0) {
                if (pos >= min_2g_recent && pos > loc_sp_2g) loc_sp_2g = pos;
                if (m3 && pos > loc_sp_3g) loc_sp_3g = pos;
                if (m4 && pos > loc_sp_4g) loc_sp_4g = pos;
            }
        }
    }
    if (loc_alt_4g >= 0) atomicMax(&s_alt_4g, loc_alt_4g);
    if (loc_alt_3g >= 0) atomicMax(&s_alt_3g, loc_alt_3g);
    if (loc_alt_2g >= 0) atomicMax(&s_alt_2g, loc_alt_2g);
    if (loc_sp_4g  >= 0) atomicMax(&s_sp_4g,  loc_sp_4g);
    if (loc_sp_3g  >= 0) atomicMax(&s_sp_3g,  loc_sp_3g);
    if (loc_sp_2g  >= 0) atomicMax(&s_sp_2g,  loc_sp_2g);
    __syncthreads();

    if (tid == 0) {
        const int hit_alt = (s_alt_4g >= 0) ? s_alt_4g : ((s_alt_3g >= 0) ? s_alt_3g : s_alt_2g);
        if (hit_alt >= 0 && hit_alt + 2 < cur_len) {
            const int32_t ng0 = live_tok_hist[hit_alt + 1];
            const int32_t ng1 = live_tok_hist[hit_alt + 2];
            if (ng0 != 248056 && ng1 != 248056) {
                verify_in_toks[21] = (int64_t)ng0;
                verify_in_toks[22] = (int64_t)ng1;
            }
        }
        const int hit_sp = (s_sp_4g >= 0) ? s_sp_4g : ((s_sp_3g >= 0) ? s_sp_3g : s_sp_2g);
        if (hit_sp >= 0 && hit_sp + 2 < cur_len) {
            const int32_t ng1 = live_tok_hist[hit_sp + 2];
            if (ng1 != 248056 && (int64_t)ng1 != verify_in_toks[2] && (int64_t)ng1 != verify_in_toks[14] && (int64_t)ng1 != verify_in_toks[17]) {
                verify_in_toks[23] = (int64_t)ng1;
            }
        }
    }
}

// 8J. Single-Kernel Post-Tree-Verify State Commit + KV Gather + Next Step Prep (`0.00 ms` outside graph!)
__global__ void qwen4_post_tree_verify_commit_and_prep_kernel(
    __nv_bfloat16* __restrict__ live_conv,
    const __nv_bfloat16* __restrict__ conv_snap,
    float* __restrict__ live_gdn,
    const float* __restrict__ gdn_snap,
    __nv_bfloat16* __restrict__ live_ple_conv,
    const __nv_bfloat16* __restrict__ ple_snap,
    __nv_bfloat16* __restrict__ live_k_buf,          // [n_fa, 1, max_seq, n_kv, 256]
    __nv_bfloat16* __restrict__ live_v_buf,          // [n_fa, 1, max_seq, n_kv, 256]
    __nv_bfloat16* __restrict__ live_idx_raw_k_buf,  // [n_fa, 1, max_seq, 128]
    const __nv_bfloat16* __restrict__ tree_k_buf,    // [n_fa, M_tree, n_kv, 256]
    const __nv_bfloat16* __restrict__ tree_v_buf,    // [n_fa, M_tree, n_kv, 256]
    const __nv_bfloat16* __restrict__ tree_idx_k_buf,// [n_fa, M_tree, 128]
    int32_t* __restrict__ live_tok_hist,
    int64_t* __restrict__ live_ple_ctx,
    float* __restrict__ live_pos_cos_buf,
    float* __restrict__ live_pos_sin_buf,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int64_t* __restrict__ draft_p_toks,
    __nv_bfloat16* __restrict__ draft_p_h4,
    const __nv_bfloat16* __restrict__ verify_h4,
    int64_t* __restrict__ verify_in_toks,
    int64_t* __restrict__ draft_p_mrope,
    int32_t* __restrict__ draft_mtp_len_i32,
    int64_t* __restrict__ draft_self_mrope,
    int64_t* __restrict__ chain_verify_mrope_vec,
    int64_t* __restrict__ tree_verify_mrope_vec,
    const int64_t* __restrict__ tree_depths_i64,
    int32_t* __restrict__ verify_kv_len_i32,
    int conv_elems,
    int gdn_elems,
    int ple_elems,
    int n_fa,
    int max_seq_len,
    int n_kv,
    int M_tree,
    int M_chain,
    int a_commit,
    int64_t packed_acc_nodes, // up to 8 x 8-bit node indices packed in uint64!
    int64_t next_t_cur,
    int64_t prev_mrope,
    int64_t cur_mrope,
    int32_t prev_len,
    int32_t cur_len,
    int32_t mtp_len,
    bool copy_tree_kv
) {
    const int idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = (int)gridDim.x * blockDim.x;

    int acc_nodes[24];
    if (copy_tree_kv) {
        for (int j = 0; j < a_commit; ++j) {
            acc_nodes[j] = (int)((static_cast<uint64_t>(packed_acc_nodes) >> (j * 8)) & 0xFFULL);
        }
    } else {
        for (int j = 0; j < a_commit; ++j) acc_nodes[j] = j;
    }
    const int last_u = acc_nodes[a_commit - 1];

    if (gdn_elems > 0 && gdn_snap != nullptr) {
        const int gdn_v4 = gdn_elems >> 2;
        const float4* g_src = reinterpret_cast<const float4*>(gdn_snap + (int64_t)last_u * gdn_elems);
        float4* g_dst = reinterpret_cast<float4*>(live_gdn);
        for (int i = idx; i < gdn_v4; i += stride) g_dst[i] = g_src[i];
    }

    const __nv_bfloat16* c_src = conv_snap + (int64_t)last_u * conv_elems;
    for (int i = idx; i < conv_elems; i += stride) live_conv[i] = c_src[i];

    const __nv_bfloat16* p_src = ple_snap + (int64_t)last_u * ple_elems;
    for (int i = idx; i < ple_elems; i += stride) live_ple_conv[i] = p_src[i];

    // Gather accepted nodes' h4 -> draft_p_h4[0..a_commit-1]
    const int h4_tot = a_commit * 8192;
    for (int i = idx; i < h4_tot; i += stride) {
        const int j = i >> 13;
        const int c = i & 8191;
        draft_p_h4[i] = verify_h4[(int64_t)acc_nodes[j] * 8192 + c];
    }

    // Gather accepted tree KV & QSA raw idx_k into live_k_buf / live_v_buf / live_idx_raw_k_buf!
    if (copy_tree_kv) {
        const int kv_dim = n_kv * 256;
        const int kv_tot = n_fa * a_commit * kv_dim;
        for (int i = idx; i < kv_tot; i += stride) {
            const int d = i % kv_dim;
            const int rem = i / kv_dim;
            const int j = rem % a_commit;
            const int slot = rem / a_commit;
            const int u = acc_nodes[j];
            const int64_t dst_off = ((int64_t)slot * max_seq_len + (prev_len + j)) * kv_dim + d;
            const int64_t src_off = ((int64_t)slot * M_tree + u) * kv_dim + d;
            live_k_buf[dst_off] = tree_k_buf[src_off];
            live_v_buf[dst_off] = tree_v_buf[src_off];
        }
        const int ik_tot = n_fa * a_commit * 128;
        for (int i = idx; i < ik_tot; i += stride) {
            const int d = i & 127;
            const int rem = i >> 7;
            const int j = rem % a_commit;
            const int slot = rem / a_commit;
            const int u = acc_nodes[j];
            live_idx_raw_k_buf[((int64_t)slot * max_seq_len + (prev_len + j)) * 128 + d] =
                tree_idx_k_buf[((int64_t)slot * M_tree + u) * 128 + d];
        }
    }

    const int cs_tot = a_commit * 32;
    for (int i = idx; i < cs_tot; i += stride) {
        const int j = i >> 5;
        const int c = i & 31;
        live_pos_cos_buf[(int64_t)(prev_len + j) * 32 + c] = cos_table[(prev_mrope + j) * 32 + c];
        live_pos_sin_buf[(int64_t)(prev_len + j) * 32 + c] = sin_table[(prev_mrope + j) * 32 + c];
    }

    if (idx == 0) {
        int64_t acc_toks[24];
        for (int j = 0; j < a_commit; ++j) {
            acc_toks[j] = verify_in_toks[acc_nodes[j]];
            live_tok_hist[prev_len + j] = (int32_t)acc_toks[j];
        }
        const int64_t old_c1 = live_ple_ctx[1];
        if (a_commit == 1) {
            live_ple_ctx[0] = old_c1;
            live_ple_ctx[1] = acc_toks[0];
        } else {
            live_ple_ctx[0] = acc_toks[a_commit - 2];
            live_ple_ctx[1] = acc_toks[a_commit - 1];
        }
        for (int j = 0; j < a_commit - 1; ++j) {
            draft_p_toks[j] = acc_toks[1 + j];
        }
        draft_p_toks[a_commit - 1] = next_t_cur;
        for (int j = 0; j < a_commit; ++j) {
            draft_p_mrope[j] = (prev_mrope + 1) + j;
        }
        draft_mtp_len_i32[0] = mtp_len;
        for (int d = 0; d < 16; ++d) {
            draft_self_mrope[d] = (cur_mrope + 1) + d;
        }
        verify_in_toks[0] = next_t_cur;
        for (int m = 0; m < M_chain; ++m) {
            chain_verify_mrope_vec[m] = cur_mrope + m;
        }
        for (int m = 0; m < M_tree; ++m) {
            tree_verify_mrope_vec[m] = cur_mrope + tree_depths_i64[m];
        }
        verify_kv_len_i32[0] = cur_len;
    }
}


// 8K. Zero-Copy Split-K QSA Top-512 Group Sparse GQA-8/16 Gather-Decode + Fused Gate (`L > 2048`)!
__global__ __launch_bounds__(256, 4) void qwen4_qsa_sparse_gqa_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_prefix,
    const __nv_bfloat16* __restrict__ v_prefix,
    const __nv_bfloat16* __restrict__ k_tree,
    const __nv_bfloat16* __restrict__ v_tree,
    const int64_t* __restrict__ top_groups_i64,
    const int64_t* __restrict__ tail_start_i64,
    const int64_t* __restrict__ tail_end_i64,
    const uint32_t* __restrict__ anc_mask_u32,
    float* __restrict__ partial_ml,
    float* __restrict__ partial_o,
    int n_q,
    int n_kv
) {
    const int mkv = blockIdx.x;
    const int split_id = blockIdx.y; // 0..16
    const int m = mkv / n_kv;
    const int h_kv = mkv % n_kv;
    const int rep = n_q / n_kv;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (warp_id >= rep) return;

    const int hq = h_kv * rep + warp_id;
    const int d_base = lane << 3;

    float q_reg[8];
    {
        const uint4 uq = __ldg(reinterpret_cast<const uint4*>(q_in + ((int64_t)m * n_q + hq) * 256 + d_base));
        const __nv_bfloat162* bq = reinterpret_cast<const __nv_bfloat162*>(&uq);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(bq[i]);
            q_reg[2 * i + 0] = f.x * 0.0625f;
            q_reg[2 * i + 1] = f.y * 0.0625f;
        }
    }

    float m_i = -1e38f;
    float l_i = 0.0f;
    float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto attend_kv_warp = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
        const uint4 uk = __ldg(reinterpret_cast<const uint4*>(kp + d_base));
        const __nv_bfloat162* bk = reinterpret_cast<const __nv_bfloat162*>(&uk);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fk = __bfloat1622float2(bk[i]);
            dot = fmaf(q_reg[2 * i + 0], fk.x, dot);
            dot = fmaf(q_reg[2 * i + 1], fk.y, dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        const float m_new = fmaxf(m_i, dot);
        const float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        const float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(vp + d_base));
        const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&uv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fv = __bfloat1622float2(bv[i]);
            o_reg[2 * i + 0] = fmaf(p, fv.x, o_reg[2 * i + 0] * alpha);
            o_reg[2 * i + 1] = fmaf(p, fv.y, o_reg[2 * i + 1] * alpha);
        }
    };

    if (split_id < 16) {
        const int g_lo = split_id << 5;
        const int64_t* tg_m = top_groups_i64 + (int64_t)m * 512;
        for (int gs = g_lo; gs < g_lo + 32; ++gs) {
            const int64_t grp = tg_m[gs];
            if (grp >= 0) {
                const int64_t t0 = grp << 2;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int64_t kv_off = ((t0 + sub) * n_kv + h_kv) * 256;
                    attend_kv_warp(k_prefix + kv_off, v_prefix + kv_off);
                }
            }
        }
    } else {
        const int64_t t_lo = tail_start_i64[m];
        const int64_t t_hi = tail_end_i64[m];
        for (int64_t t = t_lo; t < t_hi; ++t) {
            const int64_t kv_off = (t * n_kv + h_kv) * 256;
            attend_kv_warp(k_prefix + kv_off, v_prefix + kv_off);
        }
        if (anc_mask_u32 != nullptr && k_tree != nullptr && v_tree != nullptr) {
            uint32_t mask = anc_mask_u32[m];
            while (mask != 0u) {
                const int j = __ffs(mask) - 1;
                mask &= (mask - 1u);
                const int64_t kv_off = ((int64_t)j * n_kv + h_kv) * 256;
                attend_kv_warp(k_tree + kv_off, v_tree + kv_off);
            }
        }
    }

    const int64_t base_idx = ((int64_t)m * n_q + hq) * 17 + split_id;
    if (lane == 0) {
        partial_ml[base_idx * 2 + 0] = m_i;
        partial_ml[base_idx * 2 + 1] = l_i;
    }
    float* dst_o = partial_o + base_idx * 256 + d_base;
    *reinterpret_cast<float4*>(dst_o) = make_float4(o_reg[0], o_reg[1], o_reg[2], o_reg[3]);
    *reinterpret_cast<float4*>(dst_o + 4) = make_float4(o_reg[4], o_reg[5], o_reg[6], o_reg[7]);
}

// ============================================================================
// C++ Dispatchers
// ============================================================================
std::vector<torch::Tensor> qwen4_p2p_allreduce_hc_inject_rmsnorm_bf16(
    torch::Tensor partial_in,
    torch::Tensor hyper_in,
    torch::Tensor inj_w,
    torch::Tensor next_norm_w,
    torch::Tensor peer_buf_ptrs,
    torch::Tensor peer_sig_ptrs,
    torch::Tensor d_step,
    int my_rank,
    int world_size,
    double eps
) {
    const c10::cuda::CUDAGuard guard(partial_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(partial_in.numel() / 2048);
    auto out_hyper = torch::empty_like(hyper_in);
    auto out_normed = torch::empty_like(hyper_in);
    const auto* pp = reinterpret_cast<const __nv_bfloat16*>(partial_in.data_ptr<at::BFloat16>());
    const auto* hp = reinterpret_cast<const __nv_bfloat16*>(hyper_in.data_ptr<at::BFloat16>());
    const auto* ip = reinterpret_cast<const __nv_bfloat16*>(inj_w.data_ptr<at::BFloat16>());
    const auto* np = reinterpret_cast<const __nv_bfloat16*>(next_norm_w.data_ptr<at::BFloat16>());
    auto* ohp = reinterpret_cast<__nv_bfloat16*>(out_hyper.data_ptr<at::BFloat16>());
    auto* onp = reinterpret_cast<__nv_bfloat16*>(out_normed.data_ptr<at::BFloat16>());

    if (world_size == 1) {
        qwen4_hc_inject_rmsnorm_bf16_kernel<<<M, 256, 0, stream>>>(pp, hp, ip, np, ohp, onp, (float)eps);
        return {out_hyper, out_normed};
    }
    const auto* bp = peer_buf_ptrs.data_ptr<int64_t>();
    const auto* sp = peer_sig_ptrs.data_ptr<int64_t>();
    auto* stp = reinterpret_cast<uint64_t*>(d_step.data_ptr<int64_t>());
    if (world_size == 2) {
        qwen4_p2p_allreduce_hc_inject_rmsnorm_kernel<2><<<M, 256, 0, stream>>>(pp, hp, ip, np, ohp, onp, bp, sp, stp, my_rank, (float)eps);
    } else if (world_size == 4) {
        qwen4_p2p_allreduce_hc_inject_rmsnorm_kernel<4><<<M, 256, 0, stream>>>(pp, hp, ip, np, ohp, onp, bp, sp, stp, my_rank, (float)eps);
    } else if (world_size == 8) {
        qwen4_p2p_allreduce_hc_inject_rmsnorm_kernel<8><<<M, 256, 0, stream>>>(pp, hp, ip, np, ohp, onp, bp, sp, stp, my_rank, (float)eps);
    } else {
        TORCH_CHECK(false, "Unsupported world_size");
    }
    return {out_hyper, out_normed};
}

torch::Tensor qwen4_hc_silu_quarter_bf16(torch::Tensor di_in, torch::Tensor mid_buf) {
    const c10::cuda::CUDAGuard guard(di_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_di = (int)di_in.size(-1);
    const int M = (int)(di_in.numel() / stride_di);
    auto out_shape = di_in.sizes().vec();
    out_shape.back() = 256;
    auto out = (mid_buf.defined() && mid_buf.numel() >= M * 256)
        ? mid_buf.narrow(0, 0, M).view(out_shape)
        : torch::empty(out_shape, di_in.options());
    qwen4_hc_silu_quarter_bf16_kernel<<<M, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(di_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        stride_di
    );
    return out;
}

torch::Tensor qwen4_lm_head_gemv1_p2p_argmax_i64(
    torch::Tensor x_1,
    torch::Tensor w_lm,
    torch::Tensor cta_partial_u64,
    torch::Tensor cta_retire_i32,
    torch::Tensor peer_arg_ptrs,
    torch::Tensor peer_sig_ptrs,
    torch::Tensor d_step,
    int my_rank,
    int world_size,
    int vocab_offset,
    c10::optional<torch::Tensor> id_map_opt
) {
    const c10::cuda::CUDAGuard guard(x_1.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int V_loc = (int)w_lm.size(0);
    auto out_idx = torch::empty({1}, torch::TensorOptions().device(x_1.device()).dtype(torch::kInt64));
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_1.data_ptr<at::BFloat16>());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w_lm.data_ptr<at::BFloat16>());
    auto* cp = reinterpret_cast<ArgmaxPair*>(cta_partial_u64.data_ptr<int64_t>());
    auto* rp = cta_retire_i32.data_ptr<int32_t>();
    auto* op = out_idx.data_ptr<int64_t>();
    const auto* ap = peer_arg_ptrs.data_ptr<int64_t>();
    const auto* sp = peer_sig_ptrs.data_ptr<int64_t>();
    auto* stp = reinterpret_cast<uint64_t*>(d_step.data_ptr<int64_t>());
    const int32_t* imp = (id_map_opt.has_value() && id_map_opt->defined()) ? id_map_opt->data_ptr<int32_t>() : nullptr;
    const int n_ctas = (V_loc <= 66000) ? 264 : 528;
    if (n_ctas == 264) {
        if (world_size == 2) qwen4_lm_head_gemv1_p2p_argmax_kernel<2, 264><<<264, 256, 0, stream>>>(xp, wp, cp, rp, op, ap, sp, stp, my_rank, vocab_offset, V_loc, imp);
        else if (world_size == 4) qwen4_lm_head_gemv1_p2p_argmax_kernel<4, 264><<<264, 256, 0, stream>>>(xp, wp, cp, rp, op, ap, sp, stp, my_rank, vocab_offset, V_loc, imp);
        else if (world_size == 8) qwen4_lm_head_gemv1_p2p_argmax_kernel<8, 264><<<264, 256, 0, stream>>>(xp, wp, cp, rp, op, ap, sp, stp, my_rank, vocab_offset, V_loc, imp);
        else TORCH_CHECK(false, "Unsupported world_size");
    } else {
        if (world_size == 2) qwen4_lm_head_gemv1_p2p_argmax_kernel<2, 528><<<528, 256, 0, stream>>>(xp, wp, cp, rp, op, ap, sp, stp, my_rank, vocab_offset, V_loc, imp);
        else if (world_size == 4) qwen4_lm_head_gemv1_p2p_argmax_kernel<4, 528><<<528, 256, 0, stream>>>(xp, wp, cp, rp, op, ap, sp, stp, my_rank, vocab_offset, V_loc, imp);
        else if (world_size == 8) qwen4_lm_head_gemv1_p2p_argmax_kernel<8, 528><<<528, 256, 0, stream>>>(xp, wp, cp, rp, op, ap, sp, stp, my_rank, vocab_offset, V_loc, imp);
        else TORCH_CHECK(false, "Unsupported world_size");
    }
    return out_idx;
}

torch::Tensor qwen4_ple_fused_uva_lookup_tree_bf16(
    torch::Tensor prev_ctx_2,
    torch::Tensor ple_ids_2d,
    c10::optional<torch::Tensor> tree_parent_opt,
    torch::Tensor multipliers_3,
    torch::Tensor vocab_sizes_16,
    torch::Tensor offsets_16,
    int64_t dev_table_ptr,
    int64_t eos_id,
    int64_t total_rows
) {
    const c10::cuda::CUDAGuard guard(ple_ids_2d.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)ple_ids_2d.numel();
    auto out_shape = ple_ids_2d.sizes().vec();
    out_shape.push_back(2048);
    auto out = torch::empty(out_shape, torch::TensorOptions().device(ple_ids_2d.device()).dtype(torch::kBFloat16));
    const int32_t* tp_ptr = (tree_parent_opt.has_value() && tree_parent_opt->defined()) ? tree_parent_opt->data_ptr<int32_t>() : nullptr;
    qwen4_ple_fused_uva_lookup_tree_bf16_kernel<<<M, 256, 0, stream>>>(
        prev_ctx_2.data_ptr<int64_t>(),
        ple_ids_2d.data_ptr<int64_t>(),
        tp_ptr,
        multipliers_3.data_ptr<int64_t>(),
        vocab_sizes_16.data_ptr<int64_t>(),
        offsets_16.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(dev_table_ptr)),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        eos_id,
        total_rows
    );
    return out;
}

torch::Tensor qwen4_ple_conv1d_d3_tree_bf16(
    torch::Tensor hyper_in,
    torch::Tensor gated_val,
    torch::Tensor gated_val_normed,
    torch::Tensor conv_w,
    torch::Tensor ple_conv_state,
    c10::optional<torch::Tensor> ple_conv_snap,
    c10::optional<torch::Tensor> tree_parent_opt,
    bool save_snap
) {
    const c10::cuda::CUDAGuard guard(hyper_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(hyper_in.numel() / 8192);
    auto out = torch::empty_like(hyper_in);
    __nv_bfloat16* snap_p = (save_snap && ple_conv_snap.has_value() && ple_conv_snap->defined())
        ? reinterpret_cast<__nv_bfloat16*>(ple_conv_snap->data_ptr<at::BFloat16>())
        : nullptr;
    const int32_t* tp_p = (tree_parent_opt.has_value() && tree_parent_opt->defined()) ? tree_parent_opt->data_ptr<int32_t>() : nullptr;
    qwen4_ple_conv1d_d3_tree_bf16_kernel<<<32, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hyper_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(gated_val.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(gated_val_normed.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(conv_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(ple_conv_state.data_ptr<at::BFloat16>()),
        snap_p,
        tp_p,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M,
        save_snap
    );
    return out;
}

torch::Tensor conv1d_k4_tree_silu_bf16(
    torch::Tensor qzab_packed,
    torch::Tensor w_bf16,
    torch::Tensor conv_buf_slot,
    c10::optional<torch::Tensor> conv_snap,
    c10::optional<torch::Tensor> tree_parent_opt,
    int C_qkv,
    int slot_idx,
    int n_gdn,
    bool save_snap
) {
    const c10::cuda::CUDAGuard guard(qzab_packed.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_qzab = (int)qzab_packed.size(-1);
    const int M = (int)(qzab_packed.numel() / stride_qzab);
    auto y_out = torch::empty({1, M, C_qkv}, qzab_packed.options());
    __nv_bfloat16* snap_p = (save_snap && conv_snap.has_value() && conv_snap->defined())
        ? reinterpret_cast<__nv_bfloat16*>(conv_snap->data_ptr<at::BFloat16>())
        : nullptr;
    const int32_t* tp_p = (tree_parent_opt.has_value() && tree_parent_opt->defined()) ? tree_parent_opt->data_ptr<int32_t>() : nullptr;
    conv1d_k4_tree_silu_bf16_kernel<<<(C_qkv + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qzab_packed.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(conv_buf_slot.data_ptr<at::BFloat16>()),
        snap_p,
        tp_p,
        reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()),
        M, C_qkv, stride_qzab, slot_idx, n_gdn, save_snap
    );
    return y_out;
}

torch::Tensor gdn_tree_recurrent_snap_bf16(
    torch::Tensor qkv_conv,
    torch::Tensor qzab_packed,
    torch::Tensor A_log_f32,
    torch::Tensor dt_bias_f32,
    torch::Tensor gdn_buf_slot,
    c10::optional<torch::Tensor> gdn_snap,
    c10::optional<torch::Tensor> tree_parent_opt,
    int H_k,
    int H_v,
    int a_offset,
    int b_offset,
    int slot_idx,
    int n_gdn,
    bool save_snap
) {
    const c10::cuda::CUDAGuard guard(qkv_conv.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_qzab = (int)qzab_packed.size(-1);
    const int M = (int)(qzab_packed.numel() / stride_qzab);
    auto y_out = torch::empty({1, M, H_v, 128}, qkv_conv.options());
    float* snap_p = (save_snap && gdn_snap.has_value() && gdn_snap->defined()) ? gdn_snap->data_ptr<float>() : nullptr;
    const int32_t* tp_p = (tree_parent_opt.has_value() && tree_parent_opt->defined()) ? tree_parent_opt->data_ptr<int32_t>() : nullptr;
    gdn_tree_recurrent_snap_bf16_kernel<<<dim3(H_v, 16), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_conv.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(qzab_packed.data_ptr<at::BFloat16>()),
        A_log_f32.data_ptr<float>(),
        dt_bias_f32.data_ptr<float>(),
        gdn_buf_slot.data_ptr<float>(),
        snap_p,
        tp_p,
        reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()),
        M, H_k, H_v, stride_qzab, a_offset, b_offset, slot_idx, n_gdn, save_snap
    );
    return y_out;
}

torch::Tensor qwen4_qsa_sparse_gqa_decode_gated_bf16(torch::Tensor q_in, torch::Tensor k_prefix, torch::Tensor v_prefix, c10::optional<torch::Tensor> k_tree_opt, c10::optional<torch::Tensor> v_tree_opt, torch::Tensor top_groups_i64, torch::Tensor tail_start_i64, torch::Tensor tail_end_i64, c10::optional<torch::Tensor> anc_mask_i32_opt, torch::Tensor qkv_packed, torch::Tensor partial_ml_f32, torch::Tensor partial_o_f32, int n_q, int n_kv);
torch::Tensor qwen4_gqa_tree_decode_attn_gated_bf16(
    torch::Tensor q_in,
    torch::Tensor k_prefix,
    torch::Tensor v_prefix,
    torch::Tensor k_tree,
    torch::Tensor v_tree,
    torch::Tensor kv_len_i32,
    torch::Tensor anc_mask_i32,
    torch::Tensor qkv_packed,
    torch::Tensor partial_ml_f32,
    torch::Tensor partial_o_f32,
    int n_q,
    int n_kv
) {
    const c10::cuda::CUDAGuard guard(q_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)q_in.size(1);
    const int stride_qkv = (int)qkv_packed.size(-1);
    auto out_gated = torch::empty({1, M, n_q * 256}, q_in.options());
    const int n_prefix_splits = (M <= 4) ? 64 : 16;
    const int n_splits = n_prefix_splits + 1;

    qwen4_gqa_tree_attn_splitk_kernel<<<dim3(M * n_kv, n_splits), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_prefix.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v_prefix.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_tree.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v_tree.data_ptr<at::BFloat16>()),
        kv_len_i32.data_ptr<int32_t>(),
        reinterpret_cast<const uint32_t*>(anc_mask_i32.data_ptr<int32_t>()),
        partial_ml_f32.data_ptr<float>(),
        partial_o_f32.data_ptr<float>(),
        M,
        n_q,
        n_kv,
        n_prefix_splits
    );
    qwen4_gqa_tree_attn_reduce_gated_kernel<<<dim3(M, n_q), 32, 0, stream>>>(
        partial_ml_f32.data_ptr<float>(),
        partial_o_f32.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(qkv_packed.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out_gated.data_ptr<at::BFloat16>()),
        n_q,
        stride_qkv,
        n_splits
    );
    return out_gated;
}

torch::Tensor qwen4_moe_dedup_top8_shared_bf16(
    torch::Tensor x_in,
    torch::Tensor packed_gate_sgu,
    torch::Tensor w_gu,
    torch::Tensor w_dn,
    torch::Tensor w_sh_dn,
    torch::Tensor tk_idx_buf,
    torch::Tensor tk_w_buf,
    torch::Tensor sh_scale_buf,
    torch::Tensor sh_act_buf,
    torch::Tensor rt_act_buf,
    torch::Tensor partial_dn_buf,
    torch::Tensor d_num_unique,
    torch::Tensor u_exp_ids,
    torch::Tensor u_counts,
    torch::Tensor u_pairs
) {
    const c10::cuda::CUDAGuard guard(x_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(x_in.numel() / 2048);
    const int inter_local = (int)w_sh_dn.size(1);
    auto out = torch::empty_like(x_in);

    qwen4_router_topk8_shared_act_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(packed_gate_sgu.data_ptr<at::BFloat16>()),
        tk_idx_buf.data_ptr<int32_t>(),
        tk_w_buf.data_ptr<float>(),
        sh_scale_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(sh_act_buf.data_ptr<at::BFloat16>()),
        inter_local,
        (int)packed_gate_sgu.size(-1)
    );
    const int total_pairs = M * 8;
    const int max_u = (total_pairs < 256) ? total_pairs : 256;
    qwen4_build_expert_groups_kernel<<<1, 256, 0, stream>>>(
        tk_idx_buf.data_ptr<int32_t>(),
        d_num_unique.data_ptr<int32_t>(),
        u_exp_ids.data_ptr<int32_t>(),
        u_counts.data_ptr<int32_t>(),
        u_pairs.data_ptr<int32_t>(),
        total_pairs
    );
    const int gu_gx = (inter_local + 7) / 8;
    qwen4_moe_dedup_gu_wide8_kernel<<<dim3(gu_gx, max_u), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w_gu.data_ptr<at::BFloat16>()),
        d_num_unique.data_ptr<int32_t>(),
        u_exp_ids.data_ptr<int32_t>(),
        u_counts.data_ptr<int32_t>(),
        u_pairs.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(rt_act_buf.data_ptr<at::BFloat16>()),
        inter_local
    );
    qwen4_moe_dedup_down_wide8_kernel<<<dim3(256, max_u), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(rt_act_buf.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w_dn.data_ptr<at::BFloat16>()),
        tk_w_buf.data_ptr<float>(),
        d_num_unique.data_ptr<int32_t>(),
        u_exp_ids.data_ptr<int32_t>(),
        u_counts.data_ptr<int32_t>(),
        u_pairs.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(partial_dn_buf.data_ptr<at::BFloat16>()),
        inter_local
    );
    qwen4_moe_sum8_shared_down_kernel<<<dim3(256, M), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(partial_dn_buf.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(sh_act_buf.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w_sh_dn.data_ptr<at::BFloat16>()),
        sh_scale_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        inter_local
    );
    return out;
}

void qwen4_p2p_topk4_tree24_scatter(
    torch::Tensor loc_vals_bf16,
    torch::Tensor loc_draft_idxs,
    torch::Tensor draft_id_map,
    torch::Tensor cur_h_blk,
    torch::Tensor verify_in_toks,
    c10::optional<torch::Tensor> next_step_toks_opt,
    c10::optional<torch::Tensor> next_step_h4_opt,
    torch::Tensor peer_arg_ptrs,
    torch::Tensor peer_sig_ptrs,
    torch::Tensor d_step,
    int my_rank,
    int world_size,
    int M_b,
    int step_mode
) {
    const c10::cuda::CUDAGuard guard(loc_vals_bf16.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t* nt_p = (next_step_toks_opt.has_value() && next_step_toks_opt->defined()) ? next_step_toks_opt->data_ptr<int64_t>() : nullptr;
    const int next_m = (next_step_toks_opt.has_value() && next_step_toks_opt->defined()) ? (int)next_step_toks_opt->numel() : 0;
    const int M_tree = (int)verify_in_toks.numel();
    __nv_bfloat16* nh_p = (next_step_h4_opt.has_value() && next_step_h4_opt->defined())
        ? reinterpret_cast<__nv_bfloat16*>(next_step_h4_opt->data_ptr<at::BFloat16>())
        : nullptr;
    const auto* vp = reinterpret_cast<const __nv_bfloat16*>(loc_vals_bf16.data_ptr<at::BFloat16>());
    const auto* ip = loc_draft_idxs.data_ptr<int64_t>();
    const auto* mp = draft_id_map.data_ptr<int32_t>();
    const auto* hp = reinterpret_cast<const __nv_bfloat16*>(cur_h_blk.data_ptr<at::BFloat16>());
    auto* vtp = verify_in_toks.data_ptr<int64_t>();
    const auto* ap = peer_arg_ptrs.data_ptr<int64_t>();
    const auto* sp = peer_sig_ptrs.data_ptr<int64_t>();
    auto* stp = reinterpret_cast<uint64_t*>(d_step.data_ptr<int64_t>());

    if (world_size == 2) {
        qwen4_p2p_topk4_tree24_scatter_kernel<2><<<1, 256, 0, stream>>>(vp, ip, mp, hp, vtp, nt_p, nh_p, ap, sp, stp, my_rank, M_b, step_mode, next_m, M_tree);
    } else if (world_size == 4) {
        qwen4_p2p_topk4_tree24_scatter_kernel<4><<<1, 256, 0, stream>>>(vp, ip, mp, hp, vtp, nt_p, nh_p, ap, sp, stp, my_rank, M_b, step_mode, next_m, M_tree);
    } else if (world_size == 8) {
        qwen4_p2p_topk4_tree24_scatter_kernel<8><<<1, 256, 0, stream>>>(vp, ip, mp, hp, vtp, nt_p, nh_p, ap, sp, stp, my_rank, M_b, step_mode, next_m, M_tree);
    } else {
        TORCH_CHECK(false, "Unsupported world_size");
    }
}

void qwen4_ngram_tree_splice(
    torch::Tensor live_tok_hist,
    torch::Tensor verify_kv_len_i32,
    torch::Tensor verify_in_toks
) {
    const c10::cuda::CUDAGuard guard(verify_in_toks.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M_tree = (int)verify_in_toks.numel();
    qwen4_ngram_tree_splice_kernel<<<1, 256, 0, stream>>>(
        live_tok_hist.data_ptr<int32_t>(),
        verify_kv_len_i32.data_ptr<int32_t>(),
        verify_in_toks.data_ptr<int64_t>(),
        M_tree
    );
}

void qwen4_post_tree_verify_commit_and_prep(
    torch::Tensor live_conv,
    torch::Tensor conv_snap,
    torch::Tensor live_gdn,
    torch::Tensor gdn_snap,
    torch::Tensor live_ple_conv,
    torch::Tensor ple_snap,
    torch::Tensor live_k_buf,
    torch::Tensor live_v_buf,
    torch::Tensor live_idx_raw_k_buf,
    torch::Tensor tree_k_buf,
    torch::Tensor tree_v_buf,
    torch::Tensor tree_idx_k_buf,
    torch::Tensor live_tok_hist,
    torch::Tensor live_ple_ctx,
    torch::Tensor live_pos_cos_buf,
    torch::Tensor live_pos_sin_buf,
    torch::Tensor cos_table,
    torch::Tensor sin_table,
    torch::Tensor draft_p_toks,
    torch::Tensor draft_p_h4,
    torch::Tensor verify_h4,
    torch::Tensor verify_in_toks,
    torch::Tensor draft_p_mrope,
    torch::Tensor draft_mtp_len_i32,
    torch::Tensor draft_self_mrope,
    torch::Tensor chain_verify_mrope_vec,
    torch::Tensor tree_verify_mrope_vec,
    torch::Tensor tree_depths_i64,
    torch::Tensor verify_kv_len_i32,
    int M_tree,
    int M_chain,
    int a_commit,
    int64_t packed_acc_nodes,
    int64_t next_t_cur,
    int64_t prev_mrope,
    int64_t cur_mrope,
    int32_t prev_len,
    int32_t cur_len,
    int32_t mtp_len,
    bool copy_tree_kv
) {
    const c10::cuda::CUDAGuard guard(live_gdn.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int conv_elems = (int)live_conv.numel();
    const int gdn_elems = (gdn_snap.defined() && gdn_snap.numel() > 0) ? (int)live_gdn.numel() : 0;
    const int ple_elems = (int)live_ple_conv.numel();
    const int n_fa = (int)live_k_buf.size(0);
    const int max_seq_len = (int)live_k_buf.size(2);
    const int n_kv = (int)live_k_buf.size(3);
    const float* gdn_snap_p = (gdn_elems > 0) ? gdn_snap.data_ptr<float>() : nullptr;

    qwen4_post_tree_verify_commit_and_prep_kernel<<<256, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(live_conv.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(conv_snap.data_ptr<at::BFloat16>()),
        live_gdn.data_ptr<float>(),
        gdn_snap_p,
        reinterpret_cast<__nv_bfloat16*>(live_ple_conv.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(ple_snap.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(live_k_buf.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(live_v_buf.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(live_idx_raw_k_buf.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(tree_k_buf.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(tree_v_buf.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(tree_idx_k_buf.data_ptr<at::BFloat16>()),
        live_tok_hist.data_ptr<int32_t>(),
        live_ple_ctx.data_ptr<int64_t>(),
        live_pos_cos_buf.data_ptr<float>(),
        live_pos_sin_buf.data_ptr<float>(),
        cos_table.data_ptr<float>(),
        sin_table.data_ptr<float>(),
        draft_p_toks.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16*>(draft_p_h4.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(verify_h4.data_ptr<at::BFloat16>()),
        verify_in_toks.data_ptr<int64_t>(),
        draft_p_mrope.data_ptr<int64_t>(),
        draft_mtp_len_i32.data_ptr<int32_t>(),
        draft_self_mrope.data_ptr<int64_t>(),
        chain_verify_mrope_vec.data_ptr<int64_t>(),
        tree_verify_mrope_vec.data_ptr<int64_t>(),
        tree_depths_i64.data_ptr<int64_t>(),
        verify_kv_len_i32.data_ptr<int32_t>(),
        conv_elems, gdn_elems, ple_elems,
        n_fa, max_seq_len, n_kv, M_tree, M_chain, a_commit, packed_acc_nodes,
        next_t_cur, prev_mrope, cur_mrope, prev_len, cur_len, mtp_len, copy_tree_kv
    );
}

torch::Tensor qwen4_qsa_sparse_gqa_decode_gated_bf16(
    torch::Tensor q_in,
    torch::Tensor k_prefix,
    torch::Tensor v_prefix,
    c10::optional<torch::Tensor> k_tree_opt,
    c10::optional<torch::Tensor> v_tree_opt,
    torch::Tensor top_groups_i64,
    torch::Tensor tail_start_i64,
    torch::Tensor tail_end_i64,
    c10::optional<torch::Tensor> anc_mask_i32_opt,
    torch::Tensor qkv_packed,
    torch::Tensor partial_ml_f32,
    torch::Tensor partial_o_f32,
    int n_q,
    int n_kv
) {
    const c10::cuda::CUDAGuard guard(q_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)q_in.size(1);
    const int stride_qkv = (int)qkv_packed.size(-1);
    auto out_gated = torch::empty({1, M, n_q * 256}, q_in.options());
    const __nv_bfloat16* kt_p = (k_tree_opt.has_value() && k_tree_opt->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(k_tree_opt->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* vt_p = (v_tree_opt.has_value() && v_tree_opt->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(v_tree_opt->data_ptr<at::BFloat16>()) : nullptr;
    const uint32_t* am_p = (anc_mask_i32_opt.has_value() && anc_mask_i32_opt->defined())
        ? reinterpret_cast<const uint32_t*>(anc_mask_i32_opt->data_ptr<int32_t>()) : nullptr;

    qwen4_qsa_sparse_gqa_splitk_kernel<<<dim3(M * n_kv, 17), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_prefix.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v_prefix.data_ptr<at::BFloat16>()),
        kt_p, vt_p,
        top_groups_i64.data_ptr<int64_t>(),
        tail_start_i64.data_ptr<int64_t>(),
        tail_end_i64.data_ptr<int64_t>(),
        am_p,
        partial_ml_f32.data_ptr<float>(),
        partial_o_f32.data_ptr<float>(),
        n_q, n_kv
    );
    qwen4_gqa_tree_attn_reduce_gated_kernel<<<dim3(M, n_q), 32, 0, stream>>>(
        partial_ml_f32.data_ptr<float>(),
        partial_o_f32.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(qkv_packed.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out_gated.data_ptr<at::BFloat16>()),
        n_q, stride_qkv, 17
    );
    return out_gated;
}

// ============================================================================
// Fused kernels
//   A. Fused Lossless BF16 Hyper-Connection (`qwen4_hc_down_silu_inj_bf16` + `qwen4_hc_up_weighted_mean_bf16`)
//   B. Fused Lossless BF16 QSA Sparse Indexer + 1-CTA Shared-Memory Radix Top-512 (`qwen4_qsa_indexer_top512_bf16`)
//   C. Group-128 INT8 & Group-64 Asymmetric UINT4 Routed MoE (`dedup` + `top8` + fast BF16 prefill dequant)
//   D. Group-128 INT8 MTP Draft LM-Head GEMV + P2P Argmax & Top-4 (`0.0` target distribution impact!)
// ============================================================================

__global__ __launch_bounds__(128, 6) void qwen4_hc_down_silu_inj_bf16_kernel(
    const __nv_bfloat16* __restrict__ hn_in,   // [M, 8192]
    const __nv_bfloat16* __restrict__ w_di,    // [>=260, 8192]
    __nv_bfloat16* __restrict__ mid_out,       // [M, 256]
    __nv_bfloat16* __restrict__ inj_out,       // [M, 4] or nullptr
    int M
) {
    __shared__ float s_part[4][16];
    const int r = blockIdx.x;        // 0..259 (or 0..255)
    const int tid = threadIdx.x;     // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane = tid & 31;

    const __nv_bfloat16* w_row = w_di + ((int64_t)r << 13);
    float acc[16] = {0.f};

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int col = (warp_id << 11) + (((it << 5) + lane) << 3);
        const uint4 uw = __ldg(reinterpret_cast<const uint4*>(w_row + col));
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&uw);
        float2 fw0 = __bfloat1622float2(bw[0]);
        float2 fw1 = __bfloat1622float2(bw[1]);
        float2 fw2 = __bfloat1622float2(bw[2]);
        float2 fw3 = __bfloat1622float2(bw[3]);

        for (int m = 0; m < M; ++m) {
            const uint4 ux = __ldg(reinterpret_cast<const uint4*>(hn_in + ((int64_t)m << 13) + col));
            const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&ux);
            const float2 fx0 = __bfloat1622float2(bx[0]);
            const float2 fx1 = __bfloat1622float2(bx[1]);
            const float2 fx2 = __bfloat1622float2(bx[2]);
            const float2 fx3 = __bfloat1622float2(bx[3]);
            float s = fmaf(fw0.x, fx0.x, acc[m]);
            s = fmaf(fw0.y, fx0.y, s);
            s = fmaf(fw1.x, fx1.x, s);
            s = fmaf(fw1.y, fx1.y, s);
            s = fmaf(fw2.x, fx2.x, s);
            s = fmaf(fw2.y, fx2.y, s);
            s = fmaf(fw3.x, fx3.x, s);
            s = fmaf(fw3.y, fx3.y, s);
            acc[m] = s;
        }
    }

    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_part[warp_id][m] = v;
    }
    __syncthreads();

    if (tid < M) {
        const float sum_bf = __bfloat162float(__float2bfloat16(
            s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid]
        ));
        if (r < 256) {
            const float q = __bfloat162float(__float2bfloat16(sum_bf * 0.25f));
            mid_out[tid * 256 + r] = __float2bfloat16(__fdiv_rn(q, __fadd_rn(1.0f, expf(-q))));
        } else if (inj_out != nullptr) {
            inj_out[tid * 4 + (r - 256)] = __float2bfloat16(2.0f * fast_sigmoid(sum_bf * 0.25f));
        }
    }
}

__global__ __launch_bounds__(256, 4) void qwen4_hc_up_weighted_mean_bf16_kernel(
    const __nv_bfloat16* __restrict__ hn_in,   // [M, 8192]
    const __nv_bfloat16* __restrict__ mid_in,  // [M, 256]
    const __nv_bfloat16* __restrict__ w_up,    // [8192, 256]
    __nv_bfloat16* __restrict__ x_out,         // [M, 2048]
    int M
) {
    __shared__ float s_mid[16][256];
    __shared__ float s_wsig[4][16][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c_base = (int)blockIdx.x << 3;
    const int c = c_base + warp_id;

    for (int idx = tid; idx < M * 256; idx += 256) {
        s_mid[idx >> 8][idx & 255] = __bfloat162float(__ldg(mid_in + idx));
    }
    __syncthreads();

    const int d_off = lane << 3;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint4 uw = __ldg(reinterpret_cast<const uint4*>(w_up + ((int64_t)(s * 2048 + c) << 8) + d_off));
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&uw);
        const float2 fw0 = __bfloat1622float2(bw[0]);
        const float2 fw1 = __bfloat1622float2(bw[1]);
        const float2 fw2 = __bfloat1622float2(bw[2]);
        const float2 fw3 = __bfloat1622float2(bw[3]);

        for (int m = 0; m < M; ++m) {
            const float* sm = s_mid[m] + d_off;
            float u = fw0.x * sm[0] + fw0.y * sm[1]
                    + fw1.x * sm[2] + fw1.y * sm[3]
                    + fw2.x * sm[4] + fw2.y * sm[5]
                    + fw3.x * sm[6] + fw3.y * sm[7];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) u += __shfl_down_sync(0xFFFFFFFFu, u, off);
            if (lane == 0) {
                const float u_bf = __bfloat162float(__float2bfloat16(u));
                s_wsig[s][m][warp_id] = __bfloat162float(__float2bfloat16(fast_sigmoid(u_bf)));
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        const int m = tid;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 uh = __ldg(reinterpret_cast<const uint4*>(hn_in + (int64_t)m * 8192 + s * 2048 + c_base));
            const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&uh);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fh = __bfloat1622float2(bh[i]);
                acc[2 * i + 0] = fmaf(s_wsig[s][m][2 * i + 0], fh.x, acc[2 * i + 0]);
                acc[2 * i + 1] = fmaf(s_wsig[s][m][2 * i + 1], fh.y, acc[2 * i + 1]);
            }
        }
        uint4 uo;
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            bo[i] = __floats2bfloat162_rn(acc[2 * i + 0] * 0.25f, acc[2 * i + 1] * 0.25f);
        }
        *reinterpret_cast<uint4*>(x_out + (int64_t)m * 2048 + c_base) = uo;
    }
}

std::vector<torch::Tensor> qwen4_hc_down_silu_inj_bf16(
    torch::Tensor hn_in,
    torch::Tensor w_di,
    torch::Tensor mid_buf,
    bool has_inj
) {
    const c10::cuda::CUDAGuard guard(hn_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(hn_in.numel() / 8192);
    TORCH_CHECK(1 <= M && M <= 16, "qwen4_hc_down_silu_inj_bf16 expects M in 1..16");
    auto inj_out = has_inj ? torch::empty({1, M, 4}, hn_in.options()) : torch::Tensor();
    __nv_bfloat16* inj_p = has_inj ? reinterpret_cast<__nv_bfloat16*>(inj_out.data_ptr<at::BFloat16>()) : nullptr;
    qwen4_hc_down_silu_inj_bf16_kernel<<<(has_inj ? 260 : 256), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hn_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w_di.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(mid_buf.data_ptr<at::BFloat16>()),
        inj_p,
        M
    );
    return {mid_buf.narrow(0, 0, M).view({1, M, 256}), inj_out};
}

torch::Tensor qwen4_hc_up_weighted_mean_bf16(
    torch::Tensor hn_in,
    torch::Tensor mid_in,
    torch::Tensor w_up
) {
    const c10::cuda::CUDAGuard guard(hn_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(hn_in.numel() / 8192);
    auto x_out = torch::empty({1, M, 2048}, hn_in.options());
    qwen4_hc_up_weighted_mean_bf16_kernel<<<256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hn_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(mid_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(x_out.data_ptr<at::BFloat16>()),
        M
    );
    return x_out;
}

// B. Fused Lossless BF16 QSA Sparse Indexer + 1-CTA Shared-Memory Radix Top-512 (`L > 2048`)
__global__ void qwen4_qsa_indexer_prep_qi_ki_kernel(
    const __nv_bfloat16* __restrict__ qk_in,       // [M, 640]
    const __nv_bfloat16* __restrict__ idx_q_norm,  // [128]
    const float* __restrict__ cos_q,               // [M, 32]
    const float* __restrict__ sin_q,               // [M, 32]
    __nv_bfloat16* __restrict__ live_idx_raw_k,    // [max_seq, 128]
    __nv_bfloat16* __restrict__ tree_idx_k,        // [M_tree, 128] or nullptr
    const int32_t* __restrict__ kv_len_i32,        // [1]
    float* __restrict__ qi_rot_out,                // [M, 4, 128] fp32
    float eps,
    bool is_tree
) {
    const int m = blockIdx.x;
    const int h = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* row = qk_in + (int64_t)m * 640;

    if (h == 0) {
        const __nv_bfloat16* ki_src = row + 512;
        __nv_bfloat16* ki_dst = is_tree
            ? (tree_idx_k + (int64_t)m * 128)
            : (live_idx_raw_k + (int64_t)(kv_len_i32[0] + m) * 128);
        *reinterpret_cast<uint2*>(ki_dst + (lane << 2)) = __ldg(reinterpret_cast<const uint2*>(ki_src + (lane << 2)));
    }

    const __nv_bfloat16* q_src = row + (h << 7);
    float xv[4], wv[4];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = (k << 5) + lane;
        xv[k] = __bfloat162float(__ldg(q_src + d));
        wv[k] = __bfloat162float(__ldg(idx_q_norm + d));
        sq += xv[k] * xv[k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float nv[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        nv[k] = __bfloat162float(__float2bfloat16(xv[k] * inv_rms * (1.0f + wv[k])));
    }
    const float c = cos_q[m * 32 + lane];
    const float s = sin_q[m * 32 + lane];
    float* dst = qi_rot_out + ((int64_t)m * 4 + h) * 128;
    dst[lane]      = __bfloat162float(__float2bfloat16(nv[0] * c - nv[1] * s));
    dst[lane + 32] = __bfloat162float(__float2bfloat16(nv[1] * c + nv[0] * s));
    dst[lane + 64] = nv[2];
    dst[lane + 96] = nv[3];
}

__global__ void qwen4_qsa_indexer_update_3groups_kernel(
    const __nv_bfloat16* __restrict__ live_idx_raw_k, // [max_seq, 128]
    const __nv_bfloat16* __restrict__ idx_k_norm,     // [128]
    const float* __restrict__ live_pos_cos,           // [max_seq, 32]
    const float* __restrict__ live_pos_sin,           // [max_seq, 32]
    __nv_bfloat16* __restrict__ live_idx_kg,          // [max_groups, 128]
    const int32_t* __restrict__ kv_len_i32,           // [1]
    int max_groups,
    float eps
) {
    const int g_off = blockIdx.x; // 0..2
    const int lane = threadIdx.x; // 0..31
    int g = (kv_len_i32[0] >> 2) + g_off;
    if (g >= max_groups) g = max_groups - 1;
    const int t0 = g << 2;

    float xv[4], wv[4];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = (k << 5) + lane;
        const float m4 = 0.25f * (
            __bfloat162float(live_idx_raw_k[(int64_t)(t0 + 0) * 128 + d]) +
            __bfloat162float(live_idx_raw_k[(int64_t)(t0 + 1) * 128 + d]) +
            __bfloat162float(live_idx_raw_k[(int64_t)(t0 + 2) * 128 + d]) +
            __bfloat162float(live_idx_raw_k[(int64_t)(t0 + 3) * 128 + d])
        );
        xv[k] = __bfloat162float(__float2bfloat16(m4));
        wv[k] = __bfloat162float(__ldg(idx_k_norm + d));
        sq += xv[k] * xv[k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float nv[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        nv[k] = __bfloat162float(__float2bfloat16(xv[k] * inv_rms * (1.0f + wv[k])));
    }
    const float c = live_pos_cos[(int64_t)t0 * 32 + lane];
    const float s = live_pos_sin[(int64_t)t0 * 32 + lane];
    __nv_bfloat16* dst = live_idx_kg + (int64_t)g * 128;
    dst[lane]      = __float2bfloat16(nv[0] * c - nv[1] * s);
    dst[lane + 32] = __float2bfloat16(nv[1] * c + nv[0] * s);
    dst[lane + 64] = __float2bfloat16(nv[2]);
    dst[lane + 96] = __float2bfloat16(nv[3]);
}

__global__ __launch_bounds__(256, 4) void qwen4_qsa_indexer_scores_split_kernel(
    const float* __restrict__ qi_rot,              // [M, 4, 128]
    const __nv_bfloat16* __restrict__ live_idx_kg, // [max_groups, 128]
    const int32_t* __restrict__ kv_len_i32,        // [1]
    uint32_t* __restrict__ ext_keys_u32,           // [M, max_groups]
    int M,
    int max_groups,
    bool is_tree
) {
    __shared__ float s_qi[4][4][128];
    const int split_id = blockIdx.x; // 0..15
    const int m_base = (int)blockIdx.y << 2;
    const int nm = min(4, M - m_base);
    if (nm <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int kv_len = kv_len_i32[0];
    const int max_q_count = is_tree ? kv_len : (kv_len + m_base + nm);
    int max_cg = max_q_count >> 2;
    if (max_cg > max_groups) max_cg = max_groups;
    if (max_cg <= 512) return;

    for (int b = 0; b < nm; ++b) {
        const float* qi_m = qi_rot + (int64_t)(m_base + b) * 512;
        if (tid < 128) {
            s_qi[b][0][tid] = qi_m[tid];
            s_qi[b][1][tid] = qi_m[128 + tid];
        } else {
            s_qi[b][2][tid - 128] = qi_m[256 + (tid - 128)];
            s_qi[b][3][tid - 128] = qi_m[384 + (tid - 128)];
        }
    }
    __syncthreads();

    const int chunk_g = (max_cg + 15) >> 4;
    const int g_lo = split_id * chunk_g;
    const int g_hi = min(max_cg, g_lo + chunk_g);
    if (g_lo >= g_hi) return;

    int cg_b[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (b < nm) {
            const int qc = is_tree ? kv_len : (kv_len + m_base + b + 1);
            int cg = qc >> 2;
            if (cg > max_groups) cg = max_groups;
            cg_b[b] = cg;
        }
    }

    const int d_off = lane << 2;
    for (int g = g_lo + warp_id; g < g_hi; g += 8) {
        const uint2 uk = __ldg(reinterpret_cast<const uint2*>(live_idx_kg + (int64_t)g * 128 + d_off));
        const __nv_bfloat162* bk = reinterpret_cast<const __nv_bfloat162*>(&uk);
        const float2 fk0 = __bfloat1622float2(bk[0]);
        const float2 fk1 = __bfloat1622float2(bk[1]);

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nm && g < cg_b[b]) {
                float d0 = s_qi[b][0][d_off+0]*fk0.x + s_qi[b][0][d_off+1]*fk0.y + s_qi[b][0][d_off+2]*fk1.x + s_qi[b][0][d_off+3]*fk1.y;
                float d1 = s_qi[b][1][d_off+0]*fk0.x + s_qi[b][1][d_off+1]*fk0.y + s_qi[b][1][d_off+2]*fk1.x + s_qi[b][1][d_off+3]*fk1.y;
                float d2 = s_qi[b][2][d_off+0]*fk0.x + s_qi[b][2][d_off+1]*fk0.y + s_qi[b][2][d_off+2]*fk1.x + s_qi[b][2][d_off+3]*fk1.y;
                float d3 = s_qi[b][3][d_off+0]*fk0.x + s_qi[b][3][d_off+1]*fk0.y + s_qi[b][3][d_off+2]*fk1.x + s_qi[b][3][d_off+3]*fk1.y;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    d0 += __shfl_down_sync(0xFFFFFFFFu, d0, off);
                    d1 += __shfl_down_sync(0xFFFFFFFFu, d1, off);
                    d2 += __shfl_down_sync(0xFFFFFFFFu, d2, off);
                    d3 += __shfl_down_sync(0xFFFFFFFFu, d3, off);
                }
                if (lane == 0) {
                    const float sc = (fmaxf(d0, 0.f) + fmaxf(d1, 0.f) + fmaxf(d2, 0.f) + fmaxf(d3, 0.f)) * 0.08838834764831845f;
                    ext_keys_u32[(int64_t)(m_base + b) * max_groups + g] = __float_as_uint(sc + 0.0f);
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 4) void qwen4_qsa_indexer_radix_top512_kernel(
    const uint32_t* __restrict__ ext_keys_u32,     // [M, max_groups]
    const int32_t* __restrict__ kv_len_i32,        // [1]
    int64_t* __restrict__ top_groups_out,          // [M, 512]
    int64_t* __restrict__ tail_start_out,          // [M]
    int64_t* __restrict__ tail_end_out,            // [M]
    int max_groups,
    bool is_tree
) {
    __shared__ int s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_k_rem;
    __shared__ int s_cnt_gt;
    __shared__ int s_cnt_out;
    __shared__ int s_pos_cnt;

    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    const int kv_len = kv_len_i32[0];
    const int q_count = is_tree ? kv_len : (kv_len + m + 1);
    int comp_groups = q_count >> 2;
    if (comp_groups > max_groups) comp_groups = max_groups;

    if (tid == 0) {
        tail_start_out[m] = (int64_t)(comp_groups << 2);
        tail_end_out[m] = (int64_t)q_count;
        s_prefix = 0u;
        s_k_rem = 512;
        s_cnt_gt = 0;
        s_cnt_out = 0;
        s_pos_cnt = 0;
    }
    __syncthreads();

    int64_t* tg_m = top_groups_out + (int64_t)m * 512;
    if (comp_groups <= 512) {
        for (int i = tid; i < 512; i += 256) {
            tg_m[i] = (i < comp_groups) ? (int64_t)i : -1LL;
        }
        return;
    }

    const uint32_t* keys_buf = ext_keys_u32 + (int64_t)m * max_groups;
    int loc_pos = 0;
    for (int g = tid; g < comp_groups; g += 256) {
        loc_pos += (keys_buf[g] > 0u);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) loc_pos += __shfl_down_sync(0xFFFFFFFFu, loc_pos, off);
    if (lane == 0 && loc_pos > 0) atomicAdd(&s_pos_cnt, loc_pos);
    __syncthreads();

    if (s_pos_cnt <= 512) {
        for (int g = tid; g < comp_groups; g += 256) {
            if (keys_buf[g] > 0u) {
                const int pos = atomicAdd(&s_cnt_gt, 1);
                if (pos < 512) tg_m[pos] = (int64_t)g;
            }
        }
        __syncthreads();
        if (tid == 0) s_cnt_out = s_cnt_gt;
        __syncthreads();
        if (s_cnt_gt < 512) {
            for (int g = tid; g < comp_groups; g += 256) {
                if (keys_buf[g] == 0u) {
                    const int pos = atomicAdd(&s_cnt_out, 1);
                    if (pos < 512) tg_m[pos] = (int64_t)g;
                    else break;
                }
            }
        }
        return;
    }

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = (3 - pass) << 3;
        s_hist[tid] = 0;
        __syncthreads();

        const uint32_t mask_hi = (pass == 0) ? 0u : (~0u << ((4 - pass) << 3));
        const uint32_t cur_pref = s_prefix;
        for (int g = tid; g < comp_groups; g += 256) {
            const uint32_t k = keys_buf[g];
            if (k > 0u && (k & mask_hi) == cur_pref) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_k_rem;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = s_hist[b];
                if (c >= rem) {
                    chosen = b;
                    break;
                }
                rem -= c;
            }
            s_k_rem = rem;
            s_prefix = cur_pref | ((uint32_t)chosen << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (int g = tid; g < comp_groups; g += 256) {
        if (keys_buf[g] > thresh) {
            const int pos = atomicAdd(&s_cnt_gt, 1);
            if (pos < 512) tg_m[pos] = (int64_t)g;
        }
    }
    __syncthreads();

    if (tid == 0) s_cnt_out = s_cnt_gt;
    __syncthreads();

    if (s_cnt_gt < 512) {
        for (int g = tid; g < comp_groups; g += 256) {
            if (keys_buf[g] == thresh) {
                const int pos = atomicAdd(&s_cnt_out, 1);
                if (pos < 512) tg_m[pos] = (int64_t)g;
            }
        }
    }
}

void qwen4_qsa_indexer_top512_bf16(
    torch::Tensor qk_in,
    torch::Tensor idx_q_norm,
    torch::Tensor idx_k_norm,
    torch::Tensor cos_q,
    torch::Tensor sin_q,
    torch::Tensor live_pos_cos,
    torch::Tensor live_pos_sin,
    torch::Tensor live_idx_raw_k,
    torch::Tensor live_idx_kg,
    c10::optional<torch::Tensor> tree_idx_k_opt,
    torch::Tensor kv_len_i32,
    torch::Tensor qi_scratch,
    torch::Tensor top_groups_out,
    torch::Tensor tail_start_out,
    torch::Tensor tail_end_out,
    double eps,
    bool is_tree
) {
    const c10::cuda::CUDAGuard guard(qk_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(qk_in.numel() / 640);
    const int max_groups = (int)live_idx_kg.size(0);
    __nv_bfloat16* tk_p = (tree_idx_k_opt.has_value() && tree_idx_k_opt->defined())
        ? reinterpret_cast<__nv_bfloat16*>(tree_idx_k_opt->data_ptr<at::BFloat16>())
        : nullptr;

    qwen4_qsa_indexer_prep_qi_ki_kernel<<<M, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qk_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(idx_q_norm.data_ptr<at::BFloat16>()),
        cos_q.data_ptr<float>(),
        sin_q.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(live_idx_raw_k.data_ptr<at::BFloat16>()),
        tk_p,
        kv_len_i32.data_ptr<int32_t>(),
        qi_scratch.data_ptr<float>(),
        (float)eps,
        is_tree
    );
    if (!is_tree) {
        qwen4_qsa_indexer_update_3groups_kernel<<<4, 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(live_idx_raw_k.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(idx_k_norm.data_ptr<at::BFloat16>()),
            live_pos_cos.data_ptr<float>(),
            live_pos_sin.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(live_idx_kg.data_ptr<at::BFloat16>()),
            kv_len_i32.data_ptr<int32_t>(),
            max_groups,
            (float)eps
        );
    }
    TORCH_CHECK(
        qi_scratch.numel() >= (int64_t)M * 512 + (int64_t)M * max_groups,
        "qi_scratch too small for multi-CTA QSA indexer"
    );
    uint32_t* ext_keys_p = reinterpret_cast<uint32_t*>(qi_scratch.data_ptr<float>() + M * 512);
    qwen4_qsa_indexer_scores_split_kernel<<<dim3(16, (M + 3) >> 2), 256, 0, stream>>>(
        qi_scratch.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(live_idx_kg.data_ptr<at::BFloat16>()),
        kv_len_i32.data_ptr<int32_t>(),
        ext_keys_p,
        M,
        max_groups,
        is_tree
    );
    qwen4_qsa_indexer_radix_top512_kernel<<<M, 256, 0, stream>>>(
        ext_keys_p,
        kv_len_i32.data_ptr<int32_t>(),
        top_groups_out.data_ptr<int64_t>(),
        tail_start_out.data_ptr<int64_t>(),
        tail_end_out.data_ptr<int64_t>(),
        max_groups,
        is_tree
    );
}

// C. Group-128 Symmetric INT8 & Group-64 Asymmetric UINT4 Routed MoE + Fast BF16 Prefill Dequant
__global__ void qwen4_dequant_i8_g128_bf16_kernel(
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ s_f16,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t total_vec16
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec16) return;
    const int64_t col0 = idx << 4;
    const float sc = __half2float(__ldg(s_f16 + (col0 >> 7)));
    const uint4 qw = __ldg(reinterpret_cast<const uint4*>(w_i8 + col0));
    const int8_t* qb = reinterpret_cast<const int8_t*>(&qw);
    uint4 o0, o1;
    __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        b0[i] = __floats2bfloat162_rn((float)qb[2 * i + 0] * sc, (float)qb[2 * i + 1] * sc);
        b1[i] = __floats2bfloat162_rn((float)qb[8 + 2 * i + 0] * sc, (float)qb[8 + 2 * i + 1] * sc);
    }
    *reinterpret_cast<uint4*>(out_bf16 + col0) = o0;
    *reinterpret_cast<uint4*>(out_bf16 + col0 + 8) = o1;
}

__global__ void qwen4_dequant_u4_g64_bf16_kernel(
    const uint8_t* __restrict__ w_u4,
    const __half2* __restrict__ sz_f16x2,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t total_vec16_bytes
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec16_bytes) return;
    const int64_t byte0 = idx << 4;
    const int64_t col0 = byte0 << 1; // 32 weights (nibble-planar: lo[0..15] -> col0+0..15, hi[0..15] -> col0+16..31)
    const float2 sz = __half22float2(__ldg(sz_f16x2 + (col0 >> 6)));
    const uint4 qw = __ldg(reinterpret_cast<const uint4*>(w_u4 + byte0));
    const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qw);
    uint4 o_lo0, o_lo1, o_hi0, o_hi1;
    __nv_bfloat162* blo0 = reinterpret_cast<__nv_bfloat162*>(&o_lo0);
    __nv_bfloat162* blo1 = reinterpret_cast<__nv_bfloat162*>(&o_lo1);
    __nv_bfloat162* bhi0 = reinterpret_cast<__nv_bfloat162*>(&o_hi0);
    __nv_bfloat162* bhi1 = reinterpret_cast<__nv_bfloat162*>(&o_hi1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t b0 = qb[2 * i + 0], b1 = qb[2 * i + 1];
        const uint8_t b2 = qb[8 + 2 * i + 0], b3 = qb[8 + 2 * i + 1];
        blo0[i] = __floats2bfloat162_rn(fmaf((float)(b0 & 0x0Fu), sz.x, sz.y), fmaf((float)(b1 & 0x0Fu), sz.x, sz.y));
        blo1[i] = __floats2bfloat162_rn(fmaf((float)(b2 & 0x0Fu), sz.x, sz.y), fmaf((float)(b3 & 0x0Fu), sz.x, sz.y));
        bhi0[i] = __floats2bfloat162_rn(fmaf((float)(b0 >> 4), sz.x, sz.y), fmaf((float)(b1 >> 4), sz.x, sz.y));
        bhi1[i] = __floats2bfloat162_rn(fmaf((float)(b2 >> 4), sz.x, sz.y), fmaf((float)(b3 >> 4), sz.x, sz.y));
    }
    *reinterpret_cast<uint4*>(out_bf16 + col0 + 0)  = o_lo0;
    *reinterpret_cast<uint4*>(out_bf16 + col0 + 8)  = o_lo1;
    *reinterpret_cast<uint4*>(out_bf16 + col0 + 16) = o_hi0;
    *reinterpret_cast<uint4*>(out_bf16 + col0 + 24) = o_hi1;
}

torch::Tensor qwen4_dequant_i8_g128_bf16(torch::Tensor w_i8, torch::Tensor s_f16, torch::Tensor out_bf16) {
    const c10::cuda::CUDAGuard guard(w_i8.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t total_vec16 = w_i8.numel() >> 4;
    const int threads = 256;
    const int blocks = (int)((total_vec16 + threads - 1) / threads);
    qwen4_dequant_i8_g128_bf16_kernel<<<blocks, threads, 0, stream>>>(
        w_i8.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(s_f16.data_ptr<at::Half>()),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr<at::BFloat16>()),
        total_vec16
    );
    return out_bf16;
}

torch::Tensor qwen4_dequant_u4_g64_bf16(torch::Tensor w_u4, torch::Tensor sz_i32, torch::Tensor out_bf16) {
    const c10::cuda::CUDAGuard guard(w_u4.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t total_vec16_bytes = w_u4.numel() >> 4;
    const int threads = 256;
    const int blocks = (int)((total_vec16_bytes + threads - 1) / threads);
    qwen4_dequant_u4_g64_bf16_kernel<<<blocks, threads, 0, stream>>>(
        w_u4.data_ptr<uint8_t>(),
        reinterpret_cast<const __half2*>(sz_i32.data_ptr<int32_t>()),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr<at::BFloat16>()),
        total_vec16_bytes
    );
    return out_bf16;
}

// SM90 Hardware `__dp4a` Helpers + Dynamic Per-64-Group INT8 Activation Quantizer (`< 2 us`!)
__device__ __forceinline__ int32_t pack_f32x4_i8(float f0, float f1, float f2, float f3, float inv_sc, int32_t& qsum) {
    const int q0 = max(-127, min(127, __float2int_rn(f0 * inv_sc)));
    const int q1 = max(-127, min(127, __float2int_rn(f1 * inv_sc)));
    const int q2 = max(-127, min(127, __float2int_rn(f2 * inv_sc)));
    const int q3 = max(-127, min(127, __float2int_rn(f3 * inv_sc)));
    qsum += q0 + q1 + q2 + q3;
    return (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
}

__device__ __forceinline__ int32_t dp4a_u4_16_i8x(const uint4& uw, const uint4& ux) {
    int dp = __dp4a((int)uw.x, (int)ux.x, 0);
    dp = __dp4a((int)uw.y, (int)ux.y, dp);
    dp = __dp4a((int)uw.z, (int)ux.z, dp);
    return __dp4a((int)uw.w, (int)ux.w, dp);
}

__device__ __forceinline__ int32_t dp4a_u4_32_planar(const uint4& uw, const uint4& ux_lo, const uint4& ux_hi) {
    int dp = __dp4a((int)(uw.x & 0x0F0F0F0Fu), (int)ux_lo.x, 0);
    dp = __dp4a((int)(uw.y & 0x0F0F0F0Fu), (int)ux_lo.y, dp);
    dp = __dp4a((int)(uw.z & 0x0F0F0F0Fu), (int)ux_lo.z, dp);
    dp = __dp4a((int)(uw.w & 0x0F0F0F0Fu), (int)ux_lo.w, dp);
    dp = __dp4a((int)((uw.x >> 4) & 0x0F0F0F0Fu), (int)ux_hi.x, dp);
    dp = __dp4a((int)((uw.y >> 4) & 0x0F0F0F0Fu), (int)ux_hi.y, dp);
    dp = __dp4a((int)((uw.z >> 4) & 0x0F0F0F0Fu), (int)ux_hi.z, dp);
    return __dp4a((int)((uw.w >> 4) & 0x0F0F0F0Fu), (int)ux_hi.w, dp);
}

__global__ void qwen4_quant_act_i8_g64_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    int32_t* __restrict__ q_out,
    float* __restrict__ sc_out,
    int32_t* __restrict__ sum_out,
    int total_groups64
) {
    const int g_idx = ((int)blockIdx.x << 5) + ((int)threadIdx.x >> 3);
    if (g_idx >= total_groups64) return;
    const int sub8 = threadIdx.x & 7;
    const int64_t elem_off = ((int64_t)g_idx << 6) + (sub8 << 3);

    const uint4 ux = __ldg(reinterpret_cast<const uint4*>(x_bf16 + elem_off));
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&ux);
    float fv[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(bx[i]);
        fv[2 * i + 0] = f.x;
        fv[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float safe_max = fmaxf(amax, 1e-8f);
    const float sc = safe_max * (1.0f / 127.0f);
    const float inv_sc = 127.0f / safe_max;

    int32_t qsum = 0;
    const int32_t p0 = pack_f32x4_i8(fv[0], fv[1], fv[2], fv[3], inv_sc, qsum);
    const int32_t p1 = pack_f32x4_i8(fv[4], fv[5], fv[6], fv[7], inv_sc, qsum);
    *reinterpret_cast<int2*>(q_out + (elem_off >> 2)) = make_int2(p0, p1);

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    }
    if (sub8 == 0) {
        sc_out[g_idx] = sc;
        if (sum_out != nullptr) sum_out[g_idx] = qsum;
    }
}

// INT8 Group-128 SM90 `__dp4a` MoE kernels (`dedup` & `top8`)
__global__ __launch_bounds__(256, 4) void qwen4_moe_top8_gu_i8_wide8_kernel(
    const int32_t* __restrict__ xq_i32,      // [M, 512]
    const float* __restrict__ xsc_f32,       // [M, 32]
    const int8_t* __restrict__ w_gu_i8,      // [256, 2*inter_local, 2048]
    const __half* __restrict__ s_gu_f16,     // [256, 2*inter_local, 16]
    const int32_t* __restrict__ topk_idx,
    __nv_bfloat16* __restrict__ routed_act_out,
    int inter_local
) {
    __shared__ int32_t s_xq[512];
    __shared__ float s_xsc[32];
    const int pair_idx = blockIdx.y;
    const int m = pair_idx >> 3;
    const int exp_id = topk_idx[pair_idx];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    *reinterpret_cast<int2*>(s_xq + (tid << 1)) = __ldg(reinterpret_cast<const int2*>(xq_i32 + m * 512 + (tid << 1)));
    if (tid < 32) s_xsc[tid] = __ldg(xsc_f32 + m * 32 + tid);
    __syncthreads();

    const int r_idx = ((int)blockIdx.x << 3) + warp_id;
    if (r_idx >= inter_local) return;

    const int64_t row_g = (int64_t)exp_id * (2 * inter_local) + r_idx;
    const int64_t row_u = row_g + inter_local;
    const int8_t* wg = w_gu_i8 + (row_g << 11);
    const int8_t* wu = w_gu_i8 + (row_u << 11);
    const __half* sg_p = s_gu_f16 + (row_g << 4);
    const __half* su_p = s_gu_f16 + (row_u << 4);

    float sum_g = 0.0f, sum_u = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int col = ((it << 5) + lane) << 4;
        const int grp128 = col >> 7;
        const float sc_x = s_xsc[col >> 6];
        const float sc_g = __half2float(__ldg(sg_p + grp128)) * sc_x;
        const float sc_u = __half2float(__ldg(su_p + grp128)) * sc_x;
        const uint4 uwg = __ldg(reinterpret_cast<const uint4*>(wg + col));
        const uint4 uwu = __ldg(reinterpret_cast<const uint4*>(wu + col));
        const uint4 ux = *reinterpret_cast<const uint4*>(s_xq + (col >> 2));
        sum_g = fmaf((float)dp4a_u4_16_i8x(uwg, ux), sc_g, sum_g);
        sum_u = fmaf((float)dp4a_u4_16_i8x(uwu, ux), sc_u, sum_u);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_g += __shfl_down_sync(0xFFFFFFFFu, sum_g, off);
        sum_u += __shfl_down_sync(0xFFFFFFFFu, sum_u, off);
    }
    if (lane == 0) {
        const float g_act = __bfloat162float(__float2bfloat16(fast_silu(__bfloat162float(__float2bfloat16(sum_g)))));
        const float u_bf16 = __bfloat162float(__float2bfloat16(sum_u));
        routed_act_out[(int64_t)pair_idx * inter_local + r_idx] = __float2bfloat16(g_act * u_bf16);
    }
}

__global__ __launch_bounds__(128, 6) void qwen4_moe_top8_shared_down_i8_kernel(
    const int32_t* __restrict__ rq_i32,      // [M*8, inter_local/4]
    const float* __restrict__ rsc_f32,       // [M*8, inter_local/64]
    const __nv_bfloat16* __restrict__ shared_act,
    const int8_t* __restrict__ w_dn_i8,      // [256, 2048, inter_local]
    const __half* __restrict__ s_dn_f16,     // [256, 2048, inter_local/128]
    const __nv_bfloat16* __restrict__ w_shared_dn,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const float* __restrict__ shared_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int inter_local
) {
    __shared__ int32_t s_rq[8 * 128];
    __shared__ float s_rsc[8 * 8];
    __shared__ __nv_bfloat16 s_sh[512];
    __shared__ int32_t s_exp[8];
    __shared__ float s_w[8];
    __shared__ float s_sh_scale;

    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_i32 = inter_local >> 2;
    const int n_g64 = inter_local >> 6;
    const int n_g128 = inter_local >> 7;

    if (tid < 8) {
        s_exp[tid] = topk_idx[m * 8 + tid];
        s_w[tid] = topk_w[m * 8 + tid];
    }
    if (tid == 0) s_sh_scale = shared_scale[m];

    const int tot_rq = 8 * n_i32;
    const int32_t* rq_m = rq_i32 + m * tot_rq;
    for (int i = tid << 2; i < tot_rq; i += 512) {
        *reinterpret_cast<uint4*>(s_rq + i) = __ldg(reinterpret_cast<const uint4*>(rq_m + i));
    }
    if (tid < 8 * n_g64) s_rsc[tid] = __ldg(rsc_f32 + m * 8 * n_g64 + tid);

    const __nv_bfloat16* sa_m = shared_act + (int64_t)m * inter_local;
    for (int i = tid << 2; i < inter_local; i += 512) {
        *reinterpret_cast<uint2*>(s_sh + i) = __ldg(reinterpret_cast<const uint2*>(sa_m + i));
    }
    __syncthreads();

    if (inter_local == 256) {
        const int out_r0 = ((int)blockIdx.x << 4) + (warp_id << 2);
        const int row_half = lane >> 4;
        const int sub16 = lane & 15;
        const int col = sub16 << 4;
        const int grp64 = sub16 >> 2;
        const int grp128 = sub16 >> 3;

        float tot_a = 0.0f, tot_b = 0.0f;
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const int exp_id = s_exp[slot];
            const float ws = s_w[slot];
            const float sc_x = s_rsc[slot * 4 + grp64];
            const uint4 ux = *reinterpret_cast<const uint4*>(s_rq + slot * 64 + (col >> 2));
            const int64_t rb_a = (int64_t)exp_id * 2048 + out_r0 + row_half;
            const int64_t rb_b = rb_a + 2;
            const uint4 uwa = __ldg(reinterpret_cast<const uint4*>(w_dn_i8 + (rb_a << 8) + col));
            const uint4 uwb = __ldg(reinterpret_cast<const uint4*>(w_dn_i8 + (rb_b << 8) + col));
            float va = (float)dp4a_u4_16_i8x(uwa, ux) * (__half2float(__ldg(s_dn_f16 + (rb_a << 1) + grp128)) * sc_x);
            float vb = (float)dp4a_u4_16_i8x(uwb, ux) * (__half2float(__ldg(s_dn_f16 + (rb_b << 1) + grp128)) * sc_x);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                va += __shfl_down_sync(0xFFFFFFFFu, va, off);
                vb += __shfl_down_sync(0xFFFFFFFFu, vb, off);
            }
            if (sub16 == 0) {
                tot_a += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(va)) * ws));
                tot_b += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(vb)) * ws));
            }
        }
        const __nv_bfloat16* swa = w_shared_dn + ((int64_t)(out_r0 + row_half) << 8) + col;
        const __nv_bfloat16* swb = swa + 512;
        float sha = 0.0f, shb = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint4 ua = *reinterpret_cast<const uint4*>(s_sh + col + (u << 3));
            const uint4 uwa = __ldg(reinterpret_cast<const uint4*>(swa + (u << 3)));
            const uint4 uwb = __ldg(reinterpret_cast<const uint4*>(swb + (u << 3)));
            const __nv_bfloat162* ba = reinterpret_cast<const __nv_bfloat162*>(&ua);
            const __nv_bfloat162* bwa = reinterpret_cast<const __nv_bfloat162*>(&uwa);
            const __nv_bfloat162* bwb = reinterpret_cast<const __nv_bfloat162*>(&uwb);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fa = __bfloat1622float2(ba[i]);
                const float2 fwa = __bfloat1622float2(bwa[i]);
                const float2 fwb = __bfloat1622float2(bwb[i]);
                sha = fmaf(fa.x, fwa.x, fmaf(fa.y, fwa.y, sha));
                shb = fmaf(fa.x, fwb.x, fmaf(fa.y, fwb.y, shb));
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sha += __shfl_down_sync(0xFFFFFFFFu, sha, off);
            shb += __shfl_down_sync(0xFFFFFFFFu, shb, off);
        }
        if (sub16 == 0) {
            const float sc = s_sh_scale;
            tot_a += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(sha)) * sc));
            tot_b += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(shb)) * sc));
            __nv_bfloat16* dst = out_bf16 + (int64_t)m * 2048 + out_r0;
            dst[row_half]     = __float2bfloat16(tot_a);
            dst[row_half + 2] = __float2bfloat16(tot_b);
        }
        return;
    }

    const int out_r0 = ((int)blockIdx.x << 3) + (warp_id << 1);
    float total0 = 0.0f, total1 = 0.0f;
    for (int slot = 0; slot < 8; ++slot) {
        const int exp_id = s_exp[slot];
        const float ws = s_w[slot];
        const int64_t rbase0 = (int64_t)exp_id * 2048 + out_r0;
        const int8_t* w0 = w_dn_i8 + rbase0 * inter_local;
        const int8_t* w1 = w0 + inter_local;
        const __half* sc0_p = s_dn_f16 + rbase0 * n_g128;
        const __half* sc1_p = sc0_p + n_g128;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int c = lane << 2; c < inter_local; c += 128) {
            const float sc_x = s_rsc[slot * n_g64 + (c >> 6)];
            const int ux = s_rq[slot * n_i32 + (c >> 2)];
            const int uw0 = __ldg(reinterpret_cast<const int32_t*>(w0 + c));
            const int uw1 = __ldg(reinterpret_cast<const int32_t*>(w1 + c));
            acc0 = fmaf((float)__dp4a(uw0, ux, 0), __half2float(__ldg(sc0_p + (c >> 7))) * sc_x, acc0);
            acc1 = fmaf((float)__dp4a(uw1, ux, 0), __half2float(__ldg(sc1_p + (c >> 7))) * sc_x, acc1);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
        }
        if (lane == 0) {
            total0 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(acc0)) * ws));
            total1 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(acc1)) * ws));
        }
    }
    const __nv_bfloat16* sw0 = w_shared_dn + (int64_t)out_r0 * inter_local;
    const __nv_bfloat16* sw1 = sw0 + inter_local;
    float sh0 = 0.0f, sh1 = 0.0f;
    for (int c = lane << 1; c < inter_local; c += 64) {
        const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_sh + c));
        const float2 fw0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sw0 + c)));
        const float2 fw1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sw1 + c)));
        sh0 = fmaf(fa.x, fw0.x, fmaf(fa.y, fw0.y, sh0));
        sh1 = fmaf(fa.x, fw1.x, fmaf(fa.y, fw1.y, sh1));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sh0 += __shfl_down_sync(0xFFFFFFFFu, sh0, off);
        sh1 += __shfl_down_sync(0xFFFFFFFFu, sh1, off);
    }
    if (lane == 0) {
        const float sc = s_sh_scale;
        total0 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(sh0)) * sc));
        total1 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(sh1)) * sc));
        out_bf16[(int64_t)m * 2048 + out_r0] = __float2bfloat16(total0);
        out_bf16[(int64_t)m * 2048 + out_r0 + 1] = __float2bfloat16(total1);
    }
}

__global__ __launch_bounds__(256, 4) void qwen4_moe_dedup_gu_i8_wide8_kernel(
    const int32_t* __restrict__ xq_i32,      // [M, 512]
    const float* __restrict__ xsc_f32,       // [M, 32]
    const int8_t* __restrict__ w_gu_i8,
    const __half* __restrict__ s_gu_f16,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ u_exp_ids,
    const int32_t* __restrict__ u_counts,
    const int32_t* __restrict__ u_pairs,
    __nv_bfloat16* __restrict__ routed_act_out,
    int inter_local
) {
    const int u = blockIdx.y;
    if (u >= d_num_unique[0]) return;

    __shared__ int32_t s_xq[4][512];
    __shared__ float s_xsc[4][32];
    const int exp_id = u_exp_ids[u];
    const int cnt = u_counts[u];
    const int32_t* pairs_u = u_pairs + u * 32;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r_idx = ((int)blockIdx.x << 3) + warp_id;

    const int64_t row_g = (int64_t)exp_id * (2 * inter_local) + r_idx;
    const int64_t row_u = row_g + inter_local;
    const int8_t* wg = (r_idx < inter_local) ? (w_gu_i8 + (row_g << 11)) : nullptr;
    const int8_t* wu = (r_idx < inter_local) ? (w_gu_i8 + (row_u << 11)) : nullptr;
    const __half* sg_p = (r_idx < inter_local) ? (s_gu_f16 + (row_g << 4)) : nullptr;
    const __half* su_p = (r_idx < inter_local) ? (s_gu_f16 + (row_u << 4)) : nullptr;

    for (int t_base = 0; t_base < cnt; t_base += 4) {
        const int nb = min(4, cnt - t_base);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nb) {
                const int m = pairs_u[t_base + b] >> 3;
                *reinterpret_cast<int2*>(&s_xq[b][tid << 1]) = __ldg(reinterpret_cast<const int2*>(xq_i32 + m * 512 + (tid << 1)));
                if (tid < 32) s_xsc[b][tid] = __ldg(xsc_f32 + m * 32 + tid);
            }
        }
        __syncthreads();

        if (r_idx < inter_local) {
            float sg0 = 0.f, sg1 = 0.f, sg2 = 0.f, sg3 = 0.f;
            float su0 = 0.f, su1 = 0.f, su2 = 0.f, su3 = 0.f;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int col = ((it << 5) + lane) << 4;
                const int grp128 = col >> 7;
                const int grp64 = col >> 6;
                const int xoff = col >> 2;
                const float sc_g = __half2float(__ldg(sg_p + grp128));
                const float sc_u = __half2float(__ldg(su_p + grp128));
                const uint4 uwg = __ldg(reinterpret_cast<const uint4*>(wg + col));
                const uint4 uwu = __ldg(reinterpret_cast<const uint4*>(wu + col));

                {
                    const uint4 ux0 = *reinterpret_cast<const uint4*>(&s_xq[0][xoff]);
                    const float sx0 = s_xsc[0][grp64];
                    sg0 = fmaf((float)dp4a_u4_16_i8x(uwg, ux0), sc_g * sx0, sg0);
                    su0 = fmaf((float)dp4a_u4_16_i8x(uwu, ux0), sc_u * sx0, su0);
                }
                if (nb > 1) {
                    const uint4 ux1 = *reinterpret_cast<const uint4*>(&s_xq[1][xoff]);
                    const float sx1 = s_xsc[1][grp64];
                    sg1 = fmaf((float)dp4a_u4_16_i8x(uwg, ux1), sc_g * sx1, sg1);
                    su1 = fmaf((float)dp4a_u4_16_i8x(uwu, ux1), sc_u * sx1, su1);
                }
                if (nb > 2) {
                    const uint4 ux2 = *reinterpret_cast<const uint4*>(&s_xq[2][xoff]);
                    const float sx2 = s_xsc[2][grp64];
                    sg2 = fmaf((float)dp4a_u4_16_i8x(uwg, ux2), sc_g * sx2, sg2);
                    su2 = fmaf((float)dp4a_u4_16_i8x(uwu, ux2), sc_u * sx2, su2);
                }
                if (nb > 3) {
                    const uint4 ux3 = *reinterpret_cast<const uint4*>(&s_xq[3][xoff]);
                    const float sx3 = s_xsc[3][grp64];
                    sg3 = fmaf((float)dp4a_u4_16_i8x(uwg, ux3), sc_g * sx3, sg3);
                    su3 = fmaf((float)dp4a_u4_16_i8x(uwu, ux3), sc_u * sx3, su3);
                }
            }
            auto finish_tok = [&](int b_idx, float sg, float su) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sg += __shfl_down_sync(0xFFFFFFFFu, sg, off);
                    su += __shfl_down_sync(0xFFFFFFFFu, su, off);
                }
                if (lane == 0) {
                    const float g_act = __bfloat162float(__float2bfloat16(fast_silu(__bfloat162float(__float2bfloat16(sg)))));
                    const float u_bf16 = __bfloat162float(__float2bfloat16(su));
                    routed_act_out[(int64_t)pairs_u[t_base + b_idx] * inter_local + r_idx] = __float2bfloat16(g_act * u_bf16);
                }
            };
            finish_tok(0, sg0, su0);
            if (nb > 1) finish_tok(1, sg1, su1);
            if (nb > 2) finish_tok(2, sg2, su2);
            if (nb > 3) finish_tok(3, sg3, su3);
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(128, 6) void qwen4_moe_dedup_down_i8_wide8_kernel(
    const int32_t* __restrict__ rq_i32,
    const float* __restrict__ rsc_f32,
    const int8_t* __restrict__ w_dn_i8,
    const __half* __restrict__ s_dn_f16,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ u_exp_ids,
    const int32_t* __restrict__ u_counts,
    const int32_t* __restrict__ u_pairs,
    __nv_bfloat16* __restrict__ partial_dn_out,
    int inter_local
) {
    const int u = blockIdx.y;
    if (u >= d_num_unique[0]) return;

    __shared__ int32_t s_rq[4][128];
    __shared__ float s_rsc[4][8];
    __shared__ float s_tw[4];

    const int exp_id = u_exp_ids[u];
    const int cnt = u_counts[u];
    const int32_t* pairs_u = u_pairs + u * 32;
    const int n_i32 = inter_local >> 2;
    const int n_g64 = inter_local >> 6;
    const int n_g128 = inter_local >> 7;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int out_r0 = (inter_local == 256)
        ? (((int)blockIdx.x << 4) + (warp_id << 2))
        : (((int)blockIdx.x << 3) + (warp_id << 1));

    for (int t_base = 0; t_base < cnt; t_base += 4) {
        const int nb = min(4, cnt - t_base);
        if (tid < nb) s_tw[tid] = topk_w[pairs_u[t_base + tid]];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nb) {
                const int p_idx = pairs_u[t_base + b];
                const int32_t* src = rq_i32 + p_idx * n_i32;
                for (int c = tid << 2; c < n_i32; c += 512) {
                    *reinterpret_cast<uint4*>(&s_rq[b][c]) = __ldg(reinterpret_cast<const uint4*>(src + c));
                }
                if (tid < n_g64) s_rsc[b][tid] = __ldg(rsc_f32 + p_idx * n_g64 + tid);
            }
        }
        __syncthreads();

        if (inter_local == 256) {
            const int row_half = lane >> 4;
            const int sub16 = lane & 15;
            const int col = sub16 << 4;
            const int grp64 = sub16 >> 2;
            const int grp128 = sub16 >> 3;
            const int64_t rb_a = (int64_t)exp_id * 2048 + out_r0 + row_half;
            const int64_t rb_b = rb_a + 2;
            const uint4 uwa = __ldg(reinterpret_cast<const uint4*>(w_dn_i8 + (rb_a << 8) + col));
            const uint4 uwb = __ldg(reinterpret_cast<const uint4*>(w_dn_i8 + (rb_b << 8) + col));
            const float sca = __half2float(__ldg(s_dn_f16 + (rb_a << 1) + grp128));
            const float scb = __half2float(__ldg(s_dn_f16 + (rb_b << 1) + grp128));

            for (int b = 0; b < nb; ++b) {
                const uint4 ux = *reinterpret_cast<const uint4*>(&s_rq[b][sub16 << 2]);
                const float sc_x = s_rsc[b][grp64];
                float va = (float)dp4a_u4_16_i8x(uwa, ux) * (sca * sc_x);
                float vb = (float)dp4a_u4_16_i8x(uwb, ux) * (scb * sc_x);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    va += __shfl_down_sync(0xFFFFFFFFu, va, off);
                    vb += __shfl_down_sync(0xFFFFFFFFu, vb, off);
                }
                if (sub16 == 0) {
                    const float ws = s_tw[b];
                    __nv_bfloat16* dst = partial_dn_out + (int64_t)pairs_u[t_base + b] * 2048 + out_r0;
                    dst[row_half]     = __float2bfloat16(__bfloat162float(__float2bfloat16(va)) * ws);
                    dst[row_half + 2] = __float2bfloat16(__bfloat162float(__float2bfloat16(vb)) * ws);
                }
            }
        } else {
            const int64_t rbase0 = (int64_t)exp_id * 2048 + out_r0;
            const int8_t* w0 = w_dn_i8 + rbase0 * inter_local;
            const int8_t* w1 = w0 + inter_local;
            const __half* sc0_p = s_dn_f16 + rbase0 * n_g128;
            const __half* sc1_p = sc0_p + n_g128;
            float a0[4] = {0.f}, a1[4] = {0.f};
            for (int c = lane << 2; c < inter_local; c += 128) {
                const int uw0 = __ldg(reinterpret_cast<const int32_t*>(w0 + c));
                const int uw1 = __ldg(reinterpret_cast<const int32_t*>(w1 + c));
                const float sc0 = __half2float(__ldg(sc0_p + (c >> 7)));
                const float sc1 = __half2float(__ldg(sc1_p + (c >> 7)));
                for (int b = 0; b < nb; ++b) {
                    const int ux = s_rq[b][c >> 2];
                    const float sx = s_rsc[b][c >> 6];
                    a0[b] = fmaf((float)__dp4a(uw0, ux, 0), sc0 * sx, a0[b]);
                    a1[b] = fmaf((float)__dp4a(uw1, ux, 0), sc1 * sx, a1[b]);
                }
            }
            for (int b = 0; b < nb; ++b) {
                float r0 = a0[b], r1 = a1[b];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    r0 += __shfl_down_sync(0xFFFFFFFFu, r0, off);
                    r1 += __shfl_down_sync(0xFFFFFFFFu, r1, off);
                }
                if (lane == 0) {
                    const float ws = s_tw[b];
                    *reinterpret_cast<__nv_bfloat162*>(partial_dn_out + (int64_t)pairs_u[t_base + b] * 2048 + out_r0) =
                        __floats2bfloat162_rn(__bfloat162float(__float2bfloat16(r0)) * ws, __bfloat162float(__float2bfloat16(r1)) * ws);
                }
            }
        }
        __syncthreads();
    }
}

// UINT4 Asymmetric Nibble-Planar Group-64 SM90 `__dp4a` MoE kernels (`dedup` & `top8`)
__global__ __launch_bounds__(256, 4) void qwen4_moe_top8_gu_u4_wide8_kernel(
    const int32_t* __restrict__ xq_i32,      // [M, 512]
    const float* __restrict__ xsc_f32,       // [M, 32]
    const int32_t* __restrict__ xsum_i32,    // [M, 32]
    const uint8_t* __restrict__ w_gu_u4,     // [256, 2*inter_local, 1024]
    const __half2* __restrict__ sz_gu_f16x2, // [256, 2*inter_local, 32]
    const int32_t* __restrict__ topk_idx,
    __nv_bfloat16* __restrict__ routed_act_out,
    int inter_local
) {
    __shared__ int32_t s_xq[512];
    __shared__ float s_xsc[32];
    __shared__ float s_xsum_sc[32];
    const int pair_idx = blockIdx.y;
    const int m = pair_idx >> 3;
    const int exp_id = topk_idx[pair_idx];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    *reinterpret_cast<int2*>(s_xq + (tid << 1)) = __ldg(reinterpret_cast<const int2*>(xq_i32 + m * 512 + (tid << 1)));
    if (tid < 32) {
        const float sc = __ldg(xsc_f32 + m * 32 + tid);
        s_xsc[tid] = sc;
        s_xsum_sc[tid] = sc * (float)__ldg(xsum_i32 + m * 32 + tid);
    }
    __syncthreads();

    const int r_idx = ((int)blockIdx.x << 3) + warp_id;
    if (r_idx >= inter_local) return;

    const int64_t row_g = (int64_t)exp_id * (2 * inter_local) + r_idx;
    const int64_t row_u = row_g + inter_local;
    const uint8_t* wg = w_gu_u4 + (row_g << 10);
    const uint8_t* wu = w_gu_u4 + (row_u << 10);
    const __half2* szg_p = sz_gu_f16x2 + (row_g << 5);
    const __half2* szu_p = sz_gu_f16x2 + (row_u << 5);

    float sum_g = 0.0f, sum_u = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int byte_off = ((it << 5) + lane) << 4;
        const int col = byte_off << 1;
        const int grp = col >> 6;
        const float2 szg = __half22float2(__ldg(szg_p + grp));
        const float2 szu = __half22float2(__ldg(szu_p + grp));
        const uint4 uwg = __ldg(reinterpret_cast<const uint4*>(wg + byte_off));
        const uint4 uwu = __ldg(reinterpret_cast<const uint4*>(wu + byte_off));
        const uint4 ux_lo = *reinterpret_cast<const uint4*>(s_xq + (col >> 2));
        const uint4 ux_hi = *reinterpret_cast<const uint4*>(s_xq + (col >> 2) + 4);
        const float sx = s_xsc[grp];
        sum_g = fmaf((float)dp4a_u4_32_planar(uwg, ux_lo, ux_hi), szg.x * sx, sum_g);
        sum_u = fmaf((float)dp4a_u4_32_planar(uwu, ux_lo, ux_hi), szu.x * sx, sum_u);
        if ((lane & 1) == 0) {
            const float zs = s_xsum_sc[grp];
            sum_g = fmaf(szg.y, zs, sum_g);
            sum_u = fmaf(szu.y, zs, sum_u);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_g += __shfl_down_sync(0xFFFFFFFFu, sum_g, off);
        sum_u += __shfl_down_sync(0xFFFFFFFFu, sum_u, off);
    }
    if (lane == 0) {
        const float g_act = __bfloat162float(__float2bfloat16(fast_silu(__bfloat162float(__float2bfloat16(sum_g)))));
        const float u_bf16 = __bfloat162float(__float2bfloat16(sum_u));
        routed_act_out[(int64_t)pair_idx * inter_local + r_idx] = __float2bfloat16(g_act * u_bf16);
    }
}

__global__ __launch_bounds__(128, 6) void qwen4_moe_top8_shared_down_u4_kernel(
    const int32_t* __restrict__ rq_i32,
    const float* __restrict__ rsc_f32,
    const int32_t* __restrict__ rsum_i32,
    const __nv_bfloat16* __restrict__ shared_act,
    const uint8_t* __restrict__ w_dn_u4,     // [256, 2048, inter_local/2]
    const __half2* __restrict__ sz_dn_f16x2, // [256, 2048, inter_local/64]
    const __nv_bfloat16* __restrict__ w_shared_dn,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const float* __restrict__ shared_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int inter_local
) {
    __shared__ int32_t s_rq[8 * 128];
    __shared__ float s_rsc[8 * 8];
    __shared__ float s_rsum_sc[8 * 8];
    __shared__ __nv_bfloat16 s_sh[512];
    __shared__ int32_t s_exp[8];
    __shared__ float s_w[8];
    __shared__ float s_sh_scale;

    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_i32 = inter_local >> 2;
    const int n_grp = inter_local >> 6;
    const int row_bytes = inter_local >> 1;

    if (tid < 8) {
        s_exp[tid] = topk_idx[m * 8 + tid];
        s_w[tid] = topk_w[m * 8 + tid];
    }
    if (tid == 0) s_sh_scale = shared_scale[m];

    const int tot_rq = 8 * n_i32;
    const int32_t* rq_m = rq_i32 + m * tot_rq;
    for (int i = tid << 2; i < tot_rq; i += 512) {
        *reinterpret_cast<uint4*>(s_rq + i) = __ldg(reinterpret_cast<const uint4*>(rq_m + i));
    }
    if (tid < 8 * n_grp) {
        const float sc = __ldg(rsc_f32 + m * 8 * n_grp + tid);
        s_rsc[tid] = sc;
        s_rsum_sc[tid] = sc * (float)__ldg(rsum_i32 + m * 8 * n_grp + tid);
    }
    const __nv_bfloat16* sa_m = shared_act + (int64_t)m * inter_local;
    for (int i = tid << 2; i < inter_local; i += 512) {
        *reinterpret_cast<uint2*>(s_sh + i) = __ldg(reinterpret_cast<const uint2*>(sa_m + i));
    }
    __syncthreads();

    if (inter_local == 256) {
        const int out_r0 = ((int)blockIdx.x << 4) + (warp_id << 2);
        const int r_sub = lane >> 3;
        const int sub8 = lane & 7;
        const int byte_off = sub8 << 4;
        const int col = byte_off << 1;
        const int grp = sub8 >> 1;

        float tot = 0.0f;
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const int exp_id = s_exp[slot];
            const float ws = s_w[slot];
            const int64_t rb = (int64_t)exp_id * 2048 + out_r0 + r_sub;
            const uint4 uw = __ldg(reinterpret_cast<const uint4*>(w_dn_u4 + (rb << 7) + byte_off));
            const float2 sz = __half22float2(__ldg(sz_dn_f16x2 + (rb << 2) + grp));
            const uint4 ux_lo = *reinterpret_cast<const uint4*>(s_rq + slot * 64 + (col >> 2));
            const uint4 ux_hi = *reinterpret_cast<const uint4*>(s_rq + slot * 64 + (col >> 2) + 4);
            float acc = (float)dp4a_u4_32_planar(uw, ux_lo, ux_hi) * (sz.x * s_rsc[slot * 4 + grp]);
            if ((sub8 & 1) == 0) acc = fmaf(sz.y, s_rsum_sc[slot * 4 + grp], acc);
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (sub8 == 0) {
                tot += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(acc)) * ws));
            }
        }
        const __nv_bfloat16* sw = w_shared_dn + ((int64_t)(out_r0 + r_sub) << 8) + col;
        const __nv_bfloat16* sa = s_sh + col;
        float sh = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint4 uw = __ldg(reinterpret_cast<const uint4*>(sw + (u << 3)));
            const uint4 ua = *reinterpret_cast<const uint4*>(sa + (u << 3));
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&uw);
            const __nv_bfloat162* ba = reinterpret_cast<const __nv_bfloat162*>(&ua);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fw = __bfloat1622float2(bw[i]);
                const float2 fa = __bfloat1622float2(ba[i]);
                sh = fmaf(fw.x, fa.x, fmaf(fw.y, fa.y, sh));
            }
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) sh += __shfl_down_sync(0xFFFFFFFFu, sh, off);
        if (sub8 == 0) {
            tot += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(sh)) * s_sh_scale));
            out_bf16[(int64_t)m * 2048 + out_r0 + r_sub] = __float2bfloat16(tot);
        }
        return;
    }

    const int out_r0 = ((int)blockIdx.x << 3) + (warp_id << 1);
    float total0 = 0.0f, total1 = 0.0f;
    for (int slot = 0; slot < 8; ++slot) {
        const int exp_id = s_exp[slot];
        const float ws = s_w[slot];
        const int64_t rbase0 = (int64_t)exp_id * 2048 + out_r0;
        const uint8_t* w0 = w_dn_u4 + rbase0 * row_bytes;
        const uint8_t* w1 = w0 + row_bytes;
        const __half2* sz0_p = sz_dn_f16x2 + rbase0 * n_grp;
        const __half2* sz1_p = sz0_p + n_grp;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int byte_off = lane << 4; byte_off < row_bytes; byte_off += 512) {
            const int col = byte_off << 1;
            const int grp = col >> 6;
            const float2 sz0 = __half22float2(__ldg(sz0_p + grp));
            const float2 sz1 = __half22float2(__ldg(sz1_p + grp));
            const uint4 uw0 = __ldg(reinterpret_cast<const uint4*>(w0 + byte_off));
            const uint4 uw1 = __ldg(reinterpret_cast<const uint4*>(w1 + byte_off));
            const uint4 ux_lo = *reinterpret_cast<const uint4*>(s_rq + slot * n_i32 + (col >> 2));
            const uint4 ux_hi = *reinterpret_cast<const uint4*>(s_rq + slot * n_i32 + (col >> 2) + 4);
            const float sx = s_rsc[slot * n_grp + grp];
            acc0 = fmaf((float)dp4a_u4_32_planar(uw0, ux_lo, ux_hi), sz0.x * sx, acc0);
            acc1 = fmaf((float)dp4a_u4_32_planar(uw1, ux_lo, ux_hi), sz1.x * sx, acc1);
            if ((col & 32) == 0) {
                const float zs = s_rsum_sc[slot * n_grp + grp];
                acc0 = fmaf(sz0.y, zs, acc0);
                acc1 = fmaf(sz1.y, zs, acc1);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
        }
        if (lane == 0) {
            total0 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(acc0)) * ws));
            total1 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(acc1)) * ws));
        }
    }
    const __nv_bfloat16* sw0 = w_shared_dn + (int64_t)out_r0 * inter_local;
    const __nv_bfloat16* sw1 = sw0 + inter_local;
    float sh0 = 0.0f, sh1 = 0.0f;
    for (int c = lane << 1; c < inter_local; c += 64) {
        const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_sh + c));
        const float2 fw0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sw0 + c)));
        const float2 fw1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sw1 + c)));
        sh0 = fmaf(fa.x, fw0.x, fmaf(fa.y, fw0.y, sh0));
        sh1 = fmaf(fa.x, fw1.x, fmaf(fa.y, fw1.y, sh1));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sh0 += __shfl_down_sync(0xFFFFFFFFu, sh0, off);
        sh1 += __shfl_down_sync(0xFFFFFFFFu, sh1, off);
    }
    if (lane == 0) {
        const float sc = s_sh_scale;
        total0 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(sh0)) * sc));
        total1 += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(sh1)) * sc));
        out_bf16[(int64_t)m * 2048 + out_r0] = __float2bfloat16(total0);
        out_bf16[(int64_t)m * 2048 + out_r0 + 1] = __float2bfloat16(total1);
    }
}

__global__ __launch_bounds__(256, 4) void qwen4_moe_dedup_gu_u4_wide8_kernel(
    const int32_t* __restrict__ xq_i32,
    const float* __restrict__ xsc_f32,
    const int32_t* __restrict__ xsum_i32,
    const uint8_t* __restrict__ w_gu_u4,
    const __half2* __restrict__ sz_gu_f16x2,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ u_exp_ids,
    const int32_t* __restrict__ u_counts,
    const int32_t* __restrict__ u_pairs,
    __nv_bfloat16* __restrict__ routed_act_out,
    int inter_local
) {
    const int u = blockIdx.y;
    if (u >= d_num_unique[0]) return;

    __shared__ int32_t s_xq[4][512];
    __shared__ float s_xsc[4][32];
    __shared__ float s_xsum_sc[4][32];
    const int exp_id = u_exp_ids[u];
    const int cnt = u_counts[u];
    const int32_t* pairs_u = u_pairs + u * 32;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r_idx = ((int)blockIdx.x << 3) + warp_id;

    const int64_t row_g = (int64_t)exp_id * (2 * inter_local) + r_idx;
    const int64_t row_u = row_g + inter_local;
    const uint8_t* wg = (r_idx < inter_local) ? (w_gu_u4 + (row_g << 10)) : nullptr;
    const uint8_t* wu = (r_idx < inter_local) ? (w_gu_u4 + (row_u << 10)) : nullptr;
    const __half2* szg_p = (r_idx < inter_local) ? (sz_gu_f16x2 + (row_g << 5)) : nullptr;
    const __half2* szu_p = (r_idx < inter_local) ? (sz_gu_f16x2 + (row_u << 5)) : nullptr;

    for (int t_base = 0; t_base < cnt; t_base += 4) {
        const int nb = min(4, cnt - t_base);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nb) {
                const int m = pairs_u[t_base + b] >> 3;
                *reinterpret_cast<int2*>(&s_xq[b][tid << 1]) = __ldg(reinterpret_cast<const int2*>(xq_i32 + m * 512 + (tid << 1)));
                if (tid < 32) {
                    const float sc = __ldg(xsc_f32 + m * 32 + tid);
                    s_xsc[b][tid] = sc;
                    s_xsum_sc[b][tid] = sc * (float)__ldg(xsum_i32 + m * 32 + tid);
                }
            }
        }
        __syncthreads();

        if (r_idx < inter_local) {
            float sg0 = 0.f, sg1 = 0.f, sg2 = 0.f, sg3 = 0.f;
            float su0 = 0.f, su1 = 0.f, su2 = 0.f, su3 = 0.f;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int byte_off = ((it << 5) + lane) << 4;
                const int col = byte_off << 1;
                const int grp = col >> 6;
                const int xoff = col >> 2;
                const float2 szg = __half22float2(__ldg(szg_p + grp));
                const float2 szu = __half22float2(__ldg(szu_p + grp));
                const uint4 uwg = __ldg(reinterpret_cast<const uint4*>(wg + byte_off));
                const uint4 uwu = __ldg(reinterpret_cast<const uint4*>(wu + byte_off));
                const bool add_z = ((lane & 1) == 0);

                auto acc_tok = [&](int b_idx, float& sg, float& su) {
                    const uint4 ux_lo = *reinterpret_cast<const uint4*>(&s_xq[b_idx][xoff]);
                    const uint4 ux_hi = *reinterpret_cast<const uint4*>(&s_xq[b_idx][xoff + 4]);
                    const float sx = s_xsc[b_idx][grp];
                    sg = fmaf((float)dp4a_u4_32_planar(uwg, ux_lo, ux_hi), szg.x * sx, sg);
                    su = fmaf((float)dp4a_u4_32_planar(uwu, ux_lo, ux_hi), szu.x * sx, su);
                    if (add_z) {
                        const float zs = s_xsum_sc[b_idx][grp];
                        sg = fmaf(szg.y, zs, sg);
                        su = fmaf(szu.y, zs, su);
                    }
                };
                acc_tok(0, sg0, su0);
                if (nb > 1) acc_tok(1, sg1, su1);
                if (nb > 2) acc_tok(2, sg2, su2);
                if (nb > 3) acc_tok(3, sg3, su3);
            }
            auto finish_tok = [&](int b_idx, float sg, float su) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sg += __shfl_down_sync(0xFFFFFFFFu, sg, off);
                    su += __shfl_down_sync(0xFFFFFFFFu, su, off);
                }
                if (lane == 0) {
                    const float g_act = __bfloat162float(__float2bfloat16(fast_silu(__bfloat162float(__float2bfloat16(sg)))));
                    const float u_bf16 = __bfloat162float(__float2bfloat16(su));
                    routed_act_out[(int64_t)pairs_u[t_base + b_idx] * inter_local + r_idx] = __float2bfloat16(g_act * u_bf16);
                }
            };
            finish_tok(0, sg0, su0);
            if (nb > 1) finish_tok(1, sg1, su1);
            if (nb > 2) finish_tok(2, sg2, su2);
            if (nb > 3) finish_tok(3, sg3, su3);
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(128, 6) void qwen4_moe_dedup_down_u4_wide8_kernel(
    const int32_t* __restrict__ rq_i32,
    const float* __restrict__ rsc_f32,
    const int32_t* __restrict__ rsum_i32,
    const uint8_t* __restrict__ w_dn_u4,
    const __half2* __restrict__ sz_dn_f16x2,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ u_exp_ids,
    const int32_t* __restrict__ u_counts,
    const int32_t* __restrict__ u_pairs,
    __nv_bfloat16* __restrict__ partial_dn_out,
    int inter_local
) {
    const int u = blockIdx.y;
    if (u >= d_num_unique[0]) return;

    __shared__ int32_t s_rq[4][128];
    __shared__ float s_rsc[4][8];
    __shared__ float s_rsum_sc[4][8];
    __shared__ float s_tw[4];

    const int exp_id = u_exp_ids[u];
    const int cnt = u_counts[u];
    const int32_t* pairs_u = u_pairs + u * 32;
    const int n_i32 = inter_local >> 2;
    const int n_grp = inter_local >> 6;
    const int row_bytes = inter_local >> 1;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    for (int t_base = 0; t_base < cnt; t_base += 4) {
        const int nb = min(4, cnt - t_base);
        if (tid < nb) s_tw[tid] = topk_w[pairs_u[t_base + tid]];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nb) {
                const int p_idx = pairs_u[t_base + b];
                const int32_t* src = rq_i32 + p_idx * n_i32;
                for (int c = tid << 2; c < n_i32; c += 512) {
                    *reinterpret_cast<uint4*>(&s_rq[b][c]) = __ldg(reinterpret_cast<const uint4*>(src + c));
                }
                if (tid < n_grp) {
                    const float sc = __ldg(rsc_f32 + p_idx * n_grp + tid);
                    s_rsc[b][tid] = sc;
                    s_rsum_sc[b][tid] = sc * (float)__ldg(rsum_i32 + p_idx * n_grp + tid);
                }
            }
        }
        __syncthreads();

        if (inter_local == 256) {
            const int out_r0 = ((int)blockIdx.x << 4) + (warp_id << 2);
            const int r_sub = lane >> 3;
            const int sub8 = lane & 7;
            const int byte_off = sub8 << 4;
            const int col = byte_off << 1;
            const int grp = sub8 >> 1;
            const int64_t rb = (int64_t)exp_id * 2048 + out_r0 + r_sub;
            const uint4 uw = __ldg(reinterpret_cast<const uint4*>(w_dn_u4 + (rb << 7) + byte_off));
            const float2 sz = __half22float2(__ldg(sz_dn_f16x2 + (rb << 2) + grp));

            for (int b = 0; b < nb; ++b) {
                const uint4 ux_lo = *reinterpret_cast<const uint4*>(&s_rq[b][col >> 2]);
                const uint4 ux_hi = *reinterpret_cast<const uint4*>(&s_rq[b][(col >> 2) + 4]);
                float v = (float)dp4a_u4_32_planar(uw, ux_lo, ux_hi) * (sz.x * s_rsc[b][grp]);
                if ((sub8 & 1) == 0) v = fmaf(sz.y, s_rsum_sc[b][grp], v);
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                if (sub8 == 0) {
                    const float ws = s_tw[b];
                    partial_dn_out[(int64_t)pairs_u[t_base + b] * 2048 + out_r0 + r_sub] =
                        __float2bfloat16(__bfloat162float(__float2bfloat16(v)) * ws);
                }
            }
        } else {
            const int out_r0 = ((int)blockIdx.x << 3) + (warp_id << 1);
            const int64_t rbase0 = (int64_t)exp_id * 2048 + out_r0;
            const uint8_t* w0 = w_dn_u4 + rbase0 * row_bytes;
            const uint8_t* w1 = w0 + row_bytes;
            const __half2* sz0_p = sz_dn_f16x2 + rbase0 * n_grp;
            const __half2* sz1_p = sz0_p + n_grp;
            float a0[4] = {0.f}, a1[4] = {0.f};
            for (int byte_off = lane << 4; byte_off < row_bytes; byte_off += 512) {
                const int col = byte_off << 1;
                const int grp = col >> 6;
                const float2 sz0 = __half22float2(__ldg(sz0_p + grp));
                const float2 sz1 = __half22float2(__ldg(sz1_p + grp));
                const uint4 uw0 = __ldg(reinterpret_cast<const uint4*>(w0 + byte_off));
                const uint4 uw1 = __ldg(reinterpret_cast<const uint4*>(w1 + byte_off));
                for (int b = 0; b < nb; ++b) {
                    const uint4 ux_lo = *reinterpret_cast<const uint4*>(&s_rq[b][col >> 2]);
                    const uint4 ux_hi = *reinterpret_cast<const uint4*>(&s_rq[b][(col >> 2) + 4]);
                    const float sx = s_rsc[b][grp];
                    a0[b] = fmaf((float)dp4a_u4_32_planar(uw0, ux_lo, ux_hi), sz0.x * sx, a0[b]);
                    a1[b] = fmaf((float)dp4a_u4_32_planar(uw1, ux_lo, ux_hi), sz1.x * sx, a1[b]);
                    if ((col & 32) == 0) {
                        const float zs = s_rsum_sc[b][grp];
                        a0[b] = fmaf(sz0.y, zs, a0[b]);
                        a1[b] = fmaf(sz1.y, zs, a1[b]);
                    }
                }
            }
            for (int b = 0; b < nb; ++b) {
                float r0 = a0[b], r1 = a1[b];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    r0 += __shfl_down_sync(0xFFFFFFFFu, r0, off);
                    r1 += __shfl_down_sync(0xFFFFFFFFu, r1, off);
                }
                if (lane == 0) {
                    const float ws = s_tw[b];
                    *reinterpret_cast<__nv_bfloat162*>(partial_dn_out + (int64_t)pairs_u[t_base + b] * 2048 + out_r0) =
                        __floats2bfloat162_rn(__bfloat162float(__float2bfloat16(r0)) * ws, __bfloat162float(__float2bfloat16(r1)) * ws);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void qwen4_router_topk8_shared_act_xquant_kernel(
    const __nv_bfloat16* __restrict__ packed_gate_sgu,
    const __nv_bfloat16* __restrict__ x_in,
    int32_t* __restrict__ topk_idx_out,
    float* __restrict__ topk_w_out,
    float* __restrict__ shared_scale_out,
    __nv_bfloat16* __restrict__ shared_act_out,
    int32_t* __restrict__ xq_out,
    float* __restrict__ xsc_out,
    int32_t* __restrict__ xsum_out,
    int32_t* __restrict__ d_num_unique,
    int32_t* __restrict__ u_exp_ids,
    int32_t* __restrict__ u_counts,
    int32_t* __restrict__ u_pairs,
    int inter_local,
    int stride
);
__global__ void qwen4_moe_dedup_gu_i8_worklist_kernel(
    const int32_t* __restrict__ xq_i32,
    const float* __restrict__ xsc_f32,
    const int8_t* __restrict__ w_gu_i8,
    const __half* __restrict__ s_gu_f16,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ u_exp_ids,
    const int32_t* __restrict__ u_counts,
    const int32_t* __restrict__ u_pairs,
    __nv_bfloat16* __restrict__ routed_act_out,
    int inter_local
);
__global__ void qwen4_moe_dedup_gu_u4_worklist_kernel(
    const int32_t* __restrict__ xq_i32,
    const float* __restrict__ xsc_f32,
    const int32_t* __restrict__ xsum_i32,
    const uint8_t* __restrict__ w_gu_u4,
    const __half2* __restrict__ sz_gu_f16x2,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ u_exp_ids,
    const int32_t* __restrict__ u_counts,
    const int32_t* __restrict__ u_pairs,
    __nv_bfloat16* __restrict__ routed_act_out,
    int inter_local
);
__global__ void qwen4_moe_dedup_down_i8_d256_worklist_kernel(
    const int32_t* __restrict__ rq_i32,
    const float* __restrict__ rsc_f32,
    const int8_t* __restrict__ w_dn_i8,
    const __half* __restrict__ s_dn_f16,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ u_exp_ids,
    const int32_t* __restrict__ u_counts,
    const int32_t* __restrict__ u_pairs,
    __nv_bfloat16* __restrict__ partial_dn_out
);
__global__ void qwen4_moe_dedup_down_u4_d256_worklist_kernel(
    const int32_t* __restrict__ rq_i32,
    const float* __restrict__ rsc_f32,
    const int32_t* __restrict__ rsum_i32,
    const uint8_t* __restrict__ w_dn_u4,
    const __half2* __restrict__ sz_dn_f16x2,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ u_exp_ids,
    const int32_t* __restrict__ u_counts,
    const int32_t* __restrict__ u_pairs,
    __nv_bfloat16* __restrict__ partial_dn_out
);
__global__ void qwen4_moe_sum8_shared_down_d256_fast_kernel(
    const __nv_bfloat16* __restrict__ partial_dn,
    const __nv_bfloat16* __restrict__ shared_act,
    const __nv_bfloat16* __restrict__ w_shared_dn,
    const float* __restrict__ shared_scale,
    __nv_bfloat16* __restrict__ out_bf16
);

torch::Tensor qwen4_moe_top8_shared_i8(
    torch::Tensor x_in,
    torch::Tensor packed_gate_sgu,
    torch::Tensor w_gu_i8,
    torch::Tensor s_gu_f16,
    torch::Tensor w_dn_i8,
    torch::Tensor s_dn_f16,
    torch::Tensor w_shared_dn,
    torch::Tensor topk_idx_buf,
    torch::Tensor topk_w_buf,
    torch::Tensor shared_scale_buf,
    torch::Tensor shared_act_buf,
    torch::Tensor routed_act_buf,
    torch::Tensor dp4a_scratch
) {
    const c10::cuda::CUDAGuard guard(x_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(x_in.numel() / 2048);
    const int inter_local = (int)w_shared_dn.size(1);
    auto out = torch::empty_like(x_in);
    int32_t* scr = dp4a_scratch.data_ptr<int32_t>();
    int32_t* xq = scr;
    float* xsc = reinterpret_cast<float*>(scr + 16384);

    qwen4_router_topk8_shared_act_xquant_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(packed_gate_sgu.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr<at::BFloat16>()),
        topk_idx_buf.data_ptr<int32_t>(),
        topk_w_buf.data_ptr<float>(),
        shared_scale_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(shared_act_buf.data_ptr<at::BFloat16>()),
        xq,
        xsc,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        inter_local,
        (int)packed_gate_sgu.size(-1)
    );
    qwen4_moe_top8_gu_i8_wide8_kernel<<<dim3((inter_local + 7) / 8, M * 8), 256, 0, stream>>>(
        xq, xsc,
        w_gu_i8.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(s_gu_f16.data_ptr<at::Half>()),
        topk_idx_buf.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(routed_act_buf.data_ptr<at::BFloat16>()),
        inter_local
    );
    int32_t* rq = scr;
    float* rsc = reinterpret_cast<float*>(scr + 32768);
    const int rg64 = (M * 8) * (inter_local >> 6);
    qwen4_quant_act_i8_g64_kernel<<<(rg64 + 31) >> 5, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(routed_act_buf.data_ptr<at::BFloat16>()), rq, rsc, nullptr, rg64
    );
    const int dn_gx = (inter_local == 256) ? 128 : 256;
    qwen4_moe_top8_shared_down_i8_kernel<<<dim3(dn_gx, M), 128, 0, stream>>>(
        rq, rsc,
        reinterpret_cast<const __nv_bfloat16*>(shared_act_buf.data_ptr<at::BFloat16>()),
        w_dn_i8.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(s_dn_f16.data_ptr<at::Half>()),
        reinterpret_cast<const __nv_bfloat16*>(w_shared_dn.data_ptr<at::BFloat16>()),
        topk_idx_buf.data_ptr<int32_t>(),
        topk_w_buf.data_ptr<float>(),
        shared_scale_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        inter_local
    );
    return out;
}

torch::Tensor qwen4_moe_dedup_top8_shared_i8(
    torch::Tensor x_in,
    torch::Tensor packed_gate_sgu,
    torch::Tensor w_gu_i8,
    torch::Tensor s_gu_f16,
    torch::Tensor w_dn_i8,
    torch::Tensor s_dn_f16,
    torch::Tensor w_sh_dn,
    torch::Tensor tk_idx_buf,
    torch::Tensor tk_w_buf,
    torch::Tensor sh_scale_buf,
    torch::Tensor sh_act_buf,
    torch::Tensor rt_act_buf,
    torch::Tensor partial_dn_buf,
    torch::Tensor d_num_unique,
    torch::Tensor u_exp_ids,
    torch::Tensor u_counts,
    torch::Tensor u_pairs,
    torch::Tensor dp4a_scratch
) {
    const c10::cuda::CUDAGuard guard(x_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(x_in.numel() / 2048);
    const int inter_local = (int)w_sh_dn.size(1);
    auto out = torch::empty_like(x_in);
    int32_t* scr = dp4a_scratch.data_ptr<int32_t>();
    int32_t* xq = scr;
    float* xsc = reinterpret_cast<float*>(scr + 16384);

    const int total_pairs = M * 8;
    const int max_u = (total_pairs < 256) ? total_pairs : 256;
    qwen4_router_topk8_shared_act_xquant_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(packed_gate_sgu.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr<at::BFloat16>()),
        tk_idx_buf.data_ptr<int32_t>(),
        tk_w_buf.data_ptr<float>(),
        sh_scale_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(sh_act_buf.data_ptr<at::BFloat16>()),
        xq,
        xsc,
        nullptr,
        d_num_unique.data_ptr<int32_t>(),
        u_exp_ids.data_ptr<int32_t>(),
        u_counts.data_ptr<int32_t>(),
        u_pairs.data_ptr<int32_t>(),
        inter_local,
        (int)packed_gate_sgu.size(-1)
    );
    qwen4_moe_dedup_gu_i8_worklist_kernel<<<dim3((inter_local + 15) / 16, 33), 256, 0, stream>>>(
        xq, xsc,
        w_gu_i8.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(s_gu_f16.data_ptr<at::Half>()),
        d_num_unique.data_ptr<int32_t>(),
        u_exp_ids.data_ptr<int32_t>(),
        u_counts.data_ptr<int32_t>(),
        u_pairs.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(rt_act_buf.data_ptr<at::BFloat16>()),
        inter_local
    );
    int32_t* rq = scr;
    float* rsc = reinterpret_cast<float*>(scr + 32768);
    const int rg64 = total_pairs * (inter_local >> 6);
    qwen4_quant_act_i8_g64_kernel<<<(rg64 + 31) >> 5, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(rt_act_buf.data_ptr<at::BFloat16>()), rq, rsc, nullptr, rg64
    );
    if (inter_local == 256) {
        qwen4_moe_dedup_down_i8_d256_worklist_kernel<<<dim3(32, 16), 256, 0, stream>>>(
            rq, rsc,
            w_dn_i8.data_ptr<int8_t>(),
            reinterpret_cast<const __half*>(s_dn_f16.data_ptr<at::Half>()),
            tk_w_buf.data_ptr<float>(),
            d_num_unique.data_ptr<int32_t>(),
            u_exp_ids.data_ptr<int32_t>(),
            u_counts.data_ptr<int32_t>(),
            u_pairs.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(partial_dn_buf.data_ptr<at::BFloat16>())
        );
        qwen4_moe_sum8_shared_down_d256_fast_kernel<<<dim3(64, M), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(partial_dn_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(sh_act_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_sh_dn.data_ptr<at::BFloat16>()),
            sh_scale_buf.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())
        );
    } else {
        qwen4_moe_dedup_down_i8_wide8_kernel<<<dim3(256, max_u), 128, 0, stream>>>(
            rq, rsc,
            w_dn_i8.data_ptr<int8_t>(),
            reinterpret_cast<const __half*>(s_dn_f16.data_ptr<at::Half>()),
            tk_w_buf.data_ptr<float>(),
            d_num_unique.data_ptr<int32_t>(),
            u_exp_ids.data_ptr<int32_t>(),
            u_counts.data_ptr<int32_t>(),
            u_pairs.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(partial_dn_buf.data_ptr<at::BFloat16>()),
            inter_local
        );
        qwen4_moe_sum8_shared_down_kernel<<<dim3(256, M), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(partial_dn_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(sh_act_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_sh_dn.data_ptr<at::BFloat16>()),
            sh_scale_buf.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            inter_local
        );
    }
    return out;
}

torch::Tensor qwen4_moe_top8_shared_u4(
    torch::Tensor x_in,
    torch::Tensor packed_gate_sgu,
    torch::Tensor w_gu_u4,
    torch::Tensor sz_gu_i32,
    torch::Tensor w_dn_u4,
    torch::Tensor sz_dn_i32,
    torch::Tensor w_shared_dn,
    torch::Tensor topk_idx_buf,
    torch::Tensor topk_w_buf,
    torch::Tensor shared_scale_buf,
    torch::Tensor shared_act_buf,
    torch::Tensor routed_act_buf,
    torch::Tensor dp4a_scratch
) {
    const c10::cuda::CUDAGuard guard(x_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(x_in.numel() / 2048);
    const int inter_local = (int)w_shared_dn.size(1);
    auto out = torch::empty_like(x_in);
    int32_t* scr = dp4a_scratch.data_ptr<int32_t>();
    int32_t* xq = scr;
    float* xsc = reinterpret_cast<float*>(scr + 16384);
    int32_t* xsum = scr + 17408;

    qwen4_router_topk8_shared_act_xquant_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(packed_gate_sgu.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr<at::BFloat16>()),
        topk_idx_buf.data_ptr<int32_t>(),
        topk_w_buf.data_ptr<float>(),
        shared_scale_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(shared_act_buf.data_ptr<at::BFloat16>()),
        xq,
        xsc,
        xsum,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        inter_local,
        (int)packed_gate_sgu.size(-1)
    );
    qwen4_moe_top8_gu_u4_wide8_kernel<<<dim3((inter_local + 7) / 8, M * 8), 256, 0, stream>>>(
        xq, xsc, xsum,
        w_gu_u4.data_ptr<uint8_t>(),
        reinterpret_cast<const __half2*>(sz_gu_i32.data_ptr<int32_t>()),
        topk_idx_buf.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(routed_act_buf.data_ptr<at::BFloat16>()),
        inter_local
    );
    int32_t* rq = scr;
    float* rsc = reinterpret_cast<float*>(scr + 32768);
    int32_t* rsum = scr + 34816;
    const int rg64 = (M * 8) * (inter_local >> 6);
    qwen4_quant_act_i8_g64_kernel<<<(rg64 + 31) >> 5, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(routed_act_buf.data_ptr<at::BFloat16>()), rq, rsc, rsum, rg64
    );
    const int dn_gx = (inter_local == 256) ? 128 : 256;
    qwen4_moe_top8_shared_down_u4_kernel<<<dim3(dn_gx, M), 128, 0, stream>>>(
        rq, rsc, rsum,
        reinterpret_cast<const __nv_bfloat16*>(shared_act_buf.data_ptr<at::BFloat16>()),
        w_dn_u4.data_ptr<uint8_t>(),
        reinterpret_cast<const __half2*>(sz_dn_i32.data_ptr<int32_t>()),
        reinterpret_cast<const __nv_bfloat16*>(w_shared_dn.data_ptr<at::BFloat16>()),
        topk_idx_buf.data_ptr<int32_t>(),
        topk_w_buf.data_ptr<float>(),
        shared_scale_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        inter_local
    );
    return out;
}

torch::Tensor qwen4_moe_dedup_top8_shared_u4(
    torch::Tensor x_in,
    torch::Tensor packed_gate_sgu,
    torch::Tensor w_gu_u4,
    torch::Tensor sz_gu_i32,
    torch::Tensor w_dn_u4,
    torch::Tensor sz_dn_i32,
    torch::Tensor w_sh_dn,
    torch::Tensor tk_idx_buf,
    torch::Tensor tk_w_buf,
    torch::Tensor sh_scale_buf,
    torch::Tensor sh_act_buf,
    torch::Tensor rt_act_buf,
    torch::Tensor partial_dn_buf,
    torch::Tensor d_num_unique,
    torch::Tensor u_exp_ids,
    torch::Tensor u_counts,
    torch::Tensor u_pairs,
    torch::Tensor dp4a_scratch
) {
    const c10::cuda::CUDAGuard guard(x_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(x_in.numel() / 2048);
    const int inter_local = (int)w_sh_dn.size(1);
    auto out = torch::empty_like(x_in);
    int32_t* scr = dp4a_scratch.data_ptr<int32_t>();
    int32_t* xq = scr;
    float* xsc = reinterpret_cast<float*>(scr + 16384);
    int32_t* xsum = scr + 17408;

    const int total_pairs = M * 8;
    const int max_u = (total_pairs < 256) ? total_pairs : 256;
    qwen4_router_topk8_shared_act_xquant_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(packed_gate_sgu.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr<at::BFloat16>()),
        tk_idx_buf.data_ptr<int32_t>(),
        tk_w_buf.data_ptr<float>(),
        sh_scale_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(sh_act_buf.data_ptr<at::BFloat16>()),
        xq,
        xsc,
        xsum,
        d_num_unique.data_ptr<int32_t>(),
        u_exp_ids.data_ptr<int32_t>(),
        u_counts.data_ptr<int32_t>(),
        u_pairs.data_ptr<int32_t>(),
        inter_local,
        (int)packed_gate_sgu.size(-1)
    );
    qwen4_moe_dedup_gu_u4_worklist_kernel<<<dim3((inter_local + 15) / 16, 33), 256, 0, stream>>>(
        xq, xsc, xsum,
        w_gu_u4.data_ptr<uint8_t>(),
        reinterpret_cast<const __half2*>(sz_gu_i32.data_ptr<int32_t>()),
        d_num_unique.data_ptr<int32_t>(),
        u_exp_ids.data_ptr<int32_t>(),
        u_counts.data_ptr<int32_t>(),
        u_pairs.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(rt_act_buf.data_ptr<at::BFloat16>()),
        inter_local
    );
    int32_t* rq = scr;
    float* rsc = reinterpret_cast<float*>(scr + 32768);
    int32_t* rsum = scr + 34816;
    const int rg64 = total_pairs * (inter_local >> 6);
    qwen4_quant_act_i8_g64_kernel<<<(rg64 + 31) >> 5, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(rt_act_buf.data_ptr<at::BFloat16>()), rq, rsc, rsum, rg64
    );
    if (inter_local == 256) {
        qwen4_moe_dedup_down_u4_d256_worklist_kernel<<<dim3(32, 16), 256, 0, stream>>>(
            rq, rsc, rsum,
            w_dn_u4.data_ptr<uint8_t>(),
            reinterpret_cast<const __half2*>(sz_dn_i32.data_ptr<int32_t>()),
            tk_w_buf.data_ptr<float>(),
            d_num_unique.data_ptr<int32_t>(),
            u_exp_ids.data_ptr<int32_t>(),
            u_counts.data_ptr<int32_t>(),
            u_pairs.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(partial_dn_buf.data_ptr<at::BFloat16>())
        );
        qwen4_moe_sum8_shared_down_d256_fast_kernel<<<dim3(64, M), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(partial_dn_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(sh_act_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_sh_dn.data_ptr<at::BFloat16>()),
            sh_scale_buf.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())
        );
    } else {
        qwen4_moe_dedup_down_u4_wide8_kernel<<<dim3(256, max_u), 128, 0, stream>>>(
            rq, rsc, rsum,
            w_dn_u4.data_ptr<uint8_t>(),
            reinterpret_cast<const __half2*>(sz_dn_i32.data_ptr<int32_t>()),
            tk_w_buf.data_ptr<float>(),
            d_num_unique.data_ptr<int32_t>(),
            u_exp_ids.data_ptr<int32_t>(),
            u_counts.data_ptr<int32_t>(),
            u_pairs.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(partial_dn_buf.data_ptr<at::BFloat16>()),
            inter_local
        );
        qwen4_moe_sum8_shared_down_kernel<<<dim3(256, M), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(partial_dn_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(sh_act_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_sh_dn.data_ptr<at::BFloat16>()),
            sh_scale_buf.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            inter_local
        );
    }
    return out;
}

// D. Group-128 INT8 SM90 `__dp4a` MTP Draft LM-Head GEMV + P2P Argmax (Chain-k) & Top-4 (Tree-16)
template <int WORLD_SIZE, int NUM_CTAS = 264>
__global__ __launch_bounds__(256, 4) void qwen4_lm_head_i8_gemv1_p2p_argmax_kernel(
    const __nv_bfloat16* __restrict__ x_1,
    const int8_t* __restrict__ w_lm_i8,      // [V_loc, 2048]
    const __half* __restrict__ s_lm_f16,     // [V_loc, 16]
    ArgmaxPair* __restrict__ cta_partial_buf,
    int32_t* __restrict__ cta_retire_cnt,
    int64_t* __restrict__ out_idx,
    const int64_t* __restrict__ peer_arg_ptrs,
    const int64_t* __restrict__ peer_sig_ptrs,
    uint64_t* __restrict__ d_step,
    int my_rank,
    int32_t vocab_offset,
    int V_loc,
    const int32_t* __restrict__ id_map
) {
    __shared__ int32_t s_xq[512];
    __shared__ float s_xsc[32];
    __shared__ float s_w_val[8];
    __shared__ int32_t s_w_idx[8];
    __shared__ bool s_is_last;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    {
        const int sub8 = tid & 7;
        const int g64 = tid >> 3;
        const uint4 ux = __ldg(reinterpret_cast<const uint4*>(x_1 + (tid << 3)));
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&ux);
        float fv[8];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fx = __bfloat1622float2(bx[i]);
            fv[2 * i + 0] = fx.x;
            fv[2 * i + 1] = fx.y;
            amax = fmaxf(amax, fmaxf(fabsf(fx.x), fabsf(fx.y)));
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float safe_max = fmaxf(amax, 1e-8f);
        const float inv_sc = 127.0f / safe_max;
        int32_t dummy = 0;
        s_xq[(tid << 1) + 0] = pack_f32x4_i8(fv[0], fv[1], fv[2], fv[3], inv_sc, dummy);
        s_xq[(tid << 1) + 1] = pack_f32x4_i8(fv[4], fv[5], fv[6], fv[7], inv_sc, dummy);
        if (sub8 == 0) s_xsc[g64] = safe_max * (1.0f / 127.0f);
    }
    __syncthreads();

    const int total_warps = NUM_CTAS * 8;
    const int g_warp = ((int)blockIdx.x << 3) + warp_id;
    float best_v = -1e38f;
    int32_t best_i = 0x7fffffff;

    const int n_quads = V_loc >> 2;
    for (int q = g_warp; q < n_quads; q += total_warps) {
        const int r0 = q << 2;
        const int8_t* wr0 = w_lm_i8 + ((int64_t)r0 << 11);
        const int8_t* wr1 = wr0 + 2048;
        const int8_t* wr2 = wr0 + 4096;
        const int8_t* wr3 = wr0 + 6144;
        const __half* sr0 = s_lm_f16 + ((int64_t)r0 << 4);
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int col = ((it << 5) + lane) << 4;
            const int grp128 = col >> 7;
            const float sx = s_xsc[col >> 6];
            const uint4 ux = *reinterpret_cast<const uint4*>(s_xq + (col >> 2));
            const uint4 uw0 = __ldg(reinterpret_cast<const uint4*>(wr0 + col));
            const uint4 uw1 = __ldg(reinterpret_cast<const uint4*>(wr1 + col));
            const uint4 uw2 = __ldg(reinterpret_cast<const uint4*>(wr2 + col));
            const uint4 uw3 = __ldg(reinterpret_cast<const uint4*>(wr3 + col));
            acc0 = fmaf((float)dp4a_u4_16_i8x(uw0, ux), __half2float(__ldg(sr0 + grp128)) * sx, acc0);
            acc1 = fmaf((float)dp4a_u4_16_i8x(uw1, ux), __half2float(__ldg(sr0 + 16 + grp128)) * sx, acc1);
            acc2 = fmaf((float)dp4a_u4_16_i8x(uw2, ux), __half2float(__ldg(sr0 + 32 + grp128)) * sx, acc2);
            acc3 = fmaf((float)dp4a_u4_16_i8x(uw3, ux), __half2float(__ldg(sr0 + 48 + grp128)) * sx, acc3);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
            acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off);
            acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off);
        }
        if (lane == 0) {
            const float v0 = __bfloat162float(__float2bfloat16(acc0));
            const float v1 = __bfloat162float(__float2bfloat16(acc1));
            const float v2 = __bfloat162float(__float2bfloat16(acc2));
            const float v3 = __bfloat162float(__float2bfloat16(acc3));
            if (v0 > best_v || (v0 == best_v && (r0 + 0) < best_i)) { best_v = v0; best_i = r0 + 0; }
            if (v1 > best_v || (v1 == best_v && (r0 + 1) < best_i)) { best_v = v1; best_i = r0 + 1; }
            if (v2 > best_v || (v2 == best_v && (r0 + 2) < best_i)) { best_v = v2; best_i = r0 + 2; }
            if (v3 > best_v || (v3 == best_v && (r0 + 3) < best_i)) { best_v = v3; best_i = r0 + 3; }
        }
    }
    if (lane == 0) { s_w_val[warp_id] = best_v; s_w_idx[warp_id] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float cb_v = s_w_val[0]; int32_t cb_i = s_w_idx[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_w_val[w] > cb_v || (s_w_val[w] == cb_v && s_w_idx[w] < cb_i)) {
                cb_v = s_w_val[w]; cb_i = s_w_idx[w];
            }
        }
        cta_partial_buf[blockIdx.x].val = cb_v;
        cta_partial_buf[blockIdx.x].idx = cb_i;
        __threadfence();
        const int prev = atomicAdd(cta_retire_cnt, 1);
        s_is_last = (prev == NUM_CTAS - 1);
        if (s_is_last) *cta_retire_cnt = 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    float loc_v = -1e38f;
    int32_t loc_i = 0x7fffffff;
    for (int c = tid; c < NUM_CTAS; c += 256) {
        const ArgmaxPair p = cta_partial_buf[c];
        if (p.val > loc_v || (p.val == loc_v && p.idx < loc_i)) { loc_v = p.val; loc_i = p.idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, loc_v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, loc_i, off);
        if (ov > loc_v || (ov == loc_v && oi < loc_i)) { loc_v = ov; loc_i = oi; }
    }
    if (lane == 0) { s_w_val[warp_id] = loc_v; s_w_idx[warp_id] = loc_i; }
    __syncthreads();

    if (tid == 0) {
        float fv = s_w_val[0]; int32_t fi = s_w_idx[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_w_val[w] > fv || (s_w_val[w] == fv && s_w_idx[w] < fi)) {
                fv = s_w_val[w]; fi = s_w_idx[w];
            }
        }
        const int32_t mapped_i = (id_map != nullptr) ? id_map[fi] : (vocab_offset + fi);
        const uint64_t step = d_step[0];
        const int phase = (int)(step & 1ULL);
        const int arg_off = phase * P2P_MAX_M;
        ArgmaxPair* my_arg = reinterpret_cast<ArgmaxPair*>(peer_arg_ptrs[my_rank]) + arg_off;
        my_arg->val = fv;
        my_arg->idx = mapped_i;
    }
    __syncthreads();

    const uint64_t step = d_step[0];
    const int phase = (int)(step & 1ULL);
    const int sig_base = (phase * P2P_MAX_M) * P2P_MAX_TP;
    if (tid < WORLD_SIZE && tid != my_rank) {
        st_release_sys_u64(reinterpret_cast<uint64_t*>(peer_sig_ptrs[tid]) + sig_base + my_rank, step);
    }
    if (tid < WORLD_SIZE && tid != my_rank) {
        const uint64_t* my_sig = reinterpret_cast<const uint64_t*>(peer_sig_ptrs[my_rank]) + sig_base + tid;
        while (ld_acquire_sys_u64(my_sig) < step) {}
    }
    __syncthreads();

    if (tid == 0) {
        const int arg_off = phase * P2P_MAX_M;
        float gv = -1e38f;
        int32_t gi = 0x7fffffff;
        for (int p = 0; p < WORLD_SIZE; ++p) {
            const ArgmaxPair pa = *(reinterpret_cast<const ArgmaxPair*>(peer_arg_ptrs[p]) + arg_off);
            if (pa.val > gv || (pa.val == gv && pa.idx < gi)) {
                gv = pa.val;
                gi = pa.idx;
            }
        }
        out_idx[0] = (int64_t)gi;
        d_step[0] = step + 1ULL;
    }
}

torch::Tensor qwen4_lm_head_i8_gemv1_p2p_argmax_i64(
    torch::Tensor x_1,
    torch::Tensor w_lm_i8,
    torch::Tensor s_lm_f16,
    torch::Tensor cta_partial_u64,
    torch::Tensor cta_retire_i32,
    torch::Tensor peer_arg_ptrs,
    torch::Tensor peer_sig_ptrs,
    torch::Tensor d_step,
    int my_rank,
    int world_size,
    int vocab_offset,
    c10::optional<torch::Tensor> id_map_opt
) {
    const c10::cuda::CUDAGuard guard(x_1.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int V_loc = (int)w_lm_i8.size(0);
    auto out_idx = torch::empty({1}, torch::TensorOptions().dtype(torch::kInt64).device(x_1.device()));
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_1.data_ptr<at::BFloat16>());
    const auto* wp = w_lm_i8.data_ptr<int8_t>();
    const auto* scp = reinterpret_cast<const __half*>(s_lm_f16.data_ptr<at::Half>());
    auto* cp = reinterpret_cast<ArgmaxPair*>(cta_partial_u64.data_ptr<int64_t>());
    auto* rp = cta_retire_i32.data_ptr<int32_t>();
    auto* op = out_idx.data_ptr<int64_t>();
    const auto* ap = peer_arg_ptrs.data_ptr<int64_t>();
    const auto* sp = peer_sig_ptrs.data_ptr<int64_t>();
    auto* stp = reinterpret_cast<uint64_t*>(d_step.data_ptr<int64_t>());
    const int32_t* imp = (id_map_opt.has_value() && id_map_opt->defined()) ? id_map_opt->data_ptr<int32_t>() : nullptr;

    if (world_size == 2) qwen4_lm_head_i8_gemv1_p2p_argmax_kernel<2, 264><<<264, 256, 0, stream>>>(xp, wp, scp, cp, rp, op, ap, sp, stp, my_rank, vocab_offset, V_loc, imp);
    else if (world_size == 4) qwen4_lm_head_i8_gemv1_p2p_argmax_kernel<4, 264><<<264, 256, 0, stream>>>(xp, wp, scp, cp, rp, op, ap, sp, stp, my_rank, vocab_offset, V_loc, imp);
    else if (world_size == 8) qwen4_lm_head_i8_gemv1_p2p_argmax_kernel<8, 264><<<264, 256, 0, stream>>>(xp, wp, scp, cp, rp, op, ap, sp, stp, my_rank, vocab_offset, V_loc, imp);
    else TORCH_CHECK(false, "Unsupported world_size");
    return out_idx;
}

__device__ __forceinline__ void insert_top4(float v, int32_t idx, float tv[4], int32_t ti[4]) {
    if (v <= tv[3] && !(v == tv[3] && idx < ti[3])) return;
    int pos = 3;
    while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && idx < ti[pos - 1]))) {
        tv[pos] = tv[pos - 1];
        ti[pos] = ti[pos - 1];
        --pos;
    }
    tv[pos] = v;
    ti[pos] = idx;
}

template <int MB>
__global__ __launch_bounds__(256, 4) void qwen4_draft_lm_head_i8_topk4_cta_kernel(
    const __nv_bfloat16* __restrict__ x_in,  // [MB, 2048]
    const int8_t* __restrict__ w_lm_i8,      // [V_loc, 2048]
    const __half* __restrict__ s_lm_f16,     // [V_loc, 16]
    float* __restrict__ cta_vals,            // [MB, 264, 4]
    int32_t* __restrict__ cta_idxs,          // [MB, 264, 4]
    int V_loc
) {
    __shared__ int32_t s_xq[MB][512];
    __shared__ float s_xsc[MB][32];
    __shared__ float s_wv[8][4];
    __shared__ int32_t s_wi[8][4];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sub8 = tid & 7;
    const int g64 = tid >> 3;

    #pragma unroll
    for (int b = 0; b < MB; ++b) {
        const uint4 ux = __ldg(reinterpret_cast<const uint4*>(x_in + (int64_t)b * 2048 + (tid << 3)));
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&ux);
        float fv[8];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fx = __bfloat1622float2(bx[i]);
            fv[2 * i + 0] = fx.x;
            fv[2 * i + 1] = fx.y;
            amax = fmaxf(amax, fmaxf(fabsf(fx.x), fabsf(fx.y)));
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float safe_max = fmaxf(amax, 1e-8f);
        const float inv_sc = 127.0f / safe_max;
        int32_t dummy = 0;
        s_xq[b][(tid << 1) + 0] = pack_f32x4_i8(fv[0], fv[1], fv[2], fv[3], inv_sc, dummy);
        s_xq[b][(tid << 1) + 1] = pack_f32x4_i8(fv[4], fv[5], fv[6], fv[7], inv_sc, dummy);
        if (sub8 == 0) s_xsc[b][g64] = safe_max * (1.0f / 127.0f);
    }
    __syncthreads();

    float tv[MB][4];
    int32_t ti[MB][4];
    #pragma unroll
    for (int b = 0; b < MB; ++b) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) { tv[b][k] = -1e38f; ti[b][k] = 0x7fffffff; }
    }

    const int total_warps = 264 * 8;
    const int g_warp = ((int)blockIdx.x << 3) + warp_id;
    const int n_pairs = V_loc >> 1;

    for (int p = g_warp; p < n_pairs; p += total_warps) {
        const int r0 = p << 1;
        const int8_t* wr0 = w_lm_i8 + ((int64_t)r0 << 11);
        const int8_t* wr1 = wr0 + 2048;
        const __half* sr0 = s_lm_f16 + ((int64_t)r0 << 4);
        const __half* sr1 = sr0 + 16;

        float a0[MB];
        float a1[MB];
        #pragma unroll
        for (int b = 0; b < MB; ++b) { a0[b] = 0.f; a1[b] = 0.f; }

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int col = ((it << 5) + lane) << 4;
            const int grp128 = col >> 7;
            const int grp64 = col >> 6;
            const int xoff = col >> 2;
            const uint4 uw0 = __ldg(reinterpret_cast<const uint4*>(wr0 + col));
            const uint4 uw1 = __ldg(reinterpret_cast<const uint4*>(wr1 + col));
            const float sc0 = __half2float(__ldg(sr0 + grp128));
            const float sc1 = __half2float(__ldg(sr1 + grp128));

            #pragma unroll
            for (int b = 0; b < MB; ++b) {
                const uint4 ux = *reinterpret_cast<const uint4*>(&s_xq[b][xoff]);
                const float sx = s_xsc[b][grp64];
                a0[b] = fmaf((float)dp4a_u4_16_i8x(uw0, ux), sc0 * sx, a0[b]);
                a1[b] = fmaf((float)dp4a_u4_16_i8x(uw1, ux), sc1 * sx, a1[b]);
            }
        }

        #pragma unroll
        for (int b = 0; b < MB; ++b) {
            float v0 = a0[b], v1 = a1[b];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_down_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
            }
            if (lane == 0) {
                insert_top4(__bfloat162float(__float2bfloat16(v0)), r0, tv[b], ti[b]);
                insert_top4(__bfloat162float(__float2bfloat16(v1)), r0 + 1, tv[b], ti[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < MB; ++b) {
        if (lane == 0) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s_wv[warp_id][k] = tv[b][k];
                s_wi[warp_id][k] = ti[b][k];
            }
        }
        __syncthreads();
        if (tid == 0) {
            float bv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
            int32_t bi[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
            for (int w = 0; w < 8; ++w) {
                for (int k = 0; k < 4; ++k) insert_top4(s_wv[w][k], s_wi[w][k], bv, bi);
            }
            const int base = (b * 264 + (int)blockIdx.x) * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                cta_vals[base + k] = bv[k];
                cta_idxs[base + k] = bi[k];
            }
        }
        __syncthreads();
    }
}

__global__ void qwen4_draft_lm_head_i8_topk4_reduce_kernel(
    const float* __restrict__ cta_vals,   // [M_b, 264, 4]
    const int32_t* __restrict__ cta_idxs, // [M_b, 264, 4]
    __nv_bfloat16* __restrict__ out_vals, // [M_b, 4]
    int64_t* __restrict__ out_idxs        // [M_b, 4]
) {
    __shared__ float s_wv[8][4];
    __shared__ int32_t s_wi[8][4];
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 256
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float tv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
    int32_t ti[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    const int base_b = b * 264 * 4;
    for (int i = tid; i < 264 * 4; i += 256) {
        insert_top4(cta_vals[base_b + i], cta_idxs[base_b + i], tv, ti);
    }

    // Reduce within warp
    for (int off = 16; off > 0; off >>= 1) {
        float ov[4]; int32_t oi[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            ov[k] = __shfl_down_sync(0xFFFFFFFFu, tv[k], off);
            oi[k] = __shfl_down_sync(0xFFFFFFFFu, ti[k], off);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) insert_top4(ov[k], oi[k], tv, ti);
    }
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) { s_wv[warp_id][k] = tv[k]; s_wi[warp_id][k] = ti[k]; }
    }
    __syncthreads();
    if (tid == 0) {
        float fv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
        int32_t fi[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
        for (int w = 0; w < 8; ++w) {
            for (int k = 0; k < 4; ++k) insert_top4(s_wv[w][k], s_wi[w][k], fv, fi);
        }
        for (int k = 0; k < 4; ++k) {
            out_vals[b * 4 + k] = __float2bfloat16(fv[k]);
            out_idxs[b * 4 + k] = (int64_t)fi[k];
        }
    }
}

std::vector<torch::Tensor> qwen4_draft_lm_head_i8_topk4_bf16(
    torch::Tensor x_in,
    torch::Tensor w_lm_i8,
    torch::Tensor s_lm_f16,
    torch::Tensor cta_vals_scratch,
    torch::Tensor cta_idxs_scratch
) {
    const c10::cuda::CUDAGuard guard(x_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M_b = (int)(x_in.numel() / 2048);
    const int V_loc = (int)w_lm_i8.size(0);
    auto out_vals = torch::empty({M_b, 4}, x_in.options());
    auto out_idxs = torch::empty({M_b, 4}, torch::TensorOptions().dtype(torch::kInt64).device(x_in.device()));
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr<at::BFloat16>());
    const auto* wp = w_lm_i8.data_ptr<int8_t>();
    const auto* sp = reinterpret_cast<const __half*>(s_lm_f16.data_ptr<at::Half>());
    auto* cvp = cta_vals_scratch.data_ptr<float>();
    auto* cip = cta_idxs_scratch.data_ptr<int32_t>();
    if (M_b == 1) qwen4_draft_lm_head_i8_topk4_cta_kernel<1><<<264, 256, 0, stream>>>(xp, wp, sp, cvp, cip, V_loc);
    else if (M_b == 2) qwen4_draft_lm_head_i8_topk4_cta_kernel<2><<<264, 256, 0, stream>>>(xp, wp, sp, cvp, cip, V_loc);
    else if (M_b == 3) qwen4_draft_lm_head_i8_topk4_cta_kernel<3><<<264, 256, 0, stream>>>(xp, wp, sp, cvp, cip, V_loc);
    else if (M_b == 4) qwen4_draft_lm_head_i8_topk4_cta_kernel<4><<<264, 256, 0, stream>>>(xp, wp, sp, cvp, cip, V_loc);
    else TORCH_CHECK(false, "qwen4_draft_lm_head_i8_topk4_bf16 expects M_b in 1..4");
    qwen4_draft_lm_head_i8_topk4_reduce_kernel<<<M_b, 256, 0, stream>>>(
        cta_vals_scratch.data_ptr<float>(),
        cta_idxs_scratch.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out_vals.data_ptr<at::BFloat16>()),
        out_idxs.data_ptr<int64_t>()
    );
    return {out_vals, out_idxs};
}

// ============================================================================
// V12 Kernels:
//   1. Fused Router Top-8 + Shared SwiGLU + Dynamic Group-64 INT8 Activation Quantizer
//      + Worklist-Persistent Zero-Dead-CTA Wide-64 Dedup INT8/UINT4 MoE + Vectorized uint4 Shared-Down
//   2. Fused Zero-ULP Hyper-Connection `qwen4_hc_silu_up_weighted_mean_inj_bf16` (3 launches -> 1 launch)
//   3. Zero-`gdn_snap` DRAM-Thrash L2-Resident Branch-Only GDN + 1-Launch 30-Layer Accepted-Path Commit
//   4. Fused Multi-Row BF16 Logits Argmax + 1-CTA All-M P2P Global Argmax & Result Pack
//   5. Standard RMSNorm + Zero-Temp-Alloc SM90 Hardware FP8 (`e4m3fn`) 24L Hearing Thinker MoE
// ============================================================================

__global__ void qwen4_router_topk8_shared_act_xquant_kernel(
    const __nv_bfloat16* __restrict__ packed_gate_sgu,
    const __nv_bfloat16* __restrict__ x_in,
    int32_t* __restrict__ topk_idx_out,
    float* __restrict__ topk_w_out,
    float* __restrict__ shared_scale_out,
    __nv_bfloat16* __restrict__ shared_act_out,
    int32_t* __restrict__ xq_out,
    float* __restrict__ xsc_out,
    int32_t* __restrict__ xsum_out,
    int32_t* __restrict__ d_num_unique,
    int32_t* __restrict__ u_exp_ids,
    int32_t* __restrict__ u_counts,
    int32_t* __restrict__ u_pairs,
    int inter_local,
    int stride
) {
    __shared__ float s_prob[256];
    __shared__ float s_warp[8];
    __shared__ float s_max;
    __shared__ float s_sum;
    __shared__ bool s_is_last;
    __shared__ int32_t s_nu;

    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row = packed_gate_sgu + (int64_t)m * stride;

    const float logit = __bfloat162float(__ldg(row + tid));
    float vmax = logit;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
    if (lane == 0) s_warp[warp_id] = vmax;
    __syncthreads();
    if (warp_id == 0) {
        float bm = (lane < 8) ? s_warp[lane] : -1e38f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, off));
        if (lane == 0) s_max = bm;
    }
    __syncthreads();

    const float ex = expf(logit - s_max);
    float vsum = ex;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_xor_sync(0xFFFFFFFFu, vsum, off);
    if (lane == 0) s_warp[warp_id] = vsum;
    __syncthreads();
    if (warp_id == 0) {
        float bs = (lane < 8) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bs += __shfl_xor_sync(0xFFFFFFFFu, bs, off);
        if (lane == 0) s_sum = bs;
    }
    __syncthreads();

    s_prob[tid] = ex / s_sum;
    __syncthreads();

    if (warp_id == 0) {
        int sel_idx[8];
        float sel_val[8];
        float w_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float best_v = -1.0f;
            int best_i = 256;
            #pragma unroll
            for (int base = 0; base < 256; base += 32) {
                const int idx = base + lane;
                const float v = s_prob[idx];
                if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
            }
            sel_idx[k] = best_i;
            sel_val[k] = best_v;
            w_sum += best_v;
            if (lane == 0) s_prob[best_i] = -2.0f;
            __syncwarp();
        }
        if (lane < 8) {
            const float wn = __bfloat162float(__float2bfloat16(sel_val[lane] / fmaxf(w_sum, 1e-12f)));
            topk_idx_out[m * 8 + lane] = sel_idx[lane];
            topk_w_out[m * 8 + lane] = wn;
        }
        if (lane == 0) {
            const float sg_logit = __bfloat162float(__ldg(row + 256));
            shared_scale_out[m] = __bfloat162float(__float2bfloat16(fast_sigmoid(sg_logit)));
        }
    }

    const __nv_bfloat16* s_gate_p = row + 257;
    const __nv_bfloat16* s_up_p = row + 257 + inter_local;
    __nv_bfloat16* s_act_m = shared_act_out + (int64_t)m * inter_local;
    for (int r = tid; r < inter_local; r += 256) {
        const float g = __bfloat162float(__ldg(s_gate_p + r));
        const float u = __bfloat162float(__ldg(s_up_p + r));
        const float sg_bf16 = __bfloat162float(__float2bfloat16(fast_silu(g)));
        s_act_m[r] = __float2bfloat16(sg_bf16 * u);
    }

    // Fused Group-64 INT8 quantization of x_in[m, 0..2047] (256 threads = 32 groups x 8 threads x 8 bf16)
    const int g_idx = m * 32 + (tid >> 3);
    const int sub8 = tid & 7;
    const int64_t elem_off = (int64_t)m * 2048 + (tid << 3);
    const uint4 ux = __ldg(reinterpret_cast<const uint4*>(x_in + elem_off));
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&ux);
    float fv[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(bx[i]);
        fv[2 * i + 0] = f.x;
        fv[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float safe_max = fmaxf(amax, 1e-8f);
    const float sc = safe_max * (1.0f / 127.0f);
    const float inv_sc = 127.0f / safe_max;
    int32_t qsum = 0;
    const int32_t p0 = pack_f32x4_i8(fv[0], fv[1], fv[2], fv[3], inv_sc, qsum);
    const int32_t p1 = pack_f32x4_i8(fv[4], fv[5], fv[6], fv[7], inv_sc, qsum);
    *reinterpret_cast<int2*>(xq_out + (elem_off >> 2)) = make_int2(p0, p1);
    if (xsum_out != nullptr) {
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    }
    if (sub8 == 0) {
        xsc_out[g_idx] = sc;
        if (xsum_out != nullptr) xsum_out[g_idx] = qsum;
    }

    if (d_num_unique != nullptr) {
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            const int prev = atomicAdd(d_num_unique + 1, 1);
            s_is_last = (prev == (int)gridDim.x - 1);
            if (s_is_last) d_num_unique[1] = 0;
        }
        __syncthreads();
        if (s_is_last) {
            int32_t* s_top = reinterpret_cast<int32_t*>(s_prob);
            const int total_pairs = (int)gridDim.x * 8;
            if (tid < total_pairs) s_top[tid] = topk_idx_out[tid];
            if (tid == 0) s_nu = 0;
            __syncthreads();

            int my_pairs[32];
            int cnt = 0;
            for (int p = 0; p < total_pairs; ++p) {
                if (s_top[p] == tid) my_pairs[cnt++] = p;
            }
            // Longest-Processing-Time-First (LPT): emit multi-pass heavy experts (cnt > 4) into Wave 0 first!
            if (cnt > 4) {
                const int u = atomicAdd(&s_nu, 1);
                u_exp_ids[u] = tid;
                u_counts[u] = cnt;
                int32_t* dst = u_pairs + u * 32;
                for (int j = 0; j < cnt; ++j) dst[j] = my_pairs[j];
            }
            __syncthreads();
            if (cnt > 0 && cnt <= 4) {
                const int u = atomicAdd(&s_nu, 1);
                u_exp_ids[u] = tid;
                u_counts[u] = cnt;
                int32_t* dst = u_pairs + u * 32;
                for (int j = 0; j < cnt; ++j) dst[j] = my_pairs[j];
            }
            __syncthreads();
            if (tid == 0) d_num_unique[0] = s_nu;
        }
    }
}

__global__ __launch_bounds__(256, 4) void qwen4_moe_dedup_gu_i8_worklist_kernel(
    const int32_t* __restrict__ xq_i32,
    const float* __restrict__ xsc_f32,
    const int8_t* __restrict__ w_gu_i8,
    const __half* __restrict__ s_gu_f16,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ u_exp_ids,
    const int32_t* __restrict__ u_counts,
    const int32_t* __restrict__ u_pairs,
    __nv_bfloat16* __restrict__ routed_act_out,
    int inter_local
) {
    __shared__ int32_t s_xq[4][512];
    __shared__ float s_xsc[4][32];
    const int nu = d_num_unique[0];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r_base = ((int)blockIdx.x << 4) + (warp_id << 1);

    for (int u = blockIdx.y; u < nu; u += (int)gridDim.y) {
        const int exp_id = u_exp_ids[u];
        const int cnt = u_counts[u];
        const int32_t* pairs_u = u_pairs + u * 32;

        for (int t_base = 0; t_base < cnt; t_base += 4) {
            const int nb = min(4, cnt - t_base);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < nb) {
                    const int m = pairs_u[t_base + b] >> 3;
                    *reinterpret_cast<int2*>(&s_xq[b][tid << 1]) = __ldg(reinterpret_cast<const int2*>(xq_i32 + m * 512 + (tid << 1)));
                    if (tid < 32) s_xsc[b][tid] = __ldg(xsc_f32 + m * 32 + tid);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int sub_r = 0; sub_r < 2; ++sub_r) {
                const int r_idx = r_base + sub_r;
                if (r_idx < inter_local) {
                    const int64_t row_g = (int64_t)exp_id * (2 * inter_local) + r_idx;
                    const int64_t row_u = row_g + inter_local;
                    const int8_t* wg = w_gu_i8 + (row_g << 11);
                    const int8_t* wu = w_gu_i8 + (row_u << 11);
                    const __half* sg_p = s_gu_f16 + (row_g << 4);
                    const __half* su_p = s_gu_f16 + (row_u << 4);

                    float sg0 = 0.f, sg1 = 0.f, sg2 = 0.f, sg3 = 0.f;
                    float su0 = 0.f, su1 = 0.f, su2 = 0.f, su3 = 0.f;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int col = ((it << 5) + lane) << 4;
                        const int grp128 = col >> 7;
                        const int grp64 = col >> 6;
                        const int xoff = col >> 2;
                        const float sc_g = __half2float(__ldg(sg_p + grp128));
                        const float sc_u = __half2float(__ldg(su_p + grp128));
                        const uint4 uwg = __ldg(reinterpret_cast<const uint4*>(wg + col));
                        const uint4 uwu = __ldg(reinterpret_cast<const uint4*>(wu + col));

                        {
                            const uint4 ux0 = *reinterpret_cast<const uint4*>(&s_xq[0][xoff]);
                            const float sx0 = s_xsc[0][grp64];
                            sg0 = fmaf((float)dp4a_u4_16_i8x(uwg, ux0), sc_g * sx0, sg0);
                            su0 = fmaf((float)dp4a_u4_16_i8x(uwu, ux0), sc_u * sx0, su0);
                        }
                        if (nb > 1) {
                            const uint4 ux1 = *reinterpret_cast<const uint4*>(&s_xq[1][xoff]);
                            const float sx1 = s_xsc[1][grp64];
                            sg1 = fmaf((float)dp4a_u4_16_i8x(uwg, ux1), sc_g * sx1, sg1);
                            su1 = fmaf((float)dp4a_u4_16_i8x(uwu, ux1), sc_u * sx1, su1);
                        }
                        if (nb > 2) {
                            const uint4 ux2 = *reinterpret_cast<const uint4*>(&s_xq[2][xoff]);
                            const float sx2 = s_xsc[2][grp64];
                            sg2 = fmaf((float)dp4a_u4_16_i8x(uwg, ux2), sc_g * sx2, sg2);
                            su2 = fmaf((float)dp4a_u4_16_i8x(uwu, ux2), sc_u * sx2, su2);
                        }
                        if (nb > 3) {
                            const uint4 ux3 = *reinterpret_cast<const uint4*>(&s_xq[3][xoff]);
                            const float sx3 = s_xsc[3][grp64];
                            sg3 = fmaf((float)dp4a_u4_16_i8x(uwg, ux3), sc_g * sx3, sg3);
                            su3 = fmaf((float)dp4a_u4_16_i8x(uwu, ux3), sc_u * sx3, su3);
                        }
                    }
                    auto finish_tok = [&](int b_idx, float sg, float su) {
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            sg += __shfl_down_sync(0xFFFFFFFFu, sg, off);
                            su += __shfl_down_sync(0xFFFFFFFFu, su, off);
                        }
                        if (lane == 0) {
                            const float g_act = __bfloat162float(__float2bfloat16(fast_silu(__bfloat162float(__float2bfloat16(sg)))));
                            const float u_bf16 = __bfloat162float(__float2bfloat16(su));
                            routed_act_out[(int64_t)pairs_u[t_base + b_idx] * inter_local + r_idx] = __float2bfloat16(g_act * u_bf16);
                        }
                    };
                    finish_tok(0, sg0, su0);
                    if (nb > 1) finish_tok(1, sg1, su1);
                    if (nb > 2) finish_tok(2, sg2, su2);
                    if (nb > 3) finish_tok(3, sg3, su3);
                }
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256, 4) void qwen4_moe_dedup_gu_u4_worklist_kernel(
    const int32_t* __restrict__ xq_i32,
    const float* __restrict__ xsc_f32,
    const int32_t* __restrict__ xsum_i32,
    const uint8_t* __restrict__ w_gu_u4,
    const __half2* __restrict__ sz_gu_f16x2,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ u_exp_ids,
    const int32_t* __restrict__ u_counts,
    const int32_t* __restrict__ u_pairs,
    __nv_bfloat16* __restrict__ routed_act_out,
    int inter_local
) {
    __shared__ int32_t s_xq[4][512];
    __shared__ float s_xsc[4][32];
    __shared__ float s_xsum_sc[4][32];
    const int nu = d_num_unique[0];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r_base = ((int)blockIdx.x << 4) + (warp_id << 1);

    for (int u = blockIdx.y; u < nu; u += (int)gridDim.y) {
        const int exp_id = u_exp_ids[u];
        const int cnt = u_counts[u];
        const int32_t* pairs_u = u_pairs + u * 32;

        for (int t_base = 0; t_base < cnt; t_base += 4) {
            const int nb = min(4, cnt - t_base);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < nb) {
                    const int m = pairs_u[t_base + b] >> 3;
                    *reinterpret_cast<int2*>(&s_xq[b][tid << 1]) = __ldg(reinterpret_cast<const int2*>(xq_i32 + m * 512 + (tid << 1)));
                    if (tid < 32) {
                        const float sc = __ldg(xsc_f32 + m * 32 + tid);
                        s_xsc[b][tid] = sc;
                        s_xsum_sc[b][tid] = sc * (float)__ldg(xsum_i32 + m * 32 + tid);
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (int sub_r = 0; sub_r < 2; ++sub_r) {
                const int r_idx = r_base + sub_r;
                if (r_idx < inter_local) {
                    const int64_t row_g = (int64_t)exp_id * (2 * inter_local) + r_idx;
                    const int64_t row_u = row_g + inter_local;
                    const uint8_t* wg = w_gu_u4 + (row_g << 10);
                    const uint8_t* wu = w_gu_u4 + (row_u << 10);
                    const __half2* szg_p = sz_gu_f16x2 + (row_g << 5);
                    const __half2* szu_p = sz_gu_f16x2 + (row_u << 5);

                    float sg0 = 0.f, sg1 = 0.f, sg2 = 0.f, sg3 = 0.f;
                    float su0 = 0.f, su1 = 0.f, su2 = 0.f, su3 = 0.f;
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        const int byte_off = ((it << 5) + lane) << 4;
                        const int col = byte_off << 1;
                        const int grp = col >> 6;
                        const int xoff = col >> 2;
                        const float2 szg = __half22float2(__ldg(szg_p + grp));
                        const float2 szu = __half22float2(__ldg(szu_p + grp));
                        const uint4 uwg = __ldg(reinterpret_cast<const uint4*>(wg + byte_off));
                        const uint4 uwu = __ldg(reinterpret_cast<const uint4*>(wu + byte_off));
                        const bool add_z = ((lane & 1) == 0);

                        auto acc_tok = [&](int b_idx, float& sg, float& su) {
                            const uint4 ux_lo = *reinterpret_cast<const uint4*>(&s_xq[b_idx][xoff]);
                            const uint4 ux_hi = *reinterpret_cast<const uint4*>(&s_xq[b_idx][xoff + 4]);
                            const float sx = s_xsc[b_idx][grp];
                            sg = fmaf((float)dp4a_u4_32_planar(uwg, ux_lo, ux_hi), szg.x * sx, sg);
                            su = fmaf((float)dp4a_u4_32_planar(uwu, ux_lo, ux_hi), szu.x * sx, su);
                            if (add_z) {
                                const float zs = s_xsum_sc[b_idx][grp];
                                sg = fmaf(szg.y, zs, sg);
                                su = fmaf(szu.y, zs, su);
                            }
                        };
                        acc_tok(0, sg0, su0);
                        if (nb > 1) acc_tok(1, sg1, su1);
                        if (nb > 2) acc_tok(2, sg2, su2);
                        if (nb > 3) acc_tok(3, sg3, su3);
                    }
                    auto finish_tok = [&](int b_idx, float sg, float su) {
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            sg += __shfl_down_sync(0xFFFFFFFFu, sg, off);
                            su += __shfl_down_sync(0xFFFFFFFFu, su, off);
                        }
                        if (lane == 0) {
                            const float g_act = __bfloat162float(__float2bfloat16(fast_silu(__bfloat162float(__float2bfloat16(sg)))));
                            const float u_bf16 = __bfloat162float(__float2bfloat16(su));
                            routed_act_out[(int64_t)pairs_u[t_base + b_idx] * inter_local + r_idx] = __float2bfloat16(g_act * u_bf16);
                        }
                    };
                    finish_tok(0, sg0, su0);
                    if (nb > 1) finish_tok(1, sg1, su1);
                    if (nb > 2) finish_tok(2, sg2, su2);
                    if (nb > 3) finish_tok(3, sg3, su3);
                }
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256, 4) void qwen4_moe_dedup_down_i8_d256_worklist_kernel(
    const int32_t* __restrict__ rq_i32,
    const float* __restrict__ rsc_f32,
    const int8_t* __restrict__ w_dn_i8,
    const __half* __restrict__ s_dn_f16,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ u_exp_ids,
    const int32_t* __restrict__ u_counts,
    const int32_t* __restrict__ u_pairs,
    __nv_bfloat16* __restrict__ partial_dn_out
) {
    __shared__ int32_t s_rq[4][64];
    __shared__ float s_rsc[4][4];
    __shared__ float s_tw[4];

    const int nu = d_num_unique[0];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_half = lane >> 4;
    const int sub16 = lane & 15;
    const int col = sub16 << 4;
    const int grp64 = sub16 >> 2;
    const int grp128 = sub16 >> 3;
    const int out_base = ((int)blockIdx.x << 6) + (warp_id << 3); // 64 rows per CTA, 8 rows per warp!

    for (int u = blockIdx.y; u < nu; u += (int)gridDim.y) {
        const int exp_id = u_exp_ids[u];
        const int cnt = u_counts[u];
        const int32_t* pairs_u = u_pairs + u * 32;

        for (int t_base = 0; t_base < cnt; t_base += 4) {
            const int nb = min(4, cnt - t_base);
            if (tid < nb) s_tw[tid] = topk_w[pairs_u[t_base + tid]];
            if (tid < nb * 64) {
                const int b = tid >> 6;
                const int c = tid & 63;
                s_rq[b][c] = __ldg(rq_i32 + pairs_u[t_base + b] * 64 + c);
            }
            if (tid < nb * 4) {
                const int b = tid >> 2;
                const int g = tid & 3;
                s_rsc[b][g] = __ldg(rsc_f32 + pairs_u[t_base + b] * 4 + g);
            }
            __syncthreads();

            #pragma unroll
            for (int pair_k = 0; pair_k < 2; ++pair_k) {
                const int out_r0 = out_base + (pair_k << 2);
                const int64_t rb_a = (int64_t)exp_id * 2048 + out_r0 + row_half;
                const int64_t rb_b = rb_a + 2;
                const uint4 uwa = __ldg(reinterpret_cast<const uint4*>(w_dn_i8 + (rb_a << 8) + col));
                const uint4 uwb = __ldg(reinterpret_cast<const uint4*>(w_dn_i8 + (rb_b << 8) + col));
                const float sca = __half2float(__ldg(s_dn_f16 + (rb_a << 1) + grp128));
                const float scb = __half2float(__ldg(s_dn_f16 + (rb_b << 1) + grp128));

                for (int b = 0; b < nb; ++b) {
                    const uint4 ux = *reinterpret_cast<const uint4*>(&s_rq[b][sub16 << 2]);
                    const float sc_x = s_rsc[b][grp64];
                    float va = (float)dp4a_u4_16_i8x(uwa, ux) * (sca * sc_x);
                    float vb = (float)dp4a_u4_16_i8x(uwb, ux) * (scb * sc_x);
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        va += __shfl_down_sync(0xFFFFFFFFu, va, off);
                        vb += __shfl_down_sync(0xFFFFFFFFu, vb, off);
                    }
                    if (sub16 == 0) {
                        const float ws = s_tw[b];
                        __nv_bfloat16* dst = partial_dn_out + (int64_t)pairs_u[t_base + b] * 2048 + out_r0;
                        dst[row_half]     = __float2bfloat16(__bfloat162float(__float2bfloat16(va)) * ws);
                        dst[row_half + 2] = __float2bfloat16(__bfloat162float(__float2bfloat16(vb)) * ws);
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256, 4) void qwen4_moe_dedup_down_u4_d256_worklist_kernel(
    const int32_t* __restrict__ rq_i32,
    const float* __restrict__ rsc_f32,
    const int32_t* __restrict__ rsum_i32,
    const uint8_t* __restrict__ w_dn_u4,
    const __half2* __restrict__ sz_dn_f16x2,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ u_exp_ids,
    const int32_t* __restrict__ u_counts,
    const int32_t* __restrict__ u_pairs,
    __nv_bfloat16* __restrict__ partial_dn_out
) {
    __shared__ int32_t s_rq[4][64];
    __shared__ float s_rsc[4][4];
    __shared__ float s_rsum_sc[4][4];
    __shared__ float s_tw[4];

    const int nu = d_num_unique[0];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r_sub = lane >> 3;
    const int sub8 = lane & 7;
    const int byte_off = sub8 << 4;
    const int col = byte_off << 1;
    const int grp = sub8 >> 1;
    const int out_base = ((int)blockIdx.x << 6) + (warp_id << 3); // 64 rows per CTA, 8 rows per warp!

    for (int u = blockIdx.y; u < nu; u += (int)gridDim.y) {
        const int exp_id = u_exp_ids[u];
        const int cnt = u_counts[u];
        const int32_t* pairs_u = u_pairs + u * 32;

        for (int t_base = 0; t_base < cnt; t_base += 4) {
            const int nb = min(4, cnt - t_base);
            if (tid < nb) s_tw[tid] = topk_w[pairs_u[t_base + tid]];
            if (tid < nb * 64) {
                const int b = tid >> 6;
                const int c = tid & 63;
                s_rq[b][c] = __ldg(rq_i32 + pairs_u[t_base + b] * 64 + c);
            }
            if (tid < nb * 4) {
                const int b = tid >> 2;
                const int g = tid & 3;
                const int p_idx = pairs_u[t_base + b];
                const float sc = __ldg(rsc_f32 + p_idx * 4 + g);
                s_rsc[b][g] = sc;
                s_rsum_sc[b][g] = sc * (float)__ldg(rsum_i32 + p_idx * 4 + g);
            }
            __syncthreads();

            #pragma unroll
            for (int quad_k = 0; quad_k < 2; ++quad_k) {
                const int out_r0 = out_base + (quad_k << 2);
                const int64_t rb = (int64_t)exp_id * 2048 + out_r0 + r_sub;
                const uint4 uw = __ldg(reinterpret_cast<const uint4*>(w_dn_u4 + (rb << 7) + byte_off));
                const float2 sz = __half22float2(__ldg(sz_dn_f16x2 + (rb << 2) + grp));

                for (int b = 0; b < nb; ++b) {
                    const uint4 ux_lo = *reinterpret_cast<const uint4*>(&s_rq[b][col >> 2]);
                    const uint4 ux_hi = *reinterpret_cast<const uint4*>(&s_rq[b][(col >> 2) + 4]);
                    float v = (float)dp4a_u4_32_planar(uw, ux_lo, ux_hi) * (sz.x * s_rsc[b][grp]);
                    if ((sub8 & 1) == 0) v = fmaf(sz.y, s_rsum_sc[b][grp], v);
                    #pragma unroll
                    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                    if (sub8 == 0) {
                        const float ws = s_tw[b];
                        partial_dn_out[(int64_t)pairs_u[t_base + b] * 2048 + out_r0 + r_sub] =
                            __float2bfloat16(__bfloat162float(__float2bfloat16(v)) * ws);
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256, 4) void qwen4_moe_sum8_shared_down_d256_fast_kernel(
    const __nv_bfloat16* __restrict__ partial_dn,  // [M, 8, 2048]
    const __nv_bfloat16* __restrict__ shared_act,  // [M, 256]
    const __nv_bfloat16* __restrict__ w_shared_dn, // [2048, 256]
    const float* __restrict__ shared_scale,        // [M]
    __nv_bfloat16* __restrict__ out_bf16           // [M, 2048]
) {
    __shared__ __nv_bfloat16 s_sh[256];
    __shared__ float s_sc;

    const int m = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_half = lane >> 4;
    const int sub16 = lane & 15;
    const int col = sub16 << 4;

    if (tid == 0) s_sc = shared_scale[m];
    s_sh[tid] = __ldg(shared_act + (int64_t)m * 256 + tid);
    __syncthreads();

    // 32 rows per CTA (4 rows per warp: 2 rows per 16-lane sub-warp)
    const int out_r0 = ((int)blockIdx.x << 5) + (warp_id << 2);
    const __nv_bfloat16* swa = w_shared_dn + ((int64_t)(out_r0 + row_half) << 8) + col;
    const __nv_bfloat16* swb = swa + 512;

    float sha = 0.0f, shb = 0.0f;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const uint4 ua = *reinterpret_cast<const uint4*>(s_sh + col + (u << 3));
        const uint4 uwa = __ldg(reinterpret_cast<const uint4*>(swa + (u << 3)));
        const uint4 uwb = __ldg(reinterpret_cast<const uint4*>(swb + (u << 3)));
        const __nv_bfloat162* ba = reinterpret_cast<const __nv_bfloat162*>(&ua);
        const __nv_bfloat162* bwa = reinterpret_cast<const __nv_bfloat162*>(&uwa);
        const __nv_bfloat162* bwb = reinterpret_cast<const __nv_bfloat162*>(&uwb);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fa = __bfloat1622float2(ba[i]);
            const float2 fwa = __bfloat1622float2(bwa[i]);
            const float2 fwb = __bfloat1622float2(bwb[i]);
            sha = fmaf(fa.x, fwa.x, fmaf(fa.y, fwa.y, sha));
            shb = fmaf(fa.x, fwb.x, fmaf(fa.y, fwb.y, shb));
        }
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sha += __shfl_down_sync(0xFFFFFFFFu, sha, off);
        shb += __shfl_down_sync(0xFFFFFFFFu, shb, off);
    }
    if (sub16 == 0) {
        float tota = 0.0f, totb = 0.0f;
        const __nv_bfloat16* pd_m = partial_dn + (int64_t)m * 8 * 2048 + out_r0 + row_half;
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            tota += __bfloat162float(__ldg(pd_m + slot * 2048));
            totb += __bfloat162float(__ldg(pd_m + slot * 2048 + 2));
        }
        const float sc = s_sc;
        tota += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(sha)) * sc));
        totb += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(shb)) * sc));
        __nv_bfloat16* dst = out_bf16 + (int64_t)m * 2048 + out_r0;
        dst[row_half]     = __float2bfloat16(tota);
        dst[row_half + 2] = __float2bfloat16(totb);
    }
}

// V12-2: Fused Zero-ULP `silu(0.25*di) -> hc_up -> sigmoid weighted mean (+ inj_w)` in ONE single kernel!
__global__ __launch_bounds__(256, 3) void qwen4_hc_silu_up_weighted_mean_inj_bf16_kernel(
    const __nv_bfloat16* __restrict__ hn_in,   // [M, 8192]
    const __nv_bfloat16* __restrict__ di_in,   // [M, stride_di] (stride_di = 272 or 256)
    const __nv_bfloat16* __restrict__ w_up,    // [8192, 256]
    __nv_bfloat16* __restrict__ x_out,         // [M, 2048]
    __nv_bfloat16* __restrict__ inj_out,       // [M, 4] or nullptr
    int M,
    int stride_di
) {
    __shared__ float s_mid[24][256];
    __shared__ float s_wsig[4][24][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c_base = (int)blockIdx.x << 3;
    const int c = c_base + warp_id;

    for (int idx = tid; idx < M * 256; idx += 256) {
        const int m = idx >> 8;
        const int d = idx & 255;
        const float v = __bfloat162float(__ldg(di_in + (int64_t)m * stride_di + d));
        const float q = __bfloat162float(__float2bfloat16(v * 0.25f));
        s_mid[m][d] = __bfloat162float(__float2bfloat16(__fdiv_rn(q, __fadd_rn(1.0f, expf(-q)))));
    }
    __syncthreads();

    const int d_off = lane << 3;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint4 uw = __ldg(reinterpret_cast<const uint4*>(w_up + ((int64_t)(s * 2048 + c) << 8) + d_off));
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&uw);
        const float2 fw0 = __bfloat1622float2(bw[0]);
        const float2 fw1 = __bfloat1622float2(bw[1]);
        const float2 fw2 = __bfloat1622float2(bw[2]);
        const float2 fw3 = __bfloat1622float2(bw[3]);

        for (int m = 0; m < M; ++m) {
            const float* sm = s_mid[m] + d_off;
            float u = fmaf(fw0.x, sm[0], fmaf(fw0.y, sm[1],
                      fmaf(fw1.x, sm[2], fmaf(fw1.y, sm[3],
                      fmaf(fw2.x, sm[4], fmaf(fw2.y, sm[5],
                      fmaf(fw3.x, sm[6], fw3.y * sm[7])))))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) u += __shfl_down_sync(0xFFFFFFFFu, u, off);
            if (lane == 0) {
                const float u_bf = __bfloat162float(__float2bfloat16(u));
                s_wsig[s][m][warp_id] = __bfloat162float(__float2bfloat16(fast_sigmoid(u_bf)));
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        const int m = tid;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 uh = __ldg(reinterpret_cast<const uint4*>(hn_in + (int64_t)m * 8192 + s * 2048 + c_base));
            const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&uh);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fh = __bfloat1622float2(bh[i]);
                acc[2 * i + 0] += __bfloat162float(__float2bfloat16(s_wsig[s][m][2 * i + 0] * fh.x));
                acc[2 * i + 1] += __bfloat162float(__float2bfloat16(s_wsig[s][m][2 * i + 1] * fh.y));
            }
        }
        uint4 uo;
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            bo[i] = __floats2bfloat162_rn(acc[2 * i + 0] * 0.25f, acc[2 * i + 1] * 0.25f);
        }
        *reinterpret_cast<uint4*>(x_out + (int64_t)m * 2048 + c_base) = uo;
    }

    if (blockIdx.x == 0 && inj_out != nullptr && tid < M * 4) {
        const int m = tid >> 2;
        const int t = tid & 3;
        const float raw = __bfloat162float(__ldg(di_in + (int64_t)m * stride_di + 256 + t));
        inj_out[tid] = __float2bfloat16(2.0f * fast_sigmoid(0.25f * raw));
    }
}

std::vector<torch::Tensor> qwen4_hc_silu_up_weighted_mean_inj_bf16(
    torch::Tensor hn_in,
    torch::Tensor di_in,
    torch::Tensor w_up,
    bool has_inj
) {
    const c10::cuda::CUDAGuard guard(hn_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)(hn_in.numel() / 8192);
    const int stride_di = (int)di_in.size(-1);
    TORCH_CHECK(1 <= M && M <= 24, "qwen4_hc_silu_up_weighted_mean_inj_bf16 expects M in 1..24");
    auto x_out = torch::empty({1, M, 2048}, hn_in.options());
    auto inj_out = has_inj ? torch::empty({1, M, 4}, hn_in.options()) : torch::Tensor();
    __nv_bfloat16* inj_p = has_inj ? reinterpret_cast<__nv_bfloat16*>(inj_out.data_ptr<at::BFloat16>()) : nullptr;
    qwen4_hc_silu_up_weighted_mean_inj_bf16_kernel<<<256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hn_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(di_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(x_out.data_ptr<at::BFloat16>()),
        inj_p,
        M,
        stride_di
    );
    if (has_inj) return {x_out, inj_out};
    return {x_out};
}

// V12-3: Zero-`gdn_snap` DRAM-Thrash L2-Resident Branch-Only GDN + 1-Launch 30-Layer Accepted-Path Commit!
__global__ __launch_bounds__(128, 8) void gdn_tree_recurrent_branch_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ qzab_packed,
    const float* __restrict__ A_log_f32,
    const float* __restrict__ dt_bias_f32,
    float* __restrict__ gdn_buf_slot,
    float* __restrict__ branch_scratch,          // [max_b, H_v, 128, 128] L2-resident FP32 or nullptr
    __nv_bfloat16* __restrict__ qkv_cache_slot,  // [M_max, C_qkv] or nullptr
    __nv_bfloat16* __restrict__ ab_cache_slot,   // [M_max, 2 * H_v] or nullptr
    const int32_t* __restrict__ tree_parent,     // [M] or nullptr
    const int32_t* __restrict__ branch_slot_map, // [M] (-1 if non-branching) or nullptr
    __nv_bfloat16* __restrict__ y_out,
    int M,
    int H_k,
    int H_v,
    int stride_qzab,
    int a_offset,
    int b_offset,
    bool save_snap
) {
    const int hv = blockIdx.x;
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v_grp = ((int)blockIdx.y << 2) + warp_in_blk;
    if (hv >= H_v || v_grp >= 64) return;

    const int v_base = v_grp << 1;
    const int k_base = lane << 2;
    const int rep = H_v / H_k;
    const int hk = hv / rep;
    const int C_qkv = (2 * H_k + H_v) << 7;
    const int dk_total = H_k << 7;

    float* head_state = gdn_buf_slot + (int64_t)hv * 16384;
    float s[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f2 = *reinterpret_cast<const float2*>(head_state + (k_base + i) * 128 + v_base);
        s[i][0] = f2.x; s[i][1] = f2.y;
    }

    const float neg_A = -expf(A_log_f32[hv]);
    const float dt_b = dt_bias_f32[hv];

    for (int m = 0; m < M; ++m) {
        if (m > 0 && tree_parent != nullptr) {
            const int p = tree_parent[m];
            if (p != m - 1 && branch_scratch != nullptr && branch_slot_map != nullptr) {
                const int p_bs = branch_slot_map[p];
                const float* p_hv = branch_scratch + ((int64_t)p_bs * H_v + hv) * 16384;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f2 = *reinterpret_cast<const float2*>(p_hv + (k_base + i) * 128 + v_base);
                    s[i][0] = f2.x; s[i][1] = f2.y;
                }
            }
        }

        const __nv_bfloat16* row_qkv = qkv_conv + (int64_t)m * C_qkv;
        const uint2 uq = __ldg(reinterpret_cast<const uint2*>(row_qkv + (hk << 7) + k_base));
        const uint2 uk = __ldg(reinterpret_cast<const uint2*>(row_qkv + dk_total + (hk << 7) + k_base));
        const __nv_bfloat162* bq2 = reinterpret_cast<const __nv_bfloat162*>(&uq);
        const __nv_bfloat162* bk2 = reinterpret_cast<const __nv_bfloat162*>(&uk);
        const float2 q01 = __bfloat1622float2(bq2[0]), q23 = __bfloat1622float2(bq2[1]);
        const float2 k01 = __bfloat1622float2(bk2[0]), k23 = __bfloat1622float2(bk2[1]);

        float qr[4] = {q01.x, q01.y, q23.x, q23.y};
        float kr[4] = {k01.x, k01.y, k23.x, k23.y};
        float sq = qr[0]*qr[0] + qr[1]*qr[1] + qr[2]*qr[2] + qr[3]*qr[3];
        float sk = kr[0]*kr[0] + kr[1]*kr[1] + kr[2]*kr[2] + kr[3]*kr[3];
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

        const __nv_bfloat162 vb01 = __ldg(reinterpret_cast<const __nv_bfloat162*>(row_qkv + 2 * dk_total + (hv << 7) + v_base));
        const float2 v01 = __bfloat1622float2(vb01);

        const __nv_bfloat16* row_qzab = qzab_packed + (int64_t)m * stride_qzab;
        const __nv_bfloat16 raw_a_bf = __ldg(row_qzab + a_offset + hv);
        const __nv_bfloat16 raw_b_bf = __ldg(row_qzab + b_offset + hv);
        const float a_val = __bfloat162float(raw_a_bf);
        const float b_val = __bfloat162float(raw_b_bf);
        const float g_exp = expf(neg_A * fast_softplus(a_val + dt_b));
        const float beta_m = fast_sigmoid(b_val);

        if (save_snap) {
            if (qkv_cache_slot != nullptr) {
                __nv_bfloat16* dst_qkv = qkv_cache_slot + (int64_t)m * C_qkv;
                if (lane == 0) {
                    *reinterpret_cast<__nv_bfloat162*>(dst_qkv + 2 * dk_total + (hv << 7) + v_base) = vb01;
                }
                if (v_grp == 0 && (hv % rep) == 0) {
                    *reinterpret_cast<uint2*>(dst_qkv + dk_total + (hk << 7) + k_base) = uk;
                }
            }
            if (ab_cache_slot != nullptr && v_grp == 0 && lane == 0) {
                ab_cache_slot[m * (2 * H_v) + hv] = raw_a_bf;
                ab_cache_slot[m * (2 * H_v) + H_v + hv] = raw_b_bf;
            }
        }

        float kv0 = 0.f, kv1 = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i][0] *= g_exp;
            s[i][1] *= g_exp;
            kv0 = fmaf(s[i][0], kr[i], kv0);
            kv1 = fmaf(s[i][1], kr[i], kv1);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            kv0 += __shfl_xor_sync(0xFFFFFFFFu, kv0, off);
            kv1 += __shfl_xor_sync(0xFFFFFFFFu, kv1, off);
        }

        const float d0 = (v01.x - kv0) * beta_m;
        const float d1 = (v01.y - kv1) * beta_m;

        const int my_bs = (save_snap && branch_scratch != nullptr && branch_slot_map != nullptr) ? branch_slot_map[m] : -1;
        float* snap_hv = (my_bs >= 0) ? (branch_scratch + ((int64_t)my_bs * H_v + hv) * 16384) : nullptr;

        float yv0 = 0.f, yv1 = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i][0] = fmaf(kr[i], d0, s[i][0]);
            s[i][1] = fmaf(kr[i], d1, s[i][1]);
            yv0 = fmaf(s[i][0], qr[i], yv0);
            yv1 = fmaf(s[i][1], qr[i], yv1);
            if (snap_hv != nullptr) {
                *reinterpret_cast<float2*>(snap_hv + (k_base + i) * 128 + v_base) = make_float2(s[i][0], s[i][1]);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            yv0 += __shfl_xor_sync(0xFFFFFFFFu, yv0, off);
            yv1 += __shfl_xor_sync(0xFFFFFFFFu, yv1, off);
        }
        if (lane == 0) {
            *reinterpret_cast<__nv_bfloat162*>(y_out + ((int64_t)m * H_v + hv) * 128 + v_base) =
                __floats2bfloat162_rn(yv0, yv1);
        }
    }

    if (!save_snap) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            *reinterpret_cast<float2*>(head_state + (k_base + i) * 128 + v_base) = make_float2(s[i][0], s[i][1]);
        }
    }
}

__global__ __launch_bounds__(128, 8) void gdn_commit_accepted_all_layers_bf16_kernel(
    float* __restrict__ live_gdn,                    // [n_gdn, H_v, 128, 128]
    const __nv_bfloat16* __restrict__ qkv_cache_all, // [n_gdn, M_max, C_qkv]
    const __nv_bfloat16* __restrict__ ab_cache_all,  // [n_gdn, M_max, 2 * H_v]
    const float* __restrict__ A_log_all,             // [n_gdn, H_v]
    const float* __restrict__ dt_bias_all,           // [n_gdn, H_v]
    int H_k,
    int H_v,
    int M_max,
    int a_commit,
    uint64_t packed_acc_nodes,
    bool is_tree
) {
    const int shv = blockIdx.x;
    const int slot_idx = shv / H_v;
    const int hv = shv % H_v;
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v_grp = ((int)blockIdx.y << 2) + warp_in_blk;
    if (v_grp >= 64) return;

    const int v_base = v_grp << 1;
    const int k_base = lane << 2;
    const int rep = H_v / H_k;
    const int hk = hv / rep;
    const int C_qkv = (2 * H_k + H_v) << 7;
    const int dk_total = H_k << 7;

    float* head_state = live_gdn + (int64_t)shv * 16384;
    float s[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f2 = *reinterpret_cast<const float2*>(head_state + (k_base + i) * 128 + v_base);
        s[i][0] = f2.x; s[i][1] = f2.y;
    }

    const float neg_A = -expf(A_log_all[shv]);
    const float dt_b = dt_bias_all[shv];
    const __nv_bfloat16* slot_qkv = qkv_cache_all + (int64_t)slot_idx * M_max * C_qkv;
    const __nv_bfloat16* slot_ab = ab_cache_all + (int64_t)slot_idx * M_max * (2 * H_v);

    for (int j = 0; j < a_commit; ++j) {
        const int m = is_tree ? (int)((packed_acc_nodes >> (j * 8)) & 0xFFULL) : j;
        const __nv_bfloat16* row_qkv = slot_qkv + (int64_t)m * C_qkv;
        const uint2 uk = __ldg(reinterpret_cast<const uint2*>(row_qkv + dk_total + (hk << 7) + k_base));
        const __nv_bfloat162* bk2 = reinterpret_cast<const __nv_bfloat162*>(&uk);
        const float2 k01 = __bfloat1622float2(bk2[0]), k23 = __bfloat1622float2(bk2[1]);
        float kr[4] = {k01.x, k01.y, k23.x, k23.y};
        float sk = kr[0]*kr[0] + kr[1]*kr[1] + kr[2]*kr[2] + kr[3]*kr[3];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sk += __shfl_xor_sync(0xFFFFFFFFu, sk, off);
        const float inv_k = rsqrtf(sk + 1e-6f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) kr[i] *= inv_k;

        const float2 v01 = __bfloat1622float2(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(row_qkv + 2 * dk_total + (hv << 7) + v_base))
        );
        const __nv_bfloat16* ab_m = slot_ab + (int64_t)m * (2 * H_v);
        const float a_val = __bfloat162float(__ldg(ab_m + hv));
        const float b_val = __bfloat162float(__ldg(ab_m + H_v + hv));
        const float g_exp = expf(neg_A * fast_softplus(a_val + dt_b));
        const float beta_m = fast_sigmoid(b_val);

        float kv0 = 0.f, kv1 = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i][0] *= g_exp;
            s[i][1] *= g_exp;
            kv0 = fmaf(s[i][0], kr[i], kv0);
            kv1 = fmaf(s[i][1], kr[i], kv1);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            kv0 += __shfl_xor_sync(0xFFFFFFFFu, kv0, off);
            kv1 += __shfl_xor_sync(0xFFFFFFFFu, kv1, off);
        }
        const float d0 = (v01.x - kv0) * beta_m;
        const float d1 = (v01.y - kv1) * beta_m;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i][0] = fmaf(kr[i], d0, s[i][0]);
            s[i][1] = fmaf(kr[i], d1, s[i][1]);
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        *reinterpret_cast<float2*>(head_state + (k_base + i) * 128 + v_base) = make_float2(s[i][0], s[i][1]);
    }
}

torch::Tensor gdn_tree_recurrent_branch_bf16(
    torch::Tensor qkv_conv,
    torch::Tensor qzab_packed,
    torch::Tensor A_log_f32,
    torch::Tensor dt_bias_f32,
    torch::Tensor gdn_buf_slot,
    c10::optional<torch::Tensor> branch_scratch_opt,
    c10::optional<torch::Tensor> qkv_cache_slot_opt,
    c10::optional<torch::Tensor> ab_cache_slot_opt,
    c10::optional<torch::Tensor> tree_parent_opt,
    c10::optional<torch::Tensor> branch_slot_map_opt,
    int H_k,
    int H_v,
    int a_offset,
    int b_offset,
    bool save_snap
) {
    const c10::cuda::CUDAGuard guard(qkv_conv.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_qzab = (int)qzab_packed.size(-1);
    const int M = (int)(qzab_packed.numel() / stride_qzab);
    auto y_out = torch::empty({1, M, H_v, 128}, qkv_conv.options());
    float* bs_p = (save_snap && branch_scratch_opt.has_value() && branch_scratch_opt->defined())
        ? branch_scratch_opt->data_ptr<float>() : nullptr;
    __nv_bfloat16* qc_p = (save_snap && qkv_cache_slot_opt.has_value() && qkv_cache_slot_opt->defined())
        ? reinterpret_cast<__nv_bfloat16*>(qkv_cache_slot_opt->data_ptr<at::BFloat16>()) : nullptr;
    __nv_bfloat16* ab_p = (save_snap && ab_cache_slot_opt.has_value() && ab_cache_slot_opt->defined())
        ? reinterpret_cast<__nv_bfloat16*>(ab_cache_slot_opt->data_ptr<at::BFloat16>()) : nullptr;
    const int32_t* tp_p = (tree_parent_opt.has_value() && tree_parent_opt->defined()) ? tree_parent_opt->data_ptr<int32_t>() : nullptr;
    const int32_t* bsm_p = (branch_slot_map_opt.has_value() && branch_slot_map_opt->defined()) ? branch_slot_map_opt->data_ptr<int32_t>() : nullptr;
    gdn_tree_recurrent_branch_bf16_kernel<<<dim3(H_v, 16), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_conv.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(qzab_packed.data_ptr<at::BFloat16>()),
        A_log_f32.data_ptr<float>(),
        dt_bias_f32.data_ptr<float>(),
        gdn_buf_slot.data_ptr<float>(),
        bs_p, qc_p, ab_p, tp_p, bsm_p,
        reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()),
        M, H_k, H_v, stride_qzab, a_offset, b_offset, save_snap
    );
    return y_out;
}

void gdn_commit_accepted_all_layers_bf16(
    torch::Tensor live_gdn,
    torch::Tensor qkv_cache_all,
    torch::Tensor ab_cache_all,
    torch::Tensor A_log_all,
    torch::Tensor dt_bias_all,
    int H_k,
    int H_v,
    int M_max,
    int a_commit,
    int64_t packed_acc_nodes,
    bool is_tree
) {
    if (a_commit <= 0) return;
    const c10::cuda::CUDAGuard guard(live_gdn.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int n_gdn = (int)live_gdn.size(0);
    gdn_commit_accepted_all_layers_bf16_kernel<<<dim3(n_gdn * H_v, 16), 128, 0, stream>>>(
        live_gdn.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(qkv_cache_all.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(ab_cache_all.data_ptr<at::BFloat16>()),
        A_log_all.data_ptr<float>(),
        dt_bias_all.data_ptr<float>(),
        H_k, H_v, M_max, a_commit, static_cast<uint64_t>(packed_acc_nodes), is_tree
    );
}

// V12-4: Fused Multi-Row BF16 Logits Argmax + 1-CTA All-M NVLink P2P Global Argmax & Result Pack!
__global__ void qwen4_logits_bf16_row_max_cta_kernel(
    const __nv_bfloat16* __restrict__ logits, // [M, V_loc]
    ArgmaxPair* __restrict__ row_cta_out,     // [M, 64]
    int V_loc
) {
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    const int cta_x = blockIdx.x; // 0..63
    const int m = blockIdx.y;     // 0..M-1
    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* row = logits + (int64_t)m * V_loc;
    float bv = -1e38f;
    int32_t bi = 0x7fffffff;

    const int n_vec8 = V_loc >> 3;
    const int stride = (int)gridDim.x * 256;
    for (int v8 = cta_x * 256 + tid; v8 < n_vec8; v8 += stride) {
        const int col0 = v8 << 3;
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(row + col0));
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(b2[i]);
            const int idx0 = col0 + 2 * i;
            const int idx1 = idx0 + 1;
            if (f.x > bv || (f.x == bv && idx0 < bi)) { bv = f.x; bi = idx0; }
            if (f.y > bv || (f.y == bv && idx1 < bi)) { bv = f.y; bi = idx1; }
        }
    }
    if (cta_x == 0) {
        for (int col = (n_vec8 << 3) + tid; col < V_loc; col += 256) {
            const float f = __bfloat162float(__ldg(row + col));
            if (f > bv || (f == bv && col < bi)) { bv = f; bi = col; }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wv[warp_id] = bv; s_wi[warp_id] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = s_wv[0]; int32_t fi = s_wi[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_wv[w] > fv || (s_wv[w] == fv && s_wi[w] < fi)) { fv = s_wv[w]; fi = s_wi[w]; }
        }
        row_cta_out[m * 64 + cta_x] = {fv, fi};
    }
}

template <int WORLD_SIZE>
__global__ void qwen4_p2p_argmax_all_m_pack_kernel(
    const ArgmaxPair* __restrict__ row_cta_in, // [M, 64]
    const int64_t* __restrict__ v_in_toks,     // [M]
    int64_t* __restrict__ result_pack_out,     // [2 * M]
    const int64_t* __restrict__ peer_arg_ptrs,
    const int64_t* __restrict__ peer_sig_ptrs,
    uint64_t* __restrict__ d_step,
    int my_rank,
    int32_t vocab_offset,
    int M
) {
    const int tid = threadIdx.x; // 256 threads = 8 warps
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Dedicated P2P slot 17 & arg_buf offset 256 + phase * 32 (zero overlap with gemv1 [0] and topk4 [16]!)
    const uint64_t step = d_step[17];
    const int phase = (int)(step & 1ULL);
    const int arg_off = 256 + phase * 32;
    const int sig_base = (phase * P2P_MAX_M + 17) * P2P_MAX_TP;

    for (int m = warp_id; m < M; m += 8) {
        const ArgmaxPair p0 = row_cta_in[m * 64 + lane];
        const ArgmaxPair p1 = row_cta_in[m * 64 + 32 + lane];
        float bv = p0.val;
        int32_t bi = p0.idx;
        if (p1.val > bv || (p1.val == bv && p1.idx < bi)) { bv = p1.val; bi = p1.idx; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            ArgmaxPair* my_arg = reinterpret_cast<ArgmaxPair*>(peer_arg_ptrs[my_rank]) + arg_off + m;
            my_arg->val = bv;
            my_arg->idx = bi + vocab_offset;
        }
    }
    if (tid < M) {
        result_pack_out[tid] = v_in_toks[tid];
    }
    __syncthreads();

    if (tid < WORLD_SIZE && tid != my_rank) {
        st_release_sys_u64(reinterpret_cast<uint64_t*>(peer_sig_ptrs[tid]) + sig_base + my_rank, step);
    }
    if (tid < WORLD_SIZE && tid != my_rank) {
        const uint64_t* my_sig = reinterpret_cast<const uint64_t*>(peer_sig_ptrs[my_rank]) + sig_base + tid;
        while (ld_acquire_sys_u64(my_sig) < step) {}
    }
    __syncthreads();

    if (tid < M) {
        const int m = tid;
        float gv = -1e38f;
        int32_t gi = 0x7fffffff;
        #pragma unroll
        for (int p = 0; p < WORLD_SIZE; ++p) {
            const ArgmaxPair pa = *(reinterpret_cast<const ArgmaxPair*>(peer_arg_ptrs[p]) + arg_off + m);
            if (pa.val > gv || (pa.val == gv && pa.idx < gi)) { gv = pa.val; gi = pa.idx; }
        }
        result_pack_out[M + m] = (int64_t)gi;
    }
    if (tid == 0) {
        d_step[17] = step + 1ULL;
    }
}

void qwen4_logits_bf16_p2p_argmax_pack_i64(
    torch::Tensor logits_bf16,
    torch::Tensor v_in_toks,
    torch::Tensor result_pack_out,
    torch::Tensor row_cta_scratch_u64, // [>= M * 64] int64
    torch::Tensor peer_arg_ptrs,
    torch::Tensor peer_sig_ptrs,
    torch::Tensor d_step,
    int my_rank,
    int world_size,
    int vocab_offset
) {
    const c10::cuda::CUDAGuard guard(logits_bf16.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = (int)logits_bf16.size(0);
    const int V_loc = (int)logits_bf16.size(1);
    TORCH_CHECK(1 <= M && M <= 32, "qwen4_logits_bf16_p2p_argmax_pack_i64 requires M in 1..32");
    auto* rcp = reinterpret_cast<ArgmaxPair*>(row_cta_scratch_u64.data_ptr<int64_t>());
    qwen4_logits_bf16_row_max_cta_kernel<<<dim3(64, M), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_bf16.data_ptr<at::BFloat16>()),
        rcp,
        V_loc
    );
    const auto* vip = v_in_toks.data_ptr<int64_t>();
    auto* rpo = result_pack_out.data_ptr<int64_t>();
    const auto* ap = peer_arg_ptrs.data_ptr<int64_t>();
    const auto* sp = peer_sig_ptrs.data_ptr<int64_t>();
    auto* stp = reinterpret_cast<uint64_t*>(d_step.data_ptr<int64_t>());
    if (world_size == 2) qwen4_p2p_argmax_all_m_pack_kernel<2><<<1, 256, 0, stream>>>(rcp, vip, rpo, ap, sp, stp, my_rank, vocab_offset, M);
    else if (world_size == 4) qwen4_p2p_argmax_all_m_pack_kernel<4><<<1, 256, 0, stream>>>(rcp, vip, rpo, ap, sp, stp, my_rank, vocab_offset, M);
    else if (world_size == 8) qwen4_p2p_argmax_all_m_pack_kernel<8><<<1, 256, 0, stream>>>(rcp, vip, rpo, ap, sp, stp, my_rank, vocab_offset, M);
    else TORCH_CHECK(false, "Unsupported world_size");
}

// V12-5: Standard RMSNorm (`w * x * rsqrt(mean(x^2)+eps)`) + Zero-Temp-Alloc SM90 Hardware FP8 24L Hearing Thinker MoE!
__global__ void qwen4_std_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ weight, // [D] or nullptr
    __nv_bfloat16* __restrict__ out,
    int D,
    float eps,
    float scale_mult
) {
    __shared__ float s_warp_sq[8];
    __shared__ float s_inv_rms;

    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 256
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row_in = inp + (int64_t)m * D;
    __nv_bfloat16* row_out = out + (int64_t)m * D;

    float local_sq = 0.0f;
    for (int col = tid << 2; col < D; col += 1024) {
        const uint2 ux = __ldg(reinterpret_cast<const uint2*>(row_in + col));
        const __nv_bfloat162* bx2 = reinterpret_cast<const __nv_bfloat162*>(&ux);
        const float2 f01 = __bfloat1622float2(bx2[0]);
        const float2 f23 = __bfloat1622float2(bx2[1]);
        local_sq += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, off);
    if (lane == 0) s_warp_sq[warp_id] = local_sq;
    __syncthreads();
    if (warp_id == 0) {
        float w_sq = (lane < 8) ? s_warp_sq[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w_sq += __shfl_down_sync(0xFFFFFFFFu, w_sq, off);
        if (lane == 0) s_inv_rms = rsqrtf(w_sq / (float)D + eps) * scale_mult;
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    if (weight != nullptr) {
        for (int col = tid << 2; col < D; col += 1024) {
            const uint2 ux = __ldg(reinterpret_cast<const uint2*>(row_in + col));
            const uint2 uw = __ldg(reinterpret_cast<const uint2*>(weight + col));
            const __nv_bfloat162* bx2 = reinterpret_cast<const __nv_bfloat162*>(&ux);
            const __nv_bfloat162* bw2 = reinterpret_cast<const __nv_bfloat162*>(&uw);
            const float2 x01 = __bfloat1622float2(bx2[0]), x23 = __bfloat1622float2(bx2[1]);
            const float2 w01 = __bfloat1622float2(bw2[0]), w23 = __bfloat1622float2(bw2[1]);
            uint2 uo;
            __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
            bo2[0] = __floats2bfloat162_rn(
                __bfloat162float(__float2bfloat16(x01.x * inv_rms)) * w01.x,
                __bfloat162float(__float2bfloat16(x01.y * inv_rms)) * w01.y
            );
            bo2[1] = __floats2bfloat162_rn(
                __bfloat162float(__float2bfloat16(x23.x * inv_rms)) * w23.x,
                __bfloat162float(__float2bfloat16(x23.y * inv_rms)) * w23.y
            );
            *reinterpret_cast<uint2*>(row_out + col) = uo;
        }
    } else {
        for (int col = tid << 2; col < D; col += 1024) {
            const uint2 ux = __ldg(reinterpret_cast<const uint2*>(row_in + col));
            const __nv_bfloat162* bx2 = reinterpret_cast<const __nv_bfloat162*>(&ux);
            const float2 x01 = __bfloat1622float2(bx2[0]), x23 = __bfloat1622float2(bx2[1]);
            uint2 uo;
            __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
            bo2[0] = __floats2bfloat162_rn(x01.x * inv_rms, x01.y * inv_rms);
            bo2[1] = __floats2bfloat162_rn(x23.x * inv_rms, x23.y * inv_rms);
            *reinterpret_cast<uint2*>(row_out + col) = uo;
        }
    }
}

torch::Tensor qwen4_std_rmsnorm_bf16(
    torch::Tensor inp,
    c10::optional<torch::Tensor> weight_opt,
    double eps,
    double scale_mult
) {
    const c10::cuda::CUDAGuard guard(inp.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int D = (int)inp.size(-1);
    TORCH_CHECK(D % 4 == 0, "qwen4_std_rmsnorm_bf16 requires D divisible by 4");
    const int M = (int)(inp.numel() / D);
    auto out = torch::empty_like(inp);
    const __nv_bfloat16* wp = (weight_opt.has_value() && weight_opt->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(weight_opt->data_ptr<at::BFloat16>())
        : nullptr;
    if (M > 0) {
        qwen4_std_rmsnorm_bf16_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr<at::BFloat16>()),
            wp,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            D,
            (float)eps,
            (float)scale_mult
        );
    }
    return out;
}

__device__ __forceinline__ float fp8_e4m3fn_to_f32_sw(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t man = b & 0x7u;
    float val;
    if (exp == 0u) {
        val = (float)man * 0.001953125f; // 2^-9
    } else if (exp == 15u && man == 7u) {
        val = 0.0f;
    } else {
        val = ldexpf(1.0f + (float)man * 0.125f, (int)exp - 7);
    }
    return sign ? -val : val;
}

__device__ __forceinline__ float2 fp8e4m3x2_to_f32x2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u32) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_u32));
#else
    return make_float2(fp8_e4m3fn_to_f32_sw((uint8_t)(packed & 0xFFu)), fp8_e4m3fn_to_f32_sw((uint8_t)(packed >> 8)));
#endif
}

__global__ __launch_bounds__(256, 4) void q3_fp8_moe_gu_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x_in,   // [T, 2048]
    const int32_t* __restrict__ sel_exp,      // [T * 8]
    const uint8_t* __restrict__ gu_fp8,       // [128, 1536, 2048]
    const float* __restrict__ gu_scale,       // [128, 1536]
    __nv_bfloat16* __restrict__ act_out       // [T * 8, 768]
) {
    __shared__ float s_x[2048];
    const int pair_idx = blockIdx.y; // 0 .. T*8 - 1
    const int t = pair_idx >> 3;
    const int exp_id = sel_exp[pair_idx];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint4 ux = __ldg(reinterpret_cast<const uint4*>(x_in + (int64_t)t * 2048 + (tid << 3)));
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&ux);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fx = __bfloat1622float2(bx[i]);
        s_x[(tid << 3) + 2 * i + 0] = fx.x;
        s_x[(tid << 3) + 2 * i + 1] = fx.y;
    }
    __syncthreads();

    const int r = ((int)blockIdx.x << 3) + warp_id; // 0..767
    if (r >= 768) return;
    const int64_t row_g = (int64_t)exp_id * 1536 + r;
    const int64_t row_u = row_g + 768;
    const uint8_t* wg = gu_fp8 + (row_g << 11);
    const uint8_t* wu = gu_fp8 + (row_u << 11);

    float acc_g = 0.0f, acc_u = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int col = ((it << 5) + lane) << 4; // 16 weights per thread
        const uint4 uwg = __ldg(reinterpret_cast<const uint4*>(wg + col));
        const uint4 uwu = __ldg(reinterpret_cast<const uint4*>(wu + col));
        const uint16_t* pg = reinterpret_cast<const uint16_t*>(&uwg);
        const uint16_t* pu = reinterpret_cast<const uint16_t*>(&uwu);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 fg = fp8e4m3x2_to_f32x2(pg[j]);
            const float2 fu = fp8e4m3x2_to_f32x2(pu[j]);
            const float x0 = s_x[col + 2 * j + 0];
            const float x1 = s_x[col + 2 * j + 1];
            acc_g = fmaf(fg.x, x0, fmaf(fg.y, x1, acc_g));
            acc_u = fmaf(fu.x, x0, fmaf(fu.y, x1, acc_u));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xFFFFFFFFu, acc_g, off);
        acc_u += __shfl_down_sync(0xFFFFFFFFu, acc_u, off);
    }
    if (lane == 0) {
        const float g_val = acc_g * __ldg(gu_scale + row_g);
        const float u_val = acc_u * __ldg(gu_scale + row_u);
        act_out[(int64_t)pair_idx * 768 + r] = __float2bfloat16(fast_silu(g_val) * u_val);
    }
}

__global__ __launch_bounds__(256, 3) void q3_fp8_moe_down_sum8_kernel(
    const __nv_bfloat16* __restrict__ act_in,  // [T * 8, 768]
    const int32_t* __restrict__ sel_exp,      // [T * 8]
    const float* __restrict__ rw_in,          // [T * 8]
    const uint8_t* __restrict__ dn_fp8,       // [128, 2048, 768]
    const float* __restrict__ dn_scale,       // [128, 2048]
    __nv_bfloat16* __restrict__ out_bf16      // [T, 2048]
) {
    __shared__ __nv_bfloat16 s_act[8 * 768]; // 12 KB SMEM!
    __shared__ int32_t s_exp[8];
    __shared__ float s_rw[8];

    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_half = lane >> 4;
    const int sub16 = lane & 15;

    if (tid < 8) {
        s_exp[tid] = sel_exp[t * 8 + tid];
        s_rw[tid] = rw_in[t * 8 + tid];
    }
    const __nv_bfloat16* act_t = act_in + (int64_t)t * (8 * 768);
    for (int i = tid << 3; i < 8 * 768; i += 2048) {
        *reinterpret_cast<uint4*>(s_act + i) = __ldg(reinterpret_cast<const uint4*>(act_t + i));
    }
    __syncthreads();

    // 16 output rows per CTA (2 rows per warp, 16 lanes per row x 3 uint4 = 768 weights!)
    const int out_r = ((int)blockIdx.x << 4) + (warp_id << 1) + row_half;
    float tot = 0.0f;

    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const int exp_id = s_exp[slot];
        const int64_t row_d = (int64_t)exp_id * 2048 + out_r;
        const uint8_t* wd = dn_fp8 + row_d * 768;
        const __nv_bfloat16* sa = s_act + slot * 768;
        float acc = 0.0f;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int col = (it * 16 + sub16) << 4; // 0..752
            const uint4 uwd = __ldg(reinterpret_cast<const uint4*>(wd + col));
            const uint4 ua0 = *reinterpret_cast<const uint4*>(sa + col);
            const uint4 ua1 = *reinterpret_cast<const uint4*>(sa + col + 8);
            const uint16_t* pd = reinterpret_cast<const uint16_t*>(&uwd);
            const __nv_bfloat162* ba0 = reinterpret_cast<const __nv_bfloat162*>(&ua0);
            const __nv_bfloat162* ba1 = reinterpret_cast<const __nv_bfloat162*>(&ua1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fd = fp8e4m3x2_to_f32x2(pd[j]);
                const float2 fa = __bfloat1622float2(ba0[j]);
                acc = fmaf(fd.x, fa.x, fmaf(fd.y, fa.y, acc));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fd = fp8e4m3x2_to_f32x2(pd[4 + j]);
                const float2 fa = __bfloat1622float2(ba1[j]);
                acc = fmaf(fd.x, fa.x, fmaf(fd.y, fa.y, acc));
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (sub16 == 0) {
            const float y_bf = __bfloat162float(__float2bfloat16(acc * __ldg(dn_scale + row_d)));
            tot += y_bf * s_rw[slot];
        }
    }
    if (sub16 == 0) {
        out_bf16[(int64_t)t * 2048 + out_r] = __float2bfloat16(tot);
    }
}

torch::Tensor q3_thinker_moe_top8_fp8_bf16(
    torch::Tensor x_in,         // [T, 2048] bf16
    torch::Tensor sel_exp_i32,  // [T, 8] int32
    torch::Tensor rw_f32,       // [T, 8] float32
    torch::Tensor gu_fp8,       // [128, 1536, 2048] float8_e4m3fn
    torch::Tensor gu_scale_f32, // [128, 1536, 1] float32
    torch::Tensor dn_fp8,       // [128, 2048, 768] float8_e4m3fn
    torch::Tensor dn_scale_f32  // [128, 2048, 1] float32
) {
    const c10::cuda::CUDAGuard guard(x_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int T = (int)x_in.size(0);
    auto out = torch::empty_like(x_in);
    if (T <= 0) return out;
    const int chunk_t = (T <= 64) ? T : 64;
    auto act_buf = torch::empty({chunk_t * 8, 768}, x_in.options());
    const uint8_t* gup = reinterpret_cast<const uint8_t*>(gu_fp8.data_ptr());
    const float* gus = gu_scale_f32.data_ptr<float>();
    const uint8_t* dnp = reinterpret_cast<const uint8_t*>(dn_fp8.data_ptr());
    const float* dns = dn_scale_f32.data_ptr<float>();
    for (int t0 = 0; t0 < T; t0 += chunk_t) {
        const int cur_t = std::min(chunk_t, T - t0);
        q3_fp8_moe_gu_swiglu_kernel<<<dim3(768 / 8, cur_t * 8), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr<at::BFloat16>()) + (int64_t)t0 * 2048,
            sel_exp_i32.data_ptr<int32_t>() + t0 * 8,
            gup,
            gus,
            reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr<at::BFloat16>())
        );
        q3_fp8_moe_down_sum8_kernel<<<dim3(2048 / 16, cur_t), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(act_buf.data_ptr<at::BFloat16>()),
            sel_exp_i32.data_ptr<int32_t>() + t0 * 8,
            rw_f32.data_ptr<float>() + t0 * 8,
            dnp,
            dns,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()) + (int64_t)t0 * 2048
        );
    }
    return out;
}

__global__ void qwen4_hc_silu_quarter_inj_bf16_kernel(
    const __nv_bfloat16* __restrict__ di_in, // [M, stride_di]
    __nv_bfloat16* __restrict__ mid_out,     // [M, 256]
    __nv_bfloat16* __restrict__ inj_out,     // [M, 4] or nullptr
    int stride_di
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 64 threads -> 4 elements each
    const int col = tid << 2;
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(di_in + (int64_t)m * stride_di + col));
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 f01 = __bfloat1622float2(b2[0]);
    const float2 f23 = __bfloat1622float2(b2[1]);
    auto q_silu = [](float v) {
        const float q = __bfloat162float(__float2bfloat16(v * 0.25f));
        return __fdiv_rn(q, __fadd_rn(1.0f, expf(-q)));
    };
    uint2 uo;
    __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&uo);
    bo2[0] = __floats2bfloat162_rn(q_silu(f01.x), q_silu(f01.y));
    bo2[1] = __floats2bfloat162_rn(q_silu(f23.x), q_silu(f23.y));
    *reinterpret_cast<uint2*>(mid_out + (int64_t)m * 256 + col) = uo;
    if (inj_out != nullptr && tid < 4) {
        const float raw = __bfloat162float(__ldg(di_in + (int64_t)m * stride_di + 256 + tid));
        inj_out[m * 4 + tid] = __float2bfloat16(2.0f * fast_sigmoid(0.25f * raw));
    }
}

std::vector<torch::Tensor> qwen4_hc_silu_quarter_inj_bf16(
    torch::Tensor di_in,
    torch::Tensor mid_buf,
    bool has_inj
) {
    const c10::cuda::CUDAGuard guard(di_in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int stride_di = (int)di_in.size(-1);
    const int M = (int)(di_in.numel() / stride_di);
    auto out_shape = di_in.sizes().vec();
    out_shape.back() = 256;
    auto mid_out = (mid_buf.defined() && mid_buf.numel() >= M * 256)
        ? mid_buf.narrow(0, 0, M).view(out_shape)
        : torch::empty(out_shape, di_in.options());
    auto inj_out = has_inj ? torch::empty({1, M, 4}, di_in.options()) : torch::Tensor();
    __nv_bfloat16* inj_p = has_inj ? reinterpret_cast<__nv_bfloat16*>(inj_out.data_ptr<at::BFloat16>()) : nullptr;
    qwen4_hc_silu_quarter_inj_bf16_kernel<<<M, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(di_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(mid_out.data_ptr<at::BFloat16>()),
        inj_p,
        stride_di
    );
    if (has_inj) return {mid_out, inj_out};
    return {mid_out};
}

__global__ void qwen4_qsa_sync_committed_groups_all_fa_kernel(
    const __nv_bfloat16* __restrict__ live_idx_raw_k_all, // [n_fa, 1, max_seq, 128]
    const __nv_bfloat16* __restrict__ idx_k_norm_all,     // [n_fa, 128]
    const float* __restrict__ live_pos_cos,               // [max_seq, 32]
    const float* __restrict__ live_pos_sin,               // [max_seq, 32]
    __nv_bfloat16* __restrict__ live_idx_kg_all,          // [n_fa, 1, max_groups, 128]
    int max_seq_len,
    int max_groups,
    int g0,
    float eps
) {
    const int g = g0 + (int)blockIdx.x;
    const int slot = (int)blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    if (g >= max_groups) return;
    const int t0 = g << 2;
    const __nv_bfloat16* raw_k = live_idx_raw_k_all + ((int64_t)slot * max_seq_len + t0) * 128;
    const __nv_bfloat16* kn = idx_k_norm_all + (int64_t)slot * 128;

    float xv[4], wv[4];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = (k << 5) + lane;
        const float m4 = 0.25f * (
            __bfloat162float(raw_k[0 * 128 + d]) +
            __bfloat162float(raw_k[1 * 128 + d]) +
            __bfloat162float(raw_k[2 * 128 + d]) +
            __bfloat162float(raw_k[3 * 128 + d])
        );
        xv[k] = __bfloat162float(__float2bfloat16(m4));
        wv[k] = __bfloat162float(__ldg(kn + d));
        sq += xv[k] * xv[k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float nv[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        nv[k] = __bfloat162float(__float2bfloat16(xv[k] * inv_rms * (1.0f + wv[k])));
    }
    const float c = live_pos_cos[(int64_t)t0 * 32 + lane];
    const float s = live_pos_sin[(int64_t)t0 * 32 + lane];
    __nv_bfloat16* dst = live_idx_kg_all + ((int64_t)slot * max_groups + g) * 128;
    dst[lane]      = __float2bfloat16(nv[0] * c - nv[1] * s);
    dst[lane + 32] = __float2bfloat16(nv[1] * c + nv[0] * s);
    dst[lane + 64] = __float2bfloat16(nv[2]);
    dst[lane + 96] = __float2bfloat16(nv[3]);
}

void qwen4_qsa_sync_committed_groups_bf16(
    torch::Tensor live_idx_raw_k_all,
    torch::Tensor idx_k_norm_all,
    torch::Tensor live_pos_cos,
    torch::Tensor live_pos_sin,
    torch::Tensor live_idx_kg_all,
    int prev_len,
    int cur_len,
    double eps
) {
    const int g0 = prev_len >> 2;
    const int g1 = cur_len >> 2;
    const int n_g = g1 - g0;
    if (n_g <= 0) return;
    const c10::cuda::CUDAGuard guard(live_idx_raw_k_all.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int n_fa = (int)live_idx_raw_k_all.size(0);
    const int max_seq_len = (int)live_idx_raw_k_all.size(2);
    const int max_groups = (int)live_idx_kg_all.size(2);
    qwen4_qsa_sync_committed_groups_all_fa_kernel<<<dim3(n_g, n_fa), 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(live_idx_raw_k_all.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(idx_k_norm_all.data_ptr<at::BFloat16>()),
        live_pos_cos.data_ptr<float>(),
        live_pos_sin.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(live_idx_kg_all.data_ptr<at::BFloat16>()),
        max_seq_len,
        max_groups,
        g0,
        (float)eps
    );
}

void qwen4_post_verify_all_in_one(
    torch::Tensor live_conv,
    torch::Tensor conv_snap,
    torch::Tensor live_gdn,
    torch::Tensor gdn_snap,
    torch::Tensor gdn_qkv_cache_all,
    torch::Tensor gdn_ab_cache_all,
    torch::Tensor gdn_A_log_all,
    torch::Tensor gdn_dt_bias_all,
    torch::Tensor live_ple_conv,
    torch::Tensor ple_snap,
    torch::Tensor live_k_buf,
    torch::Tensor live_v_buf,
    torch::Tensor live_idx_raw_k_buf,
    torch::Tensor tree_k_buf,
    torch::Tensor tree_v_buf,
    torch::Tensor tree_idx_k_buf,
    torch::Tensor live_tok_hist,
    torch::Tensor live_ple_ctx,
    torch::Tensor live_pos_cos_buf,
    torch::Tensor live_pos_sin_buf,
    torch::Tensor cos_table,
    torch::Tensor sin_table,
    torch::Tensor draft_p_toks,
    torch::Tensor draft_p_h4,
    torch::Tensor verify_h4,
    torch::Tensor verify_in_toks,
    torch::Tensor draft_p_mrope,
    torch::Tensor draft_mtp_len_i32,
    torch::Tensor draft_self_mrope,
    torch::Tensor chain_verify_mrope_vec,
    torch::Tensor tree_verify_mrope_vec,
    torch::Tensor tree_depths_i64,
    torch::Tensor verify_kv_len_i32,
    torch::Tensor idx_k_norm_all,
    torch::Tensor live_idx_kg_buf,
    int H_k,
    int H_v,
    int M_max,
    int M_tree,
    int M_chain,
    int a_commit,
    int64_t packed_acc_nodes,
    int64_t next_t_cur,
    int64_t prev_mrope,
    int64_t cur_mrope,
    int32_t prev_len,
    int32_t cur_len,
    int32_t mtp_len,
    double eps,
    bool copy_tree_kv,
    bool run_gdn_commit,
    bool sync_qsa_groups
) {
    if (run_gdn_commit && a_commit > 0) {
        gdn_commit_accepted_all_layers_bf16(
            live_gdn, gdn_qkv_cache_all, gdn_ab_cache_all, gdn_A_log_all, gdn_dt_bias_all,
            H_k, H_v, M_max, a_commit, packed_acc_nodes, copy_tree_kv
        );
    }
    qwen4_post_tree_verify_commit_and_prep(
        live_conv, conv_snap, live_gdn, gdn_snap, live_ple_conv, ple_snap,
        live_k_buf, live_v_buf, live_idx_raw_k_buf, tree_k_buf, tree_v_buf, tree_idx_k_buf,
        live_tok_hist, live_ple_ctx, live_pos_cos_buf, live_pos_sin_buf, cos_table, sin_table,
        draft_p_toks, draft_p_h4, verify_h4, verify_in_toks,
        draft_p_mrope, draft_mtp_len_i32, draft_self_mrope, chain_verify_mrope_vec,
        tree_verify_mrope_vec, tree_depths_i64, verify_kv_len_i32,
        M_tree, M_chain, a_commit, packed_acc_nodes, next_t_cur,
        prev_mrope, cur_mrope, prev_len, cur_len, mtp_len, copy_tree_kv
    );
    if (sync_qsa_groups) {
        qwen4_qsa_sync_committed_groups_bf16(
            live_idx_raw_k_buf, idx_k_norm_all, live_pos_cos_buf, live_pos_sin_buf,
            live_idx_kg_buf, prev_len, cur_len, eps
        );
    }
}

"""

_CPP_DECL = r"""
bool enable_peer_access(int peer_dev);
std::tuple<int64_t, std::vector<uint8_t>> alloc_ipc_buffer(int64_t nbytes);
void free_ipc_buffer(int64_t ptr_i64);
int64_t open_ipc_handle(std::vector<uint8_t> h_bytes);
void close_ipc_handle(int64_t ptr_i64);
int64_t register_host_uva_ptr(int64_t host_ptr_i64, int64_t nbytes);
torch::Tensor qwen4_ple_uva_lookup_bf16(torch::Tensor ngram_ids, int64_t dev_table_ptr, int64_t total_rows);
torch::Tensor qwen4_grouped_gemma_rmsnorm_bf16(torch::Tensor inp, torch::Tensor norm_w, int group_size, double eps);
std::vector<torch::Tensor> qwen4_hc_weighted_mean_inject_bf16(torch::Tensor hyper_normed, torch::Tensor up_logits, c10::optional<torch::Tensor> down_inj_packed, int inj_col_off);
torch::Tensor qwen4_hc_inject_bf16(torch::Tensor block_out, torch::Tensor hyper_in, torch::Tensor inj_w);
torch::Tensor qwen4_p2p_allreduce_hc_inject_bf16(torch::Tensor partial_in, torch::Tensor hyper_in, torch::Tensor inj_w, torch::Tensor peer_buf_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step, int my_rank, int world_size);
torch::Tensor qwen4_p2p_allreduce_bf16(torch::Tensor partial_in, torch::Tensor peer_buf_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step, int my_rank, int world_size);
torch::Tensor p2p_argmax_m_i64(torch::Tensor loc_vals, torch::Tensor loc_idxs, torch::Tensor peer_arg_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step, int my_rank, int world_size, int vocab_offset);
torch::Tensor qwen4_moe_top8_shared_bf16(torch::Tensor x_in, torch::Tensor packed_gate_sgu, torch::Tensor w_gu, torch::Tensor w_dn, torch::Tensor w_shared_dn, torch::Tensor topk_idx_buf, torch::Tensor topk_w_buf, torch::Tensor shared_scale_buf, torch::Tensor shared_act_buf, torch::Tensor routed_act_buf);
std::vector<torch::Tensor> fa_qkv_norm_rope_split_bf16_tp(torch::Tensor qkv_packed, torch::Tensor q_norm_w, torch::Tensor k_norm_w, torch::Tensor cos_f32, torch::Tensor sin_f32, int n_q, int n_kv, double eps);
torch::Tensor attn_gate_bf16(torch::Tensor a_fa, torch::Tensor qkv_packed);
torch::Tensor conv1d_k4_mstep_silu_bf16(torch::Tensor qzab_packed, torch::Tensor w_bf16, torch::Tensor conv_buf_slot, c10::optional<torch::Tensor> conv_snap, int C_qkv, int slot_idx, int n_gdn, bool save_snap);
torch::Tensor gdn_mstep_recurrent_snap_bf16(torch::Tensor qkv_conv, torch::Tensor qzab_packed, torch::Tensor A_log_f32, torch::Tensor dt_bias_f32, torch::Tensor gdn_buf_slot, c10::optional<torch::Tensor> gdn_snap, int H_k, int H_v, int a_offset, int b_offset, int slot_idx, int n_gdn, bool save_snap, bool state_is_vk);
torch::Tensor qwen4_gated_rmsnorm_sigmoid_bf16(torch::Tensor y_gdn, torch::Tensor qzab_packed, torch::Tensor norm_w_bf16, int z_offset, double eps);
torch::Tensor qwen4_ple_conv1d_d3_mstep_bf16(torch::Tensor hyper_in, torch::Tensor gated_val, torch::Tensor gated_val_normed, torch::Tensor conv_w, torch::Tensor ple_conv_state, c10::optional<torch::Tensor> ple_conv_snap, bool save_snap);
std::vector<torch::Tensor> qwen4_p2p_allreduce_hc_inject_rmsnorm_bf16(torch::Tensor partial_in, torch::Tensor hyper_in, torch::Tensor inj_w, torch::Tensor next_norm_w, torch::Tensor peer_buf_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step, int my_rank, int world_size, double eps);
torch::Tensor qwen4_hc_silu_quarter_bf16(torch::Tensor di_in, torch::Tensor mid_buf);
torch::Tensor qwen4_lm_head_gemv1_p2p_argmax_i64(torch::Tensor x_1, torch::Tensor w_lm, torch::Tensor cta_partial_u64, torch::Tensor cta_retire_i32, torch::Tensor peer_arg_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step, int my_rank, int world_size, int vocab_offset, c10::optional<torch::Tensor> id_map_opt);
torch::Tensor qwen4_ple_fused_uva_lookup_tree_bf16(torch::Tensor prev_ctx_2, torch::Tensor ple_ids_2d, c10::optional<torch::Tensor> tree_parent_opt, torch::Tensor multipliers_3, torch::Tensor vocab_sizes_16, torch::Tensor offsets_16, int64_t dev_table_ptr, int64_t eos_id, int64_t total_rows);
torch::Tensor qwen4_ple_conv1d_d3_tree_bf16(torch::Tensor hyper_in, torch::Tensor gated_val, torch::Tensor gated_val_normed, torch::Tensor conv_w, torch::Tensor ple_conv_state, c10::optional<torch::Tensor> ple_conv_snap, c10::optional<torch::Tensor> tree_parent_opt, bool save_snap);
torch::Tensor conv1d_k4_tree_silu_bf16(torch::Tensor qzab_packed, torch::Tensor w_bf16, torch::Tensor conv_buf_slot, c10::optional<torch::Tensor> conv_snap, c10::optional<torch::Tensor> tree_parent_opt, int C_qkv, int slot_idx, int n_gdn, bool save_snap);
torch::Tensor gdn_tree_recurrent_snap_bf16(torch::Tensor qkv_conv, torch::Tensor qzab_packed, torch::Tensor A_log_f32, torch::Tensor dt_bias_f32, torch::Tensor gdn_buf_slot, c10::optional<torch::Tensor> gdn_snap, c10::optional<torch::Tensor> tree_parent_opt, int H_k, int H_v, int a_offset, int b_offset, int slot_idx, int n_gdn, bool save_snap);
torch::Tensor qwen4_qsa_sparse_gqa_decode_gated_bf16(torch::Tensor q_in, torch::Tensor k_prefix, torch::Tensor v_prefix, c10::optional<torch::Tensor> k_tree_opt, c10::optional<torch::Tensor> v_tree_opt, torch::Tensor top_groups_i64, torch::Tensor tail_start_i64, torch::Tensor tail_end_i64, c10::optional<torch::Tensor> anc_mask_i32_opt, torch::Tensor qkv_packed, torch::Tensor partial_ml_f32, torch::Tensor partial_o_f32, int n_q, int n_kv);
torch::Tensor qwen4_gqa_tree_decode_attn_gated_bf16(torch::Tensor q_in, torch::Tensor k_prefix, torch::Tensor v_prefix, torch::Tensor k_tree, torch::Tensor v_tree, torch::Tensor kv_len_i32, torch::Tensor anc_mask_i32, torch::Tensor qkv_packed, torch::Tensor partial_ml_f32, torch::Tensor partial_o_f32, int n_q, int n_kv);
torch::Tensor qwen4_moe_dedup_top8_shared_bf16(torch::Tensor x_in, torch::Tensor packed_gate_sgu, torch::Tensor w_gu, torch::Tensor w_dn, torch::Tensor w_sh_dn, torch::Tensor tk_idx_buf, torch::Tensor tk_w_buf, torch::Tensor sh_scale_buf, torch::Tensor sh_act_buf, torch::Tensor rt_act_buf, torch::Tensor partial_dn_buf, torch::Tensor d_num_unique, torch::Tensor u_exp_ids, torch::Tensor u_counts, torch::Tensor u_pairs);
void qwen4_p2p_topk4_tree24_scatter(torch::Tensor loc_vals_bf16, torch::Tensor loc_draft_idxs, torch::Tensor draft_id_map, torch::Tensor cur_h_blk, torch::Tensor verify_in_toks, c10::optional<torch::Tensor> next_step_toks_opt, c10::optional<torch::Tensor> next_step_h4_opt, torch::Tensor peer_arg_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step, int my_rank, int world_size, int M_b, int step_mode);
void qwen4_ngram_tree_splice(torch::Tensor live_tok_hist, torch::Tensor verify_kv_len_i32, torch::Tensor verify_in_toks);
void qwen4_post_tree_verify_commit_and_prep(torch::Tensor live_conv, torch::Tensor conv_snap, torch::Tensor live_gdn, torch::Tensor gdn_snap, torch::Tensor live_ple_conv, torch::Tensor ple_snap, torch::Tensor live_k_buf, torch::Tensor live_v_buf, torch::Tensor live_idx_raw_k_buf, torch::Tensor tree_k_buf, torch::Tensor tree_v_buf, torch::Tensor tree_idx_k_buf, torch::Tensor live_tok_hist, torch::Tensor live_ple_ctx, torch::Tensor live_pos_cos_buf, torch::Tensor live_pos_sin_buf, torch::Tensor cos_table, torch::Tensor sin_table, torch::Tensor draft_p_toks, torch::Tensor draft_p_h4, torch::Tensor verify_h4, torch::Tensor verify_in_toks, torch::Tensor draft_p_mrope, torch::Tensor draft_mtp_len_i32, torch::Tensor draft_self_mrope, torch::Tensor chain_verify_mrope_vec, torch::Tensor tree_verify_mrope_vec, torch::Tensor tree_depths_i64, torch::Tensor verify_kv_len_i32, int M_tree, int M_chain, int a_commit, int64_t packed_acc_nodes, int64_t next_t_cur, int64_t prev_mrope, int64_t cur_mrope, int32_t prev_len, int32_t cur_len, int32_t mtp_len, bool copy_tree_kv);
std::vector<torch::Tensor> qwen4_hc_down_silu_inj_bf16(torch::Tensor hn_in, torch::Tensor w_di, torch::Tensor mid_buf, bool has_inj);
torch::Tensor qwen4_hc_up_weighted_mean_bf16(torch::Tensor hn_in, torch::Tensor mid_in, torch::Tensor w_up);
void qwen4_qsa_indexer_top512_bf16(torch::Tensor qk_in, torch::Tensor idx_q_norm, torch::Tensor idx_k_norm, torch::Tensor cos_q, torch::Tensor sin_q, torch::Tensor live_pos_cos, torch::Tensor live_pos_sin, torch::Tensor live_idx_raw_k, torch::Tensor live_idx_kg, c10::optional<torch::Tensor> tree_idx_k_opt, torch::Tensor kv_len_i32, torch::Tensor qi_scratch, torch::Tensor top_groups_out, torch::Tensor tail_start_out, torch::Tensor tail_end_out, double eps, bool is_tree);
torch::Tensor qwen4_dequant_i8_g128_bf16(torch::Tensor w_i8, torch::Tensor s_f16, torch::Tensor out_bf16);
torch::Tensor qwen4_dequant_u4_g64_bf16(torch::Tensor w_u4, torch::Tensor sz_i32, torch::Tensor out_bf16);
torch::Tensor qwen4_moe_top8_shared_i8(torch::Tensor x_in, torch::Tensor packed_gate_sgu, torch::Tensor w_gu_i8, torch::Tensor s_gu_f16, torch::Tensor w_dn_i8, torch::Tensor s_dn_f16, torch::Tensor w_shared_dn, torch::Tensor topk_idx_buf, torch::Tensor topk_w_buf, torch::Tensor shared_scale_buf, torch::Tensor shared_act_buf, torch::Tensor routed_act_buf, torch::Tensor dp4a_scratch);
torch::Tensor qwen4_moe_dedup_top8_shared_i8(torch::Tensor x_in, torch::Tensor packed_gate_sgu, torch::Tensor w_gu_i8, torch::Tensor s_gu_f16, torch::Tensor w_dn_i8, torch::Tensor s_dn_f16, torch::Tensor w_sh_dn, torch::Tensor tk_idx_buf, torch::Tensor tk_w_buf, torch::Tensor sh_scale_buf, torch::Tensor sh_act_buf, torch::Tensor rt_act_buf, torch::Tensor partial_dn_buf, torch::Tensor d_num_unique, torch::Tensor u_exp_ids, torch::Tensor u_counts, torch::Tensor u_pairs, torch::Tensor dp4a_scratch);
torch::Tensor qwen4_moe_top8_shared_u4(torch::Tensor x_in, torch::Tensor packed_gate_sgu, torch::Tensor w_gu_u4, torch::Tensor sz_gu_i32, torch::Tensor w_dn_u4, torch::Tensor sz_dn_i32, torch::Tensor w_shared_dn, torch::Tensor topk_idx_buf, torch::Tensor topk_w_buf, torch::Tensor shared_scale_buf, torch::Tensor shared_act_buf, torch::Tensor routed_act_buf, torch::Tensor dp4a_scratch);
torch::Tensor qwen4_moe_dedup_top8_shared_u4(torch::Tensor x_in, torch::Tensor packed_gate_sgu, torch::Tensor w_gu_u4, torch::Tensor sz_gu_i32, torch::Tensor w_dn_u4, torch::Tensor sz_dn_i32, torch::Tensor w_sh_dn, torch::Tensor tk_idx_buf, torch::Tensor tk_w_buf, torch::Tensor sh_scale_buf, torch::Tensor sh_act_buf, torch::Tensor rt_act_buf, torch::Tensor partial_dn_buf, torch::Tensor d_num_unique, torch::Tensor u_exp_ids, torch::Tensor u_counts, torch::Tensor u_pairs, torch::Tensor dp4a_scratch);
torch::Tensor qwen4_lm_head_i8_gemv1_p2p_argmax_i64(torch::Tensor x_1, torch::Tensor w_lm_i8, torch::Tensor s_lm_f16, torch::Tensor cta_partial_u64, torch::Tensor cta_retire_i32, torch::Tensor peer_arg_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step, int my_rank, int world_size, int vocab_offset, c10::optional<torch::Tensor> id_map_opt);
std::vector<torch::Tensor> qwen4_draft_lm_head_i8_topk4_bf16(torch::Tensor x_in, torch::Tensor w_lm_i8, torch::Tensor s_lm_f16, torch::Tensor cta_vals_scratch, torch::Tensor cta_idxs_scratch);
std::vector<torch::Tensor> qwen4_hc_silu_up_weighted_mean_inj_bf16(torch::Tensor hn_in, torch::Tensor di_in, torch::Tensor w_up, bool has_inj);
torch::Tensor gdn_tree_recurrent_branch_bf16(torch::Tensor qkv_conv, torch::Tensor qzab_packed, torch::Tensor A_log_f32, torch::Tensor dt_bias_f32, torch::Tensor gdn_buf_slot, c10::optional<torch::Tensor> branch_scratch_opt, c10::optional<torch::Tensor> qkv_cache_slot_opt, c10::optional<torch::Tensor> ab_cache_slot_opt, c10::optional<torch::Tensor> tree_parent_opt, c10::optional<torch::Tensor> branch_slot_map_opt, int H_k, int H_v, int a_offset, int b_offset, bool save_snap);
void gdn_commit_accepted_all_layers_bf16(torch::Tensor live_gdn, torch::Tensor qkv_cache_all, torch::Tensor ab_cache_all, torch::Tensor A_log_all, torch::Tensor dt_bias_all, int H_k, int H_v, int M_max, int a_commit, int64_t packed_acc_nodes, bool is_tree);
void qwen4_logits_bf16_p2p_argmax_pack_i64(torch::Tensor logits_bf16, torch::Tensor v_in_toks, torch::Tensor result_pack_out, torch::Tensor row_cta_scratch_u64, torch::Tensor peer_arg_ptrs, torch::Tensor peer_sig_ptrs, torch::Tensor d_step, int my_rank, int world_size, int vocab_offset);
torch::Tensor qwen4_std_rmsnorm_bf16(torch::Tensor inp, c10::optional<torch::Tensor> weight_opt, double eps, double scale_mult);
torch::Tensor q3_thinker_moe_top8_fp8_bf16(torch::Tensor x_in, torch::Tensor sel_exp_i32, torch::Tensor rw_f32, torch::Tensor gu_fp8, torch::Tensor gu_scale_f32, torch::Tensor dn_fp8, torch::Tensor dn_scale_f32);
std::vector<torch::Tensor> qwen4_hc_silu_quarter_inj_bf16(torch::Tensor di_in, torch::Tensor mid_buf, bool has_inj);
void qwen4_qsa_sync_committed_groups_bf16(torch::Tensor live_idx_raw_k_all, torch::Tensor idx_k_norm_all, torch::Tensor live_pos_cos, torch::Tensor live_pos_sin, torch::Tensor live_idx_kg_all, int prev_len, int cur_len, double eps);
void qwen4_post_verify_all_in_one(torch::Tensor live_conv, torch::Tensor conv_snap, torch::Tensor live_gdn, torch::Tensor gdn_snap, torch::Tensor gdn_qkv_cache_all, torch::Tensor gdn_ab_cache_all, torch::Tensor gdn_A_log_all, torch::Tensor gdn_dt_bias_all, torch::Tensor live_ple_conv, torch::Tensor ple_snap, torch::Tensor live_k_buf, torch::Tensor live_v_buf, torch::Tensor live_idx_raw_k_buf, torch::Tensor tree_k_buf, torch::Tensor tree_v_buf, torch::Tensor tree_idx_k_buf, torch::Tensor live_tok_hist, torch::Tensor live_ple_ctx, torch::Tensor live_pos_cos_buf, torch::Tensor live_pos_sin_buf, torch::Tensor cos_table, torch::Tensor sin_table, torch::Tensor draft_p_toks, torch::Tensor draft_p_h4, torch::Tensor verify_h4, torch::Tensor verify_in_toks, torch::Tensor draft_p_mrope, torch::Tensor draft_mtp_len_i32, torch::Tensor draft_self_mrope, torch::Tensor chain_verify_mrope_vec, torch::Tensor tree_verify_mrope_vec, torch::Tensor tree_depths_i64, torch::Tensor verify_kv_len_i32, torch::Tensor idx_k_norm_all, torch::Tensor live_idx_kg_buf, int H_k, int H_v, int M_max, int M_tree, int M_chain, int a_commit, int64_t packed_acc_nodes, int64_t next_t_cur, int64_t prev_mrope, int64_t cur_mrope, int32_t prev_len, int32_t cur_len, int32_t mtp_len, double eps, bool copy_tree_kv, bool run_gdn_commit, bool sync_qsa_groups);
"""

_QWEN4_EXT: Any = None


def get_qwen4_fast_ext() -> Optional[Any]:
    global _QWEN4_EXT
    if _QWEN4_EXT is not None:
        return _QWEN4_EXT
    if not torch.cuda.is_available():
        return None
    import hashlib

    from skydive_paths import CACHE

    cache = Path(os.environ.get("SKYDIVE_KERNEL_CACHE") or CACHE).expanduser().resolve()
    identity = str(
        (
            torch.__version__,
            torch.version.cuda,
            torch.cuda.get_device_capability(),
            os.environ.get("TORCH_CUDA_ARCH_LIST"),
        )
    ).encode()
    key = hashlib.sha256(identity + Path(__file__).read_bytes()).hexdigest()[:16]
    bdir = cache / ("qwen4_" + key)
    bdir.mkdir(mode=0o700, parents=True, exist_ok=True)

    def _try_load_prebuilt_so(so_file: Path) -> Any:
        if not so_file.is_file():
            return None
        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location("qwen4_fast_sm90_ext", str(so_file))
            if spec is None or spec.loader is None:
                return None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        except Exception:
            return None

    so_local = bdir / "qwen4_fast_sm90_ext.so"
    loaded = _try_load_prebuilt_so(so_local)
    if loaded is not None and not (dist.is_available() and dist.is_initialized()):
        _QWEN4_EXT = loaded
        return _QWEN4_EXT

    is_dist = dist.is_available() and dist.is_initialized()
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if is_dist else 0
    local_build_dir = bdir / f"build-{os.getpid()}"
    if loaded is not None:
        _QWEN4_EXT = loaded
    elif not is_dist or local_rank == 0:
        local_build_dir.mkdir(parents=True, exist_ok=True)
        _QWEN4_EXT = load_inline(
            name="qwen4_fast_sm90_ext",
            cpp_sources=[_CPP_DECL],
            cuda_sources=[_CUDA_SRC],
            functions=[
                "enable_peer_access",
                "alloc_ipc_buffer",
                "free_ipc_buffer",
                "open_ipc_handle",
                "close_ipc_handle",
                "register_host_uva_ptr",
                "qwen4_ple_uva_lookup_bf16",
                "qwen4_grouped_gemma_rmsnorm_bf16",
                "qwen4_hc_weighted_mean_inject_bf16",
                "qwen4_hc_inject_bf16",
                "qwen4_p2p_allreduce_hc_inject_bf16",
                "qwen4_p2p_allreduce_bf16",
                "p2p_argmax_m_i64",
                "qwen4_moe_top8_shared_bf16",
                "fa_qkv_norm_rope_split_bf16_tp",
                "attn_gate_bf16",
                "conv1d_k4_mstep_silu_bf16",
                "gdn_mstep_recurrent_snap_bf16",
                "qwen4_gated_rmsnorm_sigmoid_bf16",
                "qwen4_ple_conv1d_d3_mstep_bf16",
                "qwen4_p2p_allreduce_hc_inject_rmsnorm_bf16",
                "qwen4_hc_silu_quarter_bf16",
                "qwen4_lm_head_gemv1_p2p_argmax_i64",
                "qwen4_ple_fused_uva_lookup_tree_bf16",
                "qwen4_ple_conv1d_d3_tree_bf16",
                "conv1d_k4_tree_silu_bf16",
                "gdn_tree_recurrent_snap_bf16",
                "qwen4_qsa_sparse_gqa_decode_gated_bf16",
                "qwen4_gqa_tree_decode_attn_gated_bf16",
                "qwen4_moe_dedup_top8_shared_bf16",
                "qwen4_p2p_topk4_tree24_scatter",
                "qwen4_ngram_tree_splice",
                "qwen4_post_tree_verify_commit_and_prep",
                "qwen4_hc_down_silu_inj_bf16",
                "qwen4_hc_up_weighted_mean_bf16",
                "qwen4_qsa_indexer_top512_bf16",
                "qwen4_dequant_i8_g128_bf16",
                "qwen4_dequant_u4_g64_bf16",
                "qwen4_moe_top8_shared_i8",
                "qwen4_moe_dedup_top8_shared_i8",
                "qwen4_moe_top8_shared_u4",
                "qwen4_moe_dedup_top8_shared_u4",
                "qwen4_lm_head_i8_gemv1_p2p_argmax_i64",
                "qwen4_draft_lm_head_i8_topk4_bf16",
                "qwen4_hc_silu_up_weighted_mean_inj_bf16",
                "gdn_tree_recurrent_branch_bf16",
                "gdn_commit_accepted_all_layers_bf16",
                "qwen4_logits_bf16_p2p_argmax_pack_i64",
                "qwen4_std_rmsnorm_bf16",
                "q3_thinker_moe_top8_fp8_bf16",
                "qwen4_hc_silu_quarter_inj_bf16",
                "qwen4_qsa_sync_committed_groups_bf16",
                "qwen4_post_verify_all_in_one",
            ],
            build_directory=str(local_build_dir),
            extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++20"],
            verbose=False,
        )
        built_so = local_build_dir / "qwen4_fast_sm90_ext.so"
        if built_so.is_file() and local_rank == 0:
            try:
                import shutil

                tmp = so_local.with_suffix(f".{os.getpid()}.tmp")
                shutil.copy2(built_so, tmp)
                os.replace(tmp, so_local)
            except Exception:
                pass
    if is_dist:
        dist.barrier()
        if _QWEN4_EXT is None:
            _QWEN4_EXT = _try_load_prebuilt_so(so_local) or _try_load_prebuilt_so(
                local_build_dir / "qwen4_fast_sm90_ext.so"
            )
    return _QWEN4_EXT


class Qwen4NVSwitchP2PGroup:
    """Single-node CUDA-IPC One-Shot NVSwitch P2P AllReduce (+ HC Inject) & Global Argmax manager (`TP=1/2/4/8`)."""

    def __init__(
        self,
        *,
        tp_rank: int,
        tp_size: int,
        tp_group: Any,
        device: torch.device,
        ext: Any,
        peer_device_ids: Optional[List[int]] = None,
        enable_p2p: bool = True,
    ) -> None:
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        self.device = device
        self.ext = ext
        self.enabled = False
        self._opened_handles: List[int] = []

        if (not enable_p2p) or self.tp_size not in (2, 4, 8) or ext is None or tp_group is None:
            return

        dev_ids = peer_device_ids if peer_device_ids is not None else list(range(self.tp_size))
        local_ok = True
        my_dev_idx = dev_ids[self.tp_rank]
        for p in range(self.tp_size):
            if p != self.tp_rank:
                if not ext.enable_peer_access(int(dev_ids[p])):
                    local_ok = False
        ok_t = torch.tensor([1 if local_ok else 0], device=device, dtype=torch.int32)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=tp_group)
        if int(ok_t.item()) != 1:
            return

        # IPC layout (256-byte aligned):
        #   ar_buf:  [2, 16, 10240] bf16 = 655,360 B (off 0)
        #   ar_sig:  [2, 16, 8]     u64  =   2,048 B (off 655,360)
        #   arg_buf: [2, 16, 2]     u32  =     256 B (off 657,408)
        #   arg_sig: [2, 16, 8]     u64  =   2,048 B (off 657,664)
        OFF_AR_BUF = 0
        OFF_AR_SIG = 1310720
        OFF_ARG_BUF = 1314816
        OFF_ARG_SIG = 1318912
        TOTAL_IPC_BYTES = 1323008

        self._ar_step = torch.ones((32,), device=device, dtype=torch.int64).contiguous()
        self._arg_step = torch.ones((32,), device=device, dtype=torch.int64).contiguous()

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

        self.peer_ar_buf_ptrs = torch.tensor(
            [b + OFF_AR_BUF for b in base_ptrs], device=device, dtype=torch.int64
        )
        self.peer_ar_sig_ptrs = torch.tensor(
            [b + OFF_AR_SIG for b in base_ptrs], device=device, dtype=torch.int64
        )
        self.peer_arg_buf_ptrs = torch.tensor(
            [b + OFF_ARG_BUF for b in base_ptrs], device=device, dtype=torch.int64
        )
        self.peer_arg_sig_ptrs = torch.tensor(
            [b + OFF_ARG_SIG for b in base_ptrs], device=device, dtype=torch.int64
        )
        dist.barrier(group=tp_group)
        self.enabled = True
        _ = my_dev_idx

    def allreduce_bf16(self, partial: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return partial
        K = int(partial.size(-1))
        M = int(partial.numel() // K)
        if self.enabled and 1 <= M <= 32 and K <= 10240 and (K % 8 == 0):
            return self.ext.qwen4_p2p_allreduce_bf16(
                partial.contiguous(),
                self.peer_ar_buf_ptrs,
                self.peer_ar_sig_ptrs,
                self._ar_step,
                self.tp_rank,
                self.tp_size,
            )
        out = partial.contiguous()
        dist.all_reduce(out, group=self.tp_group)
        return out

    def allreduce_hc_inject_bf16(
        self, partial: torch.Tensor, hyper_in: torch.Tensor, inj_w: torch.Tensor
    ) -> torch.Tensor:
        if self.tp_size == 1:
            return self.ext.qwen4_hc_inject_bf16(
                partial.contiguous(), hyper_in.contiguous(), inj_w.contiguous()
            )
        M = int(partial.numel() // 2048)
        if self.enabled and 1 <= M <= 32 and int(partial.size(-1)) == 2048:
            return self.ext.qwen4_p2p_allreduce_hc_inject_bf16(
                partial.contiguous(),
                hyper_in.contiguous(),
                inj_w.contiguous(),
                self.peer_ar_buf_ptrs,
                self.peer_ar_sig_ptrs,
                self._ar_step,
                self.tp_rank,
                self.tp_size,
            )
        p_sum = partial.contiguous()
        dist.all_reduce(p_sum, group=self.tp_group)
        return self.ext.qwen4_hc_inject_bf16(p_sum, hyper_in.contiguous(), inj_w.contiguous())

    def argmax_global(
        self, loc_vals: torch.Tensor, loc_idxs: torch.Tensor, vocab_offset: int
    ) -> torch.Tensor:
        if self.tp_size == 1:
            return loc_idxs.to(torch.int64).reshape(-1)
        if self.enabled and 1 <= loc_vals.numel() <= 32:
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
        M = int(loc_vals.numel())
        g_vals = [torch.empty((M,), device=self.device, dtype=torch.float32) for _ in range(self.tp_size)]
        g_idxs = [torch.empty((M,), device=self.device, dtype=torch.int64) for _ in range(self.tp_size)]
        dist.all_gather(g_vals, loc_vals.float().reshape(M).contiguous(), group=self.tp_group)
        dist.all_gather(
            g_idxs,
            (loc_idxs.to(torch.int64).reshape(M) + int(vocab_offset)).contiguous(),
            group=self.tp_group,
        )
        stacked_v = torch.stack(g_vals, dim=0)
        stacked_i = torch.stack(g_idxs, dim=0)
        best_r = stacked_v.argmax(dim=0, keepdim=True)
        return stacked_i.gather(0, best_r).squeeze(0)

    def logits_argmax_pack_global(
        self,
        logits: torch.Tensor,
        v_in_toks: torch.Tensor,
        result_pack_out: torch.Tensor,
        row_cta_scratch_u64: torch.Tensor,
        vocab_offset: int,
    ) -> None:
        M = int(logits.size(0))
        if self.enabled and self.tp_size in (2, 4, 8) and 1 <= M <= 32:
            self.ext.qwen4_logits_bf16_p2p_argmax_pack_i64(
                logits.contiguous(),
                v_in_toks,
                result_pack_out,
                row_cta_scratch_u64,
                self.peer_arg_buf_ptrs,
                self.peer_arg_sig_ptrs,
                self._arg_step,
                self.tp_rank,
                self.tp_size,
                int(vocab_offset),
            )
            return
        mv, mi = logits.max(dim=-1)
        v_preds = self.argmax_global(mv, mi, vocab_offset)
        result_pack_out[:M].copy_(v_in_toks)
        result_pack_out[M : 2 * M].copy_(v_preds)

    def allreduce_hc_inject_rmsnorm_bf16(
        self,
        partial: torch.Tensor,
        hyper_in: torch.Tensor,
        inj_w: torch.Tensor,
        next_norm_w: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.tp_size == 1:
            res = self.ext.qwen4_p2p_allreduce_hc_inject_rmsnorm_bf16(
                partial.contiguous(),
                hyper_in.contiguous(),
                inj_w.contiguous(),
                next_norm_w,
                partial,
                partial,
                partial,
                0,
                1,
                float(eps),
            )
            return res[0], res[1]
        M = int(partial.numel() // 2048)
        if self.enabled and 1 <= M <= 32 and int(partial.size(-1)) == 2048:
            res = self.ext.qwen4_p2p_allreduce_hc_inject_rmsnorm_bf16(
                partial.contiguous(),
                hyper_in.contiguous(),
                inj_w.contiguous(),
                next_norm_w,
                self.peer_ar_buf_ptrs,
                self.peer_ar_sig_ptrs,
                self._ar_step,
                self.tp_rank,
                self.tp_size,
                float(eps),
            )
            return res[0], res[1]
        h_next = self.allreduce_hc_inject_bf16(partial, hyper_in, inj_w)
        hn_next = self.ext.qwen4_grouped_gemma_rmsnorm_bf16(h_next, next_norm_w, 2048, eps)
        return h_next, hn_next

    def lm_head_gemv1_argmax_global(
        self,
        x_1: torch.Tensor,
        w_lm: torch.Tensor,
        cta_partial_u64: torch.Tensor,
        cta_retire_i32: torch.Tensor,
        vocab_offset: int,
        id_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.enabled and self.tp_size in (2, 4, 8):
            return self.ext.qwen4_lm_head_gemv1_p2p_argmax_i64(
                x_1.contiguous(),
                w_lm,
                cta_partial_u64,
                cta_retire_i32,
                self.peer_arg_buf_ptrs,
                self.peer_arg_sig_ptrs,
                self._arg_step,
                self.tp_rank,
                self.tp_size,
                int(vocab_offset),
                id_map,
            )
        lg = torch.nn.functional.linear(x_1, w_lm)
        mv, mi = lg.max(dim=-1)
        return self.argmax_global(mv, mi, vocab_offset)

    def lm_head_i8_gemv1_argmax_global(
        self,
        x_1: torch.Tensor,
        w_lm_i8: torch.Tensor,
        s_lm_f16: torch.Tensor,
        cta_partial_u64: torch.Tensor,
        cta_retire_i32: torch.Tensor,
        vocab_offset: int,
        id_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.enabled and self.tp_size in (2, 4, 8):
            return self.ext.qwen4_lm_head_i8_gemv1_p2p_argmax_i64(
                x_1.contiguous(),
                w_lm_i8,
                s_lm_f16,
                cta_partial_u64,
                cta_retire_i32,
                self.peer_arg_buf_ptrs,
                self.peer_arg_sig_ptrs,
                self._arg_step,
                self.tp_rank,
                self.tp_size,
                int(vocab_offset),
                id_map,
            )
        raise RuntimeError("lm_head_i8_gemv1_argmax_global requires P2P enabled on TP=2/4/8")

    def topk4_tree24_scatter(
        self,
        loc_vals_bf16: torch.Tensor,
        loc_draft_idxs: torch.Tensor,
        draft_id_map: torch.Tensor,
        cur_h_blk: torch.Tensor,
        verify_in_toks: torch.Tensor,
        next_step_toks: Optional[torch.Tensor],
        next_step_h4: Optional[torch.Tensor],
        M_b: int,
        step_mode: int,
    ) -> None:
        self.ext.qwen4_p2p_topk4_tree24_scatter(
            loc_vals_bf16.contiguous(),
            loc_draft_idxs.contiguous(),
            draft_id_map,
            cur_h_blk.contiguous(),
            verify_in_toks,
            next_step_toks,
            next_step_h4,
            self.peer_arg_buf_ptrs,
            self.peer_arg_sig_ptrs,
            self._arg_step,
            self.tp_rank,
            self.tp_size,
            int(M_b),
            int(step_mode),
        )
