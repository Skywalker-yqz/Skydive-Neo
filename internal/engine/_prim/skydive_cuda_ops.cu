/*
 * SM90 fused MatNested-G8 CUDA kernels (`skydive_cuda_ops.cu`)
 *
 * Includes:
 *   1. `rht128_fused_bf16`               : Pure-register warp-shuffle 128-pt FWHT + sign multiply
 *   2. `dequant_c8_g128_to_bf16`         : Ultra-fast on-the-fly uint8 C_8 + fp16 scale -> BF16 W_q
 *                                          (zero int64/fp32 intermediate; used by FrozenMatGPTQLinear fwd & bwd!)
 *   3. `mat_nested_g8_quant_fwd`         : On-the-fly FP32 w_latent -> uint8 C_8 -> C_p -> BF16 W_q + s
 *   4. `mat_ewgs_hardclip_grad_inplace`  : Zero-alloc in-place EWGS / HardClip backward
 *   5. `fused_blockwise_8bit_adamw_step` : Pure-CUDA 256-elem blockwise 8-bit AdamW
 */
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

// ============================================================================
// 1. Pure-Register Warp-Shuffle 128-Point FWHT + Sign Multiply (0 SMEM)
// ============================================================================
__global__ void rht128_fused_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ su,
    __nv_bfloat16* __restrict__ out,
    int64_t n_rows,
    int K,
    bool sign_before
) {
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    const int n_blks_per_row = K >> 7;
    const int64_t warp_id = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t total_warps = n_rows * n_blks_per_row;
    if (warp_id >= total_warps) return;

    const int64_t row = warp_id / n_blks_per_row;
    const int blk = (int)(warp_id % n_blks_per_row);
    const int col_base = (blk << 7) + (lane << 2);
    const int64_t offset = row * K + col_base;

    const uint2 raw_x = *reinterpret_cast<const uint2*>(inp + offset);
    const uint2 raw_s = *reinterpret_cast<const uint2*>(su + col_base);
    const __nv_bfloat16* bx = reinterpret_cast<const __nv_bfloat16*>(&raw_x);
    const __nv_bfloat16* bs = reinterpret_cast<const __nv_bfloat16*>(&raw_s);

    float v0 = __bfloat162float(bx[0]);
    float v1 = __bfloat162float(bx[1]);
    float v2 = __bfloat162float(bx[2]);
    float v3 = __bfloat162float(bx[3]);
    const float s0 = __bfloat162float(bs[0]);
    const float s1 = __bfloat162float(bs[1]);
    const float s2 = __bfloat162float(bs[2]);
    const float s3 = __bfloat162float(bs[3]);

    if (sign_before) {
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
    }

    {
        float a0 = v0 + v1, a1 = v0 - v1;
        float a2 = v2 + v3, a3 = v2 - v3;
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

    if (!sign_before) {
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
    }

    uint2 out_u;
    __nv_bfloat16* bo = reinterpret_cast<__nv_bfloat16*>(&out_u);
    bo[0] = __float2bfloat16(v0);
    bo[1] = __float2bfloat16(v1);
    bo[2] = __float2bfloat16(v2);
    bo[3] = __float2bfloat16(v3);
    *reinterpret_cast<uint2*>(out + offset) = out_u;
}

torch::Tensor rht128_fused_bf16(torch::Tensor inp, torch::Tensor su, bool sign_before) {
    CHECK_CUDA(inp); CHECK_CUDA(su);
    CHECK_CONTIGUOUS(inp); CHECK_CONTIGUOUS(su);
    const c10::cuda::CUDAGuard device_guard(inp.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(inp.scalar_type() == torch::kBFloat16, "inp must be bf16");
    TORCH_CHECK(su.scalar_type() == torch::kBFloat16, "su must be bf16");
    const int K = (int)inp.size(-1);
    TORCH_CHECK((K & 127) == 0 && su.numel() == K, "K must be multiple of 128 and match su");
    const int64_t n_rows = inp.numel() / K;
    auto out = torch::empty_like(inp);
    const int64_t total_warps = n_rows * (K >> 7);
    const int warps_per_block = 8;
    const int threads = warps_per_block * 32;
    const int blocks = (int)((total_warps + warps_per_block - 1) / warps_per_block);
    if (blocks > 0) {
        rht128_fused_bf16_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(su.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            n_rows, K, sign_before
        );
    }
    return out;
}

// ============================================================================
// 2. Ultra-Fast Frozen Canonical uint8 C_8 + FP16 Scale -> BF16 W_q Dequant
//    1 warp (32 lanes) processes 1 group of 128 weights (4 weights/lane).
//    Zero int64/fp32 intermediate allocations; exact bit-slice C_p = C_8 >> (8-p).
// ============================================================================
__global__ void dequant_c8_g128_to_bf16_kernel(
    const uint8_t* __restrict__ c8,
    const __half* __restrict__ sc,
    const float* __restrict__ lut_g,
    __nv_bfloat16* __restrict__ out,
    int64_t total_groups,
    int shift,
    int lut_len
) {
    __shared__ float s_lut[256];
    for (int i = threadIdx.x; i < lut_len; i += blockDim.x) {
        s_lut[i] = lut_g[i];
    }
    __syncthreads();

    const int64_t gid = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (gid >= total_groups) return;

    const float s = __half2float(sc[gid]);
    const int64_t base = (gid << 7) + (lane << 2);
    const uint32_t packed = *reinterpret_cast<const uint32_t*>(c8 + base);

    const uint32_t i0 = (packed & 0xFFu) >> shift;
    const uint32_t i1 = ((packed >> 8) & 0xFFu) >> shift;
    const uint32_t i2 = ((packed >> 16) & 0xFFu) >> shift;
    const uint32_t i3 = ((packed >> 24) & 0xFFu) >> shift;

    uint2 out_u;
    __nv_bfloat16* bo = reinterpret_cast<__nv_bfloat16*>(&out_u);
    bo[0] = __float2bfloat16(s * s_lut[i0]);
    bo[1] = __float2bfloat16(s * s_lut[i1]);
    bo[2] = __float2bfloat16(s * s_lut[i2]);
    bo[3] = __float2bfloat16(s * s_lut[i3]);
    *reinterpret_cast<uint2*>(out + base) = out_u;
}

torch::Tensor dequant_c8_g128_to_bf16(
    torch::Tensor c8,
    torch::Tensor scale_fp16,
    torch::Tensor lut,
    int bits
) {
    CHECK_CUDA(c8); CHECK_CUDA(scale_fp16); CHECK_CUDA(lut);
    CHECK_CONTIGUOUS(c8); CHECK_CONTIGUOUS(scale_fp16); CHECK_CONTIGUOUS(lut);
    const c10::cuda::CUDAGuard device_guard(c8.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(c8.scalar_type() == torch::kUInt8, "c8 must be uint8");
    TORCH_CHECK(scale_fp16.scalar_type() == torch::kHalf, "scale_fp16 must be fp16");
    TORCH_CHECK(lut.scalar_type() == torch::kFloat32, "lut must be fp32");
    TORCH_CHECK(bits == 2 || bits == 3 || bits == 4 || bits == 8, "bits must be 2, 3, 4, or 8");
    const int64_t N = c8.size(0);
    const int64_t K = c8.size(1);
    TORCH_CHECK((K & 127) == 0, "K must be multiple of 128");
    const int64_t total_groups = N * (K >> 7);
    TORCH_CHECK(scale_fp16.numel() == total_groups, "scale_fp16 numel mismatch");

    auto out = torch::empty({N, K}, c8.options().dtype(torch::kBFloat16));
    const int shift = 8 - bits;
    const int lut_len = 1 << bits;
    const int warps_per_block = 8;
    const int threads = warps_per_block * 32;
    const int blocks = (int)((total_groups + warps_per_block - 1) / warps_per_block);
    if (blocks > 0) {
        dequant_c8_g128_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
            c8.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(scale_fp16.data_ptr<at::Half>()),
            lut.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            total_groups, shift, lut_len
        );
    }
    return out;
}

// ============================================================================
// 3. Fused MatNested-G8 Quantizer Forward (for Trainable S QAT & Q0 QAT)
// ============================================================================
__device__ __forceinline__ int searchsorted_right_255(const float* __restrict__ T8, float z) {
    int lo = 0;
    int hi = 255;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int mid = (lo + hi) >> 1;
        if (T8[mid] <= z) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__global__ void mat_nested_g8_g128_kernel(
    const float* __restrict__ W,
    const float* __restrict__ alpha_t,
    const float* __restrict__ T8_g,
    const float* __restrict__ Lp_g,
    __nv_bfloat16* __restrict__ Wq_out,
    float* __restrict__ s_out,
    uint8_t* __restrict__ c8_out,
    int64_t total_groups,
    int shift,
    int lut_len,
    bool has_alpha,
    bool write_c8
) {
    __shared__ float sT8[256];
    __shared__ float sLp[256];
    for (int i = threadIdx.x; i < 255; i += blockDim.x) sT8[i] = T8_g[i];
    for (int i = threadIdx.x; i < lut_len; i += blockDim.x) sLp[i] = Lp_g[i];
    __syncthreads();

    const int64_t gid = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (gid >= total_groups) return;

    const int64_t base = (gid << 7) + (lane << 2);
    const float4 v = *reinterpret_cast<const float4*>(W + base);

    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    }
    float s = sqrtf(fmaxf(ss * (1.0f / 128.0f), 1e-16f));
    if (has_alpha) s *= alpha_t[gid];
    if (lane == 0) s_out[gid] = s;
    const float inv_s = 1.0f / fmaxf(s, 1e-8f);

    const int c0 = searchsorted_right_255(sT8, v.x * inv_s);
    const int c1 = searchsorted_right_255(sT8, v.y * inv_s);
    const int c2 = searchsorted_right_255(sT8, v.z * inv_s);
    const int c3 = searchsorted_right_255(sT8, v.w * inv_s);

    if (write_c8) {
        const uint32_t packed = (uint32_t)c0 | ((uint32_t)c1 << 8) | ((uint32_t)c2 << 16) | ((uint32_t)c3 << 24);
        *reinterpret_cast<uint32_t*>(c8_out + base) = packed;
    }

    uint2 out_u;
    __nv_bfloat16* bo = reinterpret_cast<__nv_bfloat16*>(&out_u);
    bo[0] = __float2bfloat16(s * sLp[c0 >> shift]);
    bo[1] = __float2bfloat16(s * sLp[c1 >> shift]);
    bo[2] = __float2bfloat16(s * sLp[c2 >> shift]);
    bo[3] = __float2bfloat16(s * sLp[c3 >> shift]);
    *reinterpret_cast<uint2*>(Wq_out + base) = out_u;
}

std::vector<torch::Tensor> mat_nested_g8_quant_fwd(
    torch::Tensor W,
    c10::optional<torch::Tensor> alpha_t,
    torch::Tensor T8,
    torch::Tensor Lp,
    int group_size,
    int bits,
    bool return_c8
) {
    CHECK_CUDA(W); CHECK_CUDA(T8); CHECK_CUDA(Lp);
    CHECK_CONTIGUOUS(W); CHECK_CONTIGUOUS(T8); CHECK_CONTIGUOUS(Lp);
    const c10::cuda::CUDAGuard device_guard(W.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(W.scalar_type() == torch::kFloat32, "W must be fp32");
    TORCH_CHECK(group_size == 128 && (W.size(1) & 127) == 0, "Only group_size=128 supported in skydive_cuda_ops");
    const int64_t M = W.size(0);
    const int64_t K = W.size(1);
    const int64_t n_grp = K >> 7;
    const int64_t total_groups = M * n_grp;

    auto Wq = torch::empty({M, K}, W.options().dtype(torch::kBFloat16));
    auto s_out = torch::empty({M, n_grp}, W.options().dtype(torch::kFloat32));
    auto c8_out = return_c8 ? torch::empty({M, K}, W.options().dtype(torch::kUInt8))
                            : torch::empty({0}, W.options().dtype(torch::kUInt8));

    const bool has_alpha = alpha_t.has_value() && alpha_t.value().numel() > 0;
    const float* alpha_ptr = has_alpha ? alpha_t.value().contiguous().data_ptr<float>() : nullptr;
    const int shift = 8 - bits;
    const int lut_len = 1 << bits;
    const int warps_per_block = 8;
    const int threads = warps_per_block * 32;
    const int blocks = (int)((total_groups + warps_per_block - 1) / warps_per_block);
    if (blocks > 0) {
        mat_nested_g8_g128_kernel<<<blocks, threads, 0, stream>>>(
            W.data_ptr<float>(), alpha_ptr, T8.data_ptr<float>(), Lp.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(Wq.data_ptr<at::BFloat16>()),
            s_out.data_ptr<float>(),
            return_c8 ? c8_out.data_ptr<uint8_t>() : nullptr,
            total_groups, shift, lut_len, has_alpha, return_c8
        );
    }
    return {Wq, s_out, c8_out};
}

// ============================================================================
// 4. Zero-Alloc In-Place EWGS / HardClip Backward
// ============================================================================
__global__ void mat_ewgs_hardclip_grad_kernel(
    float* __restrict__ grad_w,
    const float* __restrict__ W,
    const __nv_bfloat16* __restrict__ Wq,
    const float* __restrict__ s,
    int64_t total_elems,
    int group_size,
    float ewgs_delta,
    float hardclip_hw
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const int64_t gid = idx / group_size;
    const float sc = fmaxf(s[gid], 1e-8f);
    const float w = W[idx];
    const float wq = __bfloat162float(Wq[idx]);
    float g = grad_w[idx];
    if (hardclip_hw > 0.0f) {
        if (fabsf(w) > hardclip_hw * sc) {
            grad_w[idx] = 0.0f;
            return;
        }
    }
    if (ewgs_delta != 0.0f) {
        const float err = (w - wq) / sc;
        const float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        const float mult = fmaxf(0.25f, fminf(2.5f, 1.0f + ewgs_delta * sgn * err));
        g *= mult;
    }
    grad_w[idx] = g;
}

void mat_ewgs_hardclip_grad_inplace(
    torch::Tensor grad_w,
    torch::Tensor W,
    torch::Tensor Wq,
    torch::Tensor s,
    int group_size,
    float ewgs_delta,
    float hardclip_hw
) {
    CHECK_CUDA(grad_w); CHECK_CUDA(W); CHECK_CUDA(Wq); CHECK_CUDA(s);
    CHECK_CONTIGUOUS(grad_w); CHECK_CONTIGUOUS(W); CHECK_CONTIGUOUS(Wq); CHECK_CONTIGUOUS(s);
    const c10::cuda::CUDAGuard device_guard(W.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t total = W.numel();
    const int gs = (group_size <= 0) ? (int)W.size(1) : group_size;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    if (blocks > 0) {
        mat_ewgs_hardclip_grad_kernel<<<blocks, threads, 0, stream>>>(
            grad_w.data_ptr<float>(), W.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(Wq.data_ptr<at::BFloat16>()),
            s.data_ptr<float>(), total, gs, ewgs_delta, hardclip_hw
        );
    }
}

// ============================================================================
// 5. Pure-CUDA 256-Elem Blockwise 8-Bit AdamW (Native FP32 or BF16 Grad + Multi-Tensor!)
// ============================================================================
__device__ __forceinline__ float _load_grad_f32(const float* __restrict__ g, int64_t idx) {
    return g[idx];
}
__device__ __forceinline__ float _load_grad_f32(const __nv_bfloat16* __restrict__ g, int64_t idx) {
    return __bfloat162float(g[idx]);
}

template <typename GradT>
__global__ void fused_blockwise_8bit_adamw_kernel(
    float* __restrict__ p,
    const GradT* __restrict__ g,
    int8_t* __restrict__ m_q,
    uint8_t* __restrict__ sv_q,
    float* __restrict__ m_scale,
    float* __restrict__ sv_scale,
    int64_t numel,
    float lr, float b1, float b2, float eps, float wd,
    float inv_bc1, float inv_sqrt_bc2, float grad_scale
) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t idx = (int64_t)blk * 256 + tid;

    __shared__ float red_m[256];
    __shared__ float red_sv[256];

    float m_new = 0.0f;
    float sv_new = 0.0f;
    if (idx < numel) {
        const float ms = m_scale[blk];
        const float vs = sv_scale[blk];
        const float m_old = (float)m_q[idx] * ms;
        const float sv_old = (float)sv_q[idx] * vs;
        const float v_old = sv_old * sv_old;

        const float gi = _load_grad_f32(g, idx) * grad_scale;
        m_new = b1 * m_old + (1.0f - b1) * gi;
        const float v_new = b2 * v_old + (1.0f - b2) * gi * gi;
        sv_new = sqrtf(fmaxf(v_new, 0.0f));

        const float m_hat = m_new * inv_bc1;
        const float sv_hat = sv_new * inv_sqrt_bc2;
        float pi = p[idx];
        if (wd != 0.0f) pi *= (1.0f - lr * wd);
        pi -= lr * m_hat / (sv_hat + eps);
        p[idx] = pi;
    }

    red_m[tid] = fabsf(m_new);
    red_sv[tid] = sv_new;
    __syncthreads();
    for (int s = 128; s >= 1; s >>= 1) {
        if (tid < s) {
            red_m[tid] = fmaxf(red_m[tid], red_m[tid + s]);
            red_sv[tid] = fmaxf(red_sv[tid], red_sv[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        m_scale[blk] = fmaxf(red_m[0] / 127.0f, 1e-12f);
        sv_scale[blk] = fmaxf(red_sv[0] / 255.0f, 1e-12f);
    }
    __syncthreads();

    if (idx < numel) {
        const float ms_new = m_scale[blk];
        const float vs_new = sv_scale[blk];
        int mq = (int)rintf(m_new / ms_new);
        mq = mq < -127 ? -127 : (mq > 127 ? 127 : mq);
        int svq = (int)rintf(sv_new / vs_new);
        svq = svq < 0 ? 0 : (svq > 255 ? 255 : svq);
        m_q[idx] = (int8_t)mq;
        sv_q[idx] = (uint8_t)svq;
    }
}

static inline void _launch_adamw_one(
    torch::Tensor p, torch::Tensor g,
    torch::Tensor m_q, torch::Tensor sv_q,
    torch::Tensor m_scale, torch::Tensor sv_scale,
    float lr, float b1, float b2, float eps, float wd,
    int64_t step, float grad_scale, cudaStream_t stream
) {
    CHECK_CUDA(p); CHECK_CUDA(g); CHECK_CUDA(m_q); CHECK_CUDA(sv_q);
    CHECK_CONTIGUOUS(p); CHECK_CONTIGUOUS(g);
    const int64_t numel = p.numel();
    const int blocks = (int)((numel + 255) / 256);
    if (blocks <= 0) return;
    const float inv_bc1 = 1.0f / (1.0f - powf(b1, (float)step));
    const float inv_sqrt_bc2 = 1.0f / sqrtf(1.0f - powf(b2, (float)step));
    if (g.scalar_type() == torch::kBFloat16) {
        fused_blockwise_8bit_adamw_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            p.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(g.data_ptr<at::BFloat16>()),
            m_q.data_ptr<int8_t>(), sv_q.data_ptr<uint8_t>(),
            m_scale.data_ptr<float>(), sv_scale.data_ptr<float>(),
            numel, lr, b1, b2, eps, wd, inv_bc1, inv_sqrt_bc2, grad_scale
        );
    } else {
        TORCH_CHECK(g.scalar_type() == torch::kFloat32, "grad must be fp32 or bf16");
        fused_blockwise_8bit_adamw_kernel<float><<<blocks, 256, 0, stream>>>(
            p.data_ptr<float>(), g.data_ptr<float>(),
            m_q.data_ptr<int8_t>(), sv_q.data_ptr<uint8_t>(),
            m_scale.data_ptr<float>(), sv_scale.data_ptr<float>(),
            numel, lr, b1, b2, eps, wd, inv_bc1, inv_sqrt_bc2, grad_scale
        );
    }
}

void fused_blockwise_8bit_adamw_step(
    torch::Tensor p, torch::Tensor g,
    torch::Tensor m_q, torch::Tensor sv_q,
    torch::Tensor m_scale, torch::Tensor sv_scale,
    float lr, float b1, float b2, float eps, float wd,
    int step, float grad_scale
) {
    const c10::cuda::CUDAGuard device_guard(p.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    _launch_adamw_one(p, g, m_q, sv_q, m_scale, sv_scale, lr, b1, b2, eps, wd, (int64_t)step, grad_scale, stream);
}

void fused_blockwise_8bit_adamw_multi_step(
    std::vector<torch::Tensor> ps,
    std::vector<torch::Tensor> gs,
    std::vector<torch::Tensor> m_qs,
    std::vector<torch::Tensor> sv_qs,
    std::vector<torch::Tensor> m_scales,
    std::vector<torch::Tensor> sv_scales,
    float lr, float b1, float b2, float eps, float wd,
    std::vector<int64_t> steps,
    float grad_scale
) {
    const size_t n = ps.size();
    if (n == 0) return;
    TORCH_CHECK(gs.size() == n && m_qs.size() == n && sv_qs.size() == n &&
                m_scales.size() == n && sv_scales.size() == n && steps.size() == n,
                "multi_step vector size mismatch");
    const c10::cuda::CUDAGuard device_guard(ps[0].device());
    auto stream = at::cuda::getCurrentCUDAStream();
    for (size_t i = 0; i < n; ++i) {
        _launch_adamw_one(
            ps[i], gs[i], m_qs[i], sv_qs[i], m_scales[i], sv_scales[i],
            lr, b1, b2, eps, wd, steps[i], grad_scale, stream
        );
    }
}

// ============================================================================
// 6. Fused Gemma RMSNorm (fwd + deterministic atomic-free bwd)
//    y = x * rsqrt(mean(x^2) + eps) * (1 + w)
// ============================================================================
__device__ __forceinline__ float _load_w_f32(const float* __restrict__ w, int c) { return w[c]; }
__device__ __forceinline__ float _load_w_f32(const __nv_bfloat16* __restrict__ w, int c) { return __bfloat162float(w[c]); }

__device__ __forceinline__ float _block_reduce_sum_256(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, m);
    }
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int m = 4; m >= 1; m >>= 1) {
            val += __shfl_xor_sync(0xFFFFFFFFu, val, m);
        }
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

template <typename WeightT>
__global__ void gemma_rms_norm_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const WeightT* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ inv_rms_out,
    int64_t N,
    int D,
    float eps
) {
    __shared__ float smem[8];
    const int64_t row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* xr = x + row * D;
    __nv_bfloat16* yr = y + row * D;

    float ss = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss += v * v;
    }
    const float total_ss = _block_reduce_sum_256(ss, smem);
    const float inv_rms = rsqrtf(total_ss / (float)D + eps);
    if (threadIdx.x == 0) inv_rms_out[row] = inv_rms;

    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        const float s = 1.0f + _load_w_f32(w, c);
        yr[c] = __float2bfloat16(v * inv_rms * s);
    }
}

template <typename WeightT, bool NEED_DW>
__global__ void gemma_rms_norm_bwd_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const WeightT* __restrict__ w,
    const float* __restrict__ inv_rms_in,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_part,
    int64_t N,
    int D
) {
    __shared__ float smem[8];
    float* dw_row = NEED_DW ? (dw_part + (int64_t)blockIdx.x * D) : nullptr;
    if (NEED_DW) {
        for (int c = threadIdx.x; c < D; c += blockDim.x) dw_row[c] = 0.0f;
    }
    for (int64_t row = blockIdx.x; row < N; row += gridDim.x) {
        const __nv_bfloat16* dyr = dy + row * D;
        const __nv_bfloat16* xr = x + row * D;
        __nv_bfloat16* dxr = dx + row * D;
        const float r = inv_rms_in[row];

        float dot = 0.0f;
        for (int c = threadIdx.x; c < D; c += blockDim.x) {
            const float dyf = __bfloat162float(dyr[c]);
            const float xf = __bfloat162float(xr[c]);
            const float s = 1.0f + _load_w_f32(w, c);
            dot += dyf * s * xf;
        }
        const float total_dot = _block_reduce_sum_256(dot, smem);
        const float coeff = total_dot * (r * r) / (float)D;

        for (int c = threadIdx.x; c < D; c += blockDim.x) {
            const float dyf = __bfloat162float(dyr[c]);
            const float xf = __bfloat162float(xr[c]);
            const float s = 1.0f + _load_w_f32(w, c);
            dxr[c] = __float2bfloat16(r * (dyf * s - xf * coeff));
            if (NEED_DW) {
                dw_row[c] += dyf * xf * r;
            }
        }
    }
}

std::vector<torch::Tensor> gemma_rms_norm_fwd(torch::Tensor x, torch::Tensor w, float eps) {
    CHECK_CUDA(x); CHECK_CUDA(w);
    CHECK_CONTIGUOUS(x); CHECK_CONTIGUOUS(w);
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "gemma_rms_norm_fwd requires bf16 x");
    const int D = (int)x.size(-1);
    TORCH_CHECK(w.numel() == D, "weight size mismatch");
    const int64_t N = x.numel() / D;
    auto y = torch::empty_like(x);
    auto inv_rms = torch::empty({N}, x.options().dtype(torch::kFloat32));
    if (N > 0) {
        if (w.scalar_type() == torch::kBFloat16) {
            gemma_rms_norm_fwd_kernel<__nv_bfloat16><<<(int)N, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
                inv_rms.data_ptr<float>(), N, D, eps
            );
        } else {
            TORCH_CHECK(w.scalar_type() == torch::kFloat32, "weight must be bf16 or fp32");
            gemma_rms_norm_fwd_kernel<float><<<(int)N, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                w.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
                inv_rms.data_ptr<float>(), N, D, eps
            );
        }
    }
    return {y, inv_rms};
}

std::vector<torch::Tensor> gemma_rms_norm_bwd(
    torch::Tensor dy, torch::Tensor x, torch::Tensor w, torch::Tensor inv_rms, bool need_dw
) {
    CHECK_CUDA(dy); CHECK_CUDA(x); CHECK_CUDA(w); CHECK_CUDA(inv_rms);
    CHECK_CONTIGUOUS(dy); CHECK_CONTIGUOUS(x); CHECK_CONTIGUOUS(w); CHECK_CONTIGUOUS(inv_rms);
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int D = (int)x.size(-1);
    const int64_t N = x.numel() / D;
    auto dx = torch::empty_like(x);
    torch::Tensor dw;
    if (N == 0) {
        dw = need_dw ? torch::zeros_like(w) : torch::empty({0}, w.options());
        return {dx, dw};
    }
    if (need_dw) {
        const int G = (int)(N < 128 ? N : 128);
        auto dw_part = torch::empty({G, D}, x.options().dtype(torch::kFloat32));
        if (w.scalar_type() == torch::kBFloat16) {
            gemma_rms_norm_bwd_kernel<__nv_bfloat16, true><<<G, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
                inv_rms.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
                dw_part.data_ptr<float>(), N, D
            );
        } else {
            gemma_rms_norm_bwd_kernel<float, true><<<G, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                w.data_ptr<float>(),
                inv_rms.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
                dw_part.data_ptr<float>(), N, D
            );
        }
        dw = dw_part.sum(0).to(w.scalar_type());
    } else {
        if (w.scalar_type() == torch::kBFloat16) {
            gemma_rms_norm_bwd_kernel<__nv_bfloat16, false><<<(int)N, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
                inv_rms.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
                nullptr, N, D
            );
        } else {
            gemma_rms_norm_bwd_kernel<float, false><<<(int)N, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                w.data_ptr<float>(),
                inv_rms.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
                nullptr, N, D
            );
        }
        dw = torch::empty({0}, w.options());
    }
    return {dx, dw};
}

// ============================================================================
// 7. Fused Gated RMSNorm for 48 GDN Layers (y = x * inv_rms * w * silu(z))
// ============================================================================
template <typename WeightT>
__global__ void gated_rms_norm_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const WeightT* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ inv_rms_out,
    int64_t N,
    int D,
    float eps
) {
    // 1 warp (32 lanes) per row -> pure-register reduction for D=128 (0 SMEM!)
    const int64_t row = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const __nv_bfloat16* xr = x + row * D;
    const __nv_bfloat16* zr = z + row * D;
    __nv_bfloat16* yr = y + row * D;

    float ss = 0.0f;
    for (int c = lane; c < D; c += 32) {
        const float xf = __bfloat162float(xr[c]);
        ss += xf * xf;
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    }
    const float inv_rms = rsqrtf(ss / (float)D + eps);
    if (lane == 0) inv_rms_out[row] = inv_rms;

    for (int c = lane; c < D; c += 32) {
        const float xf = __bfloat162float(xr[c]);
        const float zf = __bfloat162float(zr[c]);
        const float wf = _load_w_f32(w, c);
        const float silu_z = zf / (1.0f + expf(-zf));
        yr[c] = __float2bfloat16(xf * inv_rms * wf * silu_z);
    }
}

template <typename WeightT, bool NEED_DW>
__global__ void gated_rms_norm_bwd_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const WeightT* __restrict__ w,
    const float* __restrict__ inv_rms_in,
    __nv_bfloat16* __restrict__ dx,
    __nv_bfloat16* __restrict__ dz,
    float* __restrict__ dw_part,
    int64_t N,
    int D
) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t total_warps = (int64_t)gridDim.x * warps_per_block;
    const int64_t g_warp = (int64_t)blockIdx.x * warps_per_block + wid;

    float* dw_row = NEED_DW ? (dw_part + g_warp * D) : nullptr;
    if (NEED_DW) {
        for (int c = lane; c < D; c += 32) dw_row[c] = 0.0f;
    }

    for (int64_t row = g_warp; row < N; row += total_warps) {
        const __nv_bfloat16* dyr = dy + row * D;
        const __nv_bfloat16* xr = x + row * D;
        const __nv_bfloat16* zr = z + row * D;
        __nv_bfloat16* dxr = dx + row * D;
        __nv_bfloat16* dzr = dz + row * D;
        const float r = inv_rms_in[row];

        float dot = 0.0f;
        for (int c = lane; c < D; c += 32) {
            const float dyf = __bfloat162float(dyr[c]);
            const float xf = __bfloat162float(xr[c]);
            const float zf = __bfloat162float(zr[c]);
            const float wf = _load_w_f32(w, c);
            const float silu_z = zf / (1.0f + expf(-zf));
            dot += dyf * wf * silu_z * xf;
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
        }
        const float coeff = dot * (r * r) / (float)D;

        for (int c = lane; c < D; c += 32) {
            const float dyf = __bfloat162float(dyr[c]);
            const float xf = __bfloat162float(xr[c]);
            const float zf = __bfloat162float(zr[c]);
            const float wf = _load_w_f32(w, c);
            const float sig = 1.0f / (1.0f + expf(-zf));
            const float silu_z = zf * sig;
            const float dsilu = sig * (1.0f + zf * (1.0f - sig));
            const float u = dyf * wf * silu_z;
            dxr[c] = __float2bfloat16(r * (u - xf * coeff));
            dzr[c] = __float2bfloat16(dyf * xf * r * wf * dsilu);
            if (NEED_DW) {
                dw_row[c] += dyf * xf * r * silu_z;
            }
        }
    }
}

std::vector<torch::Tensor> gated_rms_norm_fwd(torch::Tensor x, torch::Tensor z, torch::Tensor w, float eps) {
    CHECK_CUDA(x); CHECK_CUDA(z); CHECK_CUDA(w);
    CHECK_CONTIGUOUS(x); CHECK_CONTIGUOUS(z); CHECK_CONTIGUOUS(w);
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && z.scalar_type() == torch::kBFloat16, "x and z must be bf16");
    const int D = (int)x.size(-1);
    TORCH_CHECK(w.numel() == D && x.numel() == z.numel(), "shape mismatch");
    const int64_t N = x.numel() / D;
    auto y = torch::empty_like(x);
    auto inv_rms = torch::empty({N}, x.options().dtype(torch::kFloat32));
    if (N > 0) {
        const int warps_per_block = 8;
        const int blocks = (int)((N + warps_per_block - 1) / warps_per_block);
        if (w.scalar_type() == torch::kBFloat16) {
            gated_rms_norm_fwd_kernel<__nv_bfloat16><<<blocks, warps_per_block * 32, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
                inv_rms.data_ptr<float>(), N, D, eps
            );
        } else {
            gated_rms_norm_fwd_kernel<float><<<blocks, warps_per_block * 32, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>()),
                w.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
                inv_rms.data_ptr<float>(), N, D, eps
            );
        }
    }
    return {y, inv_rms};
}

std::vector<torch::Tensor> gated_rms_norm_bwd(
    torch::Tensor dy, torch::Tensor x, torch::Tensor z, torch::Tensor w, torch::Tensor inv_rms, bool need_dw
) {
    CHECK_CUDA(dy); CHECK_CUDA(x); CHECK_CUDA(z); CHECK_CUDA(w); CHECK_CUDA(inv_rms);
    CHECK_CONTIGUOUS(dy); CHECK_CONTIGUOUS(x); CHECK_CONTIGUOUS(z); CHECK_CONTIGUOUS(w); CHECK_CONTIGUOUS(inv_rms);
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int D = (int)x.size(-1);
    const int64_t N = x.numel() / D;
    auto dx = torch::empty_like(x);
    auto dz = torch::empty_like(z);
    torch::Tensor dw;
    if (N == 0) {
        dw = need_dw ? torch::zeros_like(w) : torch::empty({0}, w.options());
        return {dx, dz, dw};
    }
    const int warps_per_block = 8;
    if (need_dw) {
        const int blocks = (int)((N + warps_per_block - 1) / warps_per_block);
        const int G = blocks < 64 ? blocks : 64;  // 512 warps -> 512 * D * 4B = 256 KB deterministic partial buf!
        auto dw_part = torch::empty({G * warps_per_block, D}, x.options().dtype(torch::kFloat32));
        if (w.scalar_type() == torch::kBFloat16) {
            gated_rms_norm_bwd_kernel<__nv_bfloat16, true><<<G, warps_per_block * 32, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
                inv_rms.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(dz.data_ptr<at::BFloat16>()),
                dw_part.data_ptr<float>(), N, D
            );
        } else {
            gated_rms_norm_bwd_kernel<float, true><<<G, warps_per_block * 32, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>()),
                w.data_ptr<float>(),
                inv_rms.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(dz.data_ptr<at::BFloat16>()),
                dw_part.data_ptr<float>(), N, D
            );
        }
        dw = dw_part.sum(0).to(w.scalar_type());
    } else {
        const int blocks = (int)((N + warps_per_block - 1) / warps_per_block);
        if (w.scalar_type() == torch::kBFloat16) {
            gated_rms_norm_bwd_kernel<__nv_bfloat16, false><<<blocks, warps_per_block * 32, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
                inv_rms.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(dz.data_ptr<at::BFloat16>()),
                nullptr, N, D
            );
        } else {
            gated_rms_norm_bwd_kernel<float, false><<<blocks, warps_per_block * 32, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>()),
                w.data_ptr<float>(),
                inv_rms.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(dz.data_ptr<at::BFloat16>()),
                nullptr, N, D
            );
        }
        dw = torch::empty({0}, w.options());
    }
    return {dx, dz, dw};
}

// ============================================================================
// 8. Vectorized Fused SwiGLU BF16 (y = silu(g) * u; -33% MLP activation VRAM!)
// ============================================================================
__global__ void swiglu_bf16_fwd_vec4_kernel(
    const uint2* __restrict__ g,
    const uint2* __restrict__ u,
    uint2* __restrict__ y,
    int64_t n_vec4
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) return;
    const uint2 gv = g[idx];
    const uint2 uv = u[idx];
    const __nv_bfloat16* bg = reinterpret_cast<const __nv_bfloat16*>(&gv);
    const __nv_bfloat16* bu = reinterpret_cast<const __nv_bfloat16*>(&uv);
    uint2 yv;
    __nv_bfloat16* by = reinterpret_cast<__nv_bfloat16*>(&yv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gf = __bfloat162float(bg[i]);
        const float uf = __bfloat162float(bu[i]);
        const float sg = gf / (1.0f + expf(-gf));
        by[i] = __float2bfloat16(sg * uf);
    }
    y[idx] = yv;
}

__global__ void swiglu_bf16_bwd_vec4_kernel(
    const uint2* __restrict__ dy,
    const uint2* __restrict__ g,
    const uint2* __restrict__ u,
    uint2* __restrict__ dg,
    uint2* __restrict__ du,
    int64_t n_vec4
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) return;
    const uint2 dyv = dy[idx];
    const uint2 gv = g[idx];
    const uint2 uv = u[idx];
    const __nv_bfloat16* bdy = reinterpret_cast<const __nv_bfloat16*>(&dyv);
    const __nv_bfloat16* bg = reinterpret_cast<const __nv_bfloat16*>(&gv);
    const __nv_bfloat16* bu = reinterpret_cast<const __nv_bfloat16*>(&uv);
    uint2 dgv, duv;
    __nv_bfloat16* bdg = reinterpret_cast<__nv_bfloat16*>(&dgv);
    __nv_bfloat16* bdu = reinterpret_cast<__nv_bfloat16*>(&duv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float dyf = __bfloat162float(bdy[i]);
        const float gf = __bfloat162float(bg[i]);
        const float uf = __bfloat162float(bu[i]);
        const float sig = 1.0f / (1.0f + expf(-gf));
        const float sg = gf * sig;
        const float dsg = sig * (1.0f + gf * (1.0f - sig));
        bdg[i] = __float2bfloat16(dyf * uf * dsg);
        bdu[i] = __float2bfloat16(dyf * sg);
    }
    dg[idx] = dgv;
    du[idx] = duv;
}

torch::Tensor swiglu_bf16_fwd(torch::Tensor g, torch::Tensor u) {
    CHECK_CUDA(g); CHECK_CUDA(u);
    CHECK_CONTIGUOUS(g); CHECK_CONTIGUOUS(u);
    const c10::cuda::CUDAGuard device_guard(g.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(g.scalar_type() == torch::kBFloat16 && u.scalar_type() == torch::kBFloat16, "swiglu requires bf16");
    TORCH_CHECK(g.numel() == u.numel() && (g.numel() & 3) == 0, "swiglu numel must match and be multiple of 4");
    auto y = torch::empty_like(g);
    const int64_t n_vec4 = g.numel() >> 2;
    const int threads = 256;
    const int blocks = (int)((n_vec4 + threads - 1) / threads);
    if (blocks > 0) {
        swiglu_bf16_fwd_vec4_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint2*>(g.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint2*>(u.data_ptr<at::BFloat16>()),
            reinterpret_cast<uint2*>(y.data_ptr<at::BFloat16>()),
            n_vec4
        );
    }
    return y;
}

std::vector<torch::Tensor> swiglu_bf16_bwd(torch::Tensor dy, torch::Tensor g, torch::Tensor u) {
    CHECK_CUDA(dy); CHECK_CUDA(g); CHECK_CUDA(u);
    CHECK_CONTIGUOUS(dy); CHECK_CONTIGUOUS(g); CHECK_CONTIGUOUS(u);
    const c10::cuda::CUDAGuard device_guard(g.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(dy.scalar_type() == torch::kBFloat16 && g.scalar_type() == torch::kBFloat16 && u.scalar_type() == torch::kBFloat16, "swiglu bwd requires bf16");
    TORCH_CHECK(g.numel() == u.numel() && dy.numel() == g.numel() && (g.numel() & 3) == 0, "swiglu bwd numel mismatch");
    auto dg = torch::empty_like(g);
    auto du = torch::empty_like(u);
    const int64_t n_vec4 = g.numel() >> 2;
    const int threads = 256;
    const int blocks = (int)((n_vec4 + threads - 1) / threads);
    if (blocks > 0) {
        swiglu_bf16_bwd_vec4_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint2*>(dy.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint2*>(g.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint2*>(u.data_ptr<at::BFloat16>()),
            reinterpret_cast<uint2*>(dg.data_ptr<at::BFloat16>()),
            reinterpret_cast<uint2*>(du.data_ptr<at::BFloat16>()),
            n_vec4
        );
    }
    return {dg, du};
}

// ============================================================================
// 9. Fused Partial RoPE BF16 (fwd & bwd in 1 kernel, zero split/cat!)
// ============================================================================
__global__ void partial_rope_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    __nv_bfloat16* __restrict__ y,
    int B, int T, int H, int D, int half_rot, int cos_B, bool is_bwd
) {
    const int64_t row = (int64_t)blockIdx.x;
    const int64_t total_rows = (int64_t)B * T * H;
    if (row >= total_rows) return;
    const int h = (int)(row % H);
    const int64_t bt = row / H;
    const int t = (int)(bt % T);
    const int b = (int)(bt / T);
    const int bc = (cos_B == 1) ? 0 : b;

    const __nv_bfloat16* xr = x + row * D;
    __nv_bfloat16* yr = y + row * D;
    const float* cr = cos_t + ((int64_t)bc * T + t) * half_rot;
    const float* sr = sin_t + ((int64_t)bc * T + t) * half_rot;
    const int rot_dim = half_rot << 1;

    for (int j = threadIdx.x; j < half_rot; j += blockDim.x) {
        const float x1 = __bfloat162float(xr[j]);
        const float x2 = __bfloat162float(xr[j + half_rot]);
        const float c = cr[j];
        const float s = is_bwd ? -sr[j] : sr[j];
        yr[j] = __float2bfloat16(x1 * c - x2 * s);
        yr[j + half_rot] = __float2bfloat16(x2 * c + x1 * s);
    }
    for (int j = rot_dim + threadIdx.x; j < D; j += blockDim.x) {
        yr[j] = xr[j];
    }
}

torch::Tensor partial_rope_bf16(torch::Tensor x, torch::Tensor cos_t, torch::Tensor sin_t, int rot_dim, bool is_bwd) {
    CHECK_CUDA(x); CHECK_CUDA(cos_t); CHECK_CUDA(sin_t);
    CHECK_CONTIGUOUS(x); CHECK_CONTIGUOUS(cos_t); CHECK_CONTIGUOUS(sin_t);
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.dim() == 4, "x must be [B,T,H,D] bf16");
    TORCH_CHECK(cos_t.scalar_type() == torch::kFloat32 && sin_t.scalar_type() == torch::kFloat32, "cos/sin must be fp32");
    const int B = (int)x.size(0);
    const int T = (int)x.size(1);
    const int H = (int)x.size(2);
    const int D = (int)x.size(3);
    const int half_rot = rot_dim >> 1;
    const int cos_B = (int)cos_t.size(0);
    TORCH_CHECK((rot_dim & 1) == 0 && rot_dim <= D && (cos_B == 1 || cos_B == B) && cos_t.size(1) == T && cos_t.size(-1) == half_rot, "partial_rope shape mismatch");
    auto y = torch::empty_like(x);
    const int64_t total_rows = (int64_t)B * T * H;
    if (total_rows > 0) {
        const int threads = (D <= 128) ? 128 : 256;
        partial_rope_bf16_kernel<<<(int)total_rows, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            cos_t.data_ptr<float>(), sin_t.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            B, T, H, D, half_rot, cos_B, is_bwd
        );
    }
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rht128_fused_bf16", &rht128_fused_bf16, "Fused warp-shuffle b128 RHT + sign");
    m.def("dequant_c8_g128_to_bf16", &dequant_c8_g128_to_bf16, "Frozen uint8 C_8 + fp16 scale -> BF16 W_q");
    m.def("mat_nested_g8_quant_fwd", &mat_nested_g8_quant_fwd, "Fused MatNested-G8 group-128 quantizer fwd");
    m.def("mat_ewgs_hardclip_grad_inplace", &mat_ewgs_hardclip_grad_inplace, "In-place EWGS/HardClip backward");
    m.def("fused_blockwise_8bit_adamw_step", &fused_blockwise_8bit_adamw_step, "Pure-CUDA 8-bit AdamW (FP32 or native BF16 grad)");
    m.def("fused_blockwise_8bit_adamw_multi_step", &fused_blockwise_8bit_adamw_multi_step, "Multi-tensor Pure-CUDA 8-bit AdamW");
    m.def("gemma_rms_norm_fwd", &gemma_rms_norm_fwd, "Fused Gemma RMSNorm fwd");
    m.def("gemma_rms_norm_bwd", &gemma_rms_norm_bwd, "Fused deterministic Gemma RMSNorm bwd");
    m.def("gated_rms_norm_fwd", &gated_rms_norm_fwd, "Fused warp-shuffle Gated RMSNorm fwd");
    m.def("gated_rms_norm_bwd", &gated_rms_norm_bwd, "Fused deterministic warp-shuffle Gated RMSNorm bwd");
    m.def("swiglu_bf16_fwd", &swiglu_bf16_fwd, "Vectorized Fused SwiGLU BF16 fwd");
    m.def("swiglu_bf16_bwd", &swiglu_bf16_bwd, "Vectorized Fused SwiGLU BF16 bwd");
    m.def("partial_rope_bf16", &partial_rope_bf16, "Fused Partial RoPE BF16 fwd/bwd");
}
