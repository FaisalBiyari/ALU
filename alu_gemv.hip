// SPDX-License-Identifier: GPL-3.0-only
// ============================================================================
// ALU 0.10.0 — fp16 M=1 GEMV for gfx1030 (RDNA2, wave-32)
// ============================================================================
// From-scratch kernel (ownable, no fork provenance). Purpose: replace the
// rocBLAS Cijk path that vLLM 0.34 uses for unquantized fp16 linears at
// decode time (notably the lm_head, 151936x5120 on Qwen3.8-27B) — measured
// 7.07 ms/decode step at ~20% of copy bandwidth in the 2026-11-21 A/B
// profile (R2O's equivalent custom M=1 GEMV does the same work in 2.55 ms).
//
// Design (W6900X, 40 CU, copy 437 GB/s):
//   y[N] = x[1,K] @ W[N,K]^T,  W row-major fp16 (vLLM linear layout)
//   * one WARP per output row: 32 lanes walk K in 16B (8-half) steps, so the
//     warp's loads are fully coalesced (512B contiguous per warp per step);
//   * x is tiny (K halves = 10-12 KB) and L2-resident: re-read per warp, no
//     LDS staging;
//   * fp32 accumulation via 4 x fdot2 per 16B (v_dot2_f32_f16);
//   * optional K-split for small N (grid would underfill the CU): fp32 slab
//     [KSPLIT, N] + reduce kernel (same pattern as the W4A16 decode path);
//   * no atomics, no LDS.
//
// Graph-capture safety: slab allocations use the ext's immortal-buffer
// machinery (g_capturing / g_immortal, defined in the w4a16 ext TU, same .so)
// so pointers are fixed across CUDA-graph replays.
// ============================================================================
#include <torch/extension.h>
#include "csrc/alu_native_checks.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdint>
#include <unordered_map>
#include <algorithm>

// Capture state + immortal table live in the w4a16 ext TU (same .so) at
// GLOBAL scope — declare them here at global scope too (NOT inside an
// anonymous namespace, or the symbols get mangled per-TU).
extern std::atomic<int> g_capturing;
extern std::unordered_map<long, torch::Tensor> g_immortal;

namespace {

__device__ inline float dot8(const uint4 wv, const uint4 xv) {
    // 8-half dot via 4 x v_dot2_f32_f16 (RDNA2 fp16 dot, fp32 accum)
    const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
    const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
    float a0 = __builtin_amdgcn_fdot2(w2[0], x2[0], 0.f, false);
    float a1 = __builtin_amdgcn_fdot2(w2[1], x2[1], 0.f, false);
    float a2 = __builtin_amdgcn_fdot2(w2[2], x2[2], 0.f, false);
    float a3 = __builtin_amdgcn_fdot2(w2[3], x2[3], 0.f, false);
    return (a0 + a1) + (a2 + a3);
}

// One warp computes one row: lanes stride K by 32*8 halves.
// Split z covers K range [z*kchunk, (z+1)*kchunk); K == kchunk*ksplit.
__global__ void alu_fp16_gemv_kernel(
    const __half* __restrict__ x,    // [K]
    const __half* __restrict__ w,    // [N, K] row-major
    __half* __restrict__ out,        // [N]          (ksplit==1)
    float* __restrict__ slab,        // [KSPLIT, N]  (ksplit>1)
    const int N, const int K, const int kchunk, const int ksplit)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= N) return;

    const int k0 = blockIdx.z * kchunk;
    const uint4* wp =
        reinterpret_cast<const uint4*>(w + (long)warp * K) + (k0 >> 3);
    const uint4* xp = reinterpret_cast<const uint4*>(x) + (k0 >> 3);
    const int ksteps = kchunk >> 3;   // kchunk % 8 == 0 guaranteed by gate

    float acc = 0.f;
    #pragma unroll 4
    for (int s = 0; s < ksteps; s += 32) {
        const int i = s + lane;
        if (i < ksteps)
            acc += dot8(wp[i], xp[i]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xffffffffffffffffULL, acc, off);

    if (lane == 0) {
        if (ksplit == 1)
            out[warp] = __float2half(acc);
        else
            slab[(long)blockIdx.z * N + warp] = acc;
    }
}

__global__ void alu_fp16_gemv_reduce(
    const float* __restrict__ slab, __half* __restrict__ out,
    const int N, const int ksplit)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float a = 0.f;
    #pragma unroll 4
    for (int s = 0; s < ksplit; ++s) a += slab[(long)s * N + i];
    out[i] = __float2half(a);
}

int env_int_gemv(const char* name, int dflt) {
    return alu_native::env_int(name, dflt, 0, 65535);
}

} // namespace

// M=1 fp16 GEMV: out[N] = x[1,K] @ W[N,K]^T.
// K-split is enabled for small N so the grid fills the 40 CUs.
torch::Tensor alu_fp16_gemv(torch::Tensor x, torch::Tensor w) {
    alu_native::packed(x, x, at::kHalf, "x");
    alu_native::packed(w, x, at::kHalf, "w");
    TORCH_CHECK(x.dim() == 2 && x.size(0) == 1 && w.dim() == 2, "expected x[1,K], w[N,K]");
    alu_native::dim(x.size(1), "K"); alu_native::dim(w.size(0), "N");
    c10::DeviceGuard guard(x.device());
    const int K = x.size(1);
    const int N = w.size(0);
    TORCH_CHECK(w.size(1) == K, "shape mismatch");
    TORCH_CHECK(K % 8 == 0 && K > 0, "K must be a positive multiple of 8");
    TORCH_CHECK(N > 0, "N must be positive");

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int dev = x.get_device();
    // 2-D [1, N] — the vllm linear-layer contract (stock
    // rocm_unquantized_gemm returns [M, N]); 1-D breaks the sampler.
    auto out = torch::empty({1, N}, torch::TensorOptions()
        .dtype(torch::kFloat16).device(torch::kCUDA, dev));

    // K-split budget: small N would underfill the CU; aim for >= 512 total
    // row-warps of parallelism (8 warps/block). kchunk must divide K and be
    // a multiple of 8.
    int ksplit = env_int_gemv("ALU_GEMV_KSPLIT", 0);
    if (ksplit == 0) {
        if (N >= 4096) {
            ksplit = 1;
        } else {
            const long blocks_n = (N + 7) / 8;
            ksplit = (int)std::min<long>((512 + blocks_n - 1) / blocks_n,
                                         (long)(K / 512));
            ksplit = std::max(ksplit, 1);
            while (ksplit > 1 &&
                   (K % ksplit != 0 || (K / ksplit) % 8 != 0))
                --ksplit;
        }
    }
    TORCH_CHECK(alu_native::split_ok(K, ksplit), "GEMV split must divide K with eight-element alignment");
    TORCH_CHECK((int64_t)ksplit * N <= INT_MAX, "GEMV split index range exceeded");
    const int kchunk = K / ksplit;

    torch::Tensor slab; // retain allocation through all dependent launches
    float* slabp = nullptr;
    if (ksplit > 1) {
        const bool capturing = g_capturing.load() == 1;
        if (capturing) {
            // immortal slab: fixed pointer across graph replays
            const long key = (long)dev | 0x10000000000L |
                             ((long)N << 8) | (long)ksplit;
            auto it = g_immortal.find(key);
            if (it != g_immortal.end()) {
                slab = it->second;
            } else {
                slab = torch::zeros({(long)ksplit, N}, torch::TensorOptions()
                    .dtype(torch::kFloat32).device(torch::kCUDA, dev));
                g_immortal.emplace(key, slab);
            }
            slabp = slab.data_ptr<float>();
        } else {
            slab = torch::zeros({(long)ksplit, N}, torch::TensorOptions()
                .dtype(torch::kFloat32).device(torch::kCUDA, dev));
            slabp = slab.data_ptr<float>();
        }
    }

    const int warps_per_block = 8;   // 256 threads
    const long gx = (N + warps_per_block - 1) / warps_per_block;
    alu_fp16_gemv_kernel<<<dim3(gx, 1, ksplit), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr()),
        reinterpret_cast<const __half*>(w.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()), slabp,
        N, K, kchunk, ksplit);
    alu_native::launch_check("GEMV launch");
    if (ksplit > 1) {
        const int rb = 256;
        alu_fp16_gemv_reduce<<<(N + rb - 1) / rb, rb, 0, stream>>>(
            slabp, reinterpret_cast<__half*>(out.data_ptr()), N, ksplit);
        alu_native::launch_check("GEMV split reduction");
    }
    return out;
}

// ============================================================================
// alu_ba_gemv — fp16 small-N GEMV/GEMM for the GDN in_proj_ba family
// ============================================================================
// y[M, N] = x[M, K] @ W[N, K]^T   (W row-major fp16)
//
// WHY: Qwen3.8's GDN layers carry an UNQUANTIZED merged gate linear
// in_proj_ba (per rank N=48, K=5120). vLLM 0.34 dispatches it to rocBLAS
// Cijk — 27 us/call at M=1, 48 GDN layers per decode step = 1.3 ms/step
// (2026-11-22 pf1k profile: 48 Cijk_Alik + 48 Cijk_H_PostGSU per step,
// 1:1 with gdn_dec_v4). The same Cijk appears in the mamba-align partial
// steps (17-21/step). R2O runs the equivalent through its skinny-GEMM
// path at ~0 ms. This kernel does the same work in ~4-5 us (491 KB of W
// is the whole job; latency/launch-bound at Cijk, memory-bound here).
//
// Design (W6900X, 40 CU, wave-32):
//   * grid (ceil(N/16), M, ksplit), 256 threads (8 warps);
//   * a block covers a 16-col n-tile, one row m, one K-slice z;
//   * each warp owns 2 cols; lanes stride K in 16B (8-half) steps so both
//     the x and W loads are fully coalesced;
//   * fp32 accumulation via fdot2 (shared dot8 helper above);
//   * ksplit>1 (only when M*blocks_n < 40, i.e. M=1): fp32 slab
//     [M, KSPLIT, N] + reduce, immortal path under CUDA-graph capture;
//   * M large (prefill): ksplit=1, direct to out, grid fills the CUs.
// ============================================================================
namespace {

__global__ void alu_ba_gemv_kernel(
    const __half* __restrict__ x,    // [M, K]
    const __half* __restrict__ w,    // [N, K] row-major
    __half* __restrict__ out,        // [M, N]        (ksplit == 1)
    float* __restrict__ slab,        // [M, KSPLIT, N] (ksplit > 1)
    const __half* __restrict__ b,    // [N] or nullptr (bias, direct path only)
    const int N, const int K, const int kchunk, const int ksplit)
{
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.y;
    const int c0 = blockIdx.x * 16 + warp_in_block * 2;   // this warp's cols

    const bool has0 = (c0 < N);
    const bool has1 = (c0 + 1 < N);

    const uint4* xp = reinterpret_cast<const uint4*>(x + (long)m * K);
    const uint4* w0 = has0
        ? reinterpret_cast<const uint4*>(w + (long)c0 * K) : nullptr;
    const uint4* w1 = has1
        ? reinterpret_cast<const uint4*>(w + (long)(c0 + 1) * K) : nullptr;

    const int k0 = blockIdx.z * kchunk;
    xp += (k0 >> 3);
    if (w0) w0 += (k0 >> 3);
    if (w1) w1 += (k0 >> 3);
    const int ksteps = kchunk >> 3;   // kchunk % 8 == 0 (host gate)

    float acc0 = 0.f, acc1 = 0.f;
    #pragma unroll 4
    for (int s = 0; s < ksteps; s += 32) {
        const int i = s + lane;
        if (i < ksteps) {
            const uint4 xv = xp[i];
            if (has0) acc0 += dot8(w0[i], xv);
            if (has1) acc1 += dot8(w1[i], xv);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffffffffffULL, acc0, off);
        acc1 += __shfl_xor_sync(0xffffffffffffffffULL, acc1, off);
    }
    if (lane == 0) {
        const long base = (long)m * N;
        if (ksplit == 1) {
            if (has0)
                out[base + c0] = __float2half(acc0 + (b ? __half2float(b[c0]) : 0.f));
            if (has1)
                out[base + c0 + 1] = __float2half(acc1 + (b ? __half2float(b[c0 + 1]) : 0.f));
        } else {
            // slab is [M, KSPLIT, N]: idx = ((m*ksplit) + z)*N + c
            // bias is applied in the reduce kernel (fp32 domain)
            const long sbase = ((long)m * ksplit + blockIdx.z) * N;
            if (has0) slab[sbase + c0] = acc0;
            if (has1) slab[sbase + c0 + 1] = acc1;
        }
    }
}

__global__ void alu_ba_gemv_reduce(
    const float* __restrict__ slab, __half* __restrict__ out,
    const __half* __restrict__ b,    // [N] or nullptr
    const int M, const int N, const int ksplit)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (i >= total) return;
    const int m = i / N, n = i - m * N;
    const long sbase = (long)m * ksplit * N + n;
    float a = 0.f;
    #pragma unroll 4
    for (int z = 0; z < ksplit; ++z) a += slab[sbase + (long)z * N];
    out[i] = __float2half(a + (b ? __half2float(b[n]) : 0.f));
}

} // namespace

// ============================================================================
// alu_ba_any — the PRODUCTION dispatch for small fp16 linears (vLLM 0.34).
//
// WHY THIS SHAPE: the forward-level Python hook must be torch.compile
// friendly. Every data-dependent condition (M range, contiguity, N range,
// dtype checks on runtime values) placed in the Python gate risks being
// resolved against the compile-time shape (vLLM first compiles at the
// 8192-token chunk, where M > 4096 makes the gate false and the stock
// branch gets baked into the graph for ALL later replays, including
// M=1 decode). So the Python side tests only per-LAYER CONSTANTS
// (weight dtype/dim, bias presence) and calls this op unconditionally;
// ALL runtime eligibility lives here in C++, where it is evaluated on the
// real tensor at every launch. Ineligible shapes fall back to at::mm /
// at::addmm — bit-compatible with the stock unquantized path.
//
// Kernel eligibility: fp16, 2-D, contiguous, x[M,K] @ W[N,K]^T with
// 1 <= N <= 128, 1 <= M <= 1024, K % 8 == 0, K <= 16384. (M > 1024:
// Cijk wins at large M — measured 245 us vs ~860 us at M=8192.)
// bias: 1-D fp16 [N]; numel()==0 means "no bias".
// ============================================================================
torch::Tensor alu_ba_any(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    const bool has_bias = bias.defined() && bias.numel() > 0;
    const bool elig =
        x.is_cuda() && w.device() == x.device() &&
        x.dtype() == torch::kFloat16 && w.dtype() == torch::kFloat16 &&
        x.dim() == 2 && w.dim() == 2 &&
        x.is_contiguous() && w.is_contiguous() &&
        alu_native::aligned(x) && alu_native::aligned(w) &&
        w.size(1) == x.size(1) &&
        w.size(0) >= 1 && w.size(0) <= 128 &&
        x.size(1) % 8 == 0 && x.size(1) > 0 && x.size(1) <= 16384 &&
        x.size(0) >= 1 && x.size(0) <= 1024 &&
        (!has_bias || (bias.device() == x.device() && bias.dtype() == torch::kFloat16 &&
                       bias.is_contiguous() &&
                       (int)bias.numel() == w.size(0)));
    if (!elig) {
        // Stock-equivalent path (what the unquantized linear would do).
        // The model contract guarantees x.dtype() == w.dtype() (both come
        // from the model dtype); anything else is a caller error, and the
        // stock F.linear would fail identically — fail clearly instead.
        TORCH_CHECK(x.dtype() == w.dtype(),
                    "ba_any: x and w dtype mismatch (", x.dtype(),
                    " vs ", w.dtype(), ")");
        if (has_bias)
            return at::addmm(bias, x, w.t());
        return at::mm(x, w.t());
    }

    c10::DeviceGuard guard(x.device());
    const int M = x.size(0);
    const int N = w.size(0);
    const int K = x.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int dev = x.get_device();
    auto out = torch::empty({(long)M, (long)N}, torch::TensorOptions()
        .dtype(torch::kFloat16).device(torch::kCUDA, dev));
    const __half* bp = has_bias
        ? reinterpret_cast<const __half*>(bias.data_ptr()) : nullptr;

    // K-split only when the (n-tile, M) grid would underfill the 40 CUs
    // (i.e. M=1). kchunk must divide K and stay a multiple of 8.
    int ksplit = env_int_gemv("ALU_BA_KSPLIT", 0);
    const long blocks_n = (N + 15) / 16;
    if (ksplit == 0) {
        if ((long)M * blocks_n >= 40) {
            ksplit = 1;
        } else {
            ksplit = (int)std::min<long>(
                (40 + (long)M * blocks_n - 1) / ((long)M * blocks_n),
                (long)(K / 256));
            ksplit = std::max(ksplit, 1);
            while (ksplit > 1 &&
                   (K % ksplit != 0 || (K / ksplit) % 8 != 0))
                --ksplit;
        }
    }
    TORCH_CHECK(alu_native::split_ok(K, ksplit), "GEMV split must divide K with eight-element alignment");
    TORCH_CHECK((int64_t)ksplit * N <= INT_MAX, "GEMV split index range exceeded");
    const int kchunk = K / ksplit;

    torch::Tensor slab; // retain allocation through all dependent launches
    float* slabp = nullptr;
    if (ksplit > 1) {
        const bool capturing = g_capturing.load() == 1;
        if (capturing) {
            const long key = ((long)dev << 40) | (1L << 39) |
                             ((long)N << 32) | ((long)ksplit << 24) |
                             (long)M;
            auto it = g_immortal.find(key);
            if (it != g_immortal.end()) {
                slab = it->second;
            } else {
                slab = torch::zeros({(long)M, (long)ksplit, (long)N},
                    torch::TensorOptions()
                        .dtype(torch::kFloat32).device(torch::kCUDA, dev));
                g_immortal.emplace(key, slab);
            }
            slabp = slab.data_ptr<float>();
        } else {
            slab = torch::zeros({(long)M, (long)ksplit, (long)N},
                torch::TensorOptions()
                    .dtype(torch::kFloat32).device(torch::kCUDA, dev));
            slabp = slab.data_ptr<float>();
        }
    }

    alu_ba_gemv_kernel<<<dim3(blocks_n, (unsigned)M, (unsigned)ksplit), 256,
                         0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr()),
        reinterpret_cast<const __half*>(w.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()), slabp, bp,
        N, K, kchunk, ksplit);
    alu_native::launch_check("BA GEMV launch");
    if (ksplit > 1) {
        const int total = M * N;
        const int rb = 256;
        alu_ba_gemv_reduce<<<(total + rb - 1) / rb, rb, 0, stream>>>(
            slabp, reinterpret_cast<__half*>(out.data_ptr()), bp,
            M, N, ksplit);
        alu_native::launch_check("BA GEMV split reduction");
    }
    return out;
}

// Legacy 2-arg entry (no bias) — kept for the standalone bench tooling.
torch::Tensor alu_ba_gemv(torch::Tensor x, torch::Tensor w) {
    return alu_ba_any(x, w, torch::Tensor());
}
