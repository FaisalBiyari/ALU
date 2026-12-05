// SPDX-License-Identifier: GPL-3.0-only
// gdn_fwd_h2 — GDN (Gated-Delta-Net) chunked-prefill STATE-UPDATE kernel,
// REV2: register-resident state + packed fp16 dot (fdot2) + 48 workgroups.
//
// FROM SCRATCH for gfx1030 (RDNA2, 60 CUs). Built from the recurrence;
// validated against the real stock FLA Triton stage + an independent Python
// reference (3-way harness). Not a port: own code, own thread mapping.
//
// REV2 design (fixes the 14x LDS-traffic bound of rev1):
//   * state S[32 v][128 k] fp32 lives IN REGISTERS: each of the 256 threads
//     (16x16 grid of (ty,tx)) holds a 2x8 tile (v = ty*2+i, k = tx*8+e).
//     Zero state LDS traffic (rev1 re-read the whole 32KB state tile through
//     LDS every chunk).
//   * __builtin_amdgcn_fdot2 packs two half2 -> float FMA pairs into one
//     instruction (RDNA2 v_fdot2_f32): 2x the FMAs of scalar half-FMA.
//   * grid (V/32 = 4, Hv = 12) = 48 workgroups = 80% of the 60 CUs
//     (rev1: 24 WGs = 40%).
//   * LDS: 24KB union. GEMM1 stages W as half2 [64 t][64 k-pair] (16KB) and
//     the transposed state (from registers) as half2 [64 k-pair][32 v] (8KB);
//     GEMM2 reuses the union for the gated-v transpose [32 t-pair][32 v]
//     (4KB) + K as half2 [32 t-pair][128 k] (16KB). Staging discipline:
//     GEMM1 -> sync -> stage GEMM2 (aliases dead GEMM1 region) + epilogue ->
//     sync -> GEMM2 -> sync.
//
// Recurrence (per value-head h; state S is [V,K] fp32; chunk BT=64, K=V=128):
//   S = h0 (or 0)
//   for c in 0..NT-1:
//       h[c]  = S                                (state ENTERING chunk, fp16)
//       b_v   = U[c] - W[c] @ S^T               (W[64,K], S[V,K])
//       v_new = b_v                             (UN-scaled, fp16) [FLA order]
//       gl    = exp(g_last);  gate[tt] = exp(g_last - g[tt])
//       S     = gl * S + K[c]^T @ (b_v * gate)  (K[64,K])
//   final_state = S
//
// GQA: value-head h (Hv=12) reads key-head hk = h // (Hv/Hk) (Hk=4).
//
// LDS bank analysis (all <= 2-way): GEMM1 W-reads broadcast within tx (addr
// independent of tx) and 2-way across the two ty of a wave; hT2/k2b reads are
// 2-way; state never touches LDS.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include "csrc/alu_native_checks.hpp"
#include <c10/core/DeviceGuard.h>
#include <ATen/ATen.h>
#include <c10/hip/HIPStream.h>

namespace py = pybind11;

#define BT   64
#define VS   32          // V-rows per workgroup (V/VS = 4 WGs)
#define KDM  128
#define VDM  128
#define NW   256         // 16 x 16 (ty, tx)

typedef __attribute__((ext_vector_type(2))) _Float16 h2;   // packed fp16 pair

// packed dot: c + a.x*b.x + a.y*b.y   (RDNA2 v_fdot2_f32)
__device__ __forceinline__ float fdot2(const h2 a, const h2 b, float c) {
    return __builtin_amdgcn_fdot2(a, b, c, false);
}

__device__ __forceinline__ _Float16 half_wr(float a) { return (_Float16)a; }

__global__ void __launch_bounds__(NW) gdn_fwd_h2_kernel(
    const _Float16* __restrict__ k,   // [T, Hk, K] fp16 (pre-normed)
    const _Float16* __restrict__ w,   // [T, Hv, K] fp16
    const _Float16* __restrict__ u,   // [T, Hv, V] fp16
    const float*     __restrict__ g,  // [T, Hv] fp32 (chunk cumsum, nat log)
    const float*     __restrict__ h0, // [Hv, V, K] fp32 or null
    _Float16*        __restrict__ h,  // [NT, Hv, V, K] fp16
    _Float16*        __restrict__ vn, // [T, Hv, V] fp16
    float*           __restrict__ ht, // [Hv, V, K] fp32 or null
    int T, int Hv, int Hk)
{
    const int i_h = blockIdx.y;
    const int vs  = blockIdx.x;
    const int hk  = i_h / (Hv / Hk);
    const int NT  = (T + BT - 1) / BT;
    const int t   = threadIdx.x;
    const int ty  = t >> 4, tx = t & 15;
    const int vbase = vs * VS;

    __shared__ union {
        struct { h2 w2[BT * (KDM / 2)]; h2 hT2[(KDM / 2) * VS]; };  // 24KB
        struct { h2 vT2[(BT / 2) * VS];  h2 k2b[(BT / 2) * KDM]; }; // 20KB
    } L;

    // ---- state in registers: S[i][e] = S[v = ty*2+i][k = tx*8+e] ----
    float S[2][8];
    if (h0) {
        const float* h0b = h0 + ((size_t)i_h * VDM + vbase) * KDM;
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                S[i][e] = h0b[(size_t)(ty * 2 + i) * KDM + tx * 8 + e];
    } else {
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                S[i][e] = 0.f;
    }

    const _Float16* wg = w + (size_t)i_h * KDM;
    const _Float16* kg = k + (size_t)hk * KDM;
    const _Float16* ug = u + (size_t)i_h * VDM + vbase;
    const float*     gg = g + i_h;

    for (int c = 0; c < NT; ++c) {
        const int t0 = c * BT;
        const int li = ((t0 + BT < T) ? t0 + BT : T) - 1;
        const float gl  = gg[(size_t)li * Hv];
        const float decl = expf(gl);

        // ---- 1. store h[c] = S (fp16)  (h is [NT, Hv, V, K]) ----
        {
            _Float16* hb = h + ((size_t)c * Hv + i_h) * (size_t)VDM * KDM
                              + (size_t)vbase * KDM;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                _Float16* row = hb + (size_t)(ty * 2 + i) * KDM + tx * 8;
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    row[e] = half_wr(S[i][e]);
            }
        }
        // ---- 2. stage W -> w2 (half2 [t][k-pair]), state -> hT2 ----
        for (int idx = t; idx < BT * (KDM / 2); idx += NW) {
            int m = idx / (KDM / 2), k2 = idx % (KDM / 2);
            const bool ok = (t0 + m) < T;
            h2 v{half_wr(0.f), half_wr(0.f)};
            if (ok) {
                const _Float16* r = wg + (size_t)(t0 + m) * Hv * KDM + 2 * k2;
                v = h2{r[0], r[1]};
            }
            L.w2[idx] = v;
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vl = ty * 2 + i;
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                L.hT2[(tx * 4 + q) * VS + vl] = h2{half_wr(S[i][2 * q]),
                                                   half_wr(S[i][2 * q + 1])};
        }
        __syncthreads();

        // ---- 3. GEMM1: v8[i4][j] = sum_k W[m][k] * S[n][k] ----
        //  m = ty*4+i4 (4 tt rows), n = tx*2+j (2 v cols); reduce over 64 k-pairs
        float v8[4][2] = {};
        {
            const int m0 = ty * 4, n0 = tx * 2;
            #pragma unroll 4
            for (int k2 = 0; k2 < KDM / 2; ++k2) {
                h2 av[4], bv[2];
                #pragma unroll
                for (int i4 = 0; i4 < 4; ++i4)
                    av[i4] = L.w2[(m0 + i4) * (KDM / 2) + k2];
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    bv[j] = L.hT2[k2 * VS + n0 + j];
                #pragma unroll
                for (int i4 = 0; i4 < 4; ++i4)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j)
                        v8[i4][j] = fdot2(av[i4], bv[j], v8[i4][j]);
            }
        }
        __syncthreads();              // GEMM1 done reading w2/hT2

        // ---- 4. stage K -> k2b (half2 [t-pair][k])  (aliases dead w2/hT2) ----
        for (int idx = t; idx < (BT / 2) * KDM; idx += NW) {
            int t2 = idx / KDM, kk = idx % KDM;
            const bool ok0 = (t0 + 2 * t2) < T, ok1 = (t0 + 2 * t2 + 1) < T;
            const _Float16* r0 = kg + (size_t)(t0 + 2 * t2) * Hk * KDM + kk;
            const _Float16* r1 = kg + (size_t)(t0 + 2 * t2 + 1) * Hk * KDM + kk;
            L.k2b[idx] = h2{ok0 ? r0[0] : half_wr(0.f),
                            ok1 ? r1[0] : half_wr(0.f)};
        }
        // ---- 5. epilogue: v_new = U - W@S^T (unscaled out); gate; decay S ----
        {
            #pragma unroll
            for (int i4 = 0; i4 < 4; ++i4) {
                const int m = ty * 4 + i4;
                const bool ok = (t0 + m) < T;
                const float gate = ok ? expf(gl - gg[(size_t)(t0 + m) * Hv]) : 0.f;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int vn_loc = tx * 2 + j;
                    const float vraw = (ok ? (float)ug[(size_t)(t0 + m) * Hv * VDM + vn_loc]
                                           : 0.f) - v8[i4][j];
                    const float gated = vraw * gate;
                    h2* pp = reinterpret_cast<h2*>(&L.vT2[((ty * 4 + i4) >> 1) * VS + vn_loc]);
                    if ((i4 & 1) == 0) pp->x = half_wr(gated);
                    else               pp->y = half_wr(gated);
                    if (ok)
                        vn[((size_t)(t0 + m) * Hv + i_h) * VDM + vbase + vn_loc] =
                            half_wr(vraw);
                }
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    S[i][e] *= decl;
        }
        __syncthreads();              // vT2/k2b visible; S decay done (regs)

        // ---- 6. GEMM2: S[i][e] += sum_t K[t][k] * vg[t][v]  (reduce 32 t-pairs) ----
        {
            const int v0 = ty * 2, c0 = tx * 8;
            #pragma unroll 4
            for (int t2 = 0; t2 < BT / 2; ++t2) {
                h2 av[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    av[i] = L.vT2[t2 * VS + v0 + i];
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        S[i][e] = fdot2(av[i], L.k2b[t2 * KDM + c0 + e], S[i][e]);
            }
        }
        __syncthreads();
    }
    __syncthreads();                  // last-chunk GEMM2 reads of k2b/vT2 done
    if (ht) {
        float* htp = ht + ((size_t)i_h * VDM + vbase) * KDM;
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                htp[(size_t)(ty * 2 + i) * KDM + tx * 8 + e] = S[i][e];
    }
}

static void gdn_fwd_h(torch::Tensor k, torch::Tensor w, torch::Tensor u,
                      torch::Tensor g, c10::optional<torch::Tensor> h0,
                      torch::Tensor h, torch::Tensor vn,
                      c10::optional<torch::Tensor> ht)
{
    TORCH_CHECK(k.is_cuda() && k.dtype() == torch::kFloat16, "k: cuda fp16");
    for (const auto& t : {k, w, u, h, vn})
        TORCH_CHECK(t.device() == k.device() && t.scalar_type() == torch::kHalf && t.is_contiguous(),
                    "GDN fwd_h k/w/u/h/vn must be contiguous same-device FP16");
    TORCH_CHECK(g.device() == k.device() && g.scalar_type() == torch::kFloat32 && g.is_contiguous(),
                "GDN fwd_h g must be contiguous same-device FP32");
    if (h0) TORCH_CHECK(h0->device() == k.device() && h0->scalar_type() == torch::kFloat32 && h0->is_contiguous(),
                       "GDN fwd_h h0 must be contiguous same-device FP32");
    if (ht) TORCH_CHECK(ht->device() == k.device() && ht->scalar_type() == torch::kFloat32 && ht->is_contiguous(),
                       "GDN fwd_h ht must be contiguous same-device FP32");
    TORCH_CHECK(k.dim() == 3 && w.dim() == 3 && u.dim() == 3 && h.dim() == 4 && vn.dim() == 3,
                "GDN fwd_h tensor ranks mismatch");
    c10::DeviceGuard guard(k.device());
    alu_native::dim(k.size(0), "T"); alu_native::dim(k.size(1), "Hk");
    alu_native::dim(u.size(1), "Hv");
    TORCH_CHECK(u.size(1)<=65535, "GDN fwd_h grid out of range");
    int T  = k.size(0);
    int Hk = k.size(1);
    int Hv = u.size(1);
    TORCH_CHECK(k.size(2) == KDM && u.size(2) == VDM, "K=V=128");
    TORCH_CHECK(T > 0 && Hk > 0 && Hv > 0 && Hv % Hk == 0, "invalid GDN head layout");
    TORCH_CHECK(w.size(0)==T && w.size(1)==Hv && w.size(2)==KDM && u.size(0)==T &&
                g.numel()==(int64_t)T*Hv && vn.sizes()==u.sizes(), "GDN fwd_h input/output shape mismatch");
    TORCH_CHECK(h.size(1)==Hv && h.size(2)==VDM && h.size(3)==KDM, "GDN h shape mismatch");
    for (const auto& state : {h0, ht})
        if (state) TORCH_CHECK(state->dim()==3 && state->size(0)==Hv && state->size(1)==VDM && state->size(2)==KDM,
                               "GDN FP32 state must have shape [Hv,V,K]");

    const float* h0p = h0 ? h0->data_ptr<float>() : nullptr;
    float*       htp = ht ? ht->data_ptr<float>() : nullptr;
    dim3 grid(VDM / VS, Hv);
    dim3 block(NW);
    TORCH_CHECK(h.size(0) == (T + BT - 1) / BT, "h[0] == NT");

    size_t smem = 4 * (BT * (KDM / 2) + (KDM / 2) * VS);  // union size (24KB)
    hipStream_t st = at::cuda::getCurrentCUDAStream(
        (c10::DeviceIndex)at::cuda::current_device()).stream();
   hipLaunchKernelGGL(( gdn_fwd_h2_kernel), dim3(grid), dim3(block), smem, st, 
        (const _Float16*)k.data_ptr(), (const _Float16*)w.data_ptr(),
        (const _Float16*)u.data_ptr(), g.data_ptr<float>(), h0p,
        (_Float16*)h.data_ptr(), (_Float16*)vn.data_ptr(), htp, T, Hv, Hk);
    alu_native::launch_check("GDN fwd_h launch");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("GDN_PREFILL_VALIDATION_ABI") = 1;
    m.def("gdn_fwd_h", &gdn_fwd_h,
          "GDN chunked-prefill state update v2 (from-scratch gfx1030)",
          py::arg("k"), py::arg("w"), py::arg("u"), py::arg("g"),
          py::arg("h0") = c10::nullopt, py::arg("h"), py::arg("vn"),
          py::arg("ht") = c10::nullopt);
    m.attr("__version__") = "0.9.4-gdnfwh2";
}
