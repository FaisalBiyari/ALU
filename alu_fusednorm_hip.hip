// SPDX-License-Identifier: GPL-3.0-only
// alu_fusednorm.hip — ALU-native fused (add +) RMSNorm for gfx1030/RDNA2.
// Built FROM SCRATCH (no import of stock/triton/reference-stack kernels). One block per
// output row; 8-wide (16B) coalesced fp16 loads; fp32 ACCUMULATE; fp16 out.
//
// Matches stock vLLM GemmaRMSNorm numerics EXACTLY (the variant Qwen3.8 uses):
//   x32 = (float)x + (float)residual          (add; skipped when residual None)
//   residual_out = (fp16)x32
//   var  = mean_i(x32^2)                      (fp32)
//   rstd = rsqrt(var + eps)
//   normed = (fp16)((x32 * rstd) * ((float)weight[i] + 1.0f))
// The +1 is folded into the kernel (stock does self.weight.float()+1.0 on the
// caller side); weight is passed as the RAW fp16 parameter.
//
// Two entry points:
//   fused_add_rmsnorm(x, residual, weight, eps) -> (normed, residual_out)
//   rmsnorm(x, weight, eps)                     -> normed
// Shape-generic (any H%8==0, any row count) so the GENERAL wheel covers every
// model's hidden size.
#include <torch/extension.h>
#include "csrc/alu_native_checks.hpp"
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>

namespace alu {
constexpr int WAVE = 32;

struct NormParams {
    const _Float16* x;         // [R,H]
    const _Float16* residual;  // [R,H] or nullptr
    const _Float16* weight;    // [H]  (raw, +1 folded in-kernel)
    _Float16* normed;          // [R,H]
    _Float16* residual_out;    // [R,H] or nullptr
    int R, H;
    float eps;
    int has_residual;
};

// block = 256 threads (8 waves). Each thread grid-strides over H/8 vec8 slots.
__global__ void __launch_bounds__(256) fused_norm_k(NormParams p) {
    const int H = p.H;
    const int nslots = H >> 3;              // 8 fp16 per vec8 (16B)
    const size_t row = blockIdx.x;
    const _Float16* xrow = p.x + (size_t)row * H;
    const _Float16* rrow = p.residual ? (p.residual + (size_t)row * H) : nullptr;
    _Float16* outrow = p.normed + (size_t)row * H;
    _Float16* resrow = p.residual_out ? (p.residual_out + (size_t)row * H) : nullptr;

    // ---- pass 1: s = x + residual (fp32); accumulate sumsq; write residual_out
    // NB: rrow may be null (no-residual path) — NEVER read it unless has_residual.
    float sumsq = 0.f;
    for (int slot = threadIdx.x; slot < nslots; slot += blockDim.x) {
        int i = slot << 3;                  // element offset
        uint4 xv = reinterpret_cast<const uint4*>(xrow + i)[0];
        const _Float16* xh = reinterpret_cast<const _Float16*>(&xv);
        float s[8];
        if (p.has_residual) {
            uint4 rv = reinterpret_cast<const uint4*>(rrow + i)[0];
            const _Float16* rh = reinterpret_cast<const _Float16*>(&rv);
            uint4 out;
            _Float16* oh = reinterpret_cast<_Float16*>(&out);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s[j] = (float)xh[j] + (float)rh[j];
                sumsq += s[j] * s[j];
                oh[j] = ( _Float16)s[j];    // residual_out = x32
            }
            reinterpret_cast<uint4*>(resrow + i)[0] = out;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s[j] = (float)xh[j];
                sumsq += s[j] * s[j];
            }
        }
    }

    // ---- block reduce sumsq over 256 threads
    __shared__ float wsum[256 / WAVE];
#pragma unroll
    for (int m = 16; m > 0; m >>= 1)
        sumsq += __shfl_xor_sync(0xffffffffffffffffull, sumsq, m);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) wsum[warp] = sumsq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 256 / WAVE) ? wsum[lane] : 0.f;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1)
            v += __shfl_xor_sync(0xffffffffffffffffull, v, m);
        if (lane == 0) wsum[0] = rsqrtf(v / (float)H + p.eps);
    }
    __syncthreads();
    const float rstd = wsum[0];

    // ---- pass 2: normed = (s * rstd) * (weight + 1)  [recompute s]
    // Stock native impl does this ALL in fp32 (x*rstd in fp32, * fp32 weight,
    // single final round to fp16). We match: fp32 through, one fp16 store.
    // (The only residual diff vs stock is the variance-reduction ORDER, ~2 ULP.)
    for (int slot = threadIdx.x; slot < nslots; slot += blockDim.x) {
        int i = slot << 3;
        uint4 xv = reinterpret_cast<const uint4*>(xrow + i)[0];
        uint4 wv = reinterpret_cast<const uint4*>(p.weight + i)[0];
        const _Float16* xh = reinterpret_cast<const _Float16*>(&xv);
        const _Float16* wh = reinterpret_cast<const _Float16*>(&wv);
        uint4 out;
        _Float16* oh = reinterpret_cast<_Float16*>(&out);
        if (p.has_residual) {
            uint4 rv = reinterpret_cast<const uint4*>(rrow + i)[0];
            const _Float16* rh = reinterpret_cast<const _Float16*>(&rv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float s = (float)xh[j] + (float)rh[j];
                oh[j] = ( _Float16)((s * rstd) * ((float)wh[j] + 1.0f));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float s = (float)xh[j];
                oh[j] = ( _Float16)((s * rstd) * ((float)wh[j] + 1.0f));
            }
        }
        reinterpret_cast<uint4*>(outrow + i)[0] = out;
    }
}

static inline void launch(NormParams p, hipStream_t st) {
   hipLaunchKernelGGL(( fused_norm_k), dim3(p.R), dim3(256), 0, st, p);
}
} // namespace alu

namespace {
at::Tensor rmsnorm_impl(at::Tensor x, at::Tensor weight, at::Tensor residual,
                        double eps, bool has_residual) {
    alu_native::packed(x, x, at::kHalf, "x");
    alu_native::packed(weight, x, at::kHalf, "weight");
    TORCH_CHECK(x.dim() == 2, "x must be [R,H]");
    alu_native::epsilon(eps);
    c10::DeviceGuard guard(x.device());
    const long R = x.size(0), H = x.size(1);
    alu_native::dim(H, "H");
    TORCH_CHECK(R >= 0 && R <= INT_MAX / 4, "R out of range");
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == H, "weight must be [H]");
    TORCH_CHECK(H % 8 == 0, "H must be a multiple of 8");
    if (has_residual) {
        alu_native::packed(residual, x, at::kHalf, "residual");
        TORCH_CHECK(residual.sizes() == x.sizes(), "residual shape mismatch");
    }

    auto stream = at::cuda::getCurrentCUDAStream((c10::DeviceIndex)at::cuda::current_device()).stream();
    auto normed = at::empty({R, H}, x.options());
    alu::NormParams p;
    p.x = (const _Float16*)x.data_ptr();
    p.residual = has_residual ? (const _Float16*)residual.data_ptr() : nullptr;
    p.weight = (const _Float16*)weight.data_ptr();
    p.normed = (_Float16*)normed.data_ptr();
    p.residual_out = nullptr;
    p.R = (int)R; p.H = (int)H; p.eps = (float)eps; p.has_residual = has_residual ? 1 : 0;
    if (R != 0) {
        alu::launch(p, stream);
        alu_native::launch_check("RMSNorm launch");
    }
    return normed;
}

std::tuple<at::Tensor, at::Tensor> fused_add_rmsnorm_impl(at::Tensor x, at::Tensor residual,
                                                          at::Tensor weight, double eps) {
    alu_native::packed(x, x, at::kHalf, "x");
    alu_native::packed(weight, x, at::kHalf, "weight");
    alu_native::packed(residual, x, at::kHalf, "residual");
    TORCH_CHECK(x.dim() == 2, "x must be [R,H]");
    alu_native::epsilon(eps);
    c10::DeviceGuard guard(x.device());
    const long R = x.size(0), H = x.size(1);
    alu_native::dim(H, "H");
    TORCH_CHECK(R >= 0 && R <= INT_MAX / 4, "R out of range");
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == H, "weight must be [H]");
    TORCH_CHECK(residual.sizes() == x.sizes(), "residual shape mismatch");
    TORCH_CHECK(H % 8 == 0, "H must be a multiple of 8");

    auto stream = at::cuda::getCurrentCUDAStream((c10::DeviceIndex)at::cuda::current_device()).stream();
    auto normed = at::empty({R, H}, x.options());
    auto resout = at::empty({R, H}, x.options());
    alu::NormParams p;
    p.x = (const _Float16*)x.data_ptr();
    p.residual = (const _Float16*)residual.data_ptr();
    p.weight = (const _Float16*)weight.data_ptr();
    p.normed = (_Float16*)normed.data_ptr();
    p.residual_out = (_Float16*)resout.data_ptr();
    p.R = (int)R; p.H = (int)H; p.eps = static_cast<float>(eps); p.has_residual = 1;
    if (R != 0) {
        alu::launch(p, stream);
        alu_native::launch_check("RMSNorm launch");
    }
    return {normed, resout};
}
} // anon

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("NORM_VALIDATION_ABI") = 1;
    m.def("fused_add_rmsnorm", [](at::Tensor x, at::Tensor residual, at::Tensor weight, double eps)
          { return fused_add_rmsnorm_impl(x, residual, weight, eps); },
          "ALU-native fused add+RMSNorm (Gemma, +1 folded): returns (normed, residual_out).",
          py::arg("x"), py::arg("residual"), py::arg("weight"), py::arg("eps") = 1e-6);
    m.def("rmsnorm", [](at::Tensor x, at::Tensor weight, double eps)
          { return rmsnorm_impl(x, weight, {}, eps, false); },
          "ALU-native RMSNorm (Gemma, +1 folded): returns normed.",
          py::arg("x"), py::arg("weight"), py::arg("eps") = 1e-6);
    m.attr("__version__") = "0.9.3revC";
}
