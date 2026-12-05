// SPDX-License-Identifier: GPL-3.0-only
// alu_siluact — from-scratch gfx1030 SwiGLU activation (silu_and_mul).
//
//   x: (M, 2d) fp16 ROW-MAJOR, gate/up INTERLEAVED PER ROW:
//       x[m] = [ gate_m(0..d-1) | up_m(0..d-1) ]
//   out[m, j] = silu(x[m, j]) * x[m, j + d],   j in 0..d-1
//   silu in fp32, round once to fp16.
//
// Built from scratch for gfx1030 (RDNA2). Replaces BOTH stock paths:
//   * mode:0  -> stock _C.silu_and_mul (ROCm has no GPU op -> falls to eager ATen)
//   * mode:3  -> inductor-fused Triton elementwise
// with a single ALU kernel (1 launch, 16B-coalesced).
//
// Design: 8-wide fp16 (float4 = 16B) vectors; one thread per 8 outputs;
// grid-stride over M*(d/8). For output block (m, jb): gate is x[(2m)*d + j0],
// up is x[(2m+1)*d + j0] (j0 = jb*8). Requires d % 8 == 0 (Qwen3.8 d=4352: OK).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "csrc/alu_native_checks.hpp"
#include <ATen/ATen.h>
#include <c10/hip/HIPStream.h>

#define VEC 8

__global__ void __launch_bounds__(256) alu_silu_and_mul_kernel(
    const float4* __restrict__ x,   // (M, 2d) fp16 as float4 (row-major)
    float4* __restrict__ out,       // (M, d) fp16 as float4
    int64_t nvec,                   // M * (d/VEC)
    int64_t dvec)                   // d / VEC (outputs per row, in vec units)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nvec) return;
    int64_t m  = i / dvec;
    int64_t jb = i % dvec;
    const float4 gv = x[(2 * m) * dvec + jb];       // gate[m, jb*8 .. +7]
    const float4 uv = x[(2 * m + 1) * dvec + jb];   // up  [m, jb*8 .. +7]
    const _Float16* gp = reinterpret_cast<const _Float16*>(&gv);
    const _Float16* up = reinterpret_cast<const _Float16*>(&uv);
    float4 ov;
    _Float16* op = reinterpret_cast<_Float16*>(&ov);
    #pragma unroll
    for (int t = 0; t < VEC; ++t) {
        float s = (float)gp[t];
        float silu = s / (1.f + expf(-s));
        op[t] = (_Float16)(silu * (float)up[t]);
    }
    out[m * dvec + jb] = ov;
}

static void silu_and_mul(torch::Tensor x, torch::Tensor out)
{
    alu_native::packed(x, x, at::kHalf, "x");
    alu_native::packed(out, x, at::kHalf, "out");
    TORCH_CHECK(x.dim() == 2 && out.dim() == 2, "SwiGLU expects rank-two tensors");
    int64_t two_d = x.size(-1);
    alu_native::dim(two_d, "last dimension");
    TORCH_CHECK(two_d % (2 * VEC) == 0, "last_dim/2 % 8 == 0");
    TORCH_CHECK(out.size(0) == x.size(0) && out.size(1) == two_d / 2, "SwiGLU output shape mismatch");
    TORCH_CHECK(!x.is_alias_of(out), "SwiGLU output must not alias input");
    c10::DeviceGuard guard(x.device());
    int64_t d = two_d / 2;
    int64_t dvec = d / VEC;
    int64_t M = x.numel() / two_d;
    int64_t nvec = M * dvec;
    if (nvec == 0) return;
    TORCH_CHECK(nvec <= (int64_t)INT_MAX * 256, "SwiGLU grid out of range");
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const float4* xp = reinterpret_cast<const float4*>(x.data_ptr());
    float4* ob = reinterpret_cast<float4*>(out.data_ptr());
    int threads = 256;
    int64_t blocks = (nvec + threads - 1) / threads;
   hipLaunchKernelGGL(( alu_silu_and_mul_kernel), dim3(blocks), dim3(threads), 0, st, xp, ob, nvec, dvec);
    alu_native::launch_check("SwiGLU launch");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("ACT_VALIDATION_ABI") = 1;
    m.def("silu_and_mul", &silu_and_mul,
          "from-scratch gfx1030 SwiGLU: out=(M,d)=silu(x[m,:d])*x[m,d:]",
          py::arg("x"), py::arg("out"));
    m.attr("__version__") = "0.9.5-act-v2";
}
