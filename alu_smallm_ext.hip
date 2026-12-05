// SPDX-License-Identifier: GPL-3.0-only
// alu_smallm_ext.hip — pybind for the weight-stationary small-M skinny GEMM
// (includes alu_skinny_smallm.hip's kernels; SMALLM_NO_MAIN guards the test).
#define SMALLM_NO_MAIN
#include "alu_skinny_smallm.hip"
#include <torch/extension.h>
#include "csrc/alu_native_checks.hpp"
#include <ATen/hip/HIPContext.h>

at::Tensor smallm_mm(at::Tensor W, at::Tensor X, int64_t M, int64_t N, int64_t K, int64_t P) {
    alu_native::gemm(W, X, M, N, K, P, 2, 12);
    c10::DeviceGuard guard(W.device());
    auto out = at::empty({M, N}, W.options());
    alu::ParamsM p;
    p.W = (const _Float16*)W.data_ptr();
    p.x = (const _Float16*)X.data_ptr();
    p.out = (_Float16*)out.data_ptr();
    p.N = (int)N; p.K = (int)K; p.P = (int)P;
    hipStream_t st = at::hip::getCurrentHIPStream(at::hip::current_device()).stream();
    switch (P) {
        case 1: alu::run_smallm<1>(M, p, st); break;
        case 2: alu::run_smallm<2>(M, p, st); break;
        case 4: alu::run_smallm<4>(M, p, st); break;
        default: TORCH_CHECK(false, "smallm: P must be 1,2,4 (got ", P, ")");
    }
    alu_native::launch_check("smallm launch");
    return out;
}

PYBIND11_MODULE(smallm_ext, m) {
    m.attr("SMALLM_VALIDATION_ABI") = 1;
    m.def("smallm_mm", &smallm_mm, "weight-stationary small-M skinny GEMM (M in {2..12}, P in {1,2,4})");
}
