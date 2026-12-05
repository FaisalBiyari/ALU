// SPDX-License-Identifier: GPL-3.0-only
// alu_midsm_ext.hip — pybind for the M=13..24 weight-stationary GEMM (alu_midsm.hip).
#include "alu_midsm.hip"
#include <torch/extension.h>
#include "csrc/alu_native_checks.hpp"
#include <ATen/hip/HIPContext.h>

at::Tensor midsm_mm(at::Tensor W, at::Tensor X, int64_t M, int64_t N, int64_t K, int64_t P) {
    alu_native::gemm(W, X, M, N, K, P, 13, 24);
    c10::DeviceGuard guard(W.device());
    auto out = at::empty({M, N}, W.options());
    alu::ParamsM p;
    p.W = (const _Float16*)W.data_ptr();
    p.x = (const _Float16*)X.data_ptr();
    p.out = (_Float16*)out.data_ptr();
    p.N = (int)N; p.K = (int)K; p.P = (int)P; p.M = (int)M;
    hipStream_t st = at::hip::getCurrentHIPStream(at::hip::current_device()).stream();
    switch (P) {
        case 1: alu::run_midsm<1>(M, p, st); break;
        case 2: alu::run_midsm<2>(M, p, st); break;
        case 4: alu::run_midsm<4>(M, p, st); break;
        default: TORCH_CHECK(false, "P must be 1,2,4");
    }
    alu_native::launch_check("midsm launch");
    return out;
}
PYBIND11_MODULE(midsm_ext, m) {
    m.def("midsm_mm", &midsm_mm, "weight-stationary skinny GEMM, M in 13..24, P in 1,2,4");
}
