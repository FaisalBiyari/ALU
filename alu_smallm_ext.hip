// alu_smallm_ext.hip — pybind for the weight-stationary small-M skinny GEMM
// (includes alu_skinny_smallm.hip's kernels; SMALLM_NO_MAIN guards the test).
#define SMALLM_NO_MAIN
#include "alu_skinny_smallm.hip"
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>

at::Tensor smallm_mm(at::Tensor W, at::Tensor X, int64_t M, int64_t N, int64_t K, int64_t P) {
    TORCH_CHECK(W.dtype() == at::kHalf, "W must be fp16");
    TORCH_CHECK(X.dtype() == at::kHalf, "X must be fp16");
    auto out = at::empty({M, N}, W.options());
    if (M <= 0 || N <= 0 || K <= 0) return out;
    alu::ParamsM p;
    p.W = (const _Float16*)W.data_ptr();
    p.x = (const _Float16*)X.data_ptr();
    p.out = (_Float16*)out.data_ptr();
    p.N = (int)N; p.K = (int)K; p.P = (int)P;
    hipStream_t st = at::hip::getCurrentHIPStream(at::hip::current_device()).stream();
    switch (M) {
        case 2: alu::run_smallm<2>(2, p, st); break;
        case 3: alu::run_smallm<2>(3, p, st); break; // 3 -> P=2 path (K%2==0)
        case 4: alu::run_smallm<2>(4, p, st); break;
        case 8: alu::run_smallm<4>(8, p, st); break;
        default: TORCH_CHECK(false, "smallm: M must be 2,3,4,8 (got ", M, ")");
    }
    return out;
}

PYBIND11_MODULE(smallm_ext, m) {
    m.def("smallm_mm", &smallm_mm, "weight-stationary small-M skinny GEMM (M in {2,3,4,8})");
}
