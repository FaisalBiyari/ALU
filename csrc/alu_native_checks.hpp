// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "alu_native_limits.hpp"
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <hip/hip_runtime.h>
#include <cmath>
namespace alu_native {
inline void hip_check(hipError_t status, const char* operation) {
    TORCH_CHECK(status == hipSuccess, operation, ": ", hipGetErrorString(status));
}
inline void launch_check(const char* operation) { hip_check(hipGetLastError(), operation); }
inline bool aligned(const at::Tensor& t, uintptr_t bytes = 16) {
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
}
inline void same_gpu(const at::Tensor& t, const at::Tensor& ref, const char* name) {
    TORCH_CHECK(ref.is_cuda() && t.device() == ref.device(), name, ": same GPU required");
}
inline void packed(const at::Tensor& t, const at::Tensor& ref, at::ScalarType dtype,
                   const char* name, uintptr_t bytes = 16) {
    same_gpu(t, ref, name);
    TORCH_CHECK(t.scalar_type() == dtype && t.is_contiguous() && aligned(t, bytes),
                name, ": expected contiguous, aligned tensor of required dtype");
}
inline void dim(int64_t n, const char* name) {
    TORCH_CHECK(positive_dim(n), name, ": dimension out of range");
}
inline void gemm(const at::Tensor& W, const at::Tensor& X, int64_t M,
                 int64_t N, int64_t K, int64_t P, int64_t lo, int64_t hi) {
    packed(W, W, at::kHalf, "W"); packed(X, W, at::kHalf, "X");
    TORCH_CHECK(M >= lo && M <= hi, "unsupported GEMM M");
    dim(N, "N"); dim(K, "K");
    TORCH_CHECK(W.dim() == 2 && W.size(0) == N && W.size(1) == K &&
                X.dim() == 2 && X.size(0) == M && X.size(1) == K,
                "GEMM tensor shape mismatch");
    TORCH_CHECK(skinny_split_ok(K, P), "GEMM requires P=1,2,4 and K/P multiple of 8");
}
inline void epsilon(double eps) {
    TORCH_CHECK(std::isfinite(eps) && eps > 0 && std::isfinite(static_cast<float>(eps)) &&
                static_cast<float>(eps) > 0, "RMSNorm epsilon must be positive finite FP32");
}
class Event {
    hipEvent_t event_{};
public:
    Event() { hip_check(hipEventCreate(&event_), "hipEventCreate"); }
    ~Event() { if (event_) (void)hipEventDestroy(event_); } // best effort on unwinding
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    hipEvent_t get() const { return event_; }
    void close() { auto e = event_; event_ = nullptr; hip_check(hipEventDestroy(e), "hipEventDestroy"); }
};
}
