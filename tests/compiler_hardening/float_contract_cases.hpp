#pragma once
#include "../../package/csrc/alu_compiler_policy.h"

#if defined(__HIPCC__)
# define ALU_TEST_HD __host__ __device__
#else
# define ALU_TEST_HD
#endif

// Inputs must arrive from runtime storage, not compile-time constant folding alone.
// Each bit certifies one compiler-level behavior; this is not an attention algorithm test.
ALU_TEST_HD inline unsigned int alu_float_contract(float pi, float ni, float nan,
                                                  float pz, float nz) {
    unsigned int pass = 0;
    if (__builtin_isinf(pi) && !__builtin_signbit(pi)) pass |= 1u << 0;
    if (__builtin_isinf(ni) && __builtin_signbit(ni)) pass |= 1u << 1;
    if (__builtin_isnan(nan) && !__builtin_isfinite(nan)) pass |= 1u << 2;
    if (!__builtin_isfinite(pi) && !__builtin_isfinite(ni)) pass |= 1u << 3;
    if (__builtin_isnan(pi - pi)) pass |= 1u << 4;
    if (__builtin_isnan(nan * pz)) pass |= 1u << 5;
    if (__builtin_signbit(nz) && !__builtin_signbit(pz)) pass |= 1u << 6;
    float inv = 1.0f / ni;
    if (inv == 0.0f && __builtin_signbit(inv)) pass |= 1u << 7;
    if (!(nan == nan) && !(nan < 0.0f) && !(nan >= 0.0f)) pass |= 1u << 8;
    if (__builtin_expf(ni) == 0.0f) pass |= 1u << 9;
    if (__builtin_logf(0.0f) == ni) pass |= 1u << 10;
    if (__builtin_isnan(nan + 1.0f)) pass |= 1u << 11;
    return pass;
}
inline constexpr unsigned int ALU_FLOAT_CONTRACT_ALL = (1u << 12) - 1u;
