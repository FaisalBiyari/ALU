// SPDX-License-Identifier: GPL-3.0-only
// Shared host/HIP backward parameter ABI (Correction 16.2).
// Portions inherited from 2kiss/flash-attention-rdna2 (backward.hip and package/csrc/fa_iface.h).
// Upstream copyright: Copyright 2026 2kiss; Apache-2.0.
// Modified by ALU contributors; ALU distribution under GPL-3.0-only.
// Upstream terms and attribution: see NOTICE and LICENSES/Apache-2.0.txt.
#pragma once
#include <cstddef>
#include <stdexcept>
#include <type_traits>

struct Str { long long b, h, s; }; // strides in elements, final dimension contiguous
struct BwdParams {
    const void *Q,*K,*V,*O,*dO; void *dQ,*dK,*dV;
    const float *lse; float *dsum;
    Str qs,ks,vs,os,dos,dqs,dks,dvs;
    int B,Hq,Hk,SQ,SK,D,gqa;
    float scale, softcap;
    const float *alibi;
    int causal, win_left, win_right;
    int dropout; unsigned long long drop_seed; float dropout_p, keep_scale;
    int shQ,shK,shV,shdO;
    int probe; // standalone benchmark ablation only; must be zero in production
};
static_assert(std::is_standard_layout_v<BwdParams> && std::is_trivially_copyable_v<BwdParams>,
              "backward parameters cross host/HIP ABI by value");
static_assert(sizeof(void*) == 8 && offsetof(BwdParams, probe) == 368 && sizeof(BwdParams) == 376,
              "unexpected backward parameter ABI on supported 64-bit target");

// Both translation units share the signature as well as the struct.
extern "C" void alu_attn_backward_launch(BwdParams pr, int mode, void* stream);

namespace alu_backward {
inline constexpr bool fp16_multibatch(int mode, int batch) {
    return mode == 0 && batch > 1;
}

// Use the same batch decomposition as dense forward. The caller has
// validated tensor metadata and owns the storage. Preserve ALiBi and seed:
// the dense forward dropout index intentionally omits the batch.
inline BwdParams batch_slice(BwdParams pr, int batch, std::size_t element_bytes) {
    if (batch < 0 || batch >= pr.B || (element_bytes != 2 && element_bytes != 4))
        throw std::invalid_argument("invalid backward batch slice");
    auto offset = [=](Str s) {
        return static_cast<std::size_t>(batch) * static_cast<std::size_t>(s.b) * element_bytes;
    };
    pr.Q = static_cast<const char*>(pr.Q) + offset(pr.qs);
    pr.K = static_cast<const char*>(pr.K) + offset(pr.ks);
    pr.V = static_cast<const char*>(pr.V) + offset(pr.vs);
    pr.O = static_cast<const char*>(pr.O) + offset(pr.os);
    pr.dO = static_cast<const char*>(pr.dO) + offset(pr.dos);
    pr.dQ = static_cast<char*>(pr.dQ) + offset(pr.dqs);
    pr.dK = static_cast<char*>(pr.dK) + offset(pr.dks);
    pr.dV = static_cast<char*>(pr.dV) + offset(pr.dvs);
    const auto rows = static_cast<std::size_t>(batch) * pr.Hq * pr.SQ;
    pr.lse += rows;
    pr.dsum += rows;
    pr.B = 1;
    return pr;
}
} // namespace alu_backward
