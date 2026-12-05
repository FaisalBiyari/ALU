// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <torch/extension.h>
#include "alu_native_checks.hpp"
#include <c10/core/DeviceGuard.h>

// Validate metadata before interpreting native GDN storage or launching a
// state-mutating kernel. Index values remain a host-scheduler contract.
inline void alu_check_gdn_recurrence(
    const torch::Tensor& mixed, const torch::Tensor& a, const torch::Tensor& b,
    const torch::Tensor& A_log, const torch::Tensor& dt_bias,
    const torch::Tensor& state, const torch::Tensor& idx, const torch::Tensor& out,
    bool legacy_state = false, bool allow_fp32_decay = true)
{
    TORCH_CHECK(mixed.is_cuda(), "GDN requires GPU tensors");
    for (const auto& t : {a, b, A_log, dt_bias, state, idx, out})
        TORCH_CHECK(t.device() == mixed.device(), "GDN tensors must share one GPU");
    for (const auto& t : {mixed, a, b, out})
        TORCH_CHECK(t.scalar_type() == torch::kHalf, "GDN activations and output must be FP16");
    for (const auto& t : {A_log, dt_bias})
        TORCH_CHECK((t.scalar_type() == torch::kHalf ||
                     (allow_fp32_decay && t.scalar_type() == torch::kFloat32)) && t.is_contiguous(),
                    "GDN decay vectors must have supported dtype and contiguous storage");
    TORCH_CHECK(state.scalar_type() == (legacy_state ? torch::kHalf : torch::kFloat32),
                "GDN state must have the precision required by its selected kernel");
    TORCH_CHECK(idx.scalar_type() == torch::kInt32 && idx.is_contiguous() && idx.dim() == 1,
                "GDN indices must be contiguous int32 [B]");
    TORCH_CHECK(mixed.dim() == 2 && a.dim() == 2 && b.dim() == 2 &&
                A_log.dim() == 1 && dt_bias.dim() == 1 && state.dim() == 4 && out.dim() == 4,
                "GDN tensor rank mismatch");
    const auto B = mixed.size(0), D = mixed.size(1), HV = out.size(2);
    alu_native::dim(B, "B"); alu_native::dim(D, "D"); alu_native::dim(HV, "HV");
    TORCH_CHECK(B <= 65535 && B * HV <= INT_MAX / 8 && state.size(0) <= INT_MAX,
                "GDN grid or slot count out of range");
    TORCH_CHECK(B > 0 && HV > 0 && out.size(0) == B && out.size(1) == 1 && out.size(3) == 128,
                "GDN output must have shape [B,1,HV,128]");
    TORCH_CHECK(state.size(0) > 0 && state.size(1) == HV && state.size(2) == 128 && state.size(3) == 128,
                "GDN recurrent state must have shape [slots,HV,128,128]");
    const auto qk = D - HV * 128;
    TORCH_CHECK(qk > 0 && qk % 256 == 0 && HV % (qk / 256) == 0, "invalid GDN packed head layout");
    TORCH_CHECK(a.size(0) == B && b.sizes() == a.sizes() && a.size(1) == HV &&
                A_log.numel() == HV && dt_bias.numel() == HV && idx.numel() == B,
                "GDN gate, decay or index shape mismatch");
    for (const auto& t : {mixed, a, b, state, out})
        TORCH_CHECK(t.stride(-1) == 1, "GDN innermost dimension must be contiguous");
    TORCH_CHECK(state.stride(1) == 128 * 128 && state.stride(2) == 128 &&
                state.stride(0) >= HV * 128 * 128 && out.stride(2) == 128 &&
                out.stride(0) >= HV * 128 && mixed.stride(0) >= D &&
                a.stride(0) >= HV && b.stride(0) >= HV, "unsupported GDN tensor strides");
    TORCH_CHECK(alu_native::aligned(mixed) && alu_native::aligned(state) &&
                mixed.stride(0)%8==0 && state.stride(0)%(legacy_state?8:4)==0,
                "GDN vectorized inputs must be 16-byte aligned");
    TORCH_CHECK(!state.is_alias_of(out), "GDN output must not alias recurrent state");
    for (const auto& t : {mixed,a,b,A_log,dt_bias,idx})
        TORCH_CHECK(!state.is_alias_of(t) && !out.is_alias_of(t), "GDN mutable storage must not alias inputs");
    if (legacy_state)
        for (const auto& t : {mixed, a, b, A_log, dt_bias, state, idx, out})
            TORCH_CHECK(t.is_contiguous(), "legacy GDN requires contiguous recurrence inputs");
}

inline void alu_check_gdn_conv(
    const torch::Tensor& mixed, const torch::Tensor& state, const torch::Tensor& conv_state,
    const torch::Tensor& weight, const c10::optional<torch::Tensor>& bias)
{
    const auto D = mixed.size(1);
    for (const auto& t : {conv_state, weight})
        TORCH_CHECK(t.device() == mixed.device() && t.scalar_type() == torch::kHalf,
                    "GDN convolution requires same-device FP16 tensors");
    TORCH_CHECK(conv_state.dim() == 3 && conv_state.size(0) == state.size(0) &&
                conv_state.size(1) == D && conv_state.size(2) == 3, "GDN convolution state shape mismatch");
    TORCH_CHECK((conv_state.stride(2)==1 && conv_state.stride(1)>=3 &&
                 conv_state.stride(0)>=(D-1)*conv_state.stride(1)+3) ||
                (conv_state.stride(1)==1 && conv_state.stride(2)>=D &&
                 conv_state.stride(0)>=2*conv_state.stride(2)+D),
                "GDN convolution state must have nonoverlapping SD or DS layout");
    TORCH_CHECK(!conv_state.is_alias_of(mixed) && !conv_state.is_alias_of(state) &&
                !conv_state.is_alias_of(weight), "GDN convolution state must not alias inputs");
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == D && weight.size(1) == 4 &&
                weight.is_contiguous(), "GDN convolution weight must be contiguous [D,4]");
    if (bias.has_value())
        TORCH_CHECK(bias->device() == mixed.device() && bias->scalar_type() == torch::kHalf &&
                    bias->dim() == 1 && bias->numel() == D && bias->is_contiguous(),
                    "GDN convolution bias must be contiguous same-device FP16 [D]");
}
