// SPDX-License-Identifier: GPL-3.0-only
// _gdn_prefill_shim.cu — torch shim for the ALU GDN PREFILL (chunk_h port) v3.
// Drop-in for the Triton chunk_gated_delta_rule_fwd_h kernel (packed-B, fp16,
// natural-log g). Launches gdn_prefill_k64_v3 (VS=32, 48 WGs @B=1).
#include <torch/extension.h>
#include "alu_native_checks.hpp"
#include <c10/core/DeviceGuard.h>
#include "../kernels/gdn_prefill_v3.hip"
extern "C" void* alu_current_stream(long long dev);

std::vector<torch::Tensor> gdn_prefill(
    torch::Tensor k, torch::Tensor w, torch::Tensor u, torch::Tensor g,
    c10::optional<torch::Tensor> h0, torch::Tensor h, torch::Tensor v_new,
    c10::optional<torch::Tensor> ht)
{
    TORCH_CHECK(k.is_cuda(), "gdn_prefill requires HIP tensors");
    c10::DeviceGuard guard(k.device());
    TORCH_CHECK(k.scalar_type()==torch::kHalf && w.scalar_type()==torch::kHalf
                && u.scalar_type()==torch::kHalf, "gdn_prefill: k/w/u must be fp16");
    TORCH_CHECK(g.scalar_type()==torch::kFloat, "gdn_prefill: g must be fp32 (natural-log)");
    for (const auto& t : {w,u,g,h,v_new})
        TORCH_CHECK(t.device()==k.device(), "GDN prefill tensors must share one GPU");
    TORCH_CHECK(h.scalar_type()==torch::kHalf && v_new.scalar_type()==torch::kHalf, "GDN prefill h/v_new must be FP16");
    for (const auto& state : {h0,ht})
        if (state.has_value()) TORCH_CHECK(state->device()==k.device() && state->scalar_type()==torch::kFloat32,
                                           "GDN prefill recurrent state must be same-device FP32");
    TORCH_CHECK(k.dim()==4 && w.dim()==4 && u.dim()==4, "gdn_prefill: k/w/u must be [B,T,heads,dim]");
    // g = chunk-local cumsum gate, [B,T,H] (3D per (b,t,h) row), matching the
    // Triton ref indexing g + bos*H + h and the unit tests (which validated on it).
    TORCH_CHECK(g.dim()==3 || (g.dim()==4 && g.size(3)==1), "gdn_prefill: g must be [B,T,H] (or [B,T,H,1])");
    TORCH_CHECK(g.stride(-1)==1, "gdn_prefill: g head dim must be contiguous");
    const int64_t B=k.size(0), T=k.size(1), Hg=k.size(2), K=k.size(3);
    const int64_t H=u.size(2), V=u.size(3);
    TORCH_CHECK(g.size(0)==B && g.size(1)==T && g.size(2)==H, "gdn_prefill: g shape mismatch vs [B,T,H]");
    TORCH_CHECK(K==128 && V==128, "gdn_prefill v3 supports K=V=128");
    TORCH_CHECK(B>0 && T>0 && H>0 && Hg>0 && H%Hg==0, "gdn_prefill: positive dimensions and valid GQA required");
    TORCH_CHECK(k.stride(3)==1 && w.stride(3)==1 && u.stride(3)==1, "innermost dim must be contiguous");
    TORCH_CHECK(h.dim()==5 && v_new.dim()==4, "h must be [B,NT,H,V,K], v_new [B,T,H,V]");
    TORCH_CHECK(w.size(0)==B && w.size(1)==T && w.size(2)==H && w.size(3)==K &&
                u.size(0)==B && u.size(1)==T, "gdn_prefill: w/u shape mismatch");
    alu_native::dim(T, "T"); alu_native::dim(B, "B");
    alu_native::dim(H, "H"); alu_native::dim(Hg, "Hg");
    TORCH_CHECK(B*H <= 65535, "GDN prefill grid out of range");
    const int64_t NT=(T+63)/64;
    TORCH_CHECK(h.size(0)==B && h.size(1)==NT && h.size(2)==H && h.size(3)==V && h.size(4)==K &&
                v_new.sizes()==u.sizes(), "gdn_prefill: output shape mismatch");
    for (const auto& tensor : {k,w,u,g,h,v_new})
        TORCH_CHECK(tensor.is_contiguous(), "gdn_prefill: packed storage required");
    for (const auto& state : {h0,ht}) {
        if (state.has_value())
            TORCH_CHECK(state->dim()==4 && state->size(0)==B && state->size(1)==H &&
                        state->size(2)==V && state->size(3)==K && state->is_contiguous(),
                        "gdn_prefill: state must be contiguous [B,H,V,K]");
    }
    GdnPrefillParams p;
    p.k=reinterpret_cast<const _Float16*>(k.data_ptr());
    p.w=reinterpret_cast<const _Float16*>(w.data_ptr());
    p.u=reinterpret_cast<const _Float16*>(u.data_ptr());
    p.g=reinterpret_cast<const float*>(g.data_ptr());
    p.h0=h0.has_value()?reinterpret_cast<const float*>(h0->data_ptr()):nullptr;
    p.h=reinterpret_cast<_Float16*>(h.data_ptr());
    p.v_new=reinterpret_cast<_Float16*>(v_new.data_ptr());
    p.ht=ht.has_value()?reinterpret_cast<float*>(ht->data_ptr()):nullptr;
    p.B=(int)B; p.T=(int)T; p.H=(int)H; p.Hg=(int)Hg; p.K=(int)K; p.V=(int)V; p.BT=64;
    gdn_prefill_v3_launch(p, alu_current_stream((long long)k.get_device()));
    alu_native::launch_check("GDN prefill launch");
    return {h, v_new};
}
