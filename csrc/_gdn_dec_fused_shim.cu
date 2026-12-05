// SPDX-License-Identifier: GPL-3.0-only
// _gdn_dec_fused_shim.cu — torch shim for the FULLY FUSED GDN decode primitive
// (width-4 causal conv1d + gating + delta-rule state-update in ONE launch).
//
// This is the 0.8.1 increment of the GDN decode kernel. v2 (gdn_dec) takes the
// already-convolved mixed_qkv; v3 (gdn_dec_fused) takes the RAW mixed_qkv plus
// the conv state/weights and does the conv internally, eliminating vLLM's
// separate causal_conv1d_update Triton launch.
//
// New inputs vs gdn_dec:
//   conv_state [slots, D, 3] 16-bit (DS layout), shifted IN PLACE by the kernel
//   conv_w     [D, 4] 16-bit
//   conv_bias  [D] 16-bit
//   conv_idx   [B] int32  (conv_state slot per token; == ssm_idx for GDN)
// The kernel allocates NO persistent workspace; a small per-call scratch
// ([B,H,2K] fp32 q/k conv buffer) + a per-(token,qk-head) arrival counter
// ([B*H] int32) are allocated here with torch::empty (CUDA-graph-capturable:
// allocations during capture go to the graph pool) and the counter is zeroed
// with a captured hipMemsetAsync before each launch.
#include <torch/extension.h>
#include "alu_gdn_precision.hpp"
#include "../kernels/gdn_decode_v3_fused.hip"
extern "C" void* alu_current_stream(long long dev);

std::vector<torch::Tensor> gdn_dec_fused(
    torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor ssm_state, torch::Tensor ssm_idx,
    torch::Tensor conv_state, torch::Tensor conv_w, torch::Tensor conv_bias,
    torch::Tensor conv_idx,
    torch::Tensor out, double scale)
{
    TORCH_CHECK(mixed_qkv.is_cuda(), "gdn_dec_fused requires HIP tensors");
    alu_check_gdn_recurrence(mixed_qkv, a, b, A_log, dt_bias, ssm_state, ssm_idx, out, false, false);
    c10::DeviceGuard guard(mixed_qkv.device());
    alu_check_gdn_conv(mixed_qkv, ssm_state, conv_state, conv_w, conv_bias);
    TORCH_CHECK(conv_idx.device() == mixed_qkv.device() && conv_idx.scalar_type() == torch::kInt32 &&
                conv_idx.is_contiguous(), "GDN convolution indices must be contiguous same-device int32");
    TORCH_CHECK(mixed_qkv.scalar_type()==torch::kHalf, "gdn_dec_fused supports fp16 io only");
    TORCH_CHECK(ssm_state.scalar_type()==torch::kFloat32, "ssm_state must be fp32");
    TORCH_CHECK(mixed_qkv.dim()==2, "mixed_qkv must be [B,D] (RAW, pre-conv)");
    TORCH_CHECK(a.dim()==2 && b.dim()==2, "a/b must be [B,HV]");
    TORCH_CHECK(A_log.dim()==1 && dt_bias.dim()==1, "A_log/dt_bias must be [HV]");
    TORCH_CHECK(ssm_idx.dim()==1 && conv_idx.dim()==1, "ssm_idx/conv_idx must be [B]");
    TORCH_CHECK(out.dim()==4, "out must be [B,1,HV,V]");
    TORCH_CHECK(conv_state.dim()==3, "conv_state must be [slots,D,3]");
    // accept SD (dim-contiguous, the vLLM default) or DS (state_len-contiguous)
    TORCH_CHECK(conv_state.stride(1)==1 || conv_state.stride(2)==1,
                "conv_state must be SD (stride(1)==1) or DS (stride(2)==1)");
    TORCH_CHECK(conv_w.dim()==2 && conv_w.size(1)==4, "conv_w must be [D,4]");
    TORCH_CHECK(conv_w.stride(1)==1, "conv_w innermost dim must be contiguous");
    TORCH_CHECK(conv_bias.dim()==1, "conv_bias must be [D]");
    // 16-bit conv state (fp16 in the GDN fp16 path; the shim casts to fp32 in-kernel)
    TORCH_CHECK(conv_state.scalar_type()==torch::kHalf, "gdn_dec_fused conv_state must be fp16 (DS)");
    TORCH_CHECK(conv_w.scalar_type()==torch::kHalf && conv_bias.scalar_type()==torch::kHalf,
                "conv_w/conv_bias must be fp16");

    const int64_t B = mixed_qkv.size(0);
    const int64_t D = mixed_qkv.size(1);
    const int64_t HV = out.size(2), V = out.size(3), K = ssm_state.size(3);
    TORCH_CHECK(V==128 && K==128, "gdn_dec_fused supports V=K=128");
    TORCH_CHECK(conv_state.size(1)==D && conv_state.size(2)==3, "conv_state must be [slots,D,3]");
    TORCH_CHECK(conv_w.size(0)==D && conv_bias.size(0)==D, "conv_w/conv_bias must be [D,*]");
    TORCH_CHECK(ssm_state.stride(2)==K && ssm_state.stride(1)==V*K, "ssm_state [HV,V,K] block contiguous");
    TORCH_CHECK(out.stride(2)==V, "out [HV,V] block contiguous");
    TORCH_CHECK(mixed_qkv.stride(1)==1, "mixed_qkv innermost contiguous");
    TORCH_CHECK(a.stride(1)==1 && b.stride(1)==1, "a/b innermost contiguous");
    const int64_t qk = D - HV*V;
    TORCH_CHECK(qk>0 && qk%2==0, "bad packed dim");
    const int64_t H = (qk/2)/K;
    TORCH_CHECK(H>0 && HV%H==0, "bad H/HV");
    TORCH_CHECK(ssm_idx.numel()==B && conv_idx.numel()==B, "index tensors must be [B]");

    // per-call scratch: q/k conv buffer [B,H,2K] fp32 + arrival counter [B*H] int32
    auto opts = mixed_qkv.options();
    torch::Tensor scratch_qk = torch::empty({B, H, 2*K}, opts.dtype(torch::kFloat32));
    torch::Tensor barrier    = torch::empty({B, H},    opts.dtype(torch::kInt32));

    GdnDecFusedParams p;
    p.mixed_qkv  = reinterpret_cast<const _Float16*>(mixed_qkv.data_ptr());
    p.a = reinterpret_cast<const _Float16*>(a.data_ptr());
    p.b = reinterpret_cast<const _Float16*>(b.data_ptr());
    p.A_log = reinterpret_cast<const _Float16*>(A_log.data_ptr());
    p.dt_bias = reinterpret_cast<const _Float16*>(dt_bias.data_ptr());
    p.out = reinterpret_cast<_Float16*>(out.data_ptr());
    p.ssm_state = ssm_state.data_ptr<float>();
    p.ssm_idx = ssm_idx.data_ptr<int>();
    p.conv_state = reinterpret_cast<_Float16*>(conv_state.data_ptr());
    p.conv_w = reinterpret_cast<const _Float16*>(conv_w.data_ptr());
    p.conv_bias = reinterpret_cast<const _Float16*>(conv_bias.data_ptr());
    p.conv_idx = conv_idx.data_ptr<int>();
    p.scratch_qk = scratch_qk.data_ptr<float>();
    p.barrier = barrier.data_ptr<int>();
    p.H=(int)H; p.HV=(int)HV; p.K=(int)K; p.V=(int)V; p.B=(int)B;
    TORCH_CHECK(std::isfinite(scale) && std::isfinite(static_cast<float>(scale)), "GDN scale must be finite");
    p.scale=(float)scale; p.null_block_id=0; p.state_slots=(int)ssm_state.size(0);
    p.stride_mixed=(long)mixed_qkv.stride(0);
    p.stride_a=(long)a.stride(0); p.stride_b=(long)b.stride(0);
    p.stride_out=(long)out.stride(0);
    p.stride_slot=(long)ssm_state.stride(0);
    p.stride_convslot=(long)conv_state.stride(0);
    p.stride_convd=(long)conv_state.stride(1);
    p.stride_convcol=(long)conv_state.stride(2);
    gdn_dec_fused_launch(p, alu_current_stream((long long)mixed_qkv.get_device()));
    alu_native::launch_check("gdn_dec_fused_launch");
    return {out, ssm_state, conv_state};
}
