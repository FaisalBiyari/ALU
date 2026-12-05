// SPDX-License-Identifier: GPL-3.0-only
// _gdn_dec_v4_shim.cu — torch shim for the sync-free all-registers GDN decode
// (v4). Same ABI as gdn_dec (v2); the kernel is faster because it drops LDS
// staging + 3 __syncthreads by computing the q/k L2-norm in a single in-register
// red16_sum (the 16-lane DPP group already spans all 128 q/k cols).
#include <torch/extension.h>
#include "alu_gdn_precision.hpp"
#include "alu_gdn_slots.hpp"
#include "../kernels/gdn_decode.hip"
#include "../kernels/gdn_decode_v4.hip"
extern "C" void* alu_current_stream(long long dev);

std::vector<torch::Tensor> gdn_dec_v4(
    torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor ssm_state, torch::Tensor ssm_idx,
    torch::Tensor out, double scale)
{
    TORCH_CHECK(mixed_qkv.is_cuda(), "gdn_dec_v4 requires HIP tensors");
    alu_check_gdn_recurrence(mixed_qkv, a, b, A_log, dt_bias, ssm_state, ssm_idx, out);
    c10::DeviceGuard guard(mixed_qkv.device());
    alu_check_gdn_slots(ssm_idx, ssm_state.size(0));
    TORCH_CHECK(mixed_qkv.scalar_type()==torch::kHalf, "gdn_dec_v4 supports fp16 io only");
    TORCH_CHECK(ssm_state.scalar_type()==torch::kFloat32, "ssm_state must be fp32");
    TORCH_CHECK(mixed_qkv.dim()==2 && out.dim()==4 && ssm_idx.dim()==1, "bad dims");
    const int64_t B = mixed_qkv.size(0), D = mixed_qkv.size(1);
    const int64_t HV = out.size(2), V = out.size(3), K = ssm_state.size(3);
    TORCH_CHECK(V==128 && K==128, "gdn_dec_v4 supports V=K=128");
    TORCH_CHECK(ssm_state.stride(2)==K && ssm_state.stride(1)==V*K, "ssm_state block contiguous");
    TORCH_CHECK(out.stride(2)==V, "out [HV,V] block contiguous");
    TORCH_CHECK(mixed_qkv.stride(1)==1 && a.stride(1)==1 && b.stride(1)==1, "innermost contiguous");
    const int64_t qk = D - HV*V;
    TORCH_CHECK(qk>0 && qk%2==0, "bad packed dim");
    const int64_t H = (qk/2)/K;
    TORCH_CHECK(H>0 && HV%H==0, "bad H/HV");
    TORCH_CHECK(ssm_idx.numel()==B, "ssm_idx must be [B]");

    GdnDecParams p;
    p.mixed_qkv = reinterpret_cast<const _Float16*>(mixed_qkv.data_ptr());
    p.a = reinterpret_cast<const _Float16*>(a.data_ptr());
    p.b = reinterpret_cast<const _Float16*>(b.data_ptr());
    p.A_log = A_log.data_ptr();
    p.dt_bias = dt_bias.data_ptr();
    p.A_log_fp32 = A_log.scalar_type() == torch::kFloat32;
    p.dt_bias_fp32 = dt_bias.scalar_type() == torch::kFloat32;
    p.out = reinterpret_cast<_Float16*>(out.data_ptr());
    p.ssm_state = ssm_state.data_ptr<float>();
    p.ssm_idx = ssm_idx.data_ptr<int>();
    p.H=(int)H; p.HV=(int)HV; p.K=(int)K; p.V=(int)V; p.B=(int)B;
    TORCH_CHECK(std::isfinite(scale) && std::isfinite(static_cast<float>(scale)), "GDN scale must be finite");
    p.scale=(float)scale; p.null_block_id=0; p.state_slots=(int)ssm_state.size(0);
    p.stride_mixed=(long)mixed_qkv.stride(0);
    p.stride_a=(long)a.stride(0); p.stride_b=(long)b.stride(0);
    p.stride_out=(long)out.stride(0);
    p.stride_slot=(long)ssm_state.stride(0);
    gdn_dec_v4_launch(p, alu_current_stream((long long)mixed_qkv.get_device()));
    alu_native::launch_check("gdn_dec_v4_launch");
    return {out, ssm_state};
}


void gdn_validate_slots(torch::Tensor idx, int64_t slots) {
    alu_check_gdn_slots(idx,slots);
}
