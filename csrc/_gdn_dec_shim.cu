// SPDX-License-Identifier: GPL-3.0-only
#include <torch/extension.h>
#include "alu_gdn_precision.hpp"
#include "alu_gdn_slots.hpp"
#include "../kernels/gdn_decode.hip"
extern "C" void* alu_current_stream(long long dev);

std::vector<torch::Tensor> gdn_dec(
    torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor ssm_state, torch::Tensor ssm_idx,
    torch::Tensor out, double scale)
{
    TORCH_CHECK(mixed_qkv.is_cuda(), "gdn_dec requires HIP tensors");
    alu_check_gdn_recurrence(mixed_qkv, a, b, A_log, dt_bias, ssm_state, ssm_idx, out);
    c10::DeviceGuard guard(mixed_qkv.device());
    alu_check_gdn_slots(ssm_idx, ssm_state.size(0));
    TORCH_CHECK(mixed_qkv.scalar_type()==torch::kHalf, "gdn_dec supports fp16 io only");
    TORCH_CHECK(ssm_state.scalar_type()==torch::kFloat32, "ssm_state must be fp32");
    TORCH_CHECK(mixed_qkv.dim()==2, "mixed_qkv must be [B,D]");
    TORCH_CHECK(a.dim()==2 && b.dim()==2, "a/b must be [B,HV]");
    TORCH_CHECK(A_log.dim()==1 && dt_bias.dim()==1, "A_log/dt_bias must be [HV]");
    TORCH_CHECK(ssm_idx.dim()==1, "ssm_idx must be [B]");
    TORCH_CHECK(out.dim()==4, "out must be [B,1,HV,V]");
    // innermost (fastest) dims must be contiguous for the vector loads/stores
    TORCH_CHECK(mixed_qkv.stride(1)==1, "mixed_qkv innermost dim must be contiguous");
    TORCH_CHECK(a.stride(1)==1 && b.stride(1)==1, "a/b innermost dim must be contiguous");
    TORCH_CHECK(ssm_state.dim()==4 && ssm_state.stride(3)==1, "ssm_state must be [slots,HV,V,K] with K contiguous");
    TORCH_CHECK(out.stride(3)==1, "out value dim must be contiguous");
    const int64_t B = mixed_qkv.size(0);
    const int64_t D = mixed_qkv.size(1);
    const int64_t HV = out.size(2), V = out.size(3), K = ssm_state.size(3);
    TORCH_CHECK(V==128 && K==128, "gdn_dec v0.1 supports V=K=128");
    // within a slot, [HV,V,K] must be contiguous (matches the Triton reference indexing)
    TORCH_CHECK(ssm_state.stride(2)==K && ssm_state.stride(1)==V*K, "ssm_state [HV,V,K] block must be contiguous");
    TORCH_CHECK(out.stride(2)==V, "out [HV,V] block must be contiguous");
    TORCH_CHECK(a.size(1)==HV && b.size(1)==HV && A_log.size(0)==HV && dt_bias.size(0)==HV, "head counts must match HV");
    const int64_t qk = D - HV*V;
    TORCH_CHECK(qk>0 && qk%2==0, "bad packed dim");
    const int64_t H = (qk/2)/K;
    TORCH_CHECK(H>0 && HV%H==0, "bad H/HV");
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
    p.stride_a=(long)a.stride(0);
    p.stride_b=(long)b.stride(0);
    p.stride_out=(long)out.stride(0);
    p.stride_slot=(long)ssm_state.stride(0);
    gdn_dec_launch(p, alu_current_stream((long long)mixed_qkv.get_device()));
    alu_native::launch_check("gdn_dec_launch");
    return {out, ssm_state};
}
