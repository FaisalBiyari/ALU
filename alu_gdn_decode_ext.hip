// alu_gdn_decode_ext.hip — pybind wrapper for the ALU GDN decode (0.9.6, TP-generic).
// Single TU: includes the kernel source directly (no separate header). Launches
// TWO kernels back-to-back on the current stream (same-stream ordering):
//   A) alu_gdn_conv_update  (grid B,     in-place conv + conv_state shift)
//   B) alu_gdn_recurrent    (grid B*HV,  reads convolved mixed, delta-rule)
// Two launches = the same launch count as stock's own 2-kernel decode path, and
// eliminates the single-fused kernel's cross-block conv_state data race.
#include <torch/extension.h>
#include "csrc/alu_gdn_precision.hpp"
#include "csrc/alu_gdn_slots.hpp"
#include <torch/torch.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "alu_gdn_decode.hip"   // defines alu_gdn_conv_update + alu_gdn_recurrent

torch::Tensor gdn_decode_fused(
    torch::Tensor mixed, torch::Tensor a_tok, torch::Tensor b_tok,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor conv_w,
    py::handle conv_b, torch::Tensor conv_state, torch::Tensor ssm_state,
    torch::Tensor state_idx, torch::Tensor out,
    int64_t H, int64_t HV, double scale)
{
    TORCH_CHECK(out.dim() == 3, "legacy GDN output must be [B,HV,V]");
    alu_check_gdn_recurrence(mixed, a_tok, b_tok, A_log, dt_bias, ssm_state,
                             state_idx, out.unsqueeze(1), true, false);
    c10::optional<torch::Tensor> bias;
    if (!conv_b.is_none()) bias = py::cast<torch::Tensor>(conv_b);
    alu_check_gdn_conv(mixed, ssm_state, conv_state, conv_w, bias);
    TORCH_CHECK(H > 0 && H <= INT_MAX / 256 && HV == out.size(1) && HV <= INT_MAX / 128 && mixed.size(1) == 2 * H * 128 + HV * 128,
                "legacy GDN head counts mismatch");
    TORCH_CHECK(std::isfinite(scale) && std::isfinite(static_cast<float>(scale)), "GDN scale must be finite");
    c10::DeviceGuard guard(mixed.device());
    alu_check_gdn_slots(state_idx, ssm_state.size(0));
    const int B = (int)mixed.size(0);
    auto stream = at::cuda::getCurrentCUDAStream(mixed.get_device()).stream();
    // conv_b may be None (bias-less conv1d, e.g. Qwen3.8): pass nullptr -> the
    // kernel treats the bias term as 0.0 (exactly stock's behavior for no bias).
    const __half* conv_b_ptr = nullptr;
    if (bias.has_value()) conv_b_ptr = (const __half*)bias->data_ptr();
    // K/V head-dims derived from the ssm_state [slots, HV, V, K] (NOT hardcoded):
    // TP-invariant for Qwen3.8, but the general wheel reads them from the tensor
    // (the kernel has a K=V=128 backstop for its 128x128 LDS).
    const int Vd = (int)ssm_state.size(-2);
    const int Kd = (int)ssm_state.size(-1);
    // conv_state strides read DIRECTLY from the tensor — correct for ANY layout
    // (production default is SD-stored -> transposed [...,dim,width-1] view).
    const long ss_seq = (long)conv_state.stride(0);   // per-slot
    const long ss_dim = (long)conv_state.stride(1);   // per-channel (dim)
    const long ss_tok = (long)conv_state.stride(2);   // per-col (width)

    // A) conv (v2: grid (D/64, B), 64 threads — one thread per channel,
    //    coalesced; conv_state RMW exactly once per (channel,token))
    const int Dch = (int)(2 * H * Kd + (long)HV * Vd);
    alu_gdn_conv_update<<<dim3((unsigned)((Dch + 63) / 64), (unsigned)B), 64, 0, stream>>>(
        (__half*)mixed.data_ptr(), (const __half*)conv_w.data_ptr(),
        conv_b_ptr, (__half*)conv_state.data_ptr(),
        (const int*)state_idx.data_ptr(), B, (int)H, (int)HV, Kd, Vd, (int)ssm_state.size(0),
        ss_seq, ss_dim, ss_tok);
    alu_native::launch_check("legacy GDN convolution launch");
    // B) recurrence (v3: one block per (token, v-head), 512 threads = 32
    //    row-groups x 16 lanes) — same stream, runs after A
    alu_gdn_recurrent<<<dim3((unsigned)(B * HV)), 512, 0, stream>>>(
        (const __half*)mixed.data_ptr(), (const __half*)a_tok.data_ptr(),
        (const __half*)b_tok.data_ptr(), (const __half*)A_log.data_ptr(),
        (const __half*)dt_bias.data_ptr(), (__half*)ssm_state.data_ptr(),
        (const int*)state_idx.data_ptr(), (__half*)out.data_ptr(),
        B, (int)H, (int)HV, Kd, Vd, (int)ssm_state.size(0), (float)scale);
    alu_native::launch_check("legacy GDN recurrence launch");
    return out;
}

PYBIND11_MODULE(gdn_decode_ext, m) {
    m.attr("GDN_LEGACY_PRECISION_ABI") = 1;
    m.attr("GDN_SLOT_VALIDATION_ABI") = 1;
    m.def("gdn_decode_fused", &gdn_decode_fused,
          "ALU GDN decode (conv + delta-rule), TP-generic");
}
