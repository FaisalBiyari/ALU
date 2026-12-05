// SPDX-License-Identifier: GPL-3.0-only
// Retired experimental v3 entry point: unsafe inter-workgroup spin barrier.
#include <torch/extension.h>

std::vector<torch::Tensor> gdn_dec_fused(
    torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor ssm_state, torch::Tensor ssm_idx,
    torch::Tensor conv_state, torch::Tensor conv_w, torch::Tensor conv_bias,
    torch::Tensor conv_idx,
    torch::Tensor out, double scale)
{
    // The experimental v3 kernel spins on non-cooperative workgroups.
    // HIP does not guarantee that a complete dependency group is resident.
    // Keep the symbol for compatibility, but never dispatch the unsafe path.
    TORCH_CHECK(false, "GDN v3 inter-workgroup spin barrier disabled; use gdn_dec_v4 with separate convolution");
    return {};  // unreachable; retain non-void signature
}
