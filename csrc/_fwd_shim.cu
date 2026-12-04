// SPDX-License-Identifier: GPL-3.0-only
// Portions inherited from 2kiss/flash-attention-rdna2 (package/csrc/_fwd_shim.cu).
// Upstream copyright: Copyright 2026 2kiss; Apache-2.0.
// Modified by ALU contributors; ALU distribution under GPL-3.0-only.
// Upstream terms and attribution: see NOTICE and LICENSES/Apache-2.0.txt.
#include "alu_compiler_policy.h" // ALU_COMPILER_HARDENING_POLICY
// HIP translation unit for the native PyTorch extension; no standalone main.
#include <torch/extension.h>
#include "../../kernels/fa_forward.hip"
