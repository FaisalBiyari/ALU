// SPDX-License-Identifier: GPL-3.0-only
// Linked into each extension by the clean source-only build. The generated
// identity and compiler-policy headers are force-included by setup.py.
#ifndef ALU_NATIVE_BUILD_ID
#error "Missing ALU clean-build identity"
#endif
#ifndef ALU_COMPILER_POLICY_ID
#error "Missing ALU compiler policy"
#endif
static_assert(__cplusplus >= 202002L, "ALU requires C++20");
extern "C" __attribute__((visibility("default")))
const char* alu_native_build_identity_v1() noexcept {
    return ALU_NATIVE_BUILD_ID ":" ALU_COMPILER_POLICY_ID ":cxx20";
}
