// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "alu_native_checks.hpp"
#include <ATen/cuda/CUDAContext.h>

// Validate GPU-resident scheduler values on the executing stream, including
// every graph replay. Null/padding IDs <=0 may repeat. Real writable slots
// must be unique and in bounds. A violation is a fatal asynchronous device
// fault, never a reason to retry a stateful call.
static __global__ void alu_gdn_slot_check_kernel(const int* idx, int n, int slots) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const int slot=idx[i];
    if(slot<=0) return;
    if(slot>=slots) { __builtin_trap(); return; }
    for(int j=0;j<i;++j)
        if(idx[j]==slot) { __builtin_trap(); return; }
}
static inline void alu_check_gdn_slots(const torch::Tensor& idx,int64_t slots) {
    TORCH_CHECK(idx.is_cuda() && idx.scalar_type()==torch::kInt32 &&
                idx.dim()==1 && idx.is_contiguous(), "GDN slot indices must be contiguous GPU int32");
    TORCH_CHECK(idx.numel()<=65535 && slots>0 && slots<=INT_MAX,"GDN slot range invalid");
    if(idx.numel()==0) return;
    c10::DeviceGuard guard(idx.device());
    const int n=(int)idx.numel();
    auto stream=at::cuda::getCurrentCUDAStream(idx.get_device()).stream();
    alu_gdn_slot_check_kernel<<<(n+127)/128,128,0,stream>>>(idx.data_ptr<int>(),n,(int)slots);
    alu_native::launch_check("GDN slot validation launch");
}
