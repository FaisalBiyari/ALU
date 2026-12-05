// SPDX-License-Identifier: GPL-3.0-only
// Portions inherited from 2kiss/flash-attention-rdna2 (package/csrc/stream.cu).
// Upstream copyright: Copyright 2026 2kiss; Apache-2.0.
// Modified by ALU contributors; ALU distribution under GPL-3.0-only.
// Upstream terms and attribution: see NOTICE and LICENSES/Apache-2.0.txt.
#include "alu_compiler_policy.h" // ALU_COMPILER_HARDENING_POLICY
// stream.cu — obtain the current PyTorch stream and device CU count in a translation unit
// compiled by the ROCm/HIP toolchain. PyTorch's ROCm build intentionally exposes the CUDA-spelling
// compatibility API; using it keeps stream selection identical to the caller and avoids default-stream
// races or device-wide synchronization.
#include <hip/hip_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>

extern "C" void* alu_current_stream(long long dev){
    return (void*)at::cuda::getCurrentCUDAStream((c10::DeviceIndex)dev).stream();
}

extern "C" int alu_device_cu_count(long long dev){
    hipDeviceProp_t prop{};
    if(hipGetDeviceProperties(&prop, (int)dev) != hipSuccess) return 0;
    return prop.multiProcessorCount;
}

extern "C" int alu_last_launch_error(){
    return (int)hipGetLastError();
}


// Only queried by capture-unsafe optional attention paths. No synchronization.
extern "C" int alu_stream_capture_status(long long dev) {
    auto stream=at::cuda::getCurrentCUDAStream((c10::DeviceIndex)dev).stream();
    hipStreamCaptureStatus status=hipStreamCaptureStatusNone;
    auto error=hipStreamIsCapturing(stream,&status);
    if(error!=hipSuccess) return -1;
    return status==hipStreamCaptureStatusNone ? 0 : 1;
}
