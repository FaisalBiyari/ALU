#include "../../package/csrc/alu_compiler_policy.h"
#include <hip/hip_runtime.h>
#include "float_contract_cases.hpp"
#include <cstdio>
#include <cstdlib>
#include <limits>

#define ALU_HIP_CHECK(call) do { const hipError_t e=(call); if(e!=hipSuccess) { \
    std::fprintf(stderr,"%s failed: %s\n",#call,hipGetErrorString(e)); return 2; } } while(0)

__global__ void alu_float_contract_kernel(const float* x, unsigned int* out) {
    if (blockIdx.x == 0 && threadIdx.x == 0)
        out[0] = alu_float_contract(x[0], x[1], x[2], x[3], x[4]);
}

int main(int argc, char** argv) {
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    ALU_HIP_CHECK(hipSetDevice(device));
    hipDeviceProp_t prop{};
    ALU_HIP_CHECK(hipGetDeviceProperties(&prop, device));
    const float host[] = {std::numeric_limits<float>::infinity(),
                         -std::numeric_limits<float>::infinity(),
                         std::numeric_limits<float>::quiet_NaN(), 0.0f, -0.0f};
    float* x = nullptr;
    unsigned int* out = nullptr;
    ALU_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&x), sizeof(host)));
    ALU_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&out), sizeof(unsigned int)));
    ALU_HIP_CHECK(hipMemcpy(x, host, sizeof(host), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(alu_float_contract_kernel, dim3(1), dim3(1), 0, 0, x, out);
    ALU_HIP_CHECK(hipGetLastError());
    unsigned int mask = 0;
    ALU_HIP_CHECK(hipMemcpy(&mask, out, sizeof(mask), hipMemcpyDeviceToHost));
    ALU_HIP_CHECK(hipFree(out)); ALU_HIP_CHECK(hipFree(x));
    std::printf("ALU_GPU_FLOAT_CONTRACT_%s device=%s arch=%s checks=12 mask=0x%x\n",
        mask == ALU_FLOAT_CONTRACT_ALL ? "PASS" : "FAIL", prop.name, prop.gcnArchName, mask);
    return mask == ALU_FLOAT_CONTRACT_ALL ? 0 : 1;
}
