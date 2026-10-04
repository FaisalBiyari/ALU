#include "../package/csrc/alu_compiler_policy.h" // ALU_COMPILER_HARDENING_POLICY
// clkprobe.hip — REAL shader clock under load and the actual v_dot2 ceiling.
// Why: the whole plan relies on a "raw v_dot2 throughput ~36.9 TFLOP/s" calculated from the rated
// 2.0 GHz. If the card downclocks under a dense fp16 load, that ceiling is fictional,
// and every utilization percentage is being computed against the wrong number.
//
// How: s_memtime counts SHADER CYCLES; s_memrealtime is a constant timer (its frequency
// is known from hipDeviceAttributeWallClockRate). Their ratio gives the actual frequency.
// The load is a long chain of independent v_dot2_f32_f16 operations from REGISTERS: no LDS or global memory,
// so this is pure compute throughput: the MAC ceiling itself.
//
// Build: bash tools/build_hip_tool.sh lab/clkprobe.hip
#include "../kernels/fa_common.hpp"

#define ACC 32          // independent accumulators (ILP to avoid latency bottlenecks)
#define INNER 512       // inner-loop iterations

__global__ __launch_bounds__(256)
void mac_probe(float* out, unsigned long long* clk, unsigned long long* wall, int iters)
{
    half2_t a[ACC], b[ACC];
    #pragma unroll
    for (int i=0;i<ACC;i++){
        a[i]=half2_t{(_Float16)(0.5f+i*0.001f),(_Float16)(0.25f+i*0.001f)};
        b[i]=half2_t{(_Float16)(0.125f+i*0.001f),(_Float16)(0.0625f+i*0.001f)};
    }
    float acc[ACC];
    #pragma unroll
    for (int i=0;i<ACC;i++) acc[i]=0.0f;

    __syncthreads();
    unsigned long long c0=__builtin_amdgcn_s_memtime();
    unsigned long long w0=__builtin_amdgcn_s_memrealtime();

    for (int it=0; it<iters; it++){
        #pragma unroll
        for (int k=0;k<INNER;k++){
            #pragma unroll
            for (int i=0;i<ACC;i++) acc[i]=__builtin_amdgcn_fdot2(a[i],b[i],acc[i],false);
        }
    }

    unsigned long long c1=__builtin_amdgcn_s_memtime();
    unsigned long long w1=__builtin_amdgcn_s_memrealtime();
    __syncthreads();

    float s=0;
    #pragma unroll
    for (int i=0;i<ACC;i++) s+=acc[i];
    if (threadIdx.x==0){
        out [blockIdx.x]=s;
        clk [blockIdx.x]=c1-c0;
        wall[blockIdx.x]=w1-w0;
    }
}

// CONTROL: same loop, but ordinary fp32 FMA (2 FLOP/lane/cycle, exactly half of dot2).
// If the control reaches its expected 100%, the measurement method is valid and 76% is the throughput of
// v_dot2 itself. If the control also gives 76%, the measurement is wrong rather than the hardware.
__global__ __launch_bounds__(256)
void fma_probe(float* out, unsigned long long* clk, unsigned long long* wall, int iters)
{
    float a[ACC], b[ACC], acc[ACC];
    #pragma unroll
    for (int i=0;i<ACC;i++){ a[i]=0.5f+i*0.001f; b[i]=0.125f+i*0.001f; acc[i]=0.0f; }
    __syncthreads();
    unsigned long long c0=__builtin_amdgcn_s_memtime(), w0=__builtin_amdgcn_s_memrealtime();
    for (int it=0; it<iters; it++){
        #pragma unroll
        for (int k=0;k<INNER;k++){
            #pragma unroll
            for (int i=0;i<ACC;i++) acc[i]=__builtin_fmaf(a[i],b[i],acc[i]);
        }
    }
    unsigned long long c1=__builtin_amdgcn_s_memtime(), w1=__builtin_amdgcn_s_memrealtime();
    __syncthreads();
    float s=0;
    #pragma unroll
    for (int i=0;i<ACC;i++) s+=acc[i];
    if (threadIdx.x==0){ out[blockIdx.x]=s; clk[blockIdx.x]=c1-c0; wall[blockIdx.x]=w1-w0; }
}

// MAIN PROBE: same compute loop, but with 40 KB LDS per workgroup — exactly the occupancy
// used by the production forward path (64 KB LDS => one workgroup per CU => 4 waves per SIMD).
// This answers whether forward at 17.1 TFLOP/s is memory-bound or hitting an occupancy wall.
__global__ __launch_bounds__(256)
void mac_probe_lowocc(float* out, unsigned long long* clk, unsigned long long* wall, int iters)
{
    __shared__ float hog[10240];            // 40 KB => 1 workgroup per CU, 4 waves per SIMD
    hog[threadIdx.x]=(float)threadIdx.x;
    __syncthreads();
    half2_t a[ACC], b[ACC];
    #pragma unroll
    for (int i=0;i<ACC;i++){
        a[i]=half2_t{(_Float16)(0.5f+i*0.001f),(_Float16)(0.25f+i*0.001f)};
        b[i]=half2_t{(_Float16)(0.125f+i*0.001f),(_Float16)(0.0625f+i*0.001f)};
    }
    float acc[ACC];
    #pragma unroll
    for (int i=0;i<ACC;i++) acc[i]=0.0f;
    __syncthreads();
    unsigned long long c0=__builtin_amdgcn_s_memtime(), w0=__builtin_amdgcn_s_memrealtime();
    for (int it=0; it<iters; it++){
        #pragma unroll
        for (int k=0;k<INNER;k++){
            #pragma unroll
            for (int i=0;i<ACC;i++) acc[i]=__builtin_amdgcn_fdot2(a[i],b[i],acc[i],false);
        }
    }
    unsigned long long c1=__builtin_amdgcn_s_memtime(), w1=__builtin_amdgcn_s_memrealtime();
    __syncthreads();
    float s=hog[threadIdx.x]*0.0f;           // keep LDS from being optimized away
    #pragma unroll
    for (int i=0;i<ACC;i++) s+=acc[i];
    if (threadIdx.x==0){ out[blockIdx.x]=s; clk[blockIdx.x]=c1-c0; wall[blockIdx.x]=w1-w0; }
}

int main(int argc,char** argv){
    int iters = argc>1? atoi(argv[1]) : 40;
    hipDeviceProp_t pr; HIP_CHECK(hipGetDeviceProperties(&pr,0));
    int wallKHz=0;
    HIP_CHECK(hipDeviceGetAttribute(&wallKHz,hipDeviceAttributeWallClockRate,0));
    const int CU = pr.multiProcessorCount;            // on gfx1030 this is WGP count (36) => 72 CUs
    // We need MANY workgroups: they cannot all reside at once and execute in rounds; if there are
    // only two rounds, underfill in the final round distorts the measured ceiling.
    const int WG = (argc>2? atoi(argv[2]) : 40)*CU;
    printf("GPU %s | multiProcessorCount=%d | rated clockRate=%d MHz | wall clock=%d kHz\n",
           pr.gcnArchName, CU, pr.clockRate/1000, wallKHz);

    float* dout; unsigned long long *dclk,*dwall;
    HIP_CHECK(hipMalloc(&dout,WG*4)); HIP_CHECK(hipMalloc(&dclk,WG*8)); HIP_CHECK(hipMalloc(&dwall,WG*8));

    std::vector<unsigned long long> hclk(WG),hwall(WG);
    double lanes = (double)CU*2.0*2.0*32.0;   // 36 WGP * 2 CU * 2 SIMD32 * 32 lanes = 4608

    auto run=[&](const char* name, void(*kern)(float*,unsigned long long*,unsigned long long*,int),
                 double flop_per_instr){
        // warm-up: measure steady state, not the first launch on a cold card
        hipLaunchKernelGGL(kern,dim3(WG),dim3(256),0,0,dout,dclk,dwall,4);
        HIP_CHECK(hipDeviceSynchronize());
        hipEvent_t t0,t1; HIP_CHECK(hipEventCreate(&t0)); HIP_CHECK(hipEventCreate(&t1));
        HIP_CHECK(hipEventRecord(t0));
        hipLaunchKernelGGL(kern,dim3(WG),dim3(256),0,0,dout,dclk,dwall,iters);
        HIP_CHECK(hipEventRecord(t1)); HIP_CHECK(hipEventSynchronize(t1));
        float ms=0; HIP_CHECK(hipEventElapsedTime(&ms,t0,t1));
        HIP_CHECK(hipMemcpy(hclk.data(),dclk,WG*8,hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hwall.data(),dwall,WG*8,hipMemcpyDeviceToHost));
        double sumc=0,sumw=0;
        for(int i=0;i<WG;i++){ sumc+=(double)hclk[i]; sumw+=(double)hwall[i]; }
        double sclk = (sumc/sumw)*(wallKHz/1000.0);
        double flop = (double)WG*256.0*(double)iters*INNER*ACC*flop_per_instr;
        double tf = flop/(ms*1e-3)/1e12;
        double peak = lanes*flop_per_instr*sclk*1e6/1e12;
        printf("  %-22s %7.2f ms | clock %.0f MHz | %5.1f TFLOP/s of %5.1f possible = %.0f%%\n",
               name, ms, sclk, tf, peak, 100.0*tf/peak);
        hipEventDestroy(t0); hipEventDestroy(t1);
    };

    printf("\npure compute loops from registers (no LDS or global memory, %d independent accumulators):\n",ACC);
    run("v_dot2 (full occupancy)", mac_probe, 4.0);          // 2 MACs per instruction
    run("v_fma_f32 (control)", fma_probe, 2.0);          // 1 MAC per instruction
    run("v_dot2 with 40KB LDS", mac_probe_lowocc, 4.0);    // production-forward occupancy
    hipFree(dout);hipFree(dclk);hipFree(dwall);
    return 0;
}
