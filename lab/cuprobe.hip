#include "../package/csrc/alu_compiler_policy.h" // ALU_COMPILER_HARDENING_POLICY
// cuprobe.hip — how many parallel slots the GPU actually provides to our kernel.
// Method: a kernel with the same LDS footprint as ours (64 KB => 1 workgroup per slot) and a fixed
// dependent VALU chain. Sweep W workgroups and measure time: while W <= the number of slots, time stays
// constant; once W exceeds it, a step appears (a second scheduling wave).
// The steps directly reveal how many CU/WGP slots can execute our workgroup concurrently.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#define HIP_CHECK(x) do{hipError_t e=(x);if(e!=hipSuccess){printf("HIP %s L%d\n",hipGetErrorString(e),__LINE__);exit(1);}}while(0)

template<int LDSKB>
__global__ __launch_bounds__(256) void spin_k(float* out,int iters){
  __shared__ char pool[LDSKB*1024];
  pool[threadIdx.x]=(char)threadIdx.x;                 // keep LDS from being optimized away
  __syncthreads();
  float a=(float)threadIdx.x*1e-6f+1.0f, b=1.0000001f;
  for(int i=0;i<iters;i++) a=__builtin_fmaf(a,b,1e-7f); // dependent chain: time ~ iters, not ILP
  if(a==12345.0f) out[0]=a+(float)pool[threadIdx.x];
}

template<int LDSKB>
static void sweep(const char* nm,int maxW){
  printf("\n%s (LDS %d KB per workgroup):\n",nm,LDSKB);
  float* d; HIP_CHECK(hipMalloc(&d,4));
  const int iters=200000;
  hipLaunchKernelGGL((spin_k<LDSKB>),dim3(1),dim3(256),0,0,d,iters); HIP_CHECK(hipDeviceSynchronize());
  float base=0;
  for(int W=1;W<=maxW;W++){
    hipEvent_t t0,t1; hipEventCreate(&t0); hipEventCreate(&t1);
    hipEventRecord(t0);
    for(int r=0;r<3;r++) hipLaunchKernelGGL((spin_k<LDSKB>),dim3(W),dim3(256),0,0,d,iters);
    hipEventRecord(t1); hipEventSynchronize(t1);
    float ms=0; hipEventElapsedTime(&ms,t0,t1); ms/=3;
    if(W==1) base=ms;
    double ratio=ms/base;
    // print only growth points (steps) and endpoints
    static double prev; if(W==1) prev=1.0;
    if(W==1||ratio>prev*1.15||W==maxW){
      printf("  W=%-4d %7.3f ms   x%.2f vs W=1%s\n",W,ms,ratio, (ratio>prev*1.15&&W>1)?"   <-- STEP":"");
      prev=ratio;
    }
    hipEventDestroy(t0); hipEventDestroy(t1);
  }
  HIP_CHECK(hipFree(d));
}

int main(int argc,char** argv){
  hipDeviceProp_t p; HIP_CHECK(hipGetDeviceProperties(&p,0));
  printf("hipGetDeviceProperties reports:\n");
  printf("  gcnArchName            = %s\n",p.gcnArchName);
  printf("  multiProcessorCount    = %d\n",p.multiProcessorCount);
  printf("  maxThreadsPerMultiProcessor = %d\n",p.maxThreadsPerMultiProcessor);
  printf("  sharedMemPerBlock      = %zu KB\n",p.sharedMemPerBlock/1024);
  printf("  warpSize               = %d\n",p.warpSize);
  printf("  clockRate              = %d MHz\n",p.clockRate/1000);
  int maxW = argc>1? atoi(argv[1]) : 160;
  sweep<64>("FA KERNEL (64 KB LDS)",maxW);   // like our kernel: 1 workgroup per slot
  sweep<16>("light LDS use (16 KB)",maxW); // 4 workgroups fit by LDS capacity
  return 0;
}
