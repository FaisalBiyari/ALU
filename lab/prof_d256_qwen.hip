#include "../package/csrc/alu_compiler_policy.h" // ALU_COMPILER_HARDENING_POLICY
// prof_d256_qwen.hip — stage-by-stage profile of the current Qwen D256 fa_forward.hip kernel (BR=64, BC=32, HD=256, GQA6, causal, fp16).
// Method: build the same kernel N times, with each build enabling one additional stage.
// Time delta between adjacent stages = cost of that stage in us. Plus two separate probes:
// MAC-only (operands held in registers — pure VALU throughput for our instruction mix) and
// LDS-only (same LDS reads without fdot2 — pure cost of LDS traffic).
//
// Build: bash tools/build_hip_tool.sh lab/prof.hip
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <cstdint>

#define HIP_CHECK(x) do{hipError_t e=(x);if(e!=hipSuccess){printf("HIP %s L%d\n",hipGetErrorString(e),__LINE__);exit(1);}}while(0)
typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef _Float16 half8_t __attribute__((ext_vector_type(8)));

template<int CTRL>
__device__ __forceinline__ float dpp_mov_f32(float x){
  union { float f; int i; } a,b; a.f=x;
  b.i=__builtin_amdgcn_update_dpp(0,a.i,CTRL,0xF,0xF,false); return b.f;
}
__device__ __forceinline__ float red16_max(float x){
  x=fmaxf(x,dpp_mov_f32<0xB1>(x)); x=fmaxf(x,dpp_mov_f32<0x4E>(x));
  x=fmaxf(x,dpp_mov_f32<0x141>(x)); x=fmaxf(x,dpp_mov_f32<0x140>(x)); return x;
}
__device__ __forceinline__ float red16_sum(float x){
  x+=dpp_mov_f32<0xB1>(x); x+=dpp_mov_f32<0x4E>(x);
  x+=dpp_mov_f32<0x141>(x); x+=dpp_mov_f32<0x140>(x); return x;
}

// stages (cumulative)
#define ST_LOAD   1   // global memory -> LDS (K,V) + barriers
#define ST_GEMM1  2   // + QK^T
#define ST_SOFTM  3   // + mask/max/exp2/sum/rescale
#define ST_PSTORE 4   // + write P to LDS + barrier
#define ST_FULL   5   // + P·V  (== full kernel)
// probes
#define PR_MACONLY 6  // GEMM1+GEMM2 with operands from registers (almost no LDS)
#define PR_LDSONLY 7  // LDS reads as in GEMM1, but without fdot2
#define PR_NOBAR   8  // FULL kernel, but without barriers inside the tile (result is incorrect —
                      // this is a probe showing the cost of stage serialization itself)
#define PR_NOLOAD  9  // full kernel without loading K/V from global memory (tile computes from garbage in LDS)

struct P { const _Float16 *Q,*K,*V; _Float16* O; int S,gqa; float scale; };

template<int HD,int BR,int BC,int STAGE>
__global__ __launch_bounds__(256)
void prof_k(P p)
{
  constexpr int QPT=BR/16, KPT=BC/16, DPT=HD/16, HH=HD/2, BCH=BC/2;
  constexpr float LOG2E=1.442695041f;
  const int t=threadIdx.x, tx=t&15, ty=t>>4;
  const int h=blockIdx.y, kvh=h/p.gqa, S=p.S;
  const int qb=blockIdx.x*BR; if(qb>=S) return;
  const float scale2=p.scale*LOG2E;

  constexpr int QS_B=HH*BR*4, KS_B=HH*BC*4, VS_B=BCH*HD*4;
  __shared__ char pool[QS_B+KS_B+VS_B];
  half2_t* Qs=(half2_t*)pool; half2_t* Ks=(half2_t*)(pool+QS_B); half2_t* Vs=(half2_t*)(pool+QS_B+KS_B);
  _Float16* Ps=(_Float16*)Ks;                 // Ps aliases Ks (K is dead at this point)
  half2_t*  Pp=(half2_t*)Ks;
  #define QSA(dh,q)  Qs[(dh)*BR+(q)]
  #define KSA(dh,kc) Ks[(dh)*BC+((kc)^((dh)&31))]
  #define VSA(kh,d)  Vs[(kh)*HD+((d)^(((d)>>4)&7))]
  #define PSA(kc,q)  Ps[(kc)*BR+(q)]
  #define PPA(kh,q)  Pp[(kh)*BR+(q)]

  const _Float16* Qb=p.Q+(long long)h*S*HD;
  const _Float16* Kb=p.K+(long long)kvh*S*HD;
  const _Float16* Vb=p.V+(long long)kvh*S*HD;

  for(int e=t;e<BR*(HD/8);e+=256){ int dg=e%(HD/8), q=e/(HD/8); int sq=qb+q;
    half8_t a = sq<S ? *(const half8_t*)(Qb+(long long)sq*HD+dg*8) : half8_t{0,0,0,0,0,0,0,0};
    #pragma unroll
    for(int m=0;m<4;m++) QSA(dg*4+m,q)=half2_t{a[2*m],a[2*m+1]}; }

  float acco[QPT][DPT], rm[QPT], rl[QPT];
  #pragma unroll
  for(int i=0;i<QPT;i++){ rm[i]=-1e30f; rl[i]=0.f;
    #pragma unroll
    for(int e=0;e<DPT;e++) acco[i][e]=0.f; }
  __syncthreads();

  const int kmax = (qb+BR-1<S-1)? qb+BR-1 : S-1;     // causal, SQ==SK

  for(int kb=0; kb<=kmax; kb+=BC){
    const bool diag=((kb+BC-1)>=qb);
    if constexpr(STAGE!=PR_NOBAR) __syncthreads();
    // ---------- stage 1: global memory -> LDS ----------
    if constexpr(STAGE!=PR_NOLOAD){
    constexpr int NK=(BC*(HD/8)+255)/256;
    #pragma unroll
    for(int it=0;it<NK;it++){ int e=t+it*256; if(e<BC*(HD/8)){
      int dg=e%(HD/8), kc=e/(HD/8); int sk=kb+kc;
      half8_t a = sk<S ? *(const half8_t*)(Kb+(long long)sk*HD+dg*8) : half8_t{0,0,0,0,0,0,0,0};
      #pragma unroll
      for(int m=0;m<4;m++) KSA(dg*4+m,kc)=half2_t{a[2*m],a[2*m+1]}; } }
    constexpr int NV=(BCH*(HD/8)+255)/256;
    #pragma unroll
    for(int it=0;it<NV;it++){ int e=t+it*256; if(e<BCH*(HD/8)){
      int dg=e%(HD/8), kh=e/(HD/8); int s0=kb+2*kh,s1=s0+1,d0=dg*8;
      half8_t a = s0<S ? *(const half8_t*)(Vb+(long long)s0*HD+d0) : half8_t{0,0,0,0,0,0,0,0};
      half8_t b = s1<S ? *(const half8_t*)(Vb+(long long)s1*HD+d0) : half8_t{0,0,0,0,0,0,0,0};
      #pragma unroll
      for(int m=0;m<8;m++) VSA(kh,d0+m)=half2_t{a[m],b[m]}; } }
    }
    if constexpr(STAGE!=PR_NOBAR) __syncthreads();

    if constexpr(STAGE==ST_LOAD){          // consume LDS so the write is not optimized away
      acco[0][0]+=(float)KSA(tx,ty)[0]+(float)VSA(tx,ty)[0];
      continue;
    }

    // ---------- probe: LDS reads only, no MAC ----------
    if constexpr(STAGE==PR_LDSONLY){
      float sink=0.f;
      #pragma unroll 4
      for(int dh=0;dh<HH;dh++){
        half2_t kv[KPT], qv[QPT];
        #pragma unroll
        for(int j=0;j<KPT;j++) kv[j]=KSA(dh,(j>>1)*32+2*tx+(j&1));
        #pragma unroll
        for(int i=0;i<QPT;i++) qv[i]=QSA(dh,ty*QPT+i);
        sink+=(float)kv[0][0]+(float)qv[0][0];
      }
      #pragma unroll 4
      for(int kh=0;kh<BCH;kh++){
        half2_t vv[DPT];
        #pragma unroll
        for(int e=0;e<DPT;e++) vv[e]=VSA(kh,e*16+tx);
        sink+=(float)vv[0][0];
      }
      acco[0][0]+=sink;
      continue;
    }

    // ---------- probe: MAC only, operands from registers ----------
    if constexpr(STAGE==PR_MACONLY){
      half2_t kv[KPT], qv[QPT], vv[DPT], pv[QPT];
      #pragma unroll
      for(int j=0;j<KPT;j++) kv[j]=KSA(0,(j>>1)*32+2*tx+(j&1));
      #pragma unroll
      for(int i=0;i<QPT;i++){ qv[i]=QSA(0,ty*QPT+i); pv[i]=qv[i]; }
      #pragma unroll
      for(int e=0;e<DPT;e++) vv[e]=VSA(0,e*16+tx);
      float accs[QPT][KPT];
      #pragma unroll
      for(int i=0;i<QPT;i++)
        #pragma unroll
        for(int j=0;j<KPT;j++) accs[i][j]=0.f;
      #pragma unroll 4
      for(int dh=0;dh<HH;dh++)                    // same fdot2 count as GEMM1
        #pragma unroll
        for(int i=0;i<QPT;i++)
          #pragma unroll
          for(int j=0;j<KPT;j++) accs[i][j]=__builtin_amdgcn_fdot2(qv[i],kv[j],accs[i][j],false);
      #pragma unroll 4
      for(int kh=0;kh<BCH;kh++)                   // same fdot2 count as GEMM2
        #pragma unroll
        for(int i=0;i<QPT;i++)
          #pragma unroll
          for(int e=0;e<DPT;e++) acco[i][e]=__builtin_amdgcn_fdot2(pv[i],vv[e],acco[i][e],false);
      #pragma unroll
      for(int i=0;i<QPT;i++)
        #pragma unroll
        for(int j=0;j<KPT;j++) acco[i][j]+=accs[i][j];
      continue;
    }

    // ---------- stage 2: GEMM1 ----------
    float accs[QPT][KPT];
    #pragma unroll
    for(int i=0;i<QPT;i++)
      #pragma unroll
      for(int j=0;j<KPT;j++) accs[i][j]=0.f;
    #pragma unroll 4
    for(int dh=0;dh<HH;dh++){
      half2_t kv[KPT], qv[QPT];
      #pragma unroll
      for(int j=0;j<KPT;j++) kv[j]=KSA(dh,(j>>1)*32+2*tx+(j&1));
      #pragma unroll
      for(int i=0;i<QPT;i++) qv[i]=QSA(dh,ty*QPT+i);
      #pragma unroll
      for(int i=0;i<QPT;i++)
        #pragma unroll
        for(int j=0;j<KPT;j++) accs[i][j]=__builtin_amdgcn_fdot2(qv[i],kv[j],accs[i][j],false);
    }

    if constexpr(STAGE==ST_GEMM1){
      #pragma unroll
      for(int i=0;i<QPT;i++)
        #pragma unroll
        for(int e=0;e<DPT;e++) acco[i][e]+=accs[i][e&(KPT-1)];
      continue;
    }
    if constexpr(STAGE!=PR_NOBAR) __syncthreads();   // K is dead -> Ps alias

    // ---------- stage 3: softmax ----------
    #pragma unroll
    for(int i=0;i<QPT;i++){
      const int qq=qb+ty*QPT+i;
      float sj[KPT], lmax=-1e30f;
      #pragma unroll
      for(int j=0;j<KPT;j++){ int key=kb+(j>>1)*32+2*tx+(j&1); float sv=accs[i][j]*scale2;
        if(diag&&key>qq) sv=-1e30f; sj[j]=sv; lmax=fmaxf(lmax,sv); }
      lmax=red16_max(lmax);
      float mnew=fmaxf(rm[i],lmax);
      float corr=(mnew>rm[i])?__builtin_amdgcn_exp2f(rm[i]-mnew):1.0f;
      float lsum=0.f;
      #pragma unroll
      for(int j=0;j<KPT;j++){ float pj=__builtin_amdgcn_exp2f(sj[j]-mnew); sj[j]=pj; lsum+=pj; }
      lsum=red16_sum(lsum);
      rl[i]=rl[i]*corr+lsum; rm[i]=mnew;
      if(corr!=1.0f){
        #pragma unroll
        for(int e=0;e<DPT;e++) acco[i][e]*=corr;
      }
      if constexpr(STAGE==ST_SOFTM){
        #pragma unroll
        for(int j=0;j<KPT;j++) acco[i][j]+=sj[j];      // consume P without writing to LDS
      } else {
        #pragma unroll
        for(int j=0;j<KPT;j+=2) PPA((j>>1)*16+tx,ty*QPT+i)=half2_t{(_Float16)sj[j],(_Float16)sj[j+1]};
      }
    }
    if constexpr(STAGE==ST_SOFTM) continue;
    if constexpr(STAGE!=PR_NOBAR) __syncthreads();

    if constexpr(STAGE==ST_PSTORE){
      acco[0][0]+=(float)PSA(tx,ty);
      continue;
    }

    // ---------- stage 5: GEMM2 ----------
    #pragma unroll 4
    for(int kh=0;kh<BCH;kh++){
      half2_t pv[QPT], vv[DPT];
      #pragma unroll
      for(int i=0;i<QPT;i++) pv[i]=PPA(kh,ty*QPT+i);
      #pragma unroll
      for(int e=0;e<DPT;e++) vv[e]=VSA(kh,e*16+tx);
      #pragma unroll
      for(int i=0;i<QPT;i++)
        #pragma unroll
        for(int e=0;e<DPT;e++) acco[i][e]=__builtin_amdgcn_fdot2(pv[i],vv[e],acco[i][e],false);
    }
  }

  _Float16* Ob=p.O+(long long)h*S*HD;
  #pragma unroll
  for(int i=0;i<QPT;i++){ int qq=qb+ty*QPT+i; if(qq>=S) continue;
    float inv=((STAGE==ST_FULL||STAGE==PR_NOBAR||STAGE==PR_NOLOAD)&&rl[i]>0.f)?1.f/rl[i]:1.f;
    #pragma unroll
    for(int e=0;e<DPT;e++) Ob[(long long)qq*HD+e*16+tx]=(_Float16)(acco[i][e]*inv); }
  #undef QSA
  #undef KSA
  #undef VSA
  #undef PSA
  #undef PPA
}

__global__ void empty_k(P p){ if(threadIdx.x==1024) p.O[0]=(_Float16)0; }

// ---------------------------------------------------------------------------
static const int HD=256, BR=64, BC=32;
static P g_p; static dim3 g_grid;

template<int STAGE>
static float time_stage(int iters){
  hipLaunchKernelGGL((prof_k<HD,BR,BC,STAGE>),g_grid,dim3(256),0,0,g_p);
  HIP_CHECK(hipDeviceSynchronize());
  hipError_t e=hipGetLastError(); if(e!=hipSuccess){ printf("ERR stage %d: %s\n",STAGE,hipGetErrorString(e)); return 0; }
  for(int i=0;i<3;i++) hipLaunchKernelGGL((prof_k<HD,BR,BC,STAGE>),g_grid,dim3(256),0,0,g_p);
  HIP_CHECK(hipDeviceSynchronize());
  hipEvent_t t0,t1; HIP_CHECK(hipEventCreate(&t0)); HIP_CHECK(hipEventCreate(&t1));
  HIP_CHECK(hipEventRecord(t0));
  for(int i=0;i<iters;i++) hipLaunchKernelGGL((prof_k<HD,BR,BC,STAGE>),g_grid,dim3(256),0,0,g_p);
  HIP_CHECK(hipEventRecord(t1)); HIP_CHECK(hipEventSynchronize(t1));
  float ms=0; HIP_CHECK(hipEventElapsedTime(&ms,t0,t1));
  HIP_CHECK(hipEventDestroy(t0)); HIP_CHECK(hipEventDestroy(t1));
  return ms/iters;
}

int main(int argc,char** argv){
  int S   = argc>1? atoi(argv[1]) : 4096;
  int gqa = argc>2? atoi(argv[2]) : 6;
  const int NH=6;
  const int iters = (S>=32768)?3:(S>=16384)?5:(S>=8192)?10:20;
  if(gqa!=6){
    printf("This profiler is fixed to Qwen TP4 GQA=6; got GQA=%d\n",gqa);
    return 2;
  }
  hipDeviceProp_t pr; HIP_CHECK(hipGetDeviceProperties(&pr,0));
  printf("GPU %s  CU=%d  %d MHz | S=%d NH=%d GQA=%d HD=%d BR=%d BC=%d causal fp16\n\n",
         pr.gcnArchName,pr.multiProcessorCount,pr.clockRate/1000,S,NH,gqa,HD,BR,BC);

  size_t nQ=(size_t)NH*S*HD, nK=(size_t)(NH/gqa)*S*HD;
  std::vector<_Float16> hq(nQ,(_Float16)0.02f), hk(nK,(_Float16)0.02f);
  void *dQ,*dK,*dV,*dO;
  HIP_CHECK(hipMalloc(&dQ,nQ*2)); HIP_CHECK(hipMalloc(&dO,nQ*2));
  HIP_CHECK(hipMalloc(&dK,nK*2)); HIP_CHECK(hipMalloc(&dV,nK*2));
  HIP_CHECK(hipMemcpy(dQ,hq.data(),nQ*2,hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dK,hk.data(),nK*2,hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dV,hk.data(),nK*2,hipMemcpyHostToDevice));
  g_p=P{(const _Float16*)dQ,(const _Float16*)dK,(const _Float16*)dV,(_Float16*)dO,S,gqa,1.f/sqrtf((float)HD)};
  g_grid=dim3((S+BR-1)/BR,NH,1);

  // RGP target mode: full kernel only, a few dispatches, clean output
  if(argc>3 && argv[3][0]=='r'){
    printf("RGP target: 8 full-kernel dispatches S=%d gqa=%d\n",S,gqa);
    for(int i=0;i<8;i++){ hipLaunchKernelGGL((prof_k<HD,BR,BC,ST_FULL>),g_grid,dim3(256),0,0,g_p);
      HIP_CHECK(hipDeviceSynchronize()); }
    printf("done\n");
    HIP_CHECK(hipFree(dQ));HIP_CHECK(hipFree(dK));HIP_CHECK(hipFree(dV));HIP_CHECK(hipFree(dO));
    return 0;
  }

  // launch overhead
  hipEvent_t t0,t1; HIP_CHECK(hipEventCreate(&t0)); HIP_CHECK(hipEventCreate(&t1));
  hipLaunchKernelGGL(empty_k,g_grid,dim3(256),0,0,g_p); HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipEventRecord(t0)); for(int i=0;i<iters;i++) hipLaunchKernelGGL(empty_k,g_grid,dim3(256),0,0,g_p);
  HIP_CHECK(hipEventRecord(t1)); HIP_CHECK(hipEventSynchronize(t1)); float ms_empty=0; HIP_CHECK(hipEventElapsedTime(&ms_empty,t0,t1)); ms_empty/=iters; HIP_CHECK(hipEventDestroy(t0)); HIP_CHECK(hipEventDestroy(t1));

  float s1=time_stage<ST_LOAD>(iters);
  float s2=time_stage<ST_GEMM1>(iters);
  float s3=time_stage<ST_SOFTM>(iters);
  float s4=time_stage<ST_PSTORE>(iters);
  float s5=time_stage<ST_FULL>(iters);
  float pm=time_stage<PR_MACONLY>(iters);
  float pl=time_stage<PR_LDSONLY>(iters);
  float pb=time_stage<PR_NOBAR>(iters);
  float pn=time_stage<PR_NOLOAD>(iters);

  double fl=2.0*(double)NH*(double)S*(double)S*HD;   // causal: 4*H*S*S*D/2
  double tf_full=fl/(s5*1e-3)/1e12;

  // total tiles processed (for us per tile)
  double tiles=0; for(int qb=0;qb<S;qb+=BR){ int kmax=(qb+BR-1<S-1)?qb+BR-1:S-1; tiles+=(kmax/BC)+1; }
  tiles*=NH;

  auto row=[&](const char* nm,float cum,float prev){
    double d=cum-prev;
    printf("  %-26s %8.3f ms  %+8.3f ms  %5.1f%%   %7.2f ns/tile\n",
           nm,cum,d,100.0*d/s5,d*1e6/tiles);
  };
  printf("CUMULATIVE PROFILE (delta = stage cost)\n");
  printf("  %-26s %8s  %8s  %5s   %s\n","stage","total","delta","share","per KV tile");
  row("0 empty launch",ms_empty,0.f);
  row("1 + K/V global->LDS",s1,ms_empty);
  row("2 + GEMM1 (QK^T)",s2,s1);
  row("3 + softmax",s3,s2);
  row("4 + write P to LDS",s4,s3);
  row("5 + GEMM2 (P*V) = FULL",s5,s4);
  printf("\n  FULL KERNEL: %.3f ms = %.1f TFLOP/s   (tiles %.0f)\n",s5,tf_full,tiles);

  printf("\nPROBES (not cumulative, same fdot2 count)\n");
  printf("  %-26s %8.3f ms   %5.1f%% of full   -> %.1f TFLOP/s equiv.\n",
         "MAC-only (from registers)",pm,100.0*pm/s5,fl/(pm*1e-3)/1e12);
  printf("  %-28s %7.3f ms  %5.1f%% of full   -> %5.1f TFLOP/s equiv.\n",
         "full WITHOUT BARRIERS",pb,100.0*pb/s5,fl/(pb*1e-3)/1e12);
  printf("  %-28s %7.3f ms  %5.1f%% of full   -> %5.1f TFLOP/s equiv.\n",
         "full WITHOUT K/V load",pn,100.0*pn/s5,fl/(pn*1e-3)/1e12);
  printf("  %-26s %8.3f ms   %5.1f%% of full\n","LDS-only (reads, no MAC)",pl,100.0*pl/s5);
  printf("  %-26s %8.3f ms   %5.1f%% of full\n","K/V load (stage 1)",s1-ms_empty,100.0*(s1-ms_empty)/s5);

  HIP_CHECK(hipFree(dQ));HIP_CHECK(hipFree(dK));HIP_CHECK(hipFree(dV));HIP_CHECK(hipFree(dO));
  return 0;
}
