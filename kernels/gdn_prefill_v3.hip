// SPDX-License-Identifier: GPL-3.0-or-later
// gdn_prefill_v3.hip — GDN PREFILL v3: VS=32 (4 V-slices) -> 2x active CUs.
// BT=64 (integration-compatible: the WY chain shares FLA_CHUNK_SIZE=64, and h
// [B,NT,H,V,K] must match chunk_fwd_o's chunking — so BT is FIXED at 64; the
// parallelism lever at B=1 is the V-slice count, not the chunk size).
//
// Why v3: at B=1 the v2 grid (V/64=2 x B*H=12) = 24 WGs on 60 CUs = 40% of
// CUs idle. The kernel is latency-bound -> v3 doubles the WGs (V/32=4 x 12 =
// 48, 80% of CUs). Per-WG work halves (VS=32), per-thread FLOPs halve
// (GEMM1 4x2=8 acc, GEMM2 2x8=16 acc). Same math, same output as v2/Triton.
//
// Same design as v2 (house fdot2 + half2 LDS, fp32 state in regs): 256
// threads (ty,tx) 16x16. Thread map (VS=32, BT=64, K=128):
//   state S[2][8]: v=ty*2+i (i<2), c=tx*8+e (e<8)   (GEMM2 A-operand + GEMM1 acc)
//   GEMM1 v[m][n]=u-v: m=ty*4+i (i<4, 64 rows), n=tx*2+j (j<2, 32 cols), reduce K
//   GEMM2 S[v][c]+=sum_t vT[v][t]*k[t][c]: v=ty*2+i, c=tx*8+e, reduce BT
// LDS union 24KB: GEMM1 {w2[64m][64k2] 16KB, hT2[64k2][32v] 8KB};
//   GEMM2 {vT2[32t2][32v] 4KB, k2b[32t2][128k] 16KB} (aliases the dead GEMM1
//   region — same staging-order discipline as v2: k2b staged AFTER GEMM1 sync).
// grid (V/32=4, B*H). fp16 data, fp32 state, g natural-log.

#include "fa_common.hpp"
#ifndef GDN_PREFILL_V3_HIP
#define GDN_PREFILL_V3_HIP
#include "gdn_prefill.hip"   // GdnPrefillParams + v1

__global__ __launch_bounds__(256)
void gdn_prefill_k64_v3(GdnPrefillParams p)
{
    typedef _Float16 T;
    constexpr int K=128, V=128, VS=32, BT=64;
    const int vs=blockIdx.x, nh=blockIdx.y;
    const int n=nh/p.H, h=nh%p.H, hk=h/(p.H/p.Hg);
    const int t=threadIdx.x, ty=t>>4, tx=t&15;
    const int NT=(p.T+BT-1)/BT;
    const long long baseT=(long long)n*p.T;

    __shared__ union {
        struct { half2_t w2[BT*(K/2)];  half2_t hT2[(K/2)*VS]; };      // GEMM1 24KB
        struct { half2_t vT2[(BT/2)*VS]; half2_t k2b[(BT/2)*K]; };     // GEMM2 20KB
    } L;
    __shared__ float sg[BT];

    // state S[VS=32][K=128] fp32: v=ty*2+i (i<2), c=tx*8+e (e<8)
    float S[2][8];
    if(p.h0){ const float* h0b=p.h0+((long long)n*p.H+h)*(long long)V*K;
      #pragma unroll
      for(int i=0;i<2;i++) for(int e=0;e<8;e++) S[i][e]=h0b[(long long)(vs*VS+ty*2+i)*K+(tx*8+e)];
    } else {
      #pragma unroll
      for(int i=0;i<2;i++) for(int e=0;e<8;e++) S[i][e]=0.f;
    }

    for(int c=0;c<NT;c++){
        const int t0=c*BT;
        // ---- 1. store h fp16 (chunk state) ----
        { T* hb=p.h+(((long long)n*NT+c)*p.H+h)*(long long)V*K;
          #pragma unroll
          for(int i=0;i<2;i++){ T* row=hb+(long long)(vs*VS+ty*2+i)*K+(tx*8);
            #pragma unroll
            for(int q=0;q<8;q++) row[q]=(T)S[i][q]; } }
        // ---- 2. stage w -> w2, g -> sg (k2b staged after GEMM1: union alias) ----
        { const T* wg=p.w+((baseT+t0)*p.H+h)*K;
          const float* gg=p.g+(baseT+t0)*p.H+h;
          const long long sww=(long long)p.H*K;
          for(int idx=t; idx<BT*(K/2); idx+=256){ int m=idx/(K/2), k2=idx%(K/2);
            const bool ok=(t0+m)<p.T; T a=(T)0,b=(T)0;
            if(ok){ const T* r=wg+m*sww+2*k2; a=r[0]; b=r[1]; }
            L.w2[idx]=half2_t{a,b}; }
          for(int idx=t; idx<BT; idx+=256) sg[idx]= ((t0+idx)<p.T)? gg[(long long)idx*p.H] : gg[(long long)((p.T-t0-1))*p.H];
        }
        // ---- 3. stage hT2[k2][v-local] = half2(S[v][2k2], S[v][2k2+1]) ----
        {
          #pragma unroll
          for(int i=0;i<2;i++){ const int vl=ty*2+i;
            #pragma unroll
            for(int q=0;q<4;q++) L.hT2[(tx*4+q)*VS+vl]=half2_t{(T)S[i][2*q],(T)S[i][2*q+1]}; } }
        __syncthreads();
        const float gl=sg[BT-1]; const float decl=expf(gl);
        // ---- 4. GEMM1: v[m][n]=sum_{k2} w2[m][k2] . hT2[k2][n]  (fdot2) ----
        float v8[4][2];
        #pragma unroll
        for(int i=0;i<4;i++) for(int j=0;j<2;j++) v8[i][j]=0.f;
        { const int m0=ty*4, n0=tx*2;
          #pragma unroll 4
          for(int k2=0;k2<K/2;k2++){
            half2_t av[4], bv[2];
            #pragma unroll
            for(int i=0;i<4;i++) av[i]=L.w2[(m0+i)*(K/2)+k2];
            #pragma unroll
            for(int j=0;j<2;j++) bv[j]=L.hT2[k2*VS+(n0+j)];
            #pragma unroll
            for(int i=0;i<4;i++)
              #pragma unroll
              for(int j=0;j<2;j++) v8[i][j]=__builtin_amdgcn_fdot2(av[i],bv[j],v8[i][j],false);
          } }
        __syncthreads();   // GEMM1 done reading w2/hT2 before epilogue writes vT2/k2b
        // ---- 4b. stage k2b now (aliases the DEAD w2/hT2 region) ----
        { const T* kg=p.k+((baseT+t0)*p.Hg+hk)*K;
          const long long swk=(long long)p.Hg*K;
          for(int idx=t; idx<(BT/2)*K; idx+=256){ int t2=idx/K, kk=idx%K;
            const bool ok0=(t0+2*t2)<p.T, ok1=(t0+2*t2+1)<p.T; T a,b;
            a= ok0? kg[(2*t2)*swk+kk] : (T)0; b= ok1? kg[(2*t2+1)*swk+kk] : (T)0;
            L.k2b[idx]=half2_t{a,b}; } }
        // ---- 5. epilogue: v_new=u-v (ungated); gated v -> vT2; decay S ----
        { const T* ug=p.u+((baseT+t0)*p.H+h)*V;
          const long long swv=(long long)p.H*V;
          #pragma unroll
          for(int i=0;i<4;i++){ const int m=ty*4+i; const bool ok=(t0+m)<p.T;
            const float gm=sg[m]; const float gate= ok? expf(gl-gm):0.f;
            #pragma unroll
            for(int j=0;j<2;j++){ const int nloc=tx*2+j; const int nn=vs*VS+nloc;
              const float vraw=(ok? (float)ug[m*swv+nn]:0.f) - v8[i][j];
              const float gated=vraw*gate;
              half2_t* pp=reinterpret_cast<half2_t*>(&L.vT2[((ty*4+i)>>1)*VS+nloc]);
              if((i&1)==0) pp->x=(T)gated; else pp->y=(T)gated;
              if(ok) p.v_new[((baseT+t0+m)*p.H+h)*V+nn]=(T)vraw; } }
          #pragma unroll
          for(int i=0;i<2;i++) for(int e=0;e<8;e++) S[i][e]*=decl;
        }
        __syncthreads();
        // ---- 6. GEMM2: S[v][c]+=sum_{t2} vT2[t2][v] . k2b[t2][c]  (fdot2) ----
        { const int v0=ty*2, c0=tx*8;
          #pragma unroll 4
          for(int t2=0;t2<BT/2;t2++){
            half2_t av[2];
            #pragma unroll
            for(int i=0;i<2;i++) av[i]=L.vT2[t2*VS+(v0+i)];
            #pragma unroll
            for(int i=0;i<2;i++)
              #pragma unroll
              for(int e=0;e<8;e++) S[i][e]=__builtin_amdgcn_fdot2(av[i],L.k2b[t2*K+(c0+e)],S[i][e],false);
          } }
        __syncthreads();
    }
    if(p.ht){ float* htp=p.ht+((long long)n*p.H+h)*(long long)V*K;
      #pragma unroll
      for(int i=0;i<2;i++) for(int e=0;e<8;e++)
        htp[(long long)(vs*VS+ty*2+i)*K+(tx*8+e)]=S[i][e]; }
}

// ---- launcher (host) : VS=32 -> grid (4, B*H) ----
inline void gdn_prefill_v3_launch(const GdnPrefillParams& p, void* stream){
    const dim3 grid(4, p.B * p.H);
    const dim3 block(256);
    gdn_prefill_k64_v3<<<grid, block, 0, (hipStream_t)stream>>>(p);
}

#endif // GDN_PREFILL_V3_HIP
