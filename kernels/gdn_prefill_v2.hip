// SPDX-License-Identifier: GPL-3.0-or-later
// gdn_prefill_v2.hip — GDN PREFILL v2: house __builtin_amdgcn_fdot2 GEMMs +
// half2/bank-spread LDS staging (BT=64). Same algorithm/ABI as gdn_prefill.hip
// (v1 scalar scaffold, validated). v2 = the performance version: fp16 fdot2
// (2x MAC rate, single fp16->f32 op) instead of scalar fp32 FMA.
//
// Thread map (== v1, proven correct): 256 threads (ty,tx) 16x16.
//   GEMM1 v = w@hT : m=ty*4+i (i<4), n=tx*4+j (j<4), reduce K=128 (64 half2)
//   GEMM2 S += vT@k : v=ty*4+i (i<4), c=tx*8+e (e<8), reduce BT=64 (32 half2)
// State S[VS=64][K=128] fp32 in regs (4x8/thread) — unchanged from v1.
// LDS (union, max 32KB -> 2 WGs/CU): GEMM1 uses w2[64m][64k2]+hT2[64k2][64n],
//   GEMM2 reuses the same 32KB as vT2[32t2][64v]+k2b[32t2][128k].
#include "fa_common.hpp"
#ifndef GDN_PREFILL_V2_HIP
#define GDN_PREFILL_V2_HIP
#include "gdn_prefill.hip"   // GdnPrefillParams + v1

__global__ __launch_bounds__(256)
void gdn_prefill_k64_v2(GdnPrefillParams p)
{
    typedef _Float16 T;
    constexpr int K=128, V=128, VS=64, BT=64;
    const int vs=blockIdx.x, nh=blockIdx.y;
    const int n=nh/p.H, h=nh%p.H, hk=h/(p.H/p.Hg);
    const int t=threadIdx.x, ty=t>>4, tx=t&15;
    const int NT=(p.T+BT-1)/BT;
    const long long baseT=(long long)n*p.T;

    __shared__ union {
        struct { half2_t w2[BT*(K/2)]; half2_t hT2[(K/2)*VS]; };       // GEMM1 (32KB)
        struct { half2_t vT2[(BT/2)*VS]; half2_t k2b[(BT/2)*K]; };     // GEMM2 (24KB, aliases)
    } L;
    __shared__ float sg[BT];

    // state S[VS][K] fp32: v=ty*4+i (i<4), c=tx*8+e (e<8)
    float S[4][8];
    if(p.h0){ const float* h0b=p.h0+((long long)n*p.H+h)*(long long)V*K;
      #pragma unroll
      for(int i=0;i<4;i++) for(int e=0;e<8;e++) S[i][e]=h0b[(long long)(vs*VS+ty*4+i)*K+(tx*8+e)];
    } else {
      #pragma unroll
      for(int i=0;i<4;i++) for(int e=0;e<8;e++) S[i][e]=0.f; }

    for(int c=0;c<NT;c++){
        const int t0=c*BT, t_end=min(t0+BT,p.T);
        // ---- 1. store h fp16 (chunk state) ----
        { T* hb=p.h+(((long long)n*NT+c)*p.H+h)*(long long)V*K;
          #pragma unroll
          for(int i=0;i<4;i++){ T* row=hb+(long long)(vs*VS+ty*4+i)*K+(tx*8);
            #pragma unroll
            for(int q=0;q<8;q++) row[q]=(T)S[i][q]; } }
        // ---- 2. stage w -> LDS (w2), g -> sg. (k2b is staged AFTER GEMM1: in
        //      the 32KB union it aliases the dead w2[8K..16K]+hT2[16K..24K];
        //      staging it here (live region) would corrupt GEMM1's w2 rows 32-63.) ----
        { const T* wg=p.w+((baseT+t0)*p.H+h)*K;
          const float* gg=p.g+(baseT+t0)*p.H+h;
          const long long sww=(long long)p.H*K;
          // w2[m][k2] = half2(w[m][2k2], w[m][2k2+1]); OOB rows -> 0
          for(int idx=t; idx<BT*(K/2); idx+=256){ int m=idx/(K/2), k2=idx%(K/2);
            const bool ok=(t0+m)<p.T; T a=(T)0,b=(T)0;
            if(ok){ const T* r=wg+m*sww+2*k2; a=r[0]; b=r[1]; }
            L.w2[idx]=half2_t{a,b}; }
          for(int idx=t; idx<BT; idx+=256) sg[idx]= ((t0+idx)<p.T)? gg[(long long)idx*p.H] : gg[(long long)((p.T-t0-1))*p.H];
        }
        // ---- 3. stage hT2[k2][n] = half2(S[n][2k2], S[n][2k2+1]) (state->LDS, transposed).
        //      thread holds LOCAL v-row vl=ty*4+i and cols c=tx*8+e -> 4 pairs at k2=tx*4..+3.
        {
          #pragma unroll
          for(int i=0;i<4;i++){ const int vl=ty*4+i;
            #pragma unroll
            for(int q=0;q<4;q++) L.hT2[(tx*4+q)*VS+vl]=half2_t{(T)S[i][2*q],(T)S[i][2*q+1]}; } }
        __syncthreads();
        const float gl=sg[BT-1]; const float decl=expf(gl);
        // ---- 4. GEMM1: v[m][n]=sum_{k2} w2[m][k2] . hT2[k2][n]  (fdot2) ----
        float v8[4][4];
        #pragma unroll
        for(int i=0;i<4;i++) for(int j=0;j<4;j++) v8[i][j]=0.f;
        { const int m0=ty*4, n0=tx*4;
          #pragma unroll 4
          for(int k2=0;k2<K/2;k2++){
            half2_t av[4], bv[4];
            #pragma unroll
            for(int i=0;i<4;i++) av[i]=L.w2[(m0+i)*(K/2)+k2];
            #pragma unroll
            for(int j=0;j<4;j++) bv[j]=L.hT2[k2*VS+(n0+j)];
            #pragma unroll
            for(int i=0;i<4;i++)
              #pragma unroll
              for(int j=0;j<4;j++) v8[i][j]=__builtin_amdgcn_fdot2(av[i],bv[j],v8[i][j],false);
          } }
        __syncthreads();   // GEMM1 done reading w2/hT2 before epilogue writes vT2 (aliases w2)
        // ---- 4b. stage k2b now (aliases the DEAD w2/hT2 region in the union) ----
        { const T* kg=p.k+((baseT+t0)*p.Hg+hk)*K;
          const long long swk=(long long)p.Hg*K;
          for(int idx=t; idx<(BT/2)*K; idx+=256){ int t2=idx/K, kk=idx%K;
            const bool ok0=(t0+2*t2)<p.T, ok1=(t0+2*t2+1)<p.T; T a,b;
            a= ok0? kg[(2*t2)*swk+kk] : (T)0; b= ok1? kg[(2*t2+1)*swk+kk] : (T)0;
            L.k2b[idx]=half2_t{a,b}; } }
        // ---- 5. epilogue: v_new=u-v (ungated, stored); gated v -> vT2 for GEMM2; decay S ----
        { const T* ug=p.u+((baseT+t0)*p.H+h)*V;
          const long long swv=(long long)p.H*V;
          #pragma unroll
          for(int i=0;i<4;i++){ const int m=ty*4+i; const bool ok=(t0+m)<p.T;
            const float gm=sg[m]; const float gate= ok? expf(gl-gm):0.f;
            #pragma unroll
            for(int j=0;j<4;j++){ const int nloc=tx*4+j; const int nn=vs*VS+nloc;
              const float vraw=(ok? (float)ug[m*swv+nn]:0.f) - v8[i][j];
              const float gated=vraw*gate;
              // vT2[t2][v-local] = half2(vT[2t2][v], vT[2t2+1][v]); here t=m
              half2_t* pp=reinterpret_cast<half2_t*>(&L.vT2[(m>>1)*VS+nloc]);
              if((m&1)==0) pp->x=(T)gated; else pp->y=(T)gated;
              if(ok) p.v_new[((baseT+t0+m)*p.H+h)*V+nn]=(T)vraw; } }
          #pragma unroll
          for(int i=0;i<4;i++) for(int e=0;e<8;e++) S[i][e]*=decl;
        }
        __syncthreads();
        // ---- 6. GEMM2: S[v][c]+=sum_{t2} vT2[t2][v] . k2b[t2][c]  (fdot2) ----
        { const int v0=ty*4, c0=tx*8;
          #pragma unroll 4
          for(int t2=0;t2<BT/2;t2++){
            half2_t av[4];
            #pragma unroll
            for(int i=0;i<4;i++) av[i]=L.vT2[t2*VS+(v0+i)];
            #pragma unroll
            for(int i=0;i<4;i++)
              #pragma unroll
              for(int e=0;e<8;e++) S[i][e]=__builtin_amdgcn_fdot2(av[i],L.k2b[t2*K+(c0+e)],S[i][e],false);
          } }
        __syncthreads();
    }
    if(p.ht){ float* htp=p.ht+((long long)n*p.H+h)*(long long)V*K;
      #pragma unroll
      for(int i=0;i<4;i++) for(int e=0;e<8;e++)
        htp[(long long)(vs*VS+ty*4+i)*K+(tx*8+e)]=S[i][e]; }
}

#endif // GDN_PREFILL_V2_HIP
