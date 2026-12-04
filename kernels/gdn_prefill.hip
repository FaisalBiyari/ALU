// SPDX-License-Identifier: GPL-3.0-or-later
// gdn_prefill.hip — GDN PREFILL, ALU port of chunk_gated_delta_rule_fwd_kernel_h
// (vllm FLA chunk_delta_h.py). Correct-first v1: 256 threads (16x16), state h
// in registers, per-chunk 2 GEMMs (v = w@hT, h += vT@k) + intra-chunk gate.
//
// Semantics == Triton (validated against chunk_gated_delta_rule_fwd_h):
//   per (n, h, vs): for c in chunks:
//     store h (chunk state) fp16
//     v = u - w@hT ;  v *= exp2(g_last - g[t]) (last-chunk masked)
//     h *= exp2(g_last) ;  h += vT@k
//   optional ht (final, fp32).  g in LOG2 units (exact exp via exp2).
// SHAPES: K=V=128, H value heads, Hg key heads (H%Hg==0), BT=64, VS=64 (grid.x=2).
// Correct-first: direct half loads from LDS (bank conflicts OK); half2/bank
// optimization + BT=128/256 in v2.
//
// MEASURED (2026-10-18, W6800X, prod shapes B=1 H=12 Hg=4 BT=64):
//   CORRECT: relerr 5e-5..6e-4 vs Triton (h, v_new, ht), T=256..16384
//            (fp16 rounding floor — the Triton ref stores h as fp16 too).
//   SLOWER:  0.41x of Triton (1498 vs 610 us/layer @T=1k; 0.42x @T=245k).
//            v1 is the correctness scaffold (scalar fp32 FMA GEMMs); v2 =
//            house __builtin_amdgcn_fdot2 + half2/bank-spread LDS + optional
//            BT=128/256 (fewer serial steps) is the performance version.

#include "fa_common.hpp"
#ifndef GDN_PREFILL_HIP
#define GDN_PREFILL_HIP

struct GdnPrefillParams {
    const _Float16* k;      // [B,T,Hg,K] fp16
    const _Float16* w;      // [B,T,H,K]  fp16
    const _Float16* u;      // [B,T,H,V]  fp16
    const float* g;         // [B,T,H]    fp32 (NATURAL log, chunk-local cumsum)
    const float* h0;        // [B,H,V,K]  fp32 (initial state, null ok)
    _Float16* h;            // [B,NT,H,V,K] fp16 OUT
    _Float16* v_new;        // [B,T,H,V]  fp16 OUT
    float* ht;              // [B,H,V,K]  fp32 OUT (null ok)
    int B, T, H, Hg, K, V, BT;
};

// BT=64, VS=64, K=V=128. 256 threads = (ty,tx) 16x16.
__global__ __launch_bounds__(256)
void gdn_prefill_k64(GdnPrefillParams p)
{
    typedef _Float16 T;
    constexpr int K=128, V=128, VS=64, BT=64;
    const int vs=blockIdx.x, nh=blockIdx.y;
    const int n=nh/p.H, h=nh%p.H, hk=h/(p.H/p.Hg);
    const int t=threadIdx.x, ty=t>>4, tx=t&15;
    const int NT=(p.T+BT-1)/BT;
    const long long baseT=(long long)n*p.T;

    __shared__ T sw[BT*K];    // w [BT][K]  (m,k)
    __shared__ T sh[VS*K];    // h [VS][K]  (n,k)  GEMM1 B-op
    __shared__ T vnl[VS*BT];  // v_new [VS][BT] (v,t)  GEMM2 A-op
    __shared__ T sk[K*BT];    // k [K][BT]  (c,t)  GEMM2 B-op
    __shared__ float sg[BT];  // g

    // state h[VS][K] fp32: thread owns v=ty*4+i (i<4), c=tx*8+e (e<8)
    float S[4][8];
    if(p.h0){
      const float* h0b=p.h0+((long long)n*p.H+h)*(long long)V*K;
      #pragma unroll
      for(int i=0;i<4;i++) for(int e=0;e<8;e++)
        S[i][e]=h0b[(long long)(vs*VS+ty*4+i)*K+(tx*8+e)];
    } else {
      #pragma unroll
      for(int i=0;i<4;i++) for(int e=0;e<8;e++) S[i][e]=0.f;
    }

    for(int c=0;c<NT;c++){
        const int t0=c*BT, t_end=min(t0+BT,p.T);
        // ---- 1. store h fp16 ----
        { T* hb=p.h+(((long long)n*NT+c)*p.H+h)*(long long)V*K;
          #pragma unroll
          for(int i=0;i<4;i++) for(int e=0;e<8;e+=8){
            T* row=hb+(long long)(vs*VS+ty*4+i)*K+(tx*8+e);
            #pragma unroll
            for(int q=0;q<8;q++) row[q]= (T)S[i][q];
          } }
        // ---- 2. stage w, k, g -> LDS ----
        // token strides: k -> Hg*K, w -> H*K, u -> H*V, g -> H  ([B,T,heads,dim])
        { const T* wg=p.w+((baseT+t0)*p.H+h)*K;
          const T* kg=p.k+((baseT+t0)*p.Hg+hk)*K;
          const float* gg=p.g+(baseT+t0)*p.H+h;
          const long long sww=(long long)p.H*K, swk=(long long)p.Hg*K;
          for(int idx=t; idx<BT*K; idx+=256){ int m=idx>>7, kk=idx&127;
            sw[m*K+kk]= ((t0+m)<p.T)? wg[m*sww+kk] : (T)0; }
          for(int idx=t; idx<K*BT; idx+=256){ int cc=idx>>6, tt=idx&63;
            sk[cc*BT+tt]= ((t0+tt)<p.T)? kg[tt*swk+cc] : (T)0; } // k[c][t]=kg[t][c]
          for(int idx=t; idx<BT; idx+=256) sg[idx]= ((t0+idx)<p.T)? gg[(long long)idx*p.H] : gg[(long long)((p.T-t0-1))*p.H];
        }
        // ---- 3. stage h [VS][K] (n,k) -> sh (from state regs, transposed) ----
        { const float gl=sg[BT-1];
          #pragma unroll
          for(int i=0;i<4;i++) for(int e=0;e<8;e++){
            const int vv=ty*4+i, cc=tx*8+e;
            sh[vv*K+cc]=(T)S[i][e];
          } }
        __syncthreads();
        const float gl2=sg[BT-1]; const float decl=expf(gl2);   // g in NATURAL log (use_exp2=False)
        // ---- 4. GEMM1: v[m][n]=sum_k sw[m][k]*sh[n][k] ; thread m=ty*4+i,n=tx*4+j ----
        float v8[4][4];
        #pragma unroll
        for(int i=0;i<4;i++) for(int j=0;j<4;j++){
          float acc=0.f;
          const int m=ty*4+i, nn=tx*4+j;
          #pragma unroll 8
          for(int kk=0;kk<K;kk++) acc += (float)sw[m*K+kk]*(float)sh[nn*K+kk];
          v8[i][j]=acc;
        }
        // ---- 5. epilogue: v_new = u - v (UNgated, stored for chunk_o);
        //      gated v used only for state update; S decayed after GEMM1 ----
        { const T* ug=p.u+((baseT+t0)*p.H+h)*V;
          const long long swv=(long long)p.H*V;
          #pragma unroll
          for(int i=0;i<4;i++){
            const int m=ty*4+i; const bool ok=(t0+m)<p.T;
            const float gm=sg[m]; const float gate= ok? expf(gl2-gm):0.f;
            #pragma unroll
            for(int j=0;j<4;j++){
              const int nloc=tx*4+j;                        // local V-col within this slice
              const int nn=vs*VS+nloc;                      // global V-col
              const float vraw = (ok? (float)ug[m*swv+nn] : 0.f) - v8[i][j];
              vnl[nloc*BT+m]=(T)(vraw*gate);                // gated -> state update (local)
              if(ok) p.v_new[((baseT+t0+m)*p.H+h)*V+nn]=(T)vraw;  // ungated WY value
            }
          }
          #pragma unroll
          for(int i=0;i<4;i++) for(int e=0;e<8;e++) S[i][e]*=decl;
        }
        __syncthreads();
        // ---- 6. GEMM2: S[v][c]+=sum_t vnl[v][t]*sk[c][t] ; v=ty*4+i, c=tx*8+e ----
        #pragma unroll
        for(int i=0;i<4;i++) for(int e=0;e<8;e++){
          const int vv=ty*4+i, cc=tx*8+e; float acc=0.f;
          #pragma unroll 8
          for(int tt=0;tt<BT;tt++) acc += (float)vnl[vv*BT+tt]*(float)sk[cc*BT+tt];
          S[i][e]+=acc;
        }
        __syncthreads();
    }
    // ---- ht (final state fp32) ----
    if(p.ht){ float* htp=p.ht+((long long)n*p.H+h)*(long long)V*K;
      #pragma unroll
      for(int i=0;i<4;i++) for(int e=0;e<8;e++)
        htp[(long long)(vs*VS+ty*4+i)*K+(tx*8+e)]=S[i][e]; }
}

// ---- launcher (host) ----
inline void gdn_prefill_launch(const GdnPrefillParams& p, void* stream){
    const dim3 grid(2, p.B * p.H);   // (V-slice, n*H)
    const dim3 block(256);
    gdn_prefill_k64<<<grid, block, 0, (hipStream_t)stream>>>(p);
}

#endif // GDN_PREFILL_HIP
