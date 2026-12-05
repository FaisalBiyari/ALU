// SPDX-License-Identifier: GPL-3.0-only
// gdn_decode_v4.hip — GDN single-token DECODE, v4: SYNC-FREE, all-registers.
//
// v2 (gdn_dec) stages q/k into LDS and computes the q/k L2-norm as a 2-stage
// reduction (per-group red16_sum -> t==0 sums 8 partials -> re-broadcast):
// 3 extra __syncthreads on top of the staging sync.
//
// v4 insight: the thread layout tiles the 128 q/k cols as 8-per-lane across the
// 16 lanes of each DPP group, so EVERY group already holds all 128 cols. The
// norm is therefore ONE red16_sum in registers, and q/k need no LDS at all
// (loaded straight from global, L2-cached). Result: NO LDS, NO __syncthreads,
// everything in registers. The state math (decay ONCE, r=S@k, u=(v-r)*beta,
// S+=u*k, o=S@q) is byte-identical in structure to v2 (bit-exact vs Triton),
// so v4 is bit-exact too.
//
// ABI = v2 (GdnDecParams from gdn_decode.hip); this file adds gdn_dec_v4 + its
// launcher. Grid = B*HV*8 (NVS=8, 16 V-rows/WG), 256 threads.

#include "fa_common.hpp"
#include "gdn_decode.hip"          // GdnDecParams + gdn_softplus

template<class DT>
__global__ __launch_bounds__(256)
void gdn_dec_v4(GdnDecParams p)
{
    typedef typename DT::T T;
    constexpr int K = 128, V = 128, NVS = V / 16;
    const int w     = blockIdx.x;
    const int i_hv  = w / NVS;
    const int vs    = w % NVS;
    const int hv    = i_hv % p.HV;
    const int i_tok = i_hv / p.HV;
    const int i_h   = hv / (p.HV / p.H);
    const int t     = threadIdx.x;
    const int rr    = t >> 4;
    const int c0    = (t & 15) * (K / 16);      // 8 consecutive cols (c0..c0+7)
    const int row   = vs * 16 + rr;
    const int slot  = p.ssm_idx[i_tok];
    const bool valid = (slot > p.null_block_id);
    // Uniform per workgroup; fail asynchronously before forming an invalid state address.
    if (valid && (slot >= p.state_slots)) {
        __builtin_trap();
        return;
    }
    if(!valid){
        if((t & 15) == 0)
            p.out[(size_t)i_tok*p.stride_out + (size_t)hv*V + row] = (T)0.0f;
        return;
    }

    const _Float16* mq   = p.mixed_qkv + (size_t)i_tok * p.stride_mixed;
    const _Float16* qrow = mq + i_h*K;                    // q head i_h (GQA-shared)
    const _Float16* krow = mq + p.H*K + i_h*K;            // k head i_h
    const _Float16* vrow = mq + 2*p.H*K + hv*V + row;     // v for THIS V-row
    float* Srow = p.ssm_state
        + (size_t)slot*p.stride_slot + (size_t)hv*V*K + (size_t)row*K + c0;

    // ---- ISSUE state load EARLY (2 x float4, in flight while q/k load) ----
    float4 s0 = *reinterpret_cast<const float4*>(Srow);
    float4 s1 = *reinterpret_cast<const float4*>(Srow + 4);

    // ---- q/k: 8 consecutive cols each (16B = half8_t of _Float16) ----
    //      (A float4 is 16B = EIGHT _Float16, not four — the house unpack is
    //       half8_t + per-element cast, exactly like fa_decode.hip.)
    float q[8], k[8];
    {
        half8_t qa = *(const half8_t*)(qrow + c0);   // cols c0..c0+7
        half8_t ka = *(const half8_t*)(krow + c0);
        #pragma unroll
        for(int c = 0; c < 8; c++){ q[c] = (float)qa[c]; k[c] = (float)ka[c]; }
    }

    // ---- gate (per value head; scalar loads are L2-cached, redundant per thr) ----
    const float x    = (float)(*reinterpret_cast<const _Float16*>(p.a + (size_t)i_tok*p.stride_a + hv))
                     + gdn_decay_value(p.dt_bias, hv, p.dt_bias_fp32);
    const float g    = -expf(gdn_decay_value(p.A_log, hv, p.A_log_fp32))
                     * gdn_softplus(x, 20.0f);
    const float eg   = expf(g);
    const float beta = 1.0f / (1.0f + expf(-(float)(*reinterpret_cast<const _Float16*>(p.b + (size_t)i_tok*p.stride_b + hv))));

    // ---- L2-normalize q,k: the 16 lanes of this group span ALL 128 cols, so
    //      one red16_sum of the per-thread 8-col partial = the full 128-dot.
    //      q scaled by scale, k not (matches the reference). ----
    float qn = 0.0f, kn = 0.0f;
    #pragma unroll
    for(int c = 0; c < 8; c++){ qn += q[c]*q[c]; kn += k[c]*k[c]; }
    qn = red16_sum(qn);
    kn = red16_sum(kn);
    const float qsc = p.scale * rsqrtf(qn + 1e-6f);
    const float ksc = rsqrtf(kn + 1e-6f);
    #pragma unroll
    for(int c = 0; c < 8; c++){ q[c] *= qsc; k[c] *= ksc; }

    const float v = (float)(*reinterpret_cast<const _Float16*>(vrow));

    // ---- decay FIRST (exactly ONCE; do not loop — see v2 bug #5) ----
    s0.x*=eg; s0.y*=eg; s0.z*=eg; s0.w*=eg;
    s1.x*=eg; s1.y*=eg; s1.z*=eg; s1.w*=eg;

    // ---- r = S(decayed) @ k (one red16_sum over the group = full 128-dot) ----
    float rp = s0.x*k[0]+s0.y*k[1]+s0.z*k[2]+s0.w*k[3]
             + s1.x*k[4]+s1.y*k[5]+s1.z*k[6]+s1.w*k[7];
    const float r  = red16_sum(rp);
    const float u  = (v - r) * beta;

    // ---- low-rank update S += u*k (registers) ----
    s0.x += u*k[0]; s0.y += u*k[1]; s0.z += u*k[2]; s0.w += u*k[3];
    s1.x += u*k[4]; s1.y += u*k[5]; s1.z += u*k[6]; s1.w += u*k[7];

    // ---- o[row] = S_new @ q (one red16_sum) ----
    float op = s0.x*q[0]+s0.y*q[1]+s0.z*q[2]+s0.w*q[3]
             + s1.x*q[4]+s1.y*q[5]+s1.z*q[6]+s1.w*q[7];
    const float o = red16_sum(op);
    if((t & 15) == 0)
        p.out[(size_t)i_tok*p.stride_out + (size_t)hv*V + row] = (T)o;

    *reinterpret_cast<float4*>(Srow)       = s0;
    *reinterpret_cast<float4*>(Srow + 4)   = s1;
}

static inline void gdn_dec_v4_launch(GdnDecParams p, void* stream){
    constexpr int V = 128, NVS = V / 16;
    dim3 grid((unsigned)(p.B * p.HV * NVS)), block(256);
    gdn_dec_v4<DT_F16><<<grid, block, 0, (hipStream_t)stream>>>(p);
}
