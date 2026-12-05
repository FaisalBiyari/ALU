// SPDX-License-Identifier: GPL-3.0-only
#ifndef GDN_DECODE_HIP
#define GDN_DECODE_HIP

// gdn_decode.hip — Gated-Delta-Net (GDN) single-token decode for gfx1030 (RDNA2).
//
// A NEW algorithm family for ALU Attention: a linear-attention / RNN state-update
// primitive (NOT softmax attention). Per (token, value-head) it advances a
// fixed-size recurrent state S[V,K] (fp32) by the gated delta rule:
//
//     S  *= exp(g)                    // exponential decay (g < 0)
//     u   = v - S @ k                 // delta: drop the component already in S
//     u  *= beta                      // learning-rate gate
//     S  += u * k                     // low-rank state update
//     o   = S @ q                     // output (written in the input 16-bit type)
//
// A drop-in replacement for vLLM's fused_recurrent_gated_delta_rule_packed_decode
// (same inputs/outputs). The width-4 causal conv1d that vLLM runs as a separate
// Triton launch is NOT fused in 0.8.0 (the kernel takes the already-convolved
// mixed_qkv); conv fusion is the 0.8.1 increment.
//
// Inputs (exact vLLM packed-decode contract):
//   mixed_qkv [B, 2*H*K + HV*V] fp16   (q|k|v packed; q/k have H heads, v has HV)
//   a, b     [B, HV] fp16              (pre-gate "x" and "beta-raw")
//   A_log, dt_bias [HV] fp16/fp32      (per-layer decay params)
//   ssm_state [slots, HV, V, K] fp32   (the recurrent state, read + written back)
//   ssm_idx   [B] int32                (state slot per token)
//   out       [B, HV, V] fp16          (core attention output)
//
// Gating (fused, matches vLLM):
//   g    = -exp(A_log[hv]) * softplus(a[b,hv] + dt_bias[hv])     (softplus thr 20)
//   beta = sigmoid(b[b,hv])
//   q,k L2-normalized (eps 1e-6); q *= scale (= K^-0.5).
//
// gfx1030 layout — 0.8.0-v2 (V-split single pass):
//   The delta rule is fully independent per V-row, so the 128 rows of one
//   value-head state are split across NVS=8 workgroups (16 rows each). This is
//   the fix for the v0.1 bottleneck: v0.1 launched one workgroup per
//   (token, value-head) = 12 workgroups on 60 CUs (2 WGs/CU => 2% occupancy) with a long
//   serial dependency chain. v2 launches 8x more, fatter workgroups (256
//   threads = 16 V-row groups x 16 col-threads) and keeps the state SINGLE-PASS
//   through HBM: each S row is loaded once into registers, decayed, used for
//   r = S@k, updated in registers (S += u*k), used for o = S@q, then stored
//   once. 128KB read + 128KB write per value-head (irreducible for the delta
//   rule) => 1.5MB per token-layer; at the W6800X's ~340GB/s effective that is
//   the ~4.4us floor, which is where the Triton reference already sits (it is
//   bandwidth-bound; the win here is matching it with better occupancy and, in
//   the conv-fusion increment, removing the separate 2.4us conv1d launch).
//
//   thread t -> V-row r = t>>4 (16 rows per workgroup), col-chunk c0 = (t&15)*8
//   (8 cols = 2 x float4 per thread). The 16 lanes of a DPP group are exactly
//   the 16 col-chunks of ONE V-row, so the per-row dot products (S@k, S@q) are
//   one red16_sum (VALU/DPP) each — no __shfl, no cross-row traffic. k/q are
//   staged in LDS per workgroup and L2-normalized with the same red16 scheme.
//   Math is fp32 throughout (matches the fp32 reference); only the qkv/o io is
//   16-bit.

#include "fa_common.hpp"

struct GdnDecParams {
    const _Float16* mixed_qkv;    // [B, 2*H*K + HV*V]
    const _Float16* a;            // [B, HV]
    const _Float16* b;            // [B, HV]
    const void*     A_log;        // [HV], FP16 or FP32
    const void*     dt_bias;      // [HV], FP16 or FP32
    bool            A_log_fp32;
    bool            dt_bias_fp32;
    _Float16*       out;          // [B, 1, HV, V]
    float*          ssm_state;    // [slots, HV, V, K] fp32
    const int*      ssm_idx;      // [B]
    int             H;
    int             HV;
    int             K;
    int             V;
    int             B;
    float           scale;
    int             null_block_id;
    int             state_slots;
    long            stride_mixed;  // token stride of mixed_qkv
    long            stride_a;      // token stride of a
    long            stride_b;      // token stride of b
    long            stride_out;    // token stride of out
    long            stride_slot;   // slot stride of ssm_state (elements)
};

__device__ __forceinline__ float gdn_decay_value(const void* values, int i, bool fp32) {
    return fp32 ? static_cast<const float*>(values)[i]
                : static_cast<float>(static_cast<const _Float16*>(values)[i]);
}

__device__ __forceinline__ float gdn_softplus(float x, float thr){
    return (x <= thr) ? log1pf(expf(x)) : x;
}

// One 256-thread workgroup per (token i_tok, value-head hv, v-split vs).
// 16 V-rows per workgroup; thread t owns row r = t>>4, cols c0..c0+7 (c0=(t&15)*8).
template<class DT>
__global__ __launch_bounds__(256)
void gdn_dec(GdnDecParams p)
{
    typedef typename DT::T T;
    constexpr int K = 128, V = 128;             // v0.1 fixed (asserted in shim)
    constexpr int NVS = V / 16;                  // 8 v-splits of 16 rows
    const int w     = blockIdx.x;
    const int i_hv  = w / NVS;
    const int vs    = w % NVS;
    const int hv    = i_hv % p.HV;
    const int i_tok = i_hv / p.HV;
    const int i_h   = hv / (p.HV / p.H);          // q/k head for this value head
    const int t     = threadIdx.x;
    const int rr    = t >> 4;                      // V-row within this workgroup (0..15)
    const int c0    = (t & 15) * (K / 16);         // col-chunk start (8 cols)
    const int row   = vs * 16 + rr;                // global V-row in [0,128)
    const int slot  = p.ssm_idx[i_tok];            // every thread reads (L2-cached)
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

    // ---- pointers ----
    const _Float16* mq = p.mixed_qkv + (size_t)i_tok * p.stride_mixed;
    float* Srow = p.ssm_state
        + (size_t)slot*p.stride_slot + (size_t)hv*V*K + (size_t)row*K + c0;

    // ---- stage k, q, v, gating into LDS (all 256 threads reach every sync) ----
    __shared__ float ks[K], qs[K];                 // staged, L2-normed (1KB)
    __shared__ float vlds[16];                     // v for the 16 rows of this group
    __shared__ float gate[2];                      // gate[0]=exp(g), gate[1]=beta
    __shared__ float qpart[8], kpart[8];
    if(t < K){
        qs[t] = (float)(*reinterpret_cast<const _Float16*>(mq + i_h*K + t));
        ks[t] = (float)(*reinterpret_cast<const _Float16*>(mq + p.H*K + i_h*K + t));
    }
    if(t < 16)
        vlds[t] = (float)(*reinterpret_cast<const _Float16*>(mq + 2*p.H*K + hv*V + vs*16 + t));
    if(t == 0){
        float x    = (float)(*reinterpret_cast<const _Float16*>(p.a + (size_t)i_tok*p.stride_a + hv))
                   + gdn_decay_value(p.dt_bias, hv, p.dt_bias_fp32);
        float g    = -expf(gdn_decay_value(p.A_log, hv, p.A_log_fp32))
                   * gdn_softplus(x, 20.0f);
        gate[0] = expf(g);
        gate[1] = 1.0f / (1.0f + expf(-(float)(*reinterpret_cast<const _Float16*>(p.b + (size_t)i_tok*p.stride_b + hv))));
    }
    __syncthreads();

    // ---- ISSUE the state load EARLY (2 x float4 per thread = 32B, in flight
    //      while the L2-norm below runs; first use is after the final sync) ----
    float4 s0 = *reinterpret_cast<const float4*>(Srow);
    float4 s1 = *reinterpret_cast<const float4*>(Srow + 4);

    // ---- L2-normalize q and k over d=0..127 (ALL 256 lanes execute the DPP op;
    //      threads t>=K contribute 0 and their group's result is discarded) ----
    {
        const bool act = (t < K);
        const float qv = act ? (qs[t]*qs[t]) : 0.0f;
        const float kv = act ? (ks[t]*ks[t]) : 0.0f;
        const float qn = red16_sum(qv);
        const float kn = red16_sum(kv);
        if(act && (t & 15) == 0){ qpart[t >> 4] = qn; kpart[t >> 4] = kn; }
    }
    __syncthreads();
    if(t == 0){
        float qsum = 0.0f, ksum = 0.0f;
        #pragma unroll
        for(int g = 0; g < 8; g++){ qsum += qpart[g]; ksum += kpart[g]; }
        qpart[0] = rsqrtf(qsum + 1e-6f);
        kpart[0] = rsqrtf(ksum + 1e-6f);
    }
    __syncthreads();
    if(t < K){
        qs[t] *= qpart[0];
        ks[t] *= kpart[0];
    }
    if(t < K) qs[t] *= p.scale;                     // q scaled, k not (matches ref)
    __syncthreads();

    // ---- decay FIRST (the reference decays S before computing r).
    //      Each state element is multiplied by eg EXACTLY ONCE (8 elements =
    //      2 x float4). Do NOT loop this: a c<4 loop repeats the multiply 4x
    //      and decays the state by eg^4 instead of eg (v2 bug, found by A/B). ----
    const float eg = gate[0], beta = gate[1];
    s0.x *= eg; s0.y *= eg; s0.z *= eg; s0.w *= eg;
    s1.x *= eg; s1.y *= eg; s1.z *= eg; s1.w *= eg;

    // ---- r = S(decayed) @ k (128-dot fp32); the 16 lanes of this DPP group are
    //      the 16 col-chunks of THIS row, so one red16_sum gives the row dot.
    //      s0 = cols c0..c0+3, s1 = cols c0+4..c0+7 (8 CONSECUTIVE cols). ----
    float rpart = 0.0f;
    rpart += s0.x*ks[c0]   + s0.y*ks[c0+1] + s0.z*ks[c0+2] + s0.w*ks[c0+3];
    rpart += s1.x*ks[c0+4] + s1.y*ks[c0+5] + s1.z*ks[c0+6] + s1.w*ks[c0+7];
    const float r  = red16_sum(rpart);
    const float u  = (vlds[rr] - r) * beta;

    // ---- low-rank state update (registers): S += u * k ----
    s0.x += u*ks[c0];   s0.y += u*ks[c0+1]; s0.z += u*ks[c0+2]; s0.w += u*ks[c0+3];
    s1.x += u*ks[c0+4]; s1.y += u*ks[c0+5]; s1.z += u*ks[c0+6]; s1.w += u*ks[c0+7];

    // ---- o[row] = S_new @ q (128-dot fp32); one red16_sum per row ----
    float opart = 0.0f;
    opart += s0.x*qs[c0]   + s0.y*qs[c0+1] + s0.z*qs[c0+2] + s0.w*qs[c0+3];
    opart += s1.x*qs[c0+4] + s1.y*qs[c0+5] + s1.z*qs[c0+6] + s1.w*qs[c0+7];
    const float o = red16_sum(opart);
    if((t & 15) == 0)
        p.out[(size_t)i_tok*p.stride_out + (size_t)hv*V + row] = (T)o;  // one writer per row

    // ---- write the state back ----
    *reinterpret_cast<float4*>(Srow)       = s0;
    *reinterpret_cast<float4*>(Srow + 4)   = s1;
}

// host launcher (called from the torch shim). NVS=8 v-splits of 16 rows.
static inline void gdn_dec_launch(GdnDecParams p, void* stream){
    constexpr int V = 128, NVS = V / 16;
    dim3 grid((unsigned)(p.B * p.HV * NVS)), block(256);
    gdn_dec<DT_F16><<<grid, block, 0, (hipStream_t)stream>>>(p);
}

#endif // GDN_DECODE_HIP
