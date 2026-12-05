// SPDX-License-Identifier: GPL-3.0-only
// gdn_decode_v3_fused.hip — Gated-Delta-Net (GDN) single-token DECODE for gfx1030.
//
// FULLY FUSED primitive (0.8.1): width-4 causal conv1d + gating + delta-rule
// state-update in ONE launch (mirrors AITER's fused GDN decode). Replaces the
// two-launch Triton path (causal_conv1d_update + fused_recurrent).
//
// Delta rule per (token, value-head) advances S[V,K] (fp32):
//     S *= exp(g);  u = (v - S@k)*beta;  S += u*k;  o = S@q
// Gating: g = -exp(A_log)*softplus(a+dt_bias) (thr 20); beta = sigmoid(b);
//         q,k L2-normalized (eps 1e-6); q *= scale (=K^-0.5).
// Conv (fused, matches vLLM causal_conv1d_update):
//     y[d] = silu( bias[d] + h0*w[d,0] + h1*w[d,1] + h2*w[d,2] + x[d]*w[d,3] )
//     conv_state[d] = (h1, h2, x[d])                       // shift, once per channel
//   h0,h1,h2 = conv_state[slot,d,0..2]; x[d] = RAW mixed_qkv[d].
//   conv_state layout is GENERAL (DS or SD) via explicit strides.
//
// ================= layout / cross-WG hazard =================
// The delta rule is independent per V-row, so a value head's 128 rows split
// across NVS=8 workgroups (16 rows each) => grid = B*HV*8, 256 thr (16 waves).
// The conv is over packed q|k|v [D=2*H*K + HV*V]:
//   q: [0,H*K),  k: [H*K,2*H*K)  (qk-head i_h, SHARED by VPH=HV/H value heads)
//   v: [2*H*K,D)  (exclusive to one value head)
// The q/k conv of qk-head i_h is needed by VPH*NVS workgroups, but its
// conv_state must shift EXACTLY once. We resolve it with a per-(token,qk-head)
// SOFTWARE BARRIER (VPH*NVS workgroups; 24 for Qwen3.8 @TP4):
//   Phase A : every WG convs+shifts its OWN 16 v channels (disjoint);
//             the OWNER WG (hv==i_h*VPH, vs==0) convs+shifts q+k (2*K ch) and
//             writes the q/k conv out to a small fp32 scratch (disjoint per head).
//   Barrier : all VPH*NVS WGs of (i_tok,i_h) atomic-arrive; thread0
//             fence->atomic->spin->fence. Safe: the VPH*NVS WGs are contiguous
//             blockIdx, far fewer than 240 CUs, so they are co-resident.
//   Phase B : every WG loads q/k from scratch into LDS, L2-norms, and runs the
//             single-pass delta rule (state read/written ONCE).
// The scratch ([B,H,2K] fp32) + barrier ([B*H] int32) are per-call torch
// tensors (CUDA-graph-capturable); the barrier is zeroed with a captured
// hipMemsetAsync before each launch.

#include "fa_common.hpp"
#include "../csrc/alu_native_checks.hpp"

struct GdnDecFusedParams {
    const _Float16* mixed_qkv;   // [B, D] RAW (pre-conv) q|k|v
    const _Float16* a;           // [B, HV]
    const _Float16* b;           // [B, HV]
    const _Float16* A_log;       // [HV]
    const _Float16* dt_bias;     // [HV]
    _Float16*       out;         // [B, 1, HV, V]
    float*          ssm_state;   // [slots, HV, V, K] fp32
    const int*      ssm_idx;     // [B]
    _Float16*       conv_state;  // [slots, D, 3], in-place shift (DS or SD)
    const _Float16* conv_w;      // [D, 4]
    const _Float16* conv_bias;   // [D]
    const int*      conv_idx;    // [B] conv_state slot per token
    float*          scratch_qk;  // [B, H, 2*K] fp32
    int*            barrier;     // [B*H] arrival counter (zeroed by launcher)
    int             H, HV, K, V, B;
    float           scale;
    int             null_block_id;
    int             state_slots;
    long            stride_mixed;     // token stride of raw mixed_qkv
    long            stride_a, stride_b, stride_out, stride_slot;
    long            stride_convslot;  // conv_state slot stride (elements)
    long            stride_convd;     // conv_state stride along dim
    long            stride_convcol;   // conv_state stride along state_len (3)
};

__device__ __forceinline__ float gdn_softplus(float x, float thr){
    return (x <= thr) ? log1pf(expf(x)) : x;
}
__device__ __forceinline__ float gdn_silu(float x){ return x / (1.0f + expf(-x)); }

template<class DT>
__global__ __launch_bounds__(256)
void gdn_dec_fused(GdnDecFusedParams p)
{
    typedef typename DT::T T;
    constexpr int K = 128, V = 128, NVS = V/16;
    const int w     = blockIdx.x;
    const int i_hv  = w / NVS;
    const int vs    = w % NVS;
    const int hv    = i_hv % p.HV;
    const int i_tok = i_hv / p.HV;
    const int H     = p.H, HV = p.HV;
    const int i_h   = hv / (HV / H);              // qk-head for this value head
    const int VPH   = HV / H;                     // value heads per qk-head
    const int t     = threadIdx.x;
    const int rr    = t >> 4;                     // V-row within this WG (0..15)
    const int c0    = (t & 15) * (K/16);          // col-chunk start (8 cols)
    const int row   = vs*16 + rr;                 // global V-row in [0,128)
    const int slot  = p.ssm_idx[i_tok];
    const int cslot = p.conv_idx[i_tok];
    const bool valid = (slot > p.null_block_id);
    // Uniform per workgroup; fail asynchronously before forming an invalid state address.
    if (valid && (slot >= p.state_slots || cslot <= p.null_block_id || cslot >= p.state_slots)) {
        __builtin_trap();
        return;
    }

    const int Qbase = 0, Kbase = H*K, Vbase = 2*H*K;
    const bool owner = (hv == i_h*VPH) && (vs == 0);  // sole q/k conv+shift
    const long sc = p.stride_convcol;               // conv_state col stride

    const _Float16* mq = p.mixed_qkv + (size_t)i_tok * p.stride_mixed;

    __shared__ float ks[K], qs[K];                 // q/k conv out (from scratch)
    __shared__ float vlds[16];                     // v conv out, 16 rows
    __shared__ float gate[2];                      // gate[0]=exp(g), gate[1]=beta
    __shared__ float qpart[8], kpart[8];
    __shared__ int  s_arrived;

    // ================= PHASE A: conv (+ conv_state shift, once/channel) =======
    // valid is UNIFORM across the VPH*NVS WGs of (i_tok,i_h) (shared i_tok).
    if(valid){
        // (A1) this WG's 16 v channels (disjoint conv_state)
        if(t < 16){
            const int d  = Vbase + hv*V + vs*16 + t;
            _Float16* cs = p.conv_state + (size_t)cslot*p.stride_convslot + (size_t)d*p.stride_convd;
            const _Float16* cw = p.conv_w + (size_t)d*4;
            float h0=(float)cs[0], h1=(float)cs[sc], h2=(float)cs[2*sc];
            float x  = (float)(*reinterpret_cast<const _Float16*>(mq + d));
            float acc = (float)(*reinterpret_cast<const _Float16*>(p.conv_bias + d))
                      + h0*(float)cw[0] + h1*(float)cw[1]
                      + h2*(float)cw[2] + x *(float)cw[3];
            vlds[t] = gdn_silu(acc);
            cs[0]=(_Float16)h1; cs[sc]=(_Float16)h2; cs[2*sc]=(_Float16)x;  // shift, once
        }
        // (A2) owner convs+shifts q+k (2*K channels) into scratch (disjoint/head)
        if(owner){
            float* s = p.scratch_qk + ((size_t)i_tok*p.H + i_h)*(2*K);   // [2K]
            const bool isq  = (t < K);
            const int  dloc = isq ? t : (t-K);                 // 0..127
            const int  d = (isq ? Qbase : Kbase) + i_h*K + dloc;
            _Float16* cs = p.conv_state + (size_t)cslot*p.stride_convslot + (size_t)d*p.stride_convd;
            const _Float16* cw = p.conv_w + (size_t)d*4;
            float h0=(float)cs[0], h1=(float)cs[sc], h2=(float)cs[2*sc];
            float x  = (float)(*reinterpret_cast<const _Float16*>(mq + d));
            float acc = (float)(*reinterpret_cast<const _Float16*>(p.conv_bias + d))
                      + h0*(float)cw[0] + h1*(float)cw[1]
                      + h2*(float)cw[2] + x *(float)cw[3];
            s[isq ? dloc : (K + dloc)] = gdn_silu(acc);
            cs[0]=(_Float16)h1; cs[sc]=(_Float16)h2; cs[2*sc]=(_Float16)x;  // shift, once
        }
    }
    // invalid slot: zero its out rows (one writer per V-row)
    if(!valid && (t & 15) == 0)
        p.out[(size_t)i_tok*p.stride_out + (size_t)hv*V + row] = (T)0.0f;

    // ================= BARRIER (per (i_tok,i_h); VPH*NVS arrivals) ============
    // Deadlock safety: the VPH*NVS (=24) WGs of one (i_tok,i_h) group are
    // CONTIGUOUS blockIdx. A spin barrier is safe iff at least one COMPLETE
    // group is always resident (so SOME group can always finish and free
    // slots, letting a partially-resident group's missing WGs be scheduled).
    // The GPU co-resides W >= 24 WGs (60 CUs, even 1 WG/CU = 60 >= 24), and
    // any window of W contiguous WGs contains floor(W/24) >= 1 complete
    // 24-WG group => forward progress is guaranteed at any occupancy. A
    // partially-resident group's WGs spin briefly (<= 23 of them), a minor
    // throughput cost, never a deadlock.
    //
    // Memory model: owner's scratch writes -> __syncthreads -> thread0
    // __threadfence (release) -> atomicAdd; readers volatile-acquire the
    // counter until >= expect, thread0 __threadfence (acquire), then
    // __syncthreads releases the workgroup.
    {
        __syncthreads();
        if(t == 0){
            if(valid) __threadfence();
            s_arrived = atomicAdd(p.barrier + (i_tok*p.H + i_h), 1) + 1;
            const int expect = VPH * NVS;
            while(s_arrived < expect){
                s_arrived = *reinterpret_cast<volatile int*>(p.barrier + (i_tok*p.H + i_h));
            }
            if(valid) __threadfence();
        }
        __syncthreads();
    }
    if(!valid) return;

    // ================= PHASE B: delta rule (single-pass state) =================
    // q/k conv out -> LDS (all VPH*NVS WGs of this qk-head read the same scratch)
    {
        const float* s = p.scratch_qk + ((size_t)i_tok*p.H + i_h)*(2*K);
        if(t < K){ qs[t] = s[t];      ks[t] = s[K + t]; }
    }
    // gate (per value head)
    if(t == 0){
        float x = (float)(*reinterpret_cast<const _Float16*>(p.a + (size_t)i_tok*p.stride_a + hv))
               + (float)(*reinterpret_cast<const _Float16*>(p.dt_bias + hv));
        float g = -expf((float)(*reinterpret_cast<const _Float16*>(p.A_log + hv))) * gdn_softplus(x, 20.0f);
        gate[0] = expf(g);
        gate[1] = 1.0f / (1.0f + expf(-(float)(*reinterpret_cast<const _Float16*>(p.b + (size_t)i_tok*p.stride_b + hv))));
    }
    // BARRIER: vlds (A1) + qs/ks/gate must be visible before the delta rule.
    __syncthreads();
    // state single-pass (2 x float4 = 8 cols); issued after the conv barrier.
    float* Srow = p.ssm_state
        + (size_t)slot*p.stride_slot + (size_t)hv*V*K + (size_t)row*K + c0;
    float4 s0 = *reinterpret_cast<const float4*>(Srow);
    float4 s1 = *reinterpret_cast<const float4*>(Srow + 4);

    // L2-normalize q,k (all 256 lanes execute the DPP op; t>=K contribute 0)
    {
        const bool act = (t < K);
        const float qv = act ? (qs[t]*qs[t]) : 0.0f;
        const float kv = act ? (ks[t]*ks[t]) : 0.0f;
        const float qn = red16_sum(qv);
        const float kn = red16_sum(kv);
        if(act && (t & 15) == 0){ qpart[t>>4] = qn; kpart[t>>4] = kn; }
    }
    __syncthreads();
    if(t == 0){
        float qsum=0.0f, ksum=0.0f;
        #pragma unroll
        for(int g2=0; g2<8; g2++){ qsum += qpart[g2]; ksum += kpart[g2]; }
        qpart[0] = rsqrtf(qsum + 1e-6f); kpart[0] = rsqrtf(ksum + 1e-6f);
    }
    __syncthreads();
    if(t < K){ qs[t] *= qpart[0]; ks[t] *= kpart[0]; }
    if(t < K) qs[t] *= p.scale;
    __syncthreads();

    // decay ONCE (NOT a loop — see v2 bug #5); s0=cols c0..c0+3, s1=c0+4..c0+7
    const float eg = gate[0], beta = gate[1];
    s0.x*=eg; s0.y*=eg; s0.z*=eg; s0.w*=eg;
    s1.x*=eg; s1.y*=eg; s1.z*=eg; s1.w*=eg;

    // r = S@k ; u = (v - r)*beta ; S += u*k ; o = S@q  (one red16_sum per row)
    float rpart = 0.0f;
    rpart += s0.x*ks[c0] + s0.y*ks[c0+1] + s0.z*ks[c0+2] + s0.w*ks[c0+3];
    rpart += s1.x*ks[c0+4] + s1.y*ks[c0+5] + s1.z*ks[c0+6] + s1.w*ks[c0+7];
    const float r  = red16_sum(rpart);
    const float u  = (vlds[rr] - r) * beta;
    s0.x += u*ks[c0];  s0.y += u*ks[c0+1]; s0.z += u*ks[c0+2]; s0.w += u*ks[c0+3];
    s1.x += u*ks[c0+4];s1.y += u*ks[c0+5]; s1.z += u*ks[c0+6]; s1.w += u*ks[c0+7];
    float opart = 0.0f;
    opart += s0.x*qs[c0] + s0.y*qs[c0+1] + s0.z*qs[c0+2] + s0.w*qs[c0+3];
    opart += s1.x*qs[c0+4] + s1.y*qs[c0+5] + s1.z*qs[c0+6] + s1.w*qs[c0+7];
    const float o = red16_sum(opart);
    if((t & 15) == 0)
        p.out[(size_t)i_tok*p.stride_out + (size_t)hv*V + row] = (T)o;

    *reinterpret_cast<float4*>(Srow)       = s0;
    *reinterpret_cast<float4*>(Srow + 4)   = s1;
}

// host launcher. Zero the barrier counter (graph-capturable) then launch.
static inline void gdn_dec_fused_launch(GdnDecFusedParams p, void* stream){
    constexpr int V = 128, NVS = V/16;
    if(p.barrier)
        alu_native::hip_check(hipMemsetAsync(p.barrier, 0, (size_t)p.B*p.H*sizeof(int), (hipStream_t)stream), "GDN fused barrier memset");
    dim3 grid((unsigned)(p.B * p.HV * NVS)), block(256);
    gdn_dec_fused<DT_F16><<<grid, block, 0, (hipStream_t)stream>>>(p);
}
