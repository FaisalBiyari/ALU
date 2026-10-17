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
// Triton launch is FUSED in v0.2; v0.1 takes the already-convolved mixed_qkv.
//
// Inputs (exact vLLM packed-decode contract):
//   mixed_qkv [B, 2*H*K + HV*V] fp16   (q|k|v packed; q/k have H heads, v has HV)
//   a, b     [B, HV] fp16              (pre-gate "x" and "beta-raw")
//   A_log, dt_bias [HV] fp16           (per-layer decay params)
//   ssm_state [slots, HV, V, K] fp32   (the recurrent state, read + written back)
//   ssm_idx   [B] int32                (state slot per token)
//   out       [B, HV, V] fp16          (core attention output)
//
// Gating (fused, matches vLLM):
//   g    = -exp(A_log[hv]) * softplus(a[b,hv] + dt_bias[hv])     (softplus thr 20)
//   beta = sigmoid(b[b,hv])
//   q,k L2-normalized (eps 1e-6); q *= scale (= K^-0.5).
//
// gfx1030 layout — one 256-thread workgroup per (token, value-head), K=V=128:
//   thread t -> V-row j = t>>1, K-half = t&1, owns 64 state columns (fp32).
//   k,q (128 each) staged in LDS once; the 64-col state slice is register-
//   resident (fp32, matching the fp32 Triton reference). The two V-row
//   reductions (S@k, S@q) combine the 2 half-threads via one LDS exchange.
//   Math is fp32 throughout; only the qkv/o io is 16-bit.
//
// Why this can beat the Triton baseline: Triton launches 48 SINGLE-WARP workgroups
// (BV=32, num_warps=1) on 240 CUs + a separate conv1d_update launch. Here 256
// threads per workgroup fill the CU and the per-token state update is one launch,
// dominated by the 64KB fp32 state read/write the delta rule does not change.

#include "fa_common.hpp"

struct GdnDecParams {
    const _Float16* mixed_qkv;    // [B, 2*H*K + HV*V]
    const _Float16* a;            // [B, HV]
    const _Float16* b;            // [B, HV]
    const _Float16* A_log;        // [HV]
    const _Float16* dt_bias;      // [HV]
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
    long            stride_mixed;  // token stride of mixed_qkv
    long            stride_a;      // token stride of a
    long            stride_b;      // token stride of b
    long            stride_out;    // token stride of out
    long            stride_slot;   // slot stride of ssm_state (elements)
};

__device__ __forceinline__ float gdn_softplus(float x, float thr){
    return (x <= thr) ? log1pf(expf(x)) : x;
}

// One 256-thread workgroup per (token i_tok, value-head hv). K=V=128, fp32 state.
template<class DT>
__global__ __launch_bounds__(256)
void gdn_dec(GdnDecParams p)
{
    typedef typename DT::T T;
    constexpr int K = 128, V = 128;             // v0.1 fixed (asserted in shim)
    const int i_hv  = blockIdx.x;
    const int hv    = i_hv % p.HV;
    const int i_tok = i_hv / p.HV;
    const int i_h   = hv / (p.HV / p.H);          // q/k head for this value head
    const int t     = threadIdx.x;
    const int j     = t >> 1;                      // V-row owned
    const int d0    = (t & 1) * (K/2);             // K-half start (64)
    const int slot  = p.ssm_idx[i_tok];
    const bool valid = (slot > p.null_block_id);
    if(!valid){
        if(t < V) p.out[(size_t)i_tok*p.stride_out + (size_t)hv*V + t] = (T)0.0f;
        return;
    }

    __shared__ float ks[K], qs[K];                 // k, q staged, L2-normed (1KB)
    const _Float16* mq = p.mixed_qkv + (size_t)i_tok * p.stride_mixed;

    // ---- stage k (H*K + i_h*K + d) and q (i_h*K + d), as fp32 ----
    if(t < K){
        qs[t] = (float)(*reinterpret_cast<const _Float16*>(mq + i_h*K + t));
        ks[t] = (float)(*reinterpret_cast<const _Float16*>(mq + p.H*K + i_h*K + t));
    }
    __syncthreads();
    // ---- L2-normalize q and k over d=0..127, in-place.
    //      ALL 256 threads reach every __syncthreads (divergent syncs are UB and
    //      corrupt shared memory); only the data ops are guarded by t<K. ----
    __shared__ float qpart[8], kpart[8];
    if(t < K){
        const int gg = t >> 4;        // 16-lane group 0..7
        const int lane = t & 15;
        const int el = gg*16 + lane;  // disjoint element owned by this thread
        const float qs_ = qs[el], ks_ = ks[el];
        const float qn = red16_sum(qs_*qs_);   // 16-lane (VALU/DPP) group sum
        const float kn = red16_sum(ks_*ks_);
        if(lane==0){ qpart[gg]=qn; kpart[gg]=kn; }
    }
    __syncthreads();
    if(t==0){
        float qsum=0.0f, ksum=0.0f;
        #pragma unroll
        for(int g=0;g<8;g++){ qsum+=qpart[g]; ksum+=kpart[g]; }
        qpart[0]=rsqrtf(qsum+1e-6f); kpart[0]=rsqrtf(ksum+1e-6f);
    }
    __syncthreads();
    if(t < K){
        const int gg = t >> 4, lane = t & 15, el = gg*16 + lane;
        qs[el] *= qpart[0];
        ks[el] *= kpart[0];
    }
    __syncthreads();
    if(t < K) qs[t] *= p.scale;                     // q scaled, k not (matches ref)

    // ---- load the 64-col fp32 state slice into registers ----
    float* Sbase = p.ssm_state
        + (size_t)slot*p.stride_slot + (size_t)hv*V*K + (size_t)j*K + d0;
    float4 s[16];
    #pragma unroll
    for(int c=0;c<16;c++) s[c] = *reinterpret_cast<const float4*>(Sbase + c*4);

    // ---- gating scalars for this value head ----
    const _Float16* ap = p.a + (size_t)i_tok*p.stride_a + hv;
    const _Float16* bp = p.b + (size_t)i_tok*p.stride_b + hv;
    float x    = (float)(*ap) + (float)(*reinterpret_cast<const _Float16*>(p.dt_bias + hv));
    float g    = -expf((float)(*reinterpret_cast<const _Float16*>(p.A_log + hv))) * gdn_softplus(x, 20.0f);
    float beta = 1.0f / (1.0f + expf(-(float)(*bp)));
    float eg   = expf(g);
    float vj   = (float)(*reinterpret_cast<const _Float16*>(mq + 2*p.H*K + hv*V + j));

    // ---- decay FIRST (the reference does S*=exp(g) before computing r) ----
    #pragma unroll
    for(int c=0;c<16;c++){
        s[c].x *= eg; s[c].y *= eg; s[c].z *= eg; s[c].w *= eg;
    }

    // ---- r = S(decayed) @ k (128-dot fp32); 2-thread combine over the K-half ----
    __shared__ float half_red[256];
    {
        float r = 0.0f;
        #pragma unroll
        for(int c=0;c<16;c++){
            int d = d0 + c*4;
            r += s[c].x*ks[d] + s[c].y*ks[d+1] + s[c].z*ks[d+2] + s[c].w*ks[d+3];
        }
        half_red[t] = r;
    }
    __syncthreads();
    const float r  = half_red[t] + half_red[t ^ 1];
    const float u  = (vj - r) * beta;

    // ---- low-rank state update (registers): S += u * k ----
    #pragma unroll
    for(int c=0;c<16;c++){
        int d = d0 + c*4;
        s[c].x += u*ks[d];
        s[c].y += u*ks[d+1];
        s[c].z += u*ks[d+2];
        s[c].w += u*ks[d+3];
    }

    // ---- o[j] = S_new @ q (128-dot fp32); 2-thread combine ----
    {
        float o = 0.0f;
        #pragma unroll
        for(int c=0;c<16;c++){
            int d = d0 + c*4;
            o += s[c].x*qs[d] + s[c].y*qs[d+1] + s[c].z*qs[d+2] + s[c].w*qs[d+3];
        }
        half_red[t] = o;
    }
    __syncthreads();
    const float o = half_red[t] + half_red[t ^ 1];
    if((t & 1) == 0) p.out[(size_t)i_tok*p.stride_out + (size_t)hv*V + j] = (T)o;  // [B,1,HV,V], one writer per V-row j

    // ---- write the state back ----
    #pragma unroll
    for(int c=0;c<16;c++) *reinterpret_cast<float4*>(Sbase + c*4) = s[c];
}

// host launcher (called from the torch shim)
static inline void gdn_dec_launch(GdnDecParams p, void* stream){
    dim3 grid(p.B * p.HV), block(256);
    gdn_dec<DT_F16><<<grid, block, 0, (hipStream_t)stream>>>(p);
}
