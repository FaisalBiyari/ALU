// alu_gdn_decode.hip — ALU gfx1030 GDN DECODE (0.9.7, TP-generic), from scratch.
// v2: COALESCED VECTOR memory (v1's 16x sector amplification + 1-block conv fixed).
//
// Replaces the TWO stock Triton kernels of vLLM 0.31.0's packed non-spec decode:
//   (1) causal_conv1d_update  (width-4 causal conv + silu, IN-PLACE, all D channels)
//   (2) fused_recurrent_gated_delta_rule_packed_decode (delta-rule, IN-PLACE state)
//
// TWO KERNELS, back-to-back on the same stream (no cross-block conv RMW race):
//   A) alu_gdn_conv_update  (grid (D/64, B), 1 thread per channel — coalesced)
//   B) alu_gdn_recurrent    (grid B*HV, 16-lane row-groups — coalesced float4)
//
// v1 -> v2 changes (MATH IDENTICAL, memory coalesced):
//   * conv: v1 launched B blocks of 256 threads (1 block at B=1! 1/60 CU
//     utilization). v2 launches (D/64, B) blocks of 64 threads — 40 blocks at
//     TP4/B=1 — one thread per channel, coalesced 16B-weight / 2B-channel loads.
//   * recurrent: v1 loaded the 32KB state via `h[tid][c]=srow0[tid*128+c]`
//     (tid<128, 128 scalar 2B loads 256B apart -> 16x sector amplification) then
//     round-tripped through LDS 4 times. v2: each of 16 lanes owns 8 CONSECUTIVE
//     state halves (one float4); a wavefront loads 4 consecutive rows = 1KB
//     contiguous (100% sector efficiency); state is REGISTER-RESIDENT (no LDS);
//     the per-row dot reduces over 16 lanes (xor 1/2/4/8).
//   * Math unchanged: fp16 I/O, fp32 accum, v1's exact op order (h*=dec decayed
//     in fp32, PV uses the fp32 decayed, state-update uses the fp16-ROUNDED
//     decayed, o uses POST-update h; normalized q/k rounded to fp16 like v1).
//     Only the dot-product addition order changed (associativity, ~1e-7, far
//     below the fp16 state quantization that dominates).
//
// Math reproduced EXACTLY (fp16 I/O, fp32 accum, same op order as stock):
//   conv (seqlen=1, S=3): out[ch]=silu(b[ch]+W[ch,0]*col0+W[ch,1]*col1
//                                        +W[ch,2]*col2+W[ch,3]*x[ch]);
//                          left-shift: col0<-col1, col1<-col2, col2<-x  (raw, pre-silu)
//   recurrence (token n, v-head hv; i_h=hv//(HV//H)):
//     q=mixed[n,i_h*K:]  k=mixed[n,H*K+i_h*K:]  v=mixed[n,2*H*K+hv*V:]  (convolved)
//     q/=||q||+eps; k/=||k||+eps; q*=scale
//     x=a[n,hv]+dt_bias[hv]; sp=(x<=20)?log1p(e^x):x; g=-e^{A_log[hv]}*sp
//     beta=sigmoid(b[n,hv]); dec=e^g
//     h*=dec; v=(v - h@k)*beta; h+=v*outer(k); o=h@q    (o uses POST-update h)
//     store o(fp16) + h(fp16 in-place ssm_state)
//
// TP-GENERIC: D (packed conv dim) and the v-offset (2*H*K) derived AT RUNTIME from
// H/K/HV/V. Qwen3.8 (global 16 key / 48 value heads, K=V=128):
//   TP1 (H,HV)=(16,48) D=10240 | TP2 (8,24) D=5120 | TP4 (4,12) D=2560 | TP8 (2,6) D=1280.
// K=V=128 (recurrence head-dims) — a compile-fixed backstop (Python gate enforces).
// WAVE-SIZE AGNOSTIC (16-lane groups < 32 < 64; shfl masks are 64-bit full).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <cstdint>

#define ALU_GDN_SP_TH 20.0f
#define ALU_GDN_L2EPS 1e-6f
// gfx1030 requires a 64-bit full-wave mask for __shfl_*_sync.
#define ALU_FULL_MASK 0xffffffffffffffffULL

__device__ __forceinline__ float gdn_silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float gdn_softplus(float x) {
    return (x <= ALU_GDN_SP_TH) ? log1pf(__expf(x)) : x;
}

// 16-lane group reduction: after this, EVERY lane in its 16-lane group holds the
// sum. xor 1/2/4/8 only flips bits 0-3 -> stays inside the 16-lane group for
// 32- or 64-lane wavefronts.
__device__ __forceinline__ float gdn_reduce16(float v) {
    v += __shfl_xor_sync(ALU_FULL_MASK, v, 1);
    v += __shfl_xor_sync(ALU_FULL_MASK, v, 2);
    v += __shfl_xor_sync(ALU_FULL_MASK, v, 4);
    v += __shfl_xor_sync(ALU_FULL_MASK, v, 8);
    return v;
}

extern "C" {

// ---------------------------------------------------------------------------
// KERNEL A: causal conv (all D channels, in-place) + conv_state left-shift.
// Grid = (D/64, B), 64 threads: one thread per (channel, token) -> the conv RMW
// happens EXACTLY once per (channel,token) (race-free), and consecutive channels
// read consecutive addresses (coalesced; production conv_state is SD-stored ->
// ss_dim==1). conv_b may be NULL (bias-less conv1d, e.g. Qwen3.8) -> 0.0.
// ---------------------------------------------------------------------------
__global__ void alu_gdn_conv_update(__half* __restrict__ mixed,          // [B,D] in-place
                                    const __half* __restrict__ conv_w,   // [D,4]
                                    const __half* __restrict__ conv_b,   // [D] or NULL
                                    __half* __restrict__ conv_state,     // [slots,D,3] in-place
                                    const int* __restrict__ state_idx,   // [B]
                                    int B, int H, int HV, int K, int V, int slots,
                                    long ss_seq, long ss_dim, long ss_tok)
{
    const int c = blockIdx.x * 64 + threadIdx.x;   // channel
    const int n = blockIdx.y;                       // token
    if (c >= 2 * H * K + HV * V) return;            // D = runtime packed conv dim
    const int idx = state_idx[n];
    if (idx <= 0) return;                           // NULL block: no state to conv
    if (idx >= slots) { __builtin_trap(); return; }
    __half* xraw = mixed + (size_t)n * (2 * H * K + HV * V);   // in-place
    const size_t base = (size_t)idx * ss_seq + (size_t)c * ss_dim;
    __half* st0 = conv_state + base;
    const float col0 = __half2float(st0[0 * ss_tok]);
    const float col1 = __half2float(st0[1 * ss_tok]);
    const float col2 = __half2float(st0[2 * ss_tok]);
    const float xv   = __half2float(xraw[c]);
    const __half* w  = conv_w + (size_t)c * 4;
    const float acc  = (conv_b ? __half2float(conv_b[c]) : 0.0f)
                     + __half2float(w[0]) * col0
                     + __half2float(w[1]) * col1
                     + __half2float(w[2]) * col2
                     + __half2float(w[3]) * xv;
    xraw[c] = __float2half(gdn_silu(acc));          // in-place convolved (== stock x)
    st0[0 * ss_tok] = __float2half(col1);           // left shift (raw, pre-silu)
    st0[1 * ss_tok] = __float2half(col2);
    st0[2 * ss_tok] = __float2half(xv);
}

// ---------------------------------------------------------------------------
// KERNEL B: delta-rule recurrence. Grid = B*HV (one block per (token, v-head)).
// v3: 512 threads = 32 row-groups x 16 lanes (v2: 256 = 16 groups). Lane l of
// group g owns row r = g + 32*j (j = 0..3) cols [8l, 8l+8) — 8 consecutive
// state halves = one float4. A wavefront (64 lanes = 4 groups) loads 4
// consecutive rows = 1KB contiguous (100% sector efficiency); state is
// REGISTER-RESIDENT (no LDS). v3 halves rows/thread (8->4) = fewer serial
// full-wavefront shuffle sync points (the latency-bound cost: each gdn_reduce16
// is 4 x 64-lane shfl on gfx1030). Per-row dot reduces over the 16 lanes
// (xor 1/2/4/8 stays inside the 16-lane group on 32- or 64-lane wavefronts).
// Reads the ALREADY-CONVOLED mixed (Kernel A ran first on the same stream).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512)
alu_gdn_recurrent(const __half* __restrict__ mixed,         // [B,D] (convolved)
                  const __half* __restrict__ a_tok,         // [B,HV]
                  const __half* __restrict__ b_tok,         // [B,HV]
                  const __half* __restrict__ A_log,         // [HV]
                  const __half* __restrict__ dt_bias,       // [HV]
                  __half* __restrict__ ssm_state,           // [slots,HV,128,128] in-place
                  const int* __restrict__ state_idx,        // [B]
                  __half* __restrict__ out,                 // [B,HV,128] in-place
                  int B, int H, int HV, int K, int V, int slots, float scale)
{
    constexpr int KK = 128, VV = 128;
    const int D   = 2 * H * KK + HV * VV;
    const int bh  = blockIdx.x;
    const int n   = bh / HV;
    const int hv  = bh % HV;
    const int idx = state_idx[n];
    const int tid = threadIdx.x;
    if (K != KK || V != VV) return;             // backstop (Python gate enforces)

    const __half* xraw   = mixed + (size_t)n * D;          // convolved, read-only
    __half* out_head     = out + ((size_t)n * HV + hv) * VV;

    if (idx <= 0) {                          // NULL block: zero output, no state
        if (tid < VV) out_head[tid] = __float2half(0.0f);
        return;
    }

    if (idx >= slots) { __builtin_trap(); return; }
    __half* srow0 = ssm_state + (((size_t)idx * HV + hv) * VV) * KK;
    const int ratio = (HV + H - 1) / H;
    const int i_h   = hv / ratio;
    const __half* qp = xraw + i_h * KK;                    // q-vector (K=128)
    const __half* kp = xraw + H * KK + i_h * KK;           // k-vector (K=128)
    const int voff   = 2 * H * KK + hv * VV;               // v-slice offset (TP-derived)

    __shared__ float s_qn, s_kn, s_dec, s_beta;
    if (tid == 0) {
        float q = 0.f, k = 0.f;
        #pragma unroll
        for (int c = 0; c < KK; ++c) {
            float qf = __half2float(qp[c]); q += qf * qf;
            float kf = __half2float(kp[c]); k += kf * kf;
        }
        s_qn = rsqrtf(q + ALU_GDN_L2EPS);
        s_kn = rsqrtf(k + ALU_GDN_L2EPS);
        const float av  = __half2float(a_tok[n * HV + hv]);
        const float bv  = __half2float(b_tok[n * HV + hv]);
        const float x   = av + __half2float(dt_bias[hv]);
        s_dec  = -__expf(__half2float(A_log[hv])) * gdn_softplus(x);
        s_beta = 1.0f / (1.0f + __expf(-bv));
    }
    __syncthreads();
    const float dec  = __expf(s_dec);
    const float beta = s_beta;
    const float qn_scale = s_qn * scale, kn_scale = s_kn;

    // 16-lane row-group: group g = tid/16 (0..31), lane l = tid%16 (0..15).
    const int g = tid >> 4;
    const int l = tid & 15;
    // 4 rows per group (128 rows / 32 groups): rows g, g+32, g+64, g+96.
    for (int r = g; r < VV; r += 32) {
        // lane l owns cols [8l, 8l+8) of row r (8 halves = 1 float4)
        const __half* sp = srow0 + (size_t)r * KK + 8 * l;
        float4 sf = *(const float4*)sp;
        __half* h8 = (__half*)&sf;
        float hv_[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) hv_[c] = __half2float(h8[c]);
        // normalized q/k for this lane's 8 cols (fp16-rounded like v1's LDS)
        float4 qf = *(const float4*)(qp + 8 * l);
        float4 kf = *(const float4*)(kp + 8 * l);
        float qn8[8], skn8[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            qn8[c]  = __half2float(__float2half(__half2float(((__half*)&qf)[c]) * qn_scale));
            skn8[c] = __half2float(__float2half(__half2float(((__half*)&kf)[c]) * kn_scale));
        }
        // pass 1: decay h (fp32); partial row dot with the fp32 decayed (v1 order)
        float hdec_[8];
        float pv = 0.f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            hdec_[c] = hv_[c] * dec;
            pv += hdec_[c] * skn8[c];
        }
        pv = gdn_reduce16(pv);                           // full row (h_decayed @ k)
        // v per row (same for all 16 lanes of the group): (v_raw - h@k)*beta
        const float v = (__half2float(xraw[voff + r]) - pv) * beta;
        // pass 2: h_new = fp16-rounded-decayed + v*k ; partial o = h_new @ q
        float po = 0.f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float hn = __half2float(__float2half(hdec_[c])) + v * skn8[c];
            po += hn * qn8[c];
        }
        po = gdn_reduce16(po);                            // full row o = h_new @ q
        if (l == 0) out_head[r] = __float2half(po);
        // store updated state (in-place), coalesced float4
        #pragma unroll
        for (int c = 0; c < 8; ++c) h8[c] = __float2half(__half2float(__float2half(hdec_[c]))
                                                          + v * skn8[c]);
        *(float4*)sp = sf;
    }
}

} // extern "C"
