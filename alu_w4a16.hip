// SPDX-License-Identifier: GPL-3.0-only
// ============================================================================
// alu_w4a16.hip — ALU v0.10.0: from-scratch W4A16 GPTQ GEMM kernels, gfx1030.
//
// Target: RDNA2 (gfx1030, wave32); tuned for the W6900X pair (40 CUs per GPU).
// Quantization: GPTQ v1, bits=4, group_size=32, symmetric, no act-order.
//
// Wire format (K-packed, exllama-shuffled — the vLLM GPTQ checkpoint layout):
//   a     [M, K]   fp16   activations
//   bqw   [K/8, N] u32    8 consecutive K-nibbles per column, in-word shuffled
//                         (slot p holds K-offset {0,2,4,6,1,3,5,7} for p=0..7;
//                         even slots = x1 group, odd slots = x16 group)
//   bqs   [G, N/8] u32    zero-points: one 4-bit code per (group, column),
//                         column 8q+j at bit 4j; GPTQv1 stores (z-1)
//   bsc   [G, N]   f16    one scale per (group, column)
//   c     [M, N]   f16    output; zero-init by the op, atomically accumulated
//
// DEQUANT — scale-deferred exact-integer (exllama scheme, re-implemented):
//   1024-offset bit trick with 0x6400 (= +1024.0; mantissa LSBs are unit
//   resolution, so a 4-bit code OR'ed in gives 1024+q exactly; a code in
//   mantissa bits 4-7 gives 1024+16q, consumed with the 1/16 constant):
//       x1  pair: (1024+q)   + (-(1024+z))      = q-z   (exact fp16 integer)
//       x16 pair: (1024+16q) * (1/16) + (-(64+z)) = q-z (one exact FMA round)
//   q-z in [-15,15] is exact, so dequant carries NO error. The group scale is
//   applied once per 32-K group in fp32: acc = fma(group_partial, scale, acc).
//   One zero code per (column, group): with gs=32 == 4 u32 per group, all 32
//   K-positions of a group share the column's single zero.
//   This is the scheme with no structural error: the fp16-scaled-constants
//   variant carried ~5% per-weight error (double rounding of pre-scaled
//   constants); the plain fp32-FMA variant paid a per-weight scale multiply.
//
// COMPUTE: fp32 accumulation across all K via v_dot2_f32_f16 (fdot2) — RDNA2's
// native fp16 dot (2 products -> one fp32 FMA lane). gfx1030 has no WMMA/MFMA.
//
// EPILOGUE: gfx1030 has no native packed-f16 atomic -> emulated 64-bit
// compare-and-swap loop (two fp16 lanes per CAS). Split==1 configs store
// directly (no atomic at all).
//
// GRAPH CAPTURE: during capture the output buffer is a persistent hipMalloc
// (immortal; the gfx1030 caching allocator can recycle full-graph data_ptrs
// mid-capture) and is zero-filled inside the op (legally captured as memset).
// Eager calls use ordinary torch allocations. Capture state is a process-wide
// atomic set from Python (hipStreamIsCapturing false-positives on gfx1030).
// ============================================================================
#include "csrc/alu_env.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <unordered_map>
#include <tuple>

union W4u16 { uint32_t u; half2 h; };

// ---------------------------------------------------------------------------
// zero prep: one 4-bit zero code (already +1'd for GPTQv1) -> the two bias
// half2 constants, BROADCAST to both lanes (a missing __half2half2 leaves
// the high lane 0.0 and silently adds +1024 to every K1/K5 lane — caught by
// test_dq):
//   z1z16[0] = (-1024-z, -1024-z) via exact bit-OR (0xE400 = -1024.0; OR-ing
//       z into the unit-resolution mantissa subtracts exactly z);
//   z1z16[1] = (-(64+z), -(64+z)) via exact integer subtraction (no bit-OR:
//       at 64 the mantissa resolution is 1/16, not 1).
// ---------------------------------------------------------------------------
__forceinline__ __device__ void w4_prep_zero(
    uint32_t z, half2 (&z1z16)[2], const half2 &y16)
{
    z &= 0x1Fu;  // z is in [0,16] with validated offset 0 or 1; needs 5 bits;
                 // the old 0xF mask folded z_true=16 (stored 15) to 0.
    W4u16 z1;
    z1.u = 0xE400u | z;                         // low lane: half(-1024 - z) EXACT
    z1z16[0] = __half2half2(__low2half(z1.h));  // BROADCAST both lanes
    half z16 = __hsub(__int2half_rn(-64), __int2half_rn((int)z));
    z1z16[1] = __half2half2(z16);
    (void)y16;
}

// ---------------------------------------------------------------------------
// dequant: one shuffled u32 = 8 K-weights of ONE column (one group quarter)
// -> dq[4] half2 in exact K-order:
//   dq[0] = (K0-z, K1-z)  dq[1] = (K2-z, K3-z)
//   dq[2] = (K4-z, K5-z)  dq[3] = (K6-z, K7-z)
//   (all EXACT: q-z in [-15,15])
// ---------------------------------------------------------------------------
__forceinline__ __device__ void w4_dq8(
    const uint32_t qa, const half2 (&z1z16)[2], const half2 &y16,
    half2 (&dq)[4])
{
    const uint32_t C1024 = 0x64006400u; // +1024.0 both lanes
    uint32_t v = qa;
    W4u16 q;
    q.u = (v & 0x000F000Fu) | C1024;    // (1024+q0, 1024+q1)      [K0, K1]
    dq[0] = __hadd2(q.h, z1z16[0]);     // EXACT
    q.u = (v & 0x00F000F0u) | C1024;    // (1024+16q2, 1024+16q3)  [K2, K3]
    dq[1] = __hfma2(q.h, y16, z1z16[1]);
    v >>= 8;
    q.u = (v & 0x000F000Fu) | C1024;    // (1024+q4, 1024+q5)      [K4, K5]
    dq[2] = __hadd2(q.h, z1z16[0]);     // EXACT
    q.u = (v & 0x00F000F0u) | C1024;    // (1024+16q6, 1024+16q7)  [K6, K7]
    dq[3] = __hfma2(q.h, y16, z1z16[1]);
}

// 8 K-positions: dq[4] (half2) x a[8] (half) -> fp32 (4 x fdot2, exact)
__forceinline__ __device__ float w4_dot8_f32(const half2 (&dq)[4], const half* a) {
    const half2* a2 = (const half2*)a;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        acc = __builtin_amdgcn_fdot2(dq[i], a2[i], acc, false);
    return acc;
}

// Same dot with PACKED fp16 accumulation (v_pk_fma_f16 on gfx1030): identical
// 4 FLOP/instruction issue rate to fdot2, but each step rounds to fp16 (the
// accuracy class of the production exllama path — ~1e-3 rel-L2, acceptable
// for LLM inference; see vault App G.7). A/B variant only.
__forceinline__ __device__ float w4_dot8_f16acc(const half2 (&dq)[4], const half* a) {
    const half2* a2 = (const half2*)a;
    half2 r = __half2half2(__float2half_rn(0.f));
#pragma unroll
    for (int i = 0; i < 4; ++i)
        r = __hfma2(dq[i], a2[i], r);
    return __half2float(__low2half(r)) + __half2float(__high2half(r));
}

// 64-bit compare-and-swap emulated packed-f16 add (gfx1030 has no native
// packed-f16 atomic). BUG-6-SAFE LOOP (2026-11-10 incident): the next
// expected value is the one RETURNED by atomicCAS — never a separate
// non-atomic global read inside the loop (L1 non-snooping deadlocked that
// pattern on gfx1030).
__forceinline__ __device__ void w4_atomic_add_pk2_f16(half2* p, half2 delta) {
    uint32_t* pu = (uint32_t*)p;
    uint32_t cur = *pu;
    for (;;) {
        W4u16 lo, n;
        lo.u = cur;
        const float s0 = __half2float(__low2half(lo.h))  + __half2float(__low2half(delta));
        const float s1 = __half2float(__high2half(lo.h)) + __half2float(__high2half(delta));
        n.u = 0;
        __low2half(n.h)  = __float2half_rn(s0);
        __high2half(n.h) = __float2half_rn(s1);
        const uint32_t prev = atomicCAS(pu, cur, n.u);
        if (prev == cur) break;
        cur = prev;   // atomically-read value; no L1 reload
    }
}

// ===========================================================================
// DECODE kernel — M <= 32 (template M_COUNT), split-K over gridDim.z
//   Grid:  (N / (THREADS*NPT),  ceil(M / M_COUNT),  K / K_SPLIT)
//   Block: THREADS; thread t owns columns [bx*(THREADS*NPT) + t*NPT .. +NPT-1]
//   Block covers K_SPLIT K (multiple of 32 == group; group == 32-K step).
//   A staged in LDS (M_COUNT x (K_SPLIT+8)); B streamed global -> regs.
//   Launcher requires N % (THREADS*NPT) == 0 (all target shapes satisfy it).
//
//   MCH: rows processed per register-accumulator chunk. Accumulators MUST be
//   per-row (a shared acc[] made row m accumulate rows 0..m — correctness
//   bug caught by the M>=2 harness checks). MCH=M_COUNT for M_COUNT<=4 (no
//   extra weight traffic), else 4 (weights re-read from L2 per chunk).
//
//   Split-K epilogue: fp32 DIRECT STORE into this block's slab of c32
//   ([split, M, N]); a separate reduce kernel sums slabs in fp32 and converts
//   to fp16. NEVER accumulate split partials in fp16 (the old fp16 CAS path
//   cost ~sqrt(split)*eps_fp16 ~ 1e-3 rel-L2 — measured on gfx1030).
// ===========================================================================
template <int M_COUNT, int NPT, int THREADS, int K_SPLIT, int MCH>
__global__ void __launch_bounds__(THREADS)
alu_w4a16_decode_kernel(
    const half* __restrict__ a,
    const uint32_t* __restrict__ bqw,
    const uint32_t* __restrict__ bqs,
    const half* __restrict__ bsc,
    half* __restrict__ c,
    float* __restrict__ c32,
    int M, int N, int K, int G, int zero_offset)
{
    constexpr int N_TILE  = THREADS * NPT;
    constexpr int N_STEPS = K_SPLIT / 32;
    constexpr int MCN     = MCH < M_COUNT ? MCH : M_COUNT;

    const int n0 = blockIdx.x * N_TILE + threadIdx.x * NPT;
    const int k0 = blockIdx.z * K_SPLIT;
    const int row0 = blockIdx.y * M_COUNT;
    const bool split = (gridDim.z > 1);

    // ---- stage A tile into LDS (stride load; row pitch = K_SPLIT+8 to
    // match the dot's read pitch — staging and reads MUST use the same
    // pitch, an early draft mismatched them and shifted row m by 8 halves)
    __shared__ half s_a[M_COUNT * (K_SPLIT + 8)];
    {
        for (int idx = threadIdx.x; idx < M_COUNT * K_SPLIT; idx += THREADS) {
            const int m  = idx / K_SPLIT;
            const int kk = idx % K_SPLIT;
            const int row = row0 + m;
            s_a[m * (K_SPLIT + 8) + kk] =
                (row < M) ? a[(long)row * K + k0 + kk] : __float2half(0.f);
        }
    }
    __syncthreads();

    const half2 y16 = __float2half2_rn(0.0625f);   // (1/16, 1/16)
    const int zbits = (n0 & 7) << 2;               // zero-nibble offset in u32
    float* cslab = c32 + (long)blockIdx.z * M * N; // this block's slab

    for (int mc = 0; mc < M_COUNT; mc += MCN) {
        const int m_end = min(mc + MCN, M_COUNT);
        float acc[MCN][NPT];
#pragma unroll
        for (int m = 0; m < MCN; ++m)
#pragma unroll
            for (int j = 0; j < NPT; ++j) acc[m][j] = 0.f;

#pragma unroll 1
        for (int s = 0; s < N_STEPS; ++s) {
            const int qk = (k0 + s * 32) >> 3;     // u32 row index
            const int g  = (k0 + s * 32) >> 5;     // group (size 32)

            // 1) weights: NPT columns x 4 q-rows; each row = 4 u32 (b128)
            uint32_t wq[NPT][4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint4 v = *(const uint4*)(bqw + (long)(qk + r) * N + n0);
                wq[0][r] = v.x; wq[1][r] = v.y; wq[2][r] = v.z; wq[3][r] = v.w;
            }

            // 2) zeros: one u32 covers 8 columns; 4 codes per thread
            const uint32_t zrow = bqs[(long)g * (N >> 3) + (n0 >> 3)];
            half2 z1z16[NPT][2];
#pragma unroll
            for (int j = 0; j < NPT; ++j)
                w4_prep_zero(((zrow >> (zbits + 4 * j)) & 0xFu) + (uint32_t)zero_offset,
                             z1z16[j], y16);

            // 3) scales (one per (group, column))
            float sc[NPT];
#pragma unroll
            for (int j = 0; j < NPT; ++j)
                sc[j] = __half2float(bsc[(long)g * N + n0 + j]);

            // 4) dequant + dot across the chunk's rows (A is LDS-broadcast).
            //    STRUCTURE (2026-11-21 tuning): j OUTER, m INNER. The dequant
            //    (w4_dq8, ~13 ALU ops/word) does not depend on m — in the old
            //    m-outer layout it re-ran once per row = ~40% of the kernel's
            //    total issue (vs the fdot2 count). With j outer, dqp[] is a
            //    16-VGPR temp per j (wq[j] dies right after), so no register
            //    no register penalty, and consecutive j iterations give the
            //    scheduler more independent fdot chains to interleave. The
            //    j loop must NOT be unrolled (all four dqp arrays live at
            //    once => 64 VGPR => MCH-chunked configs spill).
            for (int j = 0; j < NPT; ++j) {
                half2 dqp[4][4];
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    w4_dq8(wq[j][r], z1z16[j], y16, dqp[r]);
#pragma unroll
                for (int m = 0; m < MCN; ++m) {
                    // s_a is staged at ABSOLUTE row indices (0..M_COUNT-1);
                    // m here is the local chunk offset (acc is per-chunk).
                    const half* ap = &s_a[(mc + m) * (K_SPLIT + 8) + s * 32];
                    float gp = w4_dot8_f32(dqp[0], ap + 0)
                             + w4_dot8_f32(dqp[1], ap + 8)
                             + w4_dot8_f32(dqp[2], ap + 16)
                             + w4_dot8_f32(dqp[3], ap + 24);
                    // scale FMA once per group (group == 32-K step)
                    acc[m][j] = fmaf(gp, sc[j], acc[m][j]);
                }
            }
        }

        // ---- epilogue: direct fp16 store, or fp32 slab store (split-K)
#pragma unroll
        for (int m = mc; m < m_end; ++m) {
            const int row = row0 + m;
            if (row >= M) break;
            if (split) {
#pragma unroll
                for (int j = 0; j < NPT; ++j)
                    cslab[(long)row * N + n0 + j] = acc[m - mc][j];
            } else {
#pragma unroll
                for (int j = 0; j < NPT; ++j)
                    c[(long)row * N + n0 + j] = __float2half_rn(acc[m - mc][j]);
            }
        }
    }
}

// Split-K reduce: c32 [split, M, N] fp32 slabs -> c [M, N] fp16, fp32 sum.
__global__ void alu_w4a16_reduce_split_kernel(const float* __restrict__ c32,
                                              half* __restrict__ c,
                                              long mn, int split) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mn) return;
    const float* p = c32 + i;
    float s = 0.f;
    for (int t = 0; t < split; ++t)
        s += p[(long)t * mn];
    c[i] = __float2half_rn(s);
}

// ===========================================================================
// PREFILL kernel — M >= 33. Tiled: M_TILE rows x N_TILE cols per block.
// K processed in fixed K_CHUNK=512 chunks (16 group steps) — A chunk staged
// in LDS (M_TILE x (K_CHUNK+8) halves, fits the 64 KB LDS budget for any K),
// B streamed global -> regs, fp32 accum, per-group scale FMA.
// Split-K (SPLIT=true) only for small grids; epilogue direct store (SPLIT
// false) or CAS-atomic (SPLIT true). k_per_split = K / split (% 32 == 0).
// ===========================================================================
template <int M_TILE, int NPT, int THREADS, int K_CHUNK, bool SPLIT>
__global__ void __launch_bounds__(THREADS)
alu_w4a16_prefill_kernel(
    const half* __restrict__ a,
    const uint32_t* __restrict__ bqw,
    const uint32_t* __restrict__ bqs,
    const half* __restrict__ bsc,
    half* __restrict__ c,
    float* __restrict__ c32,
    int M, int N, int K, int G, int k_per_split, int zero_offset)
{
    constexpr int N_TILE = THREADS * NPT;
    constexpr int N_STEPS = K_CHUNK / 32;
    const int k0 = SPLIT ? blockIdx.z * k_per_split : 0;
    const int kend = min(k0 + (SPLIT ? k_per_split : K), K);
    // L2-friendly launch order: x = M-tile (FASTEST), y = N-slice.
    // Consecutive blocks then share one B N-slice (B traffic per N-slice
    // ~2.6 MB, plus adjacent A rows — working set ~13 MB < 32 MB L2).
    // The old order (N-slice fastest) made every consecutive block stream
    // a DIFFERENT 2.6 MB B slice: ~5.7 GB of L2 traffic, zero reuse, and
    // the kernel plateaued at ~18.4 TF (55% of peak). Measured 2026-11-21.
    const int n0 = blockIdx.y * N_TILE + threadIdx.x * NPT;
    const int row0 = blockIdx.x * M_TILE;

    __shared__ half s_a[M_TILE * (K_CHUNK + 8)];       // static: 16.6 KB max
    const int AS = K_CHUNK + 8;

    float acc[M_TILE][NPT];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m)
#pragma unroll
        for (int j = 0; j < NPT; ++j) acc[m][j] = 0.f;

    const half2 y16 = __float2half2_rn(0.0625f);
    const int zbits = (n0 & 7) << 2;

#pragma unroll 1
    for (int kc = k0; kc < kend; kc += K_CHUNK) {
        // ---- stage A chunk (tail-guarded; zero pad rows/cols; pitch = AS)
        for (int idx = threadIdx.x; idx < M_TILE * K_CHUNK; idx += THREADS) {
            const int m  = idx / K_CHUNK;
            const int kk = idx % K_CHUNK;
            const int row = row0 + m;
            const int k   = kc + kk;
            s_a[m * AS + kk] = (row < M && k < kend)
                    ? a[(long)row * K + k] : __float2half(0.f);
        }
        __syncthreads();

#pragma unroll 1
        for (int s = 0; s < N_STEPS; ++s) {
            // Partial tail chunk (k_per_split % 512 != 0): A is zero-padded
            // past kend, so the remaining steps contribute 0 — and the
            // weight/zero/scale loads MUST not run either (in the last split
            // they would read up to 511 K-positions past kend, i.e. OOB on
            // bqw/bqs/bsc).
            if (kc + s * 32 >= kend) break;
            const int qk = (kc + s * 32) >> 3;
            const int g  = (kc + s * 32) >> 5;

            uint32_t wq[NPT][4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint4 v = *(const uint4*)(bqw + (long)(qk + r) * N + n0);
                wq[0][r] = v.x; wq[1][r] = v.y; wq[2][r] = v.z; wq[3][r] = v.w;
            }
            const uint32_t zrow = bqs[(long)g * (N >> 3) + (n0 >> 3)];
            half2 z1z16[NPT][2];
#pragma unroll
            for (int j = 0; j < NPT; ++j)
                w4_prep_zero(((zrow >> (zbits + 4 * j)) & 0xFu) + (uint32_t)zero_offset,
                             z1z16[j], y16);
            float sc[NPT];
#pragma unroll
            for (int j = 0; j < NPT; ++j)
                sc[j] = __half2float(bsc[(long)g * N + n0 + j]);

            // Dequant + dot across the chunk's rows (A is LDS-broadcast).
            // j OUTER, m INNER (2026-11-21): w4_dq8 does not depend on m —
            // m-outer re-ran it M_TILE times per word (~40% of total issue
            // vs the fdot2 count). j-outer: dqp[] is a 16-VGPR temp per j
            // (wq[j] dies right after). The j loop must NOT be unrolled:
            // unrolled, all four dqp arrays (64 VGPR) stay live at once and
            // M_TILE=16 spills to scratch (measured: 17.7 -> 6.6 TF).
            // m-outer/j-inner v2 (dqp_all in regs, A read once per (m,s):
            // 4x less LDS traffic) measured EQUAL within noise (19.23 vs
            // 19.63 TF @M=1024) — LDS traffic is NOT the bottleneck; the
            // plateau is the in-order issue/latency of this 1D-B-stream
            // structure. v1 kept as default (vault App F.7).
            for (int j = 0; j < NPT; ++j) {
                half2 dqp[4][4];
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    w4_dq8(wq[j][r], z1z16[j], y16, dqp[r]);
                // FULL unroll (2026-11-21, measured): M_TILE=8 full-unroll
                // = 19.7 TF; unroll-4 = 10.8 TF (the iteration boundary
                // caps in-flight LDS loads at 16 vs 32). M_TILE=16
                // full-unroll spills (6.0 TF) -> pick_prefill defaults
                // m_tile=8; mt16 kept for the sweep, not the default.
#pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    const half* ap = &s_a[m * AS + s * 32];
                    float gp = w4_dot8_f32(dqp[0], ap + 0)
                             + w4_dot8_f32(dqp[1], ap + 8)
                             + w4_dot8_f32(dqp[2], ap + 16)
                             + w4_dot8_f32(dqp[3], ap + 24);
                    // scale FMA once per group (group == 32-K step)
                    acc[m][j] = fmaf(gp, sc[j], acc[m][j]);
                }
            }
        }
        __syncthreads();   // protect s_a before the next chunk's staging
    }

    // ---- epilogue: direct fp16 store, or fp32 slab store (SPLIT; summed by
    // alu_w4a16_reduce_split_kernel — never accumulate partials in fp16)
    float* cslab = c32 + (long)blockIdx.z * M * N;
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        const int row = row0 + m;
        if (row >= M) break;
        if (SPLIT) {
#pragma unroll
            for (int j = 0; j < NPT; ++j)
                cslab[(long)row * N + n0 + j] = acc[m][j];
        } else {
#pragma unroll
            for (int j = 0; j < NPT; ++j)
                c[(long)row * N + n0 + j] = __float2half_rn(acc[m][j]);
        }
    }
}

// ===========================================================================
// PREFILL V2 kernel — "exllama-class" dataflow, written from scratch
// (2026-11-21, rev 2 = "v2b"). Design study of R2O's production prefill
// (the exllama C++ GEMM: torch.ops._C.gptq_gemm, which stock vLLM 0.34
// removed) — measured 30.4-35.3 TF on W6900X (vault App G.7), 1.7x our v1.
//
//   - block 128 threads (4 waves); grid (N/512, ceil(M/8)) — NO split-K
//   - A staged in LDS [8][128] (2 KB) per 128-K chunk; every thread reads
//     the SAME A address per (m,k) -> pure LDS broadcast
//   - B: 4 x uint4 (16 B) global loads per 32-K; wave load is a contiguous
//     512 B (t*16 B stride) -> fully coalesced
//   - dequant once per column per 8-K, dots over all 8 m rows (j outer /
//     m inner)
//   - direct fp16 store epilogue (no atomics)
//
// WHY NO SPLIT-K / NO ATOMIC EPILOGUE (rev-1 lesson, 2026-11-21): rev 1
// used 128-K split-K over gridDim.z with a CAS-emulated fp16 atomicAdd
// epilogue (w4_atomic_add_pk2_f16: non-atomic initial load + atomicCAS
// retry loop). That epilogue made the compiler (ROCm 10 clang, -O1 and
// above) DELETE THE ENTIRE COMPUTE LOOP of both v2 instantiations — the
// shipped kernel was "stage A + CAS writes of dead acc + exit" (verified
// by code-object disassembly: 0 v_dot2c / 0 ds_read inside the kernel).
// Root pattern: the non-atomic `cur = *pu` load races with other blocks'
// atomic writes (UB per the C++ memory model); LLVM's single-threaded
// passes then reason the cmpxchg always succeeds and the RMW is
// equivalent to a plain store of f(load, delta) — with the optimizer's
// (mis)reading of the restrict-qualified c pointer, acc and the whole K
// loop became dead. A volatile loop guard did NOT save it. Isolated in a
// standalone repro (v2_min3.hip on AI-01) and bisected: every variant
// except the CAS epilogue keeps the compute.
// Consequence: rev 2 drops split-K (each block walks the full K) and the
// atomics (direct store); c needs no zero-init. Occupancy gain vs v1
// (2 KB LDS vs 8.5 KB per block) is the hypothesis under test.
//
// Requirements (host-checked): N % 512 == 0, K % 128 == 0, group_size 32.
// PKFMA template: false = fdot2 fp32-accum dot (default, our accuracy bar),
//                 true  = v_pk_fma_f16 accum dot (exllama accuracy class).
// ===========================================================================
template <int MC, bool PKFMA>
__global__ void __launch_bounds__(128)
alu_w4a16_prefill_v2_kernel(
    const half* __restrict__ a, const uint32_t* __restrict__ bqw,
    const uint32_t* __restrict__ bqs, const half* __restrict__ bsc,
    half* __restrict__ c, int M, int N, int K, int zero_offset)
{
    constexpr int KC    = 128;               // A-chunk: K per LDS stage
    constexpr int NCOLS = 4;                 // columns per thread
    __shared__ half sa[MC][KC];

    const int t    = threadIdx.x;
    const int n0   = blockIdx.x * (128 * NCOLS) + t * NCOLS;
    const int row0 = blockIdx.y * MC;

    const half2 y16 = __float2half2_rn(0.0625f);  // (1/16, 1/16) exact
    // bqs packs 8 column zero-codes per u32: column 8q+j at bit 4j. Our
    // thread covers n0 = 512*bx + 4t, so (n0 & 7) selects which half of
    // the pack our 4 columns sit in (MUST match v1's zbits — without it
    // odd-t threads read the wrong 4 codes; invisible on symmetric
    // checkpoints where all codes are equal, fatal on random zeros).
    const int zbits = (n0 & 7) << 2;
    float acc[MC][NCOLS] = {};

    for (int kc = 0; kc < K; kc += KC) {
        // Stage A chunk [MC][KC]: thread t takes (row m, k = kc + t) for
        // each m (row-tail rows load 0 — their outputs are dropped in the
        // epilogue; K % 128 == 0 is host-checked so kc + t < K always).
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            const int row = row0 + m;
            sa[m][t] = (row < M) ? a[(long)row * K + kc + t]
                                 : __float2half_rn(0.f);
        }
        __syncthreads();   // chunk visible before any thread reads sa

        // Manual 1-ahead B prefetch (2026-11-22, v2c3): with plain
        // unroll-1 the compiler emits [load N, compute N] pairs — load
        // N+1 only issues AFTER compute N, so every kw pays its full
        // L2 latency (the 21.3 TF wall). Issuing load N+1 at the TOP of
        // iteration N hides it under compute N's ~150-200 cycles.
        // `#pragma unroll 4` (v2c/v2c2) made it WORSE (17-19 TF, no
        // spills — queue/issue pathology), so this keeps unroll 1.
        const int g = kc / 32;
        const uint32_t* b_ptr = bqw + (long)(kc >> 3) * N + n0;
        half2 z1z16[NCOLS][2];
        float sc[NCOLS];
        {
            const uint32_t zz = bqs[(long)g * (N >> 3) + (n0 >> 3)];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                w4_prep_zero(((zz >> (zbits + 4 * j)) & 0xFu)
                             + (uint32_t)zero_offset, z1z16[j], y16);
                sc[j] = __half2float(bsc[(long)g * N + n0 + j]);
            }
        }
        uint4 w = *(const uint4*)b_ptr;   // prologue: word 0
        b_ptr += N;
#pragma unroll 1
        for (int kw = 0; kw < KC / 8; ++kw) {
            uint4 w_next;
            if (kw + 1 < KC / 8) {
                w_next = *(const uint4*)b_ptr;   // prefetch word kw+1
                b_ptr += N;
            }
            if ((kw & 3) == 0 && kw > 0) {
                const int gg = g + (kw >> 2);
                const uint32_t zz = bqs[(long)gg * (N >> 3) + (n0 >> 3)];
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    w4_prep_zero(((zz >> (zbits + 4 * j)) & 0xFu)
                                 + (uint32_t)zero_offset, z1z16[j], y16);
                    sc[j] = __half2float(bsc[(long)gg * N + n0 + j]);
                }
            }
            const uint32_t wja[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                half2 dq[4];
                w4_dq8(wja[j], z1z16[j], y16, dq);
#pragma unroll
                for (int m = 0; m < MC; ++m) {
                    const half* ap = &sa[m][kw * 8];
                    const float gp = PKFMA ? w4_dot8_f16acc(dq, ap)
                                           : w4_dot8_f32(dq, ap);
                    acc[m][j] = fmaf(gp, sc[j], acc[m][j]);
                }
            }
            if (kw + 1 < KC / 8)
                w = w_next;
        }
        __syncthreads();   // all threads done reading sa before the next
                           // chunk's staging overwrites it
    }

    if (n0 >= N) return;   // host-checks N % 512 == 0; guard kept
#pragma unroll
    for (int m = 0; m < MC; ++m) {
        const int row = row0 + m;
        if (row >= M) break;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
            c[(long)row * N + n0 + j] = __float2half_rn(acc[m][j]);
    }
}

// ===========================================================================
// [0.10.0] The experimental prefill v2d / v2e / v2f kernels (2026-11-22)
// are removed from the tree. v2e was numerically broken (rel-L2 1.35,
// never to ship), v2f was slower than v2b, v2d was superseded by the
// K.8 path below. The M>=512 production path is dequant + fp16 GEMM;
// M<512 prefill and all decode use the INT4 kernels. Full history:
// vault "ALU W4A16 Kernel Study 2026-11-20.md", appendices G-K.
// ===========================================================================

// ===========================================================================
// DEQUANT (2026-11-22, K.8): GPTQ-4bit -> fp16 W[K, N] for rocBLAS.
// From scratch (w4_dq8/w4_prep_zero reuse). K.8 finding: R2O's 33-37 TF
// "exllama prefill" measurement is actually reconstruct+rocBLAS fp16 GEMM
// (their dispatch: use_reconstruct = size_m > MAX_Q_GEMM_ROWS = 50 — the
// INT4 kernel only serves M<=50 there). W6900X fp16 GEMM peak (33.5 TF)
// beats our from-scratch INT4 prefill (20 TF), so at M>=512 the
// architecturally correct path is dequant + fp16 GEMM. Per-layer dequant
// cost is bandwidth-trivial (one layer's weights per call, reused buffer).
// Thread: one u32 word = 8 K-values of one column.
// ===========================================================================
__global__ void alu_w4a16_dequant_kernel(
    const uint32_t* __restrict__ bqw, const uint32_t* __restrict__ bqs,
    const half* __restrict__ bsc, half* __restrict__ W,
    int K, int N, int zero_offset)
{
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long total = (long)(K / 8) * N;
    if (i >= total) return;
    const int n  = (int)(i % N);
    const int k8 = (int)(i / N);
    const int g  = k8 >> 2;   // group_size 32 = 4 words of 8-K (NOT k8<<2:
                              // that overruns bqs by 16x — memory fault found
                              // in the 2026-11-22 fp16-check)
    const int zbits = (n & 7) << 2;
    const uint32_t zz = bqs[(long)g * (N >> 3) + (n >> 3)];
    const uint32_t zcode = ((zz >> zbits) & 0xFu) + (uint32_t)zero_offset;
    const half2 sc2 = __halves2half2(bsc[(long)g * N + n],
                                     bsc[(long)g * N + n]);
    const half2 y16 = __float2half2_rn(0.0625f);
    half2 z1z16[2];
    w4_prep_zero(zcode, z1z16, y16);
    half2 dq[4];
    w4_dq8(bqw[i], z1z16, y16, dq);
    half* out = W + ((long)k8 * 8) * N + n;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const half2 s = __hmul2(dq[p], sc2);
        out[p * 2 * N] = __low2half(s);
        out[(p * 2 + 1) * N] = __high2half(s);
    }
}

// ===========================================================================
// load-time shuffle: bqw[K/8, N] u32, in-word nibble permute.
//   out slot p <- in slot g(p), g = {0:0, 1:2, 2:4, 3:6, 4:1, 5:3, 6:5, 7:7}
//   (even out slots <- even in slots; odd out slots <- odd in slots)
// ===========================================================================
__global__ void alu_w4a16_shuffle_kernel(const uint32_t* __restrict__ x,
                                         uint32_t* __restrict__ y, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t v = x[i];
    // in-slots 0,2,4,6 and 1,3,5,7 (bits 4s) -> 8-bit-lane staging, then pack
    // into consecutive nibbles. MASKED shift-OR is mandatory in both stages:
    // a bare (e | e>>4 | e>>8 | e>>12) ORs the neighboring source nibble
    // into each destination slot and scrambles the weights (rel-L2 ~ 1.0 vs
    // reference). Verified against a 2M-word Python model (2026-11-21).
    const uint32_t e  = v & 0x0F0F0F0Fu;
    const uint32_t od = (v & 0xF0F0F0F0u) >> 4;
    const uint32_t lo = (e & 0x0000000Fu)
                      | ((e >> 4) & 0x000000F0u)
                      | ((e >> 8) & 0x00000F00u)
                      | ((e >> 12) & 0x0000F000u);
    const uint32_t hi = (od & 0x0000000Fu)
                      | ((od >> 4) & 0x000000F0u)
                      | ((od >> 8) & 0x00000F00u)
                      | ((od >> 12) & 0x0000F000u);
    y[i] = lo | (hi << 16);
}

// ===========================================================================
// host side: persistent buffers, capture tracking, config selection, ops
// ===========================================================================
#include <torch/extension.h>
#include "csrc/alu_native_checks.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>

// Shared with the fp16 GEMV TU (alu_gemv.hip): capture state + immortal
// slab table. External linkage (NOT in the anonymous namespace) so both
// translation units in this .so use the SAME tables.
std::atomic<int> g_capturing{0};
std::unordered_map<long, torch::Tensor> g_immortal;
// K.8: immortal fp16 dequant buffers keyed (dev, K, N) for the
// dequant+rocBLAS prefill path (capture-safe; contents fully rewritten
// every call so staleness is irrelevant).
std::unordered_map<long, torch::Tensor> g_deq_buf;

namespace {

std::atomic<int> g_frozen{0};

torch::Tensor get_out_buf(int dev, int M, int N, bool capturing) {
    if (!capturing)
        return torch::zeros({M, N}, torch::TensorOptions()
            .dtype(torch::kFloat16).device(torch::kCUDA, dev));
    const long key = (long)dev | ((long)M << 4) | ((long)N << 24);
    auto it = g_immortal.find(key);
    if (it != g_immortal.end()) return it->second;
    auto t = torch::empty({M, N}, torch::TensorOptions()
        .dtype(torch::kFloat16).device(torch::kCUDA, dev));
    g_immortal.emplace(key, t);
    return t;
}

int env_int(const char* name, int dflt) {
    return alu_native::env_int(name, dflt, 0, 65535);
}

// GPTQ v1 checkpoints (Qwen3.8-27B-GPTQ-4bit, gptqmodel 6.0.3) store
// qzeros = z_true - 1; the fork/exllama path adds this back (zero_offset=1).
// Verified empirically: with +1 the per-group DC mean is ~0; without it it
// drifts by one quantization step (see check_zeros.py). Override only for
// GPTQ v2 checkpoints (ALU_W4A16_ZERO_OFFSET=0).
static int resolve_zero_offset(int explicit_offset) {
    if (explicit_offset == -1) {
        const char* raw = std::getenv("ALU_W4A16_ZERO_OFFSET");
        if (!raw || !*raw) return 1;
        TORCH_CHECK(std::strcmp(raw, "0") == 0 || std::strcmp(raw, "1") == 0,
                    "ALU_W4A16_ZERO_OFFSET must be 0 or 1");
        return raw[0] - '0';
    }
    TORCH_CHECK(explicit_offset == 0 || explicit_offset == 1,
                "W4A16 zero_offset must be 0 or 1");
    return explicit_offset;
}

} // namespace

void alu_w4a16_set_capturing(bool on) { g_capturing.store(on ? 1 : 0); }
void alu_w4a16_freeze_capture()       { g_frozen.store(1); }

struct DecodeCfg  { int m_count; int threads; int split; };
struct PrefillCfg { int m_tile; int threads; int split; int k_chunk; };

DecodeCfg pick_decode(int M, int N, int K) {
    DecodeCfg cfg;
    cfg.m_count = (M <= 1) ? 1 : (M <= 2) ? 2 : (M <= 4) ? 4
                : (M <= 8) ? 8 : (M <= 16) ? 16 : 32;
    // Tuned defaults (W6900X gfx1030, 2026-11-21 decode sweep, M=1, median):
    // THREADS=256 beat 512 on every shape where both are valid
    // (6144: 32 vs 33us; 10240: 45 vs 48; 12288: 49 vs 51).
    // SPLIT: the old occupancy heuristic defaulted to 128; measured winners:
    //   (5120,1024)=128~256  (5120,6144)=256  (5120,10240)=512
    //   (5120,12288)=512     (5120,17408)=256 (6144,5120)=256
    //   (17408,5120)=512
    // -> 256 as the floor, 512 where it measured best. Env overrides below
    // still allow the full {128,256,512} grid.
    cfg.threads = (N % 1024 == 0) ? 256 : 128;   // N_TILE = THREADS*4 must
                                                 // divide N (TP2 shapes
                                                 // like 8704/2560/512 need
                                                 // the 512 N-tile)
    if (int t = env_int("ALU_W4A16_DEC_THREADS", 0)) cfg.threads = t;
    TORCH_CHECK(cfg.threads == 128 || cfg.threads == 256 || cfg.threads == 512, "ALU_W4A16_DEC_THREADS must be 0,128,256,512");
    if (int sp = env_int("ALU_W4A16_DEC_SPLIT", 0)) {
        TORCH_CHECK(sp == 128 || sp == 256 || sp == 512, "ALU_W4A16_DEC_SPLIT must be 0,128,256,512");
        cfg.split = sp; return cfg;
    }
    cfg.split = (K >= 17408) || (K == 5120 && N >= 10240 && N <= 12288)
                ? 512 : 256;
    return cfg;
}

PrefillCfg pick_prefill(int M, int N, int K) {
    PrefillCfg cfg;
    cfg.threads = (N % 2048 == 0) ? 512 : (N % 1024 == 0) ? 256 : 128;
    if (int t = env_int("ALU_W4A16_PREF_THREADS", 0)) cfg.threads = t;
    TORCH_CHECK(cfg.threads == 128 || cfg.threads == 256 || cfg.threads == 512, "ALU_W4A16_PREF_THREADS must be 0,128,256,512");
    cfg.m_tile = 8;   // measured 2026-11-21: mt8 full-unroll 19.7 TF vs
                      // mt16 9.9 TF (LDS-limited occupancy 16 vs 24
                      // waves/CU); mt16 kept in the sweep for tuning
    if (int m = env_int("ALU_W4A16_PREF_MTILE", 0)) cfg.m_tile = m;
    cfg.k_chunk = env_int("ALU_W4A16_PREF_KCHUNK", 512);
    TORCH_CHECK(cfg.m_tile == 8 || cfg.m_tile == 16, "ALU_W4A16_PREF_MTILE must be 0,8,16");
    TORCH_CHECK(cfg.k_chunk == 512 || cfg.k_chunk == 1024, "ALU_W4A16_PREF_KCHUNK must be 512 or 1024");
    long gx = N / (long)(cfg.threads * 4);
    long gy = (M + cfg.m_tile - 1) / cfg.m_tile;
    int auto_split = 1;
    if (gx * gy < 80)
        for (int s = 16; s >= 2; --s)
            if (K % s == 0 && (K / s) % 512 == 0 && (K / s) >= 512) { auto_split = s; break; }
    int env_split = env_int("ALU_W4A16_PREF_SPLIT", 0);
    cfg.split = env_split > 0 ? env_split : auto_split;
    return cfg;
}

static void check_w4a16(const torch::Tensor& x, const torch::Tensor& bqw,
                         const torch::Tensor& bqs, const torch::Tensor& bsc) {
    alu_native::packed(x, x, at::kHalf, "x");
    alu_native::packed(bqw, x, at::kInt, "bqw", 4);
    alu_native::packed(bqs, x, at::kInt, "bqs", 4);
    alu_native::packed(bsc, x, at::kHalf, "bsc", 2);
    TORCH_CHECK(x.dim()==2 && bqw.dim()==2 && bqs.dim()==2 && bsc.dim()==2,
                "W4A16 requires rank-two packed matrices");
    const auto M=x.size(0), K=x.size(1), N=bqw.size(1);
    alu_native::dim(M, "M"); alu_native::dim(K, "K"); alu_native::dim(N, "N");
    TORCH_CHECK(K%32==0 && N%8==0 && bqw.size(0)==K/8 &&
                bqs.size(0)==K/32 && bqs.size(1)==N/8 &&
                bsc.size(0)==K/32 && bsc.size(1)==N, "W4A16 packed shape mismatch");
    TORCH_CHECK(M*N <= INT_MAX && K*N <= INT_MAX, "W4A16 index range exceeded");
}

torch::Tensor alu_w4a16_decode(torch::Tensor x, torch::Tensor bqw,
                               torch::Tensor bqs, torch::Tensor bsc, int zero_offset) {
    check_w4a16(x, bqw, bqs, bsc);
    c10::DeviceGuard guard(x.device());
    zero_offset = resolve_zero_offset(zero_offset);
    TORCH_CHECK(x.is_contiguous() && x.dtype() == torch::kFloat16,
                "x: fp16 contiguous [M,K]");
    TORCH_CHECK(bqw.dtype() == torch::kInt32 && bqw.is_contiguous(),
                "bqw: int32 (u32) contiguous [K/8, N]");
    TORCH_CHECK(bqs.dtype() == torch::kInt32 && bqs.is_contiguous(),
                "bqs: int32 (u32) contiguous [G, N/8]");
    TORCH_CHECK(bsc.dtype() == torch::kFloat16 && bsc.is_contiguous(),
                "bsc: fp16 contiguous [G, N]");
    const int M = x.size(0), K = x.size(1), N = bqw.size(1);
    TORCH_CHECK(M >= 1 && M <= 32, "decode op: M in [1,32], got ", M);
    TORCH_CHECK(N % 8 == 0, "N %% 8");
    TORCH_CHECK(K % 32 == 0, "K %% 32");
    TORCH_CHECK((long)bqw.size(0) == K / 8, "bqw rows == K/8");

    auto cfg = pick_decode(M, N, K);
    TORCH_CHECK(N % (cfg.threads * 4) == 0,
                "decode cfg: N not divisible by THREADS*NPT (", N, " %% ",
                cfg.threads * 4, " == 0)");
    TORCH_CHECK(K % cfg.split == 0, "decode cfg: K not divisible by split");

    const bool capturing = g_capturing.load() == 1;
    auto c = get_out_buf(x.get_device(), M, N, capturing);
    // Split-K: fp32 slab buffer [n_splits, M, N]; every cell written exactly
    // once per call (no zeroing), summed to fp16 by the reduce kernel.
    //
    // SEMANTICS TRAP (bug 8, found 2026-11-21 via NaN-in-context): decode's
    // cfg.split is K PER split block (K_SPLIT), so the NUMBER of slabs is
    // K / cfg.split (= gridDim.z) — NOT cfg.split. (Prefill's cfg.split is
    // the number of splits; the two conventions must not be "unified"
    // without auditing both paths.) Allocating {cfg.split, M, N} left
    // (cfg.split - K/cfg.split) slabs unwritten: the reduce then summed
    // uninitialized torch::empty memory — 0 when the allocator returned
    // fresh pages (silent pass), NaN garbage when it recycled dirty blocks
    // (context-dependent NaN / illegal access).
    const int n_splits = K / cfg.split;
    TORCH_CHECK(n_splits <= 65535 && (int64_t)n_splits * M * N <= INT_MAX, "decode split grid/storage exceeds index range");
    torch::Tensor c32;
    float* c32p = nullptr;
    if (cfg.split > 1) {
        // Every slab cell is written exactly once per call (the kernel
        // covers the full [n_splits, M, N]); no zero-init needed.
        c32 = torch::empty({(long)n_splits, M, N}, torch::TensorOptions()
            .dtype(torch::kFloat32).device(x.device()));
        c32p = (float*)c32.data_ptr();
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const half* a   = (const half*)x.data_ptr();
    const uint32_t* bwq = (const uint32_t*)bqw.data_ptr();
    const uint32_t* bqz = (const uint32_t*)bqs.data_ptr();
    const half* bs  = (const half*)bsc.data_ptr();
    half* cp = (half*)c.data_ptr();

#define LAUNCH_DEC(MC, TH, SP, MCH)                                        \
    if (cfg.m_count == MC && cfg.threads == TH && cfg.split == SP) {       \
        dim3 grid(N / (TH * 4), (M + MC - 1) / MC, K / SP);                \
        alu_w4a16_decode_kernel<MC, 4, TH, SP, MCH><<<grid, TH, 0, stream>>>( \
            a, bwq, bqz, bs, cp, c32p, M, N, K, K / 32, zero_offset);  \
        break;                                                             \
    }
    for (;;) {
        // MCH = m_count for m_count<=4 (no extra weight traffic), else 4
        if (cfg.split == 128) {
            LAUNCH_DEC(1,128,128,1) LAUNCH_DEC(2,128,128,2) LAUNCH_DEC(4,128,128,4)
            LAUNCH_DEC(8,128,128,4) LAUNCH_DEC(16,128,128,4) LAUNCH_DEC(32,128,128,4)
            LAUNCH_DEC(1,256,128,1) LAUNCH_DEC(2,256,128,2) LAUNCH_DEC(4,256,128,4)
            LAUNCH_DEC(8,256,128,4) LAUNCH_DEC(16,256,128,4) LAUNCH_DEC(32,256,128,4)
            LAUNCH_DEC(1,512,128,1) LAUNCH_DEC(2,512,128,2) LAUNCH_DEC(4,512,128,4)
            LAUNCH_DEC(8,512,128,4) LAUNCH_DEC(16,512,128,4) LAUNCH_DEC(32,512,128,4)
        } else if (cfg.split == 256) {
            LAUNCH_DEC(1,128,256,1) LAUNCH_DEC(2,128,256,2) LAUNCH_DEC(4,128,256,4)
            LAUNCH_DEC(8,128,256,4) LAUNCH_DEC(16,128,256,4) LAUNCH_DEC(32,128,256,4)
            LAUNCH_DEC(1,256,256,1) LAUNCH_DEC(2,256,256,2) LAUNCH_DEC(4,256,256,4)
            LAUNCH_DEC(8,256,256,4) LAUNCH_DEC(16,256,256,4) LAUNCH_DEC(32,256,256,4)
            LAUNCH_DEC(1,512,256,1) LAUNCH_DEC(2,512,256,2) LAUNCH_DEC(4,512,256,4)
            LAUNCH_DEC(8,512,256,4) LAUNCH_DEC(16,512,256,4) LAUNCH_DEC(32,512,256,4)
        } else { // 512
            LAUNCH_DEC(1,128,512,1) LAUNCH_DEC(2,128,512,2) LAUNCH_DEC(4,128,512,4)
            LAUNCH_DEC(8,128,512,4) LAUNCH_DEC(16,128,512,4) LAUNCH_DEC(32,128,512,4)
            LAUNCH_DEC(1,256,512,1) LAUNCH_DEC(2,256,512,2) LAUNCH_DEC(4,256,512,4)
            LAUNCH_DEC(8,256,512,4) LAUNCH_DEC(16,256,512,4) LAUNCH_DEC(32,256,512,4)
            LAUNCH_DEC(1,512,512,1) LAUNCH_DEC(2,512,512,2) LAUNCH_DEC(4,512,512,4)
            LAUNCH_DEC(8,512,512,4) LAUNCH_DEC(16,512,512,4) LAUNCH_DEC(32,512,512,4)
        }
        TORCH_CHECK(false, "decode: no instantiation for cfg ",
                    cfg.m_count, "/", cfg.threads, "/", cfg.split);
    }
#undef LAUNCH_DEC
    alu_native::launch_check("W4A16 decode launch");

    if (cfg.split > 1) {
        const long mn = (long)M * N;
        const int rb = 256;
        alu_w4a16_reduce_split_kernel<<<(mn + rb - 1) / rb, rb, 0, stream>>>(
            c32p, cp, mn, n_splits);
        alu_native::launch_check("W4A16 decode reduction");
    }
    return c;
}

torch::Tensor alu_w4a16_prefill(torch::Tensor x, torch::Tensor bqw,
                                torch::Tensor bqs, torch::Tensor bsc, int zero_offset) {
    check_w4a16(x, bqw, bqs, bsc);
    c10::DeviceGuard guard(x.device());
    zero_offset = resolve_zero_offset(zero_offset);
    TORCH_CHECK(x.is_contiguous() && x.dtype() == torch::kFloat16,
                "x: fp16 contiguous [M,K]");
    const int M = x.size(0), K = x.size(1), N = bqw.size(1);
    TORCH_CHECK(M >= 33, "prefill op: M >= 33, got ", M);
    TORCH_CHECK(N % 8 == 0 && K % 32 == 0, "N %% 8, K %% 32");

    auto cfg = pick_prefill(M, N, K);
    TORCH_CHECK(N % (cfg.threads * 4) == 0,
                "prefill cfg: N not divisible by THREADS*NPT (", N, " %% ",
                cfg.threads * 4, " == 0)");
    // k_per_split only needs group alignment (32): the last K_CHUNK of a
    // split may be partial — staging zero-pads A past kend, so the tail dot
    // products are 0 * in-range weights == 0 (verified in the 2026-11-21
    // sweep; the old %512 requirement was an overly-strict leftover).
    TORCH_CHECK(K % cfg.split == 0 && (K / cfg.split) % 32 == 0,
                "prefill cfg: K/split must be a multiple of the 32-K group");

    TORCH_CHECK(N/(cfg.threads*4) <= 65535 && cfg.split <= 65535 &&
                (int64_t)cfg.split*M*N <= INT_MAX, "prefill grid/storage exceeds index range");
    const bool capturing = g_capturing.load() == 1;
    auto c = get_out_buf(x.get_device(), M, N, capturing);
    // Split-K: fp32 slab buffer [split, M, N]; every cell written exactly
    // once per call (no zeroing), summed to fp16 by the reduce kernel.
    torch::Tensor c32;
    float* c32p = nullptr;
    if (cfg.split > 1) {
        c32 = torch::empty({(long)cfg.split, M, N}, torch::TensorOptions()
            .dtype(torch::kFloat32).device(x.device()));
        c32p = (float*)c32.data_ptr();
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const half* a   = (const half*)x.data_ptr();
    const uint32_t* bwq = (const uint32_t*)bqw.data_ptr();
    const uint32_t* bqz = (const uint32_t*)bqs.data_ptr();
    const half* bs  = (const half*)bsc.data_ptr();
    half* cp = (half*)c.data_ptr();
    const int kps = K / cfg.split;

    // ---- K.8: DEQUANT + rocBLAS fp16 GEMM path (2026-11-22) — DEFAULT ON
    // for M >= 512 since 0.10.0 (ALU_W4A16_PREF_FP16=0 forces the INT4
    // prefill kernel). The architecture R2O ships for prefill: their
    // "exllama" op reconstructs to fp16 when M > 50 (MAX_Q_GEMM_ROWS) and
    // calls hipBLAS — that reconstruct+fp16 GEMM is the 33-37 TF we
    // measured in probe_exllama_now.py (the INT4 exllama kernel only
    // serves M<=50). W6900X fp16 GEMM (rocBLAS, 33.5 TF peak) beats our
    // from-scratch INT4 prefill (20 TF), so at production chunk sizes
    // (>=1024 tokens) this path wins. Per-call cost: one layer's dequant
    // (bandwidth-trivial, immortal reused buffer) + fp16 GEMM. Decode
    // (M<=32) and small-M prefill (M<512) keep the INT4 kernels.
    if (M >= 512 && alu::env_flag("ALU_W4A16_PREF_FP16", true)) {
        const long wkey = (long)x.get_device() | ((long)K << 2) | ((long)N << 17);
        auto wit = g_deq_buf.find(wkey);
        torch::Tensor W;
        if (wit != g_deq_buf.end()) {
            W = wit->second;
        } else {
            W = torch::empty({K, N}, torch::TensorOptions()
                .dtype(torch::kFloat16).device(x.device()));
            g_deq_buf.emplace(wkey, W);
        }
        const long words = (long)(K / 8) * N;
        const dim3 dgrid((unsigned)((words + 255) / 256));
        alu_w4a16_dequant_kernel<<<dgrid, 256, 0, stream>>>(
            bwq, bqz, bs, (half*)W.data_ptr(), K, N, zero_offset);
        alu_native::launch_check("W4A16 dequant launch");
        at::mm_out(c, x, W);
        return c;
    }

    // ---- PREFILL V2 (exllama-class dataflow, 2026-11-21 rev 2 / "v2b"):
    // ALU_W4A16_PREF_V2=1 routes M >= 512 prefill to
    // alu_w4a16_prefill_v2_kernel (128-thread blocks, 2 KB LDS, full-K
    // walk, direct-store epilogue; fdot2 fp32-accum dot — our accuracy
    // bar, rel-L2 ~1.7e-4). With FP16 prefill default-ON (K.8 above,
    // M >= 512) this branch serves as the opt-out path and the M<512
    // small-batch prefill kernel.
    if (alu::env_flag("ALU_W4A16_PREF_V2") && M >= 512) {
        TORCH_CHECK(N % 512 == 0, "prefill-v2: N %% 512 == 0 (got ", N, ")");
        TORCH_CHECK(K % 128 == 0, "prefill-v2: K %% 128 == 0 (got ", K, ")");
        dim3 grid(N / 512, (M + 7) / 8);
        alu_w4a16_prefill_v2_kernel<8, false><<<grid, 128, 0, stream>>>(
            a, bwq, bqz, bs, cp, M, N, K, zero_offset);
        alu_native::launch_check("W4A16 prefill v2 launch");
        return c;
    }

#define LAUNCH_PREF(MT, TH, SPLIT, KC)                                     \
    if (cfg.m_tile == MT && cfg.threads == TH &&                           \
        (SPLIT ? cfg.split > 1 : cfg.split == 1)) {                        \
        /* x = M-tile (fastest, L2-friendly: consecutive blocks share the \
           same B N-slice), y = N-slice, z = split */                      \
        dim3 grid((M + MT - 1) / MT, N / (TH * 4), SPLIT ? cfg.split : 1); \
        alu_w4a16_prefill_kernel<MT, 4, TH, KC, SPLIT>                 \
            <<<grid, TH, 0, stream>>>(                                     \
                a, bwq, bqz, bs, cp, c32p, M, N, K, K / 32, kps, zero_offset); \
        break;                                                             \
    }
    for (;;) {
        if (cfg.k_chunk == 512) {
            if (cfg.m_tile == 8) {
                LAUNCH_PREF(8,128,false,512) LAUNCH_PREF(8,128,true,512)
                LAUNCH_PREF(8,256,false,512) LAUNCH_PREF(8,512,false,512)
                LAUNCH_PREF(8,256,true,512)  LAUNCH_PREF(8,512,true,512)
            } else {
                LAUNCH_PREF(16,128,false,512) LAUNCH_PREF(16,128,true,512)
                LAUNCH_PREF(16,256,false,512) LAUNCH_PREF(16,512,false,512)
                LAUNCH_PREF(16,256,true,512)  LAUNCH_PREF(16,512,true,512)
            }
        } else {
            if (cfg.m_tile == 8) {
                LAUNCH_PREF(8,128,false,1024) LAUNCH_PREF(8,128,true,1024)
                LAUNCH_PREF(8,256,false,1024) LAUNCH_PREF(8,512,false,1024)
                LAUNCH_PREF(8,256,true,1024)  LAUNCH_PREF(8,512,true,1024)
            } else {
                LAUNCH_PREF(16,128,false,1024) LAUNCH_PREF(16,128,true,1024)
                LAUNCH_PREF(16,256,false,1024) LAUNCH_PREF(16,512,false,1024)
                LAUNCH_PREF(16,256,true,1024)  LAUNCH_PREF(16,512,true,1024)
            }
        }
        TORCH_CHECK(false, "prefill: no instantiation for cfg ",
                    cfg.m_tile, "/", cfg.threads, "/", cfg.split, "/",
                    cfg.k_chunk);
    }
#undef LAUNCH_PREF
    alu_native::launch_check("W4A16 prefill launch");

    if (cfg.split > 1) {
        const long mn = (long)M * N;
        const int rb = 256;
        alu_w4a16_reduce_split_kernel<<<(mn + rb - 1) / rb, rb, 0, stream>>>(
            c32p, cp, mn, cfg.split);
        alu_native::launch_check("W4A16 prefill reduction");
    }
    return c;
}

torch::Tensor alu_w4a16_shuffle(torch::Tensor x) {
    alu_native::packed(x, x, at::kInt, "shuffle input", 4);
    c10::DeviceGuard guard(x.device());
    TORCH_CHECK(x.numel() <= INT_MAX, "shuffle index range exceeded");
    auto y = torch::empty_like(x);
    long n = x.numel();
    if (n == 0) return y;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int threads = 256;
    long blocks = (n + threads - 1) / threads;
    alu_w4a16_shuffle_kernel<<<blocks, threads, 0, stream>>>(
        (const uint32_t*)x.data_ptr(), (uint32_t*)y.data_ptr(), n);
    alu_native::launch_check("W4A16 shuffle launch");
    return y;
}

// Unified entry point: dispatches on M so the torch op surface is ONE
// opaque call (dynamo records a single leaf; no Python-side M branch that
// would retrace under dynamic shapes). M is fixed per CUDA-graph capture,
// so the C++ runtime dispatch is capture-safe.
torch::Tensor alu_w4a16_gemm(torch::Tensor x, torch::Tensor bqw,
                             torch::Tensor bqs, torch::Tensor bsc, int zero_offset) {
    TORCH_CHECK(x.dim()==2, "W4A16 expects x[M,K]");
    if (x.size(0) <= 32)
        return alu_w4a16_decode(x, bqw, bqs, bsc, zero_offset);
    return alu_w4a16_prefill(x, bqw, bqs, bsc, zero_offset);
}

torch::Tensor alu_fp16_gemv(torch::Tensor x, torch::Tensor w);  // alu_gemv.hip
torch::Tensor alu_ba_gemv(torch::Tensor x, torch::Tensor w);    // alu_gemv.hip
torch::Tensor alu_ba_any(torch::Tensor x, torch::Tensor w,
                         torch::Tensor bias);                    // alu_gemv.hip

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("W4A16_ZERO_OFFSET_ABI") = 1;
    m.def("decode",  &alu_w4a16_decode,  "ALU W4A16 decode (M<=32)",
          py::arg("x"), py::arg("bqw"), py::arg("bqs"), py::arg("bsc"), py::arg("zero_offset") = -1);
    m.def("prefill", &alu_w4a16_prefill, "ALU W4A16 prefill (M>=33)",
          py::arg("x"), py::arg("bqw"), py::arg("bqs"), py::arg("bsc"), py::arg("zero_offset") = -1);
    m.def("gemm",    &alu_w4a16_gemm,    "ALU W4A16 unified (dispatches on M)",
          py::arg("x"), py::arg("bqw"), py::arg("bqs"), py::arg("bsc"), py::arg("zero_offset") = -1);
    m.def("shuffle", &alu_w4a16_shuffle, "load-time in-word shuffle");
    m.def("gemv",    &alu_fp16_gemv,     "ALU fp16 M=1 GEMV (unquantized linears)");
    m.def("ba_gemv", &alu_ba_gemv,       "ALU fp16 small-N GEMV (GDN in_proj_ba)");
    m.def("ba_any",  &alu_ba_any,        "ALU fp16 small-N GEMV + bias (production dispatch)");
    m.def("set_capturing", &alu_w4a16_set_capturing);
    m.def("freeze_capture",  &alu_w4a16_freeze_capture);
}
