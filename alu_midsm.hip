// SPDX-License-Identifier: GPL-3.0-only
// alu_midsm.hip — weight-stationary skinny GEMM EXTENDED to M=2..24 (from scratch,
// gfx1030). Same proven design as alu_skinny_smallm.hip (one 32-wide wave per output
// row n; all M dot-products per wave; weight read ONCE; P-way K-split; fp16 out),
// with the M dispatch extended 13..24 to test the register limit.
// out[m,n] = sum_k x[m,k]*W[n,k];  W [N,K] row-major, x [M,K] row-major.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace alu {
constexpr int WAVE = 32, WDB = 8;
constexpr int LPE = 8, KSTEP = WAVE * LPE;   // 256 fp16 per wave-round

struct ParamsM {
    const _Float16* W;   // [N,K] row-major
    const _Float16* x;   // [M,K] row-major
    void* out;           // [M,N] fp16
    int N, K, M, P;
};

template<int M, int P>
__global__ void __launch_bounds__(256) mM_ksplit(ParamsM p) {
    constexpr int RPB = WDB / P;
    __shared__ float part[M][RPB][P];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_in_b = wave / P;
    const int s      = wave % P;
    const int n      = blockIdx.x * RPB + r_in_b;
    const bool active = n < p.N;
    const int K = p.K, ks = K / P, rounds = ks / KSTEP, rtail = ks - rounds*KSTEP;
    const _Float16* Wbase = p.W + (size_t)(active ? n : 0)*K + s*ks + lane*LPE;
    float acc[M] = {0};
    for (int r = 0; active && r < rounds; ++r) {
        const uint4 wv = reinterpret_cast<const uint4*>(Wbase + (size_t)r*KSTEP)[0];
        const _Float16* wh = reinterpret_cast<const _Float16*>(&wv);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const _Float16* xb = p.x + (size_t)m*K + s*ks + (size_t)r*KSTEP + lane*LPE;
            const uint4 xv = reinterpret_cast<const uint4*>(xb)[0];
            const _Float16* xh = reinterpret_cast<const _Float16*>(&xv);
#pragma unroll
            for (int j = 0; j < LPE; ++j) acc[m] += (float)wh[j]*(float)xh[j];
        }
    }
    if (active && rtail > 0)
        for (int j = 0; j < LPE; ++j) {
            int c = s*ks + rounds*KSTEP + lane*LPE + j;
            if (c < (s+1)*ks && c < K)
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] += (float)p.W[(size_t)n*K+c]*(float)p.x[(size_t)m*K+c];
        }
#pragma unroll
    for (int m = 0; m < M; ++m)
        for (int sh = 16; sh > 0; sh >>= 1) acc[m] += __shfl_xor_sync(0xffffffffffffffffull, acc[m], sh);
    if (lane == 0) for (int m = 0; m < M; ++m) part[m][r_in_b][s] = acc[m];
    __syncthreads();
    if (active && s == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float a = (lane < P) ? part[m][r_in_b][lane] : 0.f;
            for (int sh = 16; sh > 0; sh >>= 1) a += __shfl_xor_sync(0xffffffffffffffffull, a, sh);
            if (lane == 0) (( _Float16*)p.out)[(size_t)m*p.N + n] = ( _Float16)a;
        }
    }
}

template<int P> void run_midsm(int M, ParamsM& p, hipStream_t st) {
    const int grid = (p.N + WDB/P -1)/(WDB/P), block = WDB*WAVE;
    // M=13..24 only (M=2..12 are the proven, shipped 0.9.9 small-M kernel). This
    // tests whether the weight-stationary design extends past the register limit.
    switch (M) {
        case 13: mM_ksplit<13,P><<<grid, block, 0, st>>>(p); break;
        case 14: mM_ksplit<14,P><<<grid, block, 0, st>>>(p); break;
        case 15: mM_ksplit<15,P><<<grid, block, 0, st>>>(p); break;
        case 16: mM_ksplit<16,P><<<grid, block, 0, st>>>(p); break;
        case 17: mM_ksplit<17,P><<<grid, block, 0, st>>>(p); break;
        case 18: mM_ksplit<18,P><<<grid, block, 0, st>>>(p); break;
        case 19: mM_ksplit<19,P><<<grid, block, 0, st>>>(p); break;
        case 20: mM_ksplit<20,P><<<grid, block, 0, st>>>(p); break;
        case 21: mM_ksplit<21,P><<<grid, block, 0, st>>>(p); break;
        case 22: mM_ksplit<22,P><<<grid, block, 0, st>>>(p); break;
        case 23: mM_ksplit<23,P><<<grid, block, 0, st>>>(p); break;
        case 24: mM_ksplit<24,P><<<grid, block, 0, st>>>(p); break;
        default: break;  // unsupported M -> caller falls back to F.linear
    }
}
} // namespace alu
