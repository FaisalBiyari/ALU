// SPDX-License-Identifier: GPL-3.0-only
// alu_skinny_smallm.hip — ORIGINAL from-scratch small-M skinny GEMM for
// gfx1030 (RDNA2). Multi-concurrency decode: out[m,n] = sum_k x[m,k]*W[n,k],
// M rows (M = concurrent decode batch, small: 2..16), N features, K=5120.
//
// DESIGN (not a port of the reference stack): weight-stationary. One 32-wide wave per output
// ROW n; each wave computes ALL M dot-products for that row in one pass, reading
// the weight chunk ONCE and reusing it across the M x-rows (x is tiny, M*K*2
// bytes, stays L2/L1-cached). P-way in-block K-split as the M=1 kernel. This
// reads the weight ONCE (vs stacked single-row = M times), so for a weight that
// fits L2 it is ~Mx faster than stacked; for a DRAM-bound weight (lm_head) it
// is ~Mx faster (one DRAM read instead of M). fp32 acc; fp16 out (no cast tail).
// 64-bit shfl mask (gfx1030).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace alu {
constexpr int WAVE = 32, WDB = 8;
constexpr int LPE = 8, KSTEP = WAVE * LPE;   // 256 fp16 per wave-round

struct ParamsM {
    const _Float16* W;   // [N,K] row-major
    const _Float16* x;   // [M,K] row-major (M small)
    void* out;           // [M,N] fp16
    int N, K, M, P;
};

// one wave per output row n; all M dot-products; P-way K-split/block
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

// M=1 kernel (the proven skinny_mm16 design) — "stacked M" baseline
template<int P>
__global__ void __launch_bounds__(256) m1_ksplit(ParamsM p) {
    constexpr int RPB = WDB / P;
    __shared__ float part[RPB][P];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r_in_b = wave / P, s = wave % P;
    const int n = blockIdx.x * RPB + r_in_b;
    const bool active = n < p.N;
    const int K = p.K, ks = K / P, rounds = ks / KSTEP, rtail = ks - rounds*KSTEP;
    const _Float16* Wbase = p.W + (size_t)(active ? n : 0)*K + s*ks + lane*LPE;
    float acc = 0.f;
    for (int r = 0; active && r < rounds; ++r) {
        const uint4 wv = reinterpret_cast<const uint4*>(Wbase + (size_t)r*KSTEP)[0];
        const _Float16* wh = reinterpret_cast<const _Float16*>(&wv);
        const uint4 xv = reinterpret_cast<const uint4*>(p.x + s*ks + (size_t)r*KSTEP + lane*LPE)[0];
        const _Float16* xh = reinterpret_cast<const _Float16*>(&xv);
#pragma unroll
        for (int j = 0; j < LPE; ++j) acc += (float)wh[j]*(float)xh[j];
    }
    if (active && rtail > 0)
        for (int j = 0; j < LPE; ++j) {
            int c = s*ks + rounds*KSTEP + lane*LPE + j;
            if (c < (s+1)*ks && c < K) acc += (float)p.W[(size_t)n*K+c]*(float)p.x[c];
        }
    for (int sh = 16; sh > 0; sh >>= 1) acc += __shfl_xor_sync(0xffffffffffffffffull, acc, sh);
    if (lane == 0) part[r_in_b][s] = acc;
    __syncthreads();
    if (active && s == 0) {
        float a = (lane < P) ? part[r_in_b][lane] : 0.f;
        for (int sh = 16; sh > 0; sh >>= 1) a += __shfl_xor_sync(0xffffffffffffffffull, a, sh);
        if (lane == 0) (( _Float16*)p.out)[n] = ( _Float16)a;
    }
}

template<int P> void run_smallm(int M, ParamsM& p, hipStream_t st) {
    const int grid = (p.N + WDB/P -1)/(WDB/P), block = WDB*WAVE;
    switch (M) {
        case 2:  mM_ksplit<2,P><<<grid, block, 0, st>>>(p); break;
        case 3:  mM_ksplit<3,P><<<grid, block, 0, st>>>(p); break;
        case 4:  mM_ksplit<4,P><<<grid, block, 0, st>>>(p); break;
        case 5:  mM_ksplit<5,P><<<grid, block, 0, st>>>(p); break;
        case 6:  mM_ksplit<6,P><<<grid, block, 0, st>>>(p); break;
        case 7:  mM_ksplit<7,P><<<grid, block, 0, st>>>(p); break;
        case 8:  mM_ksplit<8,P><<<grid, block, 0, st>>>(p); break;
        case 9:  mM_ksplit<9,P><<<grid, block, 0, st>>>(p); break;
        case 10: mM_ksplit<10,P><<<grid, block, 0, st>>>(p); break;
        case 11: mM_ksplit<11,P><<<grid, block, 0, st>>>(p); break;
        case 12: mM_ksplit<12,P><<<grid, block, 0, st>>>(p); break;
    }
}
template<int P> void run_m1(ParamsM& p, hipStream_t st) {
    m1_ksplit<P><<<(p.N + WDB/P -1)/(WDB/P), WDB*WAVE, 0, st>>>(p);
}
} // namespace alu

// ---- standalone test (guarded so the kernel header can be #included by the
// pybind ext without dragging in main()) ----
#ifndef SMALLM_NO_MAIN
static _Float16* h2d_fp16(const float* h, size_t n) {
    std::vector<_Float16> hh(n);
    for (size_t i = 0; i < n; ++i) hh[i] = (_Float16)h[i];
    _Float16* d; hipMalloc(&d, n * 2);
    hipMemcpy(d, hh.data(), n * 2, hipMemcpyHostToDevice);
    return d;
}
static double time_us(hipStream_t st, std::function<void()> f, int reps) {
    f(); hipStreamSynchronize(st);
    hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
    double tot = 0;
    for (int i = 0; i < reps; ++i) { hipEventRecord(a, st); f(); hipEventRecord(b, st); hipEventSynchronize(b); float ms; hipEventElapsedTime(&ms, a, b); tot += ms; }
    hipEventDestroy(a); hipEventDestroy(b);
    return tot / reps * 1000.0;
}
static double max_rel(std::vector<float>& ref, _Float16* dout, size_t cnt) {
    std::vector<_Float16> h(cnt); hipMemcpy(h.data(), dout, cnt*2, hipMemcpyDeviceToHost);
    double mx = 0, denom = 1e-8; int nan=0, bad=0;
    for (size_t i = 0; i < cnt; ++i) {
        double v = __half2float(h[i]);
        if (isnan(v)) { nan++; continue; }
        denom = fmax(denom, fabs(ref[i]));
        double d = fabs(v - ref[i]);
        mx = fmax(mx, d); if (d > 1e-3) bad++;
    }
    if (nan) { printf("  !! max_rel: %d/%zu NaN in output (kernel or harness bug)\n", nan, cnt); }
    return mx / denom;
}
int main(int argc, char** argv) {
    struct Shp { const char* name; int N, K; };
    // all 6 decode GEMM shapes (Qwen3.8-27B TP4 per-rank) + lm_head
    Shp shapes[] = {
        {"gate_up   8704x5120", 8704, 5120},
        {"down      5120x4352", 5120, 4352},
        {"in_qkvz   4096x5120", 4096, 5120},
        {"qkv       3584x5120", 3584, 5120},
        {"o         5120x1536", 5120, 1536},
        {"lm_head   62080x5120", 62080, 5120},
    };
    const int Ms[] = {2, 3, 4, 8}, REPS = 50;
    hipSetDevice(0);
    printf("=== small-M skinny GEMM (weight-stationary) gfx1030  [us/call, fp16 out, best P] ===\n");
    printf("%-20s %4s %12s %13s %8s %9s %10s\n", "shape", "M", "smallM(us)", "stackedM1(us)", "x-stack", "rel-err", "GB/s(W)");
    for (auto& s : shapes) {
        int N = s.N, K = s.K; double wbytes = (double)N*K*2;
        std::vector<float> Wf((size_t)N*K);
        srand(1234); for (auto& v : Wf) v = ((rand()%1000)/1000.0f - 0.5f) * 0.04f;
        _Float16* W = h2d_fp16(Wf.data(), (size_t)N*K);
        for (int m : Ms) {
            std::vector<float> xf((size_t)m*K);
            for (auto& v : xf) v = ((rand()%1000)/1000.0f - 0.5f) * 0.04f;
            std::vector<float> ref((size_t)m*N);
            for (int mi = 0; mi < m; ++mi)
                for (int ni = 0; ni < N; ++ni) { float a=0; for (int k=0;k<K;++k) a += xf[(size_t)mi*K+k]*Wf[(size_t)ni*K+k]; ref[(size_t)mi*N+ni]=a; }
            _Float16* X = h2d_fp16(xf.data(), (size_t)m*K);
            _Float16* out; hipMalloc(&out, (size_t)m*N*2);
            hipStream_t st; hipStreamCreate(&st);
            alu::ParamsM p; p.W=W; p.x=X; p.out=out; p.N=N; p.K=K; p.M=m;

            // autotune best P for small-M (compile-time P dispatch)
            int bestP=1; double best=1e30;
            for (int P : {1,2,4}) { if (K%P) continue; p.P=P;
                double t;
                if      (P==1) t=time_us(st, [&]{ alu::run_smallm<1>(m, p, st); }, REPS);
                else if (P==2) t=time_us(st, [&]{ alu::run_smallm<2>(m, p, st); }, REPS);
                else           t=time_us(st, [&]{ alu::run_smallm<4>(m, p, st); }, REPS);
                if (t<best){best=t;bestP=P;} }
            // correctness at bestP
            p.P=bestP;
            if      (bestP==1) alu::run_smallm<1>(m,p,st);
            else if (bestP==2) alu::run_smallm<2>(m,p,st);
            else               alu::run_smallm<4>(m,p,st);
            hipStreamSynchronize(st);
            double rel = max_rel(ref, out, (size_t)m*N);
            // DIAGNOSTIC: prove the aggregate (catch a false 0.0)
            if (N==8704 && m==2) {
                std::vector<_Float16> hh((size_t)m*N);
                hipMemcpy(hh.data(), out, (size_t)m*N*2, hipMemcpyDeviceToHost);
                printf("  [DIAG gate_up M=2] first 4 elements (kernel-upcast vs fp32-ref, exact diff):\n");
                int neq=0;
                for (size_t i=0;i<(size_t)m*N;++i) if (__half2float(hh[i]) != ref[i]) ++neq;
                for (int i=0;i<4;++i)
                    printf("    [%d] kernel=%.9g  ref=%.9g  diff=%.3g  out_fp16hex=0x%04x\n",
                           i, __half2float(hh[i]), ref[i], __half2float(hh[i])-ref[i],
                           (unsigned short)hh[i]);
                printf("    non-equal elements: %d / %zu\n", neq, (size_t)m*N);
            }
            // stacked M1 baseline: M calls of m1 (best P for m1)
            double m1best=1e30;
            for (int P : {1,2,4}) { if (K%P) continue; p.P=P;
                double t;
                if      (P==1) t=time_us(st, [&]{ for (int mm=0;mm<m;++mm){ alu::ParamsM q=p; q.out=(_Float16*)(out+(size_t)mm*N); q.x=(_Float16*)(X+(size_t)mm*K); alu::run_m1<1>(q,st);} }, REPS);
                else if (P==2) t=time_us(st, [&]{ for (int mm=0;mm<m;++mm){ alu::ParamsM q=p; q.out=(_Float16*)(out+(size_t)mm*N); q.x=(_Float16*)(X+(size_t)mm*K); alu::run_m1<2>(q,st);} }, REPS);
                else           t=time_us(st, [&]{ for (int mm=0;mm<m;++mm){ alu::ParamsM q=p; q.out=(_Float16*)(out+(size_t)mm*N); q.x=(_Float16*)(X+(size_t)mm*K); alu::run_m1<4>(q,st);} }, REPS);
                if (t<m1best){m1best=t;} }
            printf("%-20s %4d %12.2f %13.2f %7.2fx %8.1e %9.0f\n",
                   s.name, m, best, m1best, m1best/best, rel, wbytes/(best*1e-6)/1e9);
            hipFree(X); hipFree(out); hipStreamDestroy(st);
        }
        hipFree(W);
    }
    return 0;
}
#endif // SMALLM_NO_MAIN
