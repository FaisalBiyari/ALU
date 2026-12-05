// SPDX-License-Identifier: GPL-3.0-only
// alu_skinny_v2.hip — ALU-native skinny GEMM (M=1 decode dot out = x @ W^T),
// gfx1030. ORIGINAL design (not a port): one 32-wide wave per (row, k-slice);
// P-way in-block K-split (P in {1,2,4}); 16B coalesced W+x loads; fp32
// ACCUMULATE (accuracy preserved); P partials reduced in LDS; tail covers
// slice remainders bounded at the slice END. NO dependency on the host
// _rocm_C.
//
// v2 adds the missing piece the profile identified: FP16 OUTPUT.
//   - skinny_mm(W,x,P)      -> fp32 out  (0.9.2 behavior, kept for compat)
//   - skinny_mm16(W,x,P)    -> fp16 out  (kills the per-GEMM fp32->fp16 cast
//     tail that the profiler census showed costing ~2.5 ms/step, and serves
//     the lm_head shape [vocab/TP, hidden] which the sampler consumes in fp16)
// The kernel body is bit-identical to the verified 0.9.2 m1_ksplit except the
// final store, which writes _Float16 when out_f16 is set. fp32 accumulation
// stays, so fp16 output is at least as accurate as the reference stack's LLMM1 fp16 output.
#include <torch/extension.h>
#include "csrc/alu_native_checks.hpp"
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <unordered_map>
#include <mutex>
#include <cmath>

namespace alu {
constexpr int WAVE = 32, WDB = 8;
constexpr int LPE = 8, KSTEP = WAVE * LPE;   // 256 fp16 per wave-round

struct Params {
    const _Float16* W;   // [N,K] row-major
    const _Float16* x;   // [K]
    void* out;           // float* (out_f16=false) or _Float16* (out_f16=true)
    bool out_f16;
    int N, K, P;
};

template<int P>
__global__ void __launch_bounds__(256) m1_ksplit(Params p) {
    constexpr int RPB = WDB / P;
    __shared__ float part[32];               // P partials x RPB rows (P*RPB = 8 always)
    const int wave = threadIdx.x >> 5;       // 0..WDB-1
    const int lane = threadIdx.x & 31;
    const int r_in_b = wave / P;             // row within block
    const int s      = wave % P;             // k-slice
    const int n      = blockIdx.x * RPB + r_in_b;
    const bool active = n < p.N;
    const int K = p.K, ks = K / P;
    const int rounds = ks / KSTEP;
    const int rtail  = ks - rounds * KSTEP;
    const _Float16* base  = p.W + (size_t)(active ? n : 0)*K + s*ks + lane*LPE;
    const _Float16* xbase = p.x + s*ks + lane*LPE;
    float acc = 0.f;
    for (int r = 0; active && r < rounds; ++r) {
        const uint4 wv = reinterpret_cast<const uint4*>(base + (size_t)r*KSTEP)[0];
        const uint4 xv = reinterpret_cast<const uint4*>(xbase + (size_t)r*KSTEP)[0];
        const _Float16* wh = reinterpret_cast<const _Float16*>(&wv);
        const _Float16* xh = reinterpret_cast<const _Float16*>(&xv);
#pragma unroll
        for (int j=0;j<LPE;++j) acc += (float)wh[j] * (float)xh[j];
    }
    const int slice_end = (s+1)*ks < K ? (s+1)*ks : K;
    if (active && rtail > 0)
        for (int j=0;j<LPE;++j) {
            int c = s*ks + rounds*KSTEP + lane*LPE + j;
            if (c < slice_end) acc += (float)p.W[(size_t)n*K + c] * (float)p.x[c];
        }
#pragma unroll
    for (int m=16;m>0;m>>=1) acc += __shfl_xor_sync(0xffffffffffffffffull, acc, m);
    if (lane==0) part[r_in_b*P + s] = acc;
    __syncthreads();
    if (active && s == 0) {
        float a = (lane < P) ? part[r_in_b*P + lane] : 0.f;   // lanes>=P contribute 0
#pragma unroll
        for (int m=16;m>0;m>>=1) a += __shfl_xor_sync(0xffffffffffffffffull, a, m);
        if (lane==0) {
            if (p.out_f16) (( _Float16*)p.out)[n] = ( _Float16)a;   // v2: fp16 store
            else           (( float*)p.out)[n]   = a;
        }
    }
}

static inline void launch(Params p, hipStream_t stream) {
    if (p.P == 2)     hipLaunchKernelGGL(( m1_ksplit<2>), dim3((p.N+3)/4), dim3(WDB*WAVE), 0, stream, p);
    else if (p.P == 4)hipLaunchKernelGGL(( m1_ksplit<4>), dim3((p.N+1)/2), dim3(WDB*WAVE), 0, stream, p);
    else              hipLaunchKernelGGL(( m1_ksplit<1>), dim3((p.N+7)/8), dim3(WDB*WAVE), 0, stream, p);
}
} // namespace alu

namespace {
struct Key {
    long N, K; int device; bool f16;
    bool operator==(const Key& o) const {
        return N==o.N && K==o.K && device==o.device && f16==o.f16;
    }
};
struct KeyH {
    size_t operator()(const Key& k) const {
        size_t h=std::hash<long>()(k.N);
        for (long v : {k.K, (long)k.device, (long)k.f16})
            h ^= std::hash<long>()(v) + 0x9e3779b9u + (h<<6) + (h>>2);
        return h;
    }
};
static std::unordered_map<Key,int,KeyH> g_bestP;
static std::mutex g_mu;

static int pick_p(long N, long K, const at::Tensor& W, const at::Tensor& x,
                  at::Tensor& out, bool f16, hipStream_t st) {
    float best=1e30f; int bp=1;
    for (int p : {1,2,4}) {
        if (!alu_native::skinny_split_ok(K, p)) continue;
        alu::Params P; P.W=(const _Float16*)W.data_ptr(); P.x=(const _Float16*)x.data_ptr();
        P.out=out.data_ptr(); P.out_f16=f16; P.N=(int)N; P.K=(int)K; P.P=p;
        alu::launch(P, st);
        alu_native::launch_check("skinny warmup launch");
        alu_native::hip_check(hipStreamSynchronize(st), "skinny warmup sync");
        alu_native::Event a,b;
        alu_native::hip_check(hipEventRecord(a.get(), st), "skinny event record");
        for (int i=0;i<20;i++) {
            alu::launch(P, st);
            alu_native::launch_check("skinny tuning launch");
        }
        alu_native::hip_check(hipEventRecord(b.get(), st), "skinny event record");
        alu_native::hip_check(hipEventSynchronize(b.get()), "skinny event sync");
        float ms = 0.f;
        alu_native::hip_check(hipEventElapsedTime(&ms,a.get(),b.get()), "skinny elapsed time");
        float dt=ms*1e3f/20;
        a.close(); b.close();
        if (dt<best){best=dt;bp=p;}
    }
    return bp;
}

at::Tensor skinny_impl(at::Tensor W, at::Tensor x, int64_t P, bool f16, bool tune=false) {
    alu_native::packed(W, W, at::kHalf, "W");
    alu_native::packed(x, W, at::kHalf, "x");
    TORCH_CHECK(W.dim()==2 && x.dim()==1, "skinny expects W[N,K], x[K]");
    const long N=W.size(0), K=W.size(1);
    alu_native::dim(N, "N"); alu_native::dim(K, "K");
    TORCH_CHECK(x.size(0)==K && K%8==0, "skinny K must match and be a multiple of 8");
    TORCH_CHECK(P <= 0 || alu_native::skinny_split_ok(K, P), "invalid skinny split");
    c10::DeviceGuard guard(W.device());
    auto out = at::empty({N}, W.options().dtype(f16 ? at::kHalf : at::kFloat));
    auto stream = at::cuda::getCurrentCUDAStream((c10::DeviceIndex)at::cuda::current_device()).stream();
    int useP = P <= 0 ? 0 : static_cast<int>(P);
    if (useP <= 0) {
        const Key key{N,K,W.get_device(),f16};
        {
            std::lock_guard<std::mutex> lk(g_mu);
            const auto it=g_bestP.find(key);
            if (it!=g_bestP.end()) useP=it->second;
        }
        if (useP<=0) {
            // Cold dispatch NEVER times kernels. A capture-time heuristic
            // must not poison the measured per-device cache.
            useP=N>=4096 ? 1 : (N>=2048 ? 2 : 4);
            while (!alu_native::skinny_split_ok(K,useP)) useP/=2;
            if (tune) {
                hipStreamCaptureStatus status=hipStreamCaptureStatusNone;
                alu_native::hip_check(hipStreamIsCapturing(stream,&status), "skinny tune capture status");
                TORCH_CHECK(status==hipStreamCaptureStatusNone,
                            "skinny tuning requires an explicit non-capturing warmup");
                // Timing outside the map lock; only scalar plans are shared.
                const int measured=pick_p(N,K,W,x,out,f16,stream);
                std::lock_guard<std::mutex> lk(g_mu);
                if (g_bestP.size() >= 4096) g_bestP.clear();
                useP=g_bestP.emplace(key,measured).first->second;
            }
        }
    }
    alu::Params pp; pp.W=(const _Float16*)W.data_ptr(); pp.x=(const _Float16*)x.data_ptr();
    pp.out=out.data_ptr(); pp.out_f16=f16; pp.N=(int)N; pp.K=(int)K; pp.P=useP;
    alu::launch(pp, stream);
    alu_native::launch_check("skinny launch");
    return out;
}
} // anon

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("skinny_mm", [](at::Tensor W, at::Tensor x, int64_t P){ return skinny_impl(W,x,P,false); },
          "ALU-native M=1 skinny GEMM: out=x@W^T (W[N,K] fp16, x[K] fp16, out[N] fp32). P<=0 uses warmup cache or capture-safe heuristic.",
          py::arg("W"), py::arg("x"), py::arg("P") = -1);
    m.def("skinny_mm16", [](at::Tensor W, at::Tensor x, int64_t P){ return skinny_impl(W,x,P,true); },
          "ALU-native M=1 skinny GEMM, FP16 out: out=x@W^T (out[N] fp16). fp32-accum internally; "
          "kills the fp32->fp16 cast tail. P<=0 uses warmup cache or capture-safe heuristic.",
          py::arg("W"), py::arg("x"), py::arg("P") = -1);
    m.def("skinny_tune", [](at::Tensor W, at::Tensor x, bool f16){
        return skinny_impl(W,x,-1,f16,true);
    }, py::arg("W"),py::arg("x"),py::arg("f16")=true,
       "Explicit warmup-only timing; caller must exclude concurrent graph capture");
    m.attr("SKINNY_TUNING_ABI") = 1;
    m.attr("__version__") = "0.9.2";
}
