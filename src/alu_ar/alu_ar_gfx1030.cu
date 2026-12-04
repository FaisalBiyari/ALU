// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// ALU_AR — from-scratch All-Reduce / Quick-Reduce for AMD gfx1030 (RDNA2)
// ALU Platform kernel (genuine from-scratch, ALU_AR_* labels).
//
// P2P-coherence recipe — matched to the proven-working model on this IFLB/IFB
// hardware (W6800X-Duo, 4-GPU XGMI ring; verified against the reference stack's working path):
//   * Comm buffer allocated hipDeviceMallocUncached  -> no L1/L2, so P2P is
//     coherent WITHOUT cache-bypass intrinsics. (This is the load-bearing piece:
//     a plain hipMalloc buffer is cached -> peer flag writes go stale -> hang.)
//   * DATA moves via llvm.amdgcn.raw.buffer.load/store.v4i32 (cache-free, the
//     gfx1030 0x31027000 descriptor) — the fast coherent data path.
//   * FLAGS move via C11 __atomic_store_n(RELEASE) / __atomic_load_n(RELAXED)
//     on the uncached buffer (coherent, because the buffer is uncached).
//   * START barrier (wait for all peers' data) AND END barrier (no rank
//     overwrites the shared recv buffer for the next call while a peer is still
//     reading it this call). Both are required for a shared-buffer one-shot.
//   * Device-sequence counter (in the device buffer, re-executes in the graph)
//     makes the handshake CUDA-graph-capture-safe: each replay uses a fresh flag
//     value, so the spin waits for the new value (a host-baked seq would re-pass
//     on replay 2 and race). This is the "CUDA graph capture workaround".
//
// Topology = 1-phase all-to-all PUSH one-shot (my design; the reference stack uses 2-phase):
//   per-rank uncached IPC buffer:
//     [ recv : W*MAX_N uint16 ]  slot j = rank j's data (PUSHed by rank j)
//     [ start: W uint32 ]        start[t] = peer t's data-arrived (peer writes, I spin local)
//     [ end  : W uint32 ]        end[t]   = peer t's read-done   (peer writes, I spin local)
//     [ seq  : 1 uint32 ]        device sequence counter
//   kernel (1 CTA):
//     1) PUSH my input into every rank's recv[rank]  (raw store; self=local)
//     2) flag = ++seq (device)
//     3) START: RELEASE-store peer[t].start[rank]=flag (t<W); spin own start[t]==flag
//     4) reduce: out[i] = sum_j recv[j*MAX_N + i]  (raw LOAD)
//     5) END  : RELEASE-store peer[t].end[rank]=flag (t<W); spin own end[t]==flag
// fp16 native on gfx1030 (the model dtype; bf16 is emulated/slow) — bf16 kept
// only for ABI completeness, NOT the perf path.
// ============================================================================
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>
#include <optional>
using fptr_t = int64_t;
#define ALU_AR_CHECK(expr, msg) do { \
    hipError_t _e=(expr); \
    if (_e!=hipSuccess) \
        throw std::runtime_error(std::string("ALU_AR: ")+(msg)+std::string(": ")+hipGetErrorString(_e)); \
} while(0)

namespace alu_ar {

static constexpr int   kMaxWorld = 8;
static constexpr int   MAX_N     = 200000;   // half elements (~400KB) > 320KB boundary
static constexpr int   KTHREADS  = 256;
static constexpr size_t OFF_RECV = 0;
static constexpr size_t RECV_BYTES = sizeof(uint16_t) * (size_t)kMaxWorld * MAX_N;
static constexpr size_t OFF_START  = RECV_BYTES;
static constexpr size_t OFF_END    = OFF_START + sizeof(uint32_t) * kMaxWorld;
static constexpr size_t OFF_SEQ    = OFF_END   + sizeof(uint32_t) * kMaxWorld;
static constexpr size_t TOTAL_BUF  = OFF_SEQ   + sizeof(uint32_t);

static constexpr uint32_t K_AUX =
#if defined(__gfx1030__)
    0x31027000u
#else
    0x00020000u
#endif
;

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
__device__ __forceinline__ static int32x4_t buffer_load_dwordx4(
    int32x4_t srsrc, int32_t voffset, int32_t soffset, int32_t aux)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");
__device__ __forceinline__ static void buffer_store_dwordx4(
    int32x4_t data, int32x4_t srsrc, int32_t voffset, int32_t soffset, int32_t aux)
    __asm("llvm.amdgcn.raw.buffer.store.v4i32");
union BufferResource {
    int32x4_t descriptor;
    struct { void* address; uint32_t range; uint32_t config; } _s;
    __device__ BufferResource(const void* p, uint32_t range_bytes) {
        uintptr_t a = (uintptr_t)p;
        descriptor[0] = (int32_t)(a & 0xFFFFFFFFu);
        descriptor[1] = (int32_t)((a >> 32) & 0xFFFFu);
        descriptor[2] = (int32_t)(range_bytes);
        descriptor[3] = (int32_t)K_AUX;
    }
};

__device__ __forceinline__ void ar_store4(uint16_t* p, const uint16_t* src, int i) {
    // group i = 16B = halves 8i..8i+7 (destination byte 16i). Source must read
    // the SAME 8 halves: 8i..8i+7 (NOT 2i..2i+7 — that was the shift bug).
    int32x4_t d;
    d[0] = (int32_t)(src[8*i+0] | ((uint32_t)src[8*i+1] <<16));
    d[1] = (int32_t)(src[8*i+2] | ((uint32_t)src[8*i+3] <<16));
    d[2] = (int32_t)(src[8*i+4] | ((uint32_t)src[8*i+5] <<16));
    d[3] = (int32_t)(src[8*i+6] | ((uint32_t)src[8*i+7] <<16));
    int32x4_t r = BufferResource(p, (uint32_t)RECV_BYTES).descriptor;
    buffer_store_dwordx4(d, r, (i*8)*2, 0, 0);
}

template <typename T> struct Cvt;
template <> struct Cvt<__half> {
    __device__ __forceinline__ static uint16_t to_bits(float f){ return __half_as_ushort(__float2half(f)); }
    __device__ __forceinline__ static float    from_bits(uint16_t b){ return __half2float(__ushort_as_half(b)); }
};
template <> struct Cvt<__hip_bfloat16> {
    __device__ __forceinline__ static uint16_t to_bits(float f){ return __bfloat16_as_ushort(__float2bfloat16(f)); }
    __device__ __forceinline__ static float    from_bits(uint16_t b){ return __bfloat162float(__ushort_as_bfloat16(b)); }
};

// d_base[j] = rank j's buffer base (peer-mapped). 1 CTA. W = world (runtime).
template <typename T>
__global__ void ALU_AR_run(
    const uint16_t* __restrict__ in,
    uint16_t*       __restrict__ out,
    uint16_t**      __restrict__ d_base,
    uint32_t*       __restrict__ diag,
    int N, int W, int rank)
{
    uint8_t*  self_base  = (uint8_t*)d_base[rank];
    uint16_t* self_recv  = (uint16_t*)(self_base + OFF_RECV);
    uint32_t* self_start = (uint32_t*)(self_base + OFF_START);
    uint32_t* self_end   = (uint32_t*)(self_base + OFF_END);
    uint32_t* self_seq   = (uint32_t*)(self_base + OFF_SEQ);

    int NW = N >> 3;
    // 1) PUSH my input into every rank's recv[rank] (raw store; self=local)
    for (int j = 0; j < W; ++j) {
        uint16_t* dst = self_recv + (size_t)rank*MAX_N;   // NOTE: self_recv is MY recv
        // push to PEER j's recv slot rank:
        dst = (uint16_t*)((uint8_t*)d_base[j] + OFF_RECV) + (size_t)rank*MAX_N;
        for (int g = threadIdx.x; g < NW; g += blockDim.x)
            ar_store4(dst, in, g);
        for (int i = NW*8 + threadIdx.x; i < N; i += blockDim.x)
            dst[i] = in[i];   // tail (small)
    }
    __syncthreads();

    // 2) flag from device seq (graph-replay-safe: re-executes in the graph)
    __shared__ uint32_t s_flag;
    if (threadIdx.x == 0) s_flag = *self_seq + 1;
    __syncthreads();
    uint32_t flag = s_flag;

    // FLUSH (per-thread, then grid-wide): every thread's own raw-buffer DATA
    // stores must be globally visible BEFORE the flags publish. __syncthreads
    // alone does not flush stores, and one thread's fence does not cover the
    // others' — so ALL threads fence here (each flushes its own outstanding
    // stores system-wide), then a grid-wide sync.
    __threadfence_system();
    __syncthreads();
    __threadfence_system();

    // 3) START barrier: publish to peer t's start[rank], spin on own start[t]
    if (threadIdx.x < W)
        __atomic_store_n((uint32_t*)((uint8_t*)d_base[threadIdx.x] + OFF_START) + rank,
                         flag, __ATOMIC_RELEASE);
    __syncthreads();
    if (threadIdx.x < W) {
        long sp = 0;
        uint32_t* mine = &self_start[threadIdx.x];
        while (__atomic_load_n(mine, __ATOMIC_RELAXED) != flag) {
            if (++sp > 400000000LL) {
                if (diag) { diag[0]=1; diag[1]=rank; diag[2]=threadIdx.x; diag[3]=flag;
                            diag[4]=__atomic_load_n(mine,__ATOMIC_RELAXED); diag[5]=1; }
                return;
            }
        }
    }
    __syncthreads();
    __threadfence_system();   // peer's data (ordered before its flag) now visible to my loads

    // 4) reduce: out[i] = sum_j recv[j*MAX_N + i]  (raw LOAD, cache-free)
    float acc[8];
    for (int g = threadIdx.x; g < NW; g += blockDim.x) {
        #pragma unroll
        for (int k=0;k<8;k++) acc[k]=0.f;
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            const uint16_t* src = self_recv + (size_t)j*MAX_N;
            int32x4_t r = BufferResource(src, (uint32_t)RECV_BYTES).descriptor;
            int32x4_t d = buffer_load_dwordx4(r, (g*8)*2, 0, 0);
            acc[0]+=Cvt<T>::from_bits((uint16_t)(d[0]&0xFFFF)); acc[1]+=Cvt<T>::from_bits((uint16_t)(d[0]>>16));
            acc[2]+=Cvt<T>::from_bits((uint16_t)(d[1]&0xFFFF)); acc[3]+=Cvt<T>::from_bits((uint16_t)(d[1]>>16));
            acc[4]+=Cvt<T>::from_bits((uint16_t)(d[2]&0xFFFF)); acc[5]+=Cvt<T>::from_bits((uint16_t)(d[2]>>16));
            acc[6]+=Cvt<T>::from_bits((uint16_t)(d[3]&0xFFFF)); acc[7]+=Cvt<T>::from_bits((uint16_t)(d[3]>>16));
        }
        #pragma unroll
        for (int k=0;k<8;k++) out[g*8+k] = Cvt<T>::to_bits(acc[k]);
    }
    for (int i = NW*8 + threadIdx.x; i < N; i += blockDim.x) {
        float a = 0.f;
        for (int j = 0; j < W; ++j) a += Cvt<T>::from_bits(self_recv[(size_t)j*MAX_N + i]);
        out[i] = Cvt<T>::to_bits(a);
    }
    __syncthreads();
    __threadfence_system();   // per-thread: my out writes + recv reads ordered
    __syncthreads();
    __threadfence_system();

    // 5) END barrier: no rank overwrites recv next call until all done reading.
    if (threadIdx.x < W)
        __atomic_store_n((uint32_t*)((uint8_t*)d_base[threadIdx.x] + OFF_END) + rank,
                         flag, __ATOMIC_RELEASE);
    __syncthreads();
    if (threadIdx.x < W) {
        long sp = 0;
        uint32_t* mine = &self_end[threadIdx.x];
        while (__atomic_load_n(mine, __ATOMIC_RELAXED) != flag) {
            if (++sp > 400000000LL) {
                if (diag) { diag[0]=2; diag[1]=rank; diag[2]=threadIdx.x; diag[3]=flag;
                            diag[4]=__atomic_load_n(mine,__ATOMIC_RELAXED); diag[5]=1; }
                return;
            }
        }
    }
    __syncthreads();
    __threadfence_system();
    if (threadIdx.x == 0) *self_seq = flag;   // persist device counter
}

struct AluArComms {
    int rank=0, world=1; int64_t max_size=0;
    uint8_t* local_buf=nullptr; void* peer_buf[kMaxWorld]={0};
    uint16_t** d_base=nullptr; uint32_t* dbg_buf=nullptr;
    void init(int ws, int rk, std::optional<int64_t> qr_max_size){
        world=ws; rank=rk;
        if (world>kMaxWorld || world==6 || (world%2!=0)) throw std::invalid_argument("ALU_AR: unsupported world size");
        max_size = qr_max_size.has_value()? qr_max_size.value() : (int64_t(1)<<31);
        ALU_AR_CHECK(hipSetDevice(rank),"hipSetDevice"); hipGetDevice(&rank);
        // the reference stack's exact allocation: uncached -> P2P coherent without bypass intrinsics.
        ALU_AR_CHECK(hipExtMallocWithFlags((void**)&local_buf, (size_t)TOTAL_BUF, hipDeviceMallocUncached),"hipExtMallocWithFlags(uncached)");
        ALU_AR_CHECK(hipMemset(local_buf,0,(size_t)TOTAL_BUF),"hipMemset");
    }
    hipIpcMemHandle_t get_handle() const { hipIpcMemHandle_t h; ALU_AR_CHECK(hipIpcGetMemHandle(&h,local_buf),"hipIpcGetMemHandle"); return h; }
    void open_ipc_handles(const std::vector<hipIpcMemHandle_t>& hs){
        for(int i=0;i<world;i++){ if(i==rank){peer_buf[i]=(void*)local_buf;continue;}
            hipError_t e=hipIpcOpenMemHandle(&peer_buf[i],hs[i],hipIpcMemLazyEnablePeerAccess);
            if(e!=hipSuccess) throw std::runtime_error("ALU_AR hipIpcOpenMemHandle[" + std::to_string(i) + "]: "+hipGetErrorString(e)); }
        std::vector<uint16_t*> hb(world); for(int j=0;j<world;j++) hb[j]=(uint16_t*)peer_buf[j];
        ALU_AR_CHECK(hipMalloc(&d_base,sizeof(uint16_t*)*world),"hipMalloc d_base");
        ALU_AR_CHECK(hipMemcpyAsync(d_base,hb.data(),sizeof(uint16_t*)*world,hipMemcpyHostToDevice,0),"memcpy d_base");
        ALU_AR_CHECK(hipStreamSynchronize(0),"open sync");
        ALU_AR_CHECK(hipMalloc(&dbg_buf,6*sizeof(uint32_t)),"hipMalloc dbg"); ALU_AR_CHECK(hipMemset(dbg_buf,0,6*sizeof(uint32_t)),"memset dbg");
    }
    void destroy(){ for(int i=0;i<world;i++){ if(i==rank)continue; if(peer_buf[i]){hipIpcCloseMemHandle(peer_buf[i]);peer_buf[i]=nullptr;} }
        if(d_base){hipFree(d_base);d_base=nullptr;} if(dbg_buf){hipFree(dbg_buf);dbg_buf=nullptr;} if(local_buf){hipFree(local_buf);local_buf=nullptr;} }
    void allreduce(const void* in, void* out, int64_t numel, bool is_bf16, hipStream_t s){
        if(numel>MAX_N) throw std::runtime_error("ALU_AR: numel exceeds buffer (use RCCL path)");
        if(!d_base) throw std::runtime_error("ALU_AR: not initialized (open_ipc_handles)");
        dim3 block(KTHREADS);
        if(is_bf16) ALU_AR_run<__hip_bfloat16><<<1,block,0,s>>>((uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,world,rank);
        else        ALU_AR_run<__half><<<1,block,0,s>>>((uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,world,rank);
        ALU_AR_CHECK(hipGetLastError(),"kernel launch");
    }
};
} // namespace alu_ar

static alu_ar::AluArComms* fp(fptr_t p){ return reinterpret_cast<alu_ar::AluArComms*>(p); }
fptr_t init_custom_qr(int64_t rank, int64_t world, std::optional<int64_t> qr_max_size){ auto* c=new alu_ar::AluArComms(); c->init((int)world,(int)rank,qr_max_size); return (fptr_t)c; }
void qr_destroy(fptr_t p){ auto* c=fp(p); if(c){c->destroy();delete c;} }
torch::Tensor qr_get_handle(fptr_t p){ auto* c=fp(p); hipIpcMemHandle_t h=c->get_handle();
    auto t=torch::empty({(int64_t)sizeof(hipIpcMemHandle_t)},torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    std::memcpy(t.data_ptr(),&h,sizeof(hipIpcMemHandle_t)); return t; }
void qr_open_handles(fptr_t p, const std::vector<torch::Tensor>& hs){ auto* c=fp(p); std::vector<hipIpcMemHandle_t> v;
    for(auto& h:hs){ hipIpcMemHandle_t hh; std::memcpy(&hh,h.data_ptr(),sizeof(hipIpcMemHandle_t)); v.push_back(hh);} c->open_ipc_handles(v); }
void qr_all_reduce(fptr_t p, torch::Tensor& in, torch::Tensor& out, int64_t quant, bool cast, int64_t stream=0){
    auto* c=fp(p);
    if(in.scalar_type()!=out.scalar_type()) throw std::runtime_error("ALU_AR: dtype mismatch");
    if(in.numel()!=out.numel()) throw std::runtime_error("ALU_AR: numel mismatch");
    // quant: ONLY the FP regime (0) exists here. Refuse lossy regimes LOUDLY
    // (never run INT8/INT6/INT4/INT3 silently — wheel policy).
    if(quant!=0) throw std::runtime_error("ALU_AR: only FP (quant=0) supported; got regime "
                                           +std::to_string((int)quant) + " — refusing lossy AR");
    auto st = in.scalar_type();
    bool is_bf16=(st==torch::ScalarType::BFloat16); bool is_fp16=(st==torch::ScalarType::Half);
    if(!is_bf16&&!is_fp16) throw std::runtime_error("ALU_AR: fp16/bf16 only");
    // stream: the wheel calls the 5-arg form (stream=0) -> use the CURRENT CUDA
    // stream (graph-capture-safe; stream 0 would break CUDA graph capture).
    // bf16: decode via bit ops (bf16 = upper 16 bits of fp32) + fp32 accumulate —
    // NEVER emulated bf16 compute (gfx1030 emulates bf16 math, extremely slow).
    hipStream_t s = stream ? (hipStream_t)stream
                           : (hipStream_t)c10::cuda::getCurrentCUDAStream().stream();
    c->allreduce(in.data_ptr(),out.data_ptr(),out.numel(),is_bf16,s); }
int64_t qr_max_size(){ return (int64_t(1)<<31); }
// diagnostic: return a CPU copy of one rank's recv buffer (j-th slot, n halves)
torch::Tensor qr_bufview(fptr_t p, int64_t j, int64_t n){
    auto* c=fp(p);
    uint8_t* base = (uint8_t*)c->local_buf;
    uint16_t* slot = (uint16_t*)(base + c->world*0) ; // recv base = 0
    slot = (uint16_t*)base + (size_t)j*200000;
    auto t = torch::empty({n}, torch::TensorOptions().dtype(torch::kUInt16).device(torch::kCPU));
    hipStream_t s0=0;
    hipMemcpyAsync(t.data_ptr(), slot, (size_t)n*2, hipMemcpyDeviceToHost, s0);
    hipStreamSynchronize(s0);
    return t;
}
std::vector<int64_t> qr_diag(fptr_t p){ auto* c=fp(p); std::vector<uint32_t> h(6,0);
    if(c&&c->dbg_buf) hipMemcpy(h.data(),c->dbg_buf,6*sizeof(uint32_t),hipMemcpyDeviceToHost);
    return {(int64_t)h[0],(int64_t)h[1],(int64_t)h[2],(int64_t)h[3],(int64_t)h[4],(int64_t)h[5]}; }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("init_custom_qr",&init_custom_qr); m.def("qr_destroy",&qr_destroy);
    m.def("qr_get_handle",&qr_get_handle); m.def("qr_open_handles",&qr_open_handles);
    m.def("qr_all_reduce",&qr_all_reduce,py::arg("ptr"),py::arg("in"),py::arg("out"),py::arg("quant"),py::arg("cast"),py::arg("stream")=0); m.def("qr_max_size",&qr_max_size);
    m.def("qr_diag",&qr_diag); m.def("qr_bufview",&qr_bufview); m.def("ALU_AR_VERSION",[]{return "0.9.12";});
}
