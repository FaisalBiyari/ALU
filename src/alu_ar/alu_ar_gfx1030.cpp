// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// ALU_AR — from-scratch All-Reduce / Quick-Reduce for AMD gfx1030 (RDNA2)
// ALU Platform kernel. Genuine from-scratch 1-phase all-to-all PUSH one-shot,
// built on the gfx1030/IFLB-coherent primitives VERIFIED on this hardware
// (W6800X-Duo IFLB clique, full bidir P2P):
//   * P2P + local data: llvm.amdgcn.raw.buffer.load/store.v4i32 with the
//     gfx1030 BufferResource descriptor 0x31027000 (cache-free -> coherent).
//     (Plain L1/L2-cached global loads/stores are NOT coherent to peer VRAM on
//     this IFLB/IFB path — the root cause of the earlier deadlocks.)
//   * Flag handshake: C11 __atomic_store_n(RELEASE) / __atomic_load_n(RELAXED)
//     (the proven device-scope pattern), local-spin on own buffer (1:1 link).
//   * Device-sequence counter (re-executes in the graph) makes the handshake
//     CUDA-graph-capture-safe: each replay uses a fresh flag value.
//
// Per-rank static hipIpc buffer (allocated once, never captured):
//   [ recv : W*MAX_N uint16 ]   slot j = rank j's data (PUSHed by rank j)
//   [ start: W uint32 ]         start[t] written by peer t (PUSH), I spin local
//   [ seq  : 1 uint32 ]         device sequence counter
// kernel (1 CTA): 1) PUSH input->every rank's recv[rank] (raw store, self=local)
//   2) flag=++seq (device)  3) RELEASE-store peer[t].start[rank]=flag (t<W)
//   4) spin RELAXED-load self.start[t]==flag (t<W, local)  5) out=sum_j recv[j]
// fp16 native on gfx1030 (model dtype); bf16 emulated (slow) -> bf16 kept only
// for ABI completeness, NOT the perf path.
// ============================================================================
#include <torch/extension.h>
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
static constexpr size_t OFF_RECV  = 0;
static constexpr size_t OFF_START = sizeof(uint16_t)*(size_t)kMaxWorld*MAX_N;
static constexpr size_t OFF_SEQ   = OFF_START + sizeof(uint32_t)*kMaxWorld;
static constexpr uint32_t TOTAL_BUF_BYTES = (uint32_t)(OFF_SEQ + sizeof(uint32_t));

// gfx1030 validated buffer-resource config (cache-free).
static constexpr uint32_t K_AUX =
#if defined(__gfx1030__)
    0x31027000u
#else
    0x00020000u
#endif
;

// ---- raw-buffer primitives (the coherent P2P data path) --------------------
struct alignas(16) int32x4_t { int32_t x,y,z,w; };
__device__ __forceinline__ static int32x4_t buffer_load_dwordx4(
    int32x4_t srsrc, int32_t voffset, int32_t soffset, int32_t aux)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");
__device__ __forceinline__ static void buffer_store_dwordx4(
    int32x4_t data, int32x4_t srsrc, int32_t voffset, int32_t soffset, int32_t aux)
    __asm("llvm.amdgcn.raw.buffer.store.v4i32");

// BufferResource: exact gfx1030 descriptor layout (matches the reference stack).
union BufferResource {
    int32x4_t descriptor;
    struct { void* address; uint32_t range; uint32_t config; } _s;
    __device__ BufferResource(const void* p, uint32_t range_bytes) {
        uintptr_t a = (uintptr_t)p;
        descriptor.x = (int32_t)(a & 0xFFFFFFFFu);          // low32(addr)
        descriptor.y = (int32_t)((a >> 32) & 0xFFFFu);      // high (48b addr|16b stride)
        descriptor.z = (int32_t)(range_bytes);
        descriptor.w = (int32_t)K_AUX;
    }
};

// store 8 halves (16B) into dst at 8-half group i
__device__ __forceinline__ void ar_store4(uint16_t* p, const uint16_t* src, int i) {
    int32x4_t d;
    d.x = (int32_t)(src[2*i]   | ((uint32_t)src[2*i+1]   <<16));
    d.y = (int32_t)(src[2*i+2] | ((uint32_t)src[2*i+3]   <<16));
    d.z = (int32_t)(src[2*i+4] | ((uint32_t)src[2*i+5]   <<16));
    d.w = (int32_t)(src[2*i+6] | ((uint32_t)src[2*i+7]   <<16));
    int32x4_t r = BufferResource(p, TOTAL_BUF_BYTES).descriptor;
    buffer_store_dwordx4(d, r, (i*8)*2, 0, K_AUX);
}

template <typename T>
__device__ __forceinline__ uint16_t T_to_bits(float f){ T t=(T)f;
    if constexpr(std::is_same_v<T,__half>) return __half_as_ushort(t); else return __bfloat16_as_ushort(t);}
template <typename T>
__device__ __forceinline__ float bits_to_float(uint16_t b){
    if constexpr(std::is_same_v<T,__half>) return (float)__ushort_as_half(b); else return (float)__ushort_as_bfloat16(b);}

// d_base[j] = rank j's buffer base (peer-mapped). 1 CTA.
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
    uint32_t* self_seq   = (uint32_t*)(self_base + OFF_SEQ);

    int NW = N >> 3;   // v4i32 groups of 8 halves
    // 1) PUSH my input to every rank's recv[rank] (raw store; self=local)
    for (int j = 0; j < W; ++j) {
        uint16_t* dst = (uint16_t*)((uint8_t*)d_base[j] + OFF_RECV) + (size_t)rank*MAX_N;
        for (int g = threadIdx.x; g < NW; g += blockDim.x)
            ar_store4(dst, in, g);
        for (int i = NW*8 + threadIdx.x; i < N; i += blockDim.x)
            dst[i] = in[i];   // tail (scalar, small)
    }
    __syncthreads();

    // 2) flag from device seq (graph-replay-safe)
    __shared__ uint32_t s_flag;
    if (threadIdx.x == 0) s_flag = *self_seq + 1;
    __syncthreads();
    uint32_t flag = s_flag;

    // 3) RELEASE-store flag to each peer's start[rank]
    if (threadIdx.x < W) {
        uint32_t* peer_start = (uint32_t*)((uint8_t*)d_base[threadIdx.x] + OFF_START) + rank;
        __atomic_store_n(peer_start, flag, __ATOMIC_RELEASE);
    }
    __syncthreads();
    // 4) spin on OWN start[t] (local RELAXED) — 1:1 per link, bounded + diag
    if (threadIdx.x < W) {
        long sp = 0;
        while (__atomic_load_n(&self_start[threadIdx.x], __ATOMIC_RELAXED) != flag) {
            if (++sp > 200000000) {
                if (diag) { diag[0]=1; diag[1]=rank; diag[2]=threadIdx.x; diag[3]=flag;
                            diag[4]=(uint32_t)__atomic_load_n(&self_start[threadIdx.x],__ATOMIC_RELAXED); diag[5]=1; }
                return;
            }
        }
    }
    __syncthreads();

    // 5) reduce: out[i] = sum_j recv[j*MAX_N + i]  (raw LOAD, cache-free)
    float acc[8];
    for (int g = threadIdx.x; g < NW; g += blockDim.x) {
        #pragma unroll
        for (int k=0;k<8;k++) acc[k]=0.f;
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            const uint16_t* src = self_recv + (size_t)j*MAX_N;
            int32x4_t r = BufferResource(src, TOTAL_BUF_BYTES).descriptor;
            int32x4_t d = buffer_load_dwordx4(r, (g*8)*2, 0, K_AUX);
            acc[0]+=bits_to_float<T>((uint16_t)(d.x&0xFFFF)); acc[1]+=bits_to_float<T>((uint16_t)(d.x>>16));
            acc[2]+=bits_to_float<T>((uint16_t)(d.y&0xFFFF)); acc[3]+=bits_to_float<T>((uint16_t)(d.y>>16));
            acc[4]+=bits_to_float<T>((uint16_t)(d.z&0xFFFF)); acc[5]+=bits_to_float<T>((uint16_t)(d.z>>16));
            acc[6]+=bits_to_float<T>((uint16_t)(d.w&0xFFFF)); acc[7]+=bits_to_float<T>((uint16_t)(d.w>>16));
        }
        #pragma unroll
        for (int k=0;k<8;k++) out[g*8+k] = T_to_bits<T>(acc[k]);
    }
    for (int i = NW*8 + threadIdx.x; i < N; i += blockDim.x) {
        float a = 0.f;
        for (int j = 0; j < W; ++j) a += (float)(T)self_recv[(size_t)j*MAX_N + i];
        out[i] = T_to_bits<T>(a);
    }
    __syncthreads();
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
        size_t bytes = OFF_SEQ + sizeof(uint32_t);
        ALU_AR_CHECK(hipMalloc(&local_buf,bytes),"hipMalloc"); ALU_AR_CHECK(hipMemset(local_buf,0,bytes),"hipMemset");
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
    bool is_bf16=(out.scalar_type()==torch::ScalarType::BFloat16); bool is_fp16=(out.scalar_type()==torch::ScalarType::Half);
    if(!is_bf16&&!is_fp16) throw std::runtime_error("ALU_AR: fp16/bf16 only");
    c->allreduce(in.data_ptr(),out.data_ptr(),out.numel(),is_bf16&&!cast,(hipStream_t)stream); }
int64_t qr_max_size(){ return (int64_t(1)<<31); }
std::vector<int64_t> qr_diag(fptr_t p){ auto* c=fp(p); std::vector<uint32_t> h(6,0);
    if(c&&c->dbg_buf) hipMemcpy(h.data(),c->dbg_buf,6*sizeof(uint32_t),hipMemcpyDeviceToHost);
    return {(int64_t)h[0],(int64_t)h[1],(int64_t)h[2],(int64_t)h[3],(int64_t)h[4],(int64_t)h[5]}; }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("init_custom_qr",&init_custom_qr); m.def("qr_destroy",&qr_destroy);
    m.def("qr_get_handle",&qr_get_handle); m.def("qr_open_handles",&qr_open_handles);
    m.def("qr_all_reduce",&qr_all_reduce); m.def("qr_max_size",&qr_max_size);
    m.def("qr_diag",&qr_diag); m.def("ALU_AR_VERSION",[]{return "0.9.12";});
}
