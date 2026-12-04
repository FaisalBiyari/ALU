// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// ALU_AR v2 — from-scratch All-Reduce / Quick-Reduce for AMD gfx1030 (RDNA2)
// ALU Platform kernel (genuine from-scratch, ALU_AR_* labels).
//
// v1 (single workgroup) was latency-bound at mid/large sizes: 256 threads
// cannot hide IFLB remote-load latency at N >= 16384. v2 scales the work:
// MULTIPLE workgroups, each owning a contiguous element tile, each
// self-synchronizing with the PEER's matching workgroup through a PER-BLOCK
// flag region in the IPC buffer. No grid barrier, no cross-block dependency:
// block b of rank r only ever talks to block b of the peers.
//
// Per-block tile = 8*KTHREADS*GSTRIDE elements; block b covers
//   [b*TILE_E, min((b+1)*TILE_E, N))
// grid = min(LAUNCH_MAX, divceil(N, TILE_E))
//
// Buffer per rank (hipExtMallocWithFlags UNCACHED — the load-bearing piece:
// an uncached buffer is P2P-coherent on this IFLB path for the flags WITHOUT
// cache-bypass intrinsics; data still uses raw buffer intrinsics for speed):
//   [ recv  : W*MAX_N uint16 ]        slot j = rank j's data (PUSHed)
//   [ dflag : MAX_BLK*W uint32 ]      dflag[b][t] = "rank t's data for block b arrived"
//   [ eflag : MAX_BLK*W uint32 ]      eflag[b][t] = "rank t's block b READ-DONE"
//   [ seq   : 1 uint32 ]              device sequence counter (graph-replay)
//
// Kernel per block b (256 threads):
//   1) PUSH my input[tile] into every peer's recv[rank][tile] (raw stores,
//      grid-stride over the tile's 16B groups)
//   2) __threadfence_system() (per thread, then block) — data globally visible
//   3) dflag: RELEASE peer[t].dflag[b][rank]=flag; spin own dflag[b][t]==flag
//   4) reduce tile: out[i] = sum_j recv[j*MAX_N + i] (raw loads, grid-stride),
//      fp32 accumulate, write out (grid-stride)
//   5) __threadfence_system()
//   6) eflag: RELEASE peer[t].eflag[b][rank]=flag; spin own eflag[b][t]==flag
//
// WHY the per-block END GATE (step 6) is REQUIRED and DEADLOCK-FREE:
//   recv slots are SHARED across calls. A rank's NEXT-call push of block b can
//   race a lagging peer's THIS-call reduce of block b. The eflag gate forbids
//   starting call k+1 in block b until every peer's block b finished reading
//   call k. Deadlock-freedom (cycle argument): within a call, the only wait is
//   the dflag spin, satisfied by the peer's own push-then-publish in the SAME
//   call (single round-trip, no nesting). Across calls, block b waits on the
//   PREVIOUS call's eflag, which that block has strictly fewer steps remaining
//   in. Any wait-graph edge therefore goes to (a) an earlier step of the same
//   call, or (b) a strictly earlier call of the same block — a strict
//   well-founded order, so no cycle. Max rank/block skew at any instant <= 1
//   call (standard for shared-buffer all-reduce).
//   One more subtlety: a block in call k+1 must not OVERWRITE dflag[b] with
//   flag k+1 while a peer's block b is still SPINNING on dflag[b]==flag k.
//   Impossible: the peer's block-b dflag spin (call k) completes BEFORE its
//   own eflag publish (call k), and our block only passes call k's eflag spin
//   (hence enters call k+1, hence overwrites dflag[b]) AFTER all peers have
//   published eflag k — which happened AFTER their dflag spins finished.
//
// CUDA graph capture workaround (same as v1): flag = ++*self_seq (DEVICE
// memory, re-executes on every replay). Each replay publishes a FRESH flag
// value so the spins wait for the new value; a host-baked sequence would
// re-pass on replay 2 and race.
//
// fp16 native (model dtype). bf16 = bit-decode + fp32 accumulate (bf16 is the
// upper 16 bits of fp32; NO emulated bf16 compute — gfx1030 emulates bf16
// math and it is extremely slow). fp32 accumulation for all dtypes.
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
static constexpr int   MAX_N     = 200000;    // half elements (400KB) >= wheel's 320KB boundary
static constexpr int   KTHREADS  = 256;
static constexpr int   GSTRIDE   = 8;         // groups per thread per pass -> tile = 8*256*8 = 16384 elems
static constexpr int   TILE_E    = 8 * KTHREADS * GSTRIDE;   // 16384 elements/block
static constexpr int   MAX_BLK   = (MAX_N + TILE_E - 1) / TILE_E;   // 13 blocks
static constexpr int   LAUNCH_MAX= MAX_BLK;    // grid cap (=13 here; all resident trivially)
static constexpr size_t OFF_RECV  = 0;
static constexpr size_t RECV_BYTES= sizeof(uint16_t) * (size_t)kMaxWorld * MAX_N;
static constexpr size_t OFF_DFLAG = RECV_BYTES;
static constexpr size_t OFF_EFLAG = OFF_DFLAG + sizeof(uint32_t) * (size_t)MAX_BLK * kMaxWorld;
static constexpr size_t OFF_SEQ   = OFF_EFLAG + sizeof(uint32_t) * (size_t)MAX_BLK * kMaxWorld;
static constexpr size_t TOTAL_BUF = OFF_SEQ   + sizeof(uint32_t);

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

template <typename T> struct Cvt;
template <> struct Cvt<__half> {
    __device__ __forceinline__ static uint16_t to_bits(float f){ return __half_as_ushort(__float2half(f)); }
    __device__ __forceinline__ static float    from_bits(uint16_t b){ return __half2float(__ushort_as_half(b)); }
};
template <> struct Cvt<__hip_bfloat16> {
    __device__ __forceinline__ static uint16_t to_bits(float f){ return __bfloat16_as_ushort(__float2bfloat16(f)); }
    __device__ __forceinline__ static float    from_bits(uint16_t b){ return __bfloat162float(__ushort_as_bfloat16(b)); }
};

// d_base[j] = rank j's buffer base (peer-mapped). Grid-stride per block.
template <typename T>
__global__ void __launch_bounds__(KTHREADS)
ALU_AR_run2(
    const uint16_t* __restrict__ in,
    uint16_t*       __restrict__ out,
    uint16_t**      __restrict__ d_base,
    uint32_t*       __restrict__ diag,
    int N, int W, int rank)
{
    const int b      = blockIdx.x;
    const int tstart = b * TILE_E;
    const int tend   = min(tstart + TILE_E, N);
    const int ngroups= (tend - tstart) >> 3;   // 16B groups in this tile

    uint8_t*  self_base  = (uint8_t*)d_base[rank];
    uint16_t* self_recv  = (uint16_t*)(self_base + OFF_RECV);
    uint32_t* self_dflag = (uint32_t*)(self_base + OFF_DFLAG) + b*W;
    uint32_t* self_eflag = (uint32_t*)(self_base + OFF_EFLAG) + b*W;
    uint32_t* self_seq   = (uint32_t*)(self_base + OFF_SEQ);

    // device seq (graph-replay-safe): fresh flag value every call/replay
    __shared__ uint32_t s_flag;
    if (threadIdx.x == 0) s_flag = *self_seq + 1;
    __syncthreads();
    const uint32_t flag = s_flag;

    // 1) PUSH my input[tile] into every rank's recv[rank][tile] (raw stores)
    for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
        const int gabs = tstart + 8*g;   // absolute element offset of this 16B group
        int32x4_t d;
        d[0] = (int32_t)(in[gabs+0] | ((uint32_t)in[gabs+1] <<16));
        d[1] = (int32_t)(in[gabs+2] | ((uint32_t)in[gabs+3] <<16));
        d[2] = (int32_t)(in[gabs+4] | ((uint32_t)in[gabs+5] <<16));
        d[3] = (int32_t)(in[gabs+6] | ((uint32_t)in[gabs+7] <<16));
        int voff = gabs * 2;
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            uint16_t* dst = (uint16_t*)((uint8_t*)d_base[j] + OFF_RECV) + (size_t)rank*MAX_N;
            int32x4_t r = BufferResource(dst, (uint32_t)RECV_BYTES).descriptor;
            buffer_store_dwordx4(d, r, voff, 0, 0);
        }
    }
    // 2) flush: every thread's data stores globally visible before any flag
    __threadfence_system();
    __syncthreads();
    __threadfence_system();

    // 3) dflag: publish + spin (data arrived from all peers for this block)
    if (threadIdx.x < W)
        __atomic_store_n((uint32_t*)((uint8_t*)d_base[threadIdx.x] + OFF_DFLAG) + b*W + rank,
                         flag, __ATOMIC_RELEASE);
    __syncthreads();
    if (threadIdx.x < W) {
        long sp = 0;
        uint32_t* mine = &self_dflag[threadIdx.x];
        while (__atomic_load_n(mine, __ATOMIC_RELAXED) != flag) {
            if (++sp > 400000000LL) {
                if (diag) { diag[0]=1; diag[1]=rank; diag[2]=b; diag[3]=flag;
                            diag[4]=__atomic_load_n(mine,__ATOMIC_RELAXED); diag[5]=threadIdx.x; }
                return;
            }
        }
    }
    __syncthreads();
    __threadfence_system();   // peer data (ordered before its dflag) visible to my loads

    // 4) reduce tile: out[i] = sum_j recv[j*MAX_N + i]; fp32 acc; grid-stride
    for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
        const size_t base = tstart + 8*g;
        float acc[8];
        #pragma unroll
        for (int k=0;k<8;k++) acc[k]=0.f;
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            int32x4_t r = BufferResource(self_recv + (size_t)j*MAX_N, (uint32_t)RECV_BYTES).descriptor;
            int32x4_t d = buffer_load_dwordx4(r, base*2, 0, 0);
            acc[0]+=Cvt<T>::from_bits((uint16_t)(d[0]&0xFFFF)); acc[1]+=Cvt<T>::from_bits((uint16_t)(d[0]>>16));
            acc[2]+=Cvt<T>::from_bits((uint16_t)(d[1]&0xFFFF)); acc[3]+=Cvt<T>::from_bits((uint16_t)(d[1]>>16));
            acc[4]+=Cvt<T>::from_bits((uint16_t)(d[2]&0xFFFF)); acc[5]+=Cvt<T>::from_bits((uint16_t)(d[2]>>16));
            acc[6]+=Cvt<T>::from_bits((uint16_t)(d[3]&0xFFFF)); acc[7]+=Cvt<T>::from_bits((uint16_t)(d[3]>>16));
        }
        #pragma unroll
        for (int k=0;k<8;k++) out[base+k] = Cvt<T>::to_bits(acc[k]);
    }

    // 5) flush reduce reads + out writes
    __threadfence_system();
    __syncthreads();
    __threadfence_system();

    // 6) eflag gate: next-call push of this block blocked until all peers'
    //    block b finished reading call k (see header proof).
    if (threadIdx.x < W)
        __atomic_store_n((uint32_t*)((uint8_t*)d_base[threadIdx.x] + OFF_EFLAG) + b*W + rank,
                         flag, __ATOMIC_RELEASE);
    __syncthreads();
    if (threadIdx.x < W) {
        long sp = 0;
        uint32_t* mine = &self_eflag[threadIdx.x];
        while (__atomic_load_n(mine, __ATOMIC_RELAXED) != flag) {
            if (++sp > 400000000LL) {
                if (diag) { diag[0]=2; diag[1]=rank; diag[2]=b; diag[3]=flag;
                            diag[4]=__atomic_load_n(mine,__ATOMIC_RELAXED); diag[5]=threadIdx.x; }
                return;
            }
        }
    }
    __syncthreads();
    __threadfence_system();
    if (threadIdx.x == 0 && b == 0) *self_seq = flag;   // persist device counter
}

struct AluArComms {
    int rank=0, world=1; int64_t max_size=0;
    uint8_t* local_buf=nullptr; void* peer_buf[kMaxWorld]={0};
    uint16_t** d_base=nullptr; uint32_t* dbg_buf=nullptr;
    void init(int ws, int rk, std::optional<int64_t> qr_max_size){
        world=ws; rank=rk;
        if (world>kMaxWorld || world==6 || (world%2!=0)) throw std::invalid_argument("ALU_AR: unsupported world size");
        max_size = qr_max_size.has_value()? qr_max_size.value() : (int64_t(1)<<31);
        ALU_AR_CHECK(hipSetDevice(rank),"hipSetDevice");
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
        if((numel & 7) != 0) throw std::runtime_error("ALU_AR: numel not a multiple of 8 halves (16B) — refusing");
        if(!d_base) throw std::runtime_error("ALU_AR: not initialized (open_ipc_handles)");
        int grid = (int)std::min<int64_t>(LAUNCH_MAX, (numel + TILE_E - 1) / TILE_E);
        if(is_bf16) ALU_AR_run2<__hip_bfloat16><<<grid,KTHREADS,0,s>>>((uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,world,rank);
        else        ALU_AR_run2<__half><<<grid,KTHREADS,0,s>>>((uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,world,rank);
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
    if(quant!=0) throw std::runtime_error("ALU_AR: only FP (quant=0) supported; got regime "
                                           +std::to_string((int)quant) + " — refusing lossy AR");
    auto st = in.scalar_type();
    bool is_bf16=(st==torch::ScalarType::BFloat16); bool is_fp16=(st==torch::ScalarType::Half);
    if(!is_bf16&&!is_fp16) throw std::runtime_error("ALU_AR: fp16/bf16 only");
    hipStream_t s = stream ? (hipStream_t)stream
                           : (hipStream_t)c10::cuda::getCurrentCUDAStream().stream();
    c->allreduce(in.data_ptr(),out.data_ptr(),out.numel(),is_bf16,s); }
int64_t qr_max_size(){ return (int64_t(1)<<31); }
torch::Tensor qr_bufview(fptr_t p, int64_t j, int64_t n){
    auto* c=fp(p);
    uint16_t* slot = (uint16_t*)c->local_buf + (size_t)j*alu_ar::MAX_N;
    auto t = torch::empty({n}, torch::TensorOptions().dtype(torch::kUInt16).device(torch::kCPU));
    ALU_AR_CHECK(hipMemcpy(t.data_ptr(), slot, (size_t)n*2, hipMemcpyDeviceToHost),"bufview copy");
    return t;
}
std::vector<int64_t> qr_diag(fptr_t p){ auto* c=fp(p); std::vector<uint32_t> h(6,0);
    if(c&&c->dbg_buf) hipMemcpy(h.data(),c->dbg_buf,6*sizeof(uint32_t),hipMemcpyDeviceToHost);
    return {(int64_t)h[0],(int64_t)h[1],(int64_t)h[2],(int64_t)h[3],(int64_t)h[4],(int64_t)h[5]}; }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("init_custom_qr",&init_custom_qr); m.def("qr_destroy",&qr_destroy);
    m.def("qr_get_handle",&qr_get_handle); m.def("qr_open_handles",&qr_open_handles);
    m.def("qr_all_reduce",&qr_all_reduce,py::arg("ptr"),py::arg("in"),py::arg("out"),py::arg("quant"),py::arg("cast"),py::arg("stream")=0); m.def("qr_max_size",&qr_max_size);
    m.def("qr_diag",&qr_diag); m.def("qr_bufview",&qr_bufview); m.def("ALU_AR_VERSION",[]{return "0.9.12-v2";});
}
