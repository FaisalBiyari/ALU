// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// ALU_AR v7 — from-scratch All-Reduce / Quick-Reduce for AMD gfx1030 (RDNA2)
// over Infinity Fabric Link Bridge (IFLB / xGMI). ALU Platform kernel.
//
// v7 = 1-STAGE REMOTE-READ design (the structure that makes stock's
// cross_device_reduce_1stage the fastest AR on this box, rebuilt from
// scratch on v5's proven IPC/parity plumbing):
//
//   Per block:
//     1) LOCAL copy of my input tile -> IN[p][rank]  (local store)
//     2) ONE release flag to every peer (1 fabric round-trip) — orders the
//        copy for the peer's acquire spin. Parity ping-pong (v5's scheme,
//        proven in production) removes stock's END barrier: IN[p] is only
//        rewritten two calls later, and a rank's call N+2 cannot start until
//        all ranks have finished call N (each call's flag spins are
//        satisfied before the call's kernel completes; identical lockstep
//        argument as v5).
//     3) PHASE B: out[i] = sum_j read(IN_j[p][rank][i]) — REMOTE reads of
//        peers' buffers + local read of my slot, packed v_pk_add_f16 reduce,
//        LOCAL write of out.
//
//   Why this beats v5: v5 mode-0 pushed its data to peers with REMOTE fabric
//   STORES (measured 3.2x slower than local-class stores on this box — the
//   raw.buffer.store vs nontemporal finding). v7 keeps all writes LOCAL and
//   moves the fabric traffic to REMOTE READS (the direction stock's fastest
//   kernel uses). Fabric traffic per rank: (W-1)*N*2 bytes of remote reads.
//
//   Flag round-trips per block: 1 (v5 mode-0: 1; stock 1-stage: 2).
//
// Buffer per rank (hipExtMallocWithFlags UNCACHED), W<=4 (this machine):
//   [ IN  : 2*W*MAX_N h ]         parity p, slot j = rank j's input this call
//   [ P0  : 2*MAX_BLK5*TILE5 h ]  mode-1 (2-shot) shot1  (v5, kept as >thresh fallback)
//   [ P1  : 2*MAX_BLK5*TILE5 h ]  mode-1 reduced
//   [ PF0 : 2*MAX_BLK*W u32 ]     per-block flags (mode-0 v7 + mode-1 shot1)
//   [ PF1 : 2*MAX_BLK*W u32 ]     mode-1 shot2 flags
//   [ SEQ : 1 u32 ]               device call counter (graph-replay safe parity)
//
// Constraints (wrapper-enforced, as v5): W in {2,4}; N multiple of 8 halves
// (16B); N <= MAX_N (400KB halves) — router caps QR at 320KB.
// ============================================================================
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstring>
#include <cstdlib>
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

static constexpr int   kMaxWorld = 4;
static constexpr int   MAX_N     = 200000;     // halves (400KB) >= wheel 320KB
static constexpr int   KTHREADS  = 512;
// mode 0 (v7 1-stage): 8KB tiles
static constexpr int   TILE7     = 4096;       // halves
static constexpr int   MAX_BLK7  = (MAX_N + TILE7 - 1) / TILE7;   // 49
// mode 1 (v5 2-shot fallback): 16KB tiles
static constexpr int   TILE5     = 8192;       // halves
static constexpr int   MAX_BLK5  = (MAX_N + TILE5 - 1) / TILE5;   // 25
static constexpr int   MAX_BLK   = (MAX_BLK7 > MAX_BLK5) ? MAX_BLK7 : MAX_BLK5;

static constexpr size_t IN_BYTES  = sizeof(uint16_t)*(size_t)2*kMaxWorld*MAX_N;
static constexpr size_t P0_BYTES  = sizeof(uint16_t)*(size_t)2*MAX_BLK5*TILE5;
static constexpr size_t PF_BYTES  = sizeof(uint32_t)*(size_t)2*MAX_BLK*kMaxWorld;
static constexpr size_t OFF_IN   = 0;
static constexpr size_t OFF_P0   = OFF_IN + IN_BYTES;
static constexpr size_t OFF_P1   = OFF_P0 + P0_BYTES;
static constexpr size_t OFF_PF0  = OFF_P1 + P0_BYTES;
static constexpr size_t OFF_PF1  = OFF_PF0 + PF_BYTES;
static constexpr size_t OFF_SEQ  = OFF_PF1 + PF_BYTES;
static constexpr size_t TOTAL_BUF= OFF_SEQ + sizeof(uint32_t);

static constexpr uint32_t K_AUX =
#if defined(__gfx1030__)
    0x31027000u
#else
    0x00020000u
#endif
;

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
__device__ __forceinline__ static int32x4_t mk4(int a,int b,int c,int d){ int32x4_t r; r[0]=a;r[1]=b;r[2]=c;r[3]=d; return r; }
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

__device__ __forceinline__ static int32x4_t pk_add_f16(int32x4_t acc, int32x4_t frag) {
    asm volatile("v_pk_add_f16 %0, %1, %2" : "=v"(acc[0]) : "v"(acc[0]), "v"(frag[0]));
    asm volatile("v_pk_add_f16 %0, %1, %2" : "=v"(acc[1]) : "v"(acc[1]), "v"(frag[1]));
    asm volatile("v_pk_add_f16 %0, %1, %2" : "=v"(acc[2]) : "v"(acc[2]), "v"(frag[2]));
    asm volatile("v_pk_add_f16 %0, %1, %2" : "=v"(acc[3]) : "v"(acc[3]), "v"(frag[3]));
    return acc;
}

__device__ __forceinline__ static int32x4_t pack8(const uint16_t* p) {
    int32x4_t d;
    d[0] = (int32_t)(p[0] | ((uint32_t)p[1] <<16));
    d[1] = (int32_t)(p[2] | ((uint32_t)p[3] <<16));
    d[2] = (int32_t)(p[4] | ((uint32_t)p[5] <<16));
    d[3] = (int32_t)(p[6] | ((uint32_t)p[7] <<16));
    return d;
}

// ---------------------------------------------------------------------------
// MODE 0 (v7): 1-stage remote-read.  W as template (full unroll of peer loop).
// ---------------------------------------------------------------------------
template <typename T, int W>
__global__ void __launch_bounds__(KTHREADS)
ALU_AR_run7_one(
    const uint16_t* __restrict__ in,
    uint16_t*       __restrict__ out,
    uint16_t**      __restrict__ d_base,
    uint32_t*       __restrict__ diag,
    int N, int rank)
{
    const int b      = blockIdx.x;
    const int tstart = b * TILE7;
    const int tend   = min(tstart + TILE7, N);
    const int ngroups= (tend - tstart) >> 3;

    uint8_t*  self_base = (uint8_t*)d_base[rank];
    uint32_t* self_seq  = (uint32_t*)(self_base + OFF_SEQ);

    __shared__ uint32_t s_flag;
    if (threadIdx.x == 0) s_flag = *self_seq + 1;
    __syncthreads();
    const uint32_t flag = s_flag;
    const int      p    = flag & 1;                 // parity region for this call

    uint16_t* self_in  = (uint16_t*)(self_base + OFF_IN) + (size_t)p*kMaxWorld*MAX_N;
    uint32_t* self_pf0 = (uint32_t*)(self_base + OFF_PF0) + (size_t)p*MAX_BLK*W + (size_t)b*W;

    // ---- (1) LOCAL copy of my tile into my slot (local store) ----
    for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
        const int gabs = tstart + 8*g;
        int32x4_t d = pack8(in + gabs);
        int32x4_t r = BufferResource(self_in + (size_t)rank*MAX_N, (uint32_t)IN_BYTES).descriptor;
        buffer_store_dwordx4(d, r, gabs*2, 0, 0);
    }
    __syncthreads();
    // ---- (2) ONE release flag to every peer (orders the copy) ----
    if (threadIdx.x < W)
        __atomic_store_n((uint32_t*)((uint8_t*)d_base[threadIdx.x] + OFF_PF0) + (size_t)p*MAX_BLK*W + (size_t)b*W + rank,
                         flag, __ATOMIC_RELEASE);
    __syncthreads();
    // ---- spin: peers' tile copies visible (uncached + release/acquire) ----
    if (threadIdx.x < W && threadIdx.x != rank) {
        long sp = 0;
        uint32_t* mine = &self_pf0[threadIdx.x];
        while (__atomic_load_n(mine, __ATOMIC_RELAXED) != flag) {
            if (++sp > 400000000LL) {
                if (diag) { diag[0]=1; diag[1]=rank; diag[2]=b; diag[3]=flag;
                            diag[4]=__atomic_load_n(mine,__ATOMIC_RELAXED); diag[5]=threadIdx.x; }
                return;
            }
        }
    }
    __syncthreads();
    // ---- (3) PHASE B: out[tile] = sum_j read(IN_j[p][rank][tile]) ----
    if constexpr (std::is_same_v<T, __half>) {
        for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
            const int gabs = tstart + 8*g;
            int32x4_t r0 = BufferResource(self_in + (size_t)rank*MAX_N, (uint32_t)IN_BYTES).descriptor;
            int32x4_t acc = buffer_load_dwordx4(r0, gabs*2, 0, 0);
            #pragma unroll
            for (int j = 0; j < W; ++j) {
                if (j == rank) continue;
                int32x4_t rj = BufferResource((uint16_t*)((uint8_t*)d_base[j] + OFF_IN) + (size_t)p*kMaxWorld*MAX_N + (size_t)j*MAX_N,
                                              (uint32_t)IN_BYTES).descriptor;
                acc = pk_add_f16(acc, buffer_load_dwordx4(rj, gabs*2, 0, 0));
            }
            int32x4_t ro = BufferResource(out, (uint32_t)(N*2)).descriptor;
            buffer_store_dwordx4(acc, ro, gabs*2, 0, 0);
        }
    } else {
        for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
            const int gabs = tstart + 8*g;
            float acc[8];
            #pragma unroll
            for (int k=0;k<8;k++) acc[k]=0.f;
            #pragma unroll
            for (int j = 0; j < W; ++j) {
                const uint16_t* src = (j == rank)
                    ? (self_in + (size_t)rank*MAX_N)
                    : ((uint16_t*)((uint8_t*)d_base[j] + OFF_IN) + (size_t)p*kMaxWorld*MAX_N + (size_t)j*MAX_N);
                int32x4_t rj = BufferResource(src, (uint32_t)IN_BYTES).descriptor;
                int32x4_t d = buffer_load_dwordx4(rj, gabs*2, 0, 0);
                acc[0]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[0]&0xFFFF))); acc[1]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[0]>>16)));
                acc[2]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[1]&0xFFFF))); acc[3]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[1]>>16)));
                acc[4]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[2]&0xFFFF))); acc[5]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[2]>>16)));
                acc[6]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[3]&0xFFFF))); acc[7]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[3]>>16)));
            }
            uint16_t* dst = out + gabs;
            #pragma unroll
            for (int k=0;k<8;k++) dst[k] = __bfloat16_as_ushort(__float2bfloat16(acc[k]));
        }
    }
    if (threadIdx.x == 0 && b == 0) *self_seq = flag;
}

// ---------------------------------------------------------------------------
// MODE 1: v5's 2-shot (kept verbatim as the >threshold fallback).
// ---------------------------------------------------------------------------
template <typename T>
__global__ void __launch_bounds__(KTHREADS)
ALU_AR_run7_two(
    const uint16_t* __restrict__ in,
    uint16_t*       __restrict__ out,
    uint16_t**      __restrict__ d_base,
    uint32_t*       __restrict__ diag,
    int N, int W, int rank)
{
    const int b      = blockIdx.x;
    const int tstart = b * TILE5;
    const int tend   = min(tstart + TILE5, N);
    const int ngroups= (tend - tstart) >> 3;

    uint8_t*  self_base = (uint8_t*)d_base[rank];
    uint32_t* self_seq  = (uint32_t*)(self_base + OFF_SEQ);

    __shared__ uint32_t s_flag;
    if (threadIdx.x == 0) s_flag = *self_seq + 1;
    __syncthreads();
    const uint32_t flag = s_flag;
    const int      p    = flag & 1;

    uint16_t* self_p0   = (uint16_t*)(self_base + OFF_P0) + (size_t)p*MAX_BLK5*TILE5 + (size_t)b*TILE5;
    uint16_t* self_p1   = (uint16_t*)(self_base + OFF_P1) + (size_t)p*MAX_BLK5*TILE5 + (size_t)b*TILE5;
    uint32_t* self_pf0  = (uint32_t*)(self_base + OFF_PF0) + (size_t)p*MAX_BLK*W + (size_t)b*W;
    uint32_t* self_pf1  = (uint32_t*)(self_base + OFF_PF1) + (size_t)p*MAX_BLK*W + (size_t)b*W;

    const int CHUNK_E = TILE5 / W;
    const int my_chunk_start = rank * CHUNK_E;
    const int my_chunk_end   = min((rank+1) * CHUNK_E, tend - tstart);
    // shot1: route group g to the buffer of the rank owning its chunk
    for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
        const int gabs  = tstart + 8*g;
        const int local = 8*g;
        const int c     = local / CHUNK_E;
        const int wcoff = local - c * CHUNK_E;
        int32x4_t d = pack8(in + gabs);
        uint16_t* dst = (uint16_t*)((uint8_t*)d_base[c] + OFF_P0 + (size_t)p*MAX_BLK5*TILE5*2 + (size_t)b*TILE5*2) + (size_t)rank*CHUNK_E;
        int32x4_t r = BufferResource(dst, (uint32_t)P0_BYTES).descriptor;
        buffer_store_dwordx4(d, r, wcoff*2, 0, 0);
    }
    __syncthreads();
    if (threadIdx.x < W)
        __atomic_store_n((uint32_t*)((uint8_t*)d_base[threadIdx.x] + OFF_PF0) + (size_t)p*MAX_BLK*W + (size_t)b*W + rank,
                         flag, __ATOMIC_RELEASE);
    __syncthreads();
    if (threadIdx.x < W && threadIdx.x != rank) {
        long sp = 0;
        uint32_t* mine = &self_pf0[threadIdx.x];
        while (__atomic_load_n(mine, __ATOMIC_RELAXED) != flag) {
            if (++sp > 400000000LL) {
                if (diag) { diag[0]=2; diag[1]=rank; diag[2]=b; diag[3]=flag;
                            diag[4]=__atomic_load_n(mine,__ATOMIC_RELAXED); diag[5]=threadIdx.x; }
                return;
            }
        }
    }
    __syncthreads();
    // reduce my chunk: p1.slot[rank] = sum_t p0.slot[t][my chunk]
    for (int g = my_chunk_start/8 + threadIdx.x; g < my_chunk_end/8; g += KTHREADS) {
        const int wcoff = 8*g - rank*CHUNK_E;
        if constexpr (std::is_same_v<T, __half>) {
            int32x4_t acc = mk4(0,0,0,0);
            #pragma unroll
            for (int j = 0; j < W; ++j) {
                int32x4_t r = BufferResource(self_p0 + (size_t)j*CHUNK_E, (uint32_t)P0_BYTES).descriptor;
                int32x4_t d = buffer_load_dwordx4(r, wcoff*2, 0, 0);
                acc = pk_add_f16(acc, d);
            }
            int32x4_t r = BufferResource(self_p1 + (size_t)rank*CHUNK_E, (uint32_t)P0_BYTES).descriptor;
            buffer_store_dwordx4(acc, r, wcoff*2, 0, 0);
        } else {
            float acc[8];
            #pragma unroll
            for (int k=0;k<8;k++) acc[k]=0.f;
            #pragma unroll
            for (int j = 0; j < W; ++j) {
                int32x4_t r = BufferResource(self_p0 + (size_t)j*CHUNK_E, (uint32_t)P0_BYTES).descriptor;
                int32x4_t d = buffer_load_dwordx4(r, wcoff*2, 0, 0);
                acc[0]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[0]&0xFFFF))); acc[1]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[0]>>16)));
                acc[2]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[1]&0xFFFF))); acc[3]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[1]>>16)));
                acc[4]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[2]&0xFFFF))); acc[5]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[2]>>16)));
                acc[6]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[3]&0xFFFF))); acc[7]+=__bfloat162float(__ushort_as_bfloat16((uint16_t)(d[3]>>16)));
            }
            uint16_t* dst = self_p1 + (size_t)rank*CHUNK_E + wcoff;
            #pragma unroll
            for (int k=0;k<8;k++) dst[k] = __bfloat16_as_ushort(__float2bfloat16(acc[k]));
        }
    }
    __syncthreads();
    // shot2: my reduced chunk -> every peer's p1 slot[rank]
    for (int g = my_chunk_start/8 + threadIdx.x; g < my_chunk_end/8; g += KTHREADS) {
        const int wcoff = 8*g - rank*CHUNK_E;
        int32x4_t rs = BufferResource(self_p1 + (size_t)rank*CHUNK_E, (uint32_t)P0_BYTES).descriptor;
        int32x4_t d = buffer_load_dwordx4(rs, wcoff*2, 0, 0);
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            if (j == rank) continue;
            uint16_t* dst = (uint16_t*)((uint8_t*)d_base[j] + OFF_P1 + (size_t)p*MAX_BLK5*TILE5*2 + (size_t)b*TILE5*2) + (size_t)rank*CHUNK_E;
            int32x4_t r = BufferResource(dst, (uint32_t)P0_BYTES).descriptor;
            buffer_store_dwordx4(d, r, wcoff*2, 0, 0);
        }
    }
    __syncthreads();
    if (threadIdx.x < W)
        __atomic_store_n((uint32_t*)((uint8_t*)d_base[threadIdx.x] + OFF_PF1) + (size_t)p*MAX_BLK*W + (size_t)b*W + rank,
                         flag, __ATOMIC_RELEASE);
    __syncthreads();
    if (threadIdx.x < W && threadIdx.x != rank) {
        long sp = 0;
        uint32_t* mine = &self_pf1[threadIdx.x];
        while (__atomic_load_n(mine, __ATOMIC_RELAXED) != flag) {
            if (++sp > 400000000LL) {
                if (diag) { diag[0]=3; diag[1]=rank; diag[2]=b; diag[3]=flag;
                            diag[4]=__atomic_load_n(mine,__ATOMIC_RELAXED); diag[5]=threadIdx.x; }
                return;
            }
        }
    }
    __syncthreads();
    // gather: out[i] = p1.slot[c(i)][wcoff]
    for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
        const int local = 8*g;
        const int c     = local / CHUNK_E;
        const int wcoff = local - c * CHUNK_E;
        int32x4_t r = BufferResource(self_p1 + (size_t)c*CHUNK_E, (uint32_t)P0_BYTES).descriptor;
        int32x4_t d = buffer_load_dwordx4(r, wcoff*2, 0, 0);
        int32x4_t ro = BufferResource(out, (uint32_t)(N*2)).descriptor;
        buffer_store_dwordx4(d, ro, (tstart + local)*2, 0, 0);
    }
    if (threadIdx.x == 0 && b == 0) *self_seq = flag;
}

struct AluArComms {
    int rank=0, world=1; int64_t max_size=0; int twoshot_thresh=0;
    uint8_t* local_buf=nullptr; void* peer_buf[kMaxWorld]={0};
    uint16_t** d_base=nullptr; uint32_t* dbg_buf=nullptr;
    void init(int ws, int rk, std::optional<int64_t> qr_max_size){
        world=ws; rank=rk;
        if (world!=2 && world!=4) throw std::invalid_argument("ALU_AR v7: world must be 2 or 4");
        max_size = qr_max_size.has_value()? qr_max_size.value() : (int64_t(1)<<31);
        const char* e=getenv("ALU_AR_2SHOT_THRESH");
        twoshot_thresh = e? atoi(e) : 16384;   // halves; mode1 above this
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
        if(numel>MAX_N) throw std::runtime_error("ALU_AR: numel exceeds buffer");
        if((numel & 7) != 0) throw std::runtime_error("ALU_AR: numel must be a multiple of 8 halves (16B)");
        if(!d_base) throw std::runtime_error("ALU_AR: not initialized");
        bool one = (numel <= twoshot_thresh);
        int grid = one ? (int)std::min<int64_t>(alu_ar::MAX_BLK7, (numel + alu_ar::TILE7 - 1) / alu_ar::TILE7)
                       : (int)std::min<int64_t>(alu_ar::MAX_BLK5, (numel + alu_ar::TILE5 - 1) / alu_ar::TILE5);
        if (!is_bf16) {
            if (one) {
                if (world==4) alu_ar::ALU_AR_run7_one<__half,4><<<grid,KTHREADS,0,s>>>((uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,rank);
                else          alu_ar::ALU_AR_run7_one<__half,2><<<grid,KTHREADS,0,s>>>((uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,rank);
            } else
                alu_ar::ALU_AR_run7_two<__half><<<grid,KTHREADS,0,s>>>((uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,world,rank);
        } else {
            if (one) {
                if (world==4) alu_ar::ALU_AR_run7_one<__hip_bfloat16,4><<<grid,KTHREADS,0,s>>>((uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,rank);
                else          alu_ar::ALU_AR_run7_one<__hip_bfloat16,2><<<grid,KTHREADS,0,s>>>((uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,rank);
            } else
                alu_ar::ALU_AR_run7_two<__hip_bfloat16><<<grid,KTHREADS,0,s>>>((uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,world,rank);
        }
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
    if(quant!=0) throw std::runtime_error("ALU_AR: only FP (quant=0) supported");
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
    return {(int64_t)h[0],(int64_t)h[1],(int64_t)h[2],(int64_t)h[3],(int64_t)h[4],(int64_t)h[5]};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("init_custom_qr",&init_custom_qr); m.def("qr_destroy",&qr_destroy);
    m.def("qr_get_handle",&qr_get_handle); m.def("qr_open_handles",&qr_open_handles);
    m.def("qr_all_reduce",&qr_all_reduce,py::arg("ptr"),py::arg("in"),py::arg("out"),py::arg("quant"),py::arg("cast"),py::arg("stream")=0); m.def("qr_max_size",&qr_max_size);
    m.def("qr_diag",&qr_diag); m.def("qr_bufview",&qr_bufview);
    m.def("ALU_AR_VERSION",[]{return "0.9.13-v7b";});
}
