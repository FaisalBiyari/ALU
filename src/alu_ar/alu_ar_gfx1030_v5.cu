// SPDX-License-Identifier: GPL-3.0-only
// ============================================================================
// ALU_AR v5 — from-scratch All-Reduce / Quick-Reduce for AMD gfx1030 (RDNA2)
// over Infinity Fabric Link Bridge (IFLB / xGMI). ALU Platform kernel.
// C16.11: separate explicitly experimental peer-link specialization with
// per-producer system fences and startup IPC probe; physical qualification pending.
//
// Design (v4 line + the two reference-stack-recon findings that actually moved the needle):
//   1) PARITY PING-PONG (the reference stack's cross-call scheme, made race-free):
//      call N uses data region p = flag&1 and flag array p; call N+1 uses the
//      other. A region is only overwritten by a call whose index has the SAME
//      parity, i.e. two calls later — by then every rank's call-N spin has
//      long finished (each call's spin is satisfied before the call returns,
//      and a rank's call N+1 kernel launches only after call N completes).
//      Strict-equality flag spins are therefore race-free, and the END
//      barrier of v4 (3rd round-trip per block) is DELETED. Round-trips:
//        mode0 (1-phase)      = 1 per block
//        mode1 (2-shot)       = 2 per block   (== the reference stack's count)
//      This also fixes the latent race the reference stack's own strict-equality design has
//      (its single flag array IS overwritten by the racing rank's next call).
//   2) SMALLER TILE (8KB vs the reference stack's 32KB fixed): the reference stack serves a 10KB message with
//      ONE 32KB-granularity block (256 threads, half idle, all work in one
//      CU, 2 serialized round-trips). v5 splits the message into 8KB tiles
//      -> 2 blocks run on 2 CUs in parallel, each with a shorter serialized
//      critical path. The decode band (10..123KB) is exactly where this
//      parallelism matters.
//   3) DEFAULT XGMI PATH (v4nf finding): zero __threadfence_system — the uncached
//      buffer + RELEASE/RELAXED atomics carry ordering (measured: identical
//      latency to fenced; matches the reference stack's proven pattern).
//   4) v_pk_add_f16 packed reduce (gfx1030-native, 2 fp16 adds/lane).
//
// Buffer per rank (hipExtMallocWithFlags UNCACHED), W<=4 (this machine):
//   [ recv : 2*W*MAX_N h ]        mode-0 parity p slot j = rank j's data
//   [ p0   : 2*MAX_BLK*TILE h ]   mode-1 shot1
//   [ p1   : 2*MAX_BLK*TILE h ]   mode-1 reduced
//   [ pf0  : 2*MAX_BLK*W u32 ]    phase/shot1 flags
//   [ pf1  : 2*MAX_BLK*W u32 ]    shot2 flags
//   [ seq  : MAX_BLK u32 ]        one device sequence per tile (same-stream replay)
// ============================================================================
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include "../../csrc/alu_native_limits.hpp"
#include <memory>
#include <unordered_map>
#include <limits>
#include <stdexcept>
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
static constexpr int   KTHREADS  = 256;
static constexpr int   GSTRIDE   = 8;
static constexpr int   TILE_E    = 8192;       // halves = 16KB tile (2x smaller than the reference stack)
static constexpr int   MAX_BLK   = (MAX_N + TILE_E - 1) / TILE_E;   // 25
static constexpr int   KPAR      = 2;

static constexpr size_t RECV_BYTES = sizeof(uint16_t)*(size_t)KPAR*kMaxWorld*MAX_N;
static constexpr size_t P0_BYTES   = sizeof(uint16_t)*(size_t)KPAR*MAX_BLK*TILE_E;
static constexpr size_t OFF_RECV = 0;
static constexpr size_t OFF_P0   = RECV_BYTES;
static constexpr size_t OFF_P1   = OFF_P0 + P0_BYTES;
static constexpr size_t OFF_PF0  = OFF_P1 + P0_BYTES;
static constexpr size_t OFF_PF1  = OFF_PF0 + sizeof(uint32_t)*(size_t)KPAR*MAX_BLK*kMaxWorld;
static constexpr size_t OFF_SEQ  = OFF_PF1 + sizeof(uint32_t)*(size_t)KPAR*MAX_BLK*kMaxWorld;
static constexpr size_t BASE_BUF= OFF_SEQ + MAX_BLK*sizeof(uint32_t);
// Disjoint startup-only scratch; never overlaps production flags or payloads.
static constexpr int PROBE_ROUNDS=4;
static constexpr size_t OFF_PROBE_SEED=(BASE_BUF+15)&~size_t(15);
static constexpr size_t PROBE_BYTES=KTHREADS*4*sizeof(uint32_t);
static constexpr size_t OFF_PROBE_DATA=OFF_PROBE_SEED+PROBE_BYTES;
static constexpr size_t OFF_PROBE_FLAGS=OFF_PROBE_DATA+kMaxWorld*PROBE_BYTES;
static constexpr size_t PEER_BUF_BYTES=OFF_PROBE_FLAGS+kMaxWorld*sizeof(uint32_t);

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

// Each round reads a distinct peer seed and writes a rank/destination/round
// pattern through the same uncached IPC mappings and raw vector stores as
// production. Publish only after every writer's system fence; use bounded
// acquire polling, not an unbounded wait or a fatal trap for a logical miss.
__host__ __device__ static uint32_t probe_seed(int rank, int lane) {
    return 0x51a00000u | (uint32_t(rank)<<12) | uint32_t(lane);
}
__device__ static uint32_t probe_value(int round, int src, int dst, int lane, int word) {
    return 0x5a000000u | (uint32_t(round)<<20) | (uint32_t(src)<<18) |
           (uint32_t(dst)<<16) | (uint32_t(lane)<<2) | uint32_t(word);
}
__global__ void peer_probe(uint16_t** bases, uint32_t* diag, int rank, int world, int round) {
    const int lane=threadIdx.x;
    uint8_t* self=(uint8_t*)bases[rank];
    __shared__ int timed_out;
    if(lane==0) timed_out=0;
    __syncthreads();
    for(int peer=0;peer<world;peer++){
        uint8_t* remote=(uint8_t*)bases[peer];
        auto seed=BufferResource(remote+OFF_PROBE_SEED,(uint32_t)PROBE_BYTES).descriptor;
        auto observed=buffer_load_dwordx4(seed,lane*16,0,0);
        for(int k=0;k<4;k++)
            if((uint32_t)observed[k]!=probe_seed(peer,lane*4+k)) atomicOr(diag,1u);
        auto dst=BufferResource(remote+OFF_PROBE_DATA+rank*PROBE_BYTES,(uint32_t)PROBE_BYTES).descriptor;
        auto data=mk4(probe_value(round,rank,peer,lane,0),probe_value(round,rank,peer,lane,1),
                      probe_value(round,rank,peer,lane,2),probe_value(round,rank,peer,lane,3));
        buffer_store_dwordx4(data,dst,lane*16,0,0);
    }
    __threadfence_system();
    __syncthreads();
    if(lane<world){
        auto* remote_flags=(uint32_t*)((uint8_t*)bases[lane]+OFF_PROBE_FLAGS);
        __atomic_store_n(remote_flags+rank,(uint32_t)round,__ATOMIC_RELEASE);
        auto* mine=(uint32_t*)(self+OFF_PROBE_FLAGS)+lane;
        int polls=0;
        while(__atomic_load_n(mine,__ATOMIC_ACQUIRE)!=(uint32_t)round){
            if(++polls>=20000000){ atomicExch(&timed_out,1); atomicOr(diag,2u); break; }
        }
    }
    __syncthreads();
    if(timed_out) return;
    for(int peer=0;peer<world;peer++){
        auto src=BufferResource(self+OFF_PROBE_DATA+peer*PROBE_BYTES,(uint32_t)PROBE_BYTES).descriptor;
        auto data=buffer_load_dwordx4(src,lane*16,0,0);
        for(int k=0;k<4;k++)
            if((uint32_t)data[k]!=probe_value(round,peer,rank,lane,k)) atomicOr(diag,4u);
    }
}

template <typename T, bool Fenced>
__global__ void __launch_bounds__(KTHREADS)
ALU_AR_run5(
    const uint16_t* __restrict__ in,
    uint16_t*       __restrict__ out,
    uint16_t**      __restrict__ d_base,
    uint32_t*       __restrict__ diag,
    int N, int W, int rank, int mode)
{
    const int b      = blockIdx.x;
    const int tstart = b * TILE_E;
    const int tend   = min(tstart + TILE_E, N);
    const int ngroups= (tend - tstart) >> 3;

    uint8_t*  self_base = (uint8_t*)d_base[rank];
    uint32_t* self_seq  = (uint32_t*)(self_base + OFF_SEQ) + b;

    __shared__ uint32_t s_flag;
    __shared__ int s_timeout;
    if (threadIdx.x == 0) { s_flag = *self_seq + 1; s_timeout = 0; }
    // Each tile owns its sequence. No workgroup can advance another tile's flag.
    __syncthreads();
    const uint32_t flag = s_flag;
    if (flag == 0) { __builtin_trap(); return; } // never reuse zero-initialized flags
    const int      p    = flag & 1;                 // parity region for this call

    // parity-pinned per-block base pointers
    uint16_t* self_recv = (uint16_t*)(self_base + OFF_RECV) + (size_t)p*kMaxWorld*MAX_N;
    uint16_t* self_p0   = (uint16_t*)(self_base + OFF_P0) + (size_t)p*MAX_BLK*TILE_E + (size_t)b*TILE_E;
    uint16_t* self_p1   = (uint16_t*)(self_base + OFF_P1) + (size_t)p*MAX_BLK*TILE_E + (size_t)b*TILE_E;
    uint32_t* self_pf0  = (uint32_t*)(self_base + OFF_PF0) + (size_t)p*MAX_BLK*W + (size_t)b*W;
    uint32_t* self_pf1  = (uint32_t*)(self_base + OFF_PF1) + (size_t)p*MAX_BLK*W + (size_t)b*W;

    if (mode == 0) {
        // ============ MODE 0: 1-phase all-to-all + local reduce (1 RT) ============
        for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
            const int gabs = tstart + 8*g;
            int32x4_t d;
            d[0] = (int32_t)(in[gabs+0] | ((uint32_t)in[gabs+1] <<16));
            d[1] = (int32_t)(in[gabs+2] | ((uint32_t)in[gabs+3] <<16));
            d[2] = (int32_t)(in[gabs+4] | ((uint32_t)in[gabs+5] <<16));
            d[3] = (int32_t)(in[gabs+6] | ((uint32_t)in[gabs+7] <<16));
            int voff = gabs * 2;
            #pragma unroll
            for (int j = 0; j < W; ++j) {
                uint16_t* dst = (uint16_t*)((uint8_t*)d_base[j] + OFF_RECV + (size_t)p*kMaxWorld*MAX_N*2) + (size_t)rank*MAX_N;
                int32x4_t r = BufferResource(dst, (uint32_t)RECV_BYTES).descriptor;
                buffer_store_dwordx4(d, r, voff, 0, 0);
            }
        }
        // All producer lanes, not just the flag writer, order their remote writes.
        if constexpr (Fenced) __threadfence_system();
        __syncthreads();
        if (threadIdx.x < W)
            __atomic_store_n((uint32_t*)((uint8_t*)d_base[threadIdx.x] + OFF_PF0 + (size_t)p*MAX_BLK*W*4) + (size_t)b*W + rank,
                             flag, __ATOMIC_RELEASE);
        __syncthreads();
        if (threadIdx.x < W && threadIdx.x != rank) {
            long sp = 0;
            uint32_t* mine = &self_pf0[threadIdx.x];
            while (__atomic_load_n(mine, __ATOMIC_ACQUIRE) != flag) {
                if (++sp > 400000000LL) {
                    if (atomicCAS(&s_timeout,0,1)==0 && diag) {
                        diag[0]=1; diag[1]=rank; diag[2]=b; diag[3]=flag;
                        diag[4]=__atomic_load_n(mine,__ATOMIC_RELAXED); diag[5]=threadIdx.x;
                    }
                    break; // every lane still reaches the next workgroup barrier
                }
            }
        }
        __syncthreads();
        if (s_timeout) { __builtin_trap(); return; } // uniform fatal exit
        // reduce: out[i] = sum_j recv[j][i]
        for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
            const size_t base = tstart + 8*g;
            if constexpr (std::is_same_v<T, __half>) {
                int32x4_t acc = mk4(0,0,0,0);
                #pragma unroll
                for (int j = 0; j < W; ++j) {
                    int32x4_t r = BufferResource(self_recv + (size_t)j*MAX_N, (uint32_t)RECV_BYTES).descriptor;
                    int32x4_t d = buffer_load_dwordx4(r, base*2, 0, 0);
                    acc = pk_add_f16(acc, d);
                }
                int32x4_t r = BufferResource(out, (uint32_t)(N*2)).descriptor;
                buffer_store_dwordx4(acc, r, base*2, 0, 0);
            } else {
                float acc[8];
                #pragma unroll
                for (int k=0;k<8;k++) acc[k]=0.f;
                #pragma unroll
                for (int j = 0; j < W; ++j) {
                    int32x4_t r = BufferResource(self_recv + (size_t)j*MAX_N, (uint32_t)RECV_BYTES).descriptor;
                    int32x4_t d = buffer_load_dwordx4(r, base*2, 0, 0);
                    acc[0]+=__half2float(__ushort_as_half((uint16_t)(d[0]&0xFFFF))); acc[1]+=__half2float(__ushort_as_half((uint16_t)(d[0]>>16)));
                    acc[2]+=__half2float(__ushort_as_half((uint16_t)(d[1]&0xFFFF))); acc[3]+=__half2float(__ushort_as_half((uint16_t)(d[1]>>16)));
                    acc[4]+=__half2float(__ushort_as_half((uint16_t)(d[2]&0xFFFF))); acc[5]+=__half2float(__ushort_as_half((uint16_t)(d[2]>>16)));
                    acc[6]+=__half2float(__ushort_as_half((uint16_t)(d[3]&0xFFFF))); acc[7]+=__half2float(__ushort_as_half((uint16_t)(d[3]>>16)));
                }
                #pragma unroll
                for (int k=0;k<8;k++) out[base+k] = __half_as_ushort(__float2half(acc[k]));
            }
        }
        if (threadIdx.x == 0) *self_seq = flag;
    } else {
        // ============ MODE 1: 2-shot all-to-all, 2(W-1)/W volume (2 RT) ============
        const int CHUNK_E = TILE_E / W;
        const int my_chunk_start = rank * CHUNK_E;
        const int my_chunk_end   = min((rank+1) * CHUNK_E, tend - tstart);
        // shot1: route group g to the buffer of the rank owning its chunk
        for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
            const int gabs  = tstart + 8*g;
            const int local = 8*g;
            const int c     = local / CHUNK_E;
            const int wcoff = local - c * CHUNK_E;
            int32x4_t d;
            d[0] = (int32_t)(in[gabs+0] | ((uint32_t)in[gabs+1] <<16));
            d[1] = (int32_t)(in[gabs+2] | ((uint32_t)in[gabs+3] <<16));
            d[2] = (int32_t)(in[gabs+4] | ((uint32_t)in[gabs+5] <<16));
            d[3] = (int32_t)(in[gabs+6] | ((uint32_t)in[gabs+7] <<16));
            uint16_t* dst = (uint16_t*)((uint8_t*)d_base[c] + OFF_P0 + (size_t)p*MAX_BLK*TILE_E*2 + (size_t)b*TILE_E*2) + (size_t)rank*CHUNK_E;
            int32x4_t r = BufferResource(dst, (uint32_t)P0_BYTES).descriptor;
            buffer_store_dwordx4(d, r, wcoff*2, 0, 0);
        }
        // All producer lanes, not just the flag writer, order their remote writes.
        if constexpr (Fenced) __threadfence_system();
        __syncthreads();
        if (threadIdx.x < W)
            __atomic_store_n((uint32_t*)((uint8_t*)d_base[threadIdx.x] + OFF_PF0 + (size_t)p*MAX_BLK*W*4) + (size_t)b*W + rank,
                             flag, __ATOMIC_RELEASE);
        __syncthreads();
        if (threadIdx.x < W && threadIdx.x != rank) {
            long sp = 0;
            uint32_t* mine = &self_pf0[threadIdx.x];
            while (__atomic_load_n(mine, __ATOMIC_ACQUIRE) != flag) {
                if (++sp > 400000000LL) {
                    if (atomicCAS(&s_timeout,0,1)==0 && diag) {
                        diag[0]=2; diag[1]=rank; diag[2]=b; diag[3]=flag;
                        diag[4]=__atomic_load_n(mine,__ATOMIC_RELAXED); diag[5]=threadIdx.x;
                    }
                    break; // every lane still reaches the next workgroup barrier
                }
            }
        }
        __syncthreads();
        if (s_timeout) { __builtin_trap(); return; } // uniform fatal exit
        // reduce my chunk: p1.slot[rank] = sum_t p0.slot[t][my chunk]
        for (int g = my_chunk_start/8 + threadIdx.x; g < my_chunk_end/8; g += KTHREADS) {
            const int wcoff = 8*g - rank*CHUNK_E;
            int32x4_t acc = mk4(0,0,0,0);
            #pragma unroll
            for (int j = 0; j < W; ++j) {
                int32x4_t r = BufferResource(self_p0 + (size_t)j*CHUNK_E, (uint32_t)P0_BYTES).descriptor;
                int32x4_t d = buffer_load_dwordx4(r, wcoff*2, 0, 0);
                acc = pk_add_f16(acc, d);
            }
            int32x4_t r = BufferResource(self_p1 + (size_t)rank*CHUNK_E, (uint32_t)P0_BYTES).descriptor;
            buffer_store_dwordx4(acc, r, wcoff*2, 0, 0);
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
                uint16_t* dst = (uint16_t*)((uint8_t*)d_base[j] + OFF_P1 + (size_t)p*MAX_BLK*TILE_E*2 + (size_t)b*TILE_E*2) + (size_t)rank*CHUNK_E;
                int32x4_t r = BufferResource(dst, (uint32_t)P0_BYTES).descriptor;
                buffer_store_dwordx4(d, r, wcoff*2, 0, 0);
            }
        }
        // All producer lanes, not just the flag writer, order their remote writes.
        if constexpr (Fenced) __threadfence_system();
        __syncthreads();
        if (threadIdx.x < W)
            __atomic_store_n((uint32_t*)((uint8_t*)d_base[threadIdx.x] + OFF_PF1 + (size_t)p*MAX_BLK*W*4) + (size_t)b*W + rank,
                             flag, __ATOMIC_RELEASE);
        __syncthreads();
        if (threadIdx.x < W && threadIdx.x != rank) {
            long sp = 0;
            uint32_t* mine = &self_pf1[threadIdx.x];
            while (__atomic_load_n(mine, __ATOMIC_ACQUIRE) != flag) {
                if (++sp > 400000000LL) {
                    if (atomicCAS(&s_timeout,0,1)==0 && diag) {
                        diag[0]=3; diag[1]=rank; diag[2]=b; diag[3]=flag;
                        diag[4]=__atomic_load_n(mine,__ATOMIC_RELAXED); diag[5]=threadIdx.x;
                    }
                    break; // every lane still reaches the next workgroup barrier
                }
            }
        }
        __syncthreads();
        if (s_timeout) { __builtin_trap(); return; } // uniform fatal exit
        // gather: out[i] = p1.slot[c(i)][wcoff]
        for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
            const int local = 8*g;
            const int c     = local / CHUNK_E;
            const int wcoff = local - c * CHUNK_E;
            int32x4_t r = BufferResource(self_p1 + (size_t)c*CHUNK_E, (uint32_t)P0_BYTES).descriptor;
            int32x4_t d = buffer_load_dwordx4(r, wcoff*2, 0, 0);
            #pragma unroll
            for (int k=0;k<8;k++) out[tstart + local + k] = (uint16_t)((d[k>>1] >> (16*(k&1))) & 0xFFFF);
        }
        if (threadIdx.x == 0) *self_seq = flag;
    }
}

// Ownership and lifecycle are process-local; Python coordinates the phases
// across the CPU group before any exporter allocation is released.
struct AluArComms {
    int rank=0, world=0, device=-1, twoshot_thresh=0;
    int64_t max_size=0;
    uint8_t* local_buf=nullptr;
    void* peer_buf[kMaxWorld]={};
    uint16_t** d_base=nullptr;
    uint32_t* dbg_buf=nullptr;
    bool ready=false, quiesced=false;
    bool serialized_graph=false, stream_bound=false, peer_mode=false;
    int probe_round=0;
    hipStream_t owner_stream=nullptr;
    c10::Device owner() const { return c10::Device(c10::DeviceType::CUDA, device); }

    void init(int64_t ws, int64_t rk, int64_t cap, int64_t dev, int64_t threshold, bool graph, bool experimental_peer) {
        TORCH_CHECK((ws==2 || ws==4) && rk>=0 && rk<ws, "ALU_AR: invalid group rank/size");
        TORCH_CHECK(cap>0 && cap<=MAX_N*2 && cap%16==0, "ALU_AR: invalid capacity");
        TORCH_CHECK(threshold>=0 && threshold<=MAX_N, "ALU_AR: invalid two-shot threshold");
        int count=0;
        ALU_AR_CHECK(hipGetDeviceCount(&count), "device count");
        TORCH_CHECK(dev>=0 && dev<count && dev<=std::numeric_limits<c10::DeviceIndex>::max(),
                    "ALU_AR: invalid visible device ordinal");
        world=(int)ws; rank=(int)rk; device=(int)dev; max_size=cap; twoshot_thresh=(int)threshold;
        serialized_graph=graph; peer_mode=experimental_peer;
        c10::DeviceGuard guard(owner());
        try {
            const size_t bytes=peer_mode?PEER_BUF_BYTES:BASE_BUF;
            ALU_AR_CHECK(hipExtMallocWithFlags((void**)&local_buf, bytes, hipDeviceMallocUncached),
                         "allocate uncached IPC buffer");
            ALU_AR_CHECK(hipMemset(local_buf,0,bytes), "zero IPC buffer");
            if(peer_mode){
                std::vector<uint32_t> seed(PROBE_BYTES/sizeof(uint32_t));
                for(size_t i=0;i<seed.size();i++) seed[i]=probe_seed(rank,(int)i);
                ALU_AR_CHECK(hipMemcpy(local_buf+OFF_PROBE_SEED,seed.data(),PROBE_BYTES,
                                       hipMemcpyHostToDevice),"initialize peer probe seed");
            }
            ALU_AR_CHECK(hipDeviceSynchronize(), "initialize IPC buffer");
            quiesced=true;
        } catch (...) {
            // Nothing has been exported yet. Best effort rollback; on a
            // fatal device error the worker/driver owns remaining allocations.
            if (local_buf) { (void)hipFree(local_buf); local_buf=nullptr; }
            throw;
        }
    }
    hipIpcMemHandle_t get_handle() const {
        c10::DeviceGuard guard(owner());
        TORCH_CHECK(local_buf, "ALU_AR: missing exporter allocation");
        hipIpcMemHandle_t h{};
        ALU_AR_CHECK(hipIpcGetMemHandle(&h,local_buf), "export IPC handle");
        return h;
    }
    void open_ipc_handles(const std::vector<hipIpcMemHandle_t>& hs) {
        TORCH_CHECK(local_buf && !ready && !d_base && hs.size()==(size_t)world,
                    "ALU_AR: invalid IPC bind state or handle count");
        for (int i=0;i<world;i++) TORCH_CHECK(!peer_buf[i], "ALU_AR: duplicate IPC bind");
        c10::DeviceGuard guard(owner());
        // Retain every successful mapping even if a later operation fails.
        // Only collective rollback may release the exported allocations.
        quiesced=false;
        for (int i=0;i<world;i++) {
            if(i==rank) { peer_buf[i]=local_buf; continue; }
            void* mapped=nullptr;
            ALU_AR_CHECK(hipIpcOpenMemHandle(&mapped,hs[i],hipIpcMemLazyEnablePeerAccess),
                         "import IPC handle");
            peer_buf[i]=mapped;
        }
        std::vector<uint16_t*> hb(world);
        for(int i=0;i<world;i++) hb[i]=(uint16_t*)peer_buf[i];
        ALU_AR_CHECK(hipMalloc(&d_base,sizeof(uint16_t*)*world), "allocate pointer table");
        ALU_AR_CHECK(hipMemcpy(d_base,hb.data(),sizeof(uint16_t*)*world,hipMemcpyHostToDevice),
                     "copy pointer table");
        ALU_AR_CHECK(hipMalloc(&dbg_buf,6*sizeof(uint32_t)), "allocate diagnostics");
        ALU_AR_CHECK(hipMemset(dbg_buf,0,6*sizeof(uint32_t)), "zero diagnostics");
        ALU_AR_CHECK(hipDeviceSynchronize(), "finish IPC bind");
        quiesced=true;
        ready=true;
    }
    bool probe(int round) {
        TORCH_CHECK(peer_mode && ready && !stream_bound && round==probe_round+1 &&
                    round<=PROBE_ROUNDS,"ALU_AR: invalid peer probe state");
        c10::DeviceGuard guard(owner());
        auto s=(hipStream_t)c10::cuda::getCurrentCUDAStream(device).stream();
        hipStreamCaptureStatus capture=hipStreamCaptureStatusNone;
        ALU_AR_CHECK(hipStreamIsCapturing(s,&capture),"peer probe capture status");
        TORCH_CHECK(capture==hipStreamCaptureStatusNone,"ALU_AR: peer probe requires eager startup");
        quiesced=false;
        ALU_AR_CHECK(hipMemsetAsync(dbg_buf,0,6*sizeof(uint32_t),s),"clear peer probe result");
        peer_probe<<<1,KTHREADS,0,s>>>(d_base,dbg_buf,rank,world,round);
        ALU_AR_CHECK(hipGetLastError(),"peer probe launch");
        ALU_AR_CHECK(hipStreamSynchronize(s),"peer probe execution");
        uint32_t status=0;
        ALU_AR_CHECK(hipMemcpy(&status,dbg_buf,sizeof(status),hipMemcpyDeviceToHost),"peer probe result");
        quiesced=true;
        if(status!=0) return false;
        probe_round=round;
        return true;
    }
    void quiesce() {
        c10::DeviceGuard guard(owner());
        ready=false;
        ALU_AR_CHECK(hipDeviceSynchronize(), "quiesce owning device");
        quiesced=true;
    }
    void close_peers() {
        TORCH_CHECK(quiesced && !ready, "ALU_AR: quiesce before closing IPC mappings");
        c10::DeviceGuard guard(owner());
        // Attempt all imports even if one close fails; retain failed mappings.
        hipError_t first=hipSuccess;
        for(int i=0;i<world;i++) {
            if(i==rank || !peer_buf[i]) continue;
            hipError_t status=hipIpcCloseMemHandle(peer_buf[i]);
            if(status==hipSuccess) peer_buf[i]=nullptr;
            else if(first==hipSuccess) first=status;
        }
        ALU_AR_CHECK(first, "close IPC imports");
        peer_buf[rank]=nullptr;
    }
    void destroy() {
        TORCH_CHECK(quiesced && !ready, "ALU_AR: quiesce before destroy");
        for(int i=0;i<world;i++) TORCH_CHECK(!peer_buf[i], "ALU_AR: close all IPC mappings first");
        c10::DeviceGuard guard(owner());
        if(d_base) { ALU_AR_CHECK(hipFree(d_base), "free pointer table"); d_base=nullptr; }
        if(dbg_buf) { ALU_AR_CHECK(hipFree(dbg_buf), "free diagnostics"); dbg_buf=nullptr; }
        // Host must have received every rank's successful close-peers vote.
        if(local_buf) { ALU_AR_CHECK(hipFree(local_buf), "free IPC exporter"); local_buf=nullptr; }
    }
    void allreduce(const void* in, void* out, int64_t numel, hipStream_t s) {
        TORCH_CHECK(ready && d_base && local_buf, "ALU_AR: communicator not ready");
        TORCH_CHECK(!peer_mode || probe_round==PROBE_ROUNDS,"ALU_AR: peer probe incomplete");
        TORCH_CHECK(numel>0 && numel<=MAX_N && numel<=max_size/2 && numel%8==0,
                    "ALU_AR: payload exceeds capacity or 16-byte alignment");
        TORCH_CHECK((uintptr_t)in%16==0 && (uintptr_t)out%16==0,
                    "ALU_AR: tensor address must be 16-byte aligned");
        hipStreamCaptureStatus capture=hipStreamCaptureStatusNone;
        ALU_AR_CHECK(hipStreamIsCapturing(s,&capture),"capture status");
        TORCH_CHECK(capture!=hipStreamCaptureStatusInvalidated,"ALU_AR: invalidated graph capture");
        if (!serialized_graph) {
            TORCH_CHECK(capture==hipStreamCaptureStatusNone,
                        "ALU_AR: graph capture requires explicit serialized graph contract");
            TORCH_CHECK(!stream_bound || s==owner_stream,
                        "ALU_AR: eager communicator is bound to one stream");
            owner_stream=s;
            stream_bound=true;
        }
        // Opt-in graphs cannot be serialized by a host lock at replay time.
        // Caller must order every capture/replay/eager submission per rank.
        int grid=(int)((numel+TILE_E-1)/TILE_E);
        int mode=numel>twoshot_thresh ? 1 : 0;
        quiesced=false;
        if(peer_mode)
            ALU_AR_run5<__half,true><<<grid,KTHREADS,0,s>>>(
                (const uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,world,rank,mode);
        else
            ALU_AR_run5<__half,false><<<grid,KTHREADS,0,s>>>(
                (const uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,world,rank,mode);
        ALU_AR_CHECK(hipGetLastError(),"kernel launch");
    }
};
} // namespace alu_ar

// Opaque monotonically allocated IDs instead of unchecked raw host pointers.
// pybind entry points hold the GIL; no registry lock or GPU sync on hot path.
static std::unordered_map<fptr_t,std::unique_ptr<alu_ar::AluArComms>> comms;
static fptr_t next_id=1;
static alu_ar::AluArComms* fp(fptr_t p) {
    auto it=comms.find(p);
    TORCH_CHECK(it!=comms.end(), "ALU_AR: invalid or destroyed communicator");
    return it->second.get();
}
int64_t qr_max_size(){ return (int64_t)alu_ar::MAX_N*2; }
int qr_2shot_threshold(){
    return alu_native::env_int("ALU_AR_2SHOT_THRESH",16384,0,alu_ar::MAX_N);
}
std::string qr_device_identity(int64_t device) {
    int count=0;
    ALU_AR_CHECK(hipGetDeviceCount(&count), "device count");
    TORCH_CHECK(device>=0 && device<count, "ALU_AR: invalid device ordinal");
    char pci[64]={};
    ALU_AR_CHECK(hipDeviceGetPCIBusId(pci,sizeof(pci),(int)device), "device PCI identity");
    TORCH_CHECK(pci[0], "ALU_AR: empty PCI identity");
    return pci;
}
// Resolve peers by HIP's visible PCI identity, not host-global ordinals.
// No global peer-enable side effects; IPC import performs the mapping.
bool qr_peer_access(int64_t device,const std::vector<std::string>& members){
    int count=0;
    ALU_AR_CHECK(hipGetDeviceCount(&count),"peer device count");
    TORCH_CHECK(device>=0 && device<count && (members.size()==2 || members.size()==4),
                "ALU_AR: invalid peer inventory");
    const auto own=qr_device_identity(device);
    int self=0;
    for(const auto& bdf:members){
        int match=-1;
        for(int i=0;i<count;i++) if(qr_device_identity(i)==bdf){
            TORCH_CHECK(match==-1,"ALU_AR: ambiguous visible peer identity");
            match=i;
        }
        TORCH_CHECK(match>=0,"ALU_AR: peer not visible by PCI identity");
        if(bdf==own){ ++self; continue; }
        int access=0;
        ALU_AR_CHECK(hipDeviceCanAccessPeer(&access,(int)device,match),"directional peer access");
        if(access!=1) return false;
    }
    TORCH_CHECK(self==1,"ALU_AR: owning device absent or duplicated in peer inventory");
    return true;
}
bool qr_peer_probe(fptr_t p,int round){ return fp(p)->probe(round); }
fptr_t init_custom_qr(int64_t rank,int64_t world,int64_t capacity,int64_t device,int64_t threshold,bool serialized_graph,bool peer_mode){
    TORCH_CHECK(next_id<std::numeric_limits<fptr_t>::max(), "ALU_AR: ID range exhausted");
    auto c=std::make_unique<alu_ar::AluArComms>();
    // Reserve registry storage before allocating IPC resources.
    const auto id=next_id++;
    auto it=comms.emplace(id,std::move(c)).first;
    try { it->second->init(world,rank,capacity,device,threshold,serialized_graph,peer_mode); }
    catch (...) { comms.erase(it); throw; }
    return id;
}
void qr_quiesce(fptr_t p){ fp(p)->quiesce(); }
void qr_close_peers(fptr_t p){ fp(p)->close_peers(); }
void qr_destroy(fptr_t p){ fp(p)->destroy(); comms.erase(p); }
torch::Tensor qr_get_handle(fptr_t p){
    auto h=fp(p)->get_handle();
    auto t=torch::empty({(int64_t)sizeof(h)},torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    std::memcpy(t.data_ptr(),&h,sizeof(h)); return t;
}
void qr_open_handles(fptr_t p,const std::vector<torch::Tensor>& hs){
    auto* c=fp(p);
    TORCH_CHECK(hs.size()==(size_t)c->world,"ALU_AR: wrong number of IPC handles");
    std::vector<hipIpcMemHandle_t> v;
    for(const auto& h:hs){
        TORCH_CHECK(h.device().is_cpu() && h.scalar_type()==torch::kUInt8 &&
                    h.dim()==1 && h.is_contiguous() && h.numel()==sizeof(hipIpcMemHandle_t),
                    "ALU_AR: invalid IPC handle storage");
        hipIpcMemHandle_t hh{};
        std::memcpy(&hh,h.data_ptr(),sizeof(hh)); v.push_back(hh);
    }
    for(size_t i=0;i<v.size();i++) for(size_t j=0;j<i;j++)
        TORCH_CHECK(std::memcmp(&v[i],&v[j],sizeof(v[i]))!=0,"ALU_AR: duplicate IPC handles");
    c->open_ipc_handles(v);
}
void qr_all_reduce(fptr_t p,torch::Tensor& in,torch::Tensor& out,int64_t quant,bool cast,int64_t stream=0){
    auto* c=fp(p);
    TORCH_CHECK(in.device()==c->owner() && out.device()==c->owner() &&
                in.is_contiguous() && out.is_contiguous() && in.sizes()==out.sizes(),
                "ALU_AR: matching contiguous tensors on the owning GPU required");
    TORCH_CHECK(in.scalar_type()==torch::kHalf && out.scalar_type()==torch::kHalf && quant==0 && !cast,
                "ALU_AR: FP16 only, no quantization or BF16 cast");
    TORCH_CHECK(!in.is_alias_of(out),"ALU_AR: input and output must not alias");
    c10::DeviceGuard guard(c->owner());
    auto s=(hipStream_t)c10::cuda::getCurrentCUDAStream(c->device).stream();
    TORCH_CHECK(!stream || stream==(int64_t)s,"ALU_AR: explicit stream must match owning device current stream");
    c->allreduce(in.data_ptr(),out.data_ptr(),out.numel(),s);
}
torch::Tensor qr_bufview(fptr_t p,int64_t j,int64_t n){
    auto* c=fp(p);
    TORCH_CHECK(c->local_buf && j>=0 && j<c->world && n>=0 && n<=alu_ar::MAX_N,
                "ALU_AR: invalid diagnostic buffer bounds");
    c10::DeviceGuard guard(c->owner());
    auto t=torch::empty({n},torch::TensorOptions().dtype(torch::kUInt16).device(torch::kCPU));
    if(n) ALU_AR_CHECK(hipMemcpy(t.data_ptr(),(uint16_t*)c->local_buf+(size_t)j*alu_ar::MAX_N,
                               (size_t)n*2,hipMemcpyDeviceToHost),"bufview copy");
    return t;
}
std::vector<int64_t> qr_diag(fptr_t p){
    auto* c=fp(p); std::vector<uint32_t> h(6,0);
    c10::DeviceGuard guard(c->owner());
    if(c->dbg_buf) ALU_AR_CHECK(hipMemcpy(h.data(),c->dbg_buf,6*sizeof(uint32_t),hipMemcpyDeviceToHost),"diagnostic copy");
    return {(int64_t)h[0],(int64_t)h[1],(int64_t)h[2],(int64_t)h[3],(int64_t)h[4],(int64_t)h[5]};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
    m.attr("QR_LIFECYCLE_ABI")=4;
    m.def("init_custom_qr",&init_custom_qr,py::arg("rank"),py::arg("world"),py::arg("capacity"),
          py::arg("device"),py::arg("threshold"),py::arg("serialized_graph"),py::arg("peer_mode")=false);
    m.def("qr_destroy",&qr_destroy);
    m.def("qr_peer_access",&qr_peer_access); m.def("qr_peer_probe",&qr_peer_probe);
    m.def("qr_quiesce",&qr_quiesce); m.def("qr_close_peers",&qr_close_peers);
    m.def("qr_get_handle",&qr_get_handle); m.def("qr_open_handles",&qr_open_handles);
    m.def("qr_device_identity",&qr_device_identity); m.def("qr_2shot_threshold",&qr_2shot_threshold);
    m.def("qr_all_reduce",&qr_all_reduce,py::arg("ptr"),py::arg("in"),py::arg("out"),py::arg("quant"),py::arg("cast"),py::arg("stream")=0);
    m.def("qr_max_size",&qr_max_size);
    m.def("qr_diag",&qr_diag); m.def("qr_bufview",&qr_bufview);
    m.def("ALU_AR_VERSION",[]{return "0.9.12-v5-lifecycle4";});
}
