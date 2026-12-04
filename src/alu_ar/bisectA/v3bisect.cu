// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// ALU_AR v3 — from-scratch All-Reduce / Quick-Reduce for AMD gfx1030 (RDNA2)
// ALU Platform kernel (genuine from-scratch, ALU_AR_* labels).
//
// Evolution:
//   v1: 1 workgroup, 1-phase all-to-all PUSH + reduce.
//       Wins the reference stack at <=8KB; latency-bound (256 threads) at >=16KB.
//   v2: multi-block (13), 1-phase all-to-all per block, per-block flags.
//       Fixed v1's large-size latency, but all-to-all = W-1=3 remote pushes
//       per block per call: 3x the message volume of a ring, and the
//       off-diagonal (cross-Duo-card) IFLB paths are the slow links.
//   v3: 2-PHASE HYPERCUBE (my design; same O(W-1) message count as the reference stack's
//       ring, but phases are concurrent and symmetric — no sequential ring
//       steps). Each rank pushes to exactly ONE partner per phase and
//       receives from exactly ONE partner, then sums locally.
//
// For W=4: phase0 partner = rank ^ 1  (0<->1, 2<->3  = in-card IFLB links),
//          phase1 partner = rank ^ 2  (0<->2, 1<->3  = off-card links).
// Both phases run the same code; each phase = push + handshake + sum.
// 2 phases x (1 push + 1 recv) = 4 messages/rank = same as ring, but no
// step-serialization: rank 0's phase1 push and rank 2's phase1 push are
// independent, and the reduce after phase1 sees all 4 contributions.
//
// Per-block tile = 8*KTHREADS*GSTRIDE elements; grid = min(LAUNCH_MAX,
// divceil(N, TILE_E)). Block b of rank r only talks to block b of partners.
//
// Buffer per rank (hipExtMallocWithFlags UNCACHED — P2P-coherent flags on
// this IFLB path without cache-bypass intrinsics; data uses raw buffer
// intrinsics for speed):
//   [ recv  : W*MAX_N uint16 ]         slot s = "contributions owned by rank s"
//                                      (after all phases, slot r = full sum)
//   [ pflag : W*MAX_BLK*W uint32 ]     pflag[phase][b][partner] = data for
//                                      (this phase, this block) arrived
//   [ gflag : W*MAX_BLK*W uint32 ]     gflag[b][t] = peer t's READ-DONE (all
//                                      phases of this call) — protects the
//                                      shared recv slots against the next call
//   [ seq   : 1 uint32 ]               device sequence counter (graph-replay)
//
// PROTOCOL per block b (256 threads), for phase p in 0..W-1 (W=4 -> 0,1):
//   partner = rank ^ (1 << p)
//   slot_r  = recv[rank], slot_p = recv[partner]
//   PHASE 0: copy my input[tile] -> slot_r[tile]          (local store)
//   PHASE p (push+recv, in any order — they target different slots):
//     a) threadfence; push slot_r[tile] -> peer.partner... i.e. push MY slot_r
//        contents into the PARTNER's slot_r slot:
//        peer = d_base[partner]; dst = peer.recv + rank*MAX_N + tile
//     b) fence; RELEASE pflag_p[b][partner] = flag to the partner's pflag
//        region (index: pflag_p[b][rank] on the partner's side); spin own
//        pflag_p[b][rank] == flag (partner's phase-p push of ITS slot arrived
//        in my slot_p)
//     c) fence; sum: slot_r[i] += slot_p[i]  (raw load slot_p, raw store slot_r)
//   After last phase:
//     d) slot_r holds sum_j in_j  -> write out[tile] = slot_r[tile] (raw load)
//     e) fence; RELEASE gflag[b][rank] = flag to each peer; spin own
//        gflag[b][t] == flag for all t   (READ-DONE: no rank's NEXT call may
//        overwrite its slot_r until every peer finished reading this call)
//
// CORRECTNESS / RACE PROOF (same structure as v2's, plus slot-disjointness):
//   * Within a phase, slot_r (mine) and slot_p (partner's) are DISTINCT
//     buffer regions: the push writes the peer's slot_r, the read uses my
//     slot_p — no self-race; the handshake (fence->RELEASE->spin) orders
//     the push's data before the flag, and the post-spin fence makes the
//     data visible to the sum's loads.
//   * Phases: phase p+1's push reads slot_r AFTER phase p's sum stored it;
//     same block, same threads, ordered by __syncthreads + fence. A peer
//     can only need my slot_r for phase p+1's push once it has finished
//     phase p (it must spin on its own pflag_p first) — and my phase p
//     sum completed before my phase p+1 push (local order).
//   * Cross-call: the next call's phase 0 overwrites MY slot_r; the peer
//     last READS my slot_r in its final phase (slot_p = my slot_r for the
//     partner of its last phase... actually each peer reads my slot_r in
//     EXACTLY one phase: the phase where I am the partner). All peers finish
//     reading by their final phase; the gflag gate (step e) is published
//     AFTER the out write, and the next call cannot start (kernel launch
//     order is per-stream; but a FASTER rank could be in call k+1 while a
//     SLOWER rank is still in call k). The gflag gate handles exactly that:
//     call k+1's phase 0 (the first writer of slot_r) is preceded by the
//     call k+1 kernel's start, but the WRITE in phase 0 must not race call
//     k's final reads -> the gflag spin at call k's end must complete before
//     call k+1's phase 0 write. Both are in the same kernel stream per rank,
//     BUT the gate is INTER-rank: rank A's call k+1 phase 0 write to A.slot_r
//     races rank B's call k read of A.slot_r. So A's call k+1 kernel must
//     wait for B's call k gflag. => the gflag SPIN must be the FIRST thing
//     in call k+1 (before phase 0 writes), not the last of call k.
//     IMPLEMENTATION: each call begins with a "gate-in" spin on the gflag
//     values published by the PREVIOUS call (flag = prev_seq), THEN does
//     phase 0. The final phase of call k publishes gflag = seq_k+1... we use
//     flag values: call with device-seq S publishes gflag=S at its end; the
//     next call (seq S+1) spins on gflag==S at its start. Self-consistent
//     with the graph-replay device seq (recomputed each replay).
//     Cycle-freedom: same well-founded argument as v2 (each rank's call k+1
//     gate waits only on call k's gate-publish, which is strictly later in
//     the same call than any read of shared data; within-call waits are
//     single round-trips). Max skew <= 1 call.
//
// CUDA graph capture: device seq counter (re-executes per replay) -> fresh
// flag values per replay; the gate-in spin waits for the previous replay's
// publish. Host-baked seq would re-pass on replay 2 and race.
//
// fp16 native; bf16 via bit-decode + fp32 accumulate (NO emulated bf16
// compute). fp32 accumulation throughout.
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
static constexpr int   MAX_N     = 200000;     // half elements (400KB) >= wheel's 320KB boundary
static constexpr int   KTHREADS  = 256;
static constexpr int   GSTRIDE   = 8;          // groups per thread per pass
static constexpr int   TILE_E    = 8 * KTHREADS * GSTRIDE;   // 16384 elements/block
static constexpr int   MAX_BLK   = (MAX_N + TILE_E - 1) / TILE_E;   // 13
static constexpr int   LAUNCH_MAX= MAX_BLK;
static constexpr size_t OFF_RECV  = 0;
static constexpr size_t RECV_BYTES= sizeof(uint16_t) * (size_t)kMaxWorld * MAX_N;
static constexpr size_t OFF_PFLAG = RECV_BYTES;   // W phases * MAX_BLK * W
static constexpr size_t OFF_GFLAG = OFF_PFLAG + sizeof(uint32_t) * (size_t)kMaxWorld * MAX_BLK * kMaxWorld;
static constexpr size_t OFF_SEQ   = OFF_GFLAG + sizeof(uint32_t) * (size_t)MAX_BLK * kMaxWorld;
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

template <typename T>
__global__ void __launch_bounds__(KTHREADS)
ALU_AR_run3(
    const uint16_t* __restrict__ in,
    uint16_t*       __restrict__ out,
    uint16_t**      __restrict__ d_base,
    uint32_t*       __restrict__ diag,
    int N, int W, int rank)
{
    const int b      = blockIdx.x;
    const int tstart = b * TILE_E;
    const int tend   = min(tstart + TILE_E, N);
    const int ngroups= (tend - tstart) >> 3;

    uint8_t*  self_base  = (uint8_t*)d_base[rank];
    uint16_t* self_recv  = (uint16_t*)(self_base + OFF_RECV);
    uint32_t* self_seq   = (uint32_t*)(self_base + OFF_SEQ);
    // flag regions (per phase p: phase p's flags live at OFF_PFLAG + p*MAX_BLK*W*4)
    auto pflag_p = [&](int p, int blk) -> uint32_t* {
        return (uint32_t*)(self_base + OFF_PFLAG + (size_t)p*MAX_BLK*W*4) + blk*W;
    };
    auto gflag_blk = [&](int blk) -> uint32_t* {
        return (uint32_t*)(self_base + OFF_GFLAG) + blk*W;
    };
    auto peer_pflag_p = [&](int p, int peer, int blk) -> uint32_t* {
        return (uint32_t*)((uint8_t*)d_base[peer] + OFF_PFLAG + (size_t)p*MAX_BLK*W*4) + blk*W;
    };
    auto peer_gflag_blk = [&](int peer, int blk) -> uint32_t* {
        return (uint32_t*)((uint8_t*)d_base[peer] + OFF_GFLAG) + blk*W;
    };

    __shared__ uint32_t s_flag;
    if (threadIdx.x == 0) s_flag = *self_seq + 1;
    __syncthreads();
    const uint32_t flag = s_flag;
    if(threadIdx.x==0 && b==0) diag[0]=1;   // entered

    // ---- GATE-IN: wait for the PREVIOUS call's read-done from all peers.
    // (call k's kernel must not write slot_r while call k-1 readers linger.)
    // Each peer t (t != rank) wrote gflag[b][t] = flag-1 at the end of its
    // previous call. Self slot [rank] is never written — skip it. First call:
    // flag==1, flag-1==0 == initial gflag -> passes immediately. Graph replay:
    // the previous replay published its flag; this replay's flag = prev+1.
    if (threadIdx.x < W && threadIdx.x != rank) {
        long sp = 0;
        uint32_t* mine = &gflag_blk(b)[threadIdx.x];
        while (__atomic_load_n(mine, __ATOMIC_RELAXED) != flag - 1) {
            if (++sp > 400000000LL) {
                if (diag) { diag[0]=3; diag[1]=rank; diag[2]=b; diag[3]=flag;
                            diag[4]=__atomic_load_n(mine,__ATOMIC_RELAXED); diag[5]=threadIdx.x; }
                return;
            }
        }
    }
    __syncthreads();
    if(threadIdx.x==0 && b==0) diag[0]=2;   // gate-in done

    // ---- PHASE 0: input -> slot_r (local)
    if (threadIdx.x < ngroups) {
        const int gabs = tstart + 8*threadIdx.x;
        int32x4_t d;
        d[0] = (int32_t)(in[gabs+0] | ((uint32_t)in[gabs+1] <<16));
        d[1] = (int32_t)(in[gabs+2] | ((uint32_t)in[gabs+3] <<16));
        d[2] = (int32_t)(in[gabs+4] | ((uint32_t)in[gabs+5] <<16));
        d[3] = (int32_t)(in[gabs+6] | ((uint32_t)in[gabs+7] <<16));
        int32x4_t r = BufferResource(self_recv + (size_t)rank*MAX_N, (uint32_t)RECV_BYTES).descriptor;
        buffer_store_dwordx4(d, r, gabs*2, 0, 0);
    }
    __threadfence_system();
    __syncthreads();
    __threadfence_system();

    // ---- PHASES p = 0..W-1: push slot_r to partner's slot_r; recv+sum slot_p
    for (int p = 0; p < 1; ++p) {   // BISECT: phase0 only
        const int partner = rank ^ (1 << p);
        uint32_t* my_pf    = pflag_p(p, b);
        uint32_t* peer_pf  = peer_pflag_p(p, partner, b);

        // a) push MY slot_r[tile] into partner's slot_r[tile]
        for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
            const int gabs = tstart + 8*g;
            int32x4_t r = BufferResource(self_recv + (size_t)rank*MAX_N, (uint32_t)RECV_BYTES).descriptor;
            int32x4_t d = buffer_load_dwordx4(r, gabs*2, 0, 0);
            int32x4_t rr = BufferResource((uint16_t*)d_base[partner] + OFF_RECV + (size_t)rank*MAX_N,
                                          (uint32_t)RECV_BYTES).descriptor;
            buffer_store_dwordx4(d, rr, gabs*2, 0, 0);
        }
        __threadfence_system();
        __syncthreads();
        __threadfence_system();
        // b) publish pflag to partner (slot_r arrived at partner); spin own
        //    pflag[partner] (partner's slot arrived in my slot_p). ONLY the
        //    partner writes my pflag_p this phase — spin on that slot alone.
        if (threadIdx.x < W)
            __atomic_store_n(peer_pf + rank, flag, __ATOMIC_RELEASE);
        __syncthreads();
        if (threadIdx.x == 0) {
            long sp = 0;
            uint32_t* mine = &my_pf[partner];
            while (__atomic_load_n(mine, __ATOMIC_RELAXED) != flag) {
                if (++sp > 400000000LL) {
                    if (diag) { diag[0]=4; diag[1]=rank; diag[2]=b*100+p; diag[3]=flag;
                                diag[4]=__atomic_load_n(mine,__ATOMIC_RELAXED); diag[5]=threadIdx.x; }
                    return;
                }
            }
        }
        __syncthreads();
        __threadfence_system();   // partner's data visible
        // c) sum slot_r += slot_p (raw dwordx4 loads; both slots local+uncached)
        for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
            const size_t base = (size_t)tstart + 8*g;
            int32x4_t rs = BufferResource(self_recv + (size_t)rank*MAX_N, (uint32_t)RECV_BYTES).descriptor;
            int32x4_t rp = BufferResource(self_recv + (size_t)partner*MAX_N, (uint32_t)RECV_BYTES).descriptor;
            int32x4_t ds = buffer_load_dwordx4(rs, base*2, 0, 0);
            int32x4_t dp = buffer_load_dwordx4(rp, base*2, 0, 0);
            int32x4_t d;
            #pragma unroll
            for (int k=0;k<4;k++){
                float lo = Cvt<T>::from_bits((uint16_t)(ds[k] & 0xFFFF))
                         + Cvt<T>::from_bits((uint16_t)(dp[k] & 0xFFFF));
                float hi = Cvt<T>::from_bits((uint16_t)(ds[k] >> 16))
                         + Cvt<T>::from_bits((uint16_t)(dp[k] >> 16));
                d[k] = (int32_t)(Cvt<T>::to_bits(lo) | ((uint32_t)Cvt<T>::to_bits(hi) << 16));
            }
            int32x4_t rr = BufferResource(self_recv + (size_t)rank*MAX_N, (uint32_t)RECV_BYTES).descriptor;
            buffer_store_dwordx4(d, rr, base*2, 0, 0);
        }
        __threadfence_system();
        __syncthreads();
        __threadfence_system();
    }
    if(threadIdx.x==0 && b==0) diag[0]=3;   // all phases done

    // ---- OUT: slot_r now holds sum_j in_j -> out[tile] (raw bit copy;
    // the sum is already in dtype T — no re-conversion)
    for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
        const int gabs = tstart + 8*g;
        int32x4_t r = BufferResource(self_recv + (size_t)rank*MAX_N, (uint32_t)RECV_BYTES).descriptor;
        int32x4_t d = buffer_load_dwordx4(r, gabs*2, 0, 0);
        #pragma unroll
        for (int k=0;k<8;k++) out[gabs+k] = (uint16_t)((d[k>>1] >> (16*(k&1))) & 0xFFFF);
    }

    // ---- GATE-OUT: publish read-done to every peer so their NEXT call's
    // gate-in can pass (their next phase-0 write to my slot_r is safe).
    __threadfence_system();
    __syncthreads();
    __threadfence_system();
    if (threadIdx.x == 0)
        for (int t = 0; t < W; ++t) {
            if (t == rank) continue;
            __atomic_store_n(peer_gflag_blk(t, b) + rank, flag, __ATOMIC_RELEASE);
        }
    __syncthreads();
    __threadfence_system();
    if (threadIdx.x == 0 && b == 0) *self_seq = flag;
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
        if(is_bf16) ALU_AR_run3<__hip_bfloat16><<<grid,KTHREADS,0,s>>>((uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,world,rank);
        else        ALU_AR_run3<__half><<<grid,KTHREADS,0,s>>>((uint16_t*)in,(uint16_t*)out,d_base,dbg_buf,(int)numel,world,rank);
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
    m.def("qr_diag",&qr_diag); m.def("qr_bufview",&qr_bufview); m.def("ALU_AR_VERSION",[]{return "0.9.12-v3";});
}
