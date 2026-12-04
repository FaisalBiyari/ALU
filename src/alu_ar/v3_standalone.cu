// SPDX-License-Identifier: GPL-3.0-or-later
// ALU_AR v3 standalone W=4 launcher (no torch.distributed, no NCCL).
// Allocates 4 uncached IPC buffers, opens handles, launches the kernel for a
// given N. Run with 4 MPI-free ranks: use hipIpcGetMemHandle + file exchange?
// Simpler: single process, 4 GPUs, launch the SAME kernel on each device with
// d_base pointing at all 4 buffers (each device owns its own buffer).
// This exercises the full kernel incl. W=4 flags without any NCCL.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>

// ---- constants (MUST match the .cu exactly) ----
static constexpr int   kMaxWorld = 8;
static constexpr int   MAX_N     = 200000;
static constexpr int   KTHREADS  = 256;
static constexpr int   GSTRIDE   = 8;
static constexpr int   TILE_E    = 8 * KTHREADS * GSTRIDE;
static constexpr int   MAX_BLK   = (MAX_N + TILE_E - 1) / TILE_E;
static constexpr size_t OFF_RECV  = 0;
static constexpr size_t RECV_BYTES= sizeof(uint16_t) * (size_t)kMaxWorld * MAX_N;
static constexpr size_t OFF_PFLAG = RECV_BYTES;
static constexpr size_t OFF_GFLAG = OFF_PFLAG + sizeof(uint32_t) * (size_t)kMaxWorld * MAX_BLK * kMaxWorld;
static constexpr size_t OFF_SEQ   = OFF_GFLAG + sizeof(uint32_t) * (size_t)MAX_BLK * kMaxWorld;
static constexpr size_t TOTAL_BUF = OFF_SEQ   + sizeof(uint32_t);

static constexpr uint32_t K_AUX = 0x31027000u;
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

// ---- kernel: IDENTICAL body to v3 (copy) ----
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

    if (threadIdx.x < W && threadIdx.x != rank) {
        long sp = 0;
        uint32_t* mine = &gflag_blk(b)[threadIdx.x];
        while (__atomic_load_n(mine, __ATOMIC_RELAXED) != flag - 1) {
            if (++sp > 20000000LL) { if (diag){diag[0]=3;diag[5]=rank;} return; }
        }
    }
    __syncthreads();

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

    for (int p = 0; p < W - 1; ++p) {
        const int partner = rank ^ (1 << p);
        uint32_t* my_pf    = pflag_p(p, b);
        uint32_t* peer_pf  = peer_pflag_p(p, partner, b);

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
        if (threadIdx.x < W)
            __atomic_store_n(peer_pf + rank, flag, __ATOMIC_RELEASE);
        __syncthreads();
        if (threadIdx.x == 0) {
            long sp = 0;
            uint32_t* mine = &my_pf[partner];
            while (__atomic_load_n(mine, __ATOMIC_RELAXED) != flag) {
                if (++sp > 20000000LL) { if (diag){diag[0]=4;diag[1]=rank;diag[2]=p;} return; }
            }
        }
        __syncthreads();
        __threadfence_system();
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

    for (int g = threadIdx.x; g < ngroups; g += KTHREADS) {
        const int gabs = tstart + 8*g;
        int32x4_t r = BufferResource(self_recv + (size_t)rank*MAX_N, (uint32_t)RECV_BYTES).descriptor;
        int32x4_t d = buffer_load_dwordx4(r, gabs*2, 0, 0);
        #pragma unroll
        for (int k=0;k<8;k++) out[gabs+k] = (uint16_t)((d[k>>1] >> (16*(k&1))) & 0xFFFF);
    }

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
    if (threadIdx.x == 0 && b == 0) diag[0]=5;   // completed
}

int main(int argc, char** argv){
    int W = (argc>1)? atoi(argv[1]) : 4;
    int N = (argc>2)? atoi(argv[2]) : 128;
    int iters = (argc>3)? atoi(argv[3]) : 3;
    printf("standalone W=%d N=%d iters=%d\n", W, N, iters);
    printf("TOTAL_BUF=%zu RECV=%zu PFLAG=%zu GFLAG=%zu SEQ=%zu\n",
           TOTAL_BUF, RECV_BYTES, OFF_PFLAG, OFF_GFLAG, OFF_SEQ);
    uint8_t* host_buf[8];
    void* peer_map[8][8];       // peer_map[a][b] = device a's view of device b's buffer
    uint16_t** d_dbase[8];
    uint16_t* d_in[8]; uint16_t* d_out[8]; uint32_t* d_diag[8];
    for (int a = 0; a < W; ++a) {
        hipSetDevice(a);
        hipExtMallocWithFlags((void**)&host_buf[a], TOTAL_BUF, hipDeviceMallocUncached);
        hipMemset(host_buf[a], 0, TOTAL_BUF);
        for (int b = 0; b < W; ++b) peer_map[a][b] = host_buf[b];   // same process: UVA, no IPC
        std::vector<uint16_t*> hb(W);
        for (int b = 0; b < W; ++b) hb[b] = (uint16_t*)peer_map[a][b];
        hipMalloc(&d_dbase[a], sizeof(uint16_t*)*W);
        hipMemcpy(d_dbase[a], hb.data(), sizeof(uint16_t*)*W, hipMemcpyHostToDevice);
        hipMalloc(&d_in[a], N*2); hipMalloc(&d_out[a], N*2); hipMalloc(&d_diag[a], 6*sizeof(uint32_t));
        // fill in[a] with a known pattern: element i = (i%1000 + a*1000) as fp16
        std::vector<uint16_t> hin(N);
        for (int i = 0; i < N; ++i) {
            float f = float(i % 997) * 0.01f + float(a) * 10.0f;
            __half h = __float2half(f);
            hin[i] = *reinterpret_cast<uint16_t*>(&h);
        }
        hipMemcpy(d_in[a], hin.data(), N*2, hipMemcpyHostToDevice);
        uint32_t zero[6] = {0,0,0,0,0,0};
        hipMemcpy(d_diag[a], zero, 6*sizeof(uint32_t), hipMemcpyHostToDevice);
    }
    hipError_t err = hipSuccess;
    for (int it = 0; it < iters; ++it) {
        for (int a = 0; a < W; ++a) {
            hipSetDevice(a);
            int grid = std::min(MAX_BLK, (N + TILE_E - 1)/TILE_E);
            ALU_AR_run3<__half><<<grid, KTHREADS>>>(d_in[a], d_out[a], d_dbase[a], d_diag[a], N, W, a);
            err = hipGetLastError();
            if (err != hipSuccess) { printf("it%d launch dev%d: %s\n", it,a,hipGetErrorString(err)); }
        }
        // sync all in order
        for (int a = 0; a < W; ++a) {
            hipSetDevice(a);
            hipError_t se = hipDeviceSynchronize();
            if (se != hipSuccess) { printf("it%d SYNC dev%d FAILED: %s\n", it,a,hipGetErrorString(se)); }
        }
        if (it == 0) {
            // verify dev0's out == sum of all ins
            std::vector<uint16_t> hout(N);
            hipSetDevice(0);
            hipMemcpy(hout.data(), d_out[0], N*2, hipMemcpyDeviceToHost);
            double maxd = 0;
            for (int i = 0; i < N; ++i) {
                float expect = 0;
                for (int a = 0; a < W; ++a) expect += float(i % 997) * 0.01f + float(a) * 10.0f;
                __half got = *reinterpret_cast<__half*>(&hout[i]);
                maxd = std::max(maxd, (double)std::abs(__half2float(got) - expect));
            }
            printf("it%d VERIFY maxdiff=%.4f %s\n", it, maxd, maxd < 0.5 ? "PASS" : "FAIL");
            for (int a = 0; a < W; ++a) {
                std::vector<uint32_t> hd(6);
                hipSetDevice(a); hipMemcpy(hd.data(), d_diag[a], 6*sizeof(uint32_t), hipMemcpyDeviceToHost);
                printf("  dev%d diag=[%u,%u,%u,%u,%u,%u]\n", a, hd[0],hd[1],hd[2],hd[3],hd[4],hd[5]);
            }
        }
    }
    printf("DONE err=%s\n", hipGetErrorString(err));
    return 0;
}
