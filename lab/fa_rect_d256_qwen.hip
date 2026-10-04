#include "../package/csrc/alu_compiler_policy.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(x) do { \
    hipError_t e_ = (x); \
    if(e_ != hipSuccess) { \
        std::printf( \
            "HIP ERROR %s line %d\n", \
            hipGetErrorString(e_), \
            __LINE__ \
        ); \
        std::exit(1); \
    } \
} while(0)

typedef _Float16 half2_t
    __attribute__((ext_vector_type(2)));

typedef _Float16 half8_t
    __attribute__((ext_vector_type(8)));

// ============================================================
// DPP reduction across one 16-lane logical row.
// ============================================================

template<int CTRL>
__device__ __forceinline__
float dpp_move(float x)
{
    int i = __builtin_bit_cast(int, x);

    int r =
        __builtin_amdgcn_update_dpp(
            0,
            i,
            CTRL,
            0xF,
            0xF,
            false
        );

    return __builtin_bit_cast(float, r);
}

__device__ __forceinline__
float red_max_dpp(float x)
{
    x = fmaxf(x, dpp_move<0xB1>(x));
    x = fmaxf(x, dpp_move<0x4E>(x));
    x = fmaxf(x, dpp_move<0x141>(x));
    x = fmaxf(x, dpp_move<0x140>(x));
    return x;
}

__device__ __forceinline__
float red_sum_dpp(float x)
{
    x += dpp_move<0xB1>(x);
    x += dpp_move<0x4E>(x);
    x += dpp_move<0x141>(x);
    x += dpp_move<0x140>(x);
    return x;
}

// ============================================================
// Qwen3.8 TP4 rank-local parameters.
// ============================================================

struct RP {
    const _Float16* Q;
    const _Float16* K;
    const _Float16* V;
    _Float16* O;

    int SQ;
    int SK;
    int gqa;
    int NH;

    float scale;
};

static constexpr int HD = 256;
static constexpr int BC = 32;

// ============================================================
// Current production structure: BR64 / BC32.
//
// Dense causal fp16 specialization matching the relevant
// fa_forward path, including:
//
//   K write swizzle
//   V write swizzle
//   interleaved K key mapping
//   packed P
//   DINT V reads / output layout
//   bottom-right causal alignment for SQ != SK
// ============================================================

template<int BR>
__global__ __launch_bounds__(256)
void production_rect_k(RP p)
{
    constexpr int QPT = BR / 16;
    constexpr int KPT = BC / 16;
    constexpr int DPT = HD / 16;
    constexpr int HH  = HD / 2;
    constexpr int BCH = BC / 2;

    constexpr float LOG2E = 1.442695041f;

    static_assert(KPT == 2);

    const int t  = threadIdx.x;
    const int tx = t & 15;
    const int ty = t >> 4;

    const int h   = blockIdx.y;
    const int kvh = h / p.gqa;

    const int qb = blockIdx.x * BR;

    if(qb >= p.SQ)
        return;

    const int delta =
        p.SK - p.SQ;

    const float scale2 =
        p.scale * LOG2E;

    constexpr int QS_B =
        HH * BR * 4;

    constexpr int KS_B =
        HH * BC * 4;

    constexpr int VS_B =
        BCH * HD * 4;

    static_assert(
        QS_B + KS_B + VS_B <= 64 * 1024
    );

    __shared__ char pool[
        QS_B + KS_B + VS_B
    ];

    half2_t* Qs =
        (half2_t*)pool;

    half2_t* Ks =
        (half2_t*)(pool + QS_B);

    half2_t* Vs =
        (half2_t*)(pool + QS_B + KS_B);

    _Float16* Ps =
        (_Float16*)Ks;

    half2_t* Pp =
        (half2_t*)Ps;

    #define QSA(dh,q) \
        Qs[(dh) * BR + (q)]

    #define KSA(dh,kc) \
        Ks[(dh) * BC + ((kc) ^ ((dh) & 31))]

    #define VSA(kh,d) \
        Vs[(kh) * HD + ((d) ^ (((d) >> 4) & 7))]

    #define PPA(kh,q) \
        Pp[(kh) * BR + (q)]

    const _Float16* Qb =
        p.Q +
        (long long)h * p.SQ * HD;

    const _Float16* Kb =
        p.K +
        (long long)kvh * p.SK * HD;

    const _Float16* Vb =
        p.V +
        (long long)kvh * p.SK * HD;

    // Q -> LDS once.

    for(
        int e = t;
        e < BR * (HD / 8);
        e += 256
    ){
        int dg = e % (HD / 8);
        int q  = e / (HD / 8);
        int sq = qb + q;

        half8_t a =
            sq < p.SQ
            ? *(const half8_t*)(
                Qb +
                (long long)sq * HD +
                dg * 8
              )
            : half8_t{0,0,0,0,0,0,0,0};

        #pragma unroll
        for(int m=0; m<4; m++)
            QSA(dg * 4 + m, q) =
                half2_t{
                    a[2*m],
                    a[2*m+1]
                };
    }

    float acco[QPT][DPT];
    float rm[QPT];
    float rl[QPT];

    #pragma unroll
    for(int i=0; i<QPT; i++){
        rm[i] = -1e30f;
        rl[i] = 0.f;

        #pragma unroll
        for(int e=0; e<DPT; e++)
            acco[i][e] = 0.f;
    }

    __syncthreads();

    int kmax =
        qb + BR - 1 + delta;

    if(kmax >= p.SK)
        kmax = p.SK - 1;

    for(int kb=0; kb<=kmax; kb+=BC){

        const bool diag =
            (kb + BC - 1) >=
            (qb + delta);

        __syncthreads();

        // K -> LDS.

        constexpr int NK =
            (BC * (HD / 8) + 255) / 256;

        #pragma unroll
        for(int it=0; it<NK; it++){
            int e = t + it * 256;

            if(e < BC * (HD / 8)){
                int dg = e % (HD / 8);
                int kc = e / (HD / 8);
                int sk = kb + kc;

                half8_t a =
                    sk < p.SK
                    ? *(const half8_t*)(
                        Kb +
                        (long long)sk * HD +
                        dg * 8
                      )
                    : half8_t{0,0,0,0,0,0,0,0};

                #pragma unroll
                for(int m=0; m<4; m++)
                    KSA(dg * 4 + m, kc) =
                        half2_t{
                            a[2*m],
                            a[2*m+1]
                        };
            }
        }

        // V -> LDS.

        constexpr int NV =
            (BCH * (HD / 8) + 255) / 256;

        #pragma unroll
        for(int it=0; it<NV; it++){
            int e = t + it * 256;

            if(e < BCH * (HD / 8)){
                int dg = e % (HD / 8);
                int kh = e / (HD / 8);

                int s0 = kb + 2 * kh;
                int s1 = s0 + 1;
                int d0 = dg * 8;

                half8_t a =
                    s0 < p.SK
                    ? *(const half8_t*)(
                        Vb +
                        (long long)s0 * HD +
                        d0
                      )
                    : half8_t{0,0,0,0,0,0,0,0};

                half8_t b =
                    s1 < p.SK
                    ? *(const half8_t*)(
                        Vb +
                        (long long)s1 * HD +
                        d0
                      )
                    : half8_t{0,0,0,0,0,0,0,0};

                #pragma unroll
                for(int m=0; m<8; m++)
                    VSA(kh, d0 + m) =
                        half2_t{
                            a[m],
                            b[m]
                        };
            }
        }

        __syncthreads();

        // GEMM1.

        float accs[QPT][KPT];

        #pragma unroll
        for(int i=0; i<QPT; i++)
            #pragma unroll
            for(int j=0; j<KPT; j++)
                accs[i][j] = 0.f;

        #pragma unroll 4
        for(int dh=0; dh<HH; dh++){

            half2_t kv[KPT];
            half2_t qv[QPT];

            #pragma unroll
            for(int j=0; j<KPT; j++)
                kv[j] =
                    KSA(
                        dh,
                        (j >> 1) * 32
                        + 2 * tx
                        + (j & 1)
                    );

            #pragma unroll
            for(int i=0; i<QPT; i++)
                qv[i] =
                    QSA(
                        dh,
                        ty * QPT + i
                    );

            #pragma unroll
            for(int i=0; i<QPT; i++)
                #pragma unroll
                for(int j=0; j<KPT; j++)
                    accs[i][j] =
                        __builtin_amdgcn_fdot2(
                            qv[i],
                            kv[j],
                            accs[i][j],
                            false
                        );
        }

        __syncthreads();

        // Online softmax + packed P.

        #pragma unroll
        for(int i=0; i<QPT; i++){

            const int qq =
                qb + ty * QPT + i;

            float sj[KPT];
            float lmax = -1e30f;

            #pragma unroll
            for(int j=0; j<KPT; j++){

                const int key =
                    kb
                    + (j >> 1) * 32
                    + 2 * tx
                    + (j & 1);

                float sv =
                    accs[i][j] * scale2;

                if(
                    diag &&
                    key > qq + delta
                )
                    sv = -1e30f;

                sj[j] = sv;

                lmax =
                    fmaxf(lmax, sv);
            }

            lmax =
                red_max_dpp(lmax);

            const float mnew =
                fmaxf(rm[i], lmax);

            const float corr =
                (mnew > rm[i])
                ? __builtin_amdgcn_exp2f(
                    rm[i] - mnew
                  )
                : 1.f;

            float lsum = 0.f;

            #pragma unroll
            for(int j=0; j<KPT; j++){
                float pj =
                    __builtin_amdgcn_exp2f(
                        sj[j] - mnew
                    );

                sj[j] = pj;
                lsum += pj;
            }

            lsum =
                red_sum_dpp(lsum);

            rl[i] =
                rl[i] * corr + lsum;

            rm[i] =
                mnew;

            if(corr != 1.f){
                #pragma unroll
                for(int e=0; e<DPT; e++)
                    acco[i][e] *= corr;
            }

            #pragma unroll
            for(int j=0; j<KPT; j+=2)
                PPA(
                    (j >> 1) * 16 + tx,
                    ty * QPT + i
                ) =
                    half2_t{
                        (_Float16)sj[j],
                        (_Float16)sj[j+1]
                    };
        }

        __syncthreads();

        // GEMM2.

        #pragma unroll 4
        for(int kh=0; kh<BCH; kh++){

            half2_t pv[QPT];
            half2_t vv[DPT];

            #pragma unroll
            for(int i=0; i<QPT; i++)
                pv[i] =
                    PPA(
                        kh,
                        ty * QPT + i
                    );

            #pragma unroll
            for(int e=0; e<DPT; e++)
                vv[e] =
                    VSA(
                        kh,
                        e * 16 + tx
                    );

            #pragma unroll
            for(int i=0; i<QPT; i++)
                #pragma unroll
                for(int e=0; e<DPT; e++)
                    acco[i][e] =
                        __builtin_amdgcn_fdot2(
                            pv[i],
                            vv[e],
                            acco[i][e],
                            false
                        );
        }
    }

    _Float16* Ob =
        p.O +
        (long long)h * p.SQ * HD;

    #pragma unroll
    for(int i=0; i<QPT; i++){

        int qq =
            qb + ty * QPT + i;

        if(qq >= p.SQ)
            continue;

        float inv =
            rl[i] > 0.f
            ? 1.f / rl[i]
            : 0.f;

        #pragma unroll
        for(int e=0; e<DPT; e++)
            Ob[
                (long long)qq * HD
                + e * 16
                + tx
            ] =
                (_Float16)(
                    acco[i][e] * inv
                );
    }

    #undef QSA
    #undef KSA
    #undef VSA
    #undef PPA
}

// ============================================================
// Phase-separated K/V, BR80.
//
// Q = 40 KB
// K-or-V scratch = 16 KB
// P = 5 KB
//
// Total = 61 KB.
// ============================================================

template<int BR>
__global__ __launch_bounds__(256)
void phase_rect_k(RP p)
{
    constexpr int QPT = BR / 16;
    constexpr int KPT = BC / 16;
    constexpr int DPT = HD / 16;
    constexpr int HH  = HD / 2;
    constexpr int BCH = BC / 2;

    constexpr float LOG2E = 1.442695041f;

    static_assert(BR == 80);
    static_assert(KPT == 2);

    const int t  = threadIdx.x;
    const int tx = t & 15;
    const int ty = t >> 4;

    const int h   = blockIdx.y;
    const int kvh = h / p.gqa;

    const int qb =
        blockIdx.x * BR;

    if(qb >= p.SQ)
        return;

    const int delta =
        p.SK - p.SQ;

    const float scale2 =
        p.scale * LOG2E;

    constexpr int QS_B =
        HH * BR * 4;

    constexpr int XS_B =
        HH * BC * 4;

    constexpr int PS_B =
        BC * BR * 2;

    static_assert(
        QS_B + XS_B + PS_B <=
        64 * 1024
    );

    __shared__ char pool[
        QS_B + XS_B + PS_B
    ];

    half2_t* Qs =
        (half2_t*)pool;

    half2_t* Xs =
        (half2_t*)(pool + QS_B);

    half2_t* Ks = Xs;
    half2_t* Vs = Xs;

    half2_t* Pp =
        (half2_t*)(
            pool + QS_B + XS_B
        );

    #define QSA(dh,q) \
        Qs[(dh) * BR + (q)]

    #define KSA(dh,kc) \
        Ks[(dh) * BC + ((kc) ^ ((dh) & 31))]

    #define VSA(kh,d) \
        Vs[(kh) * HD + ((d) ^ (((d) >> 4) & 7))]

    #define PPA(kh,q) \
        Pp[(kh) * BR + (q)]

    const _Float16* Qb =
        p.Q +
        (long long)h * p.SQ * HD;

    const _Float16* Kb =
        p.K +
        (long long)kvh * p.SK * HD;

    const _Float16* Vb =
        p.V +
        (long long)kvh * p.SK * HD;

    for(
        int e=t;
        e<BR*(HD/8);
        e+=256
    ){
        int dg=e%(HD/8);
        int q=e/(HD/8);
        int sq=qb+q;

        half8_t a =
            sq<p.SQ
            ? *(const half8_t*)(
                Qb +
                (long long)sq*HD +
                dg*8
              )
            : half8_t{0,0,0,0,0,0,0,0};

        #pragma unroll
        for(int m=0;m<4;m++)
            QSA(dg*4+m,q)=
                half2_t{
                    a[2*m],
                    a[2*m+1]
                };
    }

    float acco[QPT][DPT];
    float rm[QPT];
    float rl[QPT];

    #pragma unroll
    for(int i=0;i<QPT;i++){
        rm[i]=-1e30f;
        rl[i]=0.f;

        #pragma unroll
        for(int e=0;e<DPT;e++)
            acco[i][e]=0.f;
    }

    __syncthreads();

    int kmax =
        qb + BR - 1 + delta;

    if(kmax >= p.SK)
        kmax = p.SK - 1;

    for(int kb=0;kb<=kmax;kb+=BC){

        const bool diag =
            (kb+BC-1) >=
            (qb+delta);

        // Xs becomes K.
        __syncthreads();

        constexpr int NK =
            (BC*(HD/8)+255)/256;

        #pragma unroll
        for(int it=0;it<NK;it++){
            int e=t+it*256;

            if(e<BC*(HD/8)){
                int dg=e%(HD/8);
                int kc=e/(HD/8);
                int sk=kb+kc;

                half8_t a =
                    sk<p.SK
                    ? *(const half8_t*)(
                        Kb+
                        (long long)sk*HD+
                        dg*8
                      )
                    : half8_t{0,0,0,0,0,0,0,0};

                #pragma unroll
                for(int m=0;m<4;m++)
                    KSA(dg*4+m,kc)=
                        half2_t{
                            a[2*m],
                            a[2*m+1]
                        };
            }
        }

        __syncthreads();

        float accs[QPT][KPT];

        #pragma unroll
        for(int i=0;i<QPT;i++)
            #pragma unroll
            for(int j=0;j<KPT;j++)
                accs[i][j]=0.f;

        #pragma unroll 4
        for(int dh=0;dh<HH;dh++){

            half2_t kv[KPT];
            half2_t qv[QPT];

            #pragma unroll
            for(int j=0;j<KPT;j++)
                kv[j]=
                    KSA(
                        dh,
                        (j>>1)*32+
                        2*tx+
                        (j&1)
                    );

            #pragma unroll
            for(int i=0;i<QPT;i++)
                qv[i]=
                    QSA(
                        dh,
                        ty*QPT+i
                    );

            #pragma unroll
            for(int i=0;i<QPT;i++)
                #pragma unroll
                for(int j=0;j<KPT;j++)
                    accs[i][j]=
                        __builtin_amdgcn_fdot2(
                            qv[i],
                            kv[j],
                            accs[i][j],
                            false
                        );
        }

        #pragma unroll
        for(int i=0;i<QPT;i++){

            const int qq=
                qb+ty*QPT+i;

            float sj[KPT];
            float lmax=-1e30f;

            #pragma unroll
            for(int j=0;j<KPT;j++){

                const int key=
                    kb+
                    (j>>1)*32+
                    2*tx+
                    (j&1);

                float sv=
                    accs[i][j]*scale2;

                if(
                    diag &&
                    key>qq+delta
                )
                    sv=-1e30f;

                sj[j]=sv;
                lmax=fmaxf(lmax,sv);
            }

            lmax=red_max_dpp(lmax);

            const float mnew=
                fmaxf(rm[i],lmax);

            const float corr=
                (mnew>rm[i])
                ? __builtin_amdgcn_exp2f(
                    rm[i]-mnew
                  )
                : 1.f;

            float lsum=0.f;

            #pragma unroll
            for(int j=0;j<KPT;j++){
                float pj=
                    __builtin_amdgcn_exp2f(
                        sj[j]-mnew
                    );

                sj[j]=pj;
                lsum+=pj;
            }

            lsum=red_sum_dpp(lsum);

            rl[i]=
                rl[i]*corr+lsum;

            rm[i]=mnew;

            if(corr!=1.f){
                #pragma unroll
                for(int e=0;e<DPT;e++)
                    acco[i][e]*=corr;
            }

            #pragma unroll
            for(int j=0;j<KPT;j+=2)
                PPA(
                    (j>>1)*16+tx,
                    ty*QPT+i
                )=
                    half2_t{
                        (_Float16)sj[j],
                        (_Float16)sj[j+1]
                    };
        }

        // K is dead. Preserve P while Xs becomes V.
        __syncthreads();

        constexpr int NV =
            (BCH*(HD/8)+255)/256;

        #pragma unroll
        for(int it=0;it<NV;it++){
            int e=t+it*256;

            if(e<BCH*(HD/8)){
                int dg=e%(HD/8);
                int kh=e/(HD/8);

                int s0=kb+2*kh;
                int s1=s0+1;
                int d0=dg*8;

                half8_t a=
                    s0<p.SK
                    ? *(const half8_t*)(
                        Vb+
                        (long long)s0*HD+
                        d0
                      )
                    : half8_t{0,0,0,0,0,0,0,0};

                half8_t b=
                    s1<p.SK
                    ? *(const half8_t*)(
                        Vb+
                        (long long)s1*HD+
                        d0
                      )
                    : half8_t{0,0,0,0,0,0,0,0};

                #pragma unroll
                for(int m=0;m<8;m++)
                    VSA(kh,d0+m)=
                        half2_t{
                            a[m],
                            b[m]
                        };
            }
        }

        __syncthreads();

        #pragma unroll 4
        for(int kh=0;kh<BCH;kh++){

            half2_t pv[QPT];
            half2_t vv[DPT];

            #pragma unroll
            for(int i=0;i<QPT;i++)
                pv[i]=
                    PPA(
                        kh,
                        ty*QPT+i
                    );

            #pragma unroll
            for(int e=0;e<DPT;e++)
                vv[e]=
                    VSA(
                        kh,
                        e*16+tx
                    );

            #pragma unroll
            for(int i=0;i<QPT;i++)
                #pragma unroll
                for(int e=0;e<DPT;e++)
                    acco[i][e]=
                        __builtin_amdgcn_fdot2(
                            pv[i],
                            vv[e],
                            acco[i][e],
                            false
                        );
        }
    }

    _Float16* Ob=
        p.O+
        (long long)h*p.SQ*HD;

    #pragma unroll
    for(int i=0;i<QPT;i++){

        int qq=
            qb+ty*QPT+i;

        if(qq>=p.SQ)
            continue;

        float inv=
            rl[i]>0.f
            ? 1.f/rl[i]
            : 0.f;

        #pragma unroll
        for(int e=0;e<DPT;e++)
            Ob[
                (long long)qq*HD+
                e*16+
                tx
            ]=
                (_Float16)(
                    acco[i][e]*inv
                );
    }

    #undef QSA
    #undef KSA
    #undef VSA
    #undef PPA
}

// ============================================================
// Device fill for realistic nonuniform benchmark data.
// ============================================================

__global__
void fill_half(
    _Float16* p,
    size_t n,
    uint32_t seed
){
    size_t i =
        (size_t)blockIdx.x *
        blockDim.x +
        threadIdx.x;

    if(i >= n)
        return;

    uint32_t x =
        (uint32_t)i *
        1664525u +
        seed;

    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;

    float v =
        ((float)(x & 0xffffu) /
         65535.0f - 0.5f) *
        0.1f;

    p[i] = (_Float16)v;
}

// ============================================================
// Small fp64 correctness oracle.
// ============================================================

static uint32_t xrng(uint32_t& s)
{
    s =
        s * 1664525u +
        1013904223u;

    return s;
}

static float frand(uint32_t& s)
{
    return
        ((xrng(s) >> 8) & 0xffffu) /
        65535.0f -
        0.5f;
}

static void reference(
    const std::vector<float>& Q,
    const std::vector<float>& K,
    const std::vector<float>& V,
    std::vector<float>& O,
    int SQ,
    int SK,
    int NH,
    int gqa
){
    const int delta =
        SK - SQ;

    const float scale =
        1.f / std::sqrt((float)HD);

    for(int h=0;h<NH;h++){

        int kvh=
            h/gqa;

        for(int qi=0;qi<SQ;qi++){

            int kend=
                qi+delta;

            if(kend>=SK)
                kend=SK-1;

            double mx=
                -1e300;

            for(int kj=0;kj<=kend;kj++){

                double dot=0.0;

                for(int d=0;d<HD;d++)
                    dot +=
                        (double)Q[
                            ((size_t)h*SQ+qi)*HD+d
                        ] *
                        (double)K[
                            ((size_t)kvh*SK+kj)*HD+d
                        ];

                dot *= scale;

                if(dot>mx)
                    mx=dot;
            }

            double denom=0.0;

            for(int kj=0;kj<=kend;kj++){

                double dot=0.0;

                for(int d=0;d<HD;d++)
                    dot +=
                        (double)Q[
                            ((size_t)h*SQ+qi)*HD+d
                        ] *
                        (double)K[
                            ((size_t)kvh*SK+kj)*HD+d
                        ];

                dot *= scale;

                double w=
                    std::exp(dot-mx);

                denom += w;

                for(int d=0;d<HD;d++)
                    O[
                        ((size_t)h*SQ+qi)*HD+d
                    ] +=
                        (float)(
                            w *
                            (double)V[
                                ((size_t)kvh*SK+kj)*HD+d
                            ]
                        );
            }

            for(int d=0;d<HD;d++)
                O[
                    ((size_t)h*SQ+qi)*HD+d
                ] /=
                    (float)denom;
        }
    }
}

template<bool PHASE>
static void launch(
    RP& p
){
    if constexpr(PHASE){
        dim3 grid(
            (p.SQ+79)/80,
            p.NH,
            1
        );

        hipLaunchKernelGGL(
            (phase_rect_k<80>),
            grid,
            dim3(256),
            0,
            0,
            p
        );
    }
    else {
        dim3 grid(
            (p.SQ+63)/64,
            p.NH,
            1
        );

        hipLaunchKernelGGL(
            (production_rect_k<64>),
            grid,
            dim3(256),
            0,
            0,
            p
        );
    }
}

template<bool PHASE>
static float bench_once(
    RP& p,
    int iters
){
    launch<PHASE>(p);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipGetLastError());

    for(int i=0;i<2;i++)
        launch<PHASE>(p);

    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t a,b;

    HIP_CHECK(hipEventCreate(&a));
    HIP_CHECK(hipEventCreate(&b));

    HIP_CHECK(hipEventRecord(a));

    for(int i=0;i<iters;i++)
        launch<PHASE>(p);

    HIP_CHECK(hipEventRecord(b));
    HIP_CHECK(hipEventSynchronize(b));

    float ms=0.f;

    HIP_CHECK(
        hipEventElapsedTime(
            &ms,
            a,
            b
        )
    );

    HIP_CHECK(hipEventDestroy(a));
    HIP_CHECK(hipEventDestroy(b));

    return ms/iters;
}

static bool correctness()
{
    constexpr int SQ=64;
    constexpr int SK=192;
    constexpr int NH=6;
    constexpr int GQA=6;

    size_t nq=
        (size_t)NH*SQ*HD;

    size_t nk=
        (size_t)(NH/GQA)*SK*HD;

    std::vector<float> q(nq);
    std::vector<float> k(nk);
    std::vector<float> v(nk);

    std::vector<float> ref(nq,0.f);

    uint32_t seed=160016u;

    for(float& x:q)
        x=frand(seed)*0.1f;

    for(float& x:k)
        x=frand(seed)*0.1f;

    for(float& x:v)
        x=frand(seed)*0.1f;

    reference(
        q,k,v,ref,
        SQ,SK,NH,GQA
    );

    std::vector<_Float16> qh(nq);
    std::vector<_Float16> kh(nk);
    std::vector<_Float16> vh(nk);

    for(size_t i=0;i<nq;i++)
        qh[i]=(_Float16)q[i];

    for(size_t i=0;i<nk;i++){
        kh[i]=(_Float16)k[i];
        vh[i]=(_Float16)v[i];
    }

    void *dQ,*dK,*dV,*dO;

    HIP_CHECK(hipMalloc(&dQ,nq*2));
    HIP_CHECK(hipMalloc(&dK,nk*2));
    HIP_CHECK(hipMalloc(&dV,nk*2));
    HIP_CHECK(hipMalloc(&dO,nq*2));

    HIP_CHECK(
        hipMemcpy(
            dQ,qh.data(),nq*2,
            hipMemcpyHostToDevice
        )
    );

    HIP_CHECK(
        hipMemcpy(
            dK,kh.data(),nk*2,
            hipMemcpyHostToDevice
        )
    );

    HIP_CHECK(
        hipMemcpy(
            dV,vh.data(),nk*2,
            hipMemcpyHostToDevice
        )
    );

    RP p{
        (const _Float16*)dQ,
        (const _Float16*)dK,
        (const _Float16*)dV,
        (_Float16*)dO,
        SQ,
        SK,
        GQA,
        NH,
        1.f/std::sqrt((float)HD)
    };

    auto check_one =
        [&](const char* name,bool phase)
    {
        HIP_CHECK(
            hipMemset(
                dO,0,nq*2
            )
        );

        if(phase)
            launch<true>(p);
        else
            launch<false>(p);

        HIP_CHECK(
            hipDeviceSynchronize()
        );

        std::vector<_Float16> out(nq);

        HIP_CHECK(
            hipMemcpy(
                out.data(),dO,nq*2,
                hipMemcpyDeviceToHost
            )
        );

        double maxe=0.0;
        double se=0.0;
        double sr=0.0;

        for(size_t i=0;i<nq;i++){
            double got=
                (double)(float)out[i];

            double want=
                (double)ref[i];

            double d=
                std::fabs(got-want);

            maxe=
                std::max(maxe,d);

            se += d*d;
            sr += want*want;
        }

        double rel=
            std::sqrt(
                se /
                (sr>0.0 ? sr : 1.0)
            );

        bool ok=
            maxe < 2e-2 &&
            rel < 5e-3;

        std::printf(
            "  %-20s max|err| %.3e  relL2 %.3e  %s\n",
            name,
            maxe,
            rel,
            ok ? "PASS" : "FAIL"
        );

        return ok;
    };

    bool a=
        check_one(
            "production 64x32",
            false
        );

    bool b=
        check_one(
            "phaseKV 80x32",
            true
        );

    HIP_CHECK(hipFree(dQ));
    HIP_CHECK(hipFree(dK));
    HIP_CHECK(hipFree(dV));
    HIP_CHECK(hipFree(dO));

    return a && b;
}

static double effective_pairs(
    int SQ,
    int SK
){
    long long delta=
        (long long)SK-SQ;

    return
        (double)SQ *
        (double)(delta+1) +
        (double)SQ *
        (double)(SQ-1) /
        2.0;
}

static void benchmark_shape(
    int SQ,
    int SK
){
    constexpr int NH=6;
    constexpr int GQA=6;

    size_t nq=
        (size_t)NH*SQ*HD;

    size_t nk=
        (size_t)(NH/GQA)*SK*HD;

    void *dQ,*dK,*dV,*dO;

    HIP_CHECK(hipMalloc(&dQ,nq*2));
    HIP_CHECK(hipMalloc(&dK,nk*2));
    HIP_CHECK(hipMalloc(&dV,nk*2));
    HIP_CHECK(hipMalloc(&dO,nq*2));

    auto fill =
        [](
            void* ptr,
            size_t n,
            uint32_t seed
        )
    {
        int blocks=
            (int)((n+255)/256);

        hipLaunchKernelGGL(
            fill_half,
            dim3(blocks),
            dim3(256),
            0,
            0,
            (_Float16*)ptr,
            n,
            seed
        );
    };

    fill(dQ,nq,11u);
    fill(dK,nk,29u);
    fill(dV,nk,47u);

    HIP_CHECK(hipDeviceSynchronize());

    RP p{
        (const _Float16*)dQ,
        (const _Float16*)dK,
        (const _Float16*)dV,
        (_Float16*)dO,
        SQ,
        SK,
        GQA,
        NH,
        1.f/std::sqrt((float)HD)
    };

    int iters =
        SK <= 32768 ? 8 :
        SK <= 65536 ? 6 :
        SK <= 131072 ? 4 :
        3;

    // ABBA ordering reduces thermal/order bias.
    float p1=
        bench_once<false>(p,iters);

    float c1=
        bench_once<true>(p,iters);

    float c2=
        bench_once<true>(p,iters);

    float p2=
        bench_once<false>(p,iters);

    float prod=
        0.5f*(p1+p2);

    float phase=
        0.5f*(c1+c2);

    double pairs=
        effective_pairs(SQ,SK);

    double flops=
        pairs *
        NH *
        4.0 *
        HD;

    double prod_tf=
        flops /
        (prod*1e-3) /
        1e12;

    double phase_tf=
        flops /
        (phase*1e-3) /
        1e12;

    double gain=
        (
            (double)prod /
            (double)phase -
            1.0
        ) * 100.0;

    std::printf(
        "%7d %9d   "
        "%9.3f %8.2f   "
        "%9.3f %8.2f   "
        "%+7.2f%%\n",
        SQ,
        SK,
        prod,
        prod_tf,
        phase,
        phase_tf,
        gain
    );

    HIP_CHECK(hipFree(dQ));
    HIP_CHECK(hipFree(dK));
    HIP_CHECK(hipFree(dV));
    HIP_CHECK(hipFree(dO));
}

int main()
{
    hipDeviceProp_t pr;

    HIP_CHECK(
        hipGetDeviceProperties(
            &pr,
            0
        )
    );

    std::printf(
        "GPU %s | CU=%d | D256 Qwen TP4 GQA6\n",
        pr.gcnArchName,
        pr.multiProcessorCount
    );

    std::printf(
        "Production BR64/BC32 vs "
        "phase-separated BR80/BC32\n\n"
    );

    std::printf(
        "RECTANGULAR CORRECTNESS "
        "(SQ=64 SK=192 bottom-right causal)\n"
    );

    if(!correctness()){
        std::printf(
            "\nRECTANGULAR_CORRECTNESS_FAIL\n"
        );

        return 1;
    }

    std::printf(
        "\nRECTANGULAR_CORRECTNESS_PASS\n\n"
    );

    std::printf(
        "     SQ        SK   "
        "prod(ms)  prodTF   "
        "phase(ms) phaseTF      gain\n"
    );

    std::printf(
        "-------------------------------------------------------------\n"
    );

    constexpr int SQ=8192;

    const int shapes[]={
        8192,
        16384,
        32768,
        65536,
        131072,
        184320,
        245760
    };

    for(int SK:shapes)
        benchmark_shape(SQ,SK);

    std::printf(
        "\nRECTANGULAR_BENCHMARK_PASS\n"
    );

    return 0;
}
