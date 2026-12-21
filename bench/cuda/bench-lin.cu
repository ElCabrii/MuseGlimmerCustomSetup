// Standalone benchmark for a stream-partitioned few-row IQ2_XS mat-mul. Usage: bench K ROWS COLS
#include "cp-async.cuh"
#include "mma.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"
#include "sel-table.cuh"
#include "sel-host.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace ggml_cuda_mma;

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static constexpr int NWARPS = 4;
static constexpr int NROWS  = 16;
static constexpr int UNIT   = 74; // bytes of block_iq2_xs
static constexpr int NSEL   = 512 + 128;

struct y_frag {
    int4 qs[4];
    int4 ds[4];
};

static __device__ __forceinline__ void load_y_frag(y_frag & yf, const int4 * y) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.qs[j] = y[j*WARP_SIZE + threadIdx.x];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.ds[j] = y[4*WARP_SIZE + 4*(threadIdx.x % 4) + j];
    }
}

static __device__ __forceinline__ tile<16, 8, int> mma32(const int (&lo)[2], const int (&hi)[2], const int2 b) {
    tile<16, 8, int> A;
    A.x[0] = lo[0];
    A.x[1] = lo[1];
    A.x[2] = hi[0];
    A.x[3] = hi[1];
    tile<8, 8, int> B;
    B.x[0] = b.x;
    B.x[1] = b.y;
    tile<16, 8, int> C;
    mma(C, A, B);
    return C;
}

template <int ncg>
static __device__ __forceinline__ void unit_dot(const char * const (&x)[2], const uint32_t * sel, const y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t     = threadIdx.x % 4;
    const int upper = t < 2 ? 0 : -1;

    uint32_t sl[2][2];
    uint32_t sh[2][2];
    float    d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_iq2_xs * bx = (const block_iq2_xs *) x[r];
        d[r] = 0.125f*__half2float(bx->d);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t v = get_int_b2(bx->scales, j);
            sl[r][j] = ((v << 1) & 0x1E1E1E1E) | 0x01010101;
            sh[r][j] = ((v >> 3) & 0x1E1E1E1E) | 0x01010101;
        }
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int s0[2];
        int s1[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t q = ((const block_iq2_xs *) x[r])->qs[4*s + t]; // 9 bit grid index, 7 bit signs
            const uint32_t v = sel[q & 511] | sel[512 + (q >> 9)];
            lo[r] = __byte_perm(0x002B1908, 0x00D5E7F8, v);
            hi[r] = __byte_perm(0x002B1908, 0x00D5E7F8, v >> 16);
            s0[r] = __byte_perm(sl[r][s/4], 0, 0x4440 + s % 4);
            s1[r] = __byte_perm(sh[r][s/4], 0, 0x4440 + s % 4) - s0[r];
        }
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const int4 q4 = yf[c].qs[s/2];
            const int2 b  = s % 2 == 0 ? make_int2(q4.x, q4.y) : make_int2(q4.z, q4.w);
            const tile<16, 8, int> C0 = mma32(lo, hi, b);
            const tile<16, 8, int> C1 = mma32(lo, hi, make_int2(b.x & upper, b.y & upper));

            const float * dp = (const float *) &yf[c].ds[s/2];
            const float dx = dp[2*(s % 2) + 0];
            const float dy = dp[2*(s % 2) + 1];
            sum_d[c][0] += dx * float(C0.x[0]*s0[0] + C1.x[0]*s1[0]);
            sum_d[c][1] += dy * float(C0.x[1]*s0[0] + C1.x[1]*s1[0]);
            sum_d[c][2] += dx * float(C0.x[2]*s0[1] + C1.x[2]*s1[1]);
            sum_d[c][3] += dy * float(C0.x[3]*s0[1] + C1.x[3]*s1[1]);
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[c][l] += d[l/2]*sum_d[c][l];
        }
    }
}

template <int nus>
static constexpr __host__ __device__ int sram_stride() {
    const int nchunks = (14 + nus*UNIT + 15)/16;
    return nchunks % 2 ? 16*nchunks : 16*(nchunks + 1);
}

template <int nus>
static constexpr __host__ __device__ int nbytes_shared() {
    return NSEL*4 + NWARPS*2*NROWS*sram_stride<nus>();
}

// The steps (nus units of 256 values of 16 rows) of all rows are one sequence, which is split evenly between the warps.
// A row tile that belongs to several warps is summed up in warp order by the last one of them, so the result does not depend on the timing.
// mode 1: only the copies, mode 2: only the math (all rows are read from the same 64 KB, which stay in L2), mode 3: math and src1 but no copies at all
template <int ncg, int nus, int bsm, int mode>
__launch_bounds__(NWARPS*WARP_SIZE, bsm)
static __global__ void mmq_stream(
        const char * x, const int4 * y, float * dst, float * seg, unsigned * cnt,
        const int nunits, const int nrows, const int ncols, const int stride_row_x, const int stride_col_dst) {
    constexpr int nchunks = (14 + nus*UNIT + 15)/16;
    constexpr int sstride = sram_stride<nus>();
    constexpr int ncopies = NROWS*nchunks;

    extern __shared__ char smem[];
    uint32_t * sel = (uint32_t *) smem;
#pragma unroll
    for (int i = threadIdx.y*WARP_SIZE + threadIdx.x; i < NSEL; i += NWARPS*WARP_SIZE) {
        sel[i] = iq2xs_sel[i];
    }
    char * ring = smem + NSEL*4 + threadIdx.y*2*NROWS*sstride;

    const unsigned nst = nunits/nus;
    const unsigned nw  = gridDim.x*NWARPS;
    const unsigned w   = blockIdx.x*NWARPS + threadIdx.y;
    const unsigned W   = ((nrows + NROWS - 1)/NROWS)*nst;
    const unsigned p0  = W*w/nw;
    const unsigned p1  = W*(w + 1)/nw;

    const int g = threadIdx.x/4;

    auto load_stage = [&](const int stage, const int tile, const int st) {
        const unsigned dst_stage = ggml_cuda_cvta_generic_to_shared(ring + stage*NROWS*sstride);
        if constexpr (mode >= 4) { // 4: contiguous copies only, 5: contiguous copies and math (wrong values, only for the time)
            constexpr int nc = NROWS*nus*UNIT/16;
            const char * src = x + int64_t(unsigned(tile)*nst + st)*(NROWS*nus*UNIT);
#pragma unroll
            for (int c0 = 0; c0 < nc; c0 += WARP_SIZE) {
                const int c = c0 + threadIdx.x;
                if (c0 + WARP_SIZE <= nc || c < nc) {
                    cp_async_cg_16<0>(dst_stage + 16*c, src + 16*c);
                }
            }
            return;
        }
        const char * xt = x + int64_t(tile)*(NROWS*stride_row_x) + st*nus*UNIT;
#pragma unroll
        for (int c0 = 0; c0 < ncopies; c0 += WARP_SIZE) {
            const int c  = c0 + threadIdx.x;
            const int i  = c / nchunks;
            const int ic = c % nchunks;
            if (ncopies % WARP_SIZE == 0 || c < ncopies) {
                const char * src = xt + i*stride_row_x;
                if constexpr (mode == 2) {
                    src = x + (src - x) % 65536;
                }
                if constexpr (mode == 3) {
                    continue;
                }
                const int off = (uintptr_t) src % 16;
                if (16*ic < off + nus*UNIT) {
                    cp_async_cg_16<0>(dst_stage + i*sstride + 16*ic, src - off + 16*ic);
                }
            }
        }
    };
    auto load_y = [&](y_frag (&yf)[ncg], const int iu) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            load_y_frag(yf[c], y + (iu*ncg + c)*MMQ_FEW_Q8_1_INT4);
        }
    };
    auto store = [&](const int tile, const float (&sum)[ncg][4]) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int i = tile*NROWS + g + 8*(l/2);
                const int j = c*MMQ_FEW_NCOLS + 2*(threadIdx.x % 4) + l % 2;
                if (i < nrows && j < ncols) {
                    dst[int64_t(j)*stride_col_dst + i] = sum[c][l];
                }
            }
        }
    };

    __syncthreads(); // the tables

    int tile = p0/nst, st = p0 % nst; // the current step
    int ltile = tile,  lst = st;      // the step to load
    bool begins = st == 0;            // the sum starts at the first step of the tile

    load_stage(0, ltile, lst);
    cp_async_commit_group();

    y_frag yf[nus][ncg];
#pragma unroll
    for (int k = 0; k < nus; ++k) {
        load_y(yf[k], st*nus + k);
    }

    float sum[ncg][4] = {{0.0f}};
    for (unsigned p = p0; p < p1; ++p) {
        const int stage = (p - p0) % 2;
        if (p + 1 < p1) {
            if (++lst == (int) nst) {
                lst = 0;
                ltile++;
            }
            load_stage(stage ^ 1, ltile, lst);
        }
        cp_async_commit_group();
        cp_async_wait_group<1>();
        ggml_cuda_syncwarp();

        constexpr int rstride = mode >= 4 ? nus*UNIT : sstride;
        const char * xs = ring + stage*NROWS*sstride + g*rstride;
        const unsigned lowbits = (unsigned) (uintptr_t) x + (tile*NROWS + g)*stride_row_x + st*nus*UNIT;
        const int off0 = mode >= 4 ? 0 : lowbits % 16;
        const int off1 = mode >= 4 ? 0 : (lowbits + 8*stride_row_x) % 16;
#pragma unroll
        for (int k = 0; k < nus; ++k) {
            const char * const xr[2] = {xs + off0 + k*UNIT, xs + 8*rstride + off1 + k*UNIT};
            if constexpr (mode == 1 || mode == 4) {
                sum[0][k] += *(const uint16_t *) xr[0] + *(const uint16_t *) xr[1];
            } else {
                unit_dot<ncg>(xr, sel, yf[k], sum);
            }
            load_y(yf[k], lst*nus + k);
        }
        ggml_cuda_syncwarp(); // the stage is overwritten in the next iteration

        const bool ends = st + 1 == (int) nst;
        if (ends || p + 1 == p1) {
            if (begins && ends) {
                store(tile, sum);
            } else {
                constexpr int seg_size = 4*ncg*WARP_SIZE;
                const unsigned w0 = ((tile*nst + 1)*nw - 1)/W;
                const unsigned w1 = (((tile + 1)*nst)*nw - 1)/W;
                float * mine = seg + (2*w + begins)*seg_size + threadIdx.x;
#pragma unroll
                for (int i = 0; i < 4*ncg; ++i) {
                    mine[i*WARP_SIZE] = sum[i/4][i % 4];
                }
                ggml_cuda_syncwarp();
                __threadfence();
                int last = 0;
                if (threadIdx.x == 0) {
                    last = atomicAdd(cnt + tile, 1u) == w1 - w0;
                    if (last) {
                        cnt[tile] = 0; // for the next mat-mul
                    }
                }
                last = __shfl_sync(0xFFFFFFFF, last, 0);
                if (last) {
                    __threadfence();
#pragma unroll
                    for (int i = 0; i < 4*ncg; ++i) {
                        sum[i/4][i % 4] = 0.0f;
                    }
                    for (unsigned v = w0; v <= w1; ++v) {
                        const volatile float * other = seg + (2*v + (v == w0))*seg_size + threadIdx.x;
#pragma unroll
                        for (int i = 0; i < 4*ncg; ++i) {
                            sum[i/4][i % 4] += other[i*WARP_SIZE];
                        }
                    }
                    store(tile, sum);
                }
            }
#pragma unroll
            for (int i = 0; i < 4*ncg; ++i) {
                sum[i/4][i % 4] = 0.0f;
            }
            begins = true;
        }
        tile = ltile;
        st   = lst;
    }
    cp_async_wait_all();
}

// every warp reads one contiguous part of the matrix, the upper limit
static __global__ void read_seq(const char * x, const int64_t nbytes, int * sink) {
    const int64_t nw = gridDim.x*NWARPS, w = blockIdx.x*NWARPS + threadIdx.y, nl = nbytes/2048;
    int4 s = make_int4(0, 0, 0, 0);
    for (int64_t l = nl*w/nw; l < nl*(w + 1)/nw; ++l) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int4 v = *((const int4 *) (x + l*2048 + i*512) + threadIdx.x);
            s.x ^= v.x; s.y ^= v.y; s.z ^= v.z; s.w ^= v.w;
        }
    }
    if ((s.x ^ s.y ^ s.z ^ s.w) == 0x12345678) { sink[0] = 1; }
}

void base_run(const char * x, const int4 * y, float * dst, int nunits, int nrows, int ncols, int64_t stride_row_x);

template <typename F>
static double time_us(F f) {
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    double best = 1e9;
    for (int rep = 0; rep < 5; ++rep) {
        CHECK(cudaEventRecord(a));
        for (int i = 0; i < 20; ++i) {
            f();
        }
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms*1000.0/20);
    }
    return best;
}

static std::vector<float> ref, ref_cpu;
static int ref_rows, ref_stride;
static void check(const char * name, double us, const float * dst, size_t n, double bytes) {
    std::vector<float> v(n);
    CHECK(cudaMemcpy(v.data(), dst, n*4, cudaMemcpyDeviceToHost));
    if (ref.empty()) {
        ref = v;
    }
    double err = 0, sq = 0;
    for (size_t i = 0; i < n/ref_stride; ++i) {
        for (int r = 0; r < ref_rows; ++r) {
            const double a = v[i*ref_stride + r], b = ref_cpu[i*ref_rows + r];
            err += (a - b)*(a - b);
            sq  += b*b;
        }
    }
    size_t nan = 0, zero = 0; for (float f : v) { nan += !(f == f); zero += f == 0.0f; }
    if (nan || zero > n/100) { printf("nan %zu zero %zu of %zu, first %g %g %g\n", nan, zero, n, v[0], v[1], v[2]); }
    if (getenv("SHOW")) { for (size_t c = 0; c < std::min<size_t>(n/ref_stride, 2); ++c) { printf("   col %zu:", c); for (int r = 0; r < 20; ++r) { printf(" %g", v[c*ref_stride + r]); } printf("  | cpu %g\n", ref_cpu[c*ref_rows]); } }
    printf("%-26s %8.1f us  %6.0f GB/s  nmse %.1e\n", name, us, bytes/us/1000, err/sq);
}

template <int ncg, int nus, int bsm, int mode = 0>
static void run_stream(const char * x, const int4 * y, float * dst, float * seg, unsigned * cnt, int nunits, int nrows, int ncols, double bytes, int nsm) {
    cudaFuncAttributes at;
    CHECK(cudaFuncGetAttributes(&at, mmq_stream<ncg, nus, bsm, mode>));
    for (int per_sm = std::max(1, bsm - 1); per_sm <= bsm + 1; ++per_sm) {
        const int nb = std::min(nsm*per_sm, (nrows + 15)/16*(nunits/nus)/NWARPS);
        CHECK(cudaMemset(dst, 0, size_t(nrows)*ncols*4));
        const double us = time_us([&] {
            mmq_stream<ncg, nus, bsm, mode><<<nb, dim3(WARP_SIZE, NWARPS), nbytes_shared<nus>()>>>(x, y, dst, seg, cnt, nunits, nrows, ncols, nunits*UNIT, nrows);
        });
        CHECK(cudaGetLastError());
        char name[64];
        snprintf(name, sizeof(name), "%s u%d b%d x%d (%d regs)", mode == 0 ? "stream" : (mode == 4 ? "lin copies" : mode == 5 ? "lin copies+math" : mode == 1 ? "copies" : (mode == 2 ? "math L2" : "math")), nus, bsm, per_sm, at.numRegs);
        check(name, us, dst, size_t(nrows)*ncols, bytes);
    }
}

int main(int argc, char ** argv) {
    const int k     = atoi(argv[1]);
    const int nrows = atoi(argv[2]);
    const int ncols = atoi(argv[3]);
    const int nunits = k/256;
    const int ncg    = (ncols + 7)/8;

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    const int nsm = prop.multiProcessorCount;

    const bool simple = argc > 4; // all values 8, all scales 1, src1 all 1
    srand(1);
    std::vector<block_iq2_xs> hx(size_t(nrows)*nunits);
    for (auto & b : hx) {
        ((uint16_t &) b.d) = 0x1400 + rand() % 1024; // ~0.001
        for (auto & q : b.qs) {
            q = (rand() << 8) ^ rand();
        }
        for (auto & s : b.scales) {
            s = rand() >> 3;
        }
        if (simple) {
            (uint16_t &) b.d = 0x3C00;
            memset(b.qs, 0, sizeof(b.qs));
            memset(b.scales, 0, sizeof(b.scales));
        }
    }
    std::vector<int4> hy(size_t(nunits)*ncg*MMQ_FEW_Q8_1_INT4);
    for (size_t i = 0; i < hy.size(); ++i) {
        const bool scale = i % MMQ_FEW_Q8_1_INT4 >= 128;
        for (int j = 0; j < 4; ++j) {
            if (scale) {
                ((float *) &hy[i])[j] = simple ? 1.0f : 0.001f*(1 + rand() % 100);
            } else {
                for (int b = 0; b < 4; ++b) {
                    ((int8_t *) &hy[i])[4*j + b] = simple ? 1 : rand() % 255 - 127;
                }
            }
        }
    }
    char * x; int4 * y; float * dst; float * seg; unsigned * cnt;
    CHECK(cudaMalloc(&x, hx.size()*UNIT + 128));
    CHECK(cudaMalloc(&y, hy.size()*16));
    CHECK(cudaMalloc(&dst, size_t(nrows)*ncols*4));
    CHECK(cudaMalloc(&seg, size_t(nsm)*8*NWARPS*2*ncg*512));
    CHECK(cudaMalloc(&cnt, nrows*4));
    CHECK(cudaMemset(cnt, 0, nrows*4));
    CHECK(cudaMemcpy(x, hx.data(), hx.size()*UNIT, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(y, hy.data(), hy.size()*16, cudaMemcpyHostToDevice));

    {
        std::vector<int4> ry(hy.size());
        std::vector<block_iq2_xs> rx(hx.size());
        CHECK(cudaMemcpy(ry.data(), y, hy.size()*16, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(rx.data(), x, hx.size()*UNIT, cudaMemcpyDeviceToHost));
        printf("upload x %s, y %s; sizeof block %zu, y int4 per unit %d, first scales %g %g\n", memcmp(rx.data(), hx.data(), hx.size()*UNIT) ? "BAD" : "ok",
            memcmp(ry.data(), hy.data(), hy.size()*16) ? "BAD" : "ok", sizeof(block_iq2_xs), MMQ_FEW_Q8_1_INT4, ((float *) &hy[128])[0], ((float *) &hy[128])[1]);
    }

    // plain CPU reference for the first rows, from the selector table that gen_sel_table.py checked against ggml
    {
        const int nref = std::min(nrows, 256);
        std::vector<float> cpu(size_t(nref)*ncols);
        const int8_t lut[8] = {8, 25, 43, 0, -8, -25, -43, 0};
        for (int i = 0; i < nref; ++i) {
            for (int j = 0; j < ncols; ++j) {
                double sum = 0;
                for (int u = 0; u < nunits; ++u) {
                    const block_iq2_xs & b = hx[size_t(i)*nunits + u];
                    const int4 * yg = &hy[(size_t(u)*ncg + j/8)*MMQ_FEW_Q8_1_INT4];
                    const int g = j % 8;
                    const int h16 = (uint16_t &) b.d;
                    const double d = ldexp(1.0 + (h16 & 1023)/1024.0, (h16 >> 10) - 15)*0.125;
                    for (int s = 0; s < 8; ++s) {
                        const double dy = ((const float *) (yg + 128 + 4*(g/2) + s/2))[2*(s % 2) + g % 2];
                        for (int t = 0; t < 4; ++t) {
                            const uint16_t q = b.qs[4*s + t];
                            const uint32_t v = iq2xs_sel_host[q & 511] | iq2xs_sel_host[512 + (q >> 9)];
                            const int sc = 2*((b.scales[s] >> (t < 2 ? 0 : 4)) & 15) + 1;
                            const int8_t * yb = (const int8_t *) ((const int *) (yg + (s/2)*32 + 4*g + t) + 2*(s % 2));
                            int dot = 0;
                            for (int k = 0; k < 8; ++k) {
                                dot += lut[(v >> 4*k) & 7]*yb[k];
                            }
                            sum += d*dy*sc*dot;
                        }
                    }
                }
                cpu[size_t(j)*nref + i] = sum;
            }
        }
        std::vector<float> full(size_t(nrows)*ncols);
        ref_rows = nref;
        ref_cpu  = cpu;
        ref_stride = nrows;
    }

    const double bytes = double(hx.size())*UNIT;
    printf("== %d x %d, %d cols, %.1f MB, %d SMs\n", k, nrows, ncols, bytes/1e6, nsm);
    check("current build", time_us([&] { base_run(x, y, dst, nunits, nrows, ncols, nunits*UNIT); }), dst, size_t(nrows)*ncols, bytes);
    for (int per_sm = 1; per_sm <= 6; per_sm += per_sm == 1 ? 1 : 2) {
        const double us = time_us([&] { read_seq<<<nsm*per_sm, dim3(WARP_SIZE, NWARPS)>>>(x, int64_t(bytes), (int *) seg); });
        printf("plain sequential read x%d    %8.1f us  %6.0f GB/s\n", per_sm, us, bytes/us/1000);
    }
    run_stream<1, 2, 2>(x, y, dst, seg, cnt, nunits, nrows, ncols, bytes, nsm);
    run_stream<1, 2, 2, 1>(x, y, dst, seg, cnt, nunits, nrows, ncols, bytes, nsm);
    run_stream<1, 2, 2, 4>(x, y, dst, seg, cnt, nunits, nrows, ncols, bytes, nsm);
    run_stream<1, 2, 2, 5>(x, y, dst, seg, cnt, nunits, nrows, ncols, bytes, nsm);
    run_stream<1, 2, 2, 3>(x, y, dst, seg, cnt, nunits, nrows, ncols, bytes, nsm);
    return 0;
}