// IQ2_XS mat-mul on repacked weights: every thread reads its own data from global memory straight into registers.
// A step is 16 rows x 2 units (512 values) and takes the same 2368 bytes as in the ggml layout:
//   2048 B codes:  int4 [unit][row g / g + 8][thread], word s/2 = idx(s) | sign(s) << 9 | sign(s + 1) << 16 | idx(s + 1) << 23
//    256 B scales: int4 [thread/2], the 8 nibbles of the thread's half for {unit 0 row g, unit 0 row g + 8, unit 1 row g, unit 1 row g + 8}
//     64 B d:      half4 [thread/4], the same order
// The steps of a row tile are contiguous, and so are the row tiles.
// The time of the math is the time of the load/store unit, so the kernel saves loads: nmt row tiles share the src1 loads.
#pragma once

static constexpr int DIR_STEP = 2368;
static constexpr int DIR_DIV  = 11; // value*scale (up to 43*31 = 1333) = 11*P + R, with P up to 121

struct dir_tables {
    uint32_t sel[512];
    uint32_t sgn_a[256];
    uint32_t sgn_b[256];
    int4     mul[256];  // scale nibbles of 2 sub-blocks -> bytes {P, R, P, R} of the 3 values. No byte is 0, so 0x01010100 - x negates all bytes of x.
    int2     mula[256]; // the nearest P only
};

static void dir_make_tables(dir_tables & t) {
    const int val[3] = {8, 25, 43};
    for (int i = 0; i < 512; ++i) {
        t.sel[i] = iq2xs_sel_host[i];
    }
    for (int i = 0; i < 256; ++i) {
        t.sgn_a[i] = iq2xs_sel_host[512 + (i >> 1)];
        t.sgn_b[i] = iq2xs_sel_host[512 + (i & 127)];
        int p[2] = {0, 0}, r[2] = {0, 0}, a[2] = {0, 0};
        for (int j = 0; j < 2; ++j) {
            const int scale = 2*((i >> 4*j) & 15) + 1;
            for (int v = 0; v < 3; ++v) {
                const int prod = val[v]*scale;
                const int P    = std::max(1, (prod - 1)/DIR_DIV); // R is 1 to 11, or -3 for 8*1
                const int R    = prod - DIR_DIV*P;
                p[j] |= (P & 0xFF) << 8*v;
                r[j] |= (R & 0xFF) << 8*v;
                a[j] |= ((prod + DIR_DIV/2)/DIR_DIV) << 8*v;
            }
        }
        t.mul[i]  = make_int4(p[0], r[0], p[1], r[1]);
        t.mula[i] = make_int2(a[0], a[1]);
    }
}

// host version of the repacking
static void dir_repack(const block_iq2_xs * src, char * dst, int nunits, int nrows) {
    const int nst = nunits/2;
    for (int tile = 0; tile < nrows/16; ++tile) {
        for (int st = 0; st < nst; ++st) {
            char * b = dst + (int64_t(tile)*nst + st)*DIR_STEP;
            for (int u = 0; u < 2; ++u) {
                for (int r = 0; r < 2; ++r) {
                    for (int g = 0; g < 8; ++g) {
                        const block_iq2_xs & x = src[int64_t(tile*16 + g + 8*r)*nunits + 2*st + u];
                        for (int t = 0; t < 4; ++t) {
                            uint32_t * w = (uint32_t *) (b + (2*u + r)*512 + (4*g + t)*16);
                            for (int s = 0; s < 8; s += 2) {
                                const uint32_t qa = x.qs[4*s + t], qb = x.qs[4*(s + 1) + t];
                                w[s/2] = qa | (qb >> 9) << 16 | (qb & 511) << 23;
                            }
                        }
                        for (int h = 0; h < 2; ++h) {
                            uint32_t v = 0;
                            for (int s = 0; s < 8; ++s) {
                                v |= uint32_t((x.scales[s] >> 4*h) & 15) << 4*s;
                            }
                            ((uint32_t *) (b + 2048 + (2*g + h)*16))[2*u + r] = v;
                        }
                        ((uint16_t *) (b + 2304 + 8*g))[2*u + r] = *(const uint16_t *) &x.d;
                    }
                }
            }
        }
    }
}

struct dir_x {
    int4 q[2][2];
    int4 s;
    int2 d;
};

static __device__ __forceinline__ void dir_load_x(dir_x & f, const char * b) {
    const int4 * q = (const int4 *) b + threadIdx.x;
    f.q[0][0] = __ldcg(q);
    f.q[0][1] = __ldcg(q + 32);
    f.q[1][0] = __ldcg(q + 64);
    f.q[1][1] = __ldcg(q + 96);
    f.s       = __ldcg((const int4 *) (b + 2048) + threadIdx.x/2);
    f.d       = __ldcg((const int2 *) (b + 2304) + threadIdx.x/4);
}

template <int ncg, bool exact>
static __device__ __forceinline__ void dir_unit_dot(const int4 (&q)[2], const int s0, const int s1, const int d01, const dir_tables & T, const y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int sc[2] = {s0, s1};
    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) {
        uint32_t va[2], vb[2];
        int      p[2][2], n[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t w = s2 == 0 ? q[r].x : (s2 == 1 ? q[r].y : (s2 == 2 ? q[r].z : q[r].w));
            va[r] = T.sel[w & 511] | T.sgn_a[__byte_perm(w, 0, 0x4441)];
            vb[r] = T.sel[w >> 23] | T.sgn_b[__byte_perm(w, 0, 0x4442)];
            const uint32_t is = __byte_perm(sc[r], 0, 0x4440 + s2);
            if constexpr (exact) {
                const int4 m = T.mul[is];
                p[r][0] = m.x;
                n[r][0] = m.y;
                p[r][1] = m.z;
                n[r][1] = m.w;
            } else {
                const int2 m = T.mula[is];
                p[r][0] = m.x;
                p[r][1] = m.y;
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int lo[2], hi[2], lo2[2], hi2[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint32_t v  = j == 0 ? va[r] : vb[r];
                const uint32_t v1 = v >> 16;
                const int      m  = 0x01010100 - p[r][j];
                lo[r] = __byte_perm(p[r][j], m, v);
                hi[r] = __byte_perm(p[r][j], m, v1);
                if constexpr (exact) {
                    const int m2 = 0x01010100 - n[r][j];
                    lo2[r] = __byte_perm(n[r][j], m2, v);
                    hi2[r] = __byte_perm(n[r][j], m2, v1);
                }
            }
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const int4 q4 = yf[c].qs[s2];
                const int2 b  = j == 0 ? make_int2(q4.x, q4.y) : make_int2(q4.z, q4.w);
                tile<16, 8, int> C = mma32(lo, hi, b);
                if constexpr (exact) {
                    const tile<16, 8, int> C2 = mma32(lo2, hi2, b);
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        C.x[l] = DIR_DIV*C.x[l] + C2.x[l];
                    }
                }
                const float * dp = (const float *) &yf[c].ds[s2];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    sum_d[c][l] += dp[2*j + l % 2]*float(C.x[l]);
                }
            }
        }
    }
    const half2 dh = *(const half2 *) &d01;
    const float f = exact ? 0.125f : 0.125f*DIR_DIV;
    const float d[2] = {f*__half2float(dh.x), f*__half2float(dh.y)};
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[c][l] += d[l/2]*sum_d[c][l];
        }
    }
}

// mode 0: all, mode 1: only the loads, mode 2: only the math (the same 64 KB, from L2)
template <int ncg, int nmt, int nwarps, int bsm, bool exact, int mode>
__launch_bounds__(nwarps*WARP_SIZE, bsm)
static __global__ void mmq_direct(
        const char * x, const int4 * y, float * dst, float * seg, unsigned * cnt, const dir_tables * tables,
        const int nunits, const int nrows, const int ncols, const int stride_col_dst) {
    __shared__ dir_tables T;
    constexpr int nt = nwarps*WARP_SIZE;
    constexpr int i0 = exact ? 0 : 0;
#pragma unroll
    for (int i = threadIdx.y*WARP_SIZE + threadIdx.x; i < 4096/16; i += nt) {
        ((int4 *) &T)[i] = ((const int4 *) tables)[i];
    }
    if constexpr (exact) {
#pragma unroll
        for (int i = threadIdx.y*WARP_SIZE + threadIdx.x; i < 256; i += nt) {
            T.mul[i] = tables->mul[i];
        }
    } else {
#pragma unroll
        for (int i = threadIdx.y*WARP_SIZE + threadIdx.x; i < 256; i += nt) {
            T.mula[i] = tables->mula[i];
        }
    }

    // the steps of nmt row tiles are done together, they are one item of the work that is split between the warps
    const unsigned nst = nunits/2;
    const unsigned nw  = gridDim.x*nwarps;
    const unsigned w   = blockIdx.x*nwarps + threadIdx.y;
    const unsigned W   = nrows/(16*nmt)*nst;
    const unsigned p0  = uint64_t(W)*w/nw;
    const unsigned p1  = uint64_t(W)*(w + 1)/nw;

    auto load_x = [&](dir_x (&f)[nmt], const unsigned mt, const unsigned st) {
#pragma unroll
        for (int m = 0; m < nmt; ++m) {
            const size_t p = size_t(mt*nmt + m)*nst + st;
            dir_load_x(f[m], x + (mode == 2 ? p % 28 : p)*DIR_STEP);
        }
    };
    auto load_y = [&](y_frag (&yf)[ncg], const int iu) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            load_y_frag(yf[c], y + (iu*ncg + c)*MMQ_FEW_Q8_1_INT4);
        }
    };
    auto store = [&](const int mt, const float (&sum)[nmt][ncg][4]) {
#pragma unroll
        for (int m = 0; m < nmt; ++m) {
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int i = (mt*nmt + m)*16 + threadIdx.x/4 + 8*(l/2);
                    const int j = c*MMQ_FEW_NCOLS + 2*(threadIdx.x % 4) + l % 2;
                    if (j < ncols) {
                        dst[int64_t(j)*stride_col_dst + i] = sum[m][c][l];
                    }
                }
            }
        }
    };

    int  mt     = p0/nst;
    int  st     = p0 % nst;
    bool begins = st == 0;

    dir_x cur[nmt], next[nmt];
    load_x(cur, mt, st);
    y_frag yf[2][ncg];
    load_y(yf[0], 2*st);
    load_y(yf[1], 2*st + 1);
    __syncthreads(); // the tables

    float sum[nmt][ncg][4] = {{{0.0f}}};
    for (unsigned p = p0; p < p1; ++p) {
        const bool ends = st + 1 == (int) nst;
        const int  st1  = ends ? 0 : st + 1;
        if (p + 1 < p1) {
            load_x(next, mt + ends, st1);
        }
        if constexpr (mode == 1) {
#pragma unroll
            for (int m = 0; m < nmt; ++m) {
                const dir_x & f = cur[m];
                sum[m][0][0] += (f.q[0][0].x ^ f.q[0][1].y ^ f.q[1][0].z ^ f.q[1][1].w ^ f.q[0][0].y ^ f.q[0][1].z ^ f.q[1][0].w ^ f.q[1][1].x ^ f.s.x ^ f.d.x);
            }
        } else {
#pragma unroll
            for (int m = 0; m < nmt; ++m) {
                dir_unit_dot<ncg, exact>(cur[m].q[0], cur[m].s.x, cur[m].s.y, cur[m].d.x, T, yf[0], sum[m]);
            }
            load_y(yf[0], 2*st1);
#pragma unroll
            for (int m = 0; m < nmt; ++m) {
                dir_unit_dot<ncg, exact>(cur[m].q[1], cur[m].s.z, cur[m].s.w, cur[m].d.y, T, yf[1], sum[m]);
            }
            load_y(yf[1], 2*st1 + 1);
        }
#pragma unroll
        for (int m = 0; m < nmt; ++m) {
            cur[m] = next[m];
        }

        if (ends || p + 1 == p1) {
            if (begins && ends) {
                store(mt, sum);
            } else {
                constexpr int ns = 4*ncg*nmt;
                constexpr int seg_size = ns*WARP_SIZE;
                const unsigned w0 = ((uint64_t(mt)*nst + 1)*nw - 1)/W;
                const unsigned w1 = (uint64_t(mt + 1)*nst*nw - 1)/W;
                float * mine = seg + (2*w + begins)*seg_size + threadIdx.x;
#pragma unroll
                for (int i = 0; i < ns; ++i) {
                    mine[i*WARP_SIZE] = sum[i/(4*ncg)][i/4 % ncg][i % 4];
                }
                ggml_cuda_syncwarp();
                __threadfence();
                int last = 0;
                if (threadIdx.x == 0) {
                    last = atomicAdd(cnt + mt, 1u) == w1 - w0;
                    if (last) {
                        cnt[mt] = 0; // for the next mat-mul
                    }
                }
                last = __shfl_sync(0xFFFFFFFF, last, 0);
                if (last) {
                    __threadfence();
#pragma unroll
                    for (int i = 0; i < ns; ++i) {
                        sum[i/(4*ncg)][i/4 % ncg][i % 4] = 0.0f;
                    }
                    for (unsigned v = w0; v <= w1; ++v) {
                        const float * other = seg + (2*v + (v == w0))*seg_size + threadIdx.x;
#pragma unroll
                        for (int i = 0; i < ns; ++i) {
                            sum[i/(4*ncg)][i/4 % ncg][i % 4] += __ldcg(other + i*WARP_SIZE);
                        }
                    }
                    store(mt, sum);
                }
            }
#pragma unroll
            for (int i = 0; i < 4*ncg*nmt; ++i) {
                sum[i/(4*ncg)][i/4 % ncg][i % 4] = 0.0f;
            }
            begins = true;
            mt++;
        }
        st = st1;
    }
}

template <int ncg, int nmt, int nwarps, int bsm, bool exact, int mode = 0>
static void run_direct(const char * x, const int4 * y, float * dst, float * seg, unsigned * cnt, const dir_tables * tables, int nunits, int nrows, int ncols, double bytes, int nsm) {
    cudaFuncAttributes at;
    CHECK(cudaFuncGetAttributes(&at, mmq_direct<ncg, nmt, nwarps, bsm, exact, mode>));
    for (int per_sm = 1; per_sm <= bsm; ++per_sm) {
        const int nb = std::max(1, std::min(nsm*per_sm, nrows/(16*nmt)*(nunits/2)/nwarps));
        CHECK(cudaMemset(dst, 0, size_t(nrows)*ncols*4));
        const double us = time_us([&] {
            mmq_direct<ncg, nmt, nwarps, bsm, exact, mode><<<nb, dim3(WARP_SIZE, nwarps)>>>(x, y, dst, seg, cnt, tables, nunits, nrows, ncols, nrows);
        });
        CHECK(cudaGetLastError());
        char name[96];
        snprintf(name, sizeof(name), "direct%s%s r%d w%d x%d (%d regs)", exact ? " exact" : "", mode == 0 ? "" : (mode == 1 ? " loads" : " math"), 16*nmt, nwarps, per_sm, at.numRegs);
        check(name, us, dst, size_t(nrows)*ncols, bytes);
    }
}
