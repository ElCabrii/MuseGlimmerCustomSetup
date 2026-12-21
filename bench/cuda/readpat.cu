// Read bandwidth by access order. A region of S bytes is read once per kernel, in steps of 2368 bytes; the kernels walk through a large buffer like the layers of a model.
// Orders: 0 = every warp its own contiguous range; c > 0 = the warps take turns with chunks of c steps, so that all of them read near each other.
#include <cstdio>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <vector>
#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%d %s\n", __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static constexpr int STEP = 2368;

template <int prefetch>
__global__ void rd(const char * x, unsigned total, unsigned chunk, int * out) {
    const unsigned nw = gridDim.x*(blockDim.x/32), w = blockIdx.x*(blockDim.x/32) + threadIdx.y*0 + threadIdx.x/32, t = threadIdx.x % 32;
    int4 acc = {0, 0, 0, 0};
    auto step = [&](const unsigned p) {
        const int4 * q = (const int4 *) (x + size_t(p)*STEP) + t;
        int4 a = __ldcg(q), b = __ldcg(q + 32), c = __ldcg(q + 64), d = __ldcg(q + 96), e = __ldcg(q + 116);
        acc.x += a.x ^ b.y ^ e.x; acc.y += c.z ^ d.w; acc.z += a.y ^ b.z ^ c.w ^ d.x; acc.w += a.w*b.x + c.x*d.y + a.z + b.w + c.y + d.z + e.y + e.z + e.w;
    };
    if (chunk == 0) {
        const unsigned p0 = (unsigned long long) total*w/nw, p1 = (unsigned long long) total*(w + 1)/nw;
        for (unsigned p = p0; p < p1; ++p) { step(p); }
    } else {
        for (unsigned c = w*chunk; c < total; c += nw*chunk) {
            for (unsigned p = c; p < min(c + chunk, total); ++p) { step(p); }
        }
    }
    if (acc.x == 12345 && acc.y == 54321 && acc.z == 777 && acc.w == 1) { *out = 1; }
}

int main(int argc, char ** argv) {
    cudaDeviceProp prop; CHECK(cudaGetDeviceProperties(&prop, 0));
    const int nsm = prop.multiProcessorCount;
    const size_t GB = 1ull << 30; size_t pool = size_t(argc > 1 ? atoi(argv[1]) : 7)*GB;
    char * buf = nullptr; while (cudaMalloc(&buf, pool) != cudaSuccess) { pool -= GB/4; }
    int * out; CHECK(cudaMalloc(&out, 4)); CHECK(cudaMemset(buf, 1, pool));
    printf("%d SMs, %.2f GB buffer\n%26s", nsm, pool/1e9, "MB per kernel:");
    const double sizes[] = { 7.9, 16, 38.4, 76.8, 200 };
    for (double s : sizes) { printf("%8.1f", s); } printf("   GB/s\n");
    for (int blocks : { 1, 2, 4 }) for (int nwarps : { 4, 8 }) for (unsigned chunk : { 0u, 1u, 2u, 4u, 13u, 39u }) {
        if (blocks*nwarps < 4 || blocks*nwarps > 16) { continue; }
        printf("%d blocks x %d warps, %-8s", blocks, nwarps, chunk ? (std::string("turns ") + std::to_string(chunk)).c_str() : "own part");
        for (double s : sizes) {
            const unsigned total = unsigned(s*1e6/STEP); const size_t reg = (size_t(total)*STEP + 255)/256*256; const int n = int(std::min<size_t>(pool/reg, 400));
            cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b)); double best = 0;
            for (int rep = 0; rep < 3; ++rep) {
                CHECK(cudaEventRecord(a));
                for (int i = 0; i < n; ++i) { rd<0><<<nsm*blocks, nwarps*32>>>(buf + i*reg, total, chunk, out); }
                CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b)); float ms; CHECK(cudaEventElapsedTime(&ms, a, b));
                best = std::max(best, double(total)*STEP*n/ms/1e6);
            }
            printf("%8.0f", best);
        }
        printf("\n");
    }
    return 0;
}

