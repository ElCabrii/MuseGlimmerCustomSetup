// Read bandwidth by total footprint and by the way the memory is allocated (cudaMalloc, or the virtual memory API with 2 MB pages).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
#include <cuda.h>
#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%d %s\n", __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define CU(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char * s_ = ""; cuGetErrorString(e_, &s_); printf("line %d: %s\n", __LINE__, s_); return nullptr; } } while (0)
static constexpr int STEP = 2368;

__global__ void rd(const char * x, unsigned total, int * out) {
    const unsigned nw = gridDim.x*(blockDim.x/32), w = blockIdx.x*(blockDim.x/32) + threadIdx.x/32, t = threadIdx.x % 32;
    int4 acc = {0, 0, 0, 0};
    const unsigned p0 = (unsigned long long) total*w/nw, p1 = (unsigned long long) total*(w + 1)/nw;
    for (unsigned p = p0; p < p1; ++p) {
        const int4 * q = (const int4 *) (x + size_t(p)*STEP) + t;
        int4 a = __ldcg(q), b = __ldcg(q + 32), c = __ldcg(q + 64), d = __ldcg(q + 96), e = __ldcg(q + 116);
        acc.x += a.x ^ b.y ^ e.x; acc.y += c.z ^ d.w; acc.z += a.y ^ b.z ^ c.w ^ d.x; acc.w += a.w*b.x + c.x*d.y + a.z + b.w + c.y + d.z + e.y + e.z + e.w;
    }
    if (acc.x == 12345 && acc.y == 54321 && acc.z == 777 && acc.w == 1) { *out = 1; }
}

static char * vmm_alloc(size_t size, size_t chunk) {
    CUmemAllocationProp p; memset(&p, 0, sizeof(p));
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type = CU_MEM_LOCATION_TYPE_DEVICE; p.location.id = 0;
    size_t gmin = 0, grec = 0;
    CU(cuMemGetAllocationGranularity(&gmin, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM)); CU(cuMemGetAllocationGranularity(&grec, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    CUdeviceptr v; CU(cuMemAddressReserve(&v, size, size_t(1) << 30, 0, 0));
    for (size_t o = 0; o < size; o += chunk) {
        CUmemGenericAllocationHandle h; CU(cuMemCreate(&h, std::min(chunk, size - o), &p, 0)); CU(cuMemMap(v + o, std::min(chunk, size - o), 0, h, 0)); cuMemRelease(h);
    }
    CUmemAccessDesc ac; ac.location = p.location; ac.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE; CU(cuMemSetAccess(v, size, &ac, 1));
    printf("   (granularity min %zu KB, recommended %zu KB)\n", gmin >> 10, grec >> 10);
    return (char *) v;
}

int main(int argc, char ** argv) {
    const int kind = atoi(argv[1]); // 0 cudaMalloc, 1 one VMM allocation, 2 VMM in 64 MB pieces, 3 many cudaMalloc of 256 MB
    cudaDeviceProp prop; CHECK(cudaGetDeviceProperties(&prop, 0)); const int nsm = prop.multiProcessorCount;
    const size_t MB = 1 << 20, pool = 7168*MB; std::vector<char *> part; const size_t psize = kind == 3 ? 256*MB : pool;
    if (kind == 0) { char * b; CHECK(cudaMalloc(&b, pool)); part.push_back(b); }
    if (kind == 1 || kind == 2) { char * b = vmm_alloc(pool, kind == 1 ? pool : 64*MB); if (!b) { return 1; } part.push_back(b); }
    if (kind == 3) { for (size_t o = 0; o < pool; o += psize) { char * b; CHECK(cudaMalloc(&b, psize)); part.push_back(b); } }
    for (char * b : part) { CHECK(cudaMemset(b, 1, psize)); }
    int * out; CHECK(cudaMalloc(&out, 4));
    const char * names[] = { "cudaMalloc, one buffer", "VMM, one piece", "VMM, 64 MB pieces", "cudaMalloc, 256 MB each" };
    printf("%-24s ptr %% 2MB = %zu KB |", names[kind], (size_t(part[0]) % (2*MB)) >> 10);
    const size_t reg = 32*MB; const unsigned total = unsigned(reg/STEP);
    for (size_t foot : { 256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168 }) {
        const int n = int(foot*MB/reg), loops = std::max(1, int(4096/foot)); cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b)); double best = 0;
        for (int rep = 0; rep < 5; ++rep) {
            CHECK(cudaEventRecord(a));
            for (int l = 0; l < loops; ++l) for (int i = 0; i < n; ++i) { rd<<<nsm*2, 128>>>(part[(i*reg)/psize] + (i*reg) % psize, total, out); }
            CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b)); float ms; CHECK(cudaEventElapsedTime(&ms, a, b)); best = std::max(best, double(total)*STEP*n*loops/ms/1e6);
        }
        printf(" %.1fG:%.0f", foot/1024.0, best);
    }
    printf("\n"); return 0;
}
