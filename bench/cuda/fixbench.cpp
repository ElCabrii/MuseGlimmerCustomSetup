// Time per op in a chain of N independent-weight ops on the real CUDA backend (CUDA graph, warm). Fixed cost of a mat-mul = intercept over the number of rows.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

static ggml_backend_t be;
static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct weights { ggml_context * c; ggml_backend_buffer_t b; std::vector<ggml_tensor *> t; };
static weights make_weights(ggml_type type, int k, int rows, int n) {
    weights w; w.c = ggml_init({ size_t(n + 8)*ggml_tensor_overhead(), nullptr, true });
    for (int i = 0; i < n; ++i) { w.t.push_back(ggml_new_tensor_2d(w.c, type, k, rows)); }
    w.b = ggml_backend_alloc_ctx_tensors(w.c, be);
    if (!w.b) { printf("no memory\n"); exit(1); }
    ggml_backend_buffer_set_usage(w.b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<uint8_t> d(ggml_nbytes(w.t[0]));
    for (size_t i = 0; i < d.size(); ++i) { d[i] = uint8_t(i*2654435761u >> 13); }
    for (auto * t : w.t) { ggml_backend_tensor_set(t, d.data(), 0, d.size()); }
    return w;
}
static void free_weights(weights & w) { ggml_backend_buffer_free(w.b); ggml_free(w.c); }

// us per element of the chain
static double run(int k, int cols, int n, const std::function<ggml_tensor *(ggml_context *, ggml_tensor *, int)> & op) {
    ggml_context * c = ggml_init({ 8192*ggml_tensor_overhead() + ggml_graph_overhead_custom(8192, false), nullptr, true });
    ggml_cgraph * g = ggml_new_graph_custom(c, 8192, false);
    std::vector<ggml_tensor *> in;
    ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, cols);
    for (int i = 0; i < n; ++i) { ggml_build_forward_expand(g, op(c, ggml_scale(c, x, 1.0f), i)); }
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be);
    if (!b) { printf("no memory\n"); exit(1); }
    std::vector<float> d(size_t(k)*cols); for (auto & f : d) { f = rand()/float(RAND_MAX) - 0.5f; }
    ggml_backend_tensor_set(x, d.data(), 0, d.size()*4);
    for (int i = 0; i < 4; ++i) { ggml_backend_graph_compute(be, g); }
    std::vector<double> t;
    for (int i = 0; i < 25; ++i) { const double t0 = now(); ggml_backend_graph_compute(be, g); t.push_back(now() - t0); }
    std::sort(t.begin(), t.end());
    ggml_backend_buffer_free(b); ggml_free(c);
    return t[t.size()/4]/n;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!be) { printf("no gpu backend\n"); return 1; }
    const int cols = argc > 1 ? atoi(argv[1]) : 8;
    const int n = 32;
    const ggml_type type = argc > 2 && !strcmp(argv[2], "iq4") ? GGML_TYPE_IQ4_XS : (argc > 2 && !strcmp(argv[2], "iq3") ? GGML_TYPE_IQ3_S : GGML_TYPE_IQ2_XS);
    printf("== %s, %d columns, %d ops per graph\n", ggml_type_name(type), cols, n);
    for (int k : { 6656, 4096, 19968 }) {
        const double scale = run(k, cols, n, [](ggml_context * c, ggml_tensor * x, int) { return ggml_scale(c, x, 2.0f); })/2;
        printf("k %5d: SCALE alone %.1f us (subtracted below)\n", k, scale);
        double sx = 0, sy = 0, sxx = 0, sxy = 0; int m = 0;
        for (int rows : { 64, 512, 2048, 4096, 6656, 13312, 19968, 39936 }) {
            const double mb = ggml_row_size(type, k)*double(rows)/1e6;
            if (mb > 80 || mb*n > 5000) { continue; }
            weights w = make_weights(type, k, rows, n);
            const double us = run(k, cols, n, [&](ggml_context * c, ggml_tensor * x, int i) { return ggml_mul_mat(c, w.t[i], x); }) - scale;
            free_weights(w);
            printf("   %5d rows %6.1f MB %7.1f us %5.0f GB/s\n", rows, mb, us, mb*1e3/us);
            if (mb > 5) { sx += mb; sy += us; sxx += mb*mb; sxy += mb*us; m++; }
        }
        if (m > 1) { const double b = (m*sxy - sx*sy)/(m*sxx - sx*sx), a = (sy - b*sx)/m; printf("   fit: %.1f us fixed + %.0f GB/s\n", a, 1e3/b); }
    }
    ggml_backend_free(be);
    return 0;
}
