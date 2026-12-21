// The kernel of the current build as the reference of bench.cu. Compiled once, as it takes a minute.
#include "mmq-few.cu"

// host functions of the backend that the benchmark never calls
int  ggml_cuda_get_device() { return 0; }
void ggml_cuda_set_device(int) {}
void ggml_cuda_error(const char *, const char *, const char *, int, const char *) { abort(); }
const ggml_cuda_device_info & ggml_cuda_info() { abort(); }
bool ggml_cuda_kernel_can_use_pdl(const void *) { return false; }
int  get_mmvq_mmid_max_batch(ggml_type, int) { abort(); }
ggml_prec ggml_cuda_mmq_get_prec_src1(ggml_type, ggml_prec, int) { abort(); }
bool ggml_cuda_mmq_prec_src1_supported(ggml_prec) { abort(); }
std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context &, int, int) { abort(); }
void quantize_mmq_few_q8_1_cuda(const void *, ggml_type, void *, mmq_q8_1_ds_layout, mmq_few_order, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t) { abort(); }
void quantize_mmq_few_nvfp4_cuda(const void *, ggml_type, void *, float *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t) { abort(); }
void quantize_mmq_few_f16_cuda(const void *, ggml_type, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t) { abort(); }
void quantize_mmq_few_id_q8_1_cuda(const void *, ggml_type, const int32_t *, void *, int *, mmq_q8_1_ds_layout, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float *, int64_t, int64_t, int64_t, cudaStream_t) { abort(); }
void quantize_mmq_few_wmma_q8_1_cuda(const void *, ggml_type, void *, mmq_q8_1_ds_layout, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t) { abort(); }

void base_run(const char * x, const int4 * y, float * dst, int nunits, int nrows, int ncols, int64_t stride_row_x) {
    const int nblocks = (nrows + MMQ_FEW_NROWS - 1)/MMQ_FEW_NROWS;
    if (ncols <= 8) {
        mul_mat_q_few<GGML_TYPE_IQ2_XS, 1, 1, false, false><<<nblocks, dim3(WARP_SIZE, MMQ_FEW_NWARPS), mmq_few_nbytes_shared(GGML_TYPE_IQ2_XS, 1, 1, false)>>>(
            x, y, nullptr, nullptr, dst, nunits, nrows, ncols, stride_row_x, nrows, 1, 0, 0, 1, 0, 0, true, nullptr);
    } else {
        mul_mat_q_few<GGML_TYPE_IQ2_XS, 2, 1, false, false><<<nblocks, dim3(WARP_SIZE, MMQ_FEW_NWARPS), mmq_few_nbytes_shared(GGML_TYPE_IQ2_XS, 2, 1, false)>>>(
            x, y, nullptr, nullptr, dst, nunits, nrows, ncols, stride_row_x, nrows, 1, 0, 0, 1, 0, 0, true, nullptr);
    }
}
