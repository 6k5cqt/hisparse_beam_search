#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include "decode/decode_attn.cuh"

using namespace flashinfer;

int main() {
    constexpr int page = 16, heads = 32, dim = 128, pages = 513;
    constexpr int chunks = (pages + page - 1) / page;
    constexpr auto layout = QKVLayout::kNHD;
    std::vector<int32_t> indices(chunks);
    std::iota(indices.begin(), indices.end(), 0);
    std::vector<int32_t> indptr{0, chunks};
    std::vector<half> data(chunks * 2 * page * heads * dim);
    paged_kv_t<PageStorage::kIndices, layout, half, int32_t> host(
        heads, page, dim, 1, 0, 1, chunks - 1, data.data(), indices.data(), indptr.data());
    for (int p = 0; p < pages - 1; ++p) {
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < dim; ++d) {
                int chunk = p / page, entry = p % page;
                data[host.get_k_elem_offset(chunk, h, entry, d)] = __float2half(float(p % 17 + 1) / 32);
                data[host.get_v_elem_offset(chunk, h, entry, d)] = __float2half(float(-(p % 13) - 1) / 32);
            }
        }
    }
    thrust::device_vector<half> q(heads * dim, __float2half(1.0f));
    thrust::device_vector<half> output(heads * (pages - 1));
    thrust::device_vector<half> gpu_data(data);
    thrust::device_vector<int32_t> gpu_idx(indices), gpu_ptr(indptr);
    paged_kv_t<PageStorage::kIndices, layout, half, int32_t> gpu(
        heads, page, dim, 1, 0, 1, chunks - 1, gpu_data.data().get(), gpu_idx.data().get(), gpu_ptr.data().get());
    auto status = MaxPossibleSampleWithPagedKVCache<PageStorage::kIndices, layout, half, half, int32_t>(
        q.data().get(), gpu, output.data().get(), heads, RotaryMode::kNone);
    if (status == cudaSuccess) status = cudaDeviceSynchronize();
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        return EXIT_FAILURE;
    }
    thrust::host_vector<half> actual(output);
    for (int h = 0; h < heads; ++h) {
        for (int p = 0; p < pages - 1; ++p) {
            float score = __half2float(actual[h * (pages - 1) + p]);
            float expected = float(dim * (p % 17 + 1)) / 32;
            if (score != expected) {
                std::fprintf(stderr, "Head %d page %d: %.3f vs %.3f\n", h, p, score, expected);
                return EXIT_FAILURE;
            }
        }
    }
    std::printf("Official Quest CUDA estimator: %d heads x %d pages, all values match\n", heads, pages - 1);
}
