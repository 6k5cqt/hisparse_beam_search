#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include <cuda_fp16.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include "topk/decode_select_k.cuh"

int main() {
    constexpr int heads = 32, pages = 512, count = 63;
    std::vector<int32_t> indices(heads * pages);
    std::vector<half> scores(heads * pages);
    for (int h = 0; h < heads; ++h) {
        std::iota(indices.begin() + h * pages, indices.begin() + (h + 1) * pages, 0);
        for (int p = 0; p < pages; ++p) scores[h * pages + p] = __float2half(float((p + h) % pages));
    }
    thrust::device_vector<int32_t> gpu_ids(indices), choice(heads * count);
    thrust::device_vector<half> gpu_scores(scores), values(heads * count);
    thrust::device_vector<char> work(heads * pages * 2 * (sizeof(half) + sizeof(int32_t)));
    decode_select_k<half, int32_t, heads>(gpu_scores.data().get(), gpu_ids.data().get(),
        work.data().get(), pages, count, values.data().get(), choice.data().get());
    cudaError_t result = cudaDeviceSynchronize();
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        return EXIT_FAILURE;
    }
    thrust::host_vector<int32_t> selected(choice);
    for (int h = 0; h < heads; ++h) {
        std::vector<int32_t> row(selected.begin() + h * count, selected.begin() + (h + 1) * count);
        std::sort(row.begin(), row.end());
        if (std::adjacent_find(row.begin(), row.end()) != row.end()) return EXIT_FAILURE;
        for (const auto p : row) {
            if (p < 0 || p >= pages || (p + h) % pages < pages - count) return EXIT_FAILURE;
        }
    }
    std::printf("Official Quest CUDA top-k: %d heads x %d pages, all top-%d sets match\n", heads, pages, count);
}
