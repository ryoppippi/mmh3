#include <cassert>
#include <cuda_runtime.h>

using __nv_bfloat16 = uint16_t;
constexpr auto cudaErrorNotSupported = cudaErrorInvalidDevice;
struct Mmh3AttentionLayout {
    int64_t token_stride[4], head_stride[4], batch_stride[4];
    int32_t heads_per_key_value, causal;
};

#include "../attention/sparse.cu"

constexpr int heads = 3, tokens = 65, tiles = 2, windows = 3, rows = windows * tokens;
constexpr int width = heads * 128, entries = heads * tiles, elements = tokens * width;
static uint16_t packed[3 * rows * width], output[rows * width], gate[rows * width];
static float qpool[entries * 128], kpool[entries * 128], vpool[entries * 128];
static float mean[width], variance[width], offsets[heads * tokens], tails[entries * 130];
static int32_t starts[] = {64, 0}, lengths[] = {1, 64}, counts[entries];
static uint16_t routes[entries * tiles];
constexpr int count = windows * entries;
static int calls, fail_at;
static bool gated;

static int check(const void *q, const void *k, const void *v, void *out, int t, int h,
                 const Mmh3AttentionLayout *layout, float scale,
                 const Mmh3QuantizedWorkspace *quant, int ready, cudaStream_t stream) {
    auto *base = packed + calls * elements * 3;
    assert(q == base && k == base + width && v == base + width * 2);
    assert(out == output + calls * elements && t == tokens && h == heads);
    assert(scale == 1.0f / std::sqrt(128.0f) && !quant && !ready && stream == &calls);
    assert(!layout->causal && layout->heads_per_key_value == 1);
    for (int i = 0; i < 4; ++i) {
        assert(layout->token_stride[i] == (i == 3 ? width : 3 * width));
        assert(layout->head_stride[i] == 128 && !layout->batch_stride[i]);
    }
    return ++calls == fail_at ? cudaErrorLaunchFailure : cudaSuccess;
}

extern "C" int mmh3_sparse_attention(const void *q, const void *k, const void *v, void *out, int t,
                                     int h, const Mmh3AttentionLayout *layout, float scale,
                                     float tau, int ks, int ke, int qs, int qe,
                                     const Mmh3SparseWorkspace *w, const Mmh3QuantizedWorkspace *a,
                                     int ready, cudaStream_t stream) {
    assert(tau == 1.3f && ks == 0 && ke == 1 && qs == 1 && qe == 2);
    assert(w->centroids == qpool && w->block_keys == kpool && w->value_sums == vpool);
    assert(w->key_mean == mean && w->key_variance == variance && w->row_offsets == offsets);
    assert(w->routes == routes && w->route_counts == counts && w->tail_max == tails);
    assert(w->tail_sum == tails + entries && w->tail_values == tails + 2 * entries);
    return check(q, k, v, out, t, h, layout, scale, a, ready, stream);
}

extern "C" int mmh3_vsa_attention(const void *q, const void *k, const void *v, const void *g,
                                  int64_t stride, void *out, int t, int h,
                                  const Mmh3AttentionLayout *layout, float scale, int blocks,
                                  int prefix, int kept, const Mmh3VsaWorkspace *w,
                                  const Mmh3QuantizedWorkspace *a, int ready, cudaStream_t stream) {
    assert(g == (gated ? gate + calls * elements : nullptr) && stride == width);
    assert(blocks == tiles && prefix == 1 && kept == 1);
    assert(w->tile_starts == starts && w->tile_lengths == lengths);
    assert(w->pooled_query == qpool && w->pooled_key == kpool && w->pooled_value == vpool);
    assert(w->routes == routes && w->route_counts == counts && w->coarse == tails);
    return check(q, k, v, out, t, h, layout, scale, a, ready, stream);
}

template <typename... Buffers>
static void test(const char *name, uint32_t *p, size_t words, Buffers &...buffers) {
    void *b[] = {buffers...};
    size_t sizes[] = {sizeof(buffers)...};
    constexpr size_t n = sizeof...(buffers);
    auto run = [&](size_t num, size_t len, int total = count, unsigned group = 256,
                   bool groups = true) {
        calls = 0;
        return launch_sparse(name, b, sizes, num, p, len, total, group, groups, &calls);
    };
    fail_at = 0;
    assert(run(n, words) == cudaSuccess && calls == windows);
    fail_at = 2;
    assert(run(n, words) == cudaErrorLaunchFailure && calls == 2);
    assert(run(n + 2, words) == cudaErrorInvalidValue && !calls);
    assert(run(n, words - 1) == cudaErrorInvalidValue && !calls);
    assert(run(n, words, count - 1) == cudaErrorInvalidValue && !calls);
    assert(run(n, words, count, 128) == cudaErrorInvalidValue && !calls);
    assert(run(n, words, count, 256, false) == cudaErrorInvalidValue && !calls);
    for (size_t i = 0; i < n; ++i) {
        --sizes[i];
        assert(run(n, words) == cudaErrorInvalidValue && !calls);
        ++sizes[i];
        auto *saved = b[i];
        b[i] = i ? b[0] : nullptr;
        assert(run(n, words) == cudaErrorInvalidValue && !calls);
        b[i] = saved;
    }
    auto reject = [&](int i, uint32_t value) {
        auto saved = p[i];
        p[i] = value;
        assert(run(n, words) == cudaErrorInvalidValue && !calls);
        p[i] = saved;
    };
    reject(0, UINT32_MAX);
    reject(1, 65536);
    reject(2, 0);
    reject(2, 65536);
    reject(2, 2);
    reject(3, 4097);
    if (words == 9) {
        reject(4, __float_as_uint(INFINITY));
        reject(4, __float_as_uint(NAN));
        reject(5, 2);
        reject(6, 3);
        reject(7, 3);
        reject(8, 3);
    } else {
        reject(4, 3);
        reject(5, 0);
        reject(5, 2);
    }
}

int main() {
    uint32_t sol[] = {rows, heads, windows, tiles, __float_as_uint(1.3f), 0, 1, 1, 2};
    test("mpp_sol_bf16_128", sol, 9, packed, output, qpool, kpool, vpool, mean, variance, offsets,
         routes, counts, tails);
    uint32_t vsa[] = {rows, heads, windows, tiles, 1, 1};
    test("mpp_vsa_bf16_128", vsa, 6, packed, output, starts, lengths, qpool, kpool, vpool, routes,
         counts, tails);
    gated = true;
    test("mpp_vsa_bf16_128", vsa, 6, packed, output, starts, lengths, qpool, kpool, vpool, routes,
         counts, tails, gate);
}
