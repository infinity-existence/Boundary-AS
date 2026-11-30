#include <stdint.h>
#include <stdlib.h>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

static int64_t find_root(int64_t *parent, int64_t node) {
    while (parent[node] != node) {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    return node;
}

static int64_t join(int64_t *parent, int64_t *sizes, int64_t u, int64_t v, int64_t biggest) {
    u = find_root(parent, u);
    v = find_root(parent, v);
    if (u == v) return biggest;
    if (sizes[u] < sizes[v]) {
        int64_t temp = u; u = v; v = temp;
    }
    parent[v] = u;
    sizes[u] += sizes[v];
    return sizes[u] > biggest ? sizes[u] : biggest;
}

/* All calculations are integer connectivity bookkeeping. The Python caller
 * retains graph validation, checkpoint positions, division and AUC math. */
EXPORT int reverse_lcc_counts(int64_t n, const int64_t *indptr, const int64_t *indices,
                              const int64_t *order, int64_t count, int64_t *out) {
    if (n <= 0 || count < 0 || count > n) return -2;
    int64_t *parent = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    int64_t *sizes = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    unsigned char *active = (unsigned char *)malloc((size_t)n);
    if (!parent || !sizes || !active) {
        free(parent); free(sizes); free(active);
        return -1;
    }
    for (int64_t u = 0; u < n; ++u) {
        parent[u] = u;
        sizes[u] = 1;
        active[u] = 1;
    }
    for (int64_t i = 0; i < count; ++i) active[order[i]] = 0;
    int64_t biggest = 1;
    for (int64_t u = 0; u < n; ++u) {
        if (!active[u]) continue;
        for (int64_t p = indptr[u]; p < indptr[u+1]; ++p) {
            int64_t v = indices[p];
            if (v > u && active[v]) biggest = join(parent, sizes, u, v, biggest);
        }
    }
    out[count] = biggest;
    for (int64_t i = count; i-- > 0;) {
        int64_t u = order[i];
        active[u] = 1;
        for (int64_t p = indptr[u]; p < indptr[u+1]; ++p) {
            int64_t v = indices[p];
            if (active[v]) biggest = join(parent, sizes, u, v, biggest);
        }
        out[i] = biggest;
    }
    free(parent); free(sizes); free(active);
    return 0;
}
