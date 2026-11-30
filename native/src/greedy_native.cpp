// Equivalent unweighted undirected CNM implementation of the retained lazy heap.
// Compile with -fno-fast-math -ffp-contract=off. No parallel reductions or FMA.
#include <algorithm>
#include <cstdint>
#include <new>
#include <queue>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

struct Item {
    double neg_gain;
    int64_t u;
    int64_t v;
};

struct Later {
    bool operator()(const Item& a, const Item& b) const {
        if (a.neg_gain != b.neg_gain) return a.neg_gain > b.neg_gain;
        if (a.u != b.u) return a.u > b.u;
        return a.v > b.v;
    }
};

static int64_t root(std::vector<int64_t>& parent, int64_t u) {
    while (parent[u] != u) {
        parent[u] = parent[parent[u]];
        u = parent[u];
    }
    return u;
}

extern "C" EXPORT int greedy_cnm(
    int64_t n, int64_t edge_count, const int64_t* left, const int64_t* right,
    int64_t* roots_out, int64_t* trace_u, int64_t* trace_v, double* trace_gain,
    int64_t* merge_count_out, int64_t* max_heap_out) {
    if (n < 0 || edge_count < 0) return -2;
    try {
        std::vector<int64_t> degrees(n, 0), parent(n);
        std::vector<unsigned char> alive(n, 1), flags(n, 0);
        std::vector<double> a(n, 0.0);
        std::vector<std::unordered_map<int64_t, double>> dq(n);
        for (int64_t i = 0; i < n; ++i) parent[i] = i;
        for (int64_t i = 0; i < edge_count; ++i) {
            const int64_t u = left[i], v = right[i];
            if (u < 0 || v < 0 || u >= n || v >= n || u == v) return -3;
            ++degrees[u]; ++degrees[v];
        }
        *merge_count_out = 0;
        *max_heap_out = 0;
        if (edge_count == 0) {
            for (int64_t i = 0; i < n; ++i) roots_out[i] = i;
            return 0;
        }
        const double q0 = 1.0 / static_cast<double>(edge_count);
        for (int64_t i = 0; i < n; ++i) {
            a[i] = static_cast<double>(degrees[i]) * q0 * 0.5;
            dq[i].reserve(static_cast<size_t>(degrees[i]));
        }
        for (int64_t i = 0; i < edge_count; ++i) {
            dq[left[i]][right[i]] += 1.0;
            dq[right[i]][left[i]] += 1.0;
        }
        std::vector<Item> initial;
        initial.reserve(static_cast<size_t>(edge_count));
        for (int64_t u = 0; u < n; ++u) {
            for (auto& entry : dq[u]) {
                const int64_t v = entry.first;
                entry.second = q0 * entry.second - (a[u] * a[v] + a[u] * a[v]);
                if (u < v) initial.push_back({-entry.second, u, v});
            }
        }
        std::priority_queue<Item, std::vector<Item>, Later> heap(Later{}, std::move(initial));
        int64_t max_heap = static_cast<int64_t>(heap.size());
        int64_t groups = n;
        std::vector<int64_t> neighbors;
        neighbors.reserve(static_cast<size_t>(n));
        while (!heap.empty() && groups > 1) {
            const Item item = heap.top();
            heap.pop();
            const int64_t u = item.u, v = item.v;
            if (!alive[u] || !alive[v]) continue;
            auto current = dq[u].find(v);
            const double gain = -item.neg_gain;
            if (current == dq[u].end() || current->second != gain) continue;
            if (gain < 0.0) break;
            const int64_t k = *merge_count_out;
            trace_u[k] = u;
            trace_v[k] = v;
            trace_gain[k] = gain;
            ++(*merge_count_out);
            alive[u] = 0;
            parent[u] = v;
            --groups;

            // Snapshot membership in the two old neighbor sets before updates.
            neighbors.clear();
            for (const auto& entry : dq[u]) {
                const int64_t w = entry.first;
                if (w == u || w == v) continue;
                flags[w] = 1;
                neighbors.push_back(w);
            }
            for (const auto& entry : dq[v]) {
                const int64_t w = entry.first;
                if (w == u || w == v) continue;
                if (flags[w] == 0) neighbors.push_back(w);
                flags[w] |= 2;
            }
            for (const int64_t w : neighbors) {
                double new_gain;
                if (flags[w] == 3) {
                    new_gain = dq[v].at(w) + dq[u].at(w);
                } else if (flags[w] == 2) {
                    new_gain = dq[v].at(w) - (a[u] * a[w] + a[w] * a[u]);
                } else {
                    new_gain = dq[u].at(w) - (a[v] * a[w] + a[w] * a[v]);
                }
                dq[v][w] = new_gain;
                dq[w][v] = new_gain;
                heap.push({-new_gain, std::min(v, w), std::max(v, w)});
                flags[w] = 0;
            }
            max_heap = std::max(max_heap, static_cast<int64_t>(heap.size()));
            for (const auto& entry : dq[u]) dq[entry.first].erase(u);
            dq[u].clear();
            a[v] += a[u];
            a[u] = 0.0;
        }
        for (int64_t i = 0; i < n; ++i) roots_out[i] = root(parent, i);
        *max_heap_out = max_heap;
        return 0;
    } catch (const std::bad_alloc&) {
        return -1;
    } catch (...) {
        return -4;
    }
}

template <typename Index>
static int greedy_cnm_csr_impl(
    int64_t n, const Index* indptr, const Index* indices, const uint8_t* alive_mask,
    int64_t* active_nodes, int64_t* roots_out, int64_t* trace_u, int64_t* trace_v,
    double* trace_gain, int64_t* merge_count_out, int64_t* max_heap_out,
    int64_t* edge_count_out) {
    if (n < 0) return -2;
    try {
        std::vector<int64_t> local(n, -1);
        int64_t active_n = 0;
        for (int64_t u = 0; u < n; ++u) {
            if (alive_mask[u]) {
                local[u] = active_n;
                active_nodes[active_n++] = u;
            }
        }
        if (indptr[0] != 0) return -3;
        const int64_t nnz = static_cast<int64_t>(indptr[n]);
        std::vector<int64_t> left, right;
        left.reserve(static_cast<size_t>(nnz / 2));
        right.reserve(static_cast<size_t>(nnz / 2));
        for (int64_t u = 0; u < n; ++u) {
            if (local[u] < 0) continue;
            const int64_t begin = static_cast<int64_t>(indptr[u]);
            const int64_t end = static_cast<int64_t>(indptr[u + 1]);
            if (begin < 0 || end < begin || end > nnz) return -3;
            for (int64_t p = begin; p < end; ++p) {
                const int64_t v = static_cast<int64_t>(indices[p]);
                if (v < 0 || v >= n) return -3;
                if (v > u && local[v] >= 0) {
                    left.push_back(local[u]);
                    right.push_back(local[v]);
                }
            }
        }
        *edge_count_out = static_cast<int64_t>(left.size());
        return greedy_cnm(active_n, *edge_count_out, left.data(), right.data(),
            roots_out, trace_u, trace_v, trace_gain, merge_count_out, max_heap_out);
    } catch (const std::bad_alloc&) {
        return -1;
    } catch (...) {
        return -4;
    }
}

extern "C" EXPORT int greedy_cnm_csr(
    int64_t n, const void* indptr, const void* indices, int32_t index_width,
    const uint8_t* alive_mask, int64_t* active_nodes, int64_t* roots_out,
    int64_t* trace_u, int64_t* trace_v, double* trace_gain,
    int64_t* merge_count_out, int64_t* max_heap_out, int64_t* edge_count_out) {
    if (!indptr || !indices || !alive_mask || !active_nodes || !roots_out ||
        !trace_u || !trace_v || !trace_gain || !merge_count_out ||
        !max_heap_out || !edge_count_out) return -2;
    if (index_width == 4) {
        return greedy_cnm_csr_impl<int32_t>(n, static_cast<const int32_t*>(indptr),
            static_cast<const int32_t*>(indices), alive_mask, active_nodes, roots_out,
            trace_u, trace_v, trace_gain, merge_count_out, max_heap_out, edge_count_out);
    }
    if (index_width == 8) {
        return greedy_cnm_csr_impl<int64_t>(n, static_cast<const int64_t*>(indptr),
            static_cast<const int64_t*>(indices), alive_mask, active_nodes, roots_out,
            trace_u, trace_v, trace_gain, merge_count_out, max_heap_out, edge_count_out);
    }
    return -5;
}
