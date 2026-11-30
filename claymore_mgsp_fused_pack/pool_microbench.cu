#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include "mgsp_pool_append.cuh"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

constexpr int threads = 256, stride = 8192, cells = 64;
constexpr int blocks = 160, regular_n = 144 * cells * 8;
__host__ __device__ int destination(int cell) { return (cell / cells) * 10 / 9; }
__host__ __device__ int cell_for(int i) { return i < regular_n ? i / 8 : 0; }

__global__ void append_records(int n, int* counts, int* written, mn::MgspBucketRecord* pool,
                               bool warp, bool skip_lanes) {
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    int i = lane;
    if (skip_lanes) {
        if (lane % 9 == 8) return;
        i = (lane / 9) * 8 + lane % 9;
    }
    if (i >= n) return;
    const int cell = cell_for(i);
    atomicAdd(counts + cell, 1); // Same cell count update as MGSP.
    mn::mgsp_append_pool(pool, written, n, destination(cell), i, warp);
}

// Packed experiment: count destinations, scan to offsets, then fill each range.
__global__ void count_destinations(int n, const mn::MgspBucketRecord* pool, int* sizes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(sizes + pool[i].block, 1);
}

__global__ void scatter_packed(int n, const mn::MgspBucketRecord* pool, const int* sizes,
                               const int* offsets, int* cursors, int* packed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto r = pool[i];
    const int slot = atomicAdd(cursors + r.block, 1);
    const int dest = offsets[r.block] + slot;
    if (slot >= sizes[r.block] || dest >= n) {
        asm volatile("trap;");
        return;
    }
    packed[dest] = r.entry;
}

struct SlottedRecord { int block, entry, slot; };
static_assert(sizeof(SlottedRecord) == 12);

__global__ void append_and_count(int n, int* counts, int* written, int* sizes,
                                 SlottedRecord* pool, bool skip_lanes) {
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (skip_lanes && lane % 9 == 8) return;
    const int i = skip_lanes ? (lane / 9) * 8 + lane % 9 : lane;
    if (i >= n) return;
    const int cell = cell_for(i);
    const int block = destination(cell);
    atomicAdd(counts + cell, 1);
    const int slot = atomicAdd(sizes + block, 1);
    const int record = mn::mgsp_pool_slot(written, true);
    if (record >= n) {
        asm volatile("trap;");
        return;
    }
    pool[record] = {block, i, slot};
}

__global__ void scatter_slotted(int n, const int* written, const SlottedRecord* pool,
                                 const int* sizes, const int* offsets, int* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || i >= *written) return;
    const auto r = pool[i];
    if (r.block < 0 || r.block >= blocks) {
        asm volatile("trap;");
        return;
    }
    const int out = offsets[r.block] + r.slot;
    if (r.slot < 0 || r.slot >= sizes[r.block] || out < 0 || out >= n) {
        asm volatile("trap;");
        return;
    }
    output[out] = r.entry;
}

enum class Layout { strided, packed, fused };

struct Bench {
    int *counts{}, *written{}, *sizes{}, *data{};
    mn::MgspBucketRecord* pool{};
    SlottedRecord* slotted{};
    int *offsets{}, *cursors{}, *packed{};
    void* scan_temp{};
    std::size_t scan_bytes = 0;
    cudaEvent_t start{}, stop{};

    Bench() {
        check(cudaMalloc(&counts, blocks * cells * sizeof(int)));
        check(cudaMalloc(&written, sizeof(int)));
        check(cudaMalloc(&sizes, blocks * sizeof(int)));
        check(cudaMalloc(&data, blocks * stride * sizeof(int)));
        check(cudaMalloc(&pool, (regular_n + 160) * sizeof(*pool)));
        check(cudaMalloc(&slotted, (regular_n + 160) * sizeof(*slotted)));
        check(cudaMalloc(&offsets, blocks * sizeof(int)));
        check(cudaMalloc(&cursors, blocks * sizeof(int)));
        check(cudaMalloc(&packed, (regular_n + 160) * sizeof(int)));
        check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, sizes, offsets, blocks));
        if (scan_bytes) check(cudaMalloc(&scan_temp, scan_bytes));
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
    }
    ~Bench() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cudaFree(scan_temp);
        cudaFree(packed);
        cudaFree(cursors);
        cudaFree(offsets);
        cudaFree(slotted);
        cudaFree(pool);
        cudaFree(data);
        cudaFree(sizes);
        cudaFree(written);
        cudaFree(counts);
    }

    void launch(int n, bool warp, bool scatter, bool skip = false) {
        const int logical_threads = skip ? ((n + 7) / 8) * 9 : n;
        check(cudaMemsetAsync(written, 0, sizeof(int)));
        check(cudaMemsetAsync(counts, 0, blocks * cells * sizeof(int)));
        append_records<<<(logical_threads + threads - 1) / threads, threads>>>(
            n, counts, written, pool, warp, skip);
        check(cudaGetLastError());
        if (scatter) {
            check(cudaMemsetAsync(sizes, 0, blocks * sizeof(int)));
            mn::mgsp_scatter_bucket_pool<stride><<<(n + threads - 1) / threads, threads>>>(
                n, written, pool, blocks, sizes, data);
            check(cudaGetLastError());
        }
    }

    void validate(int n, bool warp, bool skip) {
        launch(n, warp, true, skip);
        check(cudaDeviceSynchronize());

        int actual = 0;
        check(cudaMemcpy(&actual, written, sizeof(int), cudaMemcpyDeviceToHost));
        if (actual != n) throw std::runtime_error("Incorrect pool record count");
        std::vector<int> cell_counts(blocks * cells), sizes_cpu(blocks), output(blocks * stride);
        std::vector<mn::MgspBucketRecord> records(n);
        check(cudaMemcpy(cell_counts.data(), counts, cell_counts.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(sizes_cpu.data(), sizes, sizes_cpu.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(output.data(), data, output.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(records.data(), pool, records.size() * sizeof(*pool), cudaMemcpyDeviceToHost));

        std::vector<int> expected_cell(cell_counts.size()), expected_block(blocks);
        for (int i = 0; i < n; ++i) {
            ++expected_cell[cell_for(i)];
            ++expected_block[destination(cell_for(i))];
        }
        if (expected_cell != cell_counts || expected_block != sizes_cpu)
            throw std::runtime_error("Wrong per-cell or per-block counts");

        std::vector<bool> seen_pool(n), seen_bucket(n);
        const auto verify = [n](int i, int b, std::vector<bool>& seen) {
            if (i < 0 || i >= n || seen[i] || destination(cell_for(i)) != b)
                throw std::runtime_error("Missing, duplicate, or misrouted particle index");
            seen[i] = true;
        };
        for (const auto& r : records) verify(r.entry, r.block, seen_pool);
        for (int b = 0; b < blocks; ++b)
            for (int j = 0; j < sizes_cpu[b]; ++j)
                verify(output[b * stride + j], b, seen_bucket);
        if (std::count(seen_pool.begin(), seen_pool.end(), true) != n ||
            std::count(seen_bucket.begin(), seen_bucket.end(), true) != n)
            throw std::runtime_error("Incomplete pool or bucket output");
    }

    void launch_packed(int n, bool skip = false) {
        launch(n, true, false, skip);
        const int grid = (n + threads - 1) / threads;
        check(cudaMemsetAsync(sizes, 0, blocks * sizeof(int)));
        count_destinations<<<grid, threads>>>(n, pool, sizes);
        check(cudaGetLastError());
        check(cub::DeviceScan::ExclusiveSum(scan_temp, scan_bytes, sizes, offsets, blocks));
        check(cudaMemsetAsync(cursors, 0, blocks * sizeof(int)));
        scatter_packed<<<grid, threads>>>(n, pool, sizes, offsets, cursors, packed);
        check(cudaGetLastError());
    }

    void launch_fused(int n, bool skip = false) {
        const int input_threads = skip ? ((n + 7) / 8) * 9 : n;
        check(cudaMemsetAsync(written, 0, sizeof(int)));
        check(cudaMemsetAsync(counts, 0, blocks * cells * sizeof(int)));
        check(cudaMemsetAsync(sizes, 0, blocks * sizeof(int)));
        append_and_count<<<(input_threads + threads - 1) / threads, threads>>>(
            n, counts, written, sizes, slotted, skip);
        check(cudaGetLastError());
        check(cub::DeviceScan::ExclusiveSum(scan_temp, scan_bytes, sizes, offsets, blocks));
        scatter_slotted<<<(n + threads - 1) / threads, threads>>>(
            n, written, slotted, sizes, offsets, packed);
        check(cudaGetLastError());
    }

    void validate_packed(int n, bool fused, bool skip) {
        check(cudaMemsetAsync(packed, 0xff, n * sizeof(int)));
        if (fused) check(cudaMemsetAsync(slotted, 0xff, n * sizeof(*slotted)));
        if (fused) launch_fused(n, skip);
        else launch_packed(n, skip);
        check(cudaDeviceSynchronize());

        int actual;
        check(cudaMemcpy(&actual, written, sizeof(int), cudaMemcpyDeviceToHost));
        if (actual != n) throw std::runtime_error("Incorrect packed pool record count");
        std::vector<int> o(blocks), c(blocks), data_cpu(n), expected(blocks);
        check(cudaMemcpy(o.data(), offsets, blocks * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(c.data(), sizes, blocks * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(data_cpu.data(), packed, n * sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<int> observed_cells(blocks * cells), expected_cells(blocks * cells);
        check(cudaMemcpy(observed_cells.data(), counts, observed_cells.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            ++expected[destination(cell_for(i))];
            ++expected_cells[cell_for(i)];
        }
        if (observed_cells != expected_cells) throw std::runtime_error("Wrong cell counts");
        std::vector<bool> seen(n);
        int total = 0;
        for (int b = 0; b < blocks; ++b) {
            if (c[b] != expected[b] || o[b] != total || total + c[b] > n)
                throw std::runtime_error("Incorrect packed range");
            for (int j = 0; j < c[b]; ++j) {
                const int id = data_cpu[total + j];
                if (id < 0 || id >= n || seen[id] || destination(cell_for(id)) != b)
                    throw std::runtime_error("Incorrect packed record");
                seen[id] = true;
            }
            total += c[b];
        }
        if (total != n) throw std::runtime_error("Incomplete packed output");

        if (fused) {
            std::vector<SlottedRecord> records(n);
            check(cudaMemcpy(records.data(), slotted, n * sizeof(*slotted), cudaMemcpyDeviceToHost));
            std::fill(seen.begin(), seen.end(), false);
            for (const auto& r : records) {
                if (r.block < 0 || r.block >= blocks || r.slot < 0 || r.slot >= c[r.block])
                    throw std::runtime_error("Invalid preassigned slot");
                const int at = o[r.block] + r.slot;
                if (seen[at] || data_cpu[at] != r.entry)
                    throw std::runtime_error("Duplicate or incorrect preassigned slot");
                seen[at] = true;
            }
        }
    }

    double measure(int n, Layout layout, int iterations) {
        check(cudaEventRecord(start));
        for (int i = 0; i < iterations; ++i) {
            switch (layout) {
                case Layout::strided: launch(n, true, true); break;
                case Layout::packed: launch_packed(n); break;
                case Layout::fused: launch_fused(n); break;
            }
        }
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        return 1000.0 * ms / iterations;
    }
};

int main(int argc, char** argv) try {
    const int iterations = argc > 1 ? std::stoi(argv[1]) : 200;
    if (iterations < 1 || iterations > 10000) throw std::runtime_error("Use 1–10000 iterations");
    check(cudaSetDevice(0));
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    std::cerr << "GPU: " << prop.name << "; iterations per sample: " << iterations << '\n';
    Bench b;
    for (int n : {regular_n, regular_n + 160})
        for (bool warp : {false, true})
            for (bool skip : {false, true}) b.validate(n, warp, skip);
    for (int n : {regular_n, regular_n + 160})
        for (bool fused : {false, true})
            for (bool skip : {false, true}) b.validate_packed(n, fused, skip);
    std::cerr << "PASS: exact particle IDs, packed ranges, and fused slots for regular/hotspot workloads\n";
    std::cout << "scene,phase,pair,first,baseline,variant,baseline_us,variant_us\n";

    struct Comparison { const char* name; Layout a, b; const char* an; const char* bn; };
    constexpr Comparison cases[] = {
        {"packing", Layout::strided, Layout::packed, "strided", "packed"},
        {"fusion", Layout::packed, Layout::fused, "packed", "fused"},
        {"tradeoff", Layout::strided, Layout::fused, "strided", "fused"},
    };
    for (int n : {regular_n, regular_n + 160}) {
        const char* scene = n == regular_n ? "regular" : "hotspot";
        for (const auto& test : cases) {
            b.measure(n, test.a, 25);
            b.measure(n, test.b, 25);
            for (int pair = 1; pair <= 10; ++pair) {
                double a, v;
                const bool b_first = pair % 2 == 0;
                if (b_first) {
                    v = b.measure(n, test.b, iterations);
                    a = b.measure(n, test.a, iterations);
                } else {
                    a = b.measure(n, test.a, iterations);
                    v = b.measure(n, test.b, iterations);
                }
                std::cout << scene << ',' << test.name << ',' << pair << ','
                          << (b_first ? test.bn : test.an) << ',' << test.an << ',' << test.bn
                          << ',' << a << ',' << v << '\n';
            }
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << '\n';
    return 1;
}
