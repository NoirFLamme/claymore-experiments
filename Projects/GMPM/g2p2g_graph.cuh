#ifndef GMPM_G2P2G_GRAPH_CUH
#define GMPM_G2P2G_GRAPH_CUH

#include <cuda_runtime.h>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace mn {

// One material, one device, one buffer orientation. Existing device allocations
// are external to this graph. Caller must finish each launch before resizing
// buffers or destroying this object (the simulator already syncs this stage).
class G2P2GGraph {
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
    cudaGraphNode_t clear_ = nullptr, reset_ = nullptr, transfer_ = nullptr;
    int device_ = -1;
    unsigned long long launches_ = 0;
    unsigned long long builds_ = 0;
    double setup_ms_ = 0.0;
    bool cache_updates_ = true;
    const void* cached_grid_storage_ = nullptr;
    void* cached_clear_kernel_ = nullptr;
    unsigned cached_grid_blocks_ = 0, cached_cells_per_block_ = 0;
    int* cached_counts_ = nullptr;
    std::size_t cached_count_elements_ = 0;
    unsigned long long clear_updates_ = 0, reset_updates_ = 0;
    unsigned long long transfer_updates_ = 0, clear_skips_ = 0, reset_skips_ = 0;

    static void require(cudaError_t result, const char* operation) {
        if (result != cudaSuccess) {
            std::fprintf(stderr, "GMPM graph error in %s: %s\n",
                         operation, cudaGetErrorString(result));
            std::abort();
        }
    }

public:
    G2P2GGraph() {
        const char* value = std::getenv("GMPM_GRAPH_CACHE_UPDATES");
        if (value && std::strcmp(value, "0") && std::strcmp(value, "1")) {
            std::fprintf(stderr, "GMPM_GRAPH_CACHE_UPDATES must be 0 or 1\n");
            std::abort();
        }
        cache_updates_ = !value || std::strcmp(value, "0") != 0;
    }
    G2P2GGraph(const G2P2GGraph&) = delete;
    G2P2GGraph& operator=(const G2P2GGraph&) = delete;

    ~G2P2GGraph() { reset(); }

    void reset() {
        if (!graph_ && !exec_) return;
        int previous = -1;
        const bool have_previous = cudaGetDevice(&previous) == cudaSuccess;
        if (device_ >= 0) cudaSetDevice(device_);
        if (exec_) cudaGraphExecDestroy(exec_);
        if (graph_) cudaGraphDestroy(graph_);
        if (have_previous && previous != device_) cudaSetDevice(previous);
        exec_ = nullptr;
        graph_ = nullptr;
        clear_ = reset_ = transfer_ = nullptr;
    }

    template<typename ClearKernel, typename TransferKernel, typename Grid,
             typename... Arguments>
    void launch(cudaStream_t stream, unsigned grid_blocks,
                unsigned particle_blocks, unsigned threads,
                unsigned cells_per_block, int* counts, std::size_t count_elements,
                ClearKernel clear_kernel, TransferKernel transfer_kernel,
                Grid output_grid, const void* output_grid_storage,
                Arguments... arguments) {
        if (!grid_blocks || !particle_blocks || !count_elements || !counts) {
            std::fprintf(stderr, "GMPM graph requires nonempty grid and particle work\n");
            std::abort();
        }

        // CUDA copies argument values during AddKernelNode/SetParams. These
        // local arrays need not survive this method; device allocations must.
        void* clear_arguments[] = {static_cast<void*>(&output_grid)};
        void* transfer_arguments[] = {static_cast<void*>(&arguments)...};
        cudaKernelNodeParams clear_params{};
        clear_params.func = reinterpret_cast<void*>(clear_kernel);
        clear_params.gridDim = dim3(grid_blocks);
        clear_params.blockDim = dim3(cells_per_block);
        clear_params.kernelParams = clear_arguments;

        cudaKernelNodeParams transfer_params{};
        transfer_params.func = reinterpret_cast<void*>(transfer_kernel);
        transfer_params.gridDim = dim3(particle_blocks);
        transfer_params.blockDim = dim3(threads);
        transfer_params.kernelParams = transfer_arguments;

        cudaMemsetParams reset_params{};
        reset_params.dst = counts;
        reset_params.value = 0;
        reset_params.elementSize = sizeof(int);
        reset_params.width = count_elements;
        reset_params.height = 1;

        if (!exec_) {
            const auto start = std::chrono::steady_clock::now();
            require(cudaGetDevice(&device_), "cudaGetDevice");
            require(cudaGraphCreate(&graph_, 0), "cudaGraphCreate");
            require(cudaGraphAddKernelNode(&clear_, graph_, nullptr, 0,
                                          &clear_params), "add clear_grid");
            require(cudaGraphAddMemsetNode(&reset_, graph_, &clear_, 1,
                                          &reset_params), "add count reset");
            require(cudaGraphAddKernelNode(&transfer_, graph_, &reset_, 1,
                                          &transfer_params), "add g2p2g");
            // Five-argument form is supported by the older CUDA toolkits too.
            require(cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0),
                    "cudaGraphInstantiate");
            ++builds_;
            setup_ms_ += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
        } else {
            // The caller resets both graphs for every allocation epoch change.
            // Between resets, GridBuffer metadata is invariant; its storage
            // identity and the clear launch dimensions form the remaining key.
            // Do not compare opaque structs with memcmp (padding is unspecified).
            if (!cache_updates_ || output_grid_storage != cached_grid_storage_ ||
                clear_params.func != cached_clear_kernel_ ||
                grid_blocks != cached_grid_blocks_ ||
                cells_per_block != cached_cells_per_block_) {
                require(cudaGraphExecKernelNodeSetParams(exec_, clear_, &clear_params),
                        "update clear_grid");
                ++clear_updates_;
            } else {
                ++clear_skips_;
            }
            if (!cache_updates_ || counts != cached_counts_ ||
                count_elements != cached_count_elements_) {
                require(cudaGraphExecMemsetNodeSetParams(exec_, reset_, &reset_params),
                        "update count reset");
                ++reset_updates_;
            } else {
                ++reset_skips_;
            }
            // Particle/partition structs and dt/next_dt remain dynamic. Always
            // refresh their values, even when grid dimensions did not change.
            require(cudaGraphExecKernelNodeSetParams(exec_, transfer_, &transfer_params),
                    "update g2p2g");
            ++transfer_updates_;
        }
        cached_grid_storage_ = output_grid_storage;
        cached_clear_kernel_ = clear_params.func;
        cached_grid_blocks_ = grid_blocks;
        cached_cells_per_block_ = cells_per_block;
        cached_counts_ = counts;
        cached_count_elements_ = count_elements;
        require(cudaGraphLaunch(exec_, stream), "cudaGraphLaunch");
        ++launches_;
    }

    unsigned long long launches() const { return launches_; }
    unsigned long long builds() const { return builds_; }
    double setup_ms() const { return setup_ms_; }
    bool instantiated() const { return exec_ != nullptr; }
    bool caching() const { return cache_updates_; }
    unsigned long long clear_updates() const { return clear_updates_; }
    unsigned long long reset_updates() const { return reset_updates_; }
    unsigned long long transfer_updates() const { return transfer_updates_; }
    unsigned long long clear_skips() const { return clear_skips_; }
    unsigned long long reset_skips() const { return reset_skips_; }
};

} // namespace mn
#endif
