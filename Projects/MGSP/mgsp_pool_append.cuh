#ifndef MGSP_POOL_APPEND_CUH
#define MGSP_POOL_APPEND_CUH

#include <cooperative_groups.h>
#include <cstddef>
#include <cstdio>

namespace mn {

struct MgspBucketRecord { int block; int entry; };

// All members of a coalesced group call this with the same GPU-local counter.
// The group may be a subset of a warp when the caller is divergent.
__device__ __forceinline__ int mgsp_pool_slot(int* counter, bool aggregate) {
    if (!aggregate) return atomicAdd(counter, 1);
    const auto group = cooperative_groups::coalesced_threads();
    const int rank = static_cast<int>(group.thread_rank());
    int base = 0;
    if (rank == 0) base = atomicAdd(counter, static_cast<int>(group.size()));
    return group.shfl(base, 0) + rank;
}

__device__ __forceinline__ void mgsp_append_pool(MgspBucketRecord* pool, int* written, int capacity,
                                                 int block, int entry, bool aggregate) {
    const int i = mgsp_pool_slot(written, aggregate);
    if (i >= capacity) {
        printf("MGSP_POOL_OVERFLOW slot=%d limit=%d\n", i, capacity);
        asm volatile("trap;");
        return;
    }
    pool[i] = MgspBucketRecord{block, entry};
}

template<int BlockStride>
__global__ void mgsp_scatter_bucket_pool(int limit, const int* count,
                                         const MgspBucketRecord* records, int blocks,
                                         int* sizes, int* buckets) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= limit || i >= *count) return;
    const auto record = records[i];
    if (record.block < 0 || record.block >= blocks) {
        printf("MGSP_POOL_INVALID_DEST block=%d candidates=%d\n", record.block, blocks);
        asm volatile("trap;");
        return;
    }
    const int slot = atomicAdd(sizes + record.block, 1);
    if (slot >= BlockStride) {
        printf("MGSP_BLOCK_BUCKET_OVERFLOW block=%d slot=%d\n", record.block, slot);
        asm volatile("trap;");
        return;
    }
    buckets[static_cast<std::size_t>(record.block) * BlockStride + slot] = record.entry;
}

} // namespace mn
#endif
