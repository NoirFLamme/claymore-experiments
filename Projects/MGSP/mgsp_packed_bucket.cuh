#ifndef MGSP_PACKED_BUCKET_CUH
#define MGSP_PACKED_BUCKET_CUH
#include "mgsp_pool_append.cuh"

namespace mn {
struct MgspSlottedRecord { int block, entry, slot; };
static_assert(sizeof(MgspSlottedRecord) == 12);

__global__ void mgsp_scatter_slotted(int n, int blocks, const int* written,
                                     const MgspSlottedRecord* pool, const int* sizes,
                                     const int* offsets, int* output) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    if (*written != n || offsets[blocks] != n) {
        if (i == 0) printf("MGSP_PACKED_TOTAL_MISMATCH expected=%d records=%d scan=%d\n",
                           n, *written, offsets[blocks]);
        asm volatile("trap;");
        return;
    }
    const auto r = pool[i];
    if (r.block < 0 || r.block >= blocks || r.slot < 0 || r.slot >= sizes[r.block]) {
        asm volatile("trap;");
        return;
    }
    const int out = offsets[r.block] + r.slot;
    if (out < 0 || out >= n) {
        asm volatile("trap;");
        return;
    }
    output[out] = r.entry;
}
} // namespace mn
#endif
