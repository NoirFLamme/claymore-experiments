# Benchmark results

These are selected small summaries and CSVs from the original cluster runs.
They are not fresh runs of the packaged repository.

- `mgsp/scan-comparison/`: paired Thrust and reusable CUB runs used for the 11.51% result.
- `mgsp/scan-profiled/`: a separate profiled pair, excluded from the unprofiled timing summary.
- `mgsp/shared-pool/` and `mgsp/packed-layout/`: occupancy, memory, and paired timing data for bucket layouts.
- `mgsp/bounded-partition/`: corrected CSV reading end-to-end time from `MGSP_BENCH_LOOP_MS`. The earlier text summary was omitted because it reported a stage sample as loop time.
- `mgsp/bucket-audit/` and `mgsp/capacity-sweep/`: diagnostics only.
- `gmpm/`, `mgsp/graph-comparison/` and `microbenchmark/`: supporting runs with different workloads or comparison baselines.

Memory claimed as bucket storage and memory sampled at the device are distinct.
The device measurements can include allocations outside this experimental code.
