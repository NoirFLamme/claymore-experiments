Requires the already installed and validated Claymore MGSP shared-pool patch.
Unpack this archive in the Slurm Claymore repository root and run:

    mkdir -p logs
    sbatch claymore_mgsp_pool_timing/benchmark.sbatch

By default each mode runs once for warmup (excluded), then ten measured pairs
run sequentially on one two-GPU allocation. The order alternates by pair.
Pass an even number from 2 to 20 after the script path to change the pair count.

Both modes use the regular interface scene, the same 12,000-block reservation,
CUDA streams, CUB scans, exact partition updates and a shared executable.
The diagnostic occupancy audit is off. Timing uses MGSP_BENCH_LOOP_MS, the
synchronized wall time around main_loop(). It includes simulation setup and
in-loop frame output work. This measures the full loop rather than individual
append or scatter kernel time. Each run writes a separate log.

See profiles/mgsp_pool_timing_<jobid>/timing_pairs.csv and summary.txt.
Positive pooled_change_percent means the shared pool was slower. This comparison
does not time the hotspot: its occupancy exceeds the fixed layout's limit.
