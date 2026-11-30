# Reproducing the Claymore experiments

Run all batch scripts from the root of the relevant checkout. Supply the Slurm
partition and account required by your site. The tested build is NVHPC 23.7
(CUDA 12.2), Release, SM 8.6. CMake may need network access or a populated
dependency cache on the first build. Obtain the pinned upstream Data submodule
on a network-connected machine before transferring a checkout if necessary.

```bash
export MGSP_BUILD_IMAGE=/absolute/path/to/nvhpc_23.7.sif
# Profiling only: set these if nsys is not in the build image or in PATH.
# export MGSP_PROFILE_IMAGE=/absolute/path/to/nvhpc-with-nsys.sif
# export MGSP_NSYS_BIN=/path/inside/container/to/nsys
# If your site requires a broader Apptainer mount, give the absolute parent:
# export CLAYMORE_BIND_ROOT=/absolute/path/containing/all/worktrees
mkdir -p logs
```

The script defaults request partition `A5000`. Override that with
`sbatch -p YOUR_GPU_PARTITION ...`. Do not manually override the GPU visibility
assigned by Slurm. Timed results appear under `profiles/`; preserve run logs
locally if you need to reparse them.

| Experiment | Source checkpoint | Submission command after entering that checkout |
|---|---|---|
| Scan workspace correctness and timing | `repro-scan` | `sbatch mgsp_scan_compare.sbatch smoke`, then `sbatch mgsp_scan_compare.sbatch compare` |
| Scan profiling pair | `repro-scan` | `sbatch mgsp_scan_compare.sbatch nsys` |
| Two-GPU graph comparison | `repro-scan` | `sbatch mgsp_graph_compare.sbatch compare` |
| Exact vs. bounded partition updates | `repro-partition` | `sbatch mgsp_partition_compare.sbatch compare` |
| Fixed-bucket occupancy audit | `repro-bucket-audit` | `sbatch mgsp_bucket_audit.sbatch` |
| Fixed-bucket capacity sweep | `repro-capacity` | `sbatch mgsp_capacity_test.sbatch compare` |
| Shared pool occupancy and hotspot | `repro-shared-pool` | `sbatch mgsp_bucket_pool.sbatch` |
| Pooled strided vs. fused packed | `main` | `sbatch claymore_mgsp_packed_sim/benchmark.sbatch` |
| One-GPU bucket microbenchmarks | `main` | `sbatch claymore_mgsp_warp_pool/benchmark.sbatch` or `sbatch claymore_mgsp_fused_pack/benchmark.sbatch` |

Use independent clones or worktrees so that one experiment cannot invalidate
another experiment's source or build directory. For example, from the main
checkout:

```bash
git worktree add --detach ../claymore-scan repro-scan
cd ../claymore-scan
git submodule update --init --recursive
mkdir -p logs
sbatch -p YOUR_GPU_PARTITION mgsp_scan_compare.sbatch smoke
```

The one-GPU GMPM runners `baseline.sbatch` and `graph_compare.sbatch` on the
`repro-scan` checkpoint use the site's module environment and the corresponding
scene JSONs under `Projects/GMPM/scenes/`. Read their arguments and adjust for
your site before submitting. The occupancy audit and capacity sweep use
checkpoint-specific parsers and should not be run against the packed checkout.

In MGSP the tested packed prototype enables `MGSP_POOLED_INDICES=1` and
`MGSP_PACKED_BUCKETS=1`. The two layout modes set
`MGSP_WARP_POOL_APPEND=1` in the benchmark. The built-in hotspot and regular
cases are generated procedurally. Preserve diagnostic and timed runs separately
when making new comparisons.

## Paper

`paper/main.tex` builds using pdfLaTeX. It uses checked-in vector figures and
generated LaTeX table fragments. To regenerate from the shipped summaries:

```bash
cd paper
python3 -m pip install -r requirements.txt
python3 scripts/plot_background.py
python3 scripts/plot_results.py
python3 scripts/plot_buckets.py
python3 scripts/make_bucket_tables.py
latexmk -pdf main.tex
```

The derived `paper/data/partition_stage.csv` contains stage means parsed from
the original profiled pair after omitting the first 20 steps. The original
large SQLite exports and profiler traces are not committed. To recompute
trace aggregates with a new profiled pair, export the two timelines to SQLite
with Nsight Systems and pass them to `paper/scripts/analyze_scan_trace.py`.
