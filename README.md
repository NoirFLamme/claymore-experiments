# Claymore scan and particle storage experiments

Research artifact for **Reducing Scan Overhead and Particle-Index Storage in Claymore: A Two-GPU Study** (Ramy Korim). This repository extends the [original Claymore implementation](https://github.com/penn-graphics-research/claymore) at commit `3b19462f15892bd12291189e997f5b052784cf61`. See [UPSTREAM.md](UPSTREAM.md) for original documentation, attribution, and citation. The original [license](LICENSE) is retained.

[Manuscript PDF](paper/manuscript.pdf) · [Raw run-level summaries](results/README.md) · [Reproduction instructions](REPRODUCE.md)

The study compares reusable CUB scan workspace, pooled particle-index staging, and fused packing for a CUDA material point method solver. The scan comparison reduced mean loop time by 11.51% on the tested two-GPU workload. Shared staging handled a hotspot of 168 particles per cell, above the legacy quota of 128. Fused packing saved about 750 MiB of sampled device memory per GPU relative to pooled fixed-stride output, with a 45–49% median paired loop-time penalty. These comparisons use different baselines and are not additive.

## Repository layout

| Path | Contents |
|---|---|
| `Projects/MGSP/` | Multi-GPU simulation and its scan and indexing implementations |
| `Projects/GMPM/` | Single-GPU baseline, launch tuning, and graph capture |
| `claymore_mgsp_packed_sim/` | Integrated fixed-stride versus fused-packing runner and parser |
| `claymore_mgsp_fused_pack/`, `claymore_mgsp_warp_pool/` | Standalone one-GPU microbenchmarks |
| `results/` | Curated CSVs and text summaries from the original runs |
| `paper/` | LaTeX manuscript, PDF, figures, table scripts, and figure data |

The current source on `main` is the final packed-layout implementation. Annotated `repro-*` tags preserve earlier source and runner combinations. Build products, frame dumps, profiler databases, and cluster logs are excluded. The upstream `Data` gitlink is pinned to its original commit; Git fetches the submodule separately.

## Quick start

On the machine with network access, after cloning this repository:

```bash
git submodule update --init --recursive
```

On Slurm, set the path to your NVHPC build image and submit from the checkout root:

```bash
export MGSP_BUILD_IMAGE=/absolute/path/to/nvhpc_23.7.sif
mkdir -p logs
sbatch -p YOUR_GPU_PARTITION claymore_mgsp_packed_sim/benchmark.sbatch
```

The principal runs used two RTX A5000 GPUs on one Slurm node, NVHPC 23.7 with CUDA 12.2, CMake, Apptainer with NVIDIA support, and Python 3. The scripts target SM 8.6. See [REPRODUCE.md](REPRODUCE.md) for checkpoints, profiling options, and how to rebuild the paper.
