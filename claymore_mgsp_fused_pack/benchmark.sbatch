#!/usr/bin/env bash
#SBATCH --job-name=mgsp-fused-pack
#SBATCH --partition=A5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/mgsp-fused-pack-%j.out
#SBATCH --error=logs/mgsp-fused-pack-%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
src="$PWD/claymore_mgsp_fused_pack"
out="$PWD/profiles/mgsp_fused_pack_$SLURM_JOB_ID"
image=${MGSP_BUILD_IMAGE:?Export MGSP_BUILD_IMAGE with your NVHPC build image path}
mkdir -p "$out"
srun apptainer exec --nv --bind "${CLAYMORE_BIND_ROOT:-$PWD}:${CLAYMORE_BIND_ROOT:-$PWD}" "$image" bash -s -- "$src" "$out" "${1:-200}" <<'RUN'
set -euo pipefail
src=$1
out=$2
iterations=$3
{
  hostname
  nvidia-smi
  nvcc --version
} > "$out/environment.txt"
nvcc -O3 -std=c++17 -lineinfo -arch=sm_86 "$src/pool_microbench.cu" -o "$out/pool_microbench"
CUDA_LAUNCH_BLOCKING=0 "$out/pool_microbench" "$iterations" > "$out/paired.csv"
RUN
python3 "$src/summarize.py" "$out/paired.csv" | tee "$out/summary.txt"
printf 'Results: %s\n' "$out"
