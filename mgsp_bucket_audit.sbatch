#!/usr/bin/env bash
#SBATCH --job-name=claymore-bucket-audit
#SBATCH --partition=A5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/mgsp-bucket-audit-%j.out
#SBATCH --error=logs/mgsp-bucket-audit-%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
repo=$PWD
bind_root=${CLAYMORE_BIND_ROOT:-$repo}
out="$repo/profiles/mgsp_bucket_audit_${SLURM_JOB_ID}"
build="$repo/build-mgsp-bucket-audit"
image=${MGSP_BUILD_IMAGE:?Export MGSP_BUILD_IMAGE with your NVHPC build image path}
[[ -r $image ]] || { echo "Missing image $image"; exit 1; }
mkdir -p "$out"
exec 9>"$repo/.mgsp-bucket-audit-build.lock"
flock 9
srun apptainer exec --nv --bind "$bind_root:$bind_root" --pwd "$repo" "$image"     bash -s -- "$repo" "$build" <<'BUILD'
set -euo pipefail
cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release     -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_CUDA_ARCHITECTURES=86     -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$2" --target mgsp --parallel 4
BUILD
cp "$build/Projects/MGSP/mgsp" "$out/mgsp"
flock -u 9

srun apptainer exec --nv --bind "$bind_root:$bind_root" --pwd "$out" "$image"     env CUDA_LAUNCH_BLOCKING=0 MGSP_USE_CUDA_GRAPHS=0 MGSP_SCAN_MODE=1     MGSP_PARTITION_MODE=1 MGSP_BENCH_INTERFACE=1     MGSP_BENCH_FRAMES="${MGSP_BENCH_FRAMES:-2}" MGSP_BENCH_FPS="${MGSP_BENCH_FPS:-1200}"     MGSP_BENCH_DT="${MGSP_BENCH_DT:-5e-6}" MGSP_BUCKET_AUDIT_EVERY="${MGSP_BUCKET_AUDIT_EVERY:-1}"     "$out/mgsp" > "$out/simulation.log" 2>&1

python3 mgsp_bucket_summary.py "$out/simulation.log" "$out/occupancy.csv" | tee "$out/summary.txt"
printf 'Results: %s\n' "$out"
