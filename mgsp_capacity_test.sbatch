#!/usr/bin/env bash
#SBATCH --job-name=claymore-capacity-test
#SBATCH --partition=A5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/mgsp-capacity-test-%j.out
#SBATCH --error=logs/mgsp-capacity-test-%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
repo=$PWD
bind_root=${CLAYMORE_BIND_ROOT:-$repo}
out="$repo/profiles/mgsp_capacity_test_${SLURM_JOB_ID}"
build="$repo/build-mgsp-capacity-test"
image=${MGSP_BUILD_IMAGE:?Export MGSP_BUILD_IMAGE with your NVHPC build image path}
[[ -r $image ]] || { echo "Missing image $image"; exit 1; }
mkdir -p "$out"
exec 9>"$repo/.mgsp-capacity-test-build.lock"
flock 9
srun apptainer exec --nv --bind "$bind_root:$bind_root" --pwd "$repo" "$image"     bash -s -- "$repo" "$build" <<'BUILD'
set -euo pipefail
cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release     -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_CUDA_ARCHITECTURES=86     -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$2" --target mgsp --parallel 4
BUILD
cp "$build/Projects/MGSP/mgsp" "$out/mgsp"
flock -u 9

mode=${1:-compare}
case "$mode" in
  compare) cases=(12000 1024 640); dense=0 ;;
  dense) cases=(12000); dense=1 ;;
  *) echo 'Use compare or dense'; exit 2 ;;
esac
export APPTAINERENV_CUDA_LAUNCH_BLOCKING=0
for capacity in "${cases[@]}"; do
    dir="$out/blocks_$capacity"
    mkdir -p "$dir"
    srun apptainer exec --nv --bind "$bind_root:$bind_root" --pwd "$dir" "$image" \
      env CUDA_LAUNCH_BLOCKING=0 MGSP_USE_CUDA_GRAPHS=0 MGSP_SCAN_MODE=1 \
      MGSP_PARTITION_MODE=1 MGSP_BENCH_INTERFACE=1 MGSP_BENCH_FRAMES=2 MGSP_BENCH_FPS=1200 \
      MGSP_BENCH_DT=5e-6 MGSP_BUCKET_AUDIT_EVERY=1 MGSP_DENSE_BUCKET_SCENE="$dense" \
      MGSP_INITIAL_PARTITION_BLOCKS="$capacity" "$out/mgsp" > "$dir/simulation.log" 2>&1
    python3 mgsp_bucket_summary.py "$dir/simulation.log" "$dir/occupancy.csv" | tee "$dir/summary.txt"
done
python3 mgsp_capacity_summary.py "$out" "$mode" | tee "$out/summary.txt"
printf 'Results: %s\n' "$out"
