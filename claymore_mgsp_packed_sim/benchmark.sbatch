#!/usr/bin/env bash
#SBATCH --job-name=claymore-packed-sim
#SBATCH --partition=A5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/mgsp-packed-sim-%j.out
#SBATCH --error=logs/mgsp-packed-sim-%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
repo=$PWD
bind_root=${CLAYMORE_BIND_ROOT:-$repo}
out="$repo/profiles/mgsp_packed_sim_${SLURM_JOB_ID}"
build="$repo/build-mgsp-packed-sim"
image=${MGSP_BUILD_IMAGE:?Export MGSP_BUILD_IMAGE with your NVHPC build image path}
[[ -r $image ]] || { echo "Missing image $image"; exit 1; }
mkdir -p "$out"
exec 9>"$repo/.mgsp-packed-sim-build.lock"
flock 9
srun apptainer exec --nv --bind "$bind_root:$bind_root" --pwd "$repo" "$image"     bash -s -- "$repo" "$build" <<'BUILD'
set -euo pipefail
cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release     -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_CUDA_ARCHITECTURES=86     -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$2" --target mgsp --parallel 4
BUILD
cp "$build/Projects/MGSP/mgsp" "$out/mgsp"
flock -u 9

export APPTAINERENV_CUDA_LAUNCH_BLOCKING=0
{
    hostname
    sha256sum "$out/mgsp"
    srun apptainer exec --nv --bind "$bind_root:$bind_root" "$image" nvidia-smi
} > "$out/environment.txt" 2>&1
printf 'scene,kind,pair,order,mode,log\n' > "$out/schedule.csv"

run_case() {
    local scene=$1 kind=$2 pair=$3 order=$4 mode=$5
    local packed=0 hotspot=0 audit=0
    if [[ $mode == fused ]]; then packed=1; fi
    if [[ $scene == hotspot ]]; then hotspot=1; fi
    if [[ $kind == audit ]]; then audit=1; fi
    local label="${scene}_${kind}_${pair}_${mode}"
    local dir="$out/$label"
    mkdir -p "$dir"
    printf 'Running %s\n' "$label"
    srun apptainer exec --nv --bind "$bind_root:$bind_root" --pwd "$dir" "$image" \
      env CUDA_LAUNCH_BLOCKING=0 MGSP_USE_CUDA_GRAPHS=0 MGSP_SCAN_MODE=1 \
      MGSP_PARTITION_MODE=1 MGSP_BENCH_INTERFACE=1 MGSP_BENCH_FRAMES=2 MGSP_BENCH_FPS=1200 \
      MGSP_BENCH_DT=5e-6 MGSP_BUCKET_AUDIT_EVERY="$audit" MGSP_DENSE_BUCKET_SCENE=0 \
      MGSP_INITIAL_PARTITION_BLOCKS=12000 MGSP_POOLED_INDICES=1 MGSP_WARP_POOL_APPEND=1 \
      MGSP_PACKED_BUCKETS="$packed" MGSP_BUCKET_HOTSPOT="$hotspot" "$out/mgsp" > "$dir/simulation.log" 2>&1
    if [[ $kind != audit ]]; then
        find "$dir" -maxdepth 1 -type f -name '*.bgeo' -delete
    fi
    printf '%s,%s,%s,%s,%s,%s/simulation.log\n' "$scene" "$kind" "$pair" "$order" "$mode" "$label" >> "$out/schedule.csv"
}
for scene in regular hotspot; do
    run_case "$scene" audit 0 1 strided
    run_case "$scene" audit 0 2 fused
    run_case "$scene" warmup 0 1 strided
    run_case "$scene" warmup 0 2 fused
    for ((i=1; i<=6; i++)); do
        if (( i % 2 )); then modes=(strided fused); else modes=(fused strided); fi
        run_case "$scene" timing "$i" 1 "${modes[0]}"
        run_case "$scene" timing "$i" 2 "${modes[1]}"
    done
done
python3 "$repo/claymore_mgsp_packed_sim/summarize.py" "$out" | tee "$out/summary.txt"
printf 'Results: %s\n' "$out"
