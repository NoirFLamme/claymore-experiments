#!/usr/bin/env bash
#SBATCH --job-name=claymore-pool-timing
#SBATCH --partition=A5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/mgsp-pool-timing-%j.out
#SBATCH --error=logs/mgsp-pool-timing-%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
repo=$PWD
bind_root=${CLAYMORE_BIND_ROOT:-$repo}
out="$repo/profiles/mgsp_pool_timing_${SLURM_JOB_ID}"
build="$repo/build-mgsp-bucket-pool"
image=${MGSP_BUILD_IMAGE:?Export MGSP_BUILD_IMAGE with your NVHPC build image path}
[[ -r $image ]] || { echo "Missing image $image"; exit 1; }
pairs=${1:-10}
[[ $pairs =~ ^(2|4|6|8|10|12|14|16|18|20)$ ]] || {
    echo 'Choose an even pair count between 2 and 20.' >&2
    exit 2
}
mkdir -p "$out"
printf '%s\n' "pairs=$pairs" "node=$(hostname)" "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" > "$out/environment.txt"
exec 9>"$repo/.mgsp-bucket-pool-build.lock"
flock 9
if ! (cd "$repo/Projects/MGSP" && sha256sum -c "$repo/claymore_mgsp_pool_timing/source.sha256"); then
    echo 'Expected the validated MGSP shared-pool sources. Stopping before timing.' >&2
    exit 1
fi
srun apptainer exec --nv --bind "$bind_root:$bind_root" --pwd "$repo" "$image"     bash -s -- "$repo" "$build" <<'BUILD'
set -euo pipefail
cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release     -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_CUDA_ARCHITECTURES=86     -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$2" --target mgsp --parallel 4
BUILD
cp "$build/Projects/MGSP/mgsp" "$out/mgsp"
flock -u 9

export APPTAINERENV_CUDA_LAUNCH_BLOCKING=0
srun apptainer exec --nv --bind "$bind_root:$bind_root" "$image" nvidia-smi     >> "$out/environment.txt" 2>&1
sha256sum "$out/mgsp" >> "$out/environment.txt"
printf 'pair,order,mode,log\n' > "$out/schedule.csv"

run_case() {
    local label=$1 mode=$2 pooled=0
    local dir="$out/$label"
    if [[ $mode == pooled ]]; then pooled=1; fi
    mkdir -p "$dir"
    printf 'Running %s (%s)\n' "$label" "$mode"
    srun apptainer exec --nv --bind "$bind_root:$bind_root" --pwd "$dir" "$image"       env CUDA_LAUNCH_BLOCKING=0 MGSP_USE_CUDA_GRAPHS=0 MGSP_SCAN_MODE=1       MGSP_PARTITION_MODE=1 MGSP_BENCH_INTERFACE=1 MGSP_BENCH_FRAMES=2 MGSP_BENCH_FPS=1200       MGSP_BENCH_DT=5e-6 MGSP_BUCKET_AUDIT_EVERY=0 MGSP_DENSE_BUCKET_SCENE=0       MGSP_INITIAL_PARTITION_BLOCKS=12000 MGSP_POOLED_INDICES="$pooled"       MGSP_BUCKET_HOTSPOT=0 "$out/mgsp" > "$dir/simulation.log" 2>&1
    # Keep one full set of measured particle output files for each mode.
    if [[ $label != pair_1_* ]]; then
        find "$dir" -maxdepth 1 -type f -name '*.bgeo' -delete
    fi
}
run_case warmup_fixed fixed
run_case warmup_pooled pooled
for ((i=1; i<=pairs; i++)); do
    if (( i % 2 )); then order=(fixed pooled); else order=(pooled fixed); fi
    for ((j=0; j<2; j++)); do
        mode=${order[j]}
        label="pair_${i}_${mode}"
        run_case "$label" "$mode"
        printf '%s,%s,%s,%s/simulation.log\n' "$i" "$((j+1))" "$mode" "$label" >> "$out/schedule.csv"
    done
done
python3 "$repo/claymore_mgsp_pool_timing/summarize.py" "$out" "$pairs" | tee "$out/summary.txt"
printf 'Results: %s\n' "$out"
