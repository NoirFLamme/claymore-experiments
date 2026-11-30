#!/usr/bin/env bash
#SBATCH --job-name=claymore-partition
#SBATCH --partition=A5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/mgsp-partition-%j.out
#SBATCH --error=logs/mgsp-partition-%j.err
set -euo pipefail
# smoke: exact scan verification + 1 pair; compare: 5 alternating pairs; nsys: 1 profiled pair.
mode=${1:-smoke}
case "$mode" in smoke|compare|nsys) ;; *) echo 'Use smoke, compare or nsys';exit 2;; esac
cd "${SLURM_SUBMIT_DIR:-$PWD}"
repo=$PWD
bind_root=${CLAYMORE_BIND_ROOT:-$repo}
out="$repo/profiles/mgsp_partition_${SLURM_JOB_ID}"
mkdir -p "$out"
build="$repo/build-mgsp-graphs"
image=${MGSP_BUILD_IMAGE:?Export MGSP_BUILD_IMAGE with your NVHPC build image path}
profile_image=${MGSP_PROFILE_IMAGE:-$image}
[[ -r $image ]] || { echo "Missing image $image";exit 1; }
[[ $mode != nsys || -r $profile_image ]] || { echo "Missing image $profile_image";exit 1; }
# Serialize jobs touching this build directory; the executable is then snapshotted.
exec 9>"$repo/.mgsp-graphs-build.lock"
flock 9
printf '%s\n' "$mode" > "$out/mode.txt"
printf '%s\n' "$image" > "$out/build-image.txt"
hostname > "$out/hostname.txt"
nvidia-smi > "$out/nvidia-smi.txt"
nvidia-smi topo -m > "$out/topology.txt" 2>&1 || true
printf 'Mode: %s\nResults: %s\nCUDA_VISIBLE_DEVICES=%s\n' "$mode" "$out" "${CUDA_VISIBLE_DEVICES:-unset}"
# Compile inside the same known-working CUDA 12.2 container as the preflight.
srun apptainer exec --nv --bind "$bind_root:$bind_root" --pwd "$repo" "$image" \
 bash -s -- "$repo" "$build" <<'BUILD'
set -euo pipefail
repo=$1;build=$2
command -v cmake
nvcc --version
cmake -S "$repo" -B "$build" -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_CUDA_ARCHITECTURES=86 \
 -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$build" --target mgsp --parallel 4
BUILD
cp "$build/Projects/MGSP/mgsp" "$out/mgsp"
cp "$build/Projects/MGSP/CMakeFiles/mgsp.dir/flags.make" "$out/compiler-flags.txt"
sha256sum "$out/mgsp" > "$out/executable.sha256"
cp "$repo/Projects/MGSP/"{mgsp.cu,mgsp_benchmark.cuh,mgmpm_kernels.cuh,mgsp_stage_graph.cuh,settings.h} "$out/"
flock -u 9
export APPTAINERENV_CUDA_LAUNCH_BLOCKING=0
if [[ $mode == smoke ]]; then
 dir="$out/verify_run_1";mkdir -p "$dir"
 echo "Checking exact scan outputs on both GPUs"
 srun apptainer exec --nv --bind "$bind_root:$bind_root" --pwd "$dir" "$image" \
  env CUDA_LAUNCH_BLOCKING=0 MGSP_SCAN_MODE=2 MGSP_PARTITION_MODE=2 MGSP_USE_CUDA_GRAPHS=0 MGSP_BENCH_INTERFACE=1 \
  MGSP_BENCH_FRAMES="${MGSP_BENCH_FRAMES:-2}" MGSP_BENCH_FPS="${MGSP_BENCH_FPS:-1200}" \
  MGSP_BENCH_DT="${MGSP_BENCH_DT:-5e-6}" "$out/mgsp" > "$dir/simulation.log" 2>&1
 python3 "$repo/mgsp_partition_summary.py" "$out" verify
fi
runs=1;[[ $mode != compare ]] || runs=5
printf 'sequence,run,mode\n' > "$out/order.csv"
sequence=0
for ((run=1;run<=runs;run++)); do
 modes=(exact bounded)
 if [[ $((run%2)) == 0 ]];then modes=(bounded exact);fi
 for execution in "${modes[@]}"; do
  enabled=1;[[ $execution != bounded ]] || enabled=2
  dir="$out/${execution}_run_${run}";mkdir -p "$dir"
  sequence=$((sequence+1));printf '%s,%s,%s\n' "$sequence" "$run" "$execution" >> "$out/order.csv"
  echo "Starting $execution run $run"
  args=()
  run_image=$image
  if [[ $mode == nsys ]];then
   run_image=$profile_image
   args=("${MGSP_NSYS_BIN:-nsys}" profile \
    --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --capture-range=none \
    --output="$dir/timeline")
  fi
  srun apptainer exec --nv --bind "$bind_root:$bind_root" --pwd "$dir" "$run_image" \
   env CUDA_LAUNCH_BLOCKING=0 MGSP_USE_CUDA_GRAPHS=0 MGSP_SCAN_MODE=1 MGSP_PARTITION_MODE="$enabled" MGSP_BENCH_INTERFACE=1 \
   MGSP_BENCH_FRAMES="${MGSP_BENCH_FRAMES:-2}" MGSP_BENCH_FPS="${MGSP_BENCH_FPS:-1200}" \
   MGSP_BENCH_DT="${MGSP_BENCH_DT:-5e-6}" \
   "${args[@]}" "$out/mgsp" > "$dir/simulation.log" 2>&1
  echo "Finished $execution run $run"
 done
done
python3 "$repo/mgsp_partition_summary.py" "$out" | tee "$out/summary.txt"
# Small return bundle: logs, metadata and, if requested, profiler reports; omit models/executable.
items=(mode.txt build-image.txt hostname.txt nvidia-smi.txt topology.txt compiler-flags.txt executable.sha256 order.csv summary.csv summary.txt mgsp.cu mgsp_benchmark.cuh mgmpm_kernels.cuh mgsp_stage_graph.cuh settings.h)
for dir in "$out"/*_run_*;do
 items+=("${dir#"$out/"}/simulation.log")
 [[ ! -f $dir/timeline.nsys-rep ]] || items+=("${dir#"$out/"}/timeline.nsys-rep")
done
tar -C "$out" -czf "$repo/profiles/mgsp_partition_${SLURM_JOB_ID}_results.tar.gz" "${items[@]}"
echo "Completed. Upload profiles/mgsp_partition_${SLURM_JOB_ID}_results.tar.gz"
