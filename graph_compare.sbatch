#!/bin/bash
#SBATCH --job-name=claymore-graph
#SBATCH --partition=A5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/graph-%j.out
#SBATCH --error=logs/graph-%j.err

source ~/.bashrc
set -euo pipefail
PROJECT="$SLURM_SUBMIT_DIR"
THREADS="${1:-256}"
RUNS="${2:-1}"
CACHE_UPDATES="${4:-1}"
case "$CACHE_UPDATES" in 0|1) ;; *) echo "CACHE_UPDATES must be 0 or 1"; exit 1 ;; esac
SCENE="${3:-$PROJECT/Projects/GMPM/scenes/scene_3050.json}"
case "$THREADS" in 64|128|256) ;; *) echo 'Use 64, 128 or 256 threads'; exit 1 ;; esac
[[ "$RUNS" =~ ^[1-9][0-9]*$ ]] || { echo 'RUNS must be positive'; exit 1; }
SCENE=$(realpath "$SCENE")
test -f "$SCENE"
RESULTS="$PROJECT/profiles/graph_t${THREADS}_${SLURM_JOB_ID}"
EXE="$PROJECT/build-cluster/Projects/GMPM/gmpm"
mkdir -p "$RESULTS"
echo "$CACHE_UPDATES" > "$RESULTS/cache_updates.txt"
echo "Graph node update caching: $CACHE_UPDATES"
hostname > "$RESULTS/hostname.txt"
nvidia-smi > "$RESULTS/nvidia-smi.txt"
nvcc --version > "$RESULTS/nvcc-version.txt"
cp "$SCENE" "$RESULTS/scene.json"
cp "$PROJECT/graph_compare.sbatch" "$RESULTS/job.sbatch"

# This reuses build-cluster. Do not run other builds against it concurrently.
cmake -S "$PROJECT" -B "$PROJECT/build-cluster" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DGMPM_G2P2G_THREADS="$THREADS" \
    -DGMPM_ENABLE_CUDA_GRAPHS=ON
cmake --build "$PROJECT/build-cluster" --target gmpm \
    --parallel "${SLURM_CPUS_PER_TASK:-4}"
cp "$EXE" "$RESULTS/gmpm"
EXE="$RESULTS/gmpm"
sha256sum "$EXE" > "$RESULTS/executable.sha256"
cp "$PROJECT/build-cluster/Projects/GMPM/CMakeFiles/gmpm.dir/flags.make" \
   "$RESULTS/compiler-flags.txt"
printf 'sequence,run,mode\n' > "$RESULTS/order.csv"
sequence=0
for ((run=1; run<=RUNS; run++)); do
    if ((run % 2)); then modes=(stream graph); else modes=(graph stream); fi
    for mode in "${modes[@]}"; do
        ((sequence+=1))
        if [[ "$mode" == graph ]]; then enabled=1; else enabled=0; fi
        dir="$RESULTS/${mode}_run_${run}"
        mkdir -p "$dir"
        cd "$dir"
        echo "Starting $mode run $run"
        printf '%s,%s,%s\n' "$sequence" "$run" "$mode" >> "$RESULTS/order.csv"
        srun --ntasks=1 env GMPM_USE_CUDA_GRAPHS="$enabled" \
            GMPM_GRAPH_CACHE_UPDATES="$CACHE_UPDATES" \
            bash -o pipefail -c 'printf "\n" | "$1" -f "$2"' \
            _ "$EXE" "$SCENE" > simulation.log 2>&1
        echo "Finished $mode run $run"
    done
done

python3 "$PROJECT/graph_summary.py" "$RESULTS"
echo "Results: $RESULTS"
