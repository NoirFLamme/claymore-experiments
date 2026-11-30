#!/bin/bash
#SBATCH --job-name=claymore-baseline
#SBATCH --partition=A5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/baseline-%j.out
#SBATCH --error=logs/baseline-%j.err

source ~/.bashrc
set -euo pipefail

PROJECT="$SLURM_SUBMIT_DIR"
THREADS="${1:-128}"

case "$THREADS" in
    64|128|256) ;;
    *) echo "Thread count must be 64, 128, or 256"; exit 1 ;;
esac

cmake -S "$PROJECT" -B "$PROJECT/build-cluster" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DGMPM_G2P2G_THREADS="$THREADS"

cmake --build "$PROJECT/build-cluster" \
    --target gmpm \
    --parallel "${SLURM_CPUS_PER_TASK:-4}"
EXE="$PROJECT/build-cluster/Projects/GMPM/gmpm"
SCENE="$PROJECT/Projects/GMPM/scenes/scene_3050.json"
RESULTS="$PROJECT/profiles/baseline_t${THREADS}_${SLURM_JOB_ID}"

test -x "$EXE"
test -f "$SCENE"
mkdir -p "$RESULTS"
echo "G2P2G threads: $THREADS"
echo "$THREADS" > "$RESULTS/threads.txt"

cp "$PROJECT/build-cluster/Projects/GMPM/CMakeFiles/gmpm.dir/flags.make" \
   "$RESULTS/compiler-flags.txt"

hostname > "$RESULTS/hostname.txt"
nvidia-smi > "$RESULTS/nvidia-smi.txt"
cp "$SCENE" "$RESULTS/scene.json"
sha256sum "$EXE" > "$RESULTS/executable.sha256"

for run in 1 2 3 4 5; do
    RUN_DIR="$RESULTS/run_$run"
    mkdir -p "$RUN_DIR"
    cd "$RUN_DIR"

    echo "Starting run $run"

    srun --ntasks=1 bash -o pipefail -c \
        'printf "\n" | "$1" -f "$2"' \
        _ "$EXE" "$SCENE" > simulation.log 2>&1

    echo "Finished run $run"
done

python3 - "$RESULTS" <<'PY'
import csv
import pathlib
import re
import statistics
import sys

root = pathlib.Path(sys.argv[1])
rows = []

for run in range(1, 6):
    text = (root / f"run_{run}" / "simulation.log").read_text()
    counts = [
        int(x) for x in
        re.findall(r"total number of particles\s+(\d+)", text)
    ]
    times = [
        float(x) for x in
        re.findall(r"\bg2p2g:\s*([\d.]+)\s*ms", text)
    ][20:]

    if counts != [608461, 608461]:
        raise SystemExit(
            f"Run {run}: unexpected output counts {counts}"
        )
    if not times:
        raise SystemExit(f"Run {run}: no usable timings")
    loop_values = re.findall(r"BENCH_LOOP_MS\s+([\d.eE+-]+)", text)
    frame_values = re.findall(r"BENCH_FRAMES_MS\s+([\d.eE+-]+)", text)

    if len(loop_values) != 1 or len(frame_values) != 1:
        raise SystemExit(f"Run {run}: missing or duplicate timer output")
    rows.append({
        "run": run,
        "calls_after_warmup": len(times),
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
	"loop_ms": float(loop_values[0]),
        "frames_ms": float(frame_values[0]),
    })

with (root / "summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

means = [row["mean_ms"] for row in rows]
for row in rows:
    print(
        f"Run {row['run']}: "
        f"mean={row['mean_ms']:.6f} ms, "
        f"median={row['median_ms']:.6f} ms"
    )

print(f"Mean across runs: {statistics.mean(means):.6f} ms")
print(f"Stddev of run means: {statistics.stdev(means):.6f} ms")
print("All runs preserved 608461 particles at both output frames.")

for field in ("loop_ms", "frames_ms"):
    values = [row[field] for row in rows]
    print(
        f"{field}: mean={statistics.mean(values):.6f} ms, "
        f"stddev={statistics.stdev(values):.6f} ms"
    )
PY

echo "Results: $RESULTS"

