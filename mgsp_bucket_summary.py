#!/usr/bin/env python3
"""Summarize the diagnostic occupancy snapshots; never report timing."""
import csv
import math
import re
import sys
from pathlib import Path

log, output = map(Path, sys.argv[1:3])
text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(errors="replace"))
if "Finished 'Cuda' termination" not in text or re.search(
    r"MGSP_BUCKET_OVERFLOW|CUDA error|Kernel launch failure|MGSP_VALIDATION_FAILURE", text, re.I
):
    raise SystemExit(f"Run did not pass. See {log} for overflow or CUDA diagnostics.")
rows = []
for line in re.findall(r"MGSP_BUCKET_AUDIT device=[^\n]+", text):
    f = dict(re.findall(r"(\w+)=([^\s]+)", line))
    raw_hist = f.pop("histogram")
    hist = dict(tuple(map(int, p.split(":"))) for p in raw_hist.split(";")) if raw_hist != "-" else {}
    row = {k: (v if k == "phase" else int(v)) for k, v in f.items()}
    positive_cells = sum(n for k, n in hist.items() if k)
    if (sum(hist.values()) != row["candidates"] * row["cells_per_block"]
            or sum(k*n for k,n in hist.items()) != row["entries"]
            or max(hist, default=0) != row["peak_cell"]
            or row["peak_cell"] > row["cell_limit"]
            or not 0 < row["active"] <= row["candidates"]
            or row["entries"] != row["particles"]
            or row["peak_block"] > row["cells_per_block"] * row["cell_limit"]):
        raise ValueError(f"Inconsistent bucket occupancy: {row}")
    target = math.ceil(0.99 * positive_cells)
    accum = 0
    for k, n in sorted(hist.items()):
        if k == 0:
            continue
        accum += n
        if accum >= target:
            row["p99_occupied_cell"] = k
            break
    row["nonempty_cells"] = positive_cells
    row["candidate_cell_fill_percent"] = 100 * row["entries"] / (
        row["candidates"] * row["cells_per_block"] * row["cell_limit"]
    )
    row["occupancy_histogram"] = ";".join(f"{k}:{v}" for k, v in sorted(hist.items()))
    rows.append(row)
if { (r["device"],r["phase"]) for r in rows } != {(d,p) for d in (0,1) for p in ("init","step")}:
    raise ValueError("Expected initialization and step snapshots on both GPUs.")
rows.sort(key=lambda r:(r["device"], r["phase"]!="init", r["step"]))
with output.open("w", newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for did in (0,1):
    a=[r for r in rows if r["device"]==did]
    print(f"GPU {did}: {len(a)} snapshots; peak cell occupancy "
          f"{max(r['peak_cell'] for r in a)}/{a[0]['cell_limit']}; "
          f"peak block occupancy {max(r['peak_block'] for r in a)}; "
          f"peak reserved bucket payload {max(r['bucket_payload_bytes'] for r in a)/2**20:.2f} MiB")
print("Diagnostic only: host copies and capacity guards perturb execution.")
