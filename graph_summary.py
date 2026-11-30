#!/usr/bin/env python3
"""Validate the graph experiment logs and summarize run-level measurements."""
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys

root = Path(sys.argv[1]).resolve()
scene = json.loads((root / 'scene.json').read_text())
if len(scene['models']) != 1:
    raise SystemExit('This graph experiment requires one model.')
frames = int(scene['simulation']['frames'])
if frames < 1:
    raise SystemExit('Expected a positive frame count.')
rows = []
for entry in csv.DictReader((root / 'order.csv').open()):
    mode, run = entry['mode'], int(entry['run'])
    log = root / f'{mode}_run_{run}' / 'simulation.log'
    text = log.read_text()
    if f'GMPM_SUBMISSION {mode} ' not in text:
        raise SystemExit(f'{log}: expected submission path was not selected')
    initial = re.findall(r'init 0-th model with (\d+) particles', text)
    counts = [int(x) for x in re.findall(r'total number of particles\s+(\d+)', text)]
    if len(initial) != 1 or counts != [int(initial[0])] * frames:
        raise SystemExit(f'{log}: initial={initial}, output counts={counts}, expected {frames} frames')
    if 'Finished \'Cuda\' termination' not in text:
        raise SystemExit(f'{log}: missing normal termination')
    failures = r'Maximum velocity is infinity|GMPM graph error|Kernel launch failure|CUDA error|No space left in cell|out of range'
    if re.search(failures, text, re.I):
        raise SystemExit(f'{log}: runtime failure diagnostic found')
    number = r'([\d.eE+-]+)'
    stage = [float(x) for x in re.findall(r'\bg2p2g:\s*' + number + r'\s*ms', text)][20:]
    loop = re.findall(r'BENCH_LOOP_MS\s+' + number, text)
    frame = re.findall(r'BENCH_FRAMES_MS\s+' + number, text)
    if not stage or len(loop) != 1 or len(frame) != 1:
        raise SystemExit(f'{log}: missing stage or elapsed timers')
    values = stage + [float(loop[0]), float(frame[0])]
    if not all(math.isfinite(x) and x >= 0 for x in values):
        raise SystemExit(f'{log}: nonfinite/negative timing')
    graphs = builds = launches = 0
    setup = 0.0
    cache = clear_updates = reset_updates = transfer_updates = clear_skips = reset_skips = 0
    if mode == 'graph':
        stats = re.findall(r'GMPM_GRAPH_STATS graphs=(\d+) builds=(\d+) launches=(\d+) setup_ms=' + number, text)
        if len(stats) != 1:
            raise SystemExit(f'{log}: missing graph statistics')
        graphs, builds, launches = map(int, stats[0][:3])
        setup = float(stats[0][3])
        if not (1 <= graphs <= 2 and builds >= graphs and launches > 0):
            raise SystemExit(f'{log}: graph path did not execute')
        update_stats = re.findall(
            r'GMPM_GRAPH_UPDATES caching=(\d+) clear=(\d+) reset=(\d+) transfer=(\d+) skip_clear=(\d+) skip_reset=(\d+)', text)
        if len(update_stats) != 1:
            raise SystemExit(f'{log}: missing graph update counters')
        cache, clear_updates, reset_updates, transfer_updates, clear_skips, reset_skips = map(int, update_stats[0])
        expected_cache = int((root / 'cache_updates.txt').read_text())
        if cache != expected_cache:
            raise SystemExit(f'{log}: unexpected graph update caching setting')
        expected_updates = launches - builds
        if not (transfer_updates == expected_updates and
                clear_updates + clear_skips == expected_updates and
                reset_updates + reset_skips == expected_updates):
            raise SystemExit(f'{log}: inconsistent graph update counters')
    rows.append(dict(sequence=int(entry['sequence']), run=run, mode=mode,
                     particles=int(initial[0]), frames=frames,
                     calls_after_warmup=len(stage), stage_mean_ms=statistics.mean(stage),
                     stage_median_ms=statistics.median(stage), frames_ms=float(frame[0]),
                     loop_ms=float(loop[0]), graphs=graphs, graph_builds=builds,
                     graph_launches=launches, graph_setup_ms=setup,
                     update_caching=cache, clear_updates=clear_updates,
                     reset_updates=reset_updates, transfer_updates=transfer_updates,
                     clear_skips=clear_skips, reset_skips=reset_skips))

with (root / 'summary.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

averages = {}
for mode in ('stream', 'graph'):
    group = [row for row in rows if row['mode'] == mode]
    print(f'\n{mode}: {len(group)} runs; particle counts preserved at every frame')
    averages[mode] = {}
    for key in ('stage_mean_ms', 'frames_ms', 'loop_ms'):
        values = [row[key] for row in group]
        averages[mode][key] = statistics.mean(values)
        sd = statistics.stdev(values) if len(values) > 1 else 0
        print(f'  {key}: mean={statistics.mean(values):.6f} ms; SD={sd:.6f} ms')
for key in ('stage_mean_ms', 'frames_ms', 'loop_ms'):
    baseline = averages['stream'][key]
    if baseline > 0:
        print(f'{key} graph time reduction: {100 * (1 - averages["graph"][key] / baseline):.3f}%')
print('\nGraph construction, updates and replay are included in frame/loop timings.')
print('graph_setup_ms measures construction/instantiation only, not first replay cost.')
print('A one-run pair is a smoke test, not a speedup claim.')
print(f'Summary: {root / "summary.csv"}')
