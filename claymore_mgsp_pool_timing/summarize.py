#!/usr/bin/env python3
"""Summarize synchronized MGSP loop timings from a balanced paired experiment."""
import csv
import math
import re
import statistics as stat
import sys
from pathlib import Path

root, pair_count = Path(sys.argv[1]), int(sys.argv[2])
with (root / 'schedule.csv').open() as f:
    schedule = list(csv.DictReader(f))

def require(condition, message):
    if not condition:
        raise SystemExit(message)

expected_order = [(i, j, mode) for i in range(1, pair_count + 1)
                  for j, mode in enumerate(('fixed', 'pooled') if i % 2
                                           else ('pooled', 'fixed'), 1)]
require([(int(r['pair']), int(r['order']), r['mode']) for r in schedule] == expected_order,
        'Incomplete or unbalanced run schedule')

timings, moments = {}, {}
for row in schedule:
    log = root / row['log']
    s = re.sub(r'\x1b\[[0-9;]*m', '', log.read_text(errors='replace'))
    def one(pattern):
        matches = re.findall(pattern, s, flags=re.M)
        require(len(matches) == 1, f'{log}: missing or repeated {pattern}')
        return matches[0]

    require("Finished 'Cuda' termination" in s and not re.search(
        r'CUDA error|Kernel launch failure|MGSP_\w*OVERFLOW|MGSP_POOL_INVALID_DEST|MGSP_BUCKET_AUDIT',
        s, re.I), f'{log}: failed run or audit active')
    one(r'^MGSP_BENCH_CONFIG devices=2 graphs=0 interface=1 frames=2 fps=1200\b.*$')
    ms = float(one(r'^MGSP_BENCH_LOOP_MS (\S+)$'))
    steps = int(one(r'^MGSP_BENCH_STEPS (\d+)$'))
    require(math.isfinite(ms) and ms > 0 and steps == 333, f'{log}: unexpected time or step count')
    validated = {}
    for line in re.findall(r'^MGSP_VALIDATE (.*)$', s, flags=re.M):
        fields = dict(re.findall(r'(\w+)=(\S+)', line))
        key = int(fields['device']), int(fields['frame'])
        n = int(fields['particles'])
        vals = [float(fields[k]) / n for k in ('sx','sy','sz','qx','qy','qz')] if n else []
        require(key not in validated and n == 73728 and fields['finite'] == '1'
                and all(map(math.isfinite, vals)), f'{log}: invalid frame {key}')
        validated[key] = vals
    require(set(validated) == {(d, f) for d in (0, 1) for f in (1, 2)},
            f'{log}: incomplete frame validation')
    key = int(row['pair']), row['mode']
    timings[key], moments[key] = ms, validated

rows = []
for i in range(1, pair_count + 1):
    for key in moments[i, 'fixed']:
        require(all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)
                    for a, b in zip(moments[i, 'fixed'][key], moments[i, 'pooled'][key])),
                f'Pair {i}, device/frame {key}: aggregate position moments differ')
    a, b = timings[i,'fixed'], timings[i,'pooled']
    rows.append(dict(pair=i, first='fixed' if i % 2 else 'pooled', steps=333,
                     fixed_loop_ms=a, pooled_loop_ms=b, pooled_minus_fixed_ms=b-a,
                     pooled_change_percent=100*(b-a)/a))
with (root/'timing_pairs.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
for metric in ('fixed_loop_ms', 'pooled_loop_ms', 'pooled_minus_fixed_ms', 'pooled_change_percent'):
    values = [row[metric] for row in rows]
    print(f'{metric}: mean={stat.mean(values):.4f}, median={stat.median(values):.4f}, '
          f'SD={stat.stdev(values):.4f}, n={len(values)}')
print('Positive paired change means pooled mode took longer.')
print('PASS: matching step counts, per-GPU particle counts and finite frame position moments within tolerance.')
