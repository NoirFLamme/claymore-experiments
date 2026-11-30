#!/usr/bin/env python3
"""Report two-GPU validation, payload, sampled device usage, and paired loop time."""
import csv
import math
import re
import statistics as stat
import sys
from pathlib import Path

root = Path(sys.argv[1])
scenes = ('regular', 'hotspot')
modes = ('strided', 'fused')
devices = (0, 1)
n_by_scene = {'regular': 73728, 'hotspot': 73888}
ansi = re.compile(r'\x1b\[[0-9;]*m')

def require(ok, message):
    if not ok:
        raise SystemExit(message)

def fields(text, marker):
    return [dict(re.findall(r'(\w+)=(\S+)', line))
            for line in re.findall(r'^' + marker + r' (.*)$', text, re.M)]

def write_csv(filename, rows):
    with (root / filename).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read_run(row):
    scene, kind, mode = (row[k] for k in ('scene', 'kind', 'mode'))
    log = root / row['log']
    n = n_by_scene[scene]
    text = ansi.sub('', log.read_text(errors='replace'))
    require("Finished 'Cuda' termination" in text and not re.search(
        r'CUDA error|Kernel launch failure|MGSP_\w*OVERFLOW|MGSP_PACKED_\w*MISMATCH|MGSP_VALIDATION_FAILURE',
        text, re.I), f'{log}: simulation failed')
    def one(pattern):
        rows = re.findall(pattern, text, re.M)
        require(len(rows) == 1, f'{log}: no unique match for {pattern}')
        return rows[0]
    ms = float(one(r'^MGSP_BENCH_LOOP_MS (\S+)$'))
    steps = int(one(r'^MGSP_BENCH_STEPS (\d+)$'))
    require(steps == 333 and math.isfinite(ms) and ms > 0, f'{log}: unexpected timing or steps')
    actual_modes = [(int(f['device']), int(f['warp']), int(f['packed']))
                    for f in fields(text, 'MGSP_POOL_APPEND_MODE')]
    require(sorted(actual_modes) == [(d,1,int(mode == 'fused')) for d in devices],
            f'{log}: selected the wrong mode')
    moments = {}
    for f in fields(text, 'MGSP_VALIDATE'):
        key = int(f['device']), int(f['frame'])
        result = tuple(float(f[k])/n for k in ('sx','sy','sz','qx','qy','qz'))
        require(key not in moments and int(f['particles']) == n and f['finite'] == '1'
                and all(map(math.isfinite, result)), f'{log}: invalid frame')
        moments[key] = result
    require(set(moments) == {(d, f) for d in devices for f in (1, 2)}, f'{log}: missing frames')
    audit = fields(text, 'MGSP_BUCKET_AUDIT')
    mem = fields(text, 'MGSP_DEVICE_MEMORY')
    require(bool(audit) == bool(mem) == (kind == 'audit'), f'{log}: invalid audit setting')
    report = []
    if audit:
        observed = {(int(f['device']), f['phase'], int(f['step'])) for f in audit}
        expected = {(d, 'step', i) for d in devices for i in range(steps)} | {
            (d, 'init', 0) for d in devices}
        require(observed == expected and len(audit) == len(expected), f'{log}: missing audit steps')
        for d in devices:
            samples = [f for f in audit if int(f['device']) == d]
            used = [int(f['used_bytes']) for f in mem if int(f['device']) == d]
            expected_bytes = (20*n + 4 + 4*4*12000 if mode == 'fused'
                              else 2*12000*8192*4 + 8*n + 4)
            require(len(used) == len(samples) and all(b > 0 for b in used) and all(
                int(f['particles']) == n and int(f['entries']) == n
                and int(f['bucket_payload_bytes']) == expected_bytes for f in samples),
                f'{log}: inconsistent index payload, device sampling, or counts')
            peak = max(int(f['peak_cell']) for f in samples if f['phase'] == 'step')
            require(scene != 'hotspot' or peak == 168, f'{log}: hotspot was not exercised')
            report.append(dict(scene=scene, mode=mode, device=d, particles=n, step_peak_cell=peak,
                               bucket_storage_mib=expected_bytes/2**20,
                               sampled_device_used_mib=max(used)/2**20, memory_samples=len(used)))
    return ms, moments, report

with (root/'schedule.csv').open() as f:
    schedule = list(csv.DictReader(f))
expected_schedule = []
for scene in scenes:
    for kind in ('audit', 'warmup'):
        expected_schedule.extend((scene,kind,0,j,m) for j,m in enumerate(modes,1))
    for i in range(1,7):
        expected_schedule.extend((scene,'timing',i,j,m)
                                 for j,m in enumerate(modes if i%2 else modes[::-1],1))
require([(r['scene'],r['kind'],int(r['pair']),int(r['order']),r['mode']) for r in schedule] ==
        expected_schedule, 'Incomplete or unbalanced schedule')
runs = {(r['scene'],r['kind'],int(r['pair']),r['mode']):read_run(r) for r in schedule}
timing, memory = [], []
for scene in scenes:
    for kind, indices in (('audit',[0]),('timing',range(1,7))):
        for i in indices:
            a, b = (runs[scene,kind,i,mode] for mode in modes)
            require(all(math.isclose(x,y,rel_tol=1e-5,abs_tol=1e-6)
                        for key in a[1] for x,y in zip(a[1][key],b[1][key])),
                    f'{scene} {kind} {i}: paired aggregate position moments differ')
            if kind == 'audit':
                memory.extend(a[2]+b[2])
            else:
                timing.append(dict(scene=scene,pair=i,first=modes[(i+1)%2],
                                   strided_loop_ms=a[0],fused_loop_ms=b[0],
                                   fused_change_percent=100*(b[0]-a[0])/a[0]))
write_csv('timing_pairs.csv', timing)
write_csv('memory.csv', memory)
for scene in scenes:
    rows = [r for r in timing if r['scene'] == scene]
    ds = [r['fused_change_percent'] for r in rows]
    print(f"{scene}: strided={stat.median(r['strided_loop_ms'] for r in rows):.3f} ms, "
          f"fused={stat.median(r['fused_loop_ms'] for r in rows):.3f} ms, "
          f"median paired change={stat.median(ds):+.2f}%, range={min(ds):+.2f}%..{max(ds):+.2f}%")
    for r in memory:
        if r['scene'] == scene:
            print(f"  {r['mode']} GPU{r['device']}: {r['bucket_storage_mib']:.3f} MiB bucket storage; "
                  f"{r['sampled_device_used_mib']:.1f} MiB max sampled device usage")
print('PASS: both modes completed, preserved counts, and agreed on aggregate position moments within tolerance.')
print('Device usage includes other allocations/processes and samples can miss transient peaks.')
