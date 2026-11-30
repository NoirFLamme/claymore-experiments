#!/usr/bin/env python3
"""Check occupancy, payload and output moments in the instrumented runs."""
import csv
import math
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
ansi = re.compile(r'\x1b\[[0-9;]*m')

def read(case):
    return ansi.sub('', (root / case / 'simulation.log').read_text(errors='replace'))

def fields(log, marker):
    for line in re.findall(rf'{marker} ([^\n]+)', log):
        yield dict(re.findall(r'(\w+)=([^\s]+)', line))

def ensure(condition, message):
    if not condition:
        raise SystemExit(message)

results = []
regular = None
rejected = {int(x['device']): int(x['peak_cell'])
            for x in fields(read('hotspot_fixed'), 'MGSP_HOTSPOT_INPUT')}
ensure(set(rejected) == {0, 1} and min(rejected.values()) > 128 and
       'MGSP_HOTSPOT_REJECT' in read('hotspot_fixed'), 'Missing expected fixed-mode rejection')
for case, pooled, hotspot in [('regular_fixed', False, False),
                              ('regular_pool', True, False),
                              ('hotspot_pool', True, True)]:
    n = 73728 + 160 * hotspot
    log = read(case)
    step_match = re.search(r'MGSP_BENCH_STEPS (\d+)', log)
    ensure(step_match and "Finished 'Cuda' termination" in log and not
           re.search(r'CUDA error|Kernel launch failure|MGSP_\w+OVERFLOW|MGSP_POOL_INVALID_DEST', log),
           f'{case}: simulation did not complete cleanly')
    steps = int(step_match[1])
    ensure(steps > 0, f'{case}: no steps')
    audit = {}
    for f in fields(log, 'MGSP_BUCKET_AUDIT'):
        key = int(f['device']), f['phase'], int(f['step'])
        peak = int(f['peak_cell'])
        hist = dict(tuple(map(int, x.split(':'))) for x in f['histogram'].split(';'))
        ensure(key not in audit and max(hist) == peak and
               sum(hist.values()) == int(f['candidates']) * int(f['cells_per_block']) and
               sum(k*v for k,v in hist.items()) == int(f['entries']) == int(f['particles']) == n and
               int(f['peak_block']) <= 8192 and int(f['cell_limit']) == (0 if pooled else 128),
               f'{case}: invalid audit snapshot {key}')
        audit[key] = f
    ensure(set(audit) == {(d, phase, s) for d in (0,1) for phase in ('init','step')
                           for s in ((0,) if phase == 'init' else range(steps))},
           f'{case}: incomplete audit')
    moments = {}
    for f in fields(log, 'MGSP_VALIDATE'):
        key = int(f['device']), int(f['frame'])
        v = [float(f[k])/n for k in ('sx','sy','sz','qx','qy','qz')]
        ensure(key not in moments and f['finite'] == '1' and int(f['particles']) == n and
               all(map(math.isfinite, v)), f'{case}: invalid frame {key}')
        moments[key] = v
    ensure(set(moments) == {(d,f) for d in (0,1) for f in (1,2)},
           f'{case}: incomplete output validation')
    if case == 'regular_fixed':
        regular = steps, moments
    if case == 'regular_pool':
        ensure(steps == regular[0] and all(
            math.isclose(x,y,rel_tol=1e-5,abs_tol=1e-6)
            for key in moments for x,y in zip(moments[key], regular[1][key])),
            'Regular scene changed step count or output moments')
    for d in (0,1):
        rows = [f for (device, _, _), f in audit.items() if device == d]
        initial = audit[d,'init',0]
        if hotspot:
            ensure(int(initial['peak_cell']) == rejected[d],
                   f'{case} GPU {d}: GPU init disagrees with input occupancy')
        active_peak = max(int(f['peak_cell']) for f in rows if f['phase'] == 'step')
        if hotspot:
            ensure(active_peak > 128, f'{case} GPU {d}: stepping did not exercise the removed limit')
        payload = max(int(f['bucket_payload_bytes']) for f in rows)
        expected = 12000 * 8192 * 4 * (2 if pooled else 4) + (8*n + 4 if pooled else 0)
        ensure(payload == expected, f'{case} GPU {d}: unexpected index payload')
        results.append(dict(case=case,device=d,steps=steps,particles=n,
                            init_peak_cell=initial['peak_cell'],step_peak_cell=active_peak,
                            peak_block=max(int(f['peak_block']) for f in rows),
                            index_payload_mib=payload/2**20))
with (root/'pool_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f, results[0].keys())
    w.writeheader()
    w.writerows(results)
for row in results:
    print(row)
print('PASS: regular-scene frame moments match within tolerance; hotspot exceeds the old limit on both GPUs.')
print('These diagnostics do not establish trajectory equivalence, total VRAM savings, or speedup.')
