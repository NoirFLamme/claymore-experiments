#!/usr/bin/env python3
"""Validate capacity diagnostics and summarize bucket payload only."""
import csv
import math
import re
import sys
from pathlib import Path

root=Path(sys.argv[1])
mode=sys.argv[2]
cases=(12000,1024,640) if mode=='compare' else (12000,)
baseline=None
results=[]
pattern=re.compile(r'\x1b\[[0-9;]*m')
for cap in cases:
    case=root/f'blocks_{cap}'
    with (case/'occupancy.csv').open() as f:
        rows=list(csv.DictReader(f))
    log=pattern.sub('',(case/'simulation.log').read_text(errors='replace'))
    m=re.search(r'MGSP_BENCH_STEPS (\d+)',log)
    if m is None: raise ValueError(f'{case}: missing step count')
    steps=int(m[1])
    snapshots={(int(x['device']),x['phase'],int(x['step'])):x for x in rows}
    required={(d,p,s) for d in range(2) for p in ('init','step')
              for s in (range(steps) if p=='step' else (0,))}
    if not steps or len(rows)!=len(snapshots) or set(snapshots)!=required:
        raise ValueError(f'{case}: incomplete snapshot coverage')
    moments={}
    for line in re.findall(r'MGSP_VALIDATE ([^\n]+)',log):
        x=dict(re.findall(r'(\w+)=([^\s]+)',line))
        key=int(x['device']),int(x['frame'])
        if key in moments or x['finite']!='1' or int(x['particles'])!=73728:
            raise ValueError(f'{case}: invalid particle validation')
        v=[float(x[k])/73728 for k in ('sx','sy','sz','qx','qy','qz')]
        if not all(map(math.isfinite,v)): raise ValueError('Nonfinite moment')
        moments[key]=v
    if set(moments)!={(d,f) for d in range(2) for f in (1,2)}:
        raise ValueError(f'{case}: missing frame validation')
    if baseline is None:
        baseline=(moments,snapshots)
    else:
        old,prior=baseline
        if set(prior)!=set(snapshots): raise ValueError('Step counts differ')
        for key, v in old.items():
            for x,y in zip(v,moments[key]):
                if not math.isclose(x,y,rel_tol=1e-5,abs_tol=1e-6):
                    raise ValueError(f'{case}: aggregate moment mismatch')
    grown={int(x) for x in re.findall(r'MGSP_CAPACITY_GROW device=([01])',log)}
    if mode=='compare' and grown != ({0,1} if cap==640 else set()):
        raise ValueError(f'{case}: unexpected growth events {grown}')
    for dev in (0,1):
        samples=[x for x in rows if int(x['device'])==dev]
        initial=int(snapshots[dev,'init',0]['bucket_payload_bytes'])
        if initial != cap*131072: raise ValueError(f'{case}: unexpected initial allocation')
        peak=max(int(x['bucket_payload_bytes']) for x in samples)
        if mode=='compare' and peak != (960 if cap==640 else cap)*131072:
            raise ValueError(f'{case}: unexpected peak payload')
        results.append(dict(capacity=cap,device=dev,steps=steps,initial_bucket_mib=initial/2**20,
                            peak_bucket_mib=peak/2**20,grew=int(dev in grown),
                            peak_cell=max(int(x['peak_cell']) for x in samples),
                            peak_block=max(int(x['peak_block']) for x in samples)))
with (root/'capacity.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,results[0].keys())
    w.writeheader()
    w.writerows(results)
for row in results: print(row)
print('PASS: complete audit and output checks; diagnostic run, not a benchmark.')
