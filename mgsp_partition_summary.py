#!/usr/bin/env python3
"""Validate two-GPU MGSP outputs; aggregate checks do not prove trajectories."""
import csv,math,re,statistics,sys
from pathlib import Path
ANSI=re.compile(r'\x1b\[[0-9;]*m')
def read_run(path,mode,run):
    text=ANSI.sub('',path.read_text(errors='replace'))
    if re.search(r'CUDA error|Kernel launch failure|MGSP_VALIDATION_FAILURE|MGSP graph CUDA error|partition table is wrong|zero block record|Maximum velocity is infinity',text,re.I):
        raise ValueError(f'{path}: CUDA/validation failure')
    if "Finished 'Cuda' termination" not in text:raise ValueError(f'{path}: no normal termination')
    def one(pattern):
        found=re.findall(pattern,text)
        if len(found)!=1:raise ValueError(f'{path}: expected one {pattern}, found {len(found)}')
        return found[0]
    cfg=dict(re.findall(r'(\w+)=([^\s]+)',one(r'MGSP_BENCH_CONFIG ([^\n]+)')))
    if cfg['devices']!='2' or int(cfg['graphs'])!=0:raise ValueError('Wrong device count or mode')
    initial={int(d):int(n) for d,n in re.findall(r'init model\[(\d+)\] with (\d+) particles',text)}
    if set(initial)!={0,1} or min(initial.values())<=0:raise ValueError('Missing/nonpositive initial counts')
    frames=int(cfg['frames']);points={}
    for row in re.findall(r'MGSP_VALIDATE ([^\n]+)',text):
        v={k:float(x) for k,x in re.findall(r'(\w+)=([^\s]+)',row)}
        key=(int(v['device']),int(v['frame']))
        if key in points:raise ValueError('Duplicate output validation')
        if v['finite']!=1 or not all(math.isfinite(x) for x in v.values()):raise ValueError('Nonfinite particle state')
        if v['particles']!=initial[key[0]]:raise ValueError('Particle loss')
        points[key]=v
    if set(points)!={(d,f) for d in [0,1] for f in range(1,frames+1)}:raise ValueError('Missing frames/devices')
    for d in [0,1]:
        if not any(int(n)>0 for n in re.findall(r'halo particle blocks\['+str(d)+r'\]: (\d+)',text)):
            raise ValueError(f'GPU {d}: no nonempty halo particle work')
        if not any(int(n)>0 for n in re.findall(r'halo grid blocks\['+str(d)+r'\]\['+str(1-d)+r'\]: (\d+)',text)):
            raise ValueError(f'GPU {d}: no outgoing halo grid exchange')
    steps=int(one(r'MGSP_BENCH_STEPS (\d+)'));loop_ms=float(one(r'MGSP_BENCH_LOOP_MS ([\d.eE+-]+)'))
    if steps<=0 or not math.isfinite(loop_ms) or loop_ms<=0:raise ValueError('Invalid timing/steps')
    gs={}
    for row in re.findall(r'MGSP_GRAPH_STATS ([^\n]+)',text):
        v=dict(re.findall(r'(\w+)=([^\s]+)',row));gs[int(v['device'])]=v
    if set(gs)!={0,1}:raise ValueError('Missing per-device graph counters')
    if any(int(v[k]) for v in gs.values() for k in ('builds','prelude_launches','nonhalo_launches')):
        raise ValueError('Graph activity in scan experiment')
    scan={}
    for line in re.findall(r'MGSP_SCAN_STATS ([^\n]+)',text):
        v=dict(re.findall(r'(\w+)=(\d+)',line))
        d=int(v['device'])
        if d in scan: raise ValueError('Duplicate scan stats')
        scan[d]={k:int(x) for k,x in v.items()}
    if set(scan)!={0,1}: raise ValueError('Missing scan stats')
    expected={'exact':1,'bounded':1,'verify':2}[mode]
    for v in scan.values():
        if v['mode']!=expected or v['calls']!=2*steps+1:
            raise ValueError(f'Unexpected scan mode or call count: {v}')
        if v['verified']!=(v['calls'] if expected==2 else 0):
            raise ValueError('Unexpected exact verification count')
        if expected and not (0 < v['allocations'] <= v['calls'] and v['bytes'] > 0):
            raise ValueError('Invalid CUB workspace stats')
        if not expected and (v['allocations'] or v['bytes']):
            raise ValueError('Unexpected workspace in Thrust baseline')
    partition={}
    for line in re.findall(r'MGSP_PARTITION_STATS ([^\n]+)',text):
        v={k:int(x) for k,x in re.findall(r'(\w+)=(\d+)',line)}
        d=v['device']
        if d in partition: raise ValueError('Duplicate partition stats')
        partition[d]=v
    if set(partition)!={0,1}: raise ValueError('Missing partition stats')
    bounded=mode!='exact'
    for v in partition.values():
        if v['mode']!=(2 if bounded else 1) or v['fallback']!=0:
            raise ValueError(f'Unexpected partition mode or fallback: {v}')
        if v['bounded_updates']!=(steps if bounded else 0) or v['early_waits']!=(0 if bounded else steps):
            raise ValueError(f'Unexpected bounded updates or early waits: {v}')
        if v['launched_blocks']<v['active_blocks'] or v['active_blocks']<=0:
            raise ValueError(f'Invalid grid counters: {v}')
        if not bounded and v['launched_blocks']!=v['active_blocks']:
            raise ValueError('Exact path launched extra CTAs')
    # Existing stage logs report the active and bin counts after every step.
    # Store sequences per GPU so inter-worker logging order is immaterial.
    history={0:[],1:[]}
    for d,active,bins in re.findall(r'block count on device ([01]): (\d+), \d+, \d+ \[\d+\]; (\d+) \[\d+\]',text):
        history[int(d)].append((int(active),int(bins)))
    if any(len(v)!=steps+1 for v in history.values()):
        raise ValueError('Missing initialization or per-step partition counts')
    stage={0:{},1:{}}
    for d,step,ms in re.findall(r'GPU\[([01])\] frame \d+ step (\d+) update_partition: ([\d.eE+-]+) ms',text):
        d,step,ms=int(d),int(step),float(ms)
        if step in stage[d] or ms<0 or not math.isfinite(ms): raise ValueError('Invalid stage samples')
        stage[d][step]=ms
    if any(len(v)!=steps for v in stage.values()): raise ValueError('Missing partition stage samples')
    warmup=min(20,steps-1)
    measured=[ms for v in stage.values() for step,ms in sorted(v.items())[warmup:]]
    return {'run':run,'mode':mode,'loop_ms':loop_ms,'steps':steps,'particles_gpu0':initial[0],
            'particles_gpu1':initial[1], 'scan_calls':sum(v['calls'] for v in scan.values()),
            'workspace_allocations':sum(v['allocations'] for v in scan.values()),
            'workspace_bytes':sum(v['bytes'] for v in scan.values()),
            'early_waits':sum(v['early_waits'] for v in partition.values()),
            'active_ctas':sum(v['active_blocks'] for v in partition.values()),
            'launched_ctas':sum(v['launched_blocks'] for v in partition.values()),
            'partition_stage_mean_us':statistics.mean(measured)*1000,
            '_history':history,
            '_points':points,'_cfg':cfg}
def main():
    root=Path(sys.argv[1])
    if len(sys.argv)>2 and sys.argv[2]=='verify':
        row=read_run(root/'verify_run_1'/'simulation.log','verify',1)
        print(f"PASS: {row['scan_calls']} integer scan outputs compared element by element across both GPUs")
        return
    order=list(csv.DictReader((root/'order.csv').open()));rows=[]
    for entry in order:
        mode=entry['mode'];run=int(entry['run']);rows.append(read_run(root/f'{mode}_run_{run}'/'simulation.log',mode,run))
    baseline=rows[0]
    for row in rows[1:]:
        for key in ['interface','frames','fps','dt','threads']:
            if row['_cfg'][key]!=baseline['_cfg'][key]:raise ValueError(f'Mismatched configuration: {key}')
        if row['steps']!=baseline['steps']:raise ValueError('Step counts differ; inspect before comparing')
    differences=[]
    for number in sorted({r['run'] for r in rows}):
        pair={r['mode']:r for r in rows if r['run']==number}
        if set(pair)!={'exact','bounded'}:raise ValueError('Incomplete comparison pair')
        a,b=pair['exact'],pair['bounded'];worst=0
        if a['_history']!=b['_history']:
            raise ValueError(f'Active-block or bin counts differ in pair {number}')
        for key,va in a['_points'].items():
            vb=b['_points'][key]
            for k in ['sx','sy','sz','qx','qy','qz']:
                x=va[k]/va['particles'];y=vb[k]/vb['particles'];delta=abs(x-y);worst=max(worst,delta)
                if delta>1e-6+1e-5*max(abs(x),abs(y)):raise ValueError(f'Aggregate mismatch pair {number} {key} {k}: {x} vs {y}')
        differences.append(worst)
    fields=[k for k in rows[0] if not k.startswith('_')]
    with (root/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    for mode in ['exact','bounded']:
        vals=[r['loop_ms'] for r in rows if r['mode']==mode]
        if vals:print(f'{mode}: {len(vals)} runs; mean loop={statistics.mean(vals):.6f} ms; SD={statistics.stdev(vals) if len(vals)>1 else 0:.6f} ms')
    means={m:statistics.mean(r['loop_ms'] for r in rows if r['mode']==m) for m in ['exact','bounded'] if any(r['mode']==m for r in rows)}
    if len(means)==2:print(f'Bounded-grid loop time reduction: {100*(1-means["bounded"]/means["exact"]):.3f}%')
    print('PASS: both GPUs, particle counts, finite positions, and nonzero halo work/exchange, and matching active-block/bin counts')
    if differences:
        delta=[next(r['loop_ms'] for r in rows if r['run']==i and r['mode']=='exact')
               - next(r['loop_ms'] for r in rows if r['run']==i and r['mode']=='bounded')
               for i in sorted({r['run'] for r in rows})]
        print(f'Paired loop savings (ms): min={min(delta):.6f}, mean={statistics.mean(delta):.6f}, max={max(delta):.6f}')
    if differences:print(f'Paired normalized position-moment tolerance passed; maximum absolute difference={max(differences):.9g}')
    print('These aggregate checks do not establish full particle trajectory equivalence.')
    if (root/'mode.txt').read_text().strip()=='nsys':print('PROFILED timings are diagnostic, not speedup evidence.')
    elif len(rows)<10:print('Smoke/baseline test only. Use compare mode for five repetitions per mode.')
if __name__=='__main__':main()
