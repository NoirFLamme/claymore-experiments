"""Reconstruct full-process trace counts from the two job-47075 SQLite exports."""
import argparse, collections, csv, sqlite3, sys
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('thrust',type=Path); p.add_argument('cub',type=Path)
args=p.parse_args()
w=csv.writer(sys.stdout)
w.writerow(['mode','scan_envelopes','malloc','free','stream_sync','event_sync','peer_copies','scan_gpu_ms'])
for mode,path in [('Thrust',args.thrust),('CUB',args.cub)]:
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        kernels=db.execute('SELECT k.correlationId,s.value,k.end-k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName').fetchall()
        calls=db.execute('SELECT r.globalTid,r.correlationId,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId ORDER BY r.start').fetchall()
    names={i:n for i,n,_ in kernels}
    counts=collections.Counter()
    threads=collections.defaultdict(list)
    for tid,i,n in calls:
        api=n.split('_')[0]
        counts[api]+=1
        threads[tid].append((api,names.get(i,'')))
    seq=('cudaMalloc','cudaLaunchKernel','cudaLaunchKernel','cudaStreamSynchronize','cudaFree')
    hits=0
    for events in threads.values():
        for i in range(len(events)-4):
            a=events[i:i+5]
            hits+=tuple(x[0] for x in a)==seq and 'ScanInit' in a[1][1] and 'ScanKernel' in a[2][1]
    ms=sum(t for _,n,t in kernels if n in ('DeviceScanInitKernel','DeviceScanKernel'))/1e6
    w.writerow([mode,hits,*(counts[n] for n in ('cudaMalloc','cudaFree','cudaStreamSynchronize','cudaEventSynchronize','cudaMemcpyPeerAsync')),f'{ms:.3f}'])
