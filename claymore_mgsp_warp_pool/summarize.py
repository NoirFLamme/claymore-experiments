#!/usr/bin/env python3
import csv
import math
import statistics
import sys
from collections import defaultdict

groups = defaultdict(dict)
with open(sys.argv[1], newline='') as f:
    for r in csv.DictReader(f):
        names = r['baseline'], r['variant']
        group = r['scene'], r['phase'], *names
        a, b = float(r['baseline_us']), float(r['variant_us'])
        i = int(r['pair'])
        if (i in groups[group] or not all(math.isfinite(x) and x > 0 for x in (a,b))
            or r['first'] != names[(i+1)%2]):
            raise SystemExit(f'Invalid pair: {r}')
        groups[group][i] = a,b
expected = {(s,p,*names) for s in ('regular','hotspot')
            for p,names in (('append',('scalar','warp')),('append_scatter',('scalar','warp')),
                            ('packing',('strided','packed')))}
if set(groups) != expected or any(set(g) != set(range(1,11)) for g in groups.values()):
    raise SystemExit('Missing benchmark samples')
for (scene, phase, base, variant), rows in sorted(groups.items()):
    a, b = zip(*rows.values())
    delta = statistics.median(100*(y-x)/x for x,y in rows.values())
    print(f'{scene:8} {phase:14} {base}={statistics.median(a):.3f} us '
          f'{variant}={statistics.median(b):.3f} us; median paired change {delta:+.2f}%')
