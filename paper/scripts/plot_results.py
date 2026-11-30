from pathlib import Path
import csv, statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
root=Path(__file__).resolve().parents[1]
def rows(n):
    with (root/'data'/n).open() as f: return list(csv.DictReader(f))
def save(fig,n):
    fig.savefig(root/'figures'/f'{n}.pdf',bbox_inches='tight',pad_inches=.035)
    plt.close(fig)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'grid.color':'#dbe2e9','pdf.fonttype':42})
from claymore_style import BLUE as base, GREEN as cub
r=rows('scan_pairs.csv')
a=[float(x['thrust_ms']) for x in r]; b=[float(x['cub_ms']) for x in r]
print('Mean, sample SD:',[(st.mean(x),st.stdev(x)) for x in (a,b)])
print('Savings by pair:',[round(x-y,3) for x,y in zip(a,b)])
f,ax=plt.subplots(figsize=(3.35,2.04),layout='constrained')
for i,(x,y) in enumerate(zip(a,b),1): ax.plot([y,x],[i,i],c='#9cabb9',lw=1.5)
ax.scatter(a,range(1,6),c=base,label='Thrust',s=23,zorder=3)
ax.scatter(b,range(1,6),c=cub,label='CUB + reuse',s=24,marker='s',zorder=3)
ax.set(yticks=range(1,6),xlim=(172,216),ylim=(5.5,.5),ylabel='Benchmark pair',xlabel='Simulation-loop time (ms)')
ax.xaxis.set_major_locator(MultipleLocator(10))
ax.grid(axis='x'); ax.legend(loc='upper center',bbox_to_anchor=(.5,1.16),ncol=2,frameon=False)
save(f,'paired_runtime')
stage_rows = rows('partition_stage.csv')
f,ax=plt.subplots(figsize=(3.35,2.07),layout='constrained')
for j,(mode,color) in enumerate([('thrust',base),('cub',cub)]):
    v=[float(next(r['mean_stage_us'] for r in stage_rows if r['mode']==mode and int(r['gpu'])==gpu))
       for gpu in range(2)]
    bars=ax.bar([i+(j-.5)*.34 for i in range(2)],v,width=.32,color=color,label=['Thrust','CUB + reuse'][j])
    ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=7)
ax.set(xticks=[0,1],xticklabels=['GPU 0','GPU 1'],ylim=(0,218),ylabel='Mean stage duration (µs)')
ax.grid(axis='y'); ax.legend(loc='upper center',ncol=2,frameon=False)
save(f,'partition_stage')
r=rows('graph_means.csv')
f,ax=plt.subplots(figsize=(3.35,1.83),layout='constrained')
vals=[100*(float(z['graph_ms'])/float(z['stream_ms'])-1) for z in r]
ax.barh(range(len(r)),vals,color=base,height=.52)
ax.axvline(0,color='#364454',lw=.75);ax.grid(axis='x')
ax.set(yticks=range(len(r)),yticklabels=['1 GPU: short','1 GPU: short, cached','1 GPU: longer, cached','2 GPUs: short'],xlim=(-.42,.82),xlabel='Graph loop time change (%)')
ax.invert_yaxis()
for i,val in enumerate(vals): ax.text(val+(.03 if val>=0 else -.03),i,f'{val:+.2f}',ha='left' if val>=0 else 'right',va='center',fontsize=7)
save(f,'graph_runtime')
