"""Vector bucket schematics and charts, redrawn with new examples after Wang et al., Figs. 7-9."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
from claymore_style import INK, BLUE, GREEN, AMBER, GRAY, PALE, MINT, WARM, EMPTY, SAVED, GRID, LINE

def canvas(height, ymax):
    f, a = plt.subplots(figsize=(3.45, height))
    f.subplots_adjust(left=.014, right=.986, bottom=.02, top=.985)
    a.set(xlim=(0,10), ylim=(0,ymax))
    a.axis("off")
    return f,a

def text(a,x,y,s,**opts):
    a.text(x,y,s,va=opts.pop("va","center"),color=opts.pop("color",INK),**opts)

def box(a,x,y,w,h,label,fill,stroke=LINE,fs=7.1):
    a.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=stroke,lw=.55))
    text(a,x+w/2,y+h/2,label,ha="center",fontsize=fs)

def arrow(a,x,y,u,v):
    a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle="-|>",mutation_scale=8,color=INK,
                                lw=.8,shrinkA=0,shrinkB=0))
def save(f,name):
    f.savefig(OUT / f"{name}.pdf")
    plt.close(f)

def rule(a,y):
    a.plot([.03,9.97],[y,y],color=LINE,lw=.45)

def legend(a,y, items, x=.05):
    for label, color, width in items:
        box(a,x,y-.18,.36,.36,"",color)
        text(a,x+.49,y,label,fontsize=6.65)
        x+=width

def bracket(a, start, end, y, label):
    a.plot([start,start,end,end],[y-.12,y,y,y-.12],color=LINE,lw=.6)
    text(a,(start+end)/2,y+.11,label,ha="center",va="bottom",fontsize=6.6)

f,a=canvas(2.26,7.8)
text(a,.04,7.49,"(a) Uniform cell buckets",weight="bold")
text(a,.04,6.21,"Fixed slots",fontsize=7.15)
for x,key,ps in [(2.56,"Cell 0",[0,1]),(5.14,"Cell 1",[None,None])]:
    bracket(a,x,x+1.98,6.82,key)
    for i,p in enumerate(ps):
        box(a,x+i*.99,5.90,.99,.65,"" if p is None else str(p),EMPTY if p is None else PALE)
box(a,7.71,5.90,.68,.65,"2",WARM,AMBER)
text(a,8.56,6.20,"overflow",fontsize=6.7,color=AMBER)
rule(a,5.51)
text(a,.04,5.10,"(b) Shared pool and fixed-stride block buckets",weight="bold")
text(a,.04,4.15,"Shared pool",fontsize=7.15)
for i,(key,p) in enumerate(zip("ACACA",range(5))):
    box(a,2.56+i*1.19,3.85,1.19,.65,f"({key},{p})",PALE if key=="A" else MINT)
arrow(a,4.58,3.73,4.58,3.20)
text(a,4.82,3.46,"Scatter by block",fontsize=6.85)
text(a,.04,1.77,"Block slots",fontsize=7.15)
for i,(key,entries) in enumerate([("A",[0,2,4,None]),("B",[None]*4),("C",[1,3,None,None])]):
    x=2.56+i*2.46
    bracket(a,x,x+2.25,2.34,"Block "+key)
    for j,p in enumerate(entries):
        box(a,x+j*.5625,1.46,.5625,.65,"" if p is None else str(p),
            EMPTY if p is None else (PALE if key=="A" else MINT),fs=6.8)
legend(a,.62,[("Live A / cell 0",PALE,2.55),("Live C",MINT,1.64),("Unused",EMPTY,1.70),("Overflow",WARM,2)])
save(f,"shared_pool_layout")

f,a=canvas(2.80,9.6)
text(a,.04,9.26,"(a) Append and count",weight="bold")
text(a,.04,8.36,"(block, index, slot)",fontsize=6.8)
for i,(key,p,slot) in enumerate([("A",0,0),("C",1,0),("A",2,1),("C",3,1),("A",4,2)]):
    box(a,2.65+i*1.42,8.05,1.42,.67,f"({key},{p},{slot})",PALE if key=="A" else MINT,fs=7)
rule(a,7.56)
text(a,.04,7.15,"(b) Exclusive scan",weight="bold")
for j,(key,n,base) in enumerate([("A",3,0),("B",0,3),("C",2,3)]):
    x=2.65+j*1.62
    text(a,x+.68,6.54,key,ha="center",weight="bold",fontsize=7.4)
    box(a,x,5.69,1.36,.57,str(n),EMPTY)
    box(a,x,4.94,1.36,.57,str(base),WARM)
text(a,.04,5.98,"Counts",fontsize=7.1)
text(a,.04,5.22,"Block bases",fontsize=7.1)
text(a,7.74,5.22,"Total = 5",fontsize=6.9,color=AMBER)
rule(a,4.56)
text(a,.04,4.16,"(c) Scatter to block base + slot",weight="bold")
x0,w=2.65,.587
for g,key,entries in [(0,"A",[0,2,4,None]),(1,"B",[None]*4),(2,"C",[1,3,None,None])]:
    bracket(a,x0+g*4*w,x0+(g+1)*4*w,3.48,"Block "+key)
    for j,p in enumerate(entries):
        box(a,x0+(g*4+j)*w,2.58,w,.60,"" if p is None else str(p),
            EMPTY if p is None else (PALE if key=="A" else MINT),fs=6.6)
text(a,.04,2.88,"Uniform",fontsize=7.15)
text(a,.04,1.67,"Compact",fontsize=7.15)
for i,(key,p) in enumerate(zip("AAACC",[0,2,4,1,3])):
    box(a,x0+i*w,1.38,w,.60,str(p),PALE if key=="A" else MINT,fs=6.6)
a.add_patch(Rectangle((x0+5*w,1.38),7*w,.60,facecolor=SAVED,edgecolor=GREEN,lw=.7,linestyle="--"))
text(a,x0+8.5*w,1.68,"7 slots saved",ha="center",fontsize=6.6,color=GREEN)
text(a,x0,.87,"A starts at 0; C starts at 3; B uses no slots.",fontsize=6.5)
legend(a,.26,[("Live A",PALE,1.72),("Live C",MINT,1.72),("Unused",EMPTY,1.84),("Saved",SAVED,1.7)])
save(f,"fused_bucket_layout")

with (ROOT/"data/bucket_layout_results.csv").open() as f:
    mem={(r["scene"],r["layout"]):r for r in csv.DictReader(f)}
with (ROOT/"data/bucket_loop_summary.csv").open() as f:
    times=list(csv.DictReader(f))
f, axs=plt.subplots(1,3,figsize=(7.05,2.02),gridspec_kw={"width_ratios":[1.12,1,1.22]})
f.subplots_adjust(left=.059,right=.985,top=.80,bottom=.25,wspace=.47)
colors=[GRAY,BLUE,GREEN]
for a in axs:
    a.spines[["top","right"]].set_visible(False)
    a.spines[["left","bottom"]].set_color("#a5b3bf")
    a.set_axisbelow(True)
    a.grid(axis="y",lw=.4,color=GRID)
    a.tick_params(labelsize=7,color=LINE)
a=axs[0]
v=[float(mem["regular",x]["bucket_mib"]) for x in ("legacy","pool_strided","pool_packed")]
a.bar(range(3),[y-1 for y in v],color=colors,width=.62,bottom=1,edgecolor=INK,linewidth=.45)
a.set(yscale="log",ylim=(1,5200),xticks=range(3),xticklabels=["Fixed\ncell","Pool +\nstride","Pool +\npacked"])
a.set_title("(a) Bucket storage (MiB)",fontsize=8.3,weight="bold")
a.set_yticks([1,10,100,1000],["1","10","100","1,000"])
for i,(y,s) in enumerate(zip(v,["1,500","750.56","1.59"])):
    a.text(i,y*1.15,s,ha="center",va="bottom",fontsize=7)
a=axs[1]
v=[float(mem["regular",x]["device_sample_mib"]) for x in ("pool_strided","pool_packed")]
a.bar(range(2),v,color=colors[1:],width=.57,edgecolor=INK,linewidth=.45)
a.set(ylim=(0,5100),xticks=range(2),xticklabels=["Strided","Packed"])
a.set_title("(b) Sampled use (MiB)",fontsize=8.3,weight="bold")
for i,y in enumerate(v):
    a.text(i,y+100,f"{y:,.1f}",ha="center",fontsize=7)
a=axs[2]
for i,r in enumerate(times):
    for off,key,c in [(-.18,"strided_median_ms",BLUE),(.18,"packed_median_ms",GREEN)]:
        y=float(r[key]);a.bar(i+off,y,width=.32,color=c,edgecolor=INK,linewidth=.45)
        a.text(i+off,y+9,f"{y:.0f}",ha="center",fontsize=7)
a.set(ylim=(0,560),xticks=[0,1],xticklabels=["Regular","Hotspot"])
a.set_title("(c) Full loop (ms)",fontsize=8.3,weight="bold")
a.legend(handles=[Rectangle((0,0),1,1,color=BLUE),Rectangle((0,0),1,1,color=GREEN)],
         labels=["Strided","Packed"],loc="upper left",fontsize=6.5,frameon=False,ncol=2,
         handlelength=.75,columnspacing=.9,borderpad=.1)
save(f,"bucket_results")
