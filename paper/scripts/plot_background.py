"""Original vector diagrams redrawn from the cited method descriptions.
Sources and figure mapping are listed in README.md. No external assets needed.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
from claymore_style import INK, BLUE, GREEN, AMBER as ORANGE, PALE, WARM, MINT, EMPTY as GRAY, LINE, SAVED

def axes(w, h, ymax):
    f, a = plt.subplots(figsize=(3.45, h))
    f.subplots_adjust(left=.012, right=.988, bottom=.025, top=.975)
    a.set(xlim=(0,w), ylim=(0,ymax))
    a.axis("off")
    return f, a

def label(a,x,y,s,**kw):
    a.text(x,y,s,color=kw.pop("color", INK),**kw)

def arrow(a, xy0, xy1, color=INK, scale=9):
    a.add_patch(FancyArrowPatch(xy0,xy1,arrowstyle="-|>",mutation_scale=scale,
                               color=color,lw=.9,shrinkA=0,shrinkB=0))

def box(a,x,y,w,h,s,fill=PALE,col=INK,size=7.2):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="square,pad=0",
                               facecolor=fill,edgecolor=LINE,lw=.55))
    label(a,x+w/2,y+h/2,s,ha="center",va="center",color=col,fontsize=size)

def save(f,name):
    f.savefig(OUT/f"{name}.pdf")
    plt.close(f)

# Simplified MPM particle/grid transfer after Learn MPM's algorithm illustration.
f,a=axes(10,4.25,4.7)
# Use a compact physical height although the synthetic coordinate system has extra space.
f.set_size_inches(3.45,1.48)
stages=[
    (1.54, "1  Particle to grid", "Scatter mass and\nmomentum (P2G)"),
    (5.00, "2  Grid update", "Apply forces and\nboundary conditions"),
    (8.46, "3  Grid to particle", "Gather velocity and\nmove particles (G2P)")
]
for i,(x,title,description) in enumerate(stages):
    label(a,x,4.27,title,ha="center",weight="bold",fontsize=7.1)
    nodes=[x-1.03,x,x+1.03]
    for xc in nodes:
        a.plot([xc,xc],[1.52,3.6],color="#d6dfe8",lw=.75)
    for y in (1.66,2.65,3.64):
        a.plot([nodes[0],nodes[-1]],[y,y],color="#cbd6e1",lw=.8)
        a.scatter(nodes,[y]*3,s=9,color=BLUE,zorder=4)
    if i==0:
        p=(x+.46,2.14)
        for target in [(x,1.66),(x,2.65),(x+1.03,2.65),(x+1.03,1.66)]:
            arrow(a,p,target,ORANGE,6)
        a.scatter(*p,s=28,color=ORANGE,zorder=5)
    elif i==1:
        for target in [x-1.03,x,x+1.03]:
            arrow(a,(target,2.59),(target+.30,3.19),GREEN,7)
    else:
        p=(x+.47,2.15)
        for origin in [(x,1.66),(x,2.65),(x+1.03,2.65),(x+1.03,1.66)]:
            arrow(a,origin,p,GREEN,6)
        a.scatter(*p,s=28,color=ORANGE,zorder=5)
        arrow(a,(p[0]+.03,p[1]+.08),(p[0]+.24,p[1]+.57),ORANGE,7)
    label(a,x,.89,description,ha="center",va="center",fontsize=7.1)
for x in (3.23,6.73):
    arrow(a,(x-.26,2.64),(x+.23,2.64),INK,8)
label(a,5,.08,"Red: material point     Blue: grid node",ha="center",fontsize=6.7)
save(f,"mpm_cycle")

# Redraw the scheduling idea in Wang et al., Fig. 4 (not a complete dependency graph).
f,a=axes(10,1.58,4.85)
rows = [
    (3.11,"Conventional sequence",
     [(0.02,1.53,"P2G $k$",PALE),(1.89,1.89,"Grid $k$",PALE),
      (4.13,1.51,"G2P $k$",WARM),(5.98,1.82,"Rebuild $k$",GRAY),
      (8.15,1.82,"P2G $k+1$",WARM)]),
    (1.04,"Claymore fused sequence (after P2G initialization)",
     [(0.02,1.89,"Grid $k$",PALE),
      (2.30,4.91,"G2P $k$ + P2G $k+1$",MINT),(7.62,2.35,"Rebuild $k$",GRAY)])
]
for y, title, cells in rows:
    label(a,.02,y+1.07,title,weight="bold",fontsize=7.7)
    for x,w,s,c in cells: box(a,x,y,w,.7,s,c,size=7.0)
    for (x,w,*_),(nx,*_) in zip(cells,cells[1:]):
        arrow(a,(x+w+.035,y+.35),(nx-.035,y+.35),INK,6.5)
label(a,4.75,.28,"One fused transfer kernel",ha="center",color=GREEN,fontsize=7.3,weight="bold")
save(f,"claymore_fusion")

# A new numerical example of compact placement after Wang et al., Figs. 7–8.
f,a=axes(10,1.57,4.7)
label(a,.02,4.34,"Block A needs 2 bins; block B needs 3",weight="bold",fontsize=7.8)
dx=.82; w=.71
for i in range(8):
    x=3.03+i*dx
    label(a,x+w/2,3.66,str(i),ha="center",fontsize=6.8)
label(a,.02,3.06,"Fixed reservation",va="center",fontsize=7)
label(a,.02,1.68,"Compact placement",va="center",fontsize=7)
for y,seq in [(2.74,"AA--BBB-"),(1.36,"AABBB   ")]:
    for i,v in enumerate(seq):
        if v==" ": continue
        fc,col={"A":(PALE,BLUE),"B":(MINT,GREEN),"-":(GRAY,INK)}[v]
        box(a,3.03+i*dx,y,w,.68,v if v!="-" else "–",fc,col,size=7.3)
for i,n in [(0,"A starts at 0"),(2,"B starts at 2")]:
    x=3.03+i*dx+w/2
    arrow(a,(x,.69),(x,1.28),INK,7)
    label(a,x,.42,n,ha="right" if i == 0 else "left",fontsize=6.5)
a.add_patch(Rectangle((3.03+5*dx,1.36),2.35,.68,facecolor=SAVED,
                      edgecolor=GREEN,lw=.7,linestyle="--"))
label(a,3.03+5*dx+1.175,1.70,"3 slots saved",ha="center",va="center",color=GREEN,fontsize=6.6)
label(a,9.65,.42,"–  unused",ha="right",fontsize=6.4)
save(f,"claymore_bins")
