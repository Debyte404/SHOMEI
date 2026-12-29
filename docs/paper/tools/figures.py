"""Rebuild the vector diagrams and paired diagnostics from the repository root."""
import csv
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np

from scripts.verify_paired_results import checked_passes, DEFAULT_FOLDERS, SCENE_PAIRS

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "figures"
INK, BLUE, ORANGE, SLATE, GREY = "#142C3B", "#006478", "#B94314", "#526875", "#D7E2E6"
LIGHT, WARM = "#E5F2F4", "#FBEDE3"
mpl.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.bottom": False, "axes.spines.left": False,
                     "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0})


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None}, facecolor="white")
    plt.close(fig)


def panel(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w*72), ylim=(0, h*72))
    ax.axis("off")
    return fig, ax


def text(ax, x, y, string, size=8, color=INK, bold=False, ha="center"):
    ax.text(x, y, string, fontsize=size, color=color, weight="bold" if bold else "normal",
            ha=ha, va="center", linespacing=1.22)


def arrow(ax, a, b, color=SLATE):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8,
                                color=color, linewidth=1.0, shrinkA=0, shrinkB=0))


def witness():
    fig, ax = panel(3.32, 1.56)
    for x, size, color, label, val in [(34, 37, ORANGE, "Source", "1.00 m"),
                                       (116, 51.8, BLUE, "Target", "1.40 m"),
                                       (203, 44, INK, "Conflicts", "≥ 2 outliers")]:
        y = 51
        tri = np.array([[x-size/2, y-size*.29], [x+size/2, y-size*.29], [x, y+size*.576]])
        text(ax, x, 101, label, 8.6, color, True)
        ax.add_patch(Polygon(tri, closed=True, facecolor=WARM if x==34 else LIGHT if x==116 else "white",
                             edgecolor=color, lw=1.3, linestyle=(0,(2,1.4)) if x==203 else "-"))
        for i,(xx,yy) in enumerate(tri):
            ax.scatter(xx, yy, s=126, color=color, zorder=3)
            text(ax, xx, yy, str(i+1), 7.1, "white", True)
        text(ax, x, 12, val, 8.2, color, True)
    text(ax, 71, 55, "vs.", 7.5, SLATE)
    arrow(ax, (149, 55), (169, 55))
    save(fig, "conflicts")


def workflow():
    fig, ax = panel(6.97, 1.57)
    def box(x, y, w, h, a, b, shade, col):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=3",
                                    fc=shade, ec="none"))
        text(ax,x+w/2,y+h/2+6,a,8.2,col,True)
        text(ax,x+w/2,y+h/2-6,b,7.5,col)
    box(1,35,86,42,"Mutual seeds","Draw triples",LIGHT,BLUE)
    box(103,35,86,42,"Check 3 edges","Fit survivors",LIGHT,BLUE)
    box(213,61,110,40,"6 forward slots","All queries",LIGHT,BLUE)
    box(213,11,110,40,"6 alternate slots","Every sixth query",WARM,ORANGE)
    box(345,35,71,42,"Rerank","4 choices",LIGHT,BLUE)
    box(432,35,68,42,"Refit","1 pose",LIGHT,BLUE)
    arrow(ax,(88,56),(102,56))
    for y, col in [(81,BLUE),(31,ORANGE)]:
        ax.plot([189,199,199],[56,56,y],lw=1,color=col)
        arrow(ax,(199,y),(212,y),col)
        ax.plot([323,334,334],[y,y,56],lw=1,color=col)
    arrow(ax,(334,56),(344,56))
    arrow(ax,(417,56),(431,56))
    text(ax,94,92,"GEOMETRIC SCREENING",7.3,SLATE,True)
    text(ax,423,92,"FINAL SELECTION",7.3,SLATE,True)
    text(ax,94,20,"Reject on the first conflict",7.6,SLATE)
    text(ax,423,20,"Keep the better score",7.6,SLATE)
    save(fig,"workflow")


def paired():
    pools, pairs = checked_passes(DEFAULT_FOLDERS)
    b, m = "mutual", "native_shortlist_refit_large"
    def counts(key, method):
        return sum(p[method][key+(seed,)][0] for p in pools for seed in (42,43,44))
    scores = {k:(counts(k,b), counts(k,m)) for k in pairs}
    mat = np.zeros((7,7), dtype=int)
    for i,j in scores.values():
        mat[j,i] += 1
    print("pair gain/tie/loss",np.tril(mat,-1).sum(),np.trace(mat),np.triu(mat,1).sum())
    print("always missed by both", mat[0,0], "always recovered by both",mat[6,6])
    names = ["Home AT","Home MD","Hotel UC","Hotel UMD 1","Hotel UMD 3","MIT study","MIT lab"]
    rates = []
    for name, (scene,n) in zip(names, SCENE_PAIRS.items()):
        l,r = np.sum([row for k,row in scores.items() if k[0]==scene],axis=0)*100/(6*n)
        rates.append((r-l,l,r,name,n))
    print("mean scene gain", np.mean([v[0] for v in rates]))
    fig = plt.figure(figsize=(6.97, 2.62))
    ax = fig.add_axes([.143,.212,.292,.628])
    fig.text(.008,.927,"(a)   On-time success by scene",weight="bold",size=9)
    fig.text(.567,.927,"(b)   Successes per scan pair",weight="bold",size=9)
    for x in [20,30,40,50,60,70]:
        ax.axvline(x,color=GREY,lw=.55,zorder=0)
    for i,(diff,l,r,name,n) in enumerate(sorted(rates)):
        ax.plot([l,r],[i,i],lw=2,color="#91AEB7")
        ax.plot(l,i,"o",ms=4.5,color=ORANGE)
        ax.plot(r,i,"s",ms=4.5,color=BLUE)
        ax.text(72,i,f"+{diff:.1f}",va="center",weight="bold",size=7.5,color=BLUE)
        ax.text(18,i,f"{name}  ",ha="right",va="center",size=7.6)
    ax.set(xlim=(20,70),ylim=(-.5,6.5),xticks=np.arange(20,71,10),yticks=[])
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.tick_params(labelsize=7.1)
    ax.text(72,6.87,"Δ pp",size=7.1,color=SLATE)
    for x,style,col,lab in [(.085,"o",ORANGE,"Mutual RANSAC"),(.305,"s",BLUE,"Split shortlist")]:
        fig.add_artist(plt.Line2D([x],[.051],transform=fig.transFigure,marker=style,color=col,ms=4.3))
        fig.text(x+.015,.037,lab,size=7.6)
    ax = fig.add_axes([.653,.212,.315,.628])
    for (y,x), value in np.ndenumerate(mat):
        base = BLUE if y>x else ORANGE if x>y else SLATE
        strength = .05 + .93*(np.log1p(value)/np.log1p(mat.max()))**.85
        color = 1 - (1-np.array(mpl.colors.to_rgb(base))) * strength
        ax.add_patch(plt.Rectangle((x-.5,y-.5),1,1,facecolor=color,edgecolor="white",lw=1))
        if value:
            text(ax,x,y,str(value),7.3,"white" if strength>.71 else INK,True)
    ax.set(xlim=(-.5,6.5),ylim=(-.5,6.5),xticks=range(7),yticks=range(7))
    ax.tick_params(labelsize=7.4)
    ax.set_ylabel("Split shortlist",color=BLUE,weight="bold")
    ax.set_xlabel("Mutual RANSAC",color=ORANGE,weight="bold")
    save(fig, "paired")


def fixed():
    with (HERE/"fixed_work.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len({(r["scene"],r["source"],r["target"],r["seed"]) for r in rows}) == len(rows) == 3768
    for key in list(rows[0])[4:]:
        print(key, sum(int(r[key]) for r in rows))
    for a,b in (("unscreened_forward","three_forward"),("twelve_refit","split_refit"),
                ("split_ranked","split_refit"),("three_oracle","twelve_oracle")):
        print(a,b,Counter((r[a],r[b]) for r in rows))


if __name__ == "__main__":
    witness()
    workflow()
    paired()
    fixed()
