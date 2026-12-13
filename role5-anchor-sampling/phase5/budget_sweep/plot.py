"""Draw publication-size coverage and untrained tangent-plane SDF error curves."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

STYLE = {
    "random": ("Uniform random","#686868","o","--"),
    "d2": ("k-means++ D²","#CA741B","^","-."),
    "poisson": ("Poisson-disk sampling","#3566A3","s",":"),
    "fps": ("FPS","#15755D","D","-"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path(__file__).parent)
    out=parser.parse_args().dir
    table=pd.read_csv(out/"summary.csv")
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":9,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.15),sharex=True)
    for ax,metric,title,label in (
        (axes[0],"probe_max","Surface coverage","Maximum nearest-anchor distance"),
        (axes[1],"plane_test_mae","Tangent-plane SDF before training","Test mean absolute error"),
    ):
        for method,(name,color,marker,linestyle) in STYLE.items():
            rows=table[table.method==method].sort_values("k")
            ax.plot(rows.k,rows[metric],label=name,color=color,linestyle=linestyle,marker=marker,
                    linewidth=1.55, markersize=4.3,markerfacecolor="white",markeredgewidth=1.0)
        ax.set_xscale("log",base=2)
        ax.set_xticks([32,64,128,256,512],labels=["32","64","128","256","512"])
        ax.set_xlabel("Anchor budget, K")
        ax.set_ylabel(label)
        ax.set_title(title,fontsize=10)
        ax.set_ylim(0,None)
        ax.grid(axis="y",linewidth=.45,color="#D7D7D7")
        ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc="upper center",frameon=False,fontsize=8.5,
               handlelength=2.1,columnspacing=1.3)
    fig.subplots_adjust(left=.092,right=.984,top=.77,bottom=.17,wspace=.34)
    fig.savefig(out/"coverage_and_plane_by_k.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
