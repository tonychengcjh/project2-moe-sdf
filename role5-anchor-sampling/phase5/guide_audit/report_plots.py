"""Publication figures for seven anchor-selection methods on both model and geometry outcomes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUDGETS = (32, 64, 128, 256, 512)
STYLE = {
    "random": ("Uniform random", "#555555", "o", "--"),
    "d2": ("k-means++ D²", "#AE6200", "^", "-."),
    "poisson": ("Poisson-disk sampling", "#4064A3", "s", ":"),
    "fps": ("FPS", "#006961", "D", "-"),
    "kmedoids": ("K-medoids", "#92194E", "P", (0,(5,2))),
    "curvature": ("Curvature-weighted", "#65852A", "X", (0,(3,1,1,1))),
    "dpp": ("Spatial block projection k-DPP", "#8059A4", "v", (0,(1,1,4,1))),
}


def panels(figpath, panel_inputs):
    """Draw two data tables with (k,method) MultiIndex, one column per metric."""
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":8.4,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(7.24,3.40))
    for ax,(table,metric,factor,title,ylabel) in zip(axes,panel_inputs):
        for m,(name,color,marker,line) in STYLE.items():
            vals=[factor*table.loc[(k,m),metric] for k in BUDGETS]
            ax.plot(BUDGETS,vals,color=color,marker=marker,linestyle=line,linewidth=1.65 if m=="fps" else 1.25,
                    markersize=3.8,markerfacecolor="white",markeredgewidth=.95,label=name,zorder=5 if m=="fps" else 2)
        ax.set_xscale("log",base=2)
        ax.set_xticks(BUDGETS,[str(k) for k in BUDGETS])
        ax.set(xlabel="Number of anchors (K)", ylabel=ylabel)
        ax.set_title(title,loc="left",fontsize=9,weight="bold",pad=6)
        ax.grid(axis="y",linewidth=.45,color="#DDDDDD")
        ax.set_axisbelow(True)
        ax.margins(x=.055,y=.11)
    handles,labels=axes[0].get_legend_handles_labels()
    # Arrange rows in sampler order. Matplotlib fills a multicolumn legend down each column.
    order=[0,4,1,5,2,6,3]
    fig.legend([handles[i] for i in order],[labels[i] for i in order],ncols=4,loc="upper center",
               bbox_to_anchor=(.515,.982),frameon=False,fontsize=7.35,handlelength=1.8,
               columnspacing=.95,handletextpad=.4)
    fig.subplots_adjust(left=.09,right=.986,bottom=.16,top=.727,wspace=.33)
    fig.savefig(figpath,metadata={"CreationDate":None})
    plt.close(fig)
