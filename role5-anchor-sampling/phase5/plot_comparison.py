"""Plot paired improvements in the two primary endpoints from the measured cohorts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd


METHODS = ["random", "d2", "poisson"]
LABELS = ["Uniform random", "D² sampling", "Poisson disk*"]


def differences(paired):
    return pd.DataFrame({m: 100 * (1-paired["fps"]/paired[m]) for m in METHODS})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path(__file__).parent)
    base = p.parse_args().results
    geo = pd.read_csv(base/"geometry_shape_means.csv")
    fitted = pd.read_csv(base/"neural/runs.csv", dtype={"shape":str})
    geo["shape"] = geo["shape"].str.split("_").str[1]
    geo = geo.pivot(index="shape", columns="method", values="probe_max")
    fit = fitted.pivot(index="shape", columns="method", values="mae")
    if set(geo.index) != set(fit.index):
        raise ValueError("Geometry and network comparisons have different measured shape sets")
    order = sorted(geo.index, key=lambda x: (not x.isnumeric(), int(x) if x.isnumeric() else x))
    names = {"a1017765200c668c6ecd5ddc73f570a8":"ShapeNet airplane",
             "f672eccfe1739e962dcf15e1dea29cf0":"ShapeNet lamp"}
    mats = [differences(x.loc[order]) for x in (geo, fit)]
    values = np.stack([x.to_numpy() for x in mats])
    lim = max(5, np.ceil(np.abs(values).max()/5)*5)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, .32*len(order)+2.35), sharey=True)
    fig.subplots_adjust(left=.18, right=.98, bottom=.16, top=.80, wspace=.17)
    for ax, matrix, title in zip(axes, mats, ["Maximum surface gap · 30 seeds",
                                               "Trained SDF test MAE · seed 42"]):
        ax.imshow(matrix, cmap="BrBG", norm=norm, aspect="auto")
        ax.set_xticks(range(3), LABELS, fontsize=9)
        ax.set_yticks(range(len(order)), [names.get(x,x) for x in order], fontsize=9)
        ax.set_title(title, fontsize=11, pad=8)
        for row in range(len(order)):
            for col in range(3):
                value = matrix.iloc[row,col]
                ax.text(col,row,f"{value:+.1f}",ha="center",va="center",fontsize=9,
                        color="white" if abs(value)/lim>.62 else "#101010")
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("FPS improvement relative to each comparator (%)", y=.96, fontsize=15)
    fig.text(.5,.88,"128 anchors per method. Positive values favor FPS.",ha="center",fontsize=10)
    fig.text(.18,.048,"* Fixed-count, random-priority radius exclusion on surface candidates.", fontsize=9)
    fig.savefig(base/"method_comparison.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
