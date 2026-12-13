"""Draw the coverage comparison in the order of the team's Table 1 data."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd


# Row order and labels from results/final/main_100ep.md and report Figure 3.
# Drop the parenthetical object ID from the first label for consistency.
SHAPE_NAMES = {
    "100028": "Three blocks",
    "101636": "Spherical-harmonic sphere",
    "278455": "Balloons",
    "255522": "Necklace rack",
    "789077": "Cuckoo clock",
    "101341": "Lightsaber part",
    "1336194": "Pocket PiGRRL case",
    "66479": "PCB vise",
    "509312": "Catalan wireframe polyhedron",
    "49208": "Snowflake ornament",
    "48495": "Star flake",
    "a1017765200c668c6ecd5ddc73f570a8": "ShapeNet airplane",
    "f672eccfe1739e962dcf15e1dea29cf0": "ShapeNet lamp",
}
COMPARATORS = {
    "random": "Uniform random",
    "d2": "k-means++ D²",
    "poisson": "Poisson-disk sampling",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path(__file__).parent)
    results = parser.parse_args().results
    means = pd.read_csv(results / "geometry_shape_means.csv")
    means["id"] = means["shape"].str.split("_").str[1]
    radius = means.pivot(index="id", columns="method", values="probe_max")
    if set(radius.index) != set(SHAPE_NAMES) or set(radius.columns) != {"fps", *COMPARATORS}:
        raise ValueError("Expected the 13 report shapes with all four sampling methods")
    radius = radius.loc[list(SHAPE_NAMES)]
    if not np.isfinite(radius.to_numpy()).all() or (radius <= 0).any().any():
        raise ValueError("The measured radii must be positive and finite")
    reductions = 100 * (1 - radius[list(COMPARATORS)].rdiv(radius["fps"], axis="index"))
    values = reductions.to_numpy()
    upper = max(5, 5*np.ceil(values.max()/5))
    lower = min(0, 5*np.floor(values.min()/5))
    norm = Normalize(lower, upper)
    cmap = plt.get_cmap("Blues")
    matplotlib.rcParams["pdf.fonttype"] = 42

    fig, ax = plt.subplots(figsize=(6.9, 4.75))
    fig.subplots_adjust(left=.337, right=.985, top=.811, bottom=.045)
    ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(COMPARATORS)), COMPARATORS.values(), fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(SHAPE_NAMES)), SHAPE_NAMES.values(), fontsize=9)
    ax.tick_params(axis="both", length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_yticks(np.arange(.5, len(SHAPE_NAMES), 1), minor=True)
    ax.set_xticks(np.arange(.5, len(COMPARATORS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=.8)
    ax.tick_params(which="minor", length=0)
    ax.axhline(10.5, color="#909ba7", linewidth=1)
    for row, column in np.ndindex(values.shape):
        value = values[row, column]
        red, green, blue, _ = cmap(norm(value))
        color = "white" if .2126*red + .7152*green + .0722*blue < .47 else "#102838"
        ax.text(column, row, f"{value:.1f}", ha="center", va="center", color=color, fontsize=9.5)

    fig.text(.025, .972, "Reduction in maximum surface gap with FPS (%)",
             fontsize=14, fontweight="semibold", va="top")
    fig.text(.025, .913, "128 anchors per method · 30 paired seeds per shape",
             fontsize=9.5, color="#344a58", va="top")
    fig.savefig(results / "method_comparison.pdf",
                metadata={"Title": "Reduction in maximum surface gap with FPS",
                          "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
