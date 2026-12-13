"""Aggregate all eleven matched seed-42 fits, using archived observations for four."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def read_fits(directory, archives):
    records = []
    for phase in (1, 2):
        with zipfile.ZipFile(archives / f"phase{phase}-records.zip") as archive:
            for path in archive.namelist():
                if not path.endswith("/metrics.json") or "_K128_s42_" not in path:
                    continue
                if phase == 2 and "/auto/" not in path:
                    continue
                record = json.loads(archive.read(path))
                history = json.loads(archive.read(path.replace("metrics.json", "history.json")))
                weights = archive.read(path.replace("metrics.json", "best.pt"))
                records.append((f"phase{phase}", record, history, weights))
    for path in sorted((directory / "fits").glob("*/metrics.json")):
        weights = path.with_name("best.pt")
        # Weights remain local. The published digest and metrics suffice to rebuild the summary.
        record = json.loads(path.read_text())
        history = json.loads(path.with_name("history.json").read_text())
        records.append(("phase4", record, history, weights.read_bytes() if weights.exists() else None))
    rows = []
    manifests = {}
    for phase, record, history, weights in records:
        config = record["config"]
        assert config["seed"] == 42 and config["experts"] == 128 and config["distance_modulation"]
        assert config["epochs"] == len(history["epoch"]) == 100 and config.get("sigma_init") is None
        assert np.isclose(history["best_val_mae"], min(history["val_mae"]))
        assert np.isclose(history["best_val_mae"], record["val_mae"])
        assert history["best_epoch"] == record["best_epoch"]
        shape = str(record["shape_id"])
        common = {k:v for k,v in config.items() if k != "anchor_sampling"}
        if shape in manifests:
            assert manifests[shape] == (record["dataset_version"], common)
        manifests[shape] = (record["dataset_version"], common)
        method = config["anchor_sampling"]
        rows.append(dict(shape=shape, method=method, source=phase, seed=42, k=128,
                         mae=record["test"]["mae"], near_mae=record["test"]["mae_near"],
                         uniform_mae=record["test"]["mae_uniform"], sigma_init=record["sigma_init"],
                         val_mae=record["val_mae"], best_epoch=record["best_epoch"],
                         train_seconds=record["train_seconds"]))
        if weights is not None:
            digest = hashlib.sha256(weights).hexdigest()
            if phase == "phase4":
                digest_file = directory/"fits"/f"{shape}_K128_s42_{method}"/"checkpoint.sha256"
                if digest_file.exists():
                    assert digest_file.read_text().strip() == digest
                else:
                    digest_file.write_text(digest+"\n")
    runs = pd.DataFrame(rows)
    assert len(runs) == 22
    assert runs["shape"].nunique() == 11 and not runs.duplicated(["shape", "method"]).any()
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--archives", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    runs = read_fits(out, args.archives)
    runs.to_csv(out/"neural_runs.csv", index=False)
    pairs = runs.pivot(index="shape", columns="method", values=["mae", "near_mae", "uniform_mae"])
    pairs.columns = ["_".join(x) for x in pairs.columns]
    pairs = pairs.reset_index()
    for metric in ("mae", "near_mae", "uniform_mae"):
        pairs[metric+"_reduction_pct"] = 100*(1-pairs[metric+"_fps"]/pairs[metric+"_random"])
    pairs.to_csv(out/"neural_pairs.csv", index=False)
    geo = pd.read_csv(out/"by_shape.csv").query("k == 128 and metric == 'probe_max'").copy()
    geo["shape"] = geo["shape"].str.split("_").str[1]
    both = pairs.merge(geo[["shape", "reduction_pct"]], on="shape", validate="one_to_one")
    assert len(both) == 11
    both = both.sort_values("reduction_pct")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.7), sharey=True, constrained_layout=True)
    for ax, col, title in zip(axes, ["reduction_pct", "mae_reduction_pct"],
                              ["Surface-probe radius · 30 seeds", "Trained SDF test MAE · seed 42"]):
        values = both[col]
        ax.barh(both["shape"], values, color=["#216C80" if x>0 else "#B46244" for x in values])
        ax.axvline(0, color="#555555", lw=.7)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Reduction relative to random (%)")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Thingi10K shape ID")
    fig.suptitle("FPS versus uniform random sampling at 128 anchors")
    fig.savefig(out/"coverage_and_test_mae.pdf")
    plt.close(fig)
    new = runs[runs.source == "phase4"]["shape"].unique()
    for label, df in (("all", pairs), ("additional", pairs[pairs["shape"].isin(new)])):
        for metric in ("mae", "near_mae", "uniform_mae"):
            r, f = df[metric+"_random"].mean(), df[metric+"_fps"].mean()
            print(label, metric, len(df), int((df[metric+"_reduction_pct"]>0).sum()),
                  f"random={r:.7f} fps={f:.7f} reduction={100*(1-f/r):.3f}%")


if __name__ == "__main__":
    main()
