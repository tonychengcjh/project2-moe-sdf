"""Secondary budget-efficiency comparison of both adjacent budget pairs."""
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    obs = pd.read_csv(out/"observations.csv")
    results = []
    for budget in (64, 128):
        group = obs[((obs.method=="fps") & (obs.k==budget)) |
                    ((obs.method=="random") & (obs.k==2*budget))]
        for metric in ("probe_max", "probe_p95", "probe_mean", "plane_near_mae"):
            mat = group.pivot(index=["shape","seed"], columns="method", values=metric)
            assert not mat.isna().any().any() and len(mat)==330
            for name, vals in mat.groupby(level="shape"):
                r,f=vals["random"],vals["fps"]
                results.append(dict(shape=name, fps_k=budget, random_k=2*budget,
                                    metric=metric, random=r.mean(), fps=f.mean(),
                                    reduction_pct=100*(1-f.mean()/r.mean()),
                                    fps_wins=int((f<r).sum()), pairs=len(r)))
    shapes = pd.DataFrame(results)
    shapes.to_csv(out/"half_budget_by_shape.csv", index=False)
    overall=shapes.groupby(["fps_k","random_k","metric"]).agg(
        random=("random","mean"), fps=("fps","mean"),
        shape_wins=("reduction_pct",lambda s:int((s>0).sum())), shapes=("shape","size"),
        seed_wins=("fps_wins","sum"), pairs=("pairs","sum")).reset_index()
    overall["reduction_pct"]=100*(1-overall.fps/overall.random)
    overall.to_csv(out/"half_budget.csv",index=False)
    print(overall.to_string(index=False))


if __name__=="__main__":
    main()
