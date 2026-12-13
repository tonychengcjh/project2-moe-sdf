"""Verify the numeric claims of the typeset seven-sampler section from individual observations."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from statistics import fmean
from collections import defaultdict

from verify_fps_conclusion import cells, KS, METHODS


ROOT = Path(__file__).resolve().parent
ORIGINAL = ("random", "d2", "poisson")
EXTENSION = ("kmedoids", "curvature", "dpp")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def percentage(value, reference):
    return 100 * (value / reference - 1)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_pairs(path):
    results = {}
    for entry in rows(path):
        key = (int(entry["experts"]), int(entry["seed"]), entry["method"])
        require(entry["shape_id"] == "100028" and key not in results, "Invalid Three blocks source")
        results[key] = float(entry["test_mae"])
    pairs = tuple(itertools.product((64, 128, 256), (42, 43, 44)))
    require(len(results) == 18, "Expected 18 original Three blocks fits")
    return sum(results[k,s,"random"] < results[k,s,"fps"] for k,s in pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    projects = ROOT.parent.parent
    default = projects/"experiment-records/phase1-training_runs.csv"
    if not default.is_file():
        default = projects/"锚点采样对照实验/结果/数据/training_runs.csv"
    parser.add_argument("--phase1", type=Path, default=default, help="Original Three blocks 18-fit record")
    args = parser.parse_args()
    fitpath = ROOT/"neural/final_runs.csv"
    geopath = ROOT/"geometry/observations.csv"
    meshpath = ROOT/"uniform_iid_observations.csv"
    fragment = ROOT/"report_section7samplers.tex"
    figures = ROOT/"seven_sampler_budgets.pdf"
    actual = fragment.read_text(encoding="utf-8")
    def contains(phrase):
        require(phrase in actual, "Report numerical text differs: " + phrase)
    def percent(number, sign=True):
        return (f"{number:+.1f}" if sign else f"{number:.1f}") + r"\%"
    def list_final(v):
        return ", ".join(v[:-1]) + " and " + v[-1]

    gnames, geo = cells(geopath, ("probe_max","plane_test_mae"), range(100,130))
    names, fits = cells(fitpath, ("mae",), (42,), trained=True)
    require({name.split("_")[1] for name in gnames} == set(names), "Different mesh and training objects")
    def ranked(metric):
        return [min(METHODS, key=lambda m:fmean(geo[s,k,m][metric] for s in gnames)) for k in KS]
    gmeans = {(k,m):fmean(geo[s,k,m]["probe_max"] for s in gnames) for k,m in itertools.product(KS,METHODS)}
    fmeans = {(k,m):fmean(fits[s,k,m]["mae"] for s in names) for k,m in itertools.product(KS,METHODS)}
    winners = ranked("probe_max")
    planes = ranked("plane_test_mae")
    require(winners == ["poisson","fps","fps","fps","fps"] and planes == ["fps","fps","fps","fps","poisson"],
            "Budget-specific coverage or plane ranking changed")
    ncover = sum(geo[s,k,"fps"]["probe_max"] < geo[s,k,"random"]["probe_max"] for s,k in itertools.product(gnames,KS))
    mesh = defaultdict(dict)
    for entry in rows(meshpath):
        key = (entry["shape"], int(entry["k"]))
        seed = int(entry["seed"])
        require(seed not in mesh[key], "Duplicate mesh-IID draw")
        mesh[key][seed] = float(entry["fps_probe_max"])-float(entry["mesh_iid_probe_max"])
    require(set(mesh) == set(itertools.product(gnames,KS)) and all(set(v)==set(range(100,130)) for v in mesh.values()),
            "Incomplete mesh-IID comparison")
    mesh_lower = sum(fmean(v.values()) < 0 for v in mesh.values())
    require(ncover == mesh_lower == 65, "Incorrect shape-budget coverage counts")
    gaps = [-percentage(gmeans[128,"fps"],gmeans[128,m]) for m in ORIGINAL]
    for number, label in zip(gaps, (" relative to random", " relative to $D^2$", " relative to Poisson-disk")):
        contains(percent(number, False) + label)
    contains(f"{gmeans[32,'poisson']:.4f} versus {gmeans[32,'fps']:.4f}")
    contains("smallest mean gap of the seven methods at $K=64$ through 512")
    contains("lowest mean MAE at $K=32$ through 256")
    contains("all 65 pairs")
    protocol=json.loads((ROOT/"geometry/checks.json").read_text())
    require(protocol["total_rows"]==13650 and protocol["probe_count"]==16384 and len(protocol["seeds"])==30,
            "Mismatch in geometry protocol")
    contains("16,384 independent")
    contains("455 distinct")
    contains("seed 42, 100 epochs")
    def paired(k, method):
        return fmean(percentage(fits[s,k,"fps"]["mae"],fits[s,k,method]["mae"]) for s in names)
    rnd = [paired(k,"random") for k in KS]
    contains(", ".join(percent(v) for v in rnd[:-1])+", and "+percent(rnd[-1]))
    against_original=[paired(128,m) for m in ORIGINAL]
    against_new=[paired(128,m) for m in EXTENSION]
    blocks=[percentage(fits["100028",128,"fps"]["mae"],fits["100028",128,m]["mae"]) for m in ORIGINAL]
    contains(list_final([percent(v) for v in against_original]))
    contains(list_final([percent(v) for v in against_new]))
    contains(list_final([percent(v,False) for v in blocks]))
    subset = [1000*fmeans[128,m] for m in ("fps",*ORIGINAL)]
    contains(f"${min(subset):.3f}$ to ${max(subset):.3f}$")
    change = [percentage(fmeans[512,m],fmeans[32,m]) for m in METHODS]
    if max(change) < 0:
        contains(percent(-max(change),False)+" to "+percent(-min(change),False))
    else:
        contains(percent(min(change))+" to "+percent(max(change)))
    paired_count = source_pairs(args.phase1)
    require(paired_count==9, "Historical Three blocks paired comparison changed")
    contains("all nine seed--budget pairs")
    require(all(fmeans[k,"fps"] > min(fmeans[k,m] for m in METHODS) for k in KS),
            "Revisit the FPS mean test MAE claim")
    contains("no budget gave it the lowest mean test MAE")
    evidence = dict(training_models=len(fits), geometry_draws=13650, independent_mesh_draws=1950,
                    smaller_than_uniform_pool=ncover, smaller_than_iid_mesh=mesh_lower,
                    smallest_probe_by_budget=winners, smallest_plane_mae_by_budget=planes,
                    probe_relative_reductions_at_128=dict(zip(ORIGINAL,gaps)),
                    fps_vs_random_test_pct_by_budget=dict(zip(KS,rnd)),
                    fps_test_relative_pct_at_128=dict(zip((*ORIGINAL,*EXTENSION),against_original+against_new)),
                    three_blocks_test_relative_pct_at_128=dict(zip(ORIGINAL,blocks)),
                    three_blocks_earlier_lower_random_pairs=paired_count, change_K32_to_K512_pct=dict(zip(METHODS,change)),
                    source_sha256={p.name:digest(p) for p in [fitpath,geopath,meshpath,args.phase1,fragment,figures]})
    (ROOT/"neural/report_claims.json").write_text(json.dumps(evidence,indent=2,ensure_ascii=False)+"\n")
    print("Verified seven-method paper claims from raw records and the original 18 Three blocks fits.")


if __name__ == "__main__":
    main()
