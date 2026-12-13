"""Assemble and reproduce the seven-method, five-budget SDF comparison on 13 shapes."""
import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PHASE = ROOT.parent
PREVIOUS = PHASE / "budget_sweep/neural"
sys.path[:0] = [str(ROOT), str(PHASE)]
from report_plots import BUDGETS, STYLE, panels
from plot_comparison import SHAPE_NAMES

KEY = ["shape", "k", "method", "seed"]
METRICS = ["mae", "mse", "near_mae", "uniform_mae"]
ORIGINAL_CHECKSUM = "00fb0227a8d0e69782830ec7cf6a3509aa6f9e1ea5a20faa75d02e9161f88dfd"
EXTRA = {"kmedoids", "curvature", "dpp"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_table(path):
    return pd.read_csv(path, dtype={"shape":str}, float_precision="round_trip")


def save_table(data, path):
    temp = path.with_suffix(".csv.tmp")
    data.to_csv(temp, index=False)
    temp.replace(path)


def save_json(data, path):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def archived_mse(old):
    """Recover an original metric for each fit directly from the hash-verified old archives."""
    models = PREVIOUS / "models"
    checksums = json.loads((models/"checksums.json").read_text())
    require(checksums["index.csv"] == digest(models/"index.csv"), "Original model index changed")
    index = read_table(models/"index.csv")
    ma = old.set_index(KEY).mae
    scores = []
    for name, group in index.groupby("archive"):
        path = models/name
        require(digest(path)==checksums[name],f"Original archive changed: {name}")
        with zipfile.ZipFile(path) as archive:
            for row in group.itertuples(index=False):
                key=(row.shape,row.k,row.method,row.seed)
                raw=archive.read(row.member_prefix+"/metrics.json")
                require(sha256(raw).hexdigest()==row.metrics_sha256,"Original archived metrics changed")
                test=json.loads(raw)["test"]
                require(abs(test["mae"]-ma.loc[key])<=1e-6,"Historical checkpoint differs from its accepted score")
                scores.append(dict(zip(KEY,key),mse=test["mse"],checkpoint_sha256=row.checkpoint_sha256))
    result=old.merge(pd.DataFrame(scores),on=KEY,how="inner",validate="one_to_one")
    require(len(result)==260,"Missing an original checkpoint")
    return result


def collect():
    original_path=PREVIOUS/"final_runs.csv"
    require(digest(original_path)==ORIGINAL_CHECKSUM,"Reference 260-model result changed")
    old=archived_mse(read_table(original_path))
    root=ROOT/"extension_training"
    receipt=json.loads((root/"checks.json").read_text())
    verified_path=root/"verified_runs.csv"
    require(receipt["cells"]==195 and receipt["csv_sha256"]==digest(verified_path),"Unverified extension ledger")
    extra=read_table(verified_path)
    require(len(extra)==195 and set(extra.method)==EXTRA and set(extra.training_device)=={"Apple M4"},
            "Unexpected extension protocol or origin")
    for field in ("max_test_delta","validation_delta"):
        require(np.isfinite(extra[field]).all() and (extra[field].abs()<=1e-6).all(),"Restored metric mismatch")
    new_mse=[]
    for row in extra.itertuples(index=False):
        folder=root/row.fit_path
        rec=json.loads((folder/"metrics.json").read_text())
        require(rec["checkpoint_sha256"]==row.checkpoint_sha256 and rec["history_sha256"]==row.history_sha256,
                f"Wrong returned artifact: {row.fit_path}")
        test=rec["test"]
        require(abs(test["mae"]-row.mae)<=1e-6, f"Reconfirmed held-out error differs: {row.fit_path}")
        new_mse.append(test["mse"])
    extra["mse"]=new_mse
    extra["shape_name"]=extra["shape"].map(SHAPE_NAMES)
    extra["assignment"]="guide_extension"
    extra["training_machine"]=extra.training_device
    extra["evaluation_machine"]="Apple M4"
    columns=["shape","shape_name","k","method","seed","epochs","source","assignment",
             "training_backend","training_machine","evaluation_machine",*METRICS,"checkpoint_sha256"]
    frame=pd.concat([old[columns],extra[columns]],ignore_index=True)
    shape_order={s:i for i,s in enumerate(SHAPE_NAMES)}
    method_order={m:i for i,m in enumerate(STYLE)}
    frame=frame.assign(shape_order=frame["shape"].map(shape_order),method_order=frame.method.map(method_order))
    frame=frame.sort_values(["shape_order","k","method_order"]).drop(columns=["shape_order","method_order"])
    return frame,receipt


def validate(frame):
    cells=set(frame[KEY].itertuples(index=False,name=None))
    require(cells==set(itertools.product(SHAPE_NAMES,BUDGETS,STYLE,[42])) and len(frame)==455,
            "Expected 455 unique shape-budget-method configurations at seed 42")
    require(frame["shape"].map(SHAPE_NAMES).equals(frame.shape_name),"Incorrect Table 1 names")
    require((frame.epochs==100).all() and (frame.training_backend=="mps").all(),"Inconsistent protocol")
    require(np.isfinite(frame[METRICS]).all().all() and (frame[METRICS]>0).all().all(),"Invalid error")
    require((frame.mse>=frame.mae**2-1e-12).all(),"Test MSE cannot be below squared test MAE")
    require(frame.checkpoint_sha256.str.fullmatch(r"[0-9a-f]{64}").all(),"Missing checkpoint fingerprint")
    require(frame.training_machine.value_counts().to_dict()=={"Apple M4":368,"Apple M5":87} and
            set(frame.evaluation_machine)=={"Apple M4"},"Hardware sources differ")
    require(len(frame[frame.method.isin(EXTRA)])==195 and (frame.loc[frame.method.isin(EXTRA),"source"]=="extension_training").all(),
            "Unexpected training source")


def summarize(frame):
    mean=frame.groupby(["k","method"],sort=False).agg(shapes=("shape","nunique"),**{m:(m,"mean") for m in METRICS})
    order=pd.MultiIndex.from_product([BUDGETS,STYLE],names=["k","method"])
    means=mean.loc[order]
    changes=[]
    for k in BUDGETS:
        subset=frame[frame.k==k]
        for metric in METRICS:
            wide=subset.pivot(index="shape",columns="method",values=metric)
            for method,reference in itertools.permutations(STYLE,2):
                relative=100*(wide[method]/wide[reference]-1)
                changes.append(dict(k=k,metric=metric,method=method,reference=reference,shapes=len(wide),
                                    mean_shape_change_pct=relative.mean()))
    return means,pd.DataFrame(changes)


def output_md(frame,means,changes,receipt):
    lines=["# 七种锚点采样方法的训练结果","","13 个形状、7 个采样器、5 档 K、种子 42、每个模型 100 轮。"
           "原四法 260 个配置与三法新增 195 个配置共 455 个唯一配置。按独立验证集 MAE 最低的轮次选择权重，"
           "在每形状相同的 8,192 个测试查询上评估。形状的权重相同。","","## 完整网络的测试 MAE", "",
           "表值单位为 $10^{-3}$，越低越好。","", "|K|"+"|".join(v[0] for v in STYLE.values())+"|",
           "|---:|"+"---:|"*len(STYLE)]
    for k in BUDGETS:
        lines.append(f"|{k}|"+"|".join(f"{1000*means.loc[(k,m),'mae']:.4f}" for m in STYLE)+"|")
    fps=changes[(changes.metric=="mae")&(changes.method=="fps")].pivot(index="k",columns="reference",values="mean_shape_change_pct")
    baseline=[m for m in STYLE if m!="fps"]
    lines+=["","## FPS 在每个形状内相对其他方法的误差变化", "",
            "每个形状计算 $100(\\mathrm{MAE}_{FPS}/\\mathrm{MAE}_{对照}-1)$，再对 13 个形状求均值。负值表示 FPS 误差较低。",
            "", "|K|"+"|".join(STYLE[m][0] for m in baseline)+"|","|---:|"+"---:|"*len(baseline)]
    for k in BUDGETS:
        lines.append(f"|{k}|"+"|".join(f"{fps.loc[k,m]:+.1f}%" for m in baseline)+"|")
    blocks=frame[(frame["shape"]=="100028") & (frame.k==128)].set_index("method").mae
    controls=("random","d2","poisson")
    block_change=[100*(blocks["fps"]/blocks[m]-1) for m in controls]
    lines+=["", "## 可以支持的结论","",
            "在 30 个采样种子平均后，FPS 在全部 65 个形状与预算配对上的最大探针空隙都低于均匀无放回抽样。"
            "在七种方法中，K=32 的平均最大空隙以泊松圆盘最低，K=64 至 512 的其余四档均以 FPS 最低。",
            f"在 K=32、64、128、256、512，FPS 的训练后 MAE 相对随机依次为 "
            + "、".join(f"{fps.loc[k,'random']:+.1f}%" for k in BUDGETS)
            + "。预算和形状影响训练误差，单个训练种子无法估计跨训练种子的波动或确立总体排名。"
            "在 K=128，原四种方法的 13 形状均值接近，单训练种子下无法可靠区分这四种方法。"
            "以各形状内相对变化的平均计，FPS 相对随机、D² 和泊松圆盘依次为 "
            + "、".join(f"{fps.loc[128,m]:+.1f}%" for m in controls)
            + "。单看 Three blocks（形状 100028），K=128 时 FPS 的 MAE 相对这三种方法依次为 "
            + "、".join(f"{change:+.1f}%" for change in block_change)
            + "。此前在该形状比较的 3 个种子 × 3 档 K 共 9 对训练也均为随机 MAE 较低。",
            "", "## 验收与数据来源","",
            f"Apple M4 完成 368 项，Apple M5 完成 87 项，所有配置使用 MPS；在 M4 上核对测试指标。"
            f"三种新增方法的 195 个最佳权重均已重新载入，验证集和测试集的最大复算差分别为 "
            f"{receipt['extension_max_val_delta']:.3g} 和 {receipt['extension_max_test_delta']:.3g}。",
            "模型间的速度受 K、芯片与计算负载影响。团队性能比较使用同机测量的 timing.csv。"
            "归档的逐采样器 MAE、MSE 和分区 MAE 覆盖 455 项。已有三种子薄片切面、Chamfer 和 IoU 继续用于分析形状细节。",
            "", "[七法覆盖与已训练误差图](../seven_sampler_budgets.pdf) · [逐模型记录](final_runs.csv) · "
            "[35行均值](method_means.csv) · [成对相对变化](paired_changes.csv) · [455项权重索引](../model_index.csv) · "
            "[独立几何指标](../geometry/README.md)", ""]
    (ROOT/"neural/results.md").write_text("\n".join(lines),encoding="utf-8")


def paper_copy(frame, means, changes, evidence_commit):
    at128 = changes[(changes.method=="fps") & (changes.metric=="mae") & (changes.k==128)].set_index("reference")
    random = changes[(changes.method=="fps") & (changes.reference=="random") & (changes.metric=="mae")].set_index("k")
    def tex_pct(value, signed=True):
        return (f"{value:+.1f}" if signed else f"{value:.1f}") + r"\%"
    terms = [tex_pct(random.loc[k, "mean_shape_change_pct"]) for k in BUDGETS]
    change = {m: 100*(means.loc[(512,m),"mae"]/means.loc[(32,m),"mae"]-1) for m in STYLE}
    if max(change.values()) < 0:
        trend = ("Raising the budget from 32 to 512 reduced mean test MAE for every method, by "
                 + tex_pct(-max(change.values()),False)+" to "+tex_pct(-min(change.values()),False)+".")
    else:
        trend = ("From 32 to 512 anchors, the seven relative changes in mean MAE ranged from "
                 + tex_pct(min(change.values()))+" to "+tex_pct(max(change.values()))+".")
    new_pcts = [tex_pct(at128.loc[m,"mean_shape_change_pct"]) for m in ("kmedoids","curvature","dpp")]
    original=("random","d2","poisson")
    at128_means=[1000*means.loc[(128,m),"mae"] for m in (*original,"fps")]
    blocks=frame[(frame["shape"]=="100028") & (frame.k==128)].set_index("method").mae
    require(len(blocks)==len(STYLE),"Three blocks is missing a sampler")
    block_pcts=[tex_pct(100*(blocks["fps"]/blocks[m]-1),False) for m in original]
    orig_pcts=[tex_pct(at128.loc[m,"mean_shape_change_pct"]) for m in original]
    replacements = {"K_BUDGET_CHANGE": trend,
                    "ORIGINAL_TRAIN_TEX": (f"At $K=128$, the four original samplers had similar mean errors "
                                           f"(${min(at128_means):.3f}$ to ${max(at128_means):.3f}$ in units of "
                                           r"$10^{-3}$). The within-object changes for FPS averaged "
                                           + ", ".join(orig_pcts[:-1])+" and "+orig_pcts[-1]
                                           + " versus uniform random, $D^2$ and Poisson-disk, respectively."),
                    "BLOCKS_TEX": ("On Three blocks (object 100028), FPS had "
                                   + ", ".join(block_pcts[:-1])+" and "+block_pcts[-1]
                                   + " higher test MAE than uniform random, $D^2$ and Poisson-disk at $K=128$, respectively."),
                    "RANDOM_PCTS_TEX": ", ".join(terms[:-1])+", and "+terms[-1],
                    "NEW_TRAIN_RANGE_TEX": ("At $K=128$, the corresponding FPS changes relative to "
                                              "$k$-medoids, curvature-weighted sampling and the spatial $k$-DPP were "
                                              + ", ".join(new_pcts[:-1])+" and "+new_pcts[-1]+".")}
    tex=(ROOT/"report_section7samplers_template.tex").read_text(encoding="utf-8")
    for name,value in replacements.items():
        token="[["+name+"]]"
        require(token in tex,f"Missing report token {name}")
        tex=tex.replace(token,value)
    require("[[" not in tex,"Unreplaced report fields")
    (ROOT/"report_section7samplers.tex").write_text(tex,encoding="utf-8")
    copy=(ROOT/"section6_template.md").read_text(encoding="utf-8")
    link="[seven-method model and training index](model_index.csv)"
    if evidence_commit:
        require(re.fullmatch(r"[0-9a-f]{40}",evidence_commit),"Supply the full immutable commit SHA")
        link=f"[seven-method evidence commit `{evidence_commit[:12]}`](https://github.com/tonychengcjh/project2-moe-sdf/commit/{evidence_commit})"
    copy=copy.replace("[[EVIDENCE_LINK]]",link)
    require("[[" not in copy,"Unreplaced editorial fields")
    (ROOT/"section6_for_alex.md").write_text(copy,encoding="utf-8")



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-ledger",action="store_true",help="Recreate tables, figures and report from published ledger")
    p.add_argument("--evidence-commit",help="Optional immutable commit containing the seven-method results")
    args=p.parse_args()
    out=ROOT/"neural"
    out.mkdir(exist_ok=True)
    ledger=out/"final_runs.csv"
    if args.from_ledger:
        receipt=json.loads((out/"checks.json").read_text())
        require(digest(ledger)==receipt["final_ledger_sha256"],"Final checked ledger changed")
        data=read_table(ledger)
    else:
        data,extension=collect()
        validate(data)
        save_table(data,ledger)
        receipt=dict(cells=len(data),training_seed=42,epochs_per_model=100,
                     source_counts=data.source.value_counts().to_dict(),
                     training_machine_counts=data.training_machine.value_counts().to_dict(),
                     previous_260_sha256=ORIGINAL_CHECKSUM,
                     extension_195_sha256=extension["csv_sha256"],extension_max_test_delta=extension["max_test_difference"],
                     extension_max_val_delta=extension["max_validation_difference"],final_ledger_sha256=digest(ledger))
        save_json(receipt,out/"checks.json")
    validate(data)
    means,changes=summarize(data)
    save_table(means.reset_index(),out/"method_means.csv")
    save_table(changes,out/"paired_changes.csv")
    geo=read_table(ROOT/"geometry/summary.csv").set_index(["k","method"])
    panels(ROOT/"seven_sampler_budgets.pdf",[(geo,"probe_max",1,"A   Surface coverage","Maximum probe-to-anchor distance"),
                                       (means,"mae",1000,"B   Held-out SDF accuracy","Test MAE (×10⁻³)")])
    output_md(data,means,changes,receipt)
    paper_copy(data,means,changes,args.evidence_commit)
    print(f"Verified {len(data)} fitted models, {len(means)} balanced means and {len(changes)} paired comparisons.")


if __name__=="__main__":
    main()
