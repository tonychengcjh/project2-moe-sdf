"""Summarize the three new and four existing surface-sampling experiments."""
from pathlib import Path
import json
import sys

import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from report_plots import BUDGETS, STYLE, panels


def main():
    totals=pd.read_csv(ROOT/"summary.csv").set_index(["k","method"])
    sh=pd.read_csv(ROOT/"shape_means.csv")
    pairs=pd.read_csv(ROOT/"paired_changes.csv")
    checks=json.loads((ROOT/"checks.json").read_text())
    independent=json.loads((ROOT/"independent_replay.json").read_text())
    assert checks["total_rows"]==13650 and independent["cell_count"]==195
    panels(ROOT/"geometry_by_k.pdf",[
        (totals,"probe_max",1,"A   Surface coverage","Maximum probe-to-anchor distance"),
        (totals,"plane_test_mae",1,"B   Before training","Nearest-plane test MAE")])
    titles=[STYLE[m][0] for m in STYLE]
    def table(metric):
        out=["|K|"+"|".join(titles)+"|","|---:|"+"---:|"*len(STYLE)]
        for k in BUDGETS:
            out.append(f"|{k}|"+ "|".join(f"{totals.loc[(k,m),metric]:.4f}" for m in STYLE)+"|")
        return out
    def best_by_k(metric):
        return [STYLE[totals.xs(k,level="k")[metric].idxmin()][0] for k in BUDGETS]
    random=pairs[(pairs.metric=="probe_max") & (pairs.reference=="random")]
    assert list(random.sort_values("k").fps_smaller_shapes)==[13]*5
    pct=-random.ratio_of_shape_means_pct_change
    ranks=[]
    for k in BUDGETS:
        w=sh[sh.k==k].pivot(index="shape",columns="method",values="probe_max")
        ranks.append(int(w.idxmin(axis=1).eq("fps").sum()))
    plane=pairs[(pairs.k==128) & (pairs.metric=="plane_test_mae")].set_index("reference")
    radius,plane_min=best_by_k("probe_max"),best_by_k("plane_test_mae")
    lines=["# 七种采样方法的覆盖与训练前误差","",
           f"在五档 K 上，FPS 的最大探针空隙都小于固定候选池内的均匀随机法（13 个形状 × 5 档，共 65/65 组；每组先取 30 个采样种子的均值）。"
           f"相对随机，FPS 使逐档跨形状平均半径缩小 {pct.min():.1f}%–{pct.max():.1f}%。",
           f"按 K=32、64、128、256、512 排列，七法中的最低平均半径依次由 {'、'.join(radius)} 取得。"
           f"逐个形状取七种方法中的最小值，FPS 各档获得最小值的形状数依次为 {', '.join(map(str,ranks))}（每档 13 个）。",
           "", "## 最坏空隙", "",
           "每个形状固定 4,096 个候选点，共用 16,384 个面积均匀独立表面探针。每次选点后记录探针到最近锚点距离的最大值。"
           "下表先在各形状对种子 100–129 取平均，再对 13 个形状等权平均。", "", *table("probe_max"),
           "", "## 训练前平面近似", "",
           "为每个保留的查询点找到最近锚点，以该锚点的有向切平面近似 SDF，随后与真实 SDF 比较。"
           f"五档最低平均测试 MAE 依次来自 {'、'.join(plane_min)}。", "", *table("plane_test_mae"), "",
           "在 K=128，对每个形状先算 FPS 相对对照的测试 MAE 百分比变化，再对 13 个形状平均。", "",
           "|对照|FPS 相对变化|","|---|---:|"]
    lines.extend(f"|{STYLE[m][0]}|{plane.loc[m,'mean_shape_pct_change']:+.1f}%|" for m in STYLE if m!="fps")
    lines+=["", "## 复核与复现","",
            f"共 13,650 行（13 × 7 × 5 × 30）。原四种方法的 7,800 行由已验证的原始表引入，原跨形状均值复核最大差为 {checks['max_original_mean_delta']:.3g}。"
            "新增 5,850 行复用同一候选池、网格、训练外探针、测试数据和近表面掩码。每次准备固定形状、方法、K，按种子独立抽点。"
            f"对种子 100 的全部 195 个新增配置另用穷举点对距离重放，锚点索引哈希一致，六个指标的最大绝对差为 {max(independent['max_abs_differences'].values()):.3g}。",
            "", "[比较图](geometry_by_k.pdf) · [原始观测](observations.csv) · [逐形状均值](shape_means.csv) · "
            "[逐方法汇总](summary.csv) · [两种相对变化口径](paired_changes.csv) · [独立复核](independent_replay.json)",
            "", "从角色 5 工作区执行，覆盖回归需要原四法测量表。","",
            "```sh","folder=第五阶段_多方法对照/guide_audit/geometry",
            ".venv/bin/python \"$folder/run_geometry.py\" --repo project2-moe-sdf --processed ../data/processed --workers 3",
            ".venv/bin/python \"$folder/verify_geometry.py\" --repo project2-moe-sdf --processed ../data/processed",
            ".venv/bin/python \"$folder/summarize_geometry.py\"","```",""]
    (ROOT/"README.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()
