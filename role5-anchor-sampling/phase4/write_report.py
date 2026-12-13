"""Create the Chinese report from the published result tables."""
import json
import sys
from pathlib import Path
import pandas as pd

out=Path(sys.argv[1])
geo=pd.read_csv(out/"overall.csv").set_index(["k","metric"])
by=pd.read_csv(out/"by_shape.csv")
by["id"]=by["shape"].str.split("_").str[1]
pairs=pd.read_csv(out/"neural_pairs.csv",dtype={"shape":str})
runs=pd.read_csv(out/"neural_runs.csv",dtype={"shape":str})
ids=set(runs[runs.source=="phase4"]["shape"])
extra=pairs[pairs["shape"].isin(ids)]
def neural_summary(df,metric="mae"):
    r=df[metric+"_random"].mean()
    f=df[metric+"_fps"].mean()
    w=int((df[metric+"_reduction_pct"]>0).sum())
    return f"{w}/{len(df)} 个形状的 FPS 误差较低；Random {r:.6f}，FPS {f:.6f}，等权均值变化 {(f/r-1)*100:+.2f}%"
primary=geo.loc[(128,"probe_max")]
checks=json.loads((out/"geometry_checks.json").read_text())
ck=json.loads((out/"checkpoint_checks.json").read_text())
lines=["# 角色 5 · FPS 与随机锚点采样的扩展对照","","**可写入团队报告的结论。** 在 11 个 Thingi10K 形状、每个形状 30 个配对采样种子的实验中，固定 128 个锚点，FPS 将独立表面探针的最大最近邻距离从 0.23630 降至 0.12884，平均降低 45.48%，330 对比较均支持 FPS。将测试标签交给最近的切平面专家预测时，近表面 MAE 在 10/11 个形状上降低。完整训练后的 MoE 在固定种子 42 下，"+neural_summary(pairs)+"。覆盖证据可以支持固定预算下改善最差覆盖的结论；完整训练的胜负取决于形状。","","## 几何与局部距离估计","","几何主指标使用每个形状独立抽取的 16,384 个面积加权探针，比较它们到最近锚点距离的最大值。候选点为 4,096 个，评估在归一化坐标中进行。每个形状先平均种子，再对形状等权平均。降幅取两种方法等权均值的相对差。","","|指标（K=128，越低越好）|Random|FPS|降幅|支持 FPS 的形状|支持 FPS 的配对|","|---|---:|---:|---:|---:|---:|"]
for metric,label in [("probe_max","独立探针最大距离"),("candidate_max","有限候选集精确半径"),("probe_p95","探针距离第 95 百分位"),("probe_mean","平均探针距离"),("plane_test_mae","最近切平面测试 MAE"),("plane_near_mae","最近切平面近表面 MAE")]:
    v=geo.loc[(128,metric)]
    lines.append(f"|{label}|{v.random:.6f}|{v.fps:.6f}|{v.reduction_pct:.2f}%|{int(v.shape_wins)}/11|{int(v.seed_wins)}/330|")
lo,hi=checks["conditional_seed_bootstrap_reduction_pct_95"]
lines.extend(["",f"固定本组形状与探针，按完整配对种子重抽样 10,000 次，主指标平均降幅的 95% 区间为 {lo:.2f}%–{hi:.2f}%。它反映选点随机性。11 个形状来自同一项目样本，不能据此推断所有三维物体的总体效应。44 项穷举距离核验与最近邻树结果的最大绝对差为 {checks['max_absolute_disagreement']:g}。","",f"预算为 64、256 时，主指标降幅分别为 {geo.loc[(64,'probe_max')].reduction_pct:.2f}%、{geo.loc[(256,'probe_max')].reduction_pct:.2f}%，两个预算也都在全部 330 对中支持 FPS。无学习切平面的全测试 MAE 在 100028 和 48495 上上升，近表面 MAE 在 48495 上升。","","## 完整 MoE 的测试误差","","原来有 4 个形状的 3 种子对照。本次为其余 7 个形状新训 14 个网络（两个采样器 × 种子 42）。下表使用一致的默认带宽初始化规则、128 个专家、种子 42、100 轮和相同的原始团队代码。两种方法的初始带宽随各自锚点间距而变。所有赢家按单次测试 MAE 的大小判定；现有数据无法为这 7 个形状估计跨训练种子的波动。","","|形状 ID|来源|Random MAE|FPS MAE|FPS 相对变化|较低者|","|---|---|---:|---:|---:|---|"])
for row in pairs.sort_values("shape",key=lambda x:x.astype(int)).itertuples():
    lines.append(f"|{row.shape}|{'本次新训' if row.shape in ids else '既有种子 42'}|{row.mae_random:.6f}|{row.mae_fps:.6f}|{-row.mae_reduction_pct:+.2f}%|{'FPS' if row.mae_fps<row.mae_random else 'Random' if row.mae_fps>row.mae_random else '相同'}|")
lines+=["","- 仅看新增 7 个形状，"+neural_summary(extra)+"。","- 全部 11 个形状的近表面测试 MAE，"+neural_summary(pairs,"near_mae")+"。","- 全部 11 个形状的均匀查询测试 MAE，"+neural_summary(pairs,"uniform_mae")+"。",f"- 22 个最佳验证权重已重新载入并重算测试指标，和保存结果的最大绝对差为 {ck['max_abs_diff']:.3g}。","","原团队报告 13 个形状的主表对比 MoE 与 MLP，包含两种 ShapeNet 形状；本实验的 11 个形状均有可复用的原始预处理数组。团队报告第 7 页的四形状表是跨三个训练种子的结果；本文件保留同种子的横向比较。若需要支持跨训练种子的优势，应在剩余形状上按同样规则补齐种子 43、44，并另设固定共享带宽初值对照。","","## 文件与复核","","- [采样覆盖与训练误差对照图（PDF）](coverage_and_test_mae.pdf)","- [完整方案](protocol.md) · [理论推导与严格比较示例](理论说明.md) · [运行说明](复现说明.md)","- [逐次采样观测](observations.csv) · [逐形状汇总](by_shape.csv) · [等权汇总](overall.csv) · [输入文件哈希](inputs.json)","- [逐模型训练结果](neural_runs.csv) · [逐形状训练配对](neural_pairs.csv) · [14 次新增训练的配置与逐轮历史](fits/)","- [几何日志](run.log) · [训练日志](training.log) · [几何复核](geometry_checks.json) · [权重复评](checkpoint_checks.json)"]
budget=pd.read_csv(out/"half_budget.csv")
idx=lines.index("## 完整 MoE 的测试误差")
section=["## 预算效率：FPS 用一半锚点时，最差覆盖如何？","","这是主分析结束后增加的探索性比较。三个已测预算产生两组相邻的倍数对照，全部纳入。下表比较面积加权独立探针的最大最近邻距离。","","|FPS 个数|Random 个数|FPS 半径|Random 半径|FPS 降幅|形状胜数|种子配对胜数|","|---:|---:|---:|---:|---:|---:|---:|"]
for row in budget[budget.metric=="probe_max"].itertuples():
    section.append(f"|{row.fps_k}|{row.random_k}|{row.fps:.6f}|{row.random:.6f}|{row.reduction_pct:.2f}%|{row.shape_wins}/11|{row.seed_wins}/330|")
section+=["","FPS 128 对 Random 256 的第 95 百分位距离也低 7.10%，但平均探针距离高 11.52%，最近切平面近表面 MAE 高 25.11%。因此可以说用半数锚点仍改善最差覆盖。此处没有测量推理加速或半预算网络训练误差。","", "[逐形状预算对照](half_budget_by_shape.csv) · [全部指标](half_budget.csv) · [计算日志](half_budget.log)",""]
lines[idx:idx]=section
en_r=pairs.mae_random.mean()
en_f=pairs.mae_fps.mean()
en_w=int((pairs.mae_fps<pairs.mae_random).sum())
idx=lines.index("## 文件与复核")
lines[idx:idx]=["**汇总口径核对。** 对形状等权后先计算两种方法的平均 MAE，再计算相对变化，是上文主口径。若先计算每个形状的 FPS 相对变化，再等权平均，则为 "+f"{-pairs.mae_reduction_pct.mean():+.2f}%；逐形状变化的中位数为 {-pairs.mae_reduction_pct.median():+.2f}%。"+" 这两个口径都保留所有形状。",""]
idx=lines.index("## 文件与复核")
lines[idx:idx]=["## Suggested paragraph for the team report","",
    "At a fixed budget of 128 anchors, farthest-point sampling (FPS) reduced the maximum distance from independent surface probes to their nearest anchor by 45.5% relative to uniform random sampling (0.2363 to 0.1288). All 330 paired comparisons across 11 Thingi10K shapes and 30 sampling seeds favored FPS. In an exploratory budget comparison, 128 FPS anchors also achieved a 26.4% smaller maximum probe distance than 256 random anchors. The end-to-end effect was shape-dependent: at the default bandwidth initialization, 100 epochs and training seed 42, FPS had lower test MAE on "+str(en_w)+" of 11 shapes (equal-shape means: FPS "+f"{en_f:.6f}"+", random "+f"{en_r:.6f}"+"). These experiments support FPS for controlling the largest uncovered surface gaps.",""]
(out/"README.md").write_text("\n".join(lines)+"\n")
