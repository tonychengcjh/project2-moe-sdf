# 角色 5 · 13 个形状的四方法比较

**结论。** 当目标是用固定数量的锚点控制表面上最大的无覆盖空隙，四种候选方法中，FPS 表现最好。每个形状先对 30 个采样种子取均值，在 11 个 Thingi10K 形状、ShapeNet 飞机和台灯上，FPS 的最大探针距离均最低。

## 固定 128 个锚点的最差覆盖

每个形状提供 4,096 个候选表面点及其法向量。每种方法选择 128 个锚点，用同一组独立面积加权表面探针计算到最近锚点的最大欧氏距离。每个形状先平均种子，再按形状等权。这里衡量的是探针集上的最坏距离，连续曲面仍可能出现更大的空隙。

|比较方法|对照半径|FPS 半径|FPS 降幅|FPS 形状胜数|FPS 单次配对胜数|换用 65,536 个探针后的降幅|
|---|---:|---:|---:|---:|---:|---:|
|均匀随机|0.231912|0.123830|46.60%|13/13|390/390|46.36%|
|k-means++ D²|0.174213|0.123830|28.92%|13/13|390/390|28.80%|
|离散泊松盘式|0.126839|0.123830|2.37%|13/13|263/390|2.53%|

**锚点数减半时。** 用 128 个 FPS 锚点对比 256 个对照锚点，按所有形状等权汇总，最大空隙相对随机法、D²、泊松盘式的降幅依次为 +27.54%、+2.56%、-30.90%。在这个预算比较中，泊松盘式用更多锚点取得了更小的最大空隙。[所有预算和指标](half_budget_report.md)

泊松盘式与 FPS 的差距最小。平均探针距离为泊松盘式 0.059843、FPS 0.060309，前者更低。因此可把 FPS 的优势具体表述为控制最差覆盖；均值、尾部和最大值是不同目标。

## 完整模型的训练精度

每种方法与形状的组合使用同一训练、验证、测试划分，种子 42，100 轮，按验证 MAE 选定最佳权重。共比较 52 个 MoE，复用已复评的 22 个历史模型，新训 30 个。训练用了一个种子，下面的胜负按实测测试 MAE 大小判定。团队默认初始带宽随锚点间距变化，之后可学习。

|采样方法|13 形状平均测试 MAE|FPS 相对该方法的 MAE 降幅|FPS 胜 / 平 / 负|
|---|---:|---:|---:|
|FPS|0.003339|—|—|
|均匀随机|0.003369|+0.87%|6 / 0 / 7|
|k-means++ D²|0.003255|-2.59%|7 / 0 / 6|
|离散泊松盘式|0.003285|-1.66%|6 / 0 / 7|

四种方法中，k-means++ D² 的等权平均测试 MAE 最低（0.003255）。逐形状看，FPS 在 4/13 个形状上取得四种方法中的最低误差（含并列）。

**查询区域会改变排名。** 下表使用同一批权重，将保留测试集按已有区域标签拆分；正值表示 FPS 的平均 MAE 更低。

|对照方法|均匀空间查询的 FPS 降幅|近表面查询的 FPS 降幅|
|---|---:|---:|
|均匀随机|+8.48%|-5.86%|
|k-means++ D²|+0.67%|-5.23%|
|离散泊松盘式|+0.83%|-3.65%|

降幅为负时，说明对照方法的测试误差更低。两种 ShapeNet 模型也使用完整的 4,096 个候选锚点和测试集。

|正式 ShapeNet 模型|FPS MAE|随机 MAE|泊松盘式 MAE|D² MAE|
|---|---:|---:|---:|---:|
|ShapeNet 飞机|0.004737|0.004683|0.005204|0.004586|
|ShapeNet 台灯|0.005404|0.005249|0.005110|0.005425|

## 组群可直接使用的表述

角色 5 已完成全部 13 个形状的四方法对照。固定 128 个锚点，FPS 在每个形状上留下的最大覆盖空隙都最小，平均比随机法小 46.6%、比 D² 小 28.9%、比泊松盘式小 2.4%。训练 100 轮、固定种子 42 时，FPS 的测试 MAE 在 6/13 个形状上低于随机法。报告最有把握的结论是 FPS 能减少覆盖盲区，训练精度需按实际对照和形状解读。

## Paragraph for the final report

Across the 13 objects in the main benchmark, farthest-point sampling (FPS) achieved the lowest maximum surface-probe distance at 128 anchors on every object after averaging 30 sampling seeds. Relative to uniform random, k-means++ D² initialization and discrete Poisson-disk sampling, the reductions in the equally weighted mean radius were 46.6%, 28.9% and 2.4%, respectively. With half as many anchors, FPS also reduced the maximum probe distance by 27.5% relative to 256 random anchors. In matched 100-epoch fits at training seed 42, FPS had lower test MAE than random sampling on 6 of 13 objects (mean MAE 0.003339 versus 0.003369). The most consistent advantage of FPS was its control of the largest surface gaps.

## 文件与复现

- [本地复现步骤](复现步骤.md) · [数据核验](input_audit.json) · [几何方案](geometry_protocol.md) · [四种方法的选点实现](samplers.py) · [理论保证与四方法例子](理论比较.md)
- [几何报告与逐形状表](geometry_report.md) · [探针敏感性复核](probe_robustness_report.md)
- [13 形状的覆盖与训练误差图](method_comparison.pdf) · [训练方案与复现](neural/README.md) · [52 条训练结果](neural/runs.csv) · [逐对照汇总](neural/fps_comparisons.csv)
