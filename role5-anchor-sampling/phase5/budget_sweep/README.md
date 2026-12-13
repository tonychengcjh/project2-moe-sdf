# 锚点预算对几何覆盖和训练前切平面误差的影响

[报告插图（PDF）](coverage_and_plane_by_k.pdf) · [按预算和方法汇总](summary.csv) · [逐形状均值](shape_means.csv) · [逐种子观测](observations.csv)

测量完整的 5 个预算（32、64、128、256、512）、4 种采样方法及 13 个正式形状。每个形状使用 30 个选点种子（100–129），共 7,800 条预算－采样器－形状－种子记录。均值先在每个形状内跨采样种子计算，再对 13 个形状等权平均。

## 独立表面探针的最大覆盖距离

每个形状与全部方法、预算共用 4,096 个候选点和 16,384 个面积加权的独立表面探针（探针种子 20261201）。每次选点后计算各探针到最近锚点的欧氏距离，取其中最大值。数值以归一化坐标计，越低越好。

|K|Uniform random|k-means++ D²|Poisson-disk sampling|FPS|
|---:|---:|---:|---:|---:|
|32|0.400914|0.325498|0.241668|0.244874|
|64|0.307720|0.236779|0.174349|0.172670|
|128|0.231912|0.174213|0.126839|0.123830|
|256|0.170887|0.127089|0.094601|0.091682|
|512|0.124838|0.094049|0.074327|0.071852|

FPS 在 K=64、128、256、512 四档的平均最坏距离最低。K=32 时 Poisson-disk sampling 的均值更低。

## 最近锚点切平面的 SDF 测试误差

对同一形状的 8,192 个保留测试查询点，直接使用最近锚点的带符号切平面预测 $n_a^T(x-a)$，并与真实 SDF 计算 MAE。它测量锚点位置与法向量提供的初始几何近似。局部专家网络、注意力及残差没有在本表中接受训练。测试表另存近表面查询误差。

|K|Uniform random|k-means++ D²|Poisson-disk sampling|FPS|
|---:|---:|---:|---:|---:|
|32|0.165776|0.162971|0.156078|0.140019|
|64|0.134603|0.130476|0.125381|0.113432|
|128|0.105261|0.103259|0.100646|0.093629|
|256|0.083192|0.080593|0.077683|0.076432|
|512|0.064976|0.062334|0.060671|0.061272|

切平面预测的等权平均测试 MAE 在 K=32–256 时以 FPS 最低；K=512 时 Poisson-disk sampling 略低。固定 K=128，按表 1 口径先对每个形状计算 $(\mathrm{FPS}-\mathrm{reference})/\mathrm{reference}$，再对形状等权平均。相对随机、D²、Poisson-disk sampling，变动依次为 -14.8%、-10.8%、-5.7%。[五档预算按表 1 口径的相对变化](table1_relative_changes.csv)

分工指南第 9–11 页还要求衡量模型精度随 $K$ 的变化。四种方法和五档预算的完整网络训练结果见[训练后 SDF 误差曲线及分析](neural/results.md)，其中 260 个模型均训练 100 轮。

**Figure caption.** Independent-probe covering radius (left) and held-out SDF error of the nearest-anchor tangent plane before training (right) versus anchor budget. Each point averages 30 sampling seeds per shape and then weights the 13 shapes equally. Lower is better in both panels.

## 验证与复现

- K=128 与第五阶段主表核对 1,560 条锚点索引哈希及 9,360 个指标。最大绝对差为 0。
- 与已有等／半预算记录交叉核对 3,120 条观测的 9,360 个几何指标，最大绝对差为 0。
- 脚本在各形状计算前核对候选与查询数组、网格和采样器的 SHA-256。完整核验见 [checks.json](checks.json)，运行过程见 [run.log](run.log)。

在原角色 5 工作区执行：

```sh
sweep=第五阶段_多方法对照/budget_sweep
.venv/bin/python -u "$sweep/sweep.py" --processed ../data/processed --repo project2-moe-sdf --workers 4
.venv/bin/python "$sweep/plot.py"
.venv/bin/python "$sweep/write_summary.py"
```
