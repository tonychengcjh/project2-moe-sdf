# 七种采样方法的覆盖与训练前误差

在五档 K 上，FPS 的最大探针空隙都小于固定候选池内的均匀随机法（13 个形状 × 5 档，共 65/65 组；每组先取 30 个采样种子的均值）。相对随机，FPS 使逐档跨形状平均半径缩小 38.9%–46.6%。
按 K=32、64、128、256、512 排列，七法中的最低平均半径依次由 Poisson-disk sampling、FPS、FPS、FPS、FPS 取得。逐个形状取七种方法中的最小值，FPS 各档获得最小值的形状数依次为 3, 8, 13, 13, 13（每档 13 个）。

## 最坏空隙

每个形状固定 4,096 个候选点，共用 16,384 个面积均匀独立表面探针。每次选点后记录探针到最近锚点距离的最大值。下表先在各形状对种子 100–129 取平均，再对 13 个形状等权平均。

|K|Uniform random|k-means++ D²|Poisson-disk sampling|FPS|K-medoids|Curvature-weighted|Spatial block projection k-DPP|
|---:|---:|---:|---:|---:|---:|---:|---:|
|32|0.4009|0.3255|0.2417|0.2449|0.2760|0.4152|0.3229|
|64|0.3077|0.2368|0.1743|0.1727|0.1995|0.3192|0.2372|
|128|0.2319|0.1742|0.1268|0.1238|0.1541|0.2434|0.1741|
|256|0.1709|0.1271|0.0946|0.0917|0.1184|0.1859|0.1270|
|512|0.1248|0.0940|0.0743|0.0719|0.0927|0.1408|0.0938|

## 训练前平面近似

为每个保留的查询点找到最近锚点，以该锚点的有向切平面近似 SDF，随后与真实 SDF 比较。五档最低平均测试 MAE 依次来自 FPS、FPS、FPS、FPS、Poisson-disk sampling。

|K|Uniform random|k-means++ D²|Poisson-disk sampling|FPS|K-medoids|Curvature-weighted|Spatial block projection k-DPP|
|---:|---:|---:|---:|---:|---:|---:|---:|
|32|0.1658|0.1630|0.1561|0.1400|0.1952|0.1769|0.1633|
|64|0.1346|0.1305|0.1254|0.1134|0.1570|0.1401|0.1272|
|128|0.1053|0.1033|0.1006|0.0936|0.1186|0.1091|0.1013|
|256|0.0832|0.0806|0.0777|0.0764|0.0871|0.0827|0.0803|
|512|0.0650|0.0623|0.0607|0.0613|0.0643|0.0631|0.0620|

在 K=128，对每个形状先算 FPS 相对对照的测试 MAE 百分比变化，再对 13 个形状平均。

|对照|FPS 相对变化|
|---|---:|
|Uniform random|-14.8%|
|k-means++ D²|-10.8%|
|Poisson-disk sampling|-5.7%|
|K-medoids|-15.2%|
|Curvature-weighted|-18.2%|
|Spatial block projection k-DPP|-9.6%|

## 复核与复现

共 13,650 行（13 × 7 × 5 × 30）。原四种方法的 7,800 行由已验证的原始表引入，原跨形状均值复核最大差为 0。新增 5,850 行复用同一候选池、网格、训练外探针、测试数据和近表面掩码。每次准备固定形状、方法、K，按种子独立抽点。对种子 100 的全部 195 个新增配置另用穷举点对距离重放，锚点索引哈希一致，六个指标的最大绝对差为 5.55e-17。

[比较图](geometry_by_k.pdf) · [原始观测](observations.csv) · [逐形状均值](shape_means.csv) · [逐方法汇总](summary.csv) · [两种相对变化口径](paired_changes.csv) · [独立复核](independent_replay.json)

从角色 5 工作区执行，覆盖回归需要原四法测量表。

```sh
folder=第五阶段_多方法对照/guide_audit/geometry
.venv/bin/python "$folder/run_geometry.py" --repo project2-moe-sdf --processed ../data/processed --workers 3
.venv/bin/python "$folder/verify_geometry.py" --repo project2-moe-sdf --processed ../data/processed
.venv/bin/python "$folder/summarize_geometry.py"
```
