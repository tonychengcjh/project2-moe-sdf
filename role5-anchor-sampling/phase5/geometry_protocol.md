# 角色 5 第五阶段 · 几何比较方案

本轮主指标为固定预算 K=128 时，16,384 个独立、按面积采样的表面探针到最近锚点的最大距离。沿用第四阶段探针种子 20261201、候选点及种子 100 至 129。该指标近似曲面最坏覆盖，不等于连续曲面的精确覆盖半径。另列候选集精确最大距离、探针距离的第 95 百分位和均值，以及最近切平面在测试查询上的 MAE 和近表面 MAE。切平面指标不经过网络训练。

同一形状、预算和种子下比较四种方法，每次恰好选择 K 个不重复的候选索引，法向量继承同一索引位置的原值：
- **random**：团队的均匀无放回随机采样。
- **fps**：使用团队原有实现。先随机选一点，再逐次选到最近已选点的距离最大的候选点。
- **poisson**：有限表面候选池的随机顺序半径排斥。固定候选点的随机顺序，接受一点后排除该半径内的其余点，达到 K 个后停止。以包围盒对角线作为初始半径上界，二分试探 12 次，仅保留实际可产生 K 个锚点的半径和方案。贪心选择随半径未必严格单调，因此不声称找到全局最大可行半径。此实现是离散欧氏泊松盘式选点，独立于 FPS，不使用测试探针调参。
- **d2**：标准 k-means++ D² 初始化。第一个点均匀抽取，之后按各点到最近锚点的平方距离分配概率。选出 K 个实际候选点，不进行后续 Lloyd 聚类。

结果保留所有方法、形状、种子、预设指标和逆向结果。同一形状先跨种子求均值，再按形状等权比较；除形状名单外输出每个方法对 FPS 的逐形状胜/平/负、逐种子配对胜数、相对差。覆盖半径的最坏值与平均距离是不同目标。

回归检查使用第四阶段已有的同一形状、K、种子、方法、6 项指标。对新加入的 ShapeNet 形状还需核验实际数据身份，分别保留数据文件 SHA-256。缺少必需输入的形状不计入结果。

## 复现命令

从本地角色 5 工作区执行，Python、SciPy、NumPy、pandas 环境版本记录在 `geometry_checks.json` 中。团队旧版源码用于复现第四阶段采样器。

```sh
phase=第五阶段_多方法对照
repo=project2-moe-sdf
previous=第四阶段_FPS复核/observations.csv
processed=../data/processed
.venv/bin/python "$phase/geometry.py" --repo "$repo" --processed "$processed" --phase4 "$previous" --out "$phase"
.venv/bin/python "$phase/geometry_report.py" --out "$phase"
.venv/bin/python "$phase/probe_robustness.py" --repo "$repo" --processed "$processed" --out "$phase"
.venv/bin/python "$phase/half_budget.py" --repo "$repo" --processed "$processed" --phase4 "$previous" --out "$phase"
```

如果在另一目录取得团队的两个 ShapeNet 预处理样本，对 `geometry.py` 和 `probe_robustness.py` 分别使用 `--folder 飞机预处理目录 --folder 台灯预处理目录` 替代 `--processed`。每个目录均须有 `samples.npz` 与 `normalized_mesh.npz`；请与配置中的 ShapeNet 模型 ID、数据版本及哈希核对。最后重新运行 `geometry_report.py`。汇总会包括同一输出目录中已计算的所有形状。
