# 配对神经网络训练

## 完整结果

13 个形状、4 种方法，共 52 个测试结果。全部采用训练种子 42。30 个新训练模型的最佳权重逐一重载，重算测试指标与保存记录的最大绝对差为 0。

|方法|形状等权平均测试 MAE|在 13 个形状中误差最低的次数|
|---|---:|---:|
|D²|0.003255|4|
|泊松式|0.003285|4|
|FPS|0.003339|4|
|随机|0.003369|1|

FPS 对随机的整体测试 MAE 平均低 0.87%，13 个形状中赢 6 个。分区域看，FPS 的均匀查询 MAE 比随机、泊松式、D² 分别低 8.48%、0.83%、0.67%；近表面 MAE 则分别高 5.86%、3.65%、5.23%。该训练设置下 FPS 的优势主要出现在均匀空间查询。

[完整逐次记录](runs.csv) · [配对胜负与均值](fps_comparisons.csv) · [四方法排名](method_ranks.csv)

## 比较口径

固定专家数 128、种子 42、100 轮、Adam 学习率 0.001、批大小 512。在同一形状共用训练、验证和测试查询点，按最低验证 MAE 选权重，恢复后在独立测试集计算整体、均匀点和近表面 MAE。使用团队历史源码提交 `c8d6e9ed0253ce537087714d6c7163b1978822dc` 及 Apple MPS，与第四阶段一致。

四种方法均从相同候选表面点中选 128 个不同索引，锚点和法向量始终对应。随机法和 FPS 与第四阶段基线使用相同索引及初始模型，在 11 个形状上按模型状态张量逐项验证。两种新方法的选点细节在上级目录的 `samplers.py`。模型的默认高斯带宽由选中锚点的平均最近邻距离初始化，随后可学习，因此模型比较包含带宽随锚点改变的影响。

每个方法均须报告。主训练指标为整体测试 MAE，近表面与均匀查询 MAE 是辅助指标。单种子的形状胜负按观测值大小判定。各形状等权，平均改善率为两方法等权误差均值之比相对 1 的降幅。

本次运行中两批的锁文件在相同路径上出现了不同 inode，Thingi10K 与 ShapeNet 的部分训练实际同时使用本机 GPU。两个进程使用不相交的形状与模型目录，随机数状态独立；每次完成后重载该模型最佳权重并复算所有测试指标。运行时间仅作为进度记录，不用于方法间测速比较。本地复现时依次执行以下两条训练命令。

## 本机复现

从角色 5 工作区执行。首次运行会生成最佳权重、逐轮历史、锚点索引、哈希验证和各次重载误差。原始大文件与权重保留在本地。

已发布的指标、逐轮历史可直接用于汇总，无需权重。如果要在只有发布材料的机器上重新训练，请给两个训练命令设置相同的、全新的 `--out` 目录，随后将汇总命令的 `--fits` 指向该目录。

```sh
phase=第五阶段_多方法对照
.venv/bin/python "$phase/neural/verify_adapter.py" --repo project2-moe-sdf --processed project2-moe-sdf/data/processed --out "$phase/neural/initialization-checks.json"
.venv/bin/python -u "$phase/neural/train.py" --repo project2-moe-sdf --processed project2-moe-sdf/data/processed --out "$phase/neural/fits" --methods poisson d2
.venv/bin/python -u "$phase/neural/train.py" --repo project2-moe-sdf --processed ../data/processed --out "$phase/neural/fits" --methods random fps poisson d2 --shapes a1017765200c668c6ecd5ddc73f570a8 f672eccfe1739e962dcf15e1dea29cf0 --queue
.venv/bin/python "$phase/neural/verify_adapter.py" --repo project2-moe-sdf --processed ../data/processed --out "$phase/neural/all-initialization-checks.json"
.venv/bin/python "$phase/neural/summarize.py" --historical 第四阶段_FPS复核/neural_runs.csv --fits "$phase/neural/fits" --out "$phase/neural"
```

本机的 `../data/processed` 包含团队归档里的飞机与台灯，按上方两个精确模型 ID 选择。其他机器可将 `--processed` 改为其授权预处理包目录。每个版本目录须有 `samples.npz` 和包含各数组 SHA-256 的 `metadata.json`。所有 13 个形状上的 26 项确定性基线初始化核验见 [all-initialization-checks.json](all-initialization-checks.json)。

汇总文件 `runs.csv` 是所有拟合的逐项数据，`fps_comparisons.csv` 给出逐方法配对胜负和均值，`method_ranks.csv` 给出四方法观测排名和最低误差次数。所有新拟合逐项验证重载最佳权重后的测试指标，产物归于 `fits/<形状>_K128_s42_<方法>/`。
