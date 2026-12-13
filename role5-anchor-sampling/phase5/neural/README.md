# 配对神经网络训练

## 完整结果

13 个形状、4 种方法，共 52 个测试结果。全部采用训练种子 42。30 个新训练模型的最佳权重逐一重载，重算测试指标与保存记录的最大绝对差为 0。

按团队表 1 的口径，在每个形状上计算 100 ×（FPS 测试 MAE / 对照测试 MAE − 1），再对 13 个形状取均值。相对随机、D²、Poisson-disk sampling 的变化分别为 **−3.7%、+3.0%、+2.5%**。只有一个训练种子，这个跨形状比较不足以区分四种方法的总体精度。

Three blocks 是有多种子证据的例外。在 K=128、种子 42 下，FPS 对三种方法的测试误差分别高 26.0%、40.2%、41.3%；该形状较早在三个预算和三个种子上的九对比较也都支持随机法。

[表 1 口径的汇总](../report_statistics.csv) · [逐次训练结果](runs.csv)

## 比较口径

固定专家数 128、种子 42、100 轮、Adam 学习率 0.001、批大小 512。在同一形状共用训练、验证和测试查询点，按最低验证 MAE 选权重，恢复后在独立测试集计算整体、均匀点和近表面 MAE。使用团队历史源码提交 `c8d6e9ed0253ce537087714d6c7163b1978822dc` 及 Apple MPS，与第四阶段一致。

四种方法均从相同候选表面点中选 128 个不同索引，锚点和法向量始终对应。随机法和 FPS 与第四阶段基线使用相同索引及初始模型，在 11 个形状上按模型状态张量逐项验证。两种新方法的选点细节在上级目录的 `samplers.py`。模型的默认高斯带宽由选中锚点的平均最近邻距离初始化，随后可学习，因此模型比较包含带宽随锚点改变的影响。

每个方法均须报告。主训练指标为整体测试 MAE，近表面与均匀查询 MAE 是辅助指标。报告先计算各形状的相对变化，再对形状等权平均。历史数据表中两个均值之比单独保留，便于追溯。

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
