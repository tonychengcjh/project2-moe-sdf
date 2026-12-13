# 四方法五档 K 的神经训练

## 已完成的实验

| 项目 | 对应文件 |
|---|---|
| 四种方法、五个 K 的训练结论 | [结果与图注](results.md) · [报告用 PDF](trained_sdf_by_k.pdf) |
| 260 个模型的整体、近表面和均匀区域测试 MAE | [逐项台账](final_runs.csv) · [20 组均值](method_means.csv) · [形状内相对变化](paired_relative_changes.csv) |
| 最佳权重、逐轮训练和验证历史、训练配置、原始测试指标 | [按 K 分的五个归档](models/) · [模型位置与指纹](models/index.csv) |
| 分工、设备、运行日志与跨机复评 | [来源与复核材料](provenance/README.md) · [合并记录](merge_receipt.json) |

正式训练中，本机 Apple M4 完成 173 项，朋友的 Apple M5 完成 87 项（包括在原有工作区完成的旧模型在内，两者相加为 260）。7 项 K=512 从朋友的清单转由 M4 接管。相同配置的校准模型独立保存。采样器在同一测试划分上配对比较，训练随机性仅观察到种子 42。

从本目录在 Python 环境中运行以下命令，可用已发布文件重新核对 260 项，复算汇总，并绘制训练误差曲线。权重归档的检查在 CPU 上执行。底层训练与从原始输入复评使用 Apple MPS。

```sh
python archive_models.py verify
python verify.py --directory .
python plot_results.py --dir .
```

每个 `models_K*.zip` 有 52 套模型。解压后按 `<shape>_K<K>_s42_<method>/` 查找 `best.pt`、`history.json` 和 `metrics.json`。其中 `best.pt` 来自 100 轮中验证 MAE 最低的一轮。表格和归档均保留全部四种方法和反向结果。

## 训练协议与原始工作区命令

使用团队历史源码提交 `c8d6e9ed0253ce537087714d6c7163b1978822dc`，其模型、训练器、扫参配置的文件 SHA-256 在第五阶段训练适配器中核验。每个形状使用团队给定的同一批 32,768 个训练、8,192 个验证和 8,192 个测试查询点。所有方法在同一 4,096 点候选池选择锚点，K 为 32、64、128、256、512。固定种子 42，100 轮，Adam 学习率 0.001，训练批大小 512，使用可学习的默认带宽初值、L1 损失和 Apple MPS。按验证集 MAE 最低的轮次恢复权重，计算整体及分区测试 MAE；每次新增训练均重载最佳权重复评。

13 形状 × 4 方法 × 5 预算共 260 个模型格。128 档的 52 格复用第五阶段已核验的模型表。三块结构 100028 的 64 和 256 档各有两个匹配的 FPS/Random 历史拟合，重载该最佳权重并核对完整配置、历史与输入样本哈希后复用。雪花薄片的旧 256 档用了共享带宽初值，团队主扫的既有结果来自 CUDA。两者均不参与本次 56 个复用格。其余 204 格单独运行。

512 档的验证与测试推理分批为 1,024 点以限制加速器内存；训练批大小仍为 512，误差始终在整套查询上聚合。第一份 512 拟合的相同权重和相同 2,048 个查询，在 1,024 和 2,048 两种推理批大小下逐点核验预测差异；阈值为 1e-6。

在角色 5 工作区复现：

```sh
phase=第五阶段_多方法对照
out="$phase/budget_sweep/neural"
PYTHONDONTWRITEBYTECODE=1 caffeinate -i .venv/bin/python -u "$out/run.py" \
    --repo project2-moe-sdf --processed ../data/processed --out "$out" \
    --phase1_fits 锚点采样对照实验/运行记录/训练 \
    --assignment 分布式训练交接/assigned_local.csv | tee -a "$out/training.log"
```

2026-12-13 首批记录完成后，72 个已核验格（56 个历史加 16 个新增）被冻结，剩余 188 格划分至两台机器。本机 `--assignment` 文件包括 shape、k、method 三列；如分片清单位于其他路径，将参数改为该路径。脚本记录分片 SHA-256，仅为本机分片中的格子启动新训练。其他机器需将 `--phase1_fits` 指向解压过的 phase1-records.zip 中的训练目录，`--phase5-runs` 默认为同一角色 5 归档中的 phase5/neural/runs.csv。每个完整拟合产生配置、逐轮历史、最佳权重、复评误差与模型/数据哈希。中断后按同一命令重启，脚本会校验和跳过已完成的拟合，未完成的单个模型从头训练。脚本每完成一个格子原子更新 `runs.csv` 和 `progress.json`。原训练器的 progress.json 与 runs.csv 记录本机原分片。全局进度及最终计数请见 [checks.json](checks.json)，完整台账见 [final_runs.csv](final_runs.csv)。输入数据使用团队授权的预处理包。正式模型随本分支的 models 目录发布。
