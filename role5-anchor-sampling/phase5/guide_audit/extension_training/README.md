# 新增三种锚点采样器的 MoE-SDF 训练

13 个形状、3 种采样器和 5 档锚点预算构成独立的 195 个配置。模型按形状单独训练。三种方法的程序键为 `kmedoids`（欧氏 k-medoids）、`curvature`（按局部法向变化加权）及 `dpp`（固定大小的分块投影 DPP）。锚点预算为 32、64、128、256 和 512。每个配置训练 100 轮，训练和锚点种子均为 42。

## 训练及恢复

在角色 5 工作区运行以下命令。脚本首先核对 13 个形状的全部输入数组和历史源码指纹。先对 Three blocks（100028）的三法各训练一个 K=32 的模型、重载权重并检查测试集和验证集。通过后继续其余配置，三个试运行模型计入 195 项。

```sh
phase=第五阶段_多方法对照
training="$phase/guide_audit/extension_training"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
caffeinate -i .venv/bin/python -u "$training/train_extension.py" \
  --repo project2-moe-sdf --processed ../data/processed --out "$training" \
  --sampler-sha256 78d6aca9f4e5fbe6b381da12e0db8ea4bfd36e046b3a2f51343dc942bc7bf416 \
  >> "$training/training.log" 2>&1
```

原始运行设备为 Apple M4 的 MPS，使用 Python 3.12.13、PyTorch 2.15.0、NumPy 2.5.5、SciPy 1.18.1。启动时的训练器 SHA-256 为 `a1f8e5ed030748ed1a951506f8a78ab866ab62d7e00de657df1b89c10c64c6f3`。完整系统、数据和代码版本见 `protocol.json`。采样器来自此文件夹上一级的 `extra_samplers.py`。训练网络和优化器使用团队历史源码。每个形状由固定的 4,096 个候选点及配对法向量产生锚点。训练、验证、测试的查询数量分别为 32,768、8,192、8,192。使用团队同一 MoE 配置、可学习的距离调制、L1 损失、Adam（学习率 0.001）和 512 的训练批大小。K=512 的验证和测试按 1,024 点分批计算全量指标。

在相同环境和输入下，重复执行命令即可续跑。存在完整指标的模型会先验证配置、数据指纹、100 轮历史、锚点索引及最佳权重，再从文件恢复结果。如果一个模型被中断，已完成的其他模型会保留，该模型从第 1 轮重新训练。活动进程持有训练锁。日常查看 `progress.json` 中的 `completed`、`remaining`、`current_cell` 及 `last_epoch`；详细日志每 10 轮更新一次。

## 产物与验收

每个 `fits/<shape>_K<k>_s42_<method>/` 目录有最佳模型 `best.pt`、逐轮历史 `history.json` 与指标/输入/版本记录 `metrics.json`。以最低验证 MAE 选择最佳训练轮次，在留出的测试集上报告 MAE、MSE、近表面及均匀样本 MAE。每格结束后原位重载并复算。195 格完成后，再生成一次每格锚点、逐项检查权重中固化的坐标和法向量，独立加载最佳模型复算所有六项测试指标与验证 MAE，允许的最大绝对差为 `1e-6`。

训练期间可读 `runs.csv`。最终验收产出 `verified_runs.csv` 与 `checks.json`。解析总表时请将固定种子的结果作为一次受控训练对照，形状内的各预算和各方法共享训练集与测试集。

## 从发布归档独立复验

将最佳权重、历史与指标解压到同一目录，每个模型一个子目录。通过公开的独立入口同时传入原训练记录 `protocol.json` 和 `checks.json`，并为此次复验指定单独的结果目录。脚本按这两份文件核对原训练设备、数据、模型和程序的版本，并记录执行复验的 Mac 及 PyTorch 版本；两台 Mac 可以不同。

```sh
.venv/bin/python "$training/replay_extension.py" \
  --repo project2-moe-sdf --processed ../data/processed \
  --fit-root /path/to/expanded_fits \
  --training-protocol "$training/protocol.json" --training-checks "$training/checks.json" \
  --out /path/to/separate_replay
```

复验目录中的 `verified_runs.csv` 保存逐项结果，`checks.json` 给出训练设备、复评设备和全部差异的最大值。`train_extension.py --verify-only` 也可用于原机原环境上的独立复算。

发布的 195 个模型按 K 放在五个压缩包内。每项含最佳权重、100 轮历史和评估记录。[归档索引](models/index.csv) · [从压缩包重算测试集与验证集的核对结果](archive_replay/checks.json)
