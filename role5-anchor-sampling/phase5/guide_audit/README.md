# 角色 5 · 13 个形状的七种锚点采样方法

**从这里查找训练结果。** [455 个模型的统一索引](models/index.csv)按形状名称、ID、K、方法和训练设备定位每个模型。每档包含 13 个形状 × 7 种方法，解压后按 `方法/形状 ID/` 查权重、100 轮历史和标准化评估指标。

| K | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| 91 个模型 / 包 | [下载](models/models_K32.zip) | [下载](models/models_K64.zip) | [下载](models/models_K128.zip) | [下载](models/models_K256.zip) | [下载](models/models_K512.zip) |

## 看结论和图

FPS 在 65 个形状与预算组合上都缩小了相对均匀随机的平均最大空隙。七法中，K=32 的该指标以泊松圆盘最低，另外四档均以 FPS 最低。训练后，FPS 的平均测试 MAE 在五档中都没有排第一。每格只有一个训练种子，无法据此判定稳定的训练精度排名。

| 要找的材料 | 路径 |
|---|---|
| 第 6 节、五档 K 曲线与正文数字复核 | [LaTeX](report_section7samplers.tex) · [双栏图 PDF](seven_sampler_budgets.pdf) · [核验记录](neural/report_claims.json) |
| 测试 MAE、分区误差、逐形状相对变化 | [训练结果](neural/results.md) · [原始总表](neural/final_runs.csv) · [35 组均值](neural/method_means.csv) · [七法比较](neural/paired_changes.csv) |
| 表面覆盖与训练前切平面误差 | [13,650 条几何测量](geometry/README.md) · [连续网格独立随机对照](uniform_iid_report.md) |
| 教师要求、角色分工与理论 | [验收表](requirements_audit.md) · [误差界与前提](../理论比较.md) · [采样器接口](../sampling_api.md) · [新增方法](extra_methods.md) |
| FPS 的逐档名次与反例 | [逐档比较](fps_conclusion.md) · [六个指标的核对表](fps_ranks.csv) |

## 训练过程与归档

Apple M4 完成 368 项，Apple M5 完成 87 项。每个形状、预算与方法只有一项正式训练。两台机器的结果已合并，统一用 Apple M4 复算。额外的跨机校准单列。原四法 260 项加新增三法 195 项合计 455 项，原 K=128 四法 52 项已经包含在内。

- [统一包说明](models/README.md)和[校验摘要](models/checks.json)记录了统一后的字段、文件指纹与原始来源。五个下载包和十个原始归档保存的是同一批模型。
- 追溯历史实验时，用[原始归档索引](model_index.csv)查原始文件路径。[原四法的分工和复评](../budget_sweep/neural/provenance/README.md)记录跨机校准和移交情况。[新增三法](extension_training/README.md)含[配置](extension_training/protocol.json)、[运行日志](extension_training/training.log)和[复评结果](extension_training/archive_replay/checks.json)。

## 从 GitHub 分支复核

从仓库根目录运行。采用 Python 3.12 及仓库的 NumPy、SciPy、pandas、Matplotlib、PyTorch 环境。以下命令使用已有记录重建图表、核对正文和权重索引。验证模型包使用 CPU 即可。

```bash
phase=role5-anchor-sampling/phase5
study="$phase/guide_audit"
python -B "$study/build_results.py" --from-ledger
python -B "$study/verify_fps_conclusion.py"
python -B "$study/verify_report_claims.py"
python -B "$study/index_models.py"
python -B "$study/package_models.py"
```

重算全部模型需要团队的 13 个版本目录，每个含 `samples.npz` 和 `metadata.json`。几何复核另需 `normalized_mesh.npz`。将 `TEAM_PROCESSED` 设为这些目录的父目录绝对路径。以下权重复评按原实验使用 Apple Silicon 和 MPS。几何重放使用随分支提供的历史 `src/data_utils.py`，脚本会核对文件指纹。

```bash
provenance="$phase/budget_sweep/neural/provenance"
frozen="$provenance/source/team_source"
python -B "$provenance/check_published.py" --processed "$TEAM_PROCESSED"
python -B "$study/extension_training/audit_archives.py" --processed "$TEAM_PROCESSED" --out /tmp/role5-replay-195
python -B "$phase/verify_sampling_api.py" --scope all --processed "$TEAM_PROCESSED" --receipt /tmp/role5-api-455.json
python -B "$study/geometry/verify_geometry.py" --repo "$frozen" --processed "$TEAM_PROCESSED"
```

预期得到 260 项和 195 项正式模型复评、1 项额外校准、455 项接口验证，以及新增方法在采样种子 100 上的 195 项独立几何复核。原始训练和复评使用的环境版本见[依赖表](../budget_sweep/neural/provenance/source/requirements-macos.txt)。
