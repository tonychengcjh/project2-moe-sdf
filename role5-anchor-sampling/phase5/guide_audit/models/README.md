# 455 个已训练模型的统一下载

13 个形状 × 7 种采样方法 × 5 档 K，每个配置 100 轮、种子 42。每个 ZIP 包含 91 个模型。Apple M4 训练 368 个，Apple M5 训练 87 个，两个训练来源合并在同一目录结构中。训练设备与复评设备分别记载。

[K=32](models_K32.zip) · [K=64](models_K64.zip) · [K=128](models_K128.zip) · [K=256](models_K256.zip) · [K=512](models_K512.zip)

用 [index.csv](index.csv) 按形状 ID、报告名、方法、K 或训练设备查找记录。解压后依次进入 `方法/形状ID/`，例如 `fps/100028/`。每个目录有三个文件。

| 文件 | 内容 |
|---|---|
| `best.pt` | 最低验证 MAE 对应的原始 PyTorch 检查点。|
| `history.json` | 原始逐轮历史，记录 100 轮的训练损失、验证误差、累计耗时和最佳轮次。|
| `metrics.json` | 统一格式 `role5.model-metrics.v1`，包含配置、六项测试指标、最佳验证 MAE、锚点及来源。|

历史实验未记录的溯源字段用 JSON `null` 表示。每份指标中的 `provenance.archive` 与 `member_prefix` 指向十个原始归档中的具体模型，原始归档路径相对于上一级 `guide_audit/`。相同路径下的 `provenance.original_metrics_sha256` 可用于核对原记录。统一包保持所有权重和逐轮历史的字节完全相同，六项测试指标与原记录逐值一致。

[完整性校验及 SHA-256](checks.json) · [原始十包索引](../model_index.csv) · [455 项精度总表](../neural/final_runs.csv)

从 `guide_audit` 目录执行 `python3 package_models.py`，会从原始索引、总表和十个证据包重新生成五个统一包并逐项回读核对。
