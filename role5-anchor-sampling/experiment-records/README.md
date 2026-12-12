# 角色 5 · 实验过程与结果

三阶段共 60 次训练，均为 100 轮。报告、日志、指标表和图表可以在此目录直接查看。完整档案含每次训练的配置、逐轮历史、最佳检查点、测试及重建指标，保留了实验脚本使用的目录结构。

| 阶段 | 内容 | 报告 | 训练过程 | 完整档案 |
|---|---|---|---|---|
| 1 | 11 个形状的覆盖评估；双 U 形件 18 次训练 | [实验结果](phase1-report.md) | [设计](phase1-protocol.md) · [训练日志](phase1-训练日志.txt) | [阶段一 ZIP](phase1-records.zip) |
| 2 | 三个新形状，默认与共享带宽，36 次训练 | [实验结果](phase2-report.md) | [设计](phase2-protocol.md) · [训练日志](phase2-训练日志.txt) | [阶段二 ZIP](phase2-records.zip) |
| 3 | 雪花薄片从 128 增至 256 个专家，新增 6 次训练 | [实验记录](phase3-report.md) | [设计](phase3-protocol.md) · [训练日志](phase3-训练日志.txt) | [阶段三 ZIP](phase3-records.zip) |

如需按脚本路径读取文件，将三个 ZIP 解压到仓库的 `role5-anchor-sampling/` 目录。第二阶段保留了最后一次重建的补评日志，36 个检查点均已复核。
