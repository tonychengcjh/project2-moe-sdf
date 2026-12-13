# 角色 5 · 13 个形状的锚点采样比较

[五档统一模型下载](guide_audit/models/README.md) · [按形状、采样方法和 K 查找](guide_audit/models/index.csv) · [完整复现说明](guide_audit/README.md)

## 七种方法的最终结果

13 个形状、5 档锚点预算、每种方法 65 个模型。每个模型固定训练种子 42，训练 100 轮。几何实验另用了 30 个采样种子。

[七法结果与适用范围](guide_audit/neural/results.md) · [覆盖与训练误差随 K 变化](guide_audit/seven_sampler_budgets.pdf) · [455 个权重、历史与测试记录](guide_audit/model_index.csv) · [分工核验](guide_audit/requirements_audit.md)

以下保留此前四种方法、以 128 个锚点为主的阶段性分析。

最稳定的发现是最坏覆盖：在 128 个锚点、30 个采样种子下，FPS 在每个形状上的平均最大空隙都是四种方法中最小的。训练后的整体测试 MAE 只有一个训练种子，无法据此区分哪种采样方法总体更好。

## 五档锚点预算

13 个形状在 K=32、64、128、256、512 下均完成了 FPS、均匀随机、D² 和泊松圆盘四种比较，共 260 次正式训练。每项固定种子 42，训练 100 轮。几何覆盖的 30 个采样种子与训练种子分开统计。

[五档 K 的结论与训练误差曲线](budget_sweep/neural/results.md) · [13 个形状逐项测试 MAE](budget_sweep/neural/final_runs.csv) · [260 份最佳权重与逐轮历史](budget_sweep/neural/models/) · [几何覆盖曲线](budget_sweep/README.md)

## 固定预算结果

前三列为 FPS 相对各对照的变化。覆盖沿用几何实验口径，以两种方法跨形状的平均覆盖半径之比计算降幅。误差按团队表 1 口径，先在每个形状计算 (FPS − 对照) / 对照，再对 13 个形状等权平均；负值表示 FPS 误差较低。

|对照方法|最大空隙降幅|训练前切平面测试 MAE 变化|训练后测试 MAE 变化|Three blocks 训练后 MAE 变化|
|---|---:|---:|---:|---:|
|均匀随机|46.6%|-14.8%|-3.7%|+26.0%|
|k-means++ D²|28.9%|-10.8%|+3.0%|+40.2%|
|Poisson-disk sampling|2.4%|-5.7%|+2.5%|+41.3%|

最近切平面结果使用完整留出测试集和锚点处的定向法向量，未拟合注意力或残差。四种完整 MoE 在相同数据划分下训练 100 轮，以验证 MAE 最低的轮次评估测试集。种子 42 的平均误差差异不足以确定总体排序，也未做等效性检验。

**Three blocks 是有重复证据的例外。** 在 K=128 下，FPS 相对另外三种方法的单种子误差高 26%–41%。此前该形状的 FPS–随机配对覆盖 K=64、128、256 和种子 42–44，9 对均由随机法取得较低 MAE。几何覆盖改善不能保证学习到的距离场更准。

**锚点减半。** 128 个 FPS 对 256 个随机锚点，最大探针距离平均小 27.5%；对 256 个 D² 锚点小 2.6%；对 256 个 Poisson-disk sampling 锚点则大 30.9%。

## 给 Alex 的材料

- [可直接用于第 6 节的英文段落、图注与附录补行](section6_for_alex.md) · [固定预算覆盖图](method_comparison.pdf)
- [理论与适用条件](理论比较.md) · [表 1 口径计算底表](report_statistics.csv) · [52 项训练指标](neural/runs.csv)
- [几何设定和逐形状数值](geometry_report.md) · [更换探针复核](probe_robustness_report.md) · [减半预算](half_budget_report.md) · [复现步骤](复现步骤.md)

固定 K 和随 K 扫描的结果分别记录。团队的 13 形状 MoE–MLP 主表另有比较对象。
