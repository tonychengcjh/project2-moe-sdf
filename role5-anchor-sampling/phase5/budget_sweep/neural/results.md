# 完整 MoE 的 SDF 测试误差随锚点数的变化

**四种方法的平均测试 MAE 都随这五个 K 逐档下降。** K 从 32 增至 512，按各方法自身的 13 个形状平均 MAE 计算，误差降幅为 46.6%–53.6%。同一 K 下，单个训练种子不足以确定四种采样方法的总体精度排名。

## 训练后的测试 MAE

每个形状对均值的权重相同。表中单位为 $10^{-3}$，数值越小越好。每项固定种子 42、训练 100 轮，使用验证集 MAE 最低的检查点在独立测试查询上评估。

|K|Uniform random|k-means++ D²|Poisson-disk sampling|FPS|
|---:|---:|---:|---:|---:|
|32|4.7423|4.9547|5.1652|5.2993|
|64|4.0713|4.0723|4.3501|4.2177|
|128|3.3686|3.2549|3.2847|3.3392|
|256|3.0479|2.9649|3.0165|2.9561|
|512|2.5344|2.4044|2.4674|2.4573|

下表按报告表 1 的口径计算。先对每个形状计算 $100(\mathrm{MAE}_{FPS}/\mathrm{MAE}_{对照}-1)$，再对 13 个结果取等权均值。负数表示 FPS 误差较低。

|K|相对随机|相对 D²|相对 Poisson-disk sampling|
|---:|---:|---:|---:|
|32|+14.9%|+8.4%|+4.7%|
|64|+1.1%|+2.0%|-3.5%|
|128|-3.7%|+3.0%|+2.5%|
|256|-6.3%|-2.1%|-1.5%|
|512|-5.4%|+1.0%|+1.7%|

K=128 时，Three blocks 上 FPS 的测试 MAE 相对随机、D² 和 Poisson-disk sampling 分别高 26.0%、40.2% 和 41.3%。团队以前在该形状上的 3 种子 × 3 档 K 对照中，9 组配对均由随机法取得更低的 MAE。

## 几何覆盖

几何实验每个形状用 30 个采样种子，以 16,384 个独立表面探针到最近锚点的最大距离衡量最坏空隙。每档 K 的 13 个形状，FPS 的种子平均半径都小于随机，共 65/65 个形状与预算配对。在五档 K 上，FPS 相较均匀随机使这个半径的跨形状均值缩小 38.9%–46.6%。K=64、128、256、512 时，FPS 的平均半径在四种方法中最低。K=32 时 Poisson-disk sampling 略低（0.2417，FPS 为 0.2449）。在主比较 K=128，FPS 相对随机、D² 和 Poisson-disk sampling 的平均半径分别缩小 46.6%、28.9% 和 2.4%。[几何曲线及统计](../README.md)

## 设备与重复性

260 项正式配置中，Apple M4 训练 173 项，Apple M5 训练 87 项，测试误差统一在 M4 上核对。65 组形状与 K 的组合中有 2 组的四种方法跨两台机器训练。两台机器分别训练同一校准项（Three blocks、K=32、FPS），测试 MAE 为 0.004177449（M4）与 0.004177449（M5）。校准记录单列。M5 返回权重的各项测试指标在 M4 上复算，最大绝对差为 0。一个校准配置只能检验该配置的复现。固定训练种子的曲线无法估计跨种子波动，运行时间也受设备和机器负载影响。

## Report text

Across the 13 objects, increasing the anchor budget from 32 to 512 reduced mean held-out SDF MAE by 46.6%–53.6% across the four samplers. At K=128 the mean within-object changes in trained test MAE for FPS were -3.7%, +3.0% and +2.5% relative to uniform random, D² and Poisson-disk sampling. A single training seed does not resolve an overall accuracy ranking. On Three blocks, FPS increased test MAE by 26.0%–41.3% at K=128. FPS produced a smaller seed-averaged maximum probe distance than uniform random on all 65 shape-budget pairs and had the smallest mean radius of the four methods at K=64, 128, 256 and 512. Poisson-disk sampling had the smallest mean radius at K=32.

**Figure caption.** Held-out SDF MAE versus anchor count for four samplers. Each point is the unweighted mean over the 13 objects in Table 1. Models used seed 42, 100 training epochs and the lowest-validation-MAE checkpoint. The five budgets use the same train, validation and test splits per object.

[报告用曲线（PDF）](trained_sdf_by_k.pdf) · [PNG 预览](trained_sdf_by_k.png) · [260 项训练记录](final_runs.csv) · [20 组整体与分区均值](method_means.csv) · [45 项按形状配对的变化](paired_relative_changes.csv) · [合并来源及校准核验](merge_receipt.json)
