# Project 2: Mixture-of-Experts Signed Distance Fields

Columbia Data Mining · Fall 2026

使用 attention 组合局部几何专家来预测三维物体的有符号距离，并与普通 MLP-SDF 比较重建精度、查询速度和模型成本。

**当前状态：项目初始化。尚未实现模型或运行实验。**

## 方法

给定查询点 `x`，从物体表面选出 `K` 个专家位置 `p_j` 和对应的单位法向量 `n_j`：

```text
expert_j(x) = dot(n_j, x - p_j) + residual_mlp(x, context_j)
prediction(x) = sum_j attention(x, j) * expert_j(x)
```

切平面提供局部距离近似，MLP 学习修正量，attention 决定各专家的贡献。约定物体内部的 SDF 为负，外部为正。

## 实现计划

- [ ] 球体、环面上的采样与准确 SDF 标签
- [ ] 普通坐标 MLP baseline、训练与评估流程
- [ ] 基础 MoE-SDF：共享修正 MLP、专家特征和 softmax attention
- [ ] 可学习的距离调制
- [ ] 随机采样与最远点采样（FPS）对比
- [ ] Marching Cubes 重建及可视化
- [ ] ShapeNet 和 Thingi10K 上的实验
- [ ] 高效查询版本：探索可分离专家输出与线性 attention
- [ ] 结果整理、报告和展示

第一个里程碑：一个合成物体、普通 MLP 与 MoE 两个模型、一张重建对比图、一张指标表。

## 目录

```text
configs/          实验参数
src/              数据处理、模型、训练与评估代码
notebooks/        分析和展示
data/             本地数据（数据文件不上传 Git）
results/          可分享的小型结果表和图片
requirements.txt  后续确认环境后填写依赖
```

## 实验规范

- 使用一致的数据预处理、独立评估查询点和可比的训练预算。
- 记录随机种子、超参数、数据子集、硬件和代码 commit。
- 报告 SDF 误差、表面 Chamfer Distance、查询耗时、训练时间和参数量。
- 区分逐物体拟合与跨物体泛化；初版采用逐物体拟合。
- signed-distance 标签生成前检查 mesh 的封闭性和法向量方向。
- 高效 attention 不自动意味着整个 MoE 查询与专家数量无关；需计入专家计算和预处理成本。

## 小组协作

克隆仓库：

```bash
git clone https://github.com/tonychengcjh/project2-moe-sdf.git
cd project2-moe-sdf
```

开始一项修改：

```bash
git switch main
git pull --ff-only
git switch -c feature/your-task
```

完成后提交并上传自己的分支，在 GitHub 创建 Pull Request：

```bash
git add <changed-files>
git commit -m "Describe your change"
git push -u origin feature/your-task
```

数据集、模型权重、虚拟环境和密钥不放进仓库。大型成果用共享存储，并记录下载位置和生成步骤。

## 环境与复现

当前只有项目骨架，尚无可运行的训练命令。后续确认 Python、PyTorch 和硬件环境后，填写依赖版本，并补充数据获取、训练、评估与重建的可复现命令。

截止日期、提交格式和最终实验规模以课程通知为准。
