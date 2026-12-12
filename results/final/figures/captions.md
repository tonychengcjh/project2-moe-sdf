# Figure captions (draft)

**Figure 1.** The evaluated shapes, ordered as in Table 1: Thingi10K shapes by topological genus, then ShapeNet.
Meshes are the normalized ground-truth surfaces used for SDF sampling (data/processed/*/normalized_mesh.npz).

**Figure 2.** Per-shape comparison of the modulated MoE (K = 256) with a coordinate MLP of the same parameter count and
with a 3 × 256 MLP that has 8.5 times more parameters. Points are the mean over seeds 42, 43 and 44 and bars one sample
standard deviation; 100 epochs. Lower is better in all panels. Source: results/final/main_100ep.csv.

**Figure 3.** Mean test MAE over the 11 Thingi10K shapes against the number of experts, for plain attention
(equation 3), distance-modulated attention and the parameter-matched MLP at each K (100 epochs, three seeds).
Source: results/final/expert_count.csv.

**Figure 4.** Accuracy against query cost. Vertical axis: test MAE divided by the matched MLP's test MAE on the same
shape, geometric mean over the 11 Thingi10K shapes (seed means; 100 epochs). Horizontal axis: median CPU time
for 8,192 queries, all models timed in one session on one machine (results/final/timing.csv). Top-k rows evaluate the
trained modulated MoE on its k largest-logit experts without retraining. Data: results/final/figures/fig4_tradeoff_data.csv.
