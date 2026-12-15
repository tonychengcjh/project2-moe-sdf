# Efficient queries for the MoE SDF (draft report section, role 4)

Early draft. The final text is Section 7 and Appendix C of the team report, which also covers the fused-logit separable query and the measured variance exponent.

Figures: `results/efficient_attention/*.png`. Tables: `results/efficient_attention/*.csv`. Full analysis: notebook 05.
All timings are from one Apple M2 (8 GB), batch 8,192 queries, median of 20 synchronized calls.
Accuracy is the mean over shapes of three-seed means (11 Thingi10K shapes and one ShapeNet airplane) unless stated otherwise.

## Motivation and diagnosis

The distance-modulated MoE with K = 256 experts is the most accurate model in our study. At equal parameter count it
reaches 33% lower test MAE than the MLP. Its query is much slower, though: 105 ms versus 2.0 ms for the matched MLP
per 8,192 points on the M2 GPU, and 666 ms versus 4.5 ms on the CPU.

The project description suggests replacing the softmax attention by a linear (Performer-style) attention. Before
doing so, we measured where the time goes (Figure `breakdown.png`). The attention logits and the softmax take only
2–8% of the query time. The rest is the shared residual MLP, which every query evaluates for all K experts on
activations of shape [B, K, H]. Linearizing the attention alone therefore cannot remove the gap. The expert
evaluation has to become cheaper as well.

## Methods

**Top-k routing (post hoc).** For each query we keep the k experts with the largest attention logits, renormalize the
softmax over them, and evaluate only these experts ([B, k, H] activations). This needs no retraining and is exact
for k = K. The trained modulated attention is strongly local: on average it covers about 6 effective experts
(exponential of the entropy). This makes a small k plausible.

**Separable residual (`moe_sep`).** We replace the per-expert residual MLP by r_j(x) = c_jᵀ[h(x), 1]. Here h is a
feature MLP shared by all experts, and c_j = W e_j + b is a linear read-out of the expert latent. The prediction then
becomes three matrix products, s(x) = (aN)·x − a·β + (aC)·[h(x), 1] with a = a(x, ·) ∈ ℝᴷ. The [B, K, H] tensor
disappears, and the parameter count (15.4k) stays matched to the original MoE (15.6k).

**FAVOR+ linear attention (`moe_favor`).** With one shared σ the modulated logit factorizes as
q(x)·k_j/τ − ‖x − p_j‖²/2σ² = u(x)·v_j − ‖p_j‖²/2σ² − ‖x‖²/2σ², with u = [q/√τ, x/σ] and v_j = [k_j/√τ, p_j/σ].
The last term cancels in the normalization. Orthogonal positive random features φ(x), ψ_j ∈ ℝʳ₊ approximate
exp(u·v_j). The whole mixture then collapses into a query-independent cache z = Σψ_j, A = Σψ_j n_jᵀ,
b = Σψ_j n_j·p_j and C = Σψ_j c_jᵀ, and

s(x) = (φ·(A x) − φ·b + φ·(C[h(x), 1])) / (φ·z).

A query costs O(r(3 + H + d)), independent of K. The cache is 36 KB for r = 128 and takes under 1 ms to build. To
avoid underflow at small σ, we rescale ψ per feature by its maximum over experts and φ by the inverse. This leaves
every product unchanged and keeps the normalizer at least 1.

## Results

| Model | Test MAE | Chamfer / floor | Query ms CPU / GPU (M2) |
|---|---:|---:|---:|
| Parameter-matched MLP | 0.00412 | 1.85 | 4.5 / 2.0 |
| Modulated MoE, all 256 experts | 0.00278 | 1.41 | 666 / 105 |
| Same model, top-32 experts (11 shapes; full model 0.00263) | 0.00266 | 1.32 (full 1.32) | 101 / 30 |
| Same model, top-64 experts (11 shapes) | 0.00263 | – | 181 / 52 |
| Separable residual, softmax | 0.00342 | 1.56 | 20 / 8.7 |
| Separable residual, FAVOR+ (r = 128) | 0.00497 | 2.03 | 8.0 / 4.0 |

**Top-k.** The test MAE as a function of k is shown in Figure `topk.png`:
- top-32 keeps 99.9% of the attention mass and has a mean MAE ratio of 1.06 to the full model (worst run 1.6);
- top-64 is within 2% on every run;
- top-16 is lossless on 9 of 11 shapes, but 6–8× worse on the two smooth, very low-error shapes (101636, 278455).

Reconstruction with top-32 (seed 42, all 11 shapes) matches the full model: mean Chamfer/floor 1.324 versus 1.323 and volume IoU 0.826 versus 0.826, with at most 0.75% Chamfer difference on any shape; top-8 instead breaks surfaces into many spurious components. Top-32 makes the query 6.6× faster on the CPU and 3.6× faster on the GPU, without retraining.

**Separable residual.** It is 34× (CPU) and 12× (GPU) faster than the brute-force MoE, and about 4× the MLP's query
time. Its MAE is 24% higher than the brute-force MoE's. It still beats the parameter-matched MLP on 10 of 12 shapes
(−19% MAE), so it keeps most of the benefit of the mixture.

**FAVOR+.** The query time is flat in K, at about 4 ms on the GPU from K = 32 to K = 2,048 (Figure `scaling.png`).
The approximation, however, fails in the regime the model needs:
- on the trained modulated attention (learned σ ≈ 0.09, about 6 effective experts), the total variation between the
  FAVOR+ and exact weights is 0.91–0.95 for every r from 16 to 4,096, and the SDF error is about 50× the exact value
  (Figure `favor_posthoc.png`);
- the error only becomes small when σ is scaled up by 8–16×, at which point the attention is no longer local;
- swapping FAVOR+ into a trained separable model multiplies its error by 40–64;
- trained end to end, FAVOR+ ends up worse than the matched MLP on 10 of 12 shapes.

The positive-random-feature estimator has variance growing like exp(‖u‖²), and u contains x/σ. A small σ is what
makes the attention local, and therefore useful for the SDF; it is exactly the regime where the estimator breaks
down. The implementation itself is correct: the tests confirm that the estimator converges for wide kernels, and that
the cached query equals the explicit weighted sum to machine precision.

## Conclusion

The MoE query cost comes from evaluating every expert, not from the attention. Exact sparse routing is the effective
fix: keeping the top 32 of 256 experts preserves the accuracy and the reconstruction quality and cuts the query
cost by 3.6–6.6×. If the query cost must be close to the MLP's, the separable residual gives a 12–34× speed-up and
still beats the matched MLP. Linear attention with FAVOR+ does make the query cost independent of K, but it cannot
represent the sharply localized, distance-modulated attention that gives the MoE its advantage. This is a measured,
theoretically explained limitation of positive random features for local kernels.

**Limitations.**
- All timings come from a single Apple M2.
- The post hoc top-k and FAVOR+ analyses use the 11 Thingi10K shapes, because the brute-force airplane checkpoints
  were not shared.
- For K far beyond 256, the logit computation of top-k is still O(K). A spatial grid that preselects candidate
  anchors would remove this cost.
