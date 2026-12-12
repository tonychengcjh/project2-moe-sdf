# Attention kernels and distance modulation for the MoE SDF (draft report section, role 3)

Figures: `results/attention_ablation/*.png`. Tables: `results/attention_ablation/*.csv`. Full analysis: notebook 04.
Code: `src/attention_kernels.py` (model `moe_kernel`), `src/attention_ablation.py` (sweep, statistics, figures),
`tests/test_attention_kernels.py`.

## Question and protocol

Equation (3) of the project gives the attention a(x, j) = softmax_j(q(x)ᵀk_j / τ). The team's main result already shows
that this plain attention does not localize (about 150 effective experts out of 256) and that multiplying it by a
Gaussian of the distance ‖x − p_j‖ (the "modulated" MoE required by the project) is what makes the MoE beat the
parameter-matched MLP. This section asks **which modulation and which kernel**, and why:

1. Is the learned content term q(x)ᵀk_j needed at all, or is a pure distance kernel enough?
2. Does the shape of the distance decay matter (Gaussian, exponential, polynomial tail, compact support, learned)?
3. One bandwidth σ for all experts, or one σ_j per expert?
4. How should the temperature τ balance the content term against the geometric term?
5. What does the trained routing look like: which expert is responsible for which region?

Every variant is the K = 256 MoE of the main sweep (`MOE_BASE` in `src/run_sweep.py`: FPS anchors, expert latents 16,
keys 16, query MLP 2 × 32, shared residual MLP of width 64; Adam 1e-3, batch 512, 100 epochs, L1 loss) and changes
only the attention logit. Training, test metrics and the Marching Cubes reconstruction (Chamfer distance relative to
its two-sample floor, volume IoU) use the team's `run_sweep` protocol unchanged, so the rows are comparable with
`results/multi_shape`. Shapes: Thingi10K 100028 (simple; U-region check), 789077 (cuckoo clock, genus 2), 66479 (PCB
vise, genus 17), 48495 (snowflake plate, genus 61); seeds 42, 43, 44; 120 runs in total. 509312 was dropped because
its 341³ reconstruction grid made each evaluation too slow on our hardware. Training ran on one Apple M5 (MPS), four to six runs in
parallel; query times were measured separately, with nothing else running.

## The kernel family

All kernels are written as a(x, j) = softmax_j(c(x, j) + log g(‖x − p_j‖)), with content term c = q(x)ᵀk_j / τ and
ρ = d / σ, σ learned (positive through exp, initialized at the mean nearest-anchor distance):

| Variant | Content c | log g(d) | Tail | Extra parameters |
|---|---|---|---|---|
| `softmax` | q·k/τ | 0 | – | – |
| `distance` | 0 | −ρ²/2 | Gaussian | no query MLP, no keys |
| `gaussian` (reference) | q·k/τ | −ρ²/2 | Gaussian | σ |
| `laplace` | q·k/τ | −ρ | exponential | σ |
| `cauchy` | q·k/τ | −2 log(1 + ρ²/4) | polynomial, d⁻⁴ | σ |
| `compact` | q·k/τ | log[(1 − t)⁴₊(1 + 4t)], t = d/R, R = √20 σ | none (0 beyond R) | σ |
| `learned` | q·k/τ | −Σₘ softplus(θₘ)(d/σ₀)ᵐ, m = 1..4 | learned | θ₁..θ₄ (σ₀ fixed) |
| `gaussian_per_expert` | q·k/τ | −d²/(2σ_j²) | Gaussian | σ_1..σ_K |
| `gaussian_tau0.25`, `gaussian_tau4` | q·k/τ with τ = 0.25, 4 | −ρ²/2 | Gaussian | σ |

Design choices that make the comparison clean:

- **Same local behaviour.** `gaussian`, `cauchy` and `compact` (Wendland C2) all satisfy log g = −ρ²/2 + O(ρ³) for
  the same σ. With the shared initial σ they start with the same curvature at the anchor and differ only in the tail;
  `laplace` has a cusp at d = 0 instead.
- **Learned modulation that cannot misbehave.** `learned` is a polynomial in d with nonnegative coefficients inside
  the exponent, so g is decreasing by construction. It contains the Laplace (m = 1) and Gaussian (m = 2) kernels and
  flatter-top profiles (m = 3, 4). It starts as the Gaussian (θ₂ gives 1/2, the others 10⁻³).
- **Compact support without dead queries.** Beyond R the weight is exactly zero. A query with no expert inside R
  (this only happens far from the surface) falls back to its nearest anchor with weight 1. Because a single active
  expert gets weight 1 whatever g is, the prediction stays continuous when the last expert leaves the support.
- **Exact reproduction of the team's models.** `softmax` and `gaussian` are bit-for-bit the team's `moe_k256` and
  `moe_mod_k256` (same initialization; the unit tests compare outputs).

## Results

Each variant has 12 runs (4 shapes × 3 seeds). "vs ref" is the mean over the four shapes of the ratio of three-seed
means to the Gaussian reference (< 1 is better; for IoU > 1 is better). "Better" counts the shapes where the variant's
mean beats the reference. The brackets count the shapes where it is better, or worse, by more than two standard errors
of the difference of seed means. With three seeds per side this is an indicative threshold, not a formal test.
Near-surface queries are the Gaussian-perturbed surface samples; uniform queries fill the box. Effective experts =
exp(entropy of a(x, ·)) on the test queries. "Top-8" is the test MAE when the trained model evaluates only its 8
largest-logit experts (role 4's `TopKMoE`, no retraining), divided by the full test MAE.

| Variant | Params | Test MAE | vs ref | better (>2 SE better / worse) | near-surface MAE vs ref | Chamfer/floor | IoU | eff. experts | top-8 MAE / full |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `softmax` | 15,601 | 0.00585 | 2.34 | 0/4 (0 / 4) | 2.51 | 3.026 | 0.625 | 181.6 | 32.4 |
| `gaussian` (reference) | 15,602 | 0.00250 | 1.00 | – | 1.00 | 1.390 | 0.821 | 4.7 | 1.18 |
| `distance` | 9,794 | 0.00366 | 1.49 | 0/4 (0 / 4) | 1.54 | 1.759 | 0.767 | 12.0 | 2.01 |
| `laplace` | 15,602 | 0.00282 | 1.13 | 0/4 (0 / 3) | 1.28 | 1.509 | 0.799 | 31.6 | 26.5 |
| `cauchy` | 15,602 | 0.00306 | 1.23 | 0/4 (0 / 4) | 1.21 | 1.457 | 0.798 | 67.7 | 32.4 |
| `compact` | 15,602 | 0.00302 | 1.22 | 0/4 (0 / 3) | **0.88** | **1.317** | **0.828** | 2.9 | **1.03** |
| `learned` | 15,605 | 0.00242 | 0.97 | 4/4 (1 / 0) | 0.97 | 1.351 | 0.825 | 4.0 | 1.10 |
| `gaussian_per_expert` | 15,857 | 0.00234 | 0.94 | 4/4 (2 / 0) | 0.95 | 1.341 | 0.826 | 4.6 | 1.16 |
| `gaussian_tau0.25` | 15,602 | **0.00233** | **0.93** | 4/4 (2 / 0) | 0.92 | 1.347 | 0.827 | 4.3 | 1.16 |
| `gaussian_tau4` | 15,602 | 0.00263 | 1.05 | 1/4 (0 / 1) | 1.06 | 1.424 | 0.813 | 4.9 | 1.20 |
| matched MLP (team, `results/multi_shape`) | 15,748 | 0.00337 | – | – | – | 1.790 | 0.771 | – | – |

Test MAE per shape (three-seed means; seed standard deviations are in notebook 04):

| Variant | 100028 | 789077 | 66479 | 48495 |
|---|---:|---:|---:|---:|
| `softmax` | 0.00504 | 0.00782 | 0.00573 | 0.00480 |
| `gaussian` | 0.00196 | 0.00314 | 0.00261 | 0.00231 |
| `distance` | 0.00370 | 0.00432 | 0.00368 | 0.00294 |
| `laplace` | 0.00223 | 0.00330 | 0.00298 | 0.00277 |
| `cauchy` | 0.00231 | 0.00352 | 0.00285 | 0.00354 |
| `compact` | 0.00248 | 0.00338 | 0.00310 | 0.00313 |
| `learned` | 0.00194 | 0.00301 | 0.00254 | 0.00220 |
| `gaussian_per_expert` | 0.00185 | 0.00290 | 0.00246 | 0.00216 |
| `gaussian_tau0.25` | 0.00181 | 0.00285 | 0.00245 | 0.00223 |
| `gaussian_tau4` | 0.00214 | 0.00339 | 0.00270 | 0.00231 |

**Consistency with the main sweep.** The two variants that are the team's models reproduce `results/multi_shape`
on the same shapes. `gaussian` gives 0.00196 / 0.00314 / 0.00261 / 0.00231, against 0.00194 / 0.00314 / 0.00255 /
0.00230 for `moe_mod_k256`. `softmax` gives 0.00504 / 0.00782 / 0.00573 / 0.00480, against 0.00517 / 0.00772 /
0.00573 / 0.00488 for `moe_k256`. The small differences come from training on MPS instead of the CPU.

![Every variant against the reference](../results/attention_ablation/kernel_comparison.png)

### 1. Both terms are needed: the distance term localizes, q·k chooses within the neighbourhood

- The pure distance kernel (`distance`, no query network or keys) is 1.49× worse in test MAE than the reference,
  and worse on all four shapes by more than 2 SE. Chamfer/floor is 1.26× worse. The U-region sign error on 100028
  rises from 0.032 to 0.104. Locality alone already halves the error of plain softmax (2.34×), but it does not beat
  the parameter-matched MLP (0.00366 vs 0.00337). It has 37% fewer parameters, because the query MLP and the keys are
  exactly what it removes.
- Why both terms are needed: consider the 8 anchors nearest to a test query in the trained reference. The content
  logit q·k/τ varies about twice as much across them as the distance logit does: standard deviation 3.5 vs 1.7,
  and 1.6–3.6× per shape. The modulation removes the far experts. The learned content term then ranks the nearby
  candidates. Without it, the model blends 12 experts instead of 4.7, with fixed weights.

### 2. Kernel shape: a free kernel turns back into a Gaussian; the tail decides sparsity

- **Learned monotone g.** Starting from the Gaussian, the trained coefficients stay Gaussian. The d² term is
  0.42–0.98 (it started at 0.5). The d term stays ≤ 0.018. The d³ and d⁴ terms shrink from 10⁻³ to 3–5·10⁻⁴. The
  equivalent Gaussian width is 5–13% narrower than the shared σ of the reference. The result is 0.97× the reference
  (better on 4/4 shapes, 1 by > 2 SE), i.e. essentially the reference with a slightly sharper kernel.
- **Heavy tails hurt.** Laplace is 1.13× and Cauchy 1.23× the reference. The attention spreads over 32 and 68
  effective experts, so every query depends on experts far away. Cauchy's trained σ is only about half the
  Gaussian one, but its tail still keeps many experts active. Laplace is slightly better than the reference far
  from the surface (uniform MAE 0.97×; better on 2/4 by > 2 SE) but clearly worse near it (1.28×). Both kernels break
  sparse routing: top-8 gives 26–32× the full error, and top-32 still gives 9–21×.
- **Compact support (Wendland C2) trades the far field for the surface.** It is the best variant near the surface:
  near-surface MAE 0.88× (better on 4/4, 2 by > 2 SE), Chamfer/floor 0.95× (better on all 4 shapes by > 2 SE) and
  the highest volume IoU (0.828). The uniform MAE is 1.65× (worse on all 4 by > 2 SE), so the overall test MAE is
  1.22×. The trained support radius is R ≈ 3.4 mean anchor spacings. A near-surface query therefore sees about 30
  nonzero experts out of 256 (4.5 effective), and a uniform query about 3. Top-8 routing is lossless (1.03×). Far
  from the surface few anchors fall inside R: 76–97% of the uniform queries (per shape, over all runs) are answered
  by a single expert, or by the nearest-anchor fallback. The Gaussian still blends 2–4 effective experts there. One expert's linear term extrapolates
  worse than a blend, which hurts the uniform queries; near the surface the sharper ownership helps.

![Trained distance profiles](../results/attention_ablation/profiles.png)

### 3. One σ per expert: a small gain and no geometric pattern

- `gaussian_per_expert` is 0.94× the reference in test MAE (better on 4/4, 2 by > 2 SE) and 0.97× in Chamfer, for
  255 extra parameters.
- The learned σ_j do not follow the geometry. Their Spearman correlation with the nearest-anchor distance, and with
  the local normal variation (a curvature proxy), is at most 0.17 in absolute value on every shape. On three shapes
  most σ_j end up above the shared σ (median 1.15–1.34× shared), with a tail of narrower experts. On 48495 they are
  all below it (median 0.81×). The gain looks like extra freedom rather than adaptation to local feature size.
- Lowering τ gives the same gain (0.93×) for free. It also keeps the shared-σ factorization that FAVOR+ needs (role
  4), which per-expert σ breaks. We therefore keep one shared σ.

![Per-expert sigma against anchor spacing and curvature](../results/attention_ablation/per_expert_sigma.png)

### 4. Temperature: a smaller τ helps, but the network compensates most of it

- For τ = 0.25 / 1 / 4 the test MAE is 0.93 / 1 / 1.05× the reference. The trend is monotone on three shapes; on
  48495 the error is flat between τ = 1 and 4. Chamfer is 0.97 / 1 / 1.03× and the number of effective experts
  4.3 / 4.7 / 4.9.
- τ only rescales q·k, and the queries and keys are free to scale back. A 16× change of τ changes the local spread
  of q·k/τ by only 1.3× (standard deviation 4.0 at τ = 0.25 vs 3.2 at τ = 4). τ therefore acts mostly as an initial
  scale, or learning rate, of the content logits. With a fixed budget of 100 epochs, a smaller τ reaches a sharper
  routing sooner. Values below 0.25 were not tested.

![Temperature](../results/attention_ablation/temperature.png)

### 5. Which expert handles which region

The maps show seed-42 models on a slice through the middle of the shape. Left: the arg-max expert, with the predicted
surface and the anchors near the slice. Right: log₂ of the effective number of experts.

- **Plain softmax.** Three or four experts own the whole slice, in bands that ignore the surface. On 100028 the
  two U-shaped parts are not reconstructed at all on this slice. About 200 experts are effective everywhere, which
  explains its U sign error of 0.32.
- **Distance only.** The arg-max cells are exactly the Voronoi cells of the anchors, because log g decreases with d.
  The weights are blurred over 20–26 effective experts on the slice.
- **Gaussian × q·k.** Each expert owns a patch around its anchor that straddles the surface (inside and outside),
  with 4–8 effective experts. The cells are larger than the Voronoi cells and reshaped: the content term reassigns
  regions to the expert that fits them best.
- **Compact support.** The patches are similar, with sharper boundaries and 2.6–4.6 effective experts.

![Routing on shape 100028](../results/attention_ablation/ownership_100028.png)

![Routing on shape 789077](../results/attention_ablation/ownership_789077.png)

### 6. Cost

The kernel does not change the query cost. Computing the attention logits takes 6–11 ms of the 250–295 ms
brute-force query (CPU, batch 8,192, K = 256, seed-42 models of 100028), i.e. at most 4%. With top-8 routing, every
kernel answers in 16–21 ms. What matters for speed is how many experts must be evaluated, and that is set by the
tail of the kernel:

- compact: top-8 is lossless;
- Gaussian: top-8 costs 18% accuracy and top-32 is lossless, consistent with role 4;
- Laplace and Cauchy: no k ≤ 32 works.

## Conclusion

- **Keep the team's main model:** Gaussian modulation × learned q·k with one shared σ. Both terms are necessary.
  Distance alone is 1.49× worse and q·k alone 2.34× worse. A free monotone kernel learns the Gaussian back.
- **Use τ = 0.25.** It lowers the test MAE by 7% and the Chamfer distance by 3% at no cost, and stays compatible with
  FAVOR+ and top-k. Per-expert σ gives the same gain but breaks FAVOR+ and shows no geometric pattern.
- **For sparse queries and surface reconstruction, use the compact Wendland kernel.** It is the natural partner of
  top-k routing: at most about 30 of 256 experts are nonzero, top-8 is lossless, and it has the best Chamfer
  distance.
  However, it loses far-field accuracy (uniform MAE +65%), so it does not replace the Gaussian where the whole
  volume matters.
- **Avoid heavy-tailed kernels (Laplace, Cauchy):** the attention is diffuse, the accuracy worse, and there is no
  sparsity.

**Limitations.**

- 4 shapes × 3 seeds; the 2-SE counts are indicative. 509312 was dropped for evaluation cost.
- The training budget is fixed at 100 epochs, so part of the τ effect may be training speed.
- τ = 0.25 and per-expert σ were not combined.
- The compact radius is tied to σ (R = √20 σ). A separately learned R might recover the far field.
- The routing maps are single slices of seed-42 models.
- Timing was measured on an Apple M5 CPU.

**Reproduce** (from the project root; checkpoints are needed for `stats`, `timing` and `figures`):

```bash
python -m src.attention_ablation sweep --device mps   # 120 runs; split across workers with --shapes / --seeds / --models / --out_dir
python -m src.attention_ablation all                  # merge, attention statistics, timing, figures
python -m unittest tests.test_attention_kernels
```

