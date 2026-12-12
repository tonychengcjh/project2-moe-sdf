## Table 6: Eikonal regularization on the ShapeNet airplane

L1 loss alone vs L1 + 0.1 × mean (‖∇s‖ − 1)², seeds 42, 43, 44, 100 epochs. Effect: whether adding the Eikonal term is better / tie / worse (2 SE rule).

| Model | Metric | L1 only | L1 + Eikonal | Change | Effect |
|---|---|---:|---:|---:|---|
| Modulated MoE K=256 | Test MAE | 4.42 ± 0.12 | 6.30 ± 0.49 | +42.5% | worse |
| Modulated MoE K=256 | Near-surface MAE | 5.21 ± 0.24 | 8.08 ± 0.41 | +55.3% | worse |
| Modulated MoE K=256 | Chamfer / floor | 2.187 ± 0.059 | 2.506 ± 0.227 | +14.6% | worse |
| Modulated MoE K=256 | Volume IoU | 0.788 ± 0.006 | 0.724 ± 0.027 | -8.1% | worse |
| Matched MLP | Test MAE | 5.58 ± 0.39 | 6.73 ± 0.48 | +20.7% | worse |
| Matched MLP | Near-surface MAE | 6.07 ± 0.47 | 8.00 ± 0.45 | +31.9% | worse |
| Matched MLP | Chamfer / floor | 2.480 ± 0.186 | 2.276 ± 0.145 | -8.2% | tie |
| Matched MLP | Volume IoU | 0.758 ± 0.015 | 0.761 ± 0.012 | +0.5% | tie |
