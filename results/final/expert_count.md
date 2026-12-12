## Table 2: plain vs modulated MoE against the matched MLP, by number of experts

Mean over the 11 Thingi10K shapes of the three-seed mean test MAE (×10⁻³), 100 epochs. Counts: shapes where the MoE is better / tie / worse than the parameter-matched MLP (2 SE rule).

| K | Plain MoE | Modulated MoE | Matched MLP | Plain vs matched | Modulated vs matched |
|---:|---:|---:|---:|---|---|
| 64 | 6.22 | 4.07 | 4.46 | 0/2/9 | 4/6/1 |
| 128 | 5.92 | 3.16 | 4.31 | 0/2/9 | 8/3/0 |
| 256 | 6.36 | 2.63 | 3.99 | 0/2/9 | 9/2/0 |
