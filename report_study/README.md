# Normal-aware FPS refinement and report figures

Section 6.3 and Appendix D.5 study a single update to farthest-point sampling (FPS). After assigning each candidate to its nearest FPS anchor, we choose a representative candidate in each cell using both position and surface normal. This exploratory follow-up uses 128 anchors. It is separate from the [seven-sampler comparison](../role5-anchor-sampling/phase5/guide_audit/README.md) in Section 6.2.

## Check the published results

Run these commands from the repository root with Python 3.12. They use the standard library and the archived measurements.

```sh
python -B report_study/verify.py
python -B report_study/paired.py
```

The first command checks the geometric results, the twelve training logs and other report statistics. The second prints the paired comparisons alone. The JSON files in [refined/](refined/) contain configurations, input hashes, 100-epoch histories and evaluation metrics. They do not contain trained weights.

| Report evidence | Files |
|---|---|
| Appendix D.1, Figure 20 and Table 13, near-surface plane error | [165 measurements](anchor_check.csv), [refinement code](anchors.py), [figure](figures/refinement.pdf) |
| Appendix D.3, Table 14, original random and FPS controls | [Three blocks](../role5-anchor-sampling/experiment-records/phase1-paired_training.csv), [other three shapes and width controls](../role5-anchor-sampling/experiment-records/phase2-individual_runs.csv) |
| Appendix D.5, Figure 27 and Table 16 | [Training code](train_refined.py), [12 fits](refined/fits.csv), [paired analysis](paired.py), [figure](figures/fit_changes.pdf) |

The geometry check uses 11 Thingi10K shapes, three seeds and five sampling rules. Near-surface plane MAE averaged 0.01782 for refined FPS and 0.01879 for standard FPS. The trained comparison uses four shapes and seeds 42, 43 and 44. Relative to random sampling, refined FPS changed mean test MAE by +12.4% on Three blocks, -20.9% on the harmonic sphere, -1.5% on the wireframe and -0.9% on the star flake. Only the sphere cleared the report's two-standard-error threshold.

## Regenerate the plots or rerun the study

With the [project dependencies](../requirements.txt) installed, run `python report_study/plots.py` to regenerate report figures in `report_study/figures/` from the recorded results. The separate command `python -B report_study/verify_sampling.py` checks the 455 fits in Section 6.2.

To rerun the geometry and training experiments, prepare the versioned [processed data](../data/README.md) under `data/processed/`. The geometry script rewrites `anchor_check.csv`. The training command below writes to a separate directory so the archived fits remain available for comparison.

```sh
python report_study/anchors.py --data data/processed
python report_study/train_refined.py --out report_study/replay
```

The original training used Apple MPS. Add `--device cpu` to train on CPU. Numerical results can vary by backend. Checkpoints are selected by the lowest validation MAE.
