# Role 5 · Expert anchor sampling

[Browse the seven-method study](phase5/guide_audit/README.md) · [Download by K](phase5/guide_audit/models/README.md) · [Find a model](phase5/guide_audit/models/index.csv)

## Final seven-sampler study

All 455 fits cover 13 objects, seven samplers and five budgets. Each fit used seed 42 and 100 epochs. The 30-seed coverage experiment and the repeated training experiments use different protocols.

[Seven-sampler results](phase5/guide_audit/neural/results.md) · [Coverage and trained error](phase5/guide_audit/seven_sampler_budgets.pdf) · [Per-model archive index](phase5/guide_audit/model_index.csv) · [Assignment audit](phase5/guide_audit/requirements_audit.md)

The four-sampler matrix below is a subset of this study.

## All 260 trained models across five anchor budgets

The 13 objects in Table 1 have four matched samplers at each of 32, 64, 128, 256 and 512 anchors. Every fit used seed 42 and 100 epochs. The 52 previously reported 128-anchor fits are included in this matrix. The separate cross-machine calibration is excluded.

[Training results and interpretation](phase5/budget_sweep/neural/results.md) · [Trained SDF error curve](phase5/budget_sweep/neural/trained_sdf_by_k.pdf) · [Coverage curve](phase5/budget_sweep/coverage_and_plane_by_k.pdf) · [All model weights and training histories](phase5/budget_sweep/neural/models/) · [Reproduction and verification](phase5/budget_sweep/neural/README.md)

## All 13 report shapes · Four anchor samplers

[Phase 5 results](phase5/README.md) · [Section 6 text and captions](phase5/section6_for_alex.md) · [Coverage by object](phase5/method_comparison.pdf) · [Half-budget comparison](phase5/half_budget_report.md) · [Reproduction](phase5/复现步骤.md)

At 128 anchors, FPS yielded the smallest maximum surface-probe distance on all 11 Thingi10K objects and both ShapeNet objects after averaging 30 sampling seeds per object. Reported alongside the coverage result are independent-probe checks and 52 matched model fits at training seed 42.

## Earlier 11-shape FPS versus random study

[Phase 4 report and report-ready English paragraph](phase4/README.md) · [Coverage versus trained SDF error](phase4/coverage_and_test_mae.pdf) · [Reproduction](phase4/复现说明.md) · [Coverage guarantee](phase4/理论说明.md)

Phase 4 tests 11 Thingi10K shapes using 30 new sampling seeds and extends the seed-42, 100-epoch MoE comparison from four to all eleven shapes. With 128 anchors, FPS reduces the maximum independent surface-probe distance by 45.5% at equal budget. Even against 256 random anchors, 128 FPS anchors reduce the maximum probe distance by 26.4%. The report gives the separate end-to-end MAE comparison for every shape.

## Earlier experiments

Random and farthest-point sampling experiments for the Thingi10K MoE-SDF models. The original experiments used Apple MPS and team baseline commit `c8d6e9ed0253ce537087714d6c7163b1978822dc`. Use the team environment and preprocessed datasets under the repository root. The optional MLP comparison expects the archived `moe-sdf-local` handoff there as well.

Run these commands from this directory after activating the project environment. Keep each phase’s generated records for the next phase.

```sh
mkdir -p 结果/{数据,图表} 第二阶段/结果/{数据,图表}
python 代码/geometry.py
python 代码/train_pairs.py
python 代码/analyze.py
python 第二阶段/代码/phase2.py
python 第二阶段/代码/reconstruction.py
python 第二阶段/代码/summarize.py
python 第三阶段_雪花薄片/代码/train.py
python 第三阶段_雪花薄片/代码/evaluate_pairs.py
```

Phase 1 measures surface coverage on the available shapes and trains paired models on shape 100028. Phase 2 compares three additional shapes at 128 experts using default and shared initial bandwidths. Phase 3 compares 128 and 256 experts on snowflake 48495 using volume IoU, cross-section hole fill and near-surface MAE. The phase 3 evaluator recomputes the 128-expert baseline from phase 2 checkpoints. When the original archived hole-count reference is present, it additionally verifies its checkpoint hashes and counts.
