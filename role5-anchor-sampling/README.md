# Role 5 · Expert anchor sampling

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
