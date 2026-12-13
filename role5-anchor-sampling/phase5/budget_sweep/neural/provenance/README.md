# Training provenance and independent checkpoint verification

The full sweep contains 260 formal fits across 13 shapes, four samplers and five expert budgets. Each fit uses seed 42 and 100 epochs. The checkpoint with the lowest validation MAE supplies the test metrics.

| Formal fits | Count | Evidence |
|---|---:|---|
| Completed before splitting the workload | 72 | `assignments/completed_at_split.csv` |
| Original assignment completed on the Apple M4 | 94 | `assignments/assigned_local.csv`, `logs/m4_original.log` |
| Completed on the Apple M5, independently evaluated on the M4 | 87 | `assignments/verified_subset.csv`, `receipts/verified_formal.csv`, `logs/m5_formal.log` |
| Transferred from the M5 assignment and trained on the M4 | 7 | `assignments/assigned_takeover.csv`, `receipts/missing.csv`, `logs/m4_takeover.log` |

The original M5 assignment contained 94 cells. Its 87 completed cells and the seven transferred cells partition that assignment. All seven used K=512. They cover shape 66479 with FPS, Poisson-disk sampling and Random, and shape 789077 with all four samplers. Shape 66479 with FPS was interrupted on the M5 and started again from epoch 1 on the M4. `receipts/m4_completion.json` records the combined local count of 173. The per-fit checkpoint checksums and independently recomputed scores are in `receipts/verified_local.csv` with its `receipts/local_validation.json` receipt. The 87 independently verified M5 models bring the total to 260. The formal weights, metrics and full histories are in the adjacent `../models/` archives.

The first 72 formal fits include 56 previously trained models and 16 new fits. The 56 comprise all 52 K=128 configurations and four historical fits for shape 100028 at K=64 and 256. `assignments/split.json` records how the remaining workload was balanced by estimated processing time.

## Cross-machine check

All 87 returned M5 fits passed input, source, anchor, training-history and checkpoint checks. Restoring their weights on the M4 produced a maximum absolute difference of zero for validation MAE and for every reported test metric. Per-fit comparisons and equipment information appear in `receipts/verified_formal.csv`.

The additional M5 calibration repeats an already counted M4 formal fit for shape 100028, FPS, K=32. The independently trained models both selected epoch 96 and obtained test MAE 0.004177449271082878. Their measured difference is zero for this configuration. The sweep still has one training seed per formal cell. See `receipts/verified_calibration.csv` and `logs/m5_calibration.log`. Only this extra M5 calibration has its weights stored here, in `calibration/fits/`. The M4 reference is in the K=32 formal archive.

## Re-evaluate the 260 published models

Use Apple Silicon macOS with native arm64 Python 3.12. The experiment used Python 3.12.13, PyTorch 2.15.0, NumPy 2.5.5 and SciPy 1.18.1 with MPS. Supply the team's existing processed data on disk. Each required versioned shape directory contains `samples.npz` and `metadata.json`. `receipts/original_bundle_SHA256SUMS` lists the original input file digests, and the evaluator checks the arrays against their metadata and the training records.

Run the following from this `provenance` directory. Set `TEAM_PROCESSED` to the absolute path of the existing `data/processed` folder.

```bash
python3.12 -m venv /tmp/role5-replay-env
/tmp/role5-replay-env/bin/python -m pip install -r source/requirements-macos.txt
/tmp/role5-replay-env/bin/python -B check_published.py --processed "$TEAM_PROCESSED"
```

The command checks the original artifact digests and reloads the 173 models from the M4 ledger plus 87 models trained on the M5. It uses the source-specific verifiers for the different historical record formats, and separately reloads the extra M5 calibration model. Select `--scope m4` or `--scope m5` to evaluate one group. The default uses a temporary directory. Add `--out /path/to/new/receipt-directory` to retain the verification tables. The permitted absolute score difference for re-evaluation of identical weights is `1e-6`.

## Repeat a training assignment

The exact frozen training sources, sampler and friend runner are under `source/`. For a clean repeat of the 87 completed M5 cells, use a new directory and the same Python environment. Run these commands from `provenance`.

```bash
run_dir=$(mktemp -d "${TMPDIR:-/tmp}/role5-training.XXXXXX")
cp -R source/. "$run_dir/"
cp assignments/verified_subset.csv "$run_dir/assigned_friend.csv"
cp assignments/calibration.csv "$run_dir/calibration.csv"
mkdir -p "$run_dir/data"
ln -s "$TEAM_PROCESSED" "$run_dir/data/processed"
/tmp/role5-replay-env/bin/python -B "$run_dir/friend_run.py" --mode calibration --device mps
/tmp/role5-replay-env/bin/python -B "$run_dir/friend_run.py" --mode formal --device mps
```

Using `assignments/assigned_takeover.csv` in place of `assignments/verified_subset.csv` runs the seven transferred cells under the same training configuration. The original workspace used the adjacent `../run.py` for these M4 fits. The recorded local queue script is `source/resume_local.py`.

For the original unpacked M5 handoff, `verify_partial.py` accepts `--bundle` (the original complete local friend package), `--returned` (the returned `role5_friend` folder), `--local-runs` (the M4 ledger with its sibling `fits/` folder) and `--out` (a separate acceptance folder). It records the completed subset, the exact missing cells and the full per-fit receipt while preserving the original assignment and the source files.
