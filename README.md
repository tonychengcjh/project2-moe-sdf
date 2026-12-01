# Project 2: Mixture-of-Experts Signed Distance Fields

Columbia Data Mining · Fall 2026

This project compares an attention-based mixture of local geometry experts with a coordinate MLP for per-shape signed-distance fitting.

## Current status

The preprocessing pipeline, MLP baseline, shared trainer, and core MoE model are implemented. The local handoff bundle contains processed Thingi10K data for 11 shapes. A fresh 100-epoch baseline verification on shape `100028` completed on 2026-11-30 with 8,641 parameters, validation MAE `0.00330753`, test MAE `0.00326154`, and test MSE `3.31897e-05`.

The repository also contains the team's larger 300-epoch, three-seed experiment tables under `results/epochs300/`. Those results use a different, larger MLP configuration and should not be mixed with the small reproducibility run above.

## Setup

Use Python 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` contains the direct dependencies, including PyTorch. `requirements-lock.txt` records the full tested macOS arm64 environment. CUDA users may need the platform-specific PyTorch installation command from pytorch.org.

Raw meshes, processed arrays, checkpoints, and the transferred `moe-sdf-local/` bundle are intentionally excluded from Git.

## Baseline quick start

Place the transferred bundle at `moe-sdf-local/` in the repository root. The trainer scans both `data/processed/` and `moe-sdf-local/data/processed/` and removes duplicate data versions.

List the available datasets:

```bash
python -m src.train --list_datasets
```

Run the canonical small MLP baseline on any discovered shape:

```bash
python -m src.train --model mlp --shape_id 100028 \
  --hidden_dim 64 --hidden_layers 3 --activation softplus \
  --epochs 100 --batch_size 512 --learning_rate 0.001 --seed 42
```

The canonical settings are also recorded in `configs/baseline_mlp.json`. Training uses shuffled mini-batches, Adam, L1 loss, validation-MAE checkpoint selection, and exactly one final test evaluation. Each run writes its best checkpoint under `checkpoints/`, configuration and history under `results/runs/`, and one summary row to `results/metrics.csv`.

For a bundle in another location, either repeat `--processed_root /path/to/processed` on the command line or set `MOE_SDF_PROCESSED_ROOT` to the directory containing the processed dataset folders.

## Data protocol

Each shape has independent training, validation, and test query splits plus surface points and outward normals. The default preprocessing export contains:

- 32,768 training, 8,192 validation, and 8,192 test queries.
- 4,096 surface points with outward unit normals.
- Uniform queries in `[-1, 1]^3` and near-surface samples at Gaussian scales `0.005` and `0.03`.
- Negative SDF values inside the normalized mesh and positive values outside.

See `data/README.md` and notebook 01 for mesh checks, normalization, sign validation, and export provenance.

## Notebooks

| Notebook | Purpose | Status |
|---|---|---|
| [01 Data preprocessing](notebooks/01_data_preparation.ipynb) | Mesh audit, normalization, SDF sampling, plots, export | Implemented |
| [02 Baseline](notebooks/02_baseline.ipynb) | Dataset discovery, MLP training, metrics, curves, slices | Implemented |
| [03 Core MoE](notebooks/03_moe_sdf.ipynb) | Core MoE and matched-MLP comparison | Implemented |
| [04 Attention ablations](notebooks/04_attention_ablation.ipynb) | Kernel configurations and weight checks | Configuration scaffold |
| [05 Efficient queries](notebooks/05_efficient_attention.ipynb) | Geometry-only cached aggregation check | Partial |
| [06 Expert sampling](notebooks/06_expert_sampling.ipynb) | Random/FPS sampling and coverage | Partial |
| [07 Results](notebooks/07_results_and_visualization.ipynb) | Results schema and reporting | Reporting scaffold |

Notebook 02 defaults to `RUN_TRAINING = False` so “Run All” does not silently start an experiment. Set it to `True` after selecting `TARGET_SHAPE`.

## Source layout

```text
src/data_utils.py        STL parsing and sampling helpers
src/preprocessing.py     geometry validation, SDF labeling, and export
src/models.py            MLPSDF, MoESDF, model registry, parameter matching
src/train.py             dataset discovery, shared training/evaluation, CLI
configs/                 canonical experiment configurations
notebooks/               experiment notebooks
tests/                   preprocessing, model, trainer, and evaluation tests
docs/                    project handoff document
results/                 shareable metrics, summaries, and figures
data/                    local raw and processed data, ignored by Git
```

## Verification

```bash
python -m unittest discover -s tests -v
```

The current suite contains 42 tests covering preprocessing, deterministic sampling, dataset discovery, MLP/MoE construction and gradients, checkpoint round-trips, training improvement, metrics, reconstruction, and sweep summaries.

## Remaining project work

The baseline portion is reproducible on the 11 local Thingi10K shapes. Remaining work is the broader project scope: any required ShapeNet experiments, unfinished attention/sampling/efficient-query ablations, final reconstruction analysis, and the report. Source-data licenses still apply; do not commit raw or processed datasets directly to ordinary Git history.

## Collaboration

Work on a feature branch, review `git status`, run the test suite, and open a pull request. Do not commit local datasets, environments, or checkpoints. See `docs/PROJECT_HANDOFF.docx` for the dated project snapshot and ownership notes.
