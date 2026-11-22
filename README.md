# Project 2: Mixture-of-Experts Signed Distance Fields

Columbia Data Mining · Fall 2026

This project compares an attention-based mixture of local geometry experts with a coordinate MLP for per-shape signed distance fitting.

**Current status:** the real-mesh preprocessing pipeline is implemented. Notebook 01 audits the five downloaded STL files, prepares Thingi10K shape `100028`, generates independent SDF splits, visualizes the data, and exports a verified dataset. All seven notebooks and the [handoff document](docs/PROJECT_HANDOFF.docx) are in English. Baseline/MoE training remains to be implemented; no model performance results are claimed.

## Start here

The local `.venv` has been prepared. On another machine, use Python 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

Open `notebooks/01_data_preparation.ipynb`, select the project environment, and **Run All**. The input STL files must be available under `data/`; they are intentionally excluded from Git.

`requirements.txt` pins direct dependencies. `requirements-lock.txt` records the full tested macOS arm64 / Python 3.12 environment; cross-platform wheel availability may differ. PyTorch is not yet installed because training is the next milestone.

## Notebooks

| Notebook | What it does | Status |
|---|---|---|
| [01 Data preprocessing](notebooks/01_data_preparation.ipynb) | Mesh audit, orientation, normalization, SDF sampling, plots, export and reload | Complete for the selected Thingi10K mesh |
| [02 Baseline](notebooks/02_baseline.ipynb) | Loads processed data, defines an MLP experiment and error metrics | Model/training scaffold |
| [03 Core MoE](notebooks/03_moe_sdf.ipynb) | Loads processed data, specifies expert tensors and distance modulation | Model/training scaffold |
| [04 Attention ablations](notebooks/04_attention_ablation.ipynb) | Kernel experiment configurations and weight checks | Experiment scaffold |
| [05 Efficient queries](notebooks/05_efficient_attention.ipynb) | Verifies geometry-only cached aggregation | Algebra example; learned efficient model pending |
| [06 Expert sampling](notebooks/06_expert_sampling.ipynb) | Random/FPS sampling and independent sphere coverage probes | Sampling examples ready; model experiments pending |
| [07 Results](notebooks/07_results_and_visualization.ipynb) | Checks the real-metrics schema and describes reconstruction figures | Reporting scaffold; no model metrics yet |

The later notebooks intentionally leave training disabled and raise `NotImplementedError` if an unimplemented training path is enabled. Their successful default execution does not mean training has been completed.

## Preprocessing outputs

The default selection is `100028.stl`: 120 vertices, 228 triangles, three disjoint closed components, all retained. The other four meshes fail quality checks and are not silently repaired. Source meshes remain unchanged.

The pipeline rejects open/nonmanifold/degenerate/self-intersecting or nested geometry, normalizes the longest bounding-box side to 1.6, and orients each component outward. Distances are computed in float64 against triangle interiors and edges; Open3D ray parity supplies the sign. This avoids float32 closest-point cancellation observed on skinny faces. It is an O(NF) ground-truth preprocessing method, not a neural-query speed benchmark.

Checks include outward/inward face probes, surface-zero distances, exterior probes, independent winding-number sign agreement, finite values, normalized surface normals, split separation, and export/reload checksums. Numerical checks are not a formal certificate for arbitrary meshes.

Default samples:

- Training: 32,768; validation: 8,192; test: 8,192.
- Surface candidate points/normals: 4,096.
- Half of each query split is uniform in `[-1, 1]^3`; half is surface sampling plus Gaussian noise at scales 0.005 and 0.03. Gaussian samples are not clipped.
- Independent random streams and near-surface anchors for each split; seed 42.
- SDF is negative inside and positive outside, in normalized coordinates.

Exports go to `data/processed/thingi10k_100028_seed42_<fingerprint>/`:

```text
samples.npz             x_*, sdf_*, region_*, surface_points, surface_normals
normalized_mesh.npz     normalized, outward-oriented triangle geometry
metadata.json           configuration, source/code hashes, validation and versions
```

`data/processed/latest_dataset.json` points notebooks 02/03 to the current export. Identical reruns reuse matching artifacts; changed source/config/code/software selects a new directory. Corrupted or mismatched existing arrays are rejected rather than overwritten.

Tracked diagnostic outputs:

- `results/data_quality_report.json`: audits of all five input files.
- `results/data_preparation/`: normalized mesh, SDF distributions and slices.
- `results/notebook_execution.json`: notebook execution status, not training benchmarks.

## Source layout

```text
src/data_utils.py        STL parsing, basic checks, surface/analytic sphere sampling
src/preprocessing.py     complete geometry validation, SDF labeling and export
notebooks/              English experiment notebooks
configs/                future model experiment settings
tests/                  preprocessing regression tests
docs/                   English project handoff
results/                small shareable diagnostics and later model results
data/                   local raw and processed data, ignored by Git
```

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests cover analytic box distances/signs, triangle interior/edge/vertex distances, skinny faces, outward orientation correction, rejection of invalid/intersecting/nested meshes, deterministic disjoint sampling, unit normals, export roundtrips, safe reruns, and corruption detection. Notebook 01 also validates the actual selected mesh.

## Next milestone

Implement `MLPSDF` in `src/models.py` and a shared trainer in `src/train.py`, then connect notebook 02. Select checkpoints using validation MAE and reserve the test split for final evaluation. Record data version, seed, parameters, hardware, timing and code provenance. Add MoE only after the baseline runs reliably.

The project still needs broader ShapeNet and Thingi10K experiments, attention/sampling ablations, a learned efficient-query variant, reconstruction metrics and the final report. The current single-shape development run is not a complete course submission.

## Collaboration

Create a feature branch, commit code/configuration changes, and open a pull request. Each contributor integrates their module against the shared interfaces. Dataset files, checkpoints, environments and credentials are excluded from Git. Team members must separately obtain the source data or rerun preprocessing from the downloaded shape IDs.

The latest committed revision may still contain only the initial scaffold. Before handing off through GitHub, check `git status`, review local changes and ensure the intended files have been committed and pushed. See the handoff document for the dated snapshot.
