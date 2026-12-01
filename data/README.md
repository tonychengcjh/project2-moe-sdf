# Local data

This folder contains raw meshes and processed SDF samples. Data files are
ignored by Git; this README is tracked. Cloning the repository does not download
the meshes or generated datasets.

The original development inputs are Thingi10K STL files 100026 through 100030, obtained
from the [official raw mesh directory](https://huggingface.co/datasets/Thingi10K/Thingi10K/tree/main/raw_meshes).
Notebook 01 audits all five and prepares **100028**; the other four fail the
geometry checks and remain untouched. All three components of 100028 are kept.

The transferred local bundle at `../moe-sdf-local/data/processed/` contains
processed datasets for 11 Thingi10K shapes: `48495`, `49208`, `66479`, `100028`,
`101341`, `101636`, `255522`, `278455`, `509312`, `789077`, and `1336194`.
`python -m src.train --list_datasets` discovers these folders together with
`data/processed/` and de-duplicates shape 100028's identical data version.

Run `notebooks/01_data_preparation.ipynb` from the project environment to generate:

```text
processed/
  latest_dataset.json
  thingi10k_100028_seed42_<fingerprint>/
    samples.npz
    normalized_mesh.npz
    metadata.json
```

The default splits contain 32,768 training, 8,192 validation and 8,192 test
queries, plus 4,096 surface points with outward unit normals. SDF is negative
inside, in normalized coordinates. Metadata records source/code hashes,
normalization, sampling parameters, numerical checks and dependency versions.
Notebook 01 writes the latest-dataset pointer. Notebook 02 can instead select any
discovered dataset by shape ID, which also works with the transferred bundle.

Source-object licenses continue to apply. Do not redistribute the meshes in
this Git repository. New shapes need their own source record and geometry
checks. The 11-shape bundle supports the current Thingi10K experiments but does
not replace any ShapeNet evaluation required by the final project specification.
