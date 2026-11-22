# Local data

This folder contains raw meshes and processed SDF samples. Data files are
ignored by Git; this README is tracked. Cloning the repository does not download
the meshes or generated datasets.

The current local inputs are Thingi10K STL files 100026 through 100030, obtained
from the [official raw mesh directory](https://huggingface.co/datasets/Thingi10K/Thingi10K/tree/main/raw_meshes).
Notebook 01 audits all five and prepares **100028**; the other four fail the
geometry checks and remain untouched. All three components of 100028 are kept.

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
Notebooks 02 and 03 use the latest-dataset pointer to load the generated arrays.

Source-object licenses continue to apply. Do not redistribute the meshes in
this Git repository. New shapes need their own source record and geometry
checks; this development subset does not replace the final ShapeNet and
Thingi10K evaluation.
