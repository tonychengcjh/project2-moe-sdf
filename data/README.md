# Local data

This folder contains raw meshes and processed SDF samples. Data files are
ignored by Git; this README is tracked. Cloning the repository does not download
the meshes, ShapeNet archives, extracted models, or generated datasets.

## Final experiment data

The local `data/manifest.json` lists the 13 full-size shapes used for the final comparison.
Each entry identifies the raw source, versioned samples and normalized reconstruction mesh
under `data/`. The 11 Thingi10K meshes are stored as STL files here. The two ShapeNet
instances are the airplane `a1017765200c668c6ecd5ddc73f570a8` and the lamp
`f672eccfe1739e962dcf15e1dea29cf0`. Their selected OBJ and solid BINVOX files are under
`shapenet_raw/`. The small ZIPs under `Shapenet/` contain just the selected members for
these instances and can be used with `--archive_dir data/Shapenet --representation solid-binvox`.
The earlier 64-point lamp smoke test is archived under `data/smoke/`.

The original development inputs are Thingi10K STL files 100026 through 100030, obtained
from the [official raw mesh directory](https://huggingface.co/datasets/Thingi10K/Thingi10K/tree/main/raw_meshes).
Notebook 01 audits all five and prepares **100028**; the other four fail the
geometry checks and remain untouched. All three components of 100028 are kept.

The local bundle also contains ShapeNetCore category archives under
`../moe-sdf-local/data/Shapenet/`:

```text
02691156.zip  airplane
02818832.zip  bed
02933112.zip  cabinet / storage furniture
03046257.zip  clock
03636649.zip  lamp
```

The reported full-size ShapeNet dataset is airplane model
`a1017765200c668c6ecd5ddc73f570a8`, selected for its detailed propeller,
landing-gear and mounted-equipment geometry. It uses the default 32,768 / 8,192 /
8,192 query splits and 4,096 surface samples. Its local processed folder is
`data/processed/shapenet_a1017765200c668c6ecd5ddc73f570a8_seed42_c3be98d46d/`.
The source archive, extracted geometry and processed arrays remain ignored by Git;
the selection and representation choice are recorded in
`configs/shapenet_airplane.json`.

Use `python -m src.shapenet_preprocess --synset_id <category> --model_id <model>`
from the repository root. The command selectively extracts the chosen OBJ and
solid BINVOX into `data/shapenet_raw/`, then sends one accepted representation
through the existing validation, normalization, SDF sampling and export pipeline.
Original OBJ geometry is attempted first; `auto` mode records the rejection and
uses the solid occupancy fallback when the OBJ is not a valid closed solid.

The transferred local bundle at `../moe-sdf-local/data/processed/` contains
processed datasets for 11 Thingi10K shapes: `48495`, `49208`, `66479`, `100028`,
`101341`, `101636`, `255522`, `278455`, `509312`, `789077`, and `1336194`.
`python -m src.train --list_datasets` discovers these folders together with
`data/processed/` and de-duplicates shape 100028's identical data version.

For ordinary handoff, use the much smaller `../moe-sdf-lite/` bundle instead. It contains
five full-split processed datasets: ShapeNet airplane
`a1017765200c668c6ecd5ddc73f570a8` and Thingi10K shapes `100028`, `101636`, `509312`,
and `66479`. These cover complex, multipart, smooth, high-genus, and thin/sharp geometry.
The trainer and sweep runner discover `moe-sdf-lite/data/processed/` automatically. The
bundle contains no raw meshes, category archives, or checkpoints and remains excluded from
Git because the source-dataset terms still apply.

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

Source-object licenses continue to apply. Do not redistribute the Thingi10K
meshes or ShapeNet archives in this Git repository. New shapes retain their
source archive/member, representation, category/model IDs, checksums and geometry
checks in `metadata.json`. The 11-shape bundle supports the current Thingi10K
experiments. The tracked ShapeNet airplane summaries and reconstruction figure
are under `results/shapenet_airplane/`; regenerating them requires the licensed
local archive.
