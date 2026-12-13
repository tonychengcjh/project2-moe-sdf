# Expert anchor sampling interface

`anchor_sampling.sample(surface_pts, normals, K)` returns a pair `(P, N)` of arrays of shape `(K, 3)`. For the default FPS traversal, the first anchor is chosen using seed 42. The optional keyword arguments `method` and `seed` select a different method or initial random state.

| Method key | Implementation used in training |
|---|---|
| `fps` | Farthest-point sampling on the Euclidean candidate positions |
| `random` | Uniform selection of distinct row indices from the common candidate pool |
| `poisson` | Poisson-disk sampling by a random priority order and a tuned exclusion radius |
| `d2` | k-means++ D² seeding, without Lloyd iterations or medoid refinement |
| `kmedoids` | Alternating assignments and exact within-cluster Euclidean medoid updates, capped at six rounds |
| `curvature` | Normal-line variation per unit distance, mixed with uniform mass and sampled without replacement |
| `dpp` | Exact fixed-size spatial block projection DPP with one or two anchors per spatial block |

The three added algorithms and the DPP sampling law are specified in [the extension protocol](guide_audit/extra_methods.md).

Both inputs must be finite real arrays of shape `(L, 3)` in matching row order, with `1 <= K <= L`. Normal directions must correspond to their source surface positions. The adapter copies the selected rows from both inputs in the same order and preserves their input dtypes. The model normalizes the supplied normals when it registers them. Distinct row indices can have coincident coordinates when the candidate pool contains duplicates.

## Connect to the team model

From this phase directory, with the supplied team's frozen `src` package on `PYTHONPATH`, run the snippet below. Set `SAMPLE_NPZ` to a team's processed `samples.npz` file. Role 1 supplies the surface rows and Role 2 consumes the returned anchor arrays.

```python
import os
import numpy as np
import torch
from anchor_sampling import sample
from src.models import MoESDF
from src.run_sweep import MOE_BASE

with np.load(os.environ["SAMPLE_NPZ"], allow_pickle=False) as data:
    P, N = sample(data["surface_points"], data["surface_normals"], 128,
                  method="poisson", seed=42)
    queries = torch.from_numpy(data["x_test"][:4])
config = dict(MOE_BASE, experts=128, anchor_sampling="poisson", seed=42)
model = MoESDF(config, P, N).eval()
with torch.inference_mode():
    prediction = model(queries)
assert prediction.shape == (4, 1) and torch.isfinite(prediction).all()
```

The frozen team model's native selection CLI accepts FPS and Random. The role 5 training adapter passes the selected position/normal arrays directly into `MoESDF` for the original four-method study. The extension runner uses the same construction for the three new methods. The snippet constructs a fresh model for interface demonstration. The verification below restores the actual published weights.

## Recheck all published model inputs

Run from this phase directory with NumPy, SciPy and PyTorch installed. Set `TEAM_PROCESSED` to the project's `data/processed` directory. The checker automatically uses the frozen team source and both sets of model archives under `budget_sweep/neural` and `guide_audit/extension_training`.

```bash
python -B verify_sampling_api.py --processed "$TEAM_PROCESSED"
```

The checker reconstructs the selected indices for 13 shapes, five budgets and seven methods (455 fits). Pass `--scope base` to check only the original 260. It compares source rows, dtype, position buffers and normalized normal buffers against each archived checkpoint, constructs each `MoESDF`, loads its weights and runs four held-out queries. A separate synthetic case checks duplicate positions with different normals, K=1 and K=L. The verification record is in [sampling_api_checks.json](sampling_api_checks.json).
