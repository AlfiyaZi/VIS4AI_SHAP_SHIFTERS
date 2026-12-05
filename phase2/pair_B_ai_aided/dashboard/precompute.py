"""One-off precompute for the Phase II dashboard (run once, ~8 min on CPU; output is gitignored).

Maps of all 30,248 stays (UMAP, cosine), drawn with more room between points than the Phase I map
(min_dist 0.5, spread 1.5) so dense regions stay readable:
  * Model A: its 127-D vector (same encoding as Phase I)
  * Model B: mean-centred embeddings at layers 0, 6 and 12, each initialised with the previous layout
    so the three panels stay comparable
Phase I's own Model A map (cohort umap_x / umap_y) stays available in the dashboard as well.

Needs: shared/data_cache/phase2_model_b_layers.npy (scripts/01_embed_layers.py).
Writes: outputs/dashboard_umap_B.parquet (columns A_x/A_y and L{layer}_x/_y)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import umap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import CACHE, OUT, ModelA, l2n, load_cohort, record_values  # noqa: E402

UMAP_ARGS = dict(n_neighbors=30, min_dist=0.5, spread=1.5, metric="cosine", random_state=0)
LAYERS = [0, 6, 12]
df = load_cohort()
res = {"encounter_id": df["encounter_id"].to_numpy()}

xa = ModelA(df).encode([record_values(r) for r in df.to_dict("records")])
xy = umap.UMAP(**UMAP_ARGS).fit_transform(xa)
res["A_x"], res["A_y"] = xy[:, 0], xy[:, 1]
print("Model A done", flush=True)

layers = np.load(CACHE / "phase2_model_b_layers.npy", mmap_mode="r")
init = "spectral"
for layer in LAYERS:
    x = l2n(np.asarray(layers[:, layer, :], dtype=np.float32))
    x = x - x.mean(0)
    xy = umap.UMAP(init=init, **UMAP_ARGS).fit_transform(x)
    res[f"L{layer}_x"], res[f"L{layer}_y"] = xy[:, 0], xy[:, 1]
    init = xy
    print("Model B layer", layer, "done", flush=True)
pd.DataFrame(res).to_parquet(OUT / "dashboard_umap_B.parquet", index=False)
print("wrote", OUT / "dashboard_umap_B.parquet")
