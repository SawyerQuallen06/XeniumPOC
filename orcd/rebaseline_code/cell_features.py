"""
cell_features.py - shared helpers for fit_ridge.py and train_heads.py.

load_image_features: choose which image features describe each location.
    "cls"        the CLS token (whole ~61 um patch; what everything used so far)       -> dataset.npz["emb"]
    "c4", "c8"   centre-pooled ViT tokens within 4 / 8 um of the patch centre (the cell itself)
    "cls+c8"     concatenations (context + cell)
  Centre tokens come from a _tok embedding run (embed_patches.py --pool-radii 4,8), passed as --feature-file;
  rows are matched to dataset.npz by cell_id.

neighbour_discrimination: the metric for cell specificity. For each cell, rank ONLY the cells within
  `radius_um` of it (its immediate neighbours, ~5-15 candidates) by cost against its expression; report how
  often its own location comes first, vs chance (1 / number of candidates). A model that only knows the
  neighbourhood scores ~chance; cell-specific features lift it.
"""

from pathlib import Path

import numpy as np


def feature_tag(spec, feature_file):
    """'' for the original CLS-from-dataset setup (keeps old folder names), else e.g. 'cls_c8'."""
    if spec == "cls" and not feature_file:
        return ""
    return spec.replace("+", "_")


def load_image_features(z, spec, feature_file=None):
    parts = [p.strip() for p in spec.split("+") if p.strip()]
    if parts == ["cls"] and not feature_file:
        return z["emb"].astype(np.float32)
    if not feature_file:
        raise SystemExit(f"--features {spec} needs --feature-file (embeddings.npz from a _tok embedding run)")
    f = np.load(Path(feature_file).expanduser(), allow_pickle=True)
    pos = {str(c): i for i, c in enumerate(f["cell_id"])}
    ids = z["cell_id"].astype(str)
    missing = [c for c in ids if c not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} dataset cells not in {feature_file}, e.g. {missing[:3]}")
    rows = np.array([pos[c] for c in ids])
    out = []
    for p in parts:
        key = "emb" if p == "cls" else f"emb_{p}"
        if key not in f.files:
            raise SystemExit(f"{feature_file} has no '{key}' (has {f.files}) - rerun embed_patches.py with --pool-radii")
        out.append(f[key][rows].astype(np.float32))
    X = np.hstack(out)
    print(f"image features '{spec}': {X.shape[1]} dims from {feature_file}")
    return X


def neighbour_discrimination(C, xy, radius_um):
    """C: n x n cost inside one window (row i = cell i's expression, column j = location j's image).
    Returns (fraction of cells whose own location is cheapest among locations within radius_um,
             mean chance level, mean number of candidates)."""
    D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    hits, chance, ncand = [], [], []
    for i in range(len(C)):
        cand = np.where(D[i] <= radius_um)[0]
        if len(cand) < 2:
            continue
        c = C[i, cand]
        own = C[i, i]
        rank = (c < own).sum() + ((c == own).sum() - 1) / 2
        hits.append(rank < 1)
        chance.append(1 / len(cand))
        ncand.append(len(cand))
    if not hits:
        return np.nan, np.nan, np.nan
    return float(np.mean(hits)), float(np.mean(chance)), float(np.mean(ncand))
