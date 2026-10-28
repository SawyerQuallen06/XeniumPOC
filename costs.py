"""
costs.py - build the two structure cost matrices for a region (novoSpaRc style).

  C_cell : kNN graph on cells in PCA space  -> shortest paths -> normalize (-> center)
  C_loc  : kNN graph on location centroids  -> shortest paths -> normalize (-> center)

Edge weights (set separately for each side):
  connectivity : every edge = 1, so distances are HOP COUNTS (novoSpaRc default)
  distance     : every edge = its real length, so distances are path lengths
                 (PCA units for cells, H&E pixels for locations)

Locations (Stage A, "oracle board"): the region's own Xenium cells, placed on the H&E crop.
  --loc-source cell     use the Xenium cell centroid (obsm["he_px"])
  --loc-source nucleus  use the Xenium NUCLEUS centroid (mean of nuclei_boundaries.csv vertices),
                        closer to what an H&E nucleus segmentation would give

Usage (from XeniumPOC, venv active; needs regions/<name>/cells_processed.h5ad from preprocess.py):
    python costs.py --name region1
    python costs.py --name region1 --k-cell 15 --k-loc 8 --weights-cell distance --weights-loc distance
    python costs.py --name region1 --loc-source nucleus --no-center

Outputs (in regions/<name>/):
    costs_<tag>.npz          C_cell, C_loc, cell_ids, loc_xy, and all settings
    costs_<tag>_check.png    diagnostics: distributions, expression-vs-space agreement, location graph on H&E
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.neighbors import kneighbors_graph
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("C:/data/xenium")
REGIONS = DATA / "regions"


# ---------------------------------------------------------------- core builder
def knn_shortest_paths(X, k, weights, metric="euclidean", label=""):
    """kNN graph on the rows of X -> all-pairs shortest paths.
    weights='connectivity' gives hop counts; weights='distance' gives path lengths."""
    A = kneighbors_graph(X, n_neighbors=k, mode=weights, metric=metric, include_self=False)
    if weights == "distance":
        # zero-length edges (duplicate points) would be treated as missing edges - nudge them
        A.data = np.maximum(A.data, 1e-12)

    n_comp, _ = connected_components(A, directed=False)
    D = dijkstra(A, directed=False, unweighted=(weights == "connectivity"))

    n_inf = np.isinf(D).sum()
    frac_inf = n_inf / D.size
    if n_inf:
        D[np.isinf(D)] = D[np.isfinite(D)].max()          # novoSpaRc: clip to largest finite distance
    print(f"[{label}] k={k}, weights={weights}, metric={metric}: "
          f"{n_comp} connected component(s), {frac_inf:.2%} disconnected pairs"
          + ("  <-- consider a larger k" if n_comp > 1 else ""))
    return D, {"components": int(n_comp), "frac_disconnected": float(frac_inf)}


def normalize(D, center):
    D = D / D.max()
    if center:
        D = D - D.mean()
    return D.astype(np.float32)


# ---------------------------------------------------------------- locations
def location_centroids(region, outdir, source):
    """Return (n_cells, 2) location coordinates in H&E crop pixels, in region.obs order."""
    if source == "cell":
        return np.asarray(region.obsm["he_px"], dtype=float)

    nb_path = outdir / "nuclei_boundaries.csv"
    if not nb_path.exists():
        raise SystemExit("--loc-source nucleus needs nuclei_boundaries.csv in the region folder "
                         "(fetch nucleus boundaries, then rerun crop_region.py).")
    nb = pd.read_csv(nb_path)
    nb["cell_id"] = nb["cell_id"].astype(str)
    cent = nb.groupby("cell_id")[["x_px", "y_px"]].mean()

    ids = region.obs_names.astype(str)
    missing = ids.difference(cent.index)
    if len(missing):
        print(f"[warn] {len(missing)} cells have no nucleus outline - using their cell centroid instead")
    xy = np.asarray(region.obsm["he_px"], dtype=float).copy()
    has = ids.isin(cent.index)
    xy[has] = cent.loc[ids[has]].to_numpy()
    return xy


# ---------------------------------------------------------------- diagnostics
def diagnostics(C_cell, C_loc, loc_xy, k_loc, weights_loc, outdir, tag):
    # sample pairs to compare expression distance with spatial distance
    n = C_cell.shape[0]
    rng = np.random.default_rng(0)
    i = rng.integers(0, n, 50_000)
    j = rng.integers(0, n, 50_000)
    keep = i != j
    i, j = i[keep], j[keep]
    rho = spearmanr(C_cell[i, j], C_loc[i, j]).correlation
    print(f"expression-vs-space agreement (Spearman rho over sampled pairs): {rho:.3f}")
    print("  -> how well 'similar expression = nearby' holds in this region "
          "(near 0: the structure term carries little signal)")

    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    ax[0].hist(C_cell[np.triu_indices(n, 1)], bins=50, alpha=0.6, label="C_cell")
    ax[0].hist(C_loc[np.triu_indices(n, 1)], bins=50, alpha=0.6, label="C_loc")
    ax[0].set_title("distance distributions (normalized)")
    ax[0].legend()

    ax[1].hist2d(C_loc[i, j], C_cell[i, j], bins=40, cmap="viridis")
    ax[1].set_xlabel("location distance")
    ax[1].set_ylabel("expression distance")
    ax[1].set_title(f"expression vs space (Spearman rho = {rho:.2f})")

    he_path = outdir / "he.npy"
    if he_path.exists():
        ax[2].imshow(np.load(he_path))
    A = kneighbors_graph(loc_xy, n_neighbors=k_loc, mode="connectivity", include_self=False).tocoo()
    for a, b in zip(A.row, A.col):
        ax[2].plot([loc_xy[a, 0], loc_xy[b, 0]], [loc_xy[a, 1], loc_xy[b, 1]], c="lime", lw=0.4)
    ax[2].scatter(loc_xy[:, 0], loc_xy[:, 1], s=3, c="yellow")
    ax[2].set_title(f"location kNN graph (k={k_loc}) on H&E")
    ax[2].axis("off")

    fig.tight_layout()
    out = outdir / f"costs_{tag}_check.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
    return float(rho)


# ---------------------------------------------------------------- main
def main(a):
    outdir = REGIONS / a.name
    region = sc.read_h5ad(outdir / "cells_processed.h5ad")
    n = region.n_obs
    print(f"{a.name}: {n} cells")

    # cell side: kNN in PCA space
    X = np.asarray(region.obsm["X_pca"])[:, :a.n_pcs]
    D_cell, info_cell = knn_shortest_paths(X, a.k_cell, a.weights_cell, a.metric, label="cells")

    # location side: kNN on centroids in H&E crop pixels
    loc_xy = location_centroids(region, outdir, a.loc_source)
    D_loc, info_loc = knn_shortest_paths(loc_xy, a.k_loc, a.weights_loc, "euclidean", label="locations")

    center = not a.no_center
    C_cell = normalize(D_cell, center)
    C_loc = normalize(D_loc, center)

    tag = a.tag or (f"kc{a.k_cell}{a.weights_cell[0]}_kl{a.k_loc}{a.weights_loc[0]}"
                    f"_{a.loc_source}" + ("" if center else "_nocenter"))
    rho = diagnostics(C_cell, C_loc, loc_xy, a.k_loc, a.weights_loc, outdir, tag)

    settings = {
        "k_cell": a.k_cell, "weights_cell": a.weights_cell, "metric_cell": a.metric,
        "n_pcs": a.n_pcs, "k_loc": a.k_loc, "weights_loc": a.weights_loc,
        "loc_source": a.loc_source, "centered": center,
        "cells_graph": info_cell, "locations_graph": info_loc,
        "expression_space_spearman": rho,
    }
    out = outdir / f"costs_{tag}.npz"
    np.savez(out, C_cell=C_cell, C_loc=C_loc,
             cell_ids=np.array(region.obs_names, dtype=object), loc_xy=loc_xy,
             settings=json.dumps(settings))
    print(f"saved {out}")
    print("Row/column i of both matrices = region cell i (unshuffled; the dissection step shuffles later).")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build C_cell and C_loc for a region.")
    p.add_argument("--name", default="region1")
    p.add_argument("--k-cell", type=int, default=10, help="neighbors per cell in PCA space")
    p.add_argument("--k-loc", type=int, default=6, help="neighbors per location in the tissue")
    p.add_argument("--weights-cell", choices=["connectivity", "distance"], default="connectivity")
    p.add_argument("--weights-loc", choices=["connectivity", "distance"], default="connectivity")
    p.add_argument("--metric", choices=["euclidean", "cosine"], default="euclidean",
                   help="distance used to find cell neighbors in PCA space")
    p.add_argument("--n-pcs", type=int, default=30, help="how many PCA components to use")
    p.add_argument("--loc-source", choices=["cell", "nucleus"], default="cell")
    p.add_argument("--no-center", action="store_true", help="skip subtracting the mean")
    p.add_argument("--tag", default=None, help="custom name for the output files")
    main(p.parse_args())
