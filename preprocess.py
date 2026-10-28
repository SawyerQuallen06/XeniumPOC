"""
preprocess.py - expression preprocessing, fit on the whole slide, applied to a region.

Steps
  1. Keep only real genes (drop negative-control probes / codewords / blanks).
     Filter cells with fewer than MIN_COUNTS total counts. In a region, those cells are
     dropped entirely (so their locations leave the board too) - a clean first run.
  2. Total-count normalization + log1p.
     The normalization target is the WHOLE-SLIDE median count, so every region is scaled the same way.
  3. z-score each gene and fit PCA with N_COMPS components on the WHOLE SLIDE.
     Regions are projected onto those same axes, so PCA spaces are comparable across regions.

Usage (from XeniumPOC, venv active):
    python preprocess.py fit                     # fit on the whole slide -> C:/data/xenium/preprocess_model.npz
    python preprocess.py apply --name region1    # apply to regions/region1/cells.h5ad (fits first if needed)

Output for a region:  regions/<name>/cells_processed.h5ad
    layers["counts"]   raw counts (genes only, QC-passed cells)
    X                  log-normalized expression
    layers["zscore"]   z-scored log expression (whole-slide gene means / stds)
    obsm["X_pca"]      PCA coordinates on the whole-slide axes
    obsm["spatial_um"], obsm["he_px"], obs[...]   carried over from crop_region.py
    uns["preprocessing"], uns["dropped_low_count_cells"]
plus regions/<name>/check_pca.png
"""

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scanpy as sc
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- settings
DATA = Path("C:/data/xenium")
OUTS = DATA / "outs"
REGIONS = DATA / "regions"
MODEL = DATA / "preprocess_model.npz"

MIN_COUNTS = 10      # cells with fewer total counts are removed
N_COMPS = 30         # PCA components
CLIP = 10.0          # clip z-scores to [-CLIP, CLIP] (same idea as scanpy's scale(max_value=10))


# ---------------------------------------------------------------- helpers
def genes_only(ad):
    """Keep only 'Gene Expression' features (drops control probes / codewords / blanks)."""
    if "feature_types" in ad.var:
        print("feature types:\n" + ad.var["feature_types"].value_counts().to_string())
        ad = ad[:, (ad.var["feature_types"] == "Gene Expression").to_numpy()].copy()
    return ad


def total_counts(X):
    return np.asarray(X.sum(1)).ravel()


def log_normalize(X, target_sum):
    """Scale each cell to target_sum total counts, then log1p. Returns a dense float32 array."""
    scale = target_sum / np.maximum(total_counts(X), 1)
    if sp.issparse(X):
        Xn = (sp.diags(scale) @ X).toarray()
    else:
        Xn = np.asarray(X) * scale[:, None]
    return np.log1p(Xn).astype(np.float32)


def zscore(L, mean, std, clip):
    return np.clip((L - mean) / std, -clip, clip).astype(np.float32)


# ---------------------------------------------------------------- fit on the whole slide
def fit():
    print("Loading whole-slide expression...")
    ad = sc.read_10x_h5(OUTS / "cell_feature_matrix.h5", gex_only=False)
    ad.var_names_make_unique()
    ad = genes_only(ad)
    print(f"{ad.n_obs} cells x {ad.n_vars} genes")

    totals = total_counts(ad.X)
    keep = totals >= MIN_COUNTS
    print(f"QC: keeping {keep.sum()} / {len(keep)} cells with >= {MIN_COUNTS} counts "
          f"({(~keep).sum()} removed)")
    ad = ad[keep].copy()

    target_sum = float(np.median(totals[keep]))
    print(f"normalization target (median counts per cell): {target_sum:.1f}")

    L = log_normalize(ad.X, target_sum)
    mean = L.mean(0)
    std = L.std(0)
    std[std == 0] = 1.0
    Z = zscore(L, mean, std, CLIP)

    print(f"Fitting PCA ({N_COMPS} components)...")
    pca = PCA(n_components=N_COMPS, random_state=0).fit(Z)
    evr = pca.explained_variance_ratio_
    print(f"variance explained: PC1 {evr[0]:.1%}, first 10 {evr[:10].sum():.1%}, "
          f"all {N_COMPS} {evr.sum():.1%}")

    np.savez(MODEL,
             genes=np.array(ad.var_names, dtype=object),
             target_sum=target_sum, mean=mean, std=std,
             pca_mean=pca.mean_, components=pca.components_, evr=evr,
             min_counts=MIN_COUNTS, clip=CLIP)
    print(f"saved {MODEL}")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(np.arange(1, N_COMPS + 1), evr, "o-")
    ax.set_xlabel("principal component")
    ax.set_ylabel("variance explained")
    ax.set_title("Whole-slide PCA")
    fig.tight_layout()
    fig.savefig(DATA / "pca_variance.png", dpi=150)
    print(f"saved {DATA / 'pca_variance.png'}")


# ---------------------------------------------------------------- apply to a region
def apply(name):
    if not MODEL.exists():
        print("No whole-slide model yet - fitting it first.")
        fit()
    m = np.load(MODEL, allow_pickle=True)
    genes = list(m["genes"])
    target_sum = float(m["target_sum"])
    min_counts = int(m["min_counts"])
    clip = float(m["clip"])

    path = REGIONS / name / "cells.h5ad"
    region = sc.read_h5ad(path)
    region = genes_only(region)

    missing = set(genes) - set(region.var_names)
    if missing:
        raise SystemExit(f"{len(missing)} model genes missing from the region, e.g. {sorted(missing)[:5]}")
    region = region[:, genes].copy()          # same genes, same order as the model

    totals = total_counts(region.X)
    keep = totals >= min_counts
    dropped = region.obs_names[~keep].tolist()
    print(f"{name}: keeping {keep.sum()} / {len(keep)} cells "
          f"({len(dropped)} low-count cells dropped, along with their locations)")
    region = region[keep].copy()

    region.layers["counts"] = region.X.copy()
    L = log_normalize(region.X, target_sum)
    Z = zscore(L, m["mean"], m["std"], clip)
    region.X = L
    region.layers["zscore"] = Z
    region.obsm["X_pca"] = ((Z - m["pca_mean"]) @ m["components"].T).astype(np.float32)

    region.uns["preprocessing"] = {
        "min_counts": min_counts,
        "normalization": "total-count to whole-slide median, then log1p",
        "target_sum": target_sum,
        "zscore": "whole-slide gene mean/std",
        "clip": clip,
        "pca": f"{m['components'].shape[0]} components fit on the whole slide",
    }
    region.uns["dropped_low_count_cells"] = dropped

    out = REGIONS / name / "cells_processed.h5ad"
    region.write_h5ad(out)
    print(f"saved {out}")
    if dropped and (REGIONS / name / "nuclei_boundaries.csv").exists():
        print("[note] nuclei_boundaries.csv still includes the dropped cells - "
              "filter it by the cell IDs in cells_processed.h5ad when you use it")

    # check figure: the region's cells in PC1/PC2, colored by cell type
    pcs = region.obsm["X_pca"]
    fig, ax = plt.subplots(figsize=(7, 6))
    if "cell_type" in region.obs:
        ct = region.obs["cell_type"].astype("category")
        cmap = plt.get_cmap("tab20")
        for k, cat in enumerate(ct.cat.categories):
            sel = (ct == cat).to_numpy()
            ax.scatter(pcs[sel, 0], pcs[sel, 1], s=6, color=cmap(k % 20), label=cat)
        ax.legend(fontsize=6, markerscale=2, bbox_to_anchor=(1.01, 1), loc="upper left")
    else:
        ax.scatter(pcs[:, 0], pcs[:, 1], s=6)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"{name}: cells on whole-slide PCA axes")
    fig.tight_layout()
    fig.savefig(REGIONS / name / "check_pca.png", dpi=150)
    print(f"saved {REGIONS / name / 'check_pca.png'}")


# ---------------------------------------------------------------- CLI
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Whole-slide expression preprocessing.")
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("fit", help="fit normalization, z-score and PCA on the whole slide")
    a = sub.add_parser("apply", help="apply the whole-slide model to a cropped region")
    a.add_argument("--name", default="region1")
    args = p.parse_args()

    if args.mode == "fit":
        fit()
    else:
        apply(args.name)
