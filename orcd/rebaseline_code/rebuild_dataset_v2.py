"""
rebuild_dataset_v2.py - re-baseline step 1: new splits (300-um buffer) + preprocessing fit on TRAINING cells only.

What changed from make_splits.py / preprocess.py (v1):
  * buffer around every tuning/test window: 300 um (v1: 50 um). Same 5 tuning + 10 test windows (reused).
  * the expression preprocessing is fit on train-split cells ONLY (v1: whole slide):
        normalisation target (median counts), per-gene log1p mean/SD, 30-PC PCA
    then applied to every cell. The gene list (panel genes, no controls) and the >= min_counts cell filter are
    fixed rules, not fitted. The split is decided from positions alone, BEFORE anything is fitted.

Outputs in --out (default ~/celljigsaw/rebaseline):
    dataset.npz              cell_id, split, window, x_um, y_um, X_pca, emb (CLS), cell_type, coarse_class,
                             nucleus_area, cell_area, total_counts, settings   (same keys as v1 + extras)
    genes.npz                cell_id, genes, Z (float16, z-scored log expression, train-fit)
    preprocess_model_train.npz
    windows.csv              all evaluation windows (name, split, cx, cy, half, target_cells)
    split_summary.csv, split_map.png

Usage (ORCD CPU job, ~64 GB; see rb_prep.sbatch):
    python rebuild_dataset_v2.py --data ~/celljigsaw/data \
        --embeddings ~/celljigsaw/embeddings/phikon-v2_0.27mpp_224px/embeddings.npz \
        --test-regions ~/celljigsaw/datasets/phikon-v2_0.27mpp_224px/test_regions.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA

COARSE = {
    "Invasive_Tumor": "neoplastic", "Prolif_Invasive_Tumor": "neoplastic", "DCIS_1": "neoplastic",
    "DCIS_2": "neoplastic", "Myoepi_ACTA2+": "epithelial", "Myoepi_KRT15+": "epithelial",
    "Stromal": "connective", "Endothelial": "connective", "Perivascular-Like": "connective",
    "CD4+_T_Cells": "inflammatory", "CD8+_T_Cells": "inflammatory", "B_Cells": "inflammatory",
    "Mast_Cells": "inflammatory", "Macrophages_1": "inflammatory", "Macrophages_2": "inflammatory",
    "IRF7+_DCs": "inflammatory", "LAMP3+_DCs": "inflammatory",
    "Stromal_&_T_Cell_Hybrid": "hybrid", "T_Cell_&_Tumor_Hybrid": "hybrid",
}
CONTROL_PREFIXES = ("NegControl", "BLANK", "Blank", "antisense", "Unassigned", "DeprecatedCodeword",
                    "NegativeControl", "UnassignedCodeword")


# ---------------------------------------------------------------- expression
def load_counts(data):
    import scanpy as sc
    ad = sc.read_10x_h5(Path(data) / "outs" / "cell_feature_matrix.h5", gex_only=False)
    ad.var_names_make_unique()
    if "feature_types" in ad.var:
        ad = ad[:, (ad.var["feature_types"] == "Gene Expression").to_numpy()]
    keep = ~ad.var_names.str.startswith(CONTROL_PREFIXES)
    ad = ad[:, keep]
    X = ad.X.tocsr() if sp.issparse(ad.X) else sp.csr_matrix(ad.X)
    return np.asarray(ad.obs_names.astype(str)), np.asarray(ad.var_names.astype(str)), X.astype(np.float32)


def log_norm(X, target):
    tot = np.asarray(X.sum(1)).ravel()
    return np.log1p((sp.diags(target / np.maximum(tot, 1)) @ X).toarray()).astype(np.float32)


def fit_preprocessing(X, train_rows, n_pcs, clip, chunk=20000):
    tot = np.asarray(X[train_rows].sum(1)).ravel()
    target = float(np.median(tot))
    s1 = np.zeros(X.shape[1]); s2 = np.zeros(X.shape[1])
    for s in range(0, len(train_rows), chunk):
        L = log_norm(X[train_rows[s:s + chunk]], target).astype(np.float64)
        s1 += L.sum(0); s2 += (L ** 2).sum(0)
    n = len(train_rows)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
    Ztr = np.vstack([np.clip((log_norm(X[train_rows[s:s + chunk]], target) - mean) / std, -clip, clip)
                     for s in range(0, len(train_rows), chunk)]).astype(np.float32)
    pca = PCA(n_components=n_pcs, random_state=0).fit(Ztr)
    return {"target_sum": target, "mean": mean.astype(np.float32), "std": std.astype(np.float32),
            "pca_mean": pca.mean_.astype(np.float32), "components": pca.components_.astype(np.float32),
            "evr": pca.explained_variance_ratio_, "clip": clip, "n_train_fit": n}


def transform(X, m, chunk=20000):
    Z = np.empty(X.shape, np.float16)
    P = np.empty((X.shape[0], m["components"].shape[0]), np.float32)
    for s in range(0, X.shape[0], chunk):
        z = np.clip((log_norm(X[s:s + chunk], m["target_sum"]) - m["mean"]) / m["std"], -m["clip"], m["clip"])
        Z[s:s + chunk] = z.astype(np.float16)
        P[s:s + chunk] = (z - m["pca_mean"]) @ m["components"].T
    return Z, P


# ---------------------------------------------------------------- splits (positions only)
def assign_splits(xy, windows, margin, block, val_frac, val_gap, seed):
    inside = np.full(len(xy), "", dtype=object)
    near = np.zeros(len(xy), bool)
    for _, w in windows.iterrows():
        dx, dy = np.abs(xy[:, 0] - w["cx"]), np.abs(xy[:, 1] - w["cy"])
        inside[(dx <= w["half"]) & (dy <= w["half"])] = w["name"]
        near |= (dx <= w["half"] + margin) & (dy <= w["half"] + margin)
    kind = dict(zip(windows["name"], windows["split"]))
    split = np.array([kind[w] if w else "" for w in inside], dtype=object)
    split[(inside == "") & near] = "buffer"
    free = split == ""
    bx, by = np.floor(xy[:, 0] / block).astype(int), np.floor(xy[:, 1] / block).astype(int)
    blocks = sorted(set(zip(bx[free], by[free])))
    rng = np.random.default_rng(seed)
    vb = set(map(tuple, np.array(blocks)[rng.random(len(blocks)) < val_frac]))
    is_val = np.array([(a, b) in vb for a, b in zip(bx, by)])
    split[free & is_val] = "val"
    split[free & ~is_val] = "train"
    if val_gap > 0 and (split == "val").any():
        d, _ = cKDTree(xy[split == "val"]).query(xy[split == "train"], k=1)
        tr = np.where(split == "train")[0]
        split[tr[d <= val_gap]] = "buffer"
    return split, inside


def split_map(df, windows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"train": "#9ecae1", "val": "#fdae6b", "buffer": "#d9d9d9", "tuning": "#31a354", "test": "#de2d26"}
    fig, ax = plt.subplots(figsize=(11, 11))
    s = df.sample(min(80000, len(df)), random_state=0)
    for k, c in colors.items():
        m = s.split == k
        ax.scatter(s.x_um[m], s.y_um[m], s=0.3, color=c, label=f"{k} ({(df.split == k).sum()})")
    for _, w in windows.iterrows():
        ax.add_patch(plt.Rectangle((w.cx - w.half, w.cy - w.half), 2 * w.half, 2 * w.half, fill=False,
                                   ec="darkgreen" if w.split == "tuning" else "darkred", lw=1.2))
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.legend(markerscale=20, fontsize=8)
    ax.set_title("v2 splits: 300-um buffer, preprocessing fit on train only")
    fig.savefig(path, dpi=140, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- main
def main(a):
    data, out = Path(a.data).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    tuning = pd.read_csv(Path(a.tuning_regions or data / "regions.csv").expanduser())[["name", "cx", "cy", "half"]]
    test = pd.read_csv(Path(a.test_regions).expanduser())[["name", "cx", "cy", "half", "target_cells"]]
    windows = pd.concat([tuning.assign(split="tuning", target_cells=np.nan), test.assign(split="test")],
                        ignore_index=True)
    windows.to_csv(out / "windows.csv", index=False)
    print(f"{len(tuning)} tuning + {len(test)} test windows (reused)")

    # cells: embedding x expression filter x positions
    ids, genes, X = load_counts(data)
    tot = np.asarray(X.sum(1)).ravel()
    keep = tot >= a.min_counts
    print(f"{len(genes)} panel genes; {keep.sum()}/{len(keep)} cells with >= {a.min_counts} counts")
    z = np.load(Path(a.embeddings).expanduser(), allow_pickle=True)
    emb_pos = {str(c): i for i, c in enumerate(z["cell_id"])}
    cells = pd.read_csv(data / "outs" / "cells.csv.gz")
    cells["cell_id"] = cells["cell_id"].astype(str)
    cells = cells.set_index("cell_id")
    rows = [i for i in np.where(keep)[0] if ids[i] in emb_pos and ids[i] in cells.index]
    rows = np.array(rows)
    cid = ids[rows]
    print(f"{len(cid)} cells have counts, an embedding and a centroid")
    xy = cells.loc[cid, ["x_centroid", "y_centroid"]].to_numpy(float)

    split, window = assign_splits(xy, windows, a.margin_um, a.block_um, a.val_frac, a.val_gap_um, a.seed)
    ev = np.isin(split, ["tuning", "test"])
    trn = split == "train"
    d, _ = cKDTree(xy[ev]).query(xy[trn], k=1)
    print(f"check: closest train cell to any tuning/test cell: {d.min():.1f} um (buffer {a.margin_um} um)")
    assert d.min() > a.margin_um * 0.99, "train cells inside the buffer"

    # preprocessing fit on TRAIN cells only, applied to all
    Xc = X[rows]
    m = fit_preprocessing(Xc, np.where(trn)[0], a.n_pcs, a.clip)
    print(f"train-only fit on {m['n_train_fit']} cells: target {m['target_sum']:.1f} counts, "
          f"PCA EVR (first 5) {np.round(m['evr'][:5], 3)}")
    Z, P = transform(Xc, m)
    np.savez(out / "preprocess_model_train.npz", genes=genes, min_counts=a.min_counts, **m)

    types = pd.read_csv(Path(a.cell_types or data / "cell_groups.csv").expanduser())
    tmap = pd.Series(types[types.columns[1]].astype(str).values, index=types[types.columns[0]].astype(str))
    ctype = tmap.reindex(cid).fillna("Unlabeled").to_numpy().astype(str)
    coarse = pd.Series(ctype).map(COARSE).fillna("unknown").to_numpy().astype(str)
    settings = {"version": "v2", "margin_um": a.margin_um, "block_um": a.block_um, "val_frac": a.val_frac,
                "val_gap_um": a.val_gap_um, "seed": a.seed, "min_counts": a.min_counts, "n_pcs": a.n_pcs,
                "preprocessing_fit": "train split only", "counts": pd.Series(split).value_counts().to_dict()}
    np.savez(out / "dataset.npz", cell_id=cid, split=split.astype(str), window=window.astype(str),
             x_um=xy[:, 0], y_um=xy[:, 1], X_pca=P, emb=z["emb"][[emb_pos[c] for c in cid]],
             cell_type=ctype, coarse_class=coarse,
             nucleus_area=cells.loc[cid, "nucleus_area"].to_numpy(float),
             cell_area=cells.loc[cid, "cell_area"].to_numpy(float),
             total_counts=tot[rows], settings=json.dumps(settings))
    np.savez(out / "genes.npz", cell_id=cid, genes=genes, Z=Z)

    df = pd.DataFrame({"split": split, "x_um": xy[:, 0], "y_um": xy[:, 1], "coarse": coarse, "window": window})
    summ = pd.concat([df.split.value_counts().rename("cells"),
                      pd.crosstab(df.split, df.coarse, normalize="index").round(3)], axis=1)
    summ.to_csv(out / "split_summary.csv")
    print(summ.to_string())
    print(df[df.window != ""].groupby("window").size().to_string())
    split_map(df, windows, out / "split_map.png")
    print(f"saved dataset.npz, genes.npz, preprocess_model_train.npz in {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="v2 splits (300-um buffer) + train-only preprocessing.")
    p.add_argument("--data", default="~/celljigsaw/data")
    p.add_argument("--embeddings", default="~/celljigsaw/embeddings/phikon-v2_0.27mpp_224px/embeddings.npz")
    p.add_argument("--test-regions", default="~/celljigsaw/datasets/phikon-v2_0.27mpp_224px/test_regions.csv")
    p.add_argument("--tuning-regions", default=None)
    p.add_argument("--cell-types", default=None)
    p.add_argument("--out", default="~/celljigsaw/rebaseline")
    p.add_argument("--margin-um", type=float, default=300.0)
    p.add_argument("--block-um", type=float, default=500.0)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--val-gap-um", type=float, default=30.0)
    p.add_argument("--min-counts", type=int, default=10)
    p.add_argument("--n-pcs", type=int, default=30)
    p.add_argument("--clip", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
