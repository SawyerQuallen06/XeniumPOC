"""
crop_region.py - cut a matched region out of the Xenium + H&E data and save it.

Two modes (run from XeniumPOC with the venv active):

    1) Look at the whole slide to choose a region:
         python crop_region.py overview
       -> saves C:/data/xenium/overview_cells.png (cell centroids in microns, gridded every 500 um)

    2) Crop a square region (center and size in microns) and save it:
         python crop_region.py crop --center 3000 2500 --size 300 --name region1
       -> saves C:/data/xenium/regions/region1/
            cells.h5ad            raw counts + per-cell info for every cell in the window
            he.npy / he.png       full-resolution H&E crop covering the window
            nuclei_boundaries.csv Xenium nucleus outlines in crop pixels (if the file exists)
            meta.json             window, crop origin, pixel size, alignment matrix
            check_overlay.png     cells drawn on the H&E crop (look at this!)

Nothing here preprocesses expression: cells.h5ad holds raw counts, so later steps
(normalize, log, PCA) start from clean data.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # save figures without opening windows
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import scanpy as sc
import tifffile
import zarr

# ---------------------------------------------------------------- paths
DATA = Path("C:/data/xenium")
OUTS = DATA / "outs"
HE_PATH = DATA / "Xenium_FFPE_Human_Breast_Cancer_Rep1_he_image.ome.tif"
ALIGN_PATH = DATA / "Xenium_FFPE_Human_Breast_Cancer_Rep1_he_imagealignment.csv"
GROUPS_PATH = DATA / "cell_groups.csv"
REGIONS = DATA / "regions"


# ---------------------------------------------------------------- loading helpers
def pixel_size_um():
    """Xenium pixel size in microns (read from experiment.xenium, default 0.2125)."""
    try:
        meta = json.loads((OUTS / "experiment.xenium").read_text())
        return float(meta.get("pixel_size", 0.2125))
    except Exception:
        return 0.2125


def load_cells():
    cells = pd.read_csv(OUTS / "cells.csv.gz")
    cells["cell_id"] = cells["cell_id"].astype(str)
    return cells.set_index("cell_id")


def load_cell_types():
    """Return a Series cell_id -> cell type, or None if cell_groups.csv is missing.
    Assumes the first column is the cell ID and the second is the cell type."""
    if not GROUPS_PATH.exists():
        print(f"[warn] {GROUPS_PATH} not found - continuing without cell types")
        return None
    g = pd.read_csv(GROUPS_PATH)
    id_col, type_col = g.columns[0], g.columns[1]
    print(f"cell types: using column '{id_col}' as ID and '{type_col}' as type")
    return pd.Series(g[type_col].values, index=g[id_col].astype(str), name="cell_type")


def um_to_he(xy_um, A_inv, px):
    """Xenium microns -> H&E pixels.
    Assumes the alignment matrix A maps H&E pixels -> Xenium pixels, so we apply its inverse.
    If check_overlay.png looks shifted/rotated/scaled, swap A_inv for A in crop()."""
    xen_px = np.asarray(xy_um, dtype=float) / px
    homog = np.c_[xen_px, np.ones(len(xen_px))]
    return (A_inv @ homog.T).T[:, :2]


def read_he_crop(x0, y0, x1, y1):
    """Read only the requested window from full-resolution H&E (level 0).
    Returns (crop as H x W x 3 array, (x0, y0) actually used after clipping)."""
    with tifffile.TiffFile(HE_PATH) as tf:
        level = tf.series[0].levels[0]
        axes = level.axes                                   # e.g. 'YXS' or 'SYX'
        H = level.shape[axes.index("Y")]
        W = level.shape[axes.index("X")]
        x0, x1 = max(0, x0), min(W, x1)
        y0, y1 = max(0, y0), min(H, y1)

        z = zarr.open(level.aszarr(), mode="r")
        arr = z if hasattr(z, "shape") else z["0"]

        if axes.index("Y") == 0:                            # Y X S  (channels last)
            crop = np.asarray(arr[y0:y1, x0:x1])
        else:                                               # S Y X  (channels first)
            crop = np.moveaxis(np.asarray(arr[:, y0:y1, x0:x1]), 0, -1)
    return crop, (x0, y0)


# ---------------------------------------------------------------- mode 1: overview
def overview():
    cells = load_cells()
    types = load_cell_types()
    s = cells.sample(min(80_000, len(cells)), random_state=0)

    fig, ax = plt.subplots(figsize=(12, 12))
    if types is not None:
        t = types.reindex(s.index).astype("category")
        known = t.notna().to_numpy()
        ax.scatter(s.x_centroid[~known], s.y_centroid[~known], s=0.3, c="lightgray")
        cmap = plt.get_cmap("tab20")
        for k, cat in enumerate(t.cat.categories):
            m = (t == cat).to_numpy()
            ax.scatter(s.x_centroid[m], s.y_centroid[m], s=0.3, color=cmap(k % 20), label=cat)
        ax.legend(markerscale=15, fontsize=7, loc="upper right", framealpha=0.8)
    else:
        ax.scatter(s.x_centroid, s.y_centroid, s=0.3, c="k")

    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MultipleLocator(500))
    ax.yaxis.set_major_locator(MultipleLocator(500))
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title("Cell centroids (pick a region center from the grid)")
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)

    out = DATA / "overview_cells.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")


# ---------------------------------------------------------------- mode 2: crop
def crop(center, size, name):
    px = pixel_size_um()
    A = np.loadtxt(ALIGN_PATH, delimiter=",")
    A_inv = np.linalg.inv(A)
    cx, cy = center
    half = size / 2

    # 1. cells inside the square window (in Xenium microns)
    cells = load_cells()
    xy = cells[["x_centroid", "y_centroid"]].to_numpy()
    in_win = (np.abs(xy[:, 0] - cx) <= half) & (np.abs(xy[:, 1] - cy) <= half)
    sel = cells[in_win]
    print(f"{len(sel)} cells in the {size:.0f} µm window centered at ({cx:.0f}, {cy:.0f}) µm")
    if len(sel) == 0:
        raise SystemExit("No cells in that window - pick a center inside the tissue (see overview).")

    # 2. H&E crop covering the window (bounding box of the window's corners in H&E pixels)
    corners_um = np.array([[cx - half, cy - half], [cx + half, cy - half],
                           [cx - half, cy + half], [cx + half, cy + half]])
    corners_he = um_to_he(corners_um, A_inv, px)
    bx0, by0 = np.floor(corners_he.min(0)).astype(int)
    bx1, by1 = np.ceil(corners_he.max(0)).astype(int)
    he, (ox, oy) = read_he_crop(bx0, by0, bx1, by1)
    print(f"H&E crop: {he.shape[1]} x {he.shape[0]} px, origin ({ox}, {oy}) in full-res H&E")

    # 3. expression for those cells (raw counts, no preprocessing)
    adata = sc.read_10x_h5(OUTS / "cell_feature_matrix.h5")
    adata.var_names_make_unique()
    adata.obs_names = adata.obs_names.astype(str)
    present = set(adata.obs_names)
    keep = [c for c in sel.index if c in present]
    if len(keep) < len(sel):
        print(f"[warn] {len(sel) - len(keep)} cells in the window have no expression row - dropped")
    region = adata[keep].copy()

    # 4. per-cell info: cell table columns, cell types, coordinates
    region.obs = region.obs.join(sel.loc[keep])
    types = load_cell_types()
    if types is not None:
        region.obs["cell_type"] = types.reindex(region.obs_names).values
        region.obs["cell_type"] = region.obs["cell_type"].astype("category")
        print(f"{region.obs['cell_type'].notna().mean():.1%} of region cells have a cell type")

    xy_um = region.obs[["x_centroid", "y_centroid"]].to_numpy()
    region.obsm["spatial_um"] = xy_um                              # Xenium microns
    region.obsm["he_px"] = um_to_he(xy_um, A_inv, px) - [ox, oy]   # pixels within the H&E crop

    region.uns["crop"] = {
        "center_um": [float(cx), float(cy)],
        "size_um": float(size),
        "he_origin_px": [int(ox), int(oy)],
        "he_shape": list(he.shape),
        "pixel_size_um": px,
        "alignment_matrix": A.tolist(),
    }

    # 5. save
    outdir = REGIONS / name
    outdir.mkdir(parents=True, exist_ok=True)
    region.write_h5ad(outdir / "cells.h5ad")
    np.save(outdir / "he.npy", he)
    plt.imsave(outdir / "he.png", he)

    # optional: Xenium nucleus outlines in crop pixels
    nb_path = next((p for p in [OUTS / "nucleus_boundaries.parquet",
                                OUTS / "nucleus_boundaries.csv.gz"] if p.exists()), None)
    if nb_path is not None:
        nb = pd.read_parquet(nb_path) if nb_path.suffix == ".parquet" else pd.read_csv(nb_path)
        nb["cell_id"] = nb["cell_id"].astype(str)
        nb = nb[nb["cell_id"].isin(set(keep))].copy()
        verts = um_to_he(nb[["vertex_x", "vertex_y"]].to_numpy(), A_inv, px) - [ox, oy]
        nb["x_px"], nb["y_px"] = verts[:, 0], verts[:, 1]
        nb[["cell_id", "x_px", "y_px"]].to_csv(outdir / "nuclei_boundaries.csv", index=False)
        print(f"saved nucleus outlines for {nb['cell_id'].nunique()} cells")
    else:
        print("[info] no nucleus_boundaries file found - skipping outlines")

    with open(outdir / "meta.json", "w") as f:
        json.dump(region.uns["crop"], f, indent=2)

    # 6. overlay check: hollow circles at cell centroids, colored by type
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(he)
    hx, hy = region.obsm["he_px"][:, 0], region.obsm["he_px"][:, 1]
    if "cell_type" in region.obs:
        codes = region.obs["cell_type"].cat.codes.to_numpy()
        ax.scatter(hx, hy, s=40, facecolors="none", edgecolors=plt.get_cmap("tab20")(codes % 20),
                   linewidths=1)
    else:
        ax.scatter(hx, hy, s=40, facecolors="none", edgecolors="lime", linewidths=1)
    ax.axis("off")
    ax.set_title(f"{name}: {region.n_obs} Xenium cells on H&E")
    fig.savefig(outdir / "check_overlay.png", dpi=150, bbox_inches="tight")

    print(f"saved region to {outdir}")


# ---------------------------------------------------------------- CLI
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Crop a matched Xenium + H&E region.")
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("overview", help="plot all cell centroids to choose a region")
    c = sub.add_parser("crop", help="crop and save a region")
    c.add_argument("--center", type=float, nargs=2, required=True, metavar=("X_UM", "Y_UM"))
    c.add_argument("--size", type=float, default=300, help="window width in µm (default 300)")
    c.add_argument("--name", default="region1")
    args = p.parse_args()

    if args.mode == "overview":
        overview()
    else:
        crop(args.center, args.size, args.name)
