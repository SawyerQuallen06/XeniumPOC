"""
dissect.py - turn a region into a puzzle: shuffle the cells, hide their positions,
simulate "sorter" features, and save the answer key separately.

Board (locations, NOT shuffled)          Pieces (cells, shuffled)
  C_loc (from costs.py)                    C_cell, reordered with the same permutation
  loc_xy   positions (H&E crop px)         X_pca, cell_type (expression-derived, fair to use)
  loc_size nucleus area (um^2)             piece_size  = true size  x log-normal noise
  loc_color mean RGB of the nucleus in H&E piece_color = true color + global shift + per-cell noise

Answer key:  true_loc[i] = the board location that piece i came from.

Stage A ("oracle board") caveats - written down so they are not forgotten:
  * locations are the region's own Xenium cells, so the problem is exactly one-to-one
  * loc_size comes from Xenium's DAPI segmentation, not an H&E segmentation
  * the sorter simulation is crude: real sorter size/color are different measurements, not noisy copies

Usage (from XeniumPOC, venv active; needs cells_processed.h5ad and a costs_<tag>.npz):
    python dissect.py --name region1
    python dissect.py --name region1 --costs kc10c_kl6c_cell --seed 1 --size-noise 0.3 --color-shift 20

Output (regions/<name>/):
    dissection_<costs>_seed<seed>.npz
    dissection_<costs>_seed<seed>_check.png
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.path import Path as MplPath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("C:/data/xenium")
REGIONS = DATA / "regions"
DEFAULT_COSTS = "kc10c_kl6c_cell"     # the tag costs.py produces with its default settings


def he_um_per_px(region):
    """Microns per H&E pixel, from the alignment matrix (H&E px -> Xenium px) and the Xenium pixel size."""
    crop = region.uns["crop"]
    A = np.asarray(crop["alignment_matrix"], dtype=float)
    scale = np.sqrt(abs(np.linalg.det(A[:2, :2])))       # Xenium px per H&E px
    return float(scale * crop["pixel_size_um"])


def location_colors(he, loc_xy, cell_ids, outdir, radius_px):
    """Mean RGB inside each nucleus: uses the Xenium nucleus outline if available,
    otherwise a small disk around the location."""
    rgb = he[..., :3].astype(float)
    H, W = rgb.shape[:2]
    colors = np.zeros((len(loc_xy), 3))
    n_outline = 0

    outlines = {}
    nb_path = outdir / "nuclei_boundaries.csv"
    if nb_path.exists():
        nb = pd.read_csv(nb_path)
        nb["cell_id"] = nb["cell_id"].astype(str)
        outlines = {cid: g[["x_px", "y_px"]].to_numpy() for cid, g in nb.groupby("cell_id")}

    r = max(1, int(round(radius_px)))
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (dx ** 2 + dy ** 2) <= r ** 2

    for i, ((x, y), cid) in enumerate(zip(loc_xy, cell_ids)):
        v = outlines.get(cid)
        if v is not None and len(v) >= 3:
            x0, y0 = np.floor(v.min(0)).astype(int)
            x1, y1 = np.ceil(v.max(0)).astype(int)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
            if x1 > x0 and y1 > y0:
                gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
                inside = MplPath(v).contains_points(np.c_[gx.ravel(), gy.ravel()])
                if inside.sum() >= 3:
                    colors[i] = rgb[gy.ravel()[inside], gx.ravel()[inside]].mean(0)
                    n_outline += 1
                    continue
        # fallback: disk around the centroid
        xi, yi = int(round(x)), int(round(y))
        ys, xs = yi + dy[disk], xi + dx[disk]
        ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        colors[i] = rgb[ys[ok], xs[ok]].mean(0) if ok.any() else np.nan

    print(f"location colors: {n_outline} from nucleus outlines, "
          f"{len(loc_xy) - n_outline} from a {r}-px disk")
    return colors


def main(a):
    outdir = REGIONS / a.name
    region = sc.read_h5ad(outdir / "cells_processed.h5ad")
    costs = np.load(outdir / f"costs_{a.costs}.npz", allow_pickle=True)

    cell_ids = np.asarray(region.obs_names.astype(str))
    if not np.array_equal(cell_ids, costs["cell_ids"].astype(str)):
        raise SystemExit("costs file and cells_processed.h5ad have different cells/order - rerun costs.py")
    n = len(cell_ids)
    rng = np.random.default_rng(a.seed)
    um_px = he_um_per_px(region)
    print(f"{a.name}: {n} cells | H&E resolution {um_px:.3f} um/px")

    # ---------------- board (locations): unshuffled
    C_loc = costs["C_loc"]
    loc_xy = costs["loc_xy"]
    loc_size = region.obs["nucleus_area"].to_numpy(dtype=float)            # um^2 (Xenium DAPI - oracle)
    he = np.load(outdir / "he.npy")
    loc_color = location_colors(he, loc_xy, cell_ids, outdir, a.color_radius_um / um_px)

    # ---------------- shuffle
    perm = rng.permutation(n)            # piece i came from location perm[i]
    true_loc = perm

    C_cell = costs["C_cell"][np.ix_(perm, perm)]
    X_pca = np.asarray(region.obsm["X_pca"])[perm]
    piece_type = (region.obs["cell_type"].astype(str).to_numpy()[perm]
                  if "cell_type" in region.obs else None)

    # ---------------- simulated sorter features (cell side)
    base_size = (region.obs["cell_area"] if a.piece_size_source == "cell"
                 else region.obs["nucleus_area"]).to_numpy(dtype=float)[perm]
    piece_size = base_size * rng.lognormal(0.0, a.size_noise, n)

    global_shift = rng.normal(0.0, a.color_shift, 3)           # one offset for the whole "instrument"
    piece_color = loc_color[perm] + global_shift + rng.normal(0.0, a.color_noise, (n, 3))
    piece_color = np.clip(piece_color, 0, 255)
    # shape is deliberately not stored: dissociated cells round up

    settings = {
        "costs": a.costs, "seed": a.seed, "n": int(n),
        "size_noise_lognormal_sigma": a.size_noise, "piece_size_source": a.piece_size_source,
        "color_shift_sd": a.color_shift, "global_shift_drawn": global_shift.tolist(),
        "color_noise_sd": a.color_noise, "color_radius_um": a.color_radius_um,
        "he_um_per_px": um_px, "board": "oracle (Xenium cells as locations)",
    }

    out = outdir / f"dissection_{a.costs}_seed{a.seed}.npz"
    np.savez(
        out,
        # pieces - what the algorithm may see about cells
        C_cell=C_cell.astype(np.float32), X_pca=X_pca.astype(np.float32),
        piece_type=np.array(piece_type if piece_type is not None else [], dtype=object),
        piece_size=piece_size, piece_color=piece_color,
        # board - what the algorithm may see about locations
        C_loc=C_loc.astype(np.float32), loc_xy=loc_xy, loc_size=loc_size, loc_color=loc_color,
        # answer key + evaluation-only truth (never feed these to a solver)
        true_loc=true_loc,
        truth_loc_type=np.array(region.obs["cell_type"].astype(str).to_numpy()
                                if "cell_type" in region.obs else [], dtype=object),
        truth_cell_ids=cell_ids,
        he_um_per_px=um_px,
        settings=json.dumps(settings),
    )
    print(f"saved {out}")

    # ---------------- check figure: are pieces realistically different from their true locations?
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ax[0].scatter(loc_size[true_loc], piece_size, s=4, alpha=0.5)
    lim = [0, max(loc_size.max(), piece_size.max())]
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set_xlabel("true location size (um^2)")
    ax[0].set_ylabel("piece (sorter) size")
    ax[0].set_title("size: piece vs its true location")

    for c, col in enumerate(["red", "green", "blue"]):
        ax[1].scatter(loc_color[true_loc, c], piece_color[:, c], s=3, alpha=0.4, color=col, label=col)
    ax[1].plot([0, 255], [0, 255], "k--", lw=0.8)
    ax[1].set_xlabel("true location color")
    ax[1].set_ylabel("piece (sorter) color")
    ax[1].set_title("color: piece vs its true location")
    ax[1].legend(fontsize=7)

    # how identifying are the sorter features on their own? rank of the true location by feature distance
    feat_loc = np.c_[np.log(loc_size), loc_color / 255.0]
    feat_piece = np.c_[np.log(piece_size), piece_color / 255.0]
    mu, sd = feat_loc.mean(0), feat_loc.std(0) + 1e-9
    d = ((((feat_piece - mu) / sd)[:, None, :] - ((feat_loc - mu) / sd)[None, :, :]) ** 2).sum(-1)
    rank = (d < d[np.arange(n), true_loc][:, None]).sum(1)
    ax[2].hist(rank, bins=50)
    ax[2].set_xlabel("rank of true location (0 = best) by size+color distance")
    ax[2].set_title(f"feature-only rank: top-1 {np.mean(rank == 0):.1%}, "
                    f"top-10 {np.mean(rank < 10):.1%} (chance {10 / n:.1%})")
    fig.tight_layout()
    fig.savefig(outdir / f"dissection_{a.costs}_seed{a.seed}_check.png", dpi=150)
    print(f"sorter features alone: true location ranked #1 for {np.mean(rank == 0):.1%} of pieces "
          f"(chance {1 / n:.2%}). If this is near 100%, the perturbation is too weak.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Dissect a region into shuffled pieces + answer key.")
    p.add_argument("--name", default="region1")
    p.add_argument("--costs", default=DEFAULT_COSTS, help="tag of the costs_<tag>.npz to use")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size-noise", type=float, default=0.2, help="log-normal sigma (0.2 ~ +/-20%%)")
    p.add_argument("--piece-size-source", choices=["nucleus", "cell"], default="nucleus",
                   help="what the simulated sorter 'measures' before noise")
    p.add_argument("--color-shift", type=float, default=15.0,
                   help="SD of one global RGB offset (0-255 scale): a different instrument/stain")
    p.add_argument("--color-noise", type=float, default=10.0, help="per-cell RGB noise SD (0-255 scale)")
    p.add_argument("--color-radius-um", type=float, default=3.0,
                   help="disk radius for color when no nucleus outline is available")
    main(p.parse_args())
