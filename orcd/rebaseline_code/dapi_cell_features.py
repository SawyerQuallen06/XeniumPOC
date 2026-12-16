"""
dapi_cell_features.py - a "sorter view" of every cell's nucleus from the Xenium DAPI image, as features.

The honest version of the cropped/deformed-cell experiment: a sorter never sees H&E, so the piece-side image comes
from a DIFFERENT image of the cell - the Xenium DAPI (DNA stain) - not from the H&E pixels the board uses.
For each cell in dataset.npz:
    1. crop the DAPI image around the nucleus (pyramid level 1, 0.425 um/px), mask to the nucleus outline
    2. blur with the sorter's optics (Gaussian, --blur-um)
    3. measure rotation-invariant intensity + chromatin-texture features:
         log_total, log_mean           DNA amount / density           (dye-uptake noise is added at training time)
         cv, p10, p90, skew            how the DNA is distributed       (normalised by the mean: dye-scale free)
         grad, lap                     chromatin texture: edges, granularity
         bright_frac                   fraction of clumped/bright chromatin
       plus geometry (log_area, ecc), saved but NOT used by default: the stereology results show section geometry
       is a poor stand-in for what a sorter sees, and it comes from the same slab as the H&E.

Caveat: DAPI and H&E image the same 5-um slice of each nucleus; a sorter sees the whole nucleus. Blur and the
training-time noise only partly imitate that, so treat gains as an upper bound.

Usage (ORCD, CPU job; ~15-30 min for 164k cells):
    python dapi_cell_features.py --dataset ~/celljigsaw/datasets/phikon-v2_0.27mpp_224px/dataset.npz \
        --dapi ~/xenium_dapi/outs/morphology_focus.ome.tif --nuclei ~/xenium_dapi/outs/nucleus_boundaries.parquet
Writes dapi_features.npz (cell_id, F, names) next to dataset.npz.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from matplotlib.path import Path as MplPath
from scipy.ndimage import gaussian_filter, sobel, laplace

NAMES = ["log_total", "log_mean", "cv", "p10", "p90", "skew", "grad", "lap", "bright_frac", "log_area", "ecc"]
INTENSITY = ["log_total", "log_mean"]          # columns that dye-uptake noise acts on (log scale)


def read_level(path, level):
    with tifffile.TiffFile(path) as tf:
        s = tf.series[0]
        levels = s.levels if hasattr(s, "levels") else [s]
        level = min(level, len(levels) - 1)
        full = levels[0].shape
        arr = np.squeeze(levels[level].asarray())
    if arr.ndim == 3:
        arr = arr[0]
    return arr, full[-1] / arr.shape[-1]


def features(crop, inside, um_px):
    v = crop[inside]
    if v.size < 4:
        return np.full(len(NAMES), np.nan, np.float32)
    m = v.mean() + 1e-6
    gx, gy = sobel(crop, 0), sobel(crop, 1)
    g = np.hypot(gx, gy)[inside]
    lap = laplace(crop)[inside]
    z = (v - m) / (v.std() + 1e-6)
    yy, xx = np.nonzero(inside)
    cov = np.cov(np.c_[xx, yy].T) if len(xx) > 2 else np.eye(2)
    ev = np.sort(np.linalg.eigvalsh(cov))
    ecc = float(np.sqrt(1 - ev[0] / ev[1])) if ev[1] > 0 else 0.0
    return np.array([np.log(v.sum() * um_px ** 2 + 1), np.log(m), v.std() / m, np.percentile(v, 10) / m,
                     np.percentile(v, 90) / m, float((z ** 3).mean()), g.mean() / m, np.abs(lap).mean() / m,
                     float((v > 1.5 * m).mean()), np.log(inside.sum() * um_px ** 2), ecc], np.float32)


def main(a):
    t0 = time.time()
    ds = Path(a.dataset).expanduser()
    z = np.load(ds, allow_pickle=True)
    ids = z["cell_id"].astype(str)
    print(f"{len(ids)} cells in {ds.name}")
    img, factor = read_level(Path(a.dapi).expanduser(), a.level)
    um_px = 0.2125 * factor
    img = img.astype(np.float32)
    print(f"DAPI level {a.level}: {img.shape}, {um_px:.3f} um/px ({(time.time() - t0) / 60:.1f} min)")
    nf = Path(a.nuclei).expanduser()
    nb = (pd.read_parquet(nf, columns=["cell_id", "vertex_x", "vertex_y"]) if nf.suffix == ".parquet"
          else pd.read_csv(nf, usecols=["cell_id", "vertex_x", "vertex_y"]))
    nb["cell_id"] = nb["cell_id"].astype(str)
    groups = {c: g[["vertex_x", "vertex_y"]].to_numpy(np.float32) / um_px for c, g in nb.groupby("cell_id", sort=False)}
    print(f"{len(groups)} nucleus outlines ({(time.time() - t0) / 60:.1f} min)")
    sig = a.blur_um / um_px
    pad = int(np.ceil(3 * sig)) + 2
    core_px = a.core_disk_um / um_px if a.core_disk_um else 0.0
    outside_frac = np.full(len(ids), np.nan, np.float32)
    F = np.full((len(ids), len(NAMES)), np.nan, np.float32)
    H, W = img.shape
    for i, c in enumerate(ids):
        v = groups.get(c)
        if v is None or len(v) < 3:
            continue
        x0, y0 = np.floor(v.min(0)).astype(int) - pad
        x1, y1 = np.ceil(v.max(0)).astype(int) + pad + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        outline = MplPath(v).contains_points(np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5]).reshape(xx.shape)
        if core_px > 0:                           # geometry-blind: the same small disk for every nucleus
            cx, cy = v.mean(0)
            inside = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= core_px ** 2
            outside_frac[i] = 1 - (inside & outline).sum() / max(inside.sum(), 1)
        else:
            inside = outline
        raw = img[y0:y1, x0:x1]
        if a.geometry_only:                       # control: only the outline varies, the stain carries nothing
            raw = np.full_like(raw, 1000.0)
        if sig <= 0:
            crop = raw
        elif a.masked_blur:                       # blur only WITHIN the nucleus: no light from outside the outline
            m = inside.astype(np.float32)
            crop = gaussian_filter(raw * m, sig) / np.maximum(gaussian_filter(m, sig), 1e-6)
        else:                                     # old behaviour: blur, then mask (edge pixels see neighbours)
            crop = gaussian_filter(raw, sig)
        F[i] = features(crop, inside, um_px)
        if (i + 1) % 20000 == 0:
            print(f"  {i + 1}/{len(ids)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    ok = np.isfinite(F).all(1)
    print(f"features for {ok.sum()}/{len(ids)} cells; missing ones get the median")
    med = np.nanmedian(F, 0)
    F = np.where(np.isfinite(F), F, med)
    out = ds.parent / a.out
    np.savez(out, cell_id=ids, F=F, names=np.array(NAMES), intensity=np.array(INTENSITY), measured=ok,
             um_per_px=um_px, blur_um=a.blur_um, masked_blur=a.masked_blur, geometry_only=a.geometry_only,
             core_disk_um=a.core_disk_um or 0.0, disk_outside_frac=outside_frac)
    if core_px > 0:
        of = outside_frac[np.isfinite(outside_frac)]
        print(f"core disk {a.core_disk_um} um: fraction of the disk outside the nucleus outline - median "
              f"{np.median(of):.2f}, >20% for {np.mean(of > 0.2):.1%} of cells (those are the smallest nuclei)")
    print(f"saved {out} ({(time.time() - t0) / 60:.1f} min)")
    df = pd.DataFrame(F[ok], columns=NAMES)
    print(df.describe().T[["mean", "std", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Sorter-view DAPI nucleus features for every cell.")
    p.add_argument("--dataset", required=True)
    p.add_argument("--dapi", required=True, help="morphology_focus.ome.tif")
    p.add_argument("--nuclei", required=True, help="nucleus_boundaries.parquet or .csv.gz (Xenium outs)")
    p.add_argument("--level", type=int, default=1, help="DAPI pyramid level (1 = 0.425 um/px)")
    p.add_argument("--blur-um", type=float, default=0.75, help="sorter optics blur (Gaussian sigma, um)")
    p.add_argument("--out", default="dapi_features.npz", help="output file name (written next to dataset.npz)")
    p.add_argument("--masked-blur", action=argparse.BooleanOptionalAction, default=True,
                   help="blur only inside the nucleus outline (default; --no-masked-blur = old blur-then-mask)")
    p.add_argument("--core-disk-um", type=float, default=0.0,
                   help="geometry-blind mode: measure inside a fixed disk of this radius at the nucleus centre "
                        "instead of the outline (area and shape cannot enter); 0 = use the outline")
    p.add_argument("--geometry-only", action="store_true",
                   help="control: constant intensity inside the outline, so features carry only outline size/shape")
    main(p.parse_args())
