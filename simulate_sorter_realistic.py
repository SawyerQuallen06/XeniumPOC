"""
simulate_sorter_realistic.py - a more realistic simulation of what an imaging cell sorter measures on each
dissociated cell, and the matching board (H&E) features, as costs M_img_r_s<scale>_<features>.

Why: in simulate_sorter.py (levels a-d) the piece is the board's own H&E pixels plus noise, and the "cell" outline is
the Xenium nucleus-expansion outline on both sides. So the board and piece measure the SAME quantity from the SAME
pixels, and the noise level is the only thing between them and a perfect match. Here, piece and board measure
DIFFERENT physical quantities, linked only by biology and geometry:

    BOARD (location j, from the H&E section only)
        nuc_area   H&E-visible nucleus area (Xenium nucleus outline, + H&E segmentation noise)
        H_nuc      mean hematoxylin optical density inside the nucleus (chromatin, Ruifrok-Johnston)

    PIECE (dissociated cell i, what the sorter would measure)
        cell_area  whole ROUNDED cell (brightfield):  3D nucleus radius  x  type-specific cell/nucleus ratio
                   x  per-cell variation  x  dissociation swelling/shrinking  x  sorter segmentation noise
        nuc_area   nucleus seen with a DNA dye: 3D nucleus radius (not the section cut) x segmentation noise
        dna        DNA-dye mean intensity: the cell's DAPI intensity from the Xenium DAPI image (a different
                   stain, instrument and image than the H&E) x dye-uptake variation x measurement noise.
                   Needs regions/<name>/dapi.npy (add_dapi.py); without it the dna features are skipped.

    3D nucleus radius (section-plane effect): the 5 um section sees a nucleus of radius R through a slab. If the slab
    contains the nucleus' equator the section shows R, otherwise a smaller cut sqrt(R^2 - d^2). We invert this per
    cell: with probability ~ t / (2r + t) the observed radius r is the true one, otherwise R = r / sqrt(1 - w^2),
    w ~ U(0, w_max). So the sorter (whole nucleus) sees a systematically and randomly larger nucleus than the board.

    Cell/nucleus diameter ratios in suspension (approximate, from typical sizes: lymphocytes ~7-8 um cells with
    ~6 um nuclei, macrophages / DCs / mast cells 12-20 um, epithelial tumor cells 12-20 um with 8-10 um nuclei,
    fibroblasts round up to ~12-15 um). Assumptions, not measurements; override with --type-ratios ratios.json.

Costs: each feature is rank-normalised (to normal scores) separately on each side - the two sides measure different
quantities, so only a monotone relation is assumed - then |difference|, summed over features, / max.

    size        piece log cell_area   vs  board nuc_area     (whole cell vs section nucleus)
    nuc         piece nuc_area        vs  board nuc_area     (3D nucleus vs section nucleus)
    dna         piece dna             vs  board H_nuc        (DAPI vs hematoxylin)
    nucdna      nuc + dna
    sizenucdna  size + nuc + dna

The stochastic parts are multiplied by --noise-scales (default 0.5, 1, 2 -> levels r_s0.5, r_s1, r_s2). The
section-plane effect is geometry, not noise, and is never scaled.

Pieces are in DISSECTION ORDER (piece i = the cell at true_loc[i]), aligned with C_cell / C_loc / M files.

Usage (from XeniumPOC; needs he.npy, nuclei_boundaries.csv, dissection_<costs>_seed<s>.npz; dapi.npy optional):
    python simulate_sorter_realistic.py --name s1_r0 --seed 0
Outputs:
    regions/<name>/M_img_r_s<scale>_<feat>_<costs>_seed<s>.npz
    regions/<name>/sorter/realistic_seed<s>.npz          board + piece features, settings
"""

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy.special import ndtri
from scipy.stats import rankdata, spearmanr

from simulate_sorter import HED_FROM_RGB

DATA = Path("C:/data/xenium")
DEFAULT_COSTS = "kc10c_kl6c_cell"
SIM_VERSION = 1

# cell diameter / nucleus diameter for a rounded cell in suspension (keyword match on the type label, first hit wins)
TYPE_RATIOS = [("hybrid", 1.5), ("t_cell", 1.25), ("b_cell", 1.25), ("lymph", 1.25), ("macrophage", 2.1),
               ("dc", 1.9), ("mast", 2.0), ("tumor", 1.6), ("dcis", 1.6), ("myoepi", 1.6), ("endothelial", 1.7),
               ("perivascular", 1.8), ("stromal", 1.8), ("fibro", 1.8), ("adipo", 4.0)]
DEFAULT_RATIO = 1.7

FEATURE_SETS = {
    "size": [("cell_area", "nuc_area")],
    "nuc": [("nuc_area", "nuc_area")],
    "dna": [("dna", "H_nuc")],
    "nucdna": [("nuc_area", "nuc_area"), ("dna", "H_nuc")],
    "sizenucdna": [("cell_area", "nuc_area"), ("nuc_area", "nuc_area"), ("dna", "H_nuc")],
}


def type_ratio(label, table):
    s = str(label).lower().replace("+", "").replace("-", "_").replace(" ", "_")
    for key, r in table:
        if key in s:
            return r
    return DEFAULT_RATIO


def load_nuclei(rdir):
    f = rdir / "nuclei_boundaries.csv"
    if not f.exists():
        raise SystemExit(f"{f} missing - the realistic simulation needs nucleus outlines (crop_region.py output)")
    df = pd.read_csv(f)
    df["cell_id"] = df["cell_id"].astype(str)
    return {cid: g[["x_px", "y_px"]].to_numpy(float) for cid, g in df.groupby("cell_id")}


def poly_area(v):
    x, y = v[:, 0], v[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def mean_inside(img, verts):
    """Mean of img (H, W[, C]) over the pixels whose centres fall inside the polygon (pixel coords of img)."""
    x0, y0 = np.floor(verts.min(0)).astype(int)
    x1, y1 = np.ceil(verts.max(0)).astype(int) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])
    if x1 <= x0 or y1 <= y0:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = MplPath(verts).contains_points(np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5]).reshape(xx.shape)
    if inside.sum() == 0:                                    # tiny polygon: nearest pixel to its centre
        c = np.clip(np.round(verts.mean(0) - 0.5).astype(int), 0, [img.shape[1] - 1, img.shape[0] - 1])
        return img[c[1], c[0]].astype(float)
    return img[y0:y1, x0:x1][inside].astype(float).mean(0)


def normal_scores(v):
    v = np.asarray(v, float)
    v = np.where(np.isfinite(v), v, np.nanmedian(v))
    return ndtri((rankdata(v) - 0.5) / len(v))


def cost(fp, fb, spec):
    M = 0.0
    for p_name, b_name in spec:
        M = M + np.abs(normal_scores(fp[p_name])[:, None] - normal_scores(fb[b_name])[None, :])
    return M / M.max()


def nucleus_3d_radius(r2d, t_um, w_max, rng):
    """Invert the section-plane effect: true 3D radius from the radius seen in a section of thickness t."""
    p_equator = t_um / (2 * r2d + t_um)
    w = rng.uniform(0, w_max, len(r2d))
    return np.where(rng.uniform(size=len(r2d)) < p_equator, r2d, r2d / np.sqrt(1 - w ** 2))


def main(a):
    rdir = Path(a.regions_dir) / a.name
    (rdir / "sorter").mkdir(exist_ok=True)
    d = np.load(rdir / f"dissection_{a.costs}_seed{a.seed}.npz", allow_pickle=True)
    meta = json.loads((rdir / "meta.json").read_text())
    um_px = float(d["he_um_per_px"])
    ids = np.asarray(d["truth_cell_ids"]).astype(str)
    true_loc = np.asarray(d["true_loc"]).astype(int)
    piece_type = np.asarray(d["piece_type"]).astype(str)
    loc_size = np.asarray(d["loc_size"], float)
    n = len(ids)
    table = TYPE_RATIOS
    if a.type_ratios:
        table = [(k.lower(), float(v)) for k, v in json.loads(Path(a.type_ratios).read_text()).items()] + TYPE_RATIOS
    scales = [float(s) for s in a.noise_scales.split(",")]

    # ---------------- board (location order): H&E only
    he = np.load(rdir / "he.npy", mmap_mode="r")
    nuclei = load_nuclei(rdir)
    od = lambda rgb: (-np.log(np.clip(np.asarray(rgb, float), 1, 255) / 255.0)) @ HED_FROM_RGB
    area_true = np.empty(n)                                  # nucleus area in the section (um^2), location order
    H_nuc = np.full(n, np.nan)
    n_missing = 0
    for j in range(n):
        v = nuclei.get(ids[j])
        if v is None or len(v) < 3:
            n_missing += 1
            area_true[j] = 0.4 * loc_size[j]                 # fallback: typical nucleus/cell area ratio
            continue
        area_true[j] = poly_area(v) * um_px ** 2
        x0, y0 = np.floor(v.min(0)).astype(int)
        x1, y1 = np.ceil(v.max(0)).astype(int) + 1
        sub = np.asarray(he[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0), :3])
        if sub.size:
            yy, xx = np.mgrid[max(y0, 0):max(y0, 0) + sub.shape[0], max(x0, 0):max(x0, 0) + sub.shape[1]]
            inside = MplPath(v).contains_points(np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5]).reshape(xx.shape)
            if inside.sum():
                H_nuc[j] = od(sub[inside])[:, 0].mean()
    area_true = np.maximum(area_true, 1.0)
    rng_b = np.random.default_rng(zlib.crc32(f"{a.name}|{a.seed}|board".encode()))
    fb = pd.DataFrame({"nuc_area": np.log(area_true * np.exp(rng_b.normal(0, a.board_seg_sigma, n))), "H_nuc": H_nuc})

    # ---------------- DAPI per cell (independent image), location order
    dapi = None
    if (rdir / "dapi.npy").exists():
        img = np.load(rdir / "dapi.npy", mmap_mode="r")
        dm = json.loads((rdir / "dapi_meta.json").read_text())
        A = np.asarray(meta["alignment_matrix"], float)
        ox, oy = meta["he_origin_px"]
        dapi = np.full(n, np.nan)
        for j in range(n):
            v = nuclei.get(ids[j])
            if v is None or len(v) < 3:
                continue
            xen = (A @ np.c_[v + [ox, oy], np.ones(len(v))].T).T[:, :2]
            vd = xen / dm["downsample"] - dm["origin_level_px"]
            m = mean_inside(img, vd)
            dapi[j] = np.nan if m is None else float(np.ravel(m)[0])
        print(f"  DAPI: {np.isfinite(dapi).sum()}/{n} cells measured")
    else:
        print("  [note] no dapi.npy - dna features skipped (run add_dapi.py)")

    # ---------------- pieces (piece order)
    r2d = np.sqrt(area_true[true_loc] / np.pi)
    ratio = np.array([type_ratio(t, table) for t in piece_type])
    rng_geo = np.random.default_rng(zlib.crc32(f"{a.name}|{a.seed}|geometry".encode()))
    R_nuc = nucleus_3d_radius(r2d, a.section_um, a.w_max, rng_geo)       # geometry: not scaled
    z = np.random.default_rng(zlib.crc32(f"{a.name}|{a.seed}|pieces".encode())).normal(size=(5, n))
    levels, fps, rows = [], {}, []
    for s in scales:
        L = f"r_s{s:g}"
        levels.append(L)
        R_cell = R_nuc * ratio * np.exp(z[0] * a.ratio_sigma * s) * np.exp(z[1] * a.dissoc_sigma * s / 3)
        fp = pd.DataFrame({
            "cell_area": np.log(np.pi * R_cell ** 2) + z[2] * a.sorter_seg_sigma * s,
            "nuc_area": np.log(np.pi * R_nuc ** 2) + z[3] * a.dna_seg_sigma * s,
        })
        if dapi is not None:
            fp["dna"] = np.log(np.maximum(dapi[true_loc], 1.0)) + z[4] * a.dye_sigma * s
        fps[L] = fp
        for fs, spec in FEATURE_SETS.items():
            if any(p not in fp.columns for p, _ in spec):
                continue
            M = cost(fp, fb, spec)
            np.savez(rdir / f"M_img_{L}_{fs}_{a.costs}_seed{a.seed}.npz", M=M.astype(np.float32),
                     settings=json.dumps({"version": SIM_VERSION, "level": L, "features": fs, **vars(a)}))
            t = M[np.arange(n), true_loc][:, None]
            r = (M < t).sum(1) + ((M == t).sum(1) - 1) / 2
            row = {"region": a.name, "seed": a.seed, "level": L, "features": fs, "n": n,
                   "top1": float(np.mean(r < 1)), "top10": float(np.mean(r < 10)),
                   "median_rank": float(np.median(r)), "chance_top10": 10 / n}
            for p_name, b_name in spec:                      # how well each piece feature tracks its board partner
                row[f"rho_{p_name}"] = float(spearmanr(fp[p_name], fb[b_name].to_numpy()[true_loc],
                                                       nan_policy="omit")[0])
            rows.append(row)
    np.savez_compressed(rdir / "sorter" / f"realistic_seed{a.seed}.npz",
                        board=fb.to_numpy(), board_names=np.array(fb.columns), levels=np.array(levels),
                        **{f"piece_{L}": fps[L].to_numpy() for L in levels},
                        piece_names=np.array(fps[levels[0]].columns), R_nuc=R_nuc, ratio=ratio,
                        settings=json.dumps({"version": SIM_VERSION, **vars(a)}))
    if n_missing:
        print(f"  [note] {n_missing}/{n} cells without a nucleus outline (area from cell size x 0.4)")
    return pd.DataFrame(rows)


def parser():
    p = argparse.ArgumentParser(description="Realistic sorter features (different quantities on each side) and costs.")
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--costs", default=DEFAULT_COSTS)
    p.add_argument("--regions-dir", default=str(DATA / "regions"))
    p.add_argument("--noise-scales", default="0.5,1,2")
    p.add_argument("--section-um", type=float, default=5.0, help="H&E / Xenium section thickness")
    p.add_argument("--w-max", type=float, default=0.9, help="deepest off-centre cut (fraction of R)")
    p.add_argument("--board-seg-sigma", type=float, default=0.10, help="H&E nucleus segmentation noise (log area)")
    p.add_argument("--ratio-sigma", type=float, default=0.15, help="per-cell cell/nucleus ratio variation (log)")
    p.add_argument("--dissoc-sigma", type=float, default=0.15, help="volume change on dissociation (log volume)")
    p.add_argument("--sorter-seg-sigma", type=float, default=0.10, help="sorter cell segmentation noise (log area)")
    p.add_argument("--dna-seg-sigma", type=float, default=0.10, help="sorter nucleus segmentation noise (log area)")
    p.add_argument("--dye-sigma", type=float, default=0.25, help="DNA-dye uptake + measurement noise (log intensity)")
    p.add_argument("--type-ratios", default=None, help="JSON {type keyword: cell/nucleus diameter ratio} overrides")
    return p


if __name__ == "__main__":
    out = main(parser().parse_args())
    print(out.drop(columns=["region", "seed", "n"]).round(3).to_string(index=False))
