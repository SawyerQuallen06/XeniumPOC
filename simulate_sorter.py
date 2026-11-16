"""
simulate_sorter.py - simulated "sorter images" of the dissociated cells, cut from the H&E, at four levels of realism,
plus simple image features and the size / size+color costs.

In the real experiment each dissociated cell is also imaged by an imaging cell sorter. We have no sorter images, so
we make them from the H&E around each cell:

    a  crop WITH the surrounding tissue (24 um square)          - sanity check: the surroundings give the answer away
    b  the cell only: everything outside its outline -> white   - still the exact same pixels as the board
    c  b + random rotation, size noise, stain shift + per-cell color noise, slight blur
    d  c, but the cell is first warped into an equal-area disk  - dissociated cells round up, so shape is lost

c and d are made at several noise strengths (--noise-scales, default 0.5 / 1 / 2 x the defaults below) to test
robustness. The BOARD side is always the intact cell in the H&E (no noise).

Defaults at noise scale 1 (all multiplied by the scale):
    size noise   area x lognormal(0, 0.2)        (applied by rescaling the image, so measured area changes)
    stain shift  one RGB offset per region+seed, SD 15  (a different instrument; z-scoring later removes most of it)
    color noise  per-cell RGB offset, SD 10
    blur         Gaussian, sigma 0.5 px
    rotation     uniform 0-360 deg (not scaled)

Features measured from each image (inside the cell mask): area (um^2), mean R/G/B, mean hematoxylin and eosin
optical density (Ruifrok-Johnston color deconvolution).
Costs (same recipe as make_m.py: z-score each side separately, |difference|, summed over features, / max):
    size        log area                     (optimistic: see the size ablation)
    color       mean H + mean E              (no size)
    sizecolor   log area + mean H + mean E

From level b on, each cell is moved to the centre of its image (a sorter images centred cells), so rotation and
rounding keep it centred.

Pieces are in DISSECTION ORDER (piece i = the cell at location true_loc[i]), so every cost lines up with the
existing dissection files, C_cell, C_loc and M matrices.

Usage (from XeniumPOC; needs regions/<name>/he.npy, cell_boundaries.csv (add_cell_boundaries.py) and
dissection_<costs>_seed<s>.npz):
    python simulate_sorter.py --name s1_r0 --seed 0
Outputs in regions/<name>/sorter/:
    board.npz                       intact cells (location order): images, masks, features
    pieces_seed<s>.npz              per level: images, masks (piece order), features, settings
    M_img_<level>_<feat>_<costs>_seed<s>.npz   costs (piece x location), level in a, b, c_s0.5, c_s1, ... d_s2
    qc_seed<s>.png                  example cells at every level
"""

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy import ndimage

DATA = Path("C:/data/xenium")
REGIONS = DATA / "regions"
DEFAULT_COSTS = "kc10c_kl6c_cell"
WHITE = 255.0
SIM_VERSION = 2          # 2: cells re-centred from level b on; 'color' cost added

# Ruifrok & Johnston H&E-DAB stain vectors (as in scikit-image's rgb2hed)
RGB_FROM_HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED)


# ---------------------------------------------------------------- outlines and crops
def load_outlines(rdir):
    for fname, kind in [("cell_boundaries.csv", "cell"), ("nuclei_boundaries.csv", "nucleus")]:
        f = rdir / fname
        if f.exists():
            df = pd.read_csv(f)
            df["cell_id"] = df["cell_id"].astype(str)
            return {cid: g[["x_px", "y_px"]].to_numpy(float) for cid, g in df.groupby("cell_id")}, kind
    return {}, "none"


def crop(he, cx, cy, W):
    """W x W crop centred on (cx, cy) in crop pixels; padded with white outside the H&E."""
    h = W // 2
    x0, y0 = int(round(cx)) - h, int(round(cy)) - h
    out = np.full((W, W, 3), WHITE, dtype=np.float32)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + W, he.shape[1]), min(y0 + W, he.shape[0])
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = he[sy0:sy1, sx0:sx1, :3]
    return out, (x0, y0)


def polygon_mask(verts, origin, W):
    yy, xx = np.mgrid[0:W, 0:W]
    pts = np.c_[xx.ravel() + origin[0] + 0.5, yy.ravel() + origin[1] + 0.5]
    return MplPath(verts).contains_points(pts).reshape(W, W)


def disk_mask(W, r_px):
    yy, xx = np.mgrid[0:W, 0:W]
    c = (W - 1) / 2
    return (xx - c) ** 2 + (yy - c) ** 2 <= r_px ** 2


# ---------------------------------------------------------------- image operations
def cell_only(img, mask):
    out = img.copy()
    out[~mask] = WHITE
    return out


def recenter(img, mask):
    """Shift so the cell's centre of mass sits on the image centre (whole pixels, white fill)."""
    if mask.sum() == 0:
        return img, mask
    W = img.shape[0]
    cy, cx = ndimage.center_of_mass(mask)
    dy, dx = int(round((W - 1) / 2 - cy)), int(round((W - 1) / 2 - cx))
    im = np.full_like(img, WHITE)
    mk = np.zeros_like(mask)
    ys, yd = (slice(0, W - dy), slice(dy, W)) if dy >= 0 else (slice(-dy, W), slice(0, W + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    im[yd, xd] = img[ys, xs]
    mk[yd, xd] = mask[ys, xs]
    return im, mk


def fit_canvas(img, mask, W):
    """Centre-crop or pad (white) back to W x W after rescaling."""
    H = img.shape[0]
    if H >= W:
        o = (H - W) // 2
        return img[o:o + W, o:o + W], mask[o:o + W, o:o + W]
    o = (W - H) // 2
    im = np.full((W, W, 3), WHITE, np.float32)
    mk = np.zeros((W, W), bool)
    im[o:o + H, o:o + H], mk[o:o + H, o:o + H] = img, mask
    return im, mk


def rotate(img, mask, deg):
    im = np.stack([ndimage.rotate(img[..., k], deg, reshape=False, order=1, cval=WHITE) for k in range(3)], -1)
    mk = ndimage.rotate(mask.astype(float), deg, reshape=False, order=0, cval=0) > 0.5
    return im, mk


def rescale(img, mask, area_factor, W):
    s = float(np.sqrt(area_factor))
    im = np.stack([ndimage.zoom(img[..., k], s, order=1, cval=WHITE) for k in range(3)], -1)
    mk = ndimage.zoom(mask.astype(float), s, order=0) > 0.5
    return fit_canvas(im, mk, W)


def round_up(img, mask):
    """Warp the cell into an equal-area disk: each direction's boundary is stretched/squeezed to the disk radius."""
    W = img.shape[0]
    if mask.sum() < 3:
        return img, mask
    cy, cx = ndimage.center_of_mass(mask)
    R = np.sqrt(mask.sum() / np.pi)
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    steps = np.arange(0, W, 0.25)
    rin = np.empty(len(angles))
    for k, t in enumerate(angles):                            # boundary radius in each direction (ray march)
        xs, ys = cx + steps * np.cos(t), cy + steps * np.sin(t)
        ok = (xs >= 0) & (xs < W - 1) & (ys >= 0) & (ys < W - 1)
        inside = np.zeros(len(steps), bool)
        inside[ok] = mask[np.round(ys[ok]).astype(int), np.round(xs[ok]).astype(int)]
        out_idx = np.where(~inside)[0]
        rin[k] = steps[out_idx[0]] if len(out_idx) else steps[-1]
    rin = np.maximum(rin, 0.5)
    yy, xx = np.mgrid[0:W, 0:W].astype(float)
    dx, dy = xx - cx, yy - cy
    r = np.hypot(dx, dy)
    th = np.mod(np.arctan2(dy, dx), 2 * np.pi)
    rb = np.interp(th, np.r_[angles, 2 * np.pi], np.r_[rin, rin[0]])
    src_r = r * rb / R
    sx, sy = cx + src_r * np.cos(th), cy + src_r * np.sin(th)
    new_mask = r <= R
    im = np.stack([ndimage.map_coordinates(img[..., k], [sy, sx], order=1, cval=WHITE) for k in range(3)], -1)
    im[~new_mask] = WHITE
    return im.astype(np.float32), new_mask


def recolor(img, mask, shift):
    out = img.copy()
    out[mask] = np.clip(out[mask] + shift, 0, 255)
    return out


def blur(img, sigma):
    if sigma <= 0:
        return img
    return np.stack([ndimage.gaussian_filter(img[..., k], sigma) for k in range(3)], -1)


# ---------------------------------------------------------------- features and costs
FEATURES = ["area_um2", "R", "G", "B", "H", "E"]


def features(img, mask, um_px):
    if mask.sum() == 0:
        return [np.nan] * len(FEATURES)
    px = img[mask]
    od = -np.log(np.clip(px, 1, 255) / 255.0)
    hed = od @ HED_FROM_RGB
    return [mask.sum() * um_px ** 2, *px.mean(0), hed[:, 0].mean(), hed[:, 1].mean()]


FEATURE_SETS = {"size": [("area_um2", np.log)], "color": [("H", None), ("E", None)],
                "sizecolor": [("area_um2", np.log), ("H", None), ("E", None)]}


def zscore(v):
    v = np.asarray(v, float)
    v = np.where(np.isfinite(v), v, np.nanmedian(v))
    return (v - v.mean()) / (v.std() + 1e-12)


def cost(fp, fb, feats):
    M = 0.0
    for name, fn in feats:
        a, b = fp[name].to_numpy(float), fb[name].to_numpy(float)
        if fn is not None:
            a, b = fn(np.maximum(a, 1e-6)), fn(np.maximum(b, 1e-6))
        M = M + np.abs(zscore(a)[:, None] - zscore(b)[None, :])
    return M / M.max()


# ---------------------------------------------------------------- main
def main(a):
    rdir = Path(a.regions_dir) / a.name
    out = rdir / "sorter"
    out.mkdir(exist_ok=True)
    d = np.load(rdir / f"dissection_{a.costs}_seed{a.seed}.npz", allow_pickle=True)
    he = np.load(rdir / "he.npy").astype(np.float32)
    um_px = float(d["he_um_per_px"])
    loc_xy = np.asarray(d["loc_xy"], float)
    ids = np.asarray(d["truth_cell_ids"]).astype(str)
    true_loc = np.asarray(d["true_loc"]).astype(int)
    n = len(ids)
    W = int(round(a.crop_um / um_px)) | 1                       # odd, so the cell sits on the centre pixel
    outlines, kind = load_outlines(rdir)
    if kind != "cell":
        print(f"[note] {a.name}: using {kind} outlines (run add_cell_boundaries.py for whole-cell outlines)")
    scales = [float(s) for s in a.noise_scales.split(",")]
    levels = ["a", "b"] + [f"{L}_s{s:g}" for L in "cd" for s in scales]

    # ---------------- board: intact cells (location order) - shared by all seeds
    bfile = out / "board.npz"
    if bfile.exists() and int(np.load(bfile)["W"]) == W:
        bz = np.load(bfile, allow_pickle=True)
        b_img, b_mask = bz["images"].astype(np.float32), bz["masks"]
        b_src = list(bz["outline_source"])
    else:
        b_img = np.empty((n, W, W, 3), np.float32)
        b_mask = np.empty((n, W, W), bool)
        b_src = []
        for j in range(n):
            im, origin = crop(he, loc_xy[j, 0], loc_xy[j, 1], W)
            v = outlines.get(ids[j])
            if v is not None and len(v) >= 3:
                mk, src = polygon_mask(v, origin, W), kind
            else:
                mk, src = disk_mask(W, np.sqrt(float(d["loc_size"][j]) / np.pi) / um_px), "disk"
            if mk.sum() == 0:
                mk, src = disk_mask(W, np.sqrt(float(d["loc_size"][j]) / np.pi) / um_px), "disk"
            b_img[j], b_mask[j] = im, mk
            b_src.append(src)
        np.savez_compressed(bfile, images=b_img.astype(np.uint8), masks=b_mask, cell_id=ids, W=W,
                            outline_source=np.array(b_src), crop_um=a.crop_um, um_px=um_px)
    fb = pd.DataFrame([features(b_img[j], b_mask[j], um_px) for j in range(n)], columns=FEATURES)
    print(f"{a.name} seed {a.seed}: {n} cells, {W}x{W} px crops ({W * um_px:.1f} um), outlines: "
          + ", ".join(f"{s} {b_src.count(s)}" for s in sorted(set(b_src))))

    # ---------------- pieces (piece order)
    rng_inst = np.random.default_rng(zlib.crc32(f"{a.name}|{a.seed}|instrument".encode()))
    shift_unit = rng_inst.normal(0, 1, 3)                       # one stain/instrument offset per region+seed
    imgs = {L: np.empty((n, W, W, 3), np.uint8) for L in levels}
    masks = {L: np.empty((n, W, W), bool) for L in levels}
    feats = {L: [] for L in levels}
    for i in range(n):
        j = true_loc[i]
        base, mk = b_img[j], b_mask[j]
        b_only, mk_c = recenter(cell_only(base, mk), mk)
        rng = np.random.default_rng(zlib.crc32(f"{a.name}|{a.seed}|{i}".encode()))
        deg = rng.uniform(0, 360)
        z_size, z_col = rng.normal(), rng.normal(0, 1, 3)
        rounded = round_up(b_only, mk_c)
        out_imgs = {"a": (base, mk), "b": (b_only, mk_c)}
        for s in scales:
            for L, (im0, m0) in [("c", (b_only, mk_c)), ("d", rounded)]:
                im, m = rotate(im0, m0, deg)
                im, m = rescale(im, m, np.exp(z_size * a.size_sigma * s), W)
                im = recolor(im, m, shift_unit * a.stain_shift * s + z_col * a.color_noise * s)
                im = blur(im, a.blur_px * s)
                im = np.where(m[..., None], im, WHITE)
                out_imgs[f"{L}_s{s:g}"] = (im, m)
        for L, (im, m) in out_imgs.items():
            imgs[L][i] = np.clip(im, 0, 255).astype(np.uint8)
            masks[L][i] = m
            feats[L].append(features(im, m, um_px))

    settings = {"version": SIM_VERSION, "crop_um": a.crop_um, "W": W, "um_px": um_px, "noise_scales": scales, "size_sigma": a.size_sigma,
                "stain_shift": a.stain_shift, "color_noise": a.color_noise, "blur_px": a.blur_px,
                "outline_kind": kind, "dissection": f"dissection_{a.costs}_seed{a.seed}.npz"}
    fp = {L: pd.DataFrame(v, columns=FEATURES) for L, v in feats.items()}
    if a.save_images:
        np.savez_compressed(out / f"pieces_seed{a.seed}.npz", levels=np.array(levels), settings=json.dumps(settings),
                            **{f"img_{L}": imgs[L] for L in levels}, **{f"mask_{L}": masks[L] for L in levels},
                            **{f"feat_{L}": fp[L].to_numpy() for L in levels}, feature_names=np.array(FEATURES))
    else:
        np.savez_compressed(out / f"pieces_seed{a.seed}.npz", levels=np.array(levels), settings=json.dumps(settings),
                            **{f"feat_{L}": fp[L].to_numpy() for L in levels}, feature_names=np.array(FEATURES))

    # ---------------- costs + how well each picks out the true location on its own (evaluation only)
    rows = []
    for L in levels:
        for fs, spec in FEATURE_SETS.items():
            M = cost(fp[L], fb, spec)
            np.savez(rdir / f"M_img_{L}_{fs}_{a.costs}_seed{a.seed}.npz", M=M.astype(np.float32),
                     settings=json.dumps({**settings, "level": L, "features": fs}))
            t = M[np.arange(n), true_loc][:, None]
            r = (M < t).sum(1) + ((M == t).sum(1) - 1) / 2
            rows.append({"region": a.name, "seed": a.seed, "level": L, "features": fs, "n": n,
                         "top1": float(np.mean(r < 1)), "top10": float(np.mean(r < 10)),
                         "median_rank": float(np.median(r)), "chance_top10": 10 / n})
    diag = pd.DataFrame(rows)

    if a.qc:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        show = ["a", "b", f"c_s{scales[len(scales) // 2]:g}", f"d_s{scales[len(scales) // 2]:g}",
                f"c_s{scales[-1]:g}", f"d_s{scales[-1]:g}"]
        pick = np.random.default_rng(0).choice(n, size=min(6, n), replace=False)
        fig, ax = plt.subplots(len(pick), len(show) + 1, figsize=(2 * (len(show) + 1), 2 * len(pick)))
        for r_, i in enumerate(pick):
            j = true_loc[i]
            ax[r_, 0].imshow(b_img[j].astype(np.uint8))
            ax[r_, 0].contour(b_mask[j], levels=[0.5], colors="lime", linewidths=0.7)
            for c_, L in enumerate(show, 1):
                ax[r_, c_].imshow(imgs[L][i])
            for c_ in range(len(show) + 1):
                ax[r_, c_].set_xticks([]); ax[r_, c_].set_yticks([])
        for c_, t in enumerate(["board (in tissue)"] + [f"level {L}" for L in show]):
            ax[0, c_].set_title(t, fontsize=9)
        fig.suptitle(f"{a.name} seed {a.seed}: simulated sorter images ({kind} outlines)")
        fig.tight_layout(); fig.savefig(out / f"qc_seed{a.seed}.png", dpi=110); plt.close(fig)
    return diag


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Simulated sorter images (levels a-d), features and costs.")
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--costs", default=DEFAULT_COSTS)
    p.add_argument("--regions-dir", default=str(REGIONS))
    p.add_argument("--crop-um", type=float, default=24.0)
    p.add_argument("--noise-scales", default="0.5,1,2", help="robustness levels for c and d (x the defaults)")
    p.add_argument("--size-sigma", type=float, default=0.2)
    p.add_argument("--stain-shift", type=float, default=15.0)
    p.add_argument("--color-noise", type=float, default=10.0)
    p.add_argument("--blur-px", type=float, default=0.5)
    p.add_argument("--no-images", dest="save_images", action="store_false", help="save features only")
    p.add_argument("--no-qc", dest="qc", action="store_false")
    d = main(p.parse_args())
    print(d.groupby(["level", "features"])[["top1", "top10", "median_rank"]].mean().round(3).to_string())
