"""
classify_he.py - segment and classify nuclei in a region's H&E crop with HoVer-Net (PanNuke),
using TIAToolbox. This is the H&E side (h) of M_type.

What it does, per region:
  1. loads regions/<name>/he.npy and works out its resolution (um per pixel)
  2. resizes the crop to ~0.25 um/px (the resolution the PanNuke model was trained at)
  3. runs HoVer-Net (hovernet_fast-pannuke): every nucleus it finds gets a centroid, outline,
     predicted class and a probability
  4. maps coordinates back to the original crop pixels and saves:
       he_nuclei.csv            one row per classifier nucleus: x_px, y_px, area_um2, type_id, class, prob
       he_nuclei_contours.npz   outlines (for plotting / later use)
       he_classes_check.png     overlay + comparison with Xenium cell types
       he_vs_xenium_types.csv   (evaluation only) Xenium cell type vs classifier class, row-normalized
  5. preview of the matching step: how many Xenium cells have a classifier nucleus within --match-um

Install (venv active):  pip install tiatoolbox      (on Windows, if OpenSlide errors: pip install openslide-bin)

Usage (from XeniumPOC):
    python classify_he.py --name region1
    python classify_he.py --name s1_r0 s1_r1 s1_r2 s1_r3 s1_r4
    python classify_he.py --name region1 --id-map pannuke5     # only if the classes look shifted (see below)

Class IDs: TIAToolbox's PanNuke model is documented as
    0 background, 1 neoplastic, 2 inflammatory, 3 connective, 4 dead, 5 non-neoplastic epithelial   (pannuke6, default)
Some older docs list a 5-class numbering without background
    0 neoplastic, 1 inflammatory, 2 connective, 3 dead, 4 non-neoplastic epithelial                  (pannuke5)
Check the overlay: tumor nuclei should be labelled "neoplastic" and lymphocytes "inflammatory".
The script also prints a hint if the IDs look like the other numbering.
"""

import argparse
import inspect
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.spatial import cKDTree

DATA = Path("C:/data/xenium")
REGIONS = DATA / "regions"

ID_MAPS = {
    "pannuke6": {0: "background", 1: "neoplastic", 2: "inflammatory", 3: "connective",
                 4: "dead", 5: "epithelial"},
    "pannuke5": {0: "neoplastic", 1: "inflammatory", 2: "connective", 3: "dead", 4: "epithelial"},
}
CLASSES = ["neoplastic", "inflammatory", "connective", "epithelial", "dead"]
CLASS_COLORS = {"neoplastic": "red", "inflammatory": "lime", "connective": "deepskyblue",
                "epithelial": "orange", "dead": "black", "background": "gray"}


# ---------------------------------------------------------------- helpers
def he_um_per_px(rdir):
    """Microns per H&E pixel from meta.json (alignment matrix: H&E px -> Xenium px)."""
    meta = json.loads((rdir / "meta.json").read_text())
    A = np.asarray(meta["alignment_matrix"], dtype=float)
    return float(np.sqrt(abs(np.linalg.det(A[:2, :2]))) * meta["pixel_size_um"])


def resize(img, scale):
    from PIL import Image
    h, w = img.shape[:2]
    new = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return np.asarray(Image.fromarray(img).resize(new, Image.LANCZOS))


def polygon_area(c):
    x, y = c[:, 0], c[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def clean_contour(raw, img_shape):
    """Contour as an (N, 2) array of (x, y) points inside the image.
    TIAToolbox 2.x can return padded contour arrays (filler values far outside the image);
    those points are dropped. Returns an empty (0, 2) array if fewer than 3 valid points remain."""
    h, w = img_shape[:2]
    c = np.asarray(raw, dtype=float).reshape(-1, 2)
    ok = np.isfinite(c).all(1) & (c[:, 0] >= -2) & (c[:, 0] <= w + 2) & (c[:, 1] >= -2) & (c[:, 1] <= h + 2)
    c = c[ok]
    return c if len(c) >= 3 else np.zeros((0, 2))


def run_hovernet(img_path, save_dir, use_gpu, img_shape):
    """Run hovernet_fast-pannuke on one image tile. Returns a list of dicts
    with centroid (x, y), contour (N x 2), prob, type. Handles TIAToolbox 1.x and 2.x APIs."""
    import tiatoolbox
    from tiatoolbox.models.engine.nucleus_instance_segmentor import NucleusInstanceSegmentor

    major = int(tiatoolbox.__version__.split(".")[0])
    device = "cuda" if use_gpu else "cpu"
    if save_dir.exists():
        shutil.rmtree(save_dir)                          # TIAToolbox refuses to overwrite
    print(f"TIAToolbox {tiatoolbox.__version__}, running on {device}")

    if major >= 2:
        import zarr
        seg = NucleusInstanceSegmentor(model="hovernet_fast-pannuke", num_workers=0,
                                       batch_size=4, device=device)
        out = seg.run(images=[img_path], save_dir=save_dir, patch_mode=False,
                      input_resolutions=[{"units": "baseline", "resolution": 1.0}],
                      auto_get_mask=False)
        store = out.get(img_path, out.get(str(img_path), next(iter(out.values()))))
        z = zarr.open(str(store), mode="r")
        items = [{"centroid": c, "contour": ct, "prob": p, "type": t}
                 for c, ct, p, t in zip(z["centroid"], z["contours"], z["prob"], z["type"])]
    else:
        import joblib
        seg = NucleusInstanceSegmentor(pretrained_model="hovernet_fast-pannuke",
                                       num_loader_workers=0, num_postproc_workers=0, batch_size=4)
        kw = {"save_dir": str(save_dir), "mode": "tile", "crash_on_exception": True}
        params = inspect.signature(seg.predict).parameters
        if "device" in params:
            kw["device"] = device
        elif "on_gpu" in params:
            kw["on_gpu"] = use_gpu
        out = seg.predict([str(img_path)], **kw)
        items = list(joblib.load(f"{out[0][1]}.dat").values())

    nuclei = []
    for it in items:
        contour = clean_contour(it["contour"], img_shape)
        nuclei.append({
            "centroid": np.asarray(it["centroid"], dtype=float).ravel()[:2],
            "contour": contour,
            "prob": float(it["prob"]) if it["prob"] is not None else np.nan,
            "type": int(it["type"]) if it["type"] is not None else -1,
        })
    return nuclei


# ---------------------------------------------------------------- per region
def process(name, a):
    rdir = REGIONS / name
    he = np.load(rdir / "he.npy")[..., :3].astype(np.uint8)
    um_px = he_um_per_px(rdir)
    scale = um_px / a.target_mpp
    print(f"\n=== {name}: H&E crop {he.shape[1]}x{he.shape[0]} px at {um_px:.3f} um/px ===")
    if abs(scale - 1) > 0.05:
        img = resize(he, scale)
        print(f"resized by {scale:.2f}x to {img.shape[1]}x{img.shape[0]} px (~{a.target_mpp} um/px)")
    else:
        img, scale = he, 1.0
        print("resolution already close to target - no resize")

    work = rdir / "hovernet_work"
    work.mkdir(exist_ok=True)
    img_path = work / "he_input.png"
    plt.imsave(img_path, img)

    nuclei = run_hovernet(img_path, work / "out", a.gpu, img.shape)
    print(f"HoVer-Net found {len(nuclei)} nuclei")
    if not nuclei:
        print("[warn] no nuclei found - check he_input.png and the resolution")
        return

    # ---------------- back to original crop pixels; class names
    types = np.array([n["type"] for n in nuclei])
    ids, counts = np.unique(types, return_counts=True)
    print("raw type-id counts:", {int(i): int(c) for i, c in zip(ids, counts)})
    id_map = ID_MAPS[a.id_map]
    if a.id_map == "pannuke6" and types.max() <= 4 and (types == 0).mean() > 0.2:
        print("[hint] many nuclei have id 0 and none have id 5 - the 5-class numbering may apply; "
              "if the overlay looks wrong, rerun with --id-map pannuke5")
    if a.id_map == "pannuke5" and (types == 5).any():
        print("[hint] id 5 appears - the 6-class numbering (pannuke6, the default) probably applies")

    xy = np.array([n["centroid"] for n in nuclei]) / scale
    contours = [n["contour"] / scale for n in nuclei]
    area_um2 = np.array([polygon_area(c) if len(c) >= 3 else np.nan for c in contours]) * um_px ** 2
    n_bad = int(np.isnan(area_um2).sum())
    if n_bad:
        print(f"[note] {n_bad} nuclei had no usable outline (area left blank)")
    df = pd.DataFrame({
        "nucleus_id": np.arange(len(nuclei)),
        "x_px": xy[:, 0], "y_px": xy[:, 1],
        "area_um2": area_um2,
        "type_id": types,
        "class": [id_map.get(t, f"unknown_{t}") for t in types],
        "prob": [n["prob"] for n in nuclei],
    })
    df.to_csv(rdir / "he_nuclei.csv", index=False)
    np.savez(rdir / "he_nuclei_contours.npz", contours=np.array(contours, dtype=object),
             um_per_px=um_px, id_map=a.id_map)
    print("classes:", df["class"].value_counts().to_dict())
    print(f"median nucleus area {np.nanmedian(area_um2):.1f} um^2, median prob {df['prob'].median():.2f}")

    # ---------------- preview: match to Xenium cells (evaluation only for the crosstab)
    cells_path = rdir / ("cells_processed.h5ad" if (rdir / "cells_processed.h5ad").exists() else "cells.h5ad")
    xt = None
    xen_xy = xen_type = None
    try:
        import scanpy as sc
        cells = sc.read_h5ad(cells_path)
        xen_xy = np.asarray(cells.obsm["he_px"], dtype=float)
        xen_type = (cells.obs["cell_type"].astype(str).to_numpy()
                    if "cell_type" in cells.obs else np.array(["unknown"] * cells.n_obs))
        dist, idx = cKDTree(xy).query(xen_xy)
        dist_um = dist * um_px
        matched = dist_um <= a.match_um
        print(f"matching preview: {matched.mean():.1%} of {len(xen_xy)} Xenium cells have a classifier "
              f"nucleus within {a.match_um} um (median distance {np.median(dist_um):.1f} um)")
        mclass = np.where(matched, df["class"].to_numpy()[idx], "no match")
        xt = pd.crosstab(pd.Series(xen_type, name="xenium_cell_type"),
                         pd.Series(mclass, name="he_class"), normalize="index")
        xt.to_csv(rdir / "he_vs_xenium_types.csv")
        print("\nXenium cell types in this region (for the mapping table):")
        print(pd.Series(xen_type).value_counts().to_string())
        print("\n(evaluation only) fraction of each Xenium type assigned to each H&E class:")
        print(xt.round(2).to_string())
    except Exception as ex:
        print(f"[info] skipped the Xenium comparison ({ex!r})")

    # ---------------- check figure
    fig, ax = plt.subplots(1, 3, figsize=(22, 7.5), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    ax[0].imshow(he)
    for c, cls in zip(contours, df["class"]):
        if len(c) >= 3:
            ax[0].plot(*np.vstack([c, c[:1]]).T, color=CLASS_COLORS.get(cls, "magenta"), lw=0.8)
    present = [k for k in CLASS_COLORS if k in set(df["class"])]
    ax[0].legend(handles=[Patch(color=CLASS_COLORS[k], label=f"{k} ({(df['class'] == k).sum()})")
                          for k in present], fontsize=8, loc="upper right")
    ax[0].set_xlim(0, he.shape[1]); ax[0].set_ylim(he.shape[0], 0)
    ax[0].set_title("HoVer-Net (PanNuke) nuclei on H&E")
    ax[0].axis("off")

    ax[1].imshow(he)
    if xen_xy is not None:
        cats = pd.Categorical(xen_type)
        cmap = plt.get_cmap("tab20")
        for k, cat in enumerate(cats.categories):
            m = cats == cat
            ax[1].scatter(*xen_xy[m].T, s=18, facecolors="none", edgecolors=[cmap(k % 20)],
                          linewidths=1, label=cat)
        ax[1].legend(fontsize=6, loc="upper right", markerscale=1.2)
    ax[1].set_title("Xenium cell types (expression) - for comparison")
    ax[1].axis("off")

    if xt is not None:
        im = ax[2].imshow(xt.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax[2].set_xticks(range(xt.shape[1]))
        ax[2].set_xticklabels(xt.columns, rotation=45, ha="right")
        ax[2].set_yticks(range(xt.shape[0]))
        ax[2].set_yticklabels(xt.index, fontsize=7)
        for i in range(xt.shape[0]):
            for j in range(xt.shape[1]):
                ax[2].text(j, i, f"{xt.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=6)
        fig.colorbar(im, ax=ax[2], shrink=0.7)
        ax[2].set_title("evaluation only: Xenium type -> H&E class\n(rows sum to 1)")
    else:
        ax[2].axis("off")

    fig.tight_layout()
    fig.savefig(rdir / "he_classes_check.png", dpi=150)
    print(f"saved {rdir / 'he_nuclei.csv'} and {rdir / 'he_classes_check.png'}")
    if not a.keep_work:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="HoVer-Net (PanNuke) nucleus classification on region H&E crops.")
    p.add_argument("--name", nargs="+", default=["region1"], help="one or more region names")
    p.add_argument("--target-mpp", type=float, default=0.25, help="um/px the model expects (PanNuke ~0.25)")
    p.add_argument("--id-map", choices=list(ID_MAPS), default="pannuke6")
    p.add_argument("--match-um", type=float, default=6.0,
                   help="max distance for a Xenium cell to count as matched to a classifier nucleus")
    p.add_argument("--gpu", action="store_true", help="use a CUDA GPU if you have one")
    p.add_argument("--keep-work", action="store_true", help="keep the resized image and raw TIAToolbox output")
    args = p.parse_args()
    for nm in args.name:
        process(nm, args)
