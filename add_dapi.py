"""
add_dapi.py - save the Xenium DAPI (nuclear stain) image around each region, for the realistic sorter simulation.

A sorter images dissociated cells with its own optics and its own stains (here: a DNA dye), never with H&E. The
Xenium DAPI image is a real, independent measurement of the same nuclei, made with a different stain, instrument and
segmentation than the H&E. simulate_sorter_realistic.py uses it for the piece-side DNA readout, so the "color" link
between piece and board is a real cross-stain correlation (DAPI <-> hematoxylin), not a noisy copy of the H&E pixels.

Reads outs/morphology_focus.ome.tif (Xenium Onboard Analysis 1.x; for newer bundles pass the DAPI file in
outs/morphology_focus/ with --image) at a pyramid level (default 1 = 0.425 um/px, plenty for mean nuclear
intensity, and ~0.5 GB in memory for the whole slide; use --level 2 if memory is tight). For each region it saves
    regions/<name>/dapi.npy        uint16 crop covering the region (+ margin)
    regions/<name>/dapi_meta.json  level, downsample factor, crop origin in level pixels

Usage (from XeniumPOC):
    python add_dapi.py                        # every region folder that has a meta.json
    python add_dapi.py --names s1_r0 --level 2
"""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

DATA = Path("C:/data/xenium")


def find_image(outs, image):
    if image:
        return Path(image)
    for c in [outs / "morphology_focus.ome.tif", outs / "morphology_mip.ome.tif"]:
        if c.exists():
            return c
    d = outs / "morphology_focus"
    if d.is_dir():
        hits = sorted(d.glob("*dapi*.ome.tif")) or sorted(d.glob("*0000*.ome.tif"))
        if hits:
            return hits[0]
    raise SystemExit(f"no morphology_focus.ome.tif / morphology_mip.ome.tif in {outs} - download it from the 10x "
                     f"Xenium Rep1 page (part of the standard output bundle) or pass --image")


def read_level(path, level):
    with tifffile.TiffFile(path) as tf:
        s = tf.series[0]
        levels = s.levels if hasattr(s, "levels") else [s]
        level = min(level, len(levels) - 1)
        full = levels[0].shape
        arr = levels[level].asarray()
    arr = np.squeeze(arr)
    if arr.ndim == 3:                       # (C, Y, X) or (Z, Y, X): channel / plane 0 (DAPI)
        arr = arr[0]
    factor = float(full[-1]) / arr.shape[-1]          # last axis is X for DAPI (YX / CYX / ZYX)
    return arr, level, factor


def main(a):
    regions_dir = Path(a.regions_dir)
    names = a.names or sorted(p.name for p in regions_dir.iterdir() if (p / "meta.json").exists())
    todo = [n for n in names if a.overwrite or not (regions_dir / n / "dapi.npy").exists()]
    if not todo:
        print("all regions already have dapi.npy (use --overwrite to redo)")
        return
    path = find_image(Path(a.outs), a.image)
    print(f"reading {path.name} level {a.level} ...")
    img, level, factor = read_level(path, a.level)
    print(f"  level {level}: {img.shape}, downsample x{factor:.3g} ({0.2125 * factor:.3f} um/px), dtype {img.dtype}")
    for name in todo:
        meta = json.loads((regions_dir / name / "meta.json").read_text())
        A = np.asarray(meta["alignment_matrix"], float)
        ox, oy = meta["he_origin_px"]
        H, W = meta["he_shape"][:2]
        corners = np.array([[0, 0], [W, 0], [0, H], [W, H]], float) + [ox, oy]
        xen = (A @ np.c_[corners, np.ones(4)].T).T[:, :2] / factor        # Xenium px -> level px
        m = a.margin_um / (0.2125 * factor)
        x0, y0 = np.floor(xen.min(0) - m).astype(int)
        x1, y1 = np.ceil(xen.max(0) + m).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])
        crop = np.ascontiguousarray(img[y0:y1, x0:x1])
        np.save(regions_dir / name / "dapi.npy", crop)
        (regions_dir / name / "dapi_meta.json").write_text(json.dumps(
            {"image": path.name, "level": level, "downsample": factor, "origin_level_px": [int(x0), int(y0)],
             "um_per_px": 0.2125 * factor}, indent=1))
        print(f"  {name}: DAPI crop {crop.shape}, mean {crop.mean():.0f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Save Xenium DAPI crops into region folders.")
    p.add_argument("--names", nargs="*", default=None)
    p.add_argument("--outs", default=str(DATA / "outs"))
    p.add_argument("--image", default=None, help="DAPI OME-TIFF (default: outs/morphology_focus.ome.tif)")
    p.add_argument("--regions-dir", default=str(DATA / "regions"))
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--margin-um", type=float, default=20.0)
    p.add_argument("--overwrite", action="store_true")
    main(p.parse_args())
