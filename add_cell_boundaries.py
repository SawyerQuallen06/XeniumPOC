"""
add_cell_boundaries.py - save Xenium WHOLE-CELL outlines into existing region folders (crop pixels).

crop_region.py saved only nucleus outlines. A cell sorter images the whole cell, so the simulated sorter images
(simulate_sorter.py) use cell outlines. This reads outs/cell_boundaries.(parquet|csv.gz) once, maps the vertices
from Xenium microns into each region's H&E crop pixels with the SAME transform crop_region.py uses (inverse
alignment matrix, minus the crop origin from meta.json), and writes regions/<name>/cell_boundaries.csv.

Usage (from XeniumPOC, main .venv):
    python add_cell_boundaries.py                    # every region folder that has a meta.json
    python add_cell_boundaries.py --names s1_r0 s3_t0_300
Needs C:/data/xenium/outs/cell_boundaries.parquet or cell_boundaries.csv.gz (from the 10x Xenium download).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("C:/data/xenium")
OUTS = DATA / "outs"
REGIONS = DATA / "regions"


def main(a):
    regions_dir = Path(a.regions_dir)
    names = a.names or sorted(p.name for p in regions_dir.iterdir() if (p / "meta.json").exists())
    src = next((p for p in [Path(a.outs) / "cell_boundaries.parquet", Path(a.outs) / "cell_boundaries.csv.gz"]
                if p.exists()), None)
    if src is None:
        raise SystemExit(f"no cell_boundaries.parquet / .csv.gz in {a.outs} - download it from the 10x Xenium "
                         f"Rep1 page (it is part of the standard output bundle)")
    cb = pd.read_parquet(src) if src.suffix == ".parquet" else pd.read_csv(src)
    cb["cell_id"] = cb["cell_id"].astype(str)
    print(f"{src.name}: {cb['cell_id'].nunique():,} cells, {len(cb):,} vertices")

    for name in names:
        meta = json.loads((regions_dir / name / "meta.json").read_text())
        A_inv = np.linalg.inv(np.asarray(meta["alignment_matrix"], float))
        px = float(meta["pixel_size_um"])
        ox, oy = meta["he_origin_px"]
        H, W = meta["he_shape"][:2]
        xen = cb[["vertex_x", "vertex_y"]].to_numpy(float) / px            # Xenium microns -> Xenium px
        he = (A_inv @ np.c_[xen, np.ones(len(xen))].T).T[:, :2] - [ox, oy]  # -> H&E crop px
        inside = (he[:, 0] >= -20) & (he[:, 0] < W + 20) & (he[:, 1] >= -20) & (he[:, 1] < H + 20)
        ids = set(cb.loc[inside, "cell_id"])
        keep = cb["cell_id"].isin(ids).to_numpy()
        out = pd.DataFrame({"cell_id": cb.loc[keep, "cell_id"].to_numpy(), "x_px": he[keep, 0], "y_px": he[keep, 1]})
        out.to_csv(regions_dir / name / "cell_boundaries.csv", index=False)
        print(f"  {name}: outlines for {out['cell_id'].nunique()} cells")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Save whole-cell outlines into region folders.")
    p.add_argument("--names", nargs="*", default=None)
    p.add_argument("--outs", default=str(OUTS))
    p.add_argument("--regions-dir", default=str(REGIONS))
    main(p.parse_args())
