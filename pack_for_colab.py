"""
pack_for_colab.py - zip what the Colab classifier notebook needs.

Usage (from XeniumPOC, any venv):
    python pack_for_colab.py --name region1
    python pack_for_colab.py --name s1_r0 s1_r1 s1_r2 s1_r3 s1_r4

Creates C:/data/xenium/colab_upload.zip containing
    classify_he.py                          (taken from this folder)
    regions/<name>/he.npy                   the H&E crop
    regions/<name>/meta.json                crop origin + alignment (for the resolution)
    regions/<name>/cells_processed.h5ad     optional: only for the Xenium comparison panel
"""

import argparse
import zipfile
from pathlib import Path

DATA = Path("C:/data/xenium")
REGIONS = DATA / "regions"
HERE = Path(__file__).resolve().parent

p = argparse.ArgumentParser()
p.add_argument("--name", nargs="+", required=True)
p.add_argument("--out", default=str(DATA / "colab_upload.zip"))
a = p.parse_args()

script = HERE / "classify_he.py"
if not script.exists():
    raise SystemExit(f"classify_he.py not found next to this script ({HERE})")

with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(script, "classify_he.py")
    for nm in a.name:
        rdir = REGIONS / nm
        for f, required in [("he.npy", True), ("meta.json", True), ("cells_processed.h5ad", False)]:
            path = rdir / f
            if path.exists():
                z.write(path, f"regions/{nm}/{f}")
            elif required:
                raise SystemExit(f"missing {path} - run crop_region.py for {nm} first")
            else:
                print(f"[note] {nm}: no {f} - the Xenium comparison panel will be skipped")
        print(f"added {nm}")

size_mb = Path(a.out).stat().st_size / 1e6
print(f"saved {a.out} ({size_mb:.1f} MB) - upload this file in the Colab notebook")
