"""
make_m.py - build a feature cost matrix M (pieces x locations) from a dissection file.

Currently supports one feature: size
    piece side:    piece_size  (simulated sorter size)
    location side: loc_size    (nucleus area)
More features (e.g. a nuclear-stain intensity) can be added to FEATURES later.

Steps
  1. log-transform sizes (size errors are multiplicative, so log makes them even)
  2. normalize EACH SIDE SEPARATELY
       zscore : subtract that side's mean, divide by its SD
       rank   : replace each value by its percentile (only assumes "bigger matches bigger")
  3. distance between piece i and location j: |a_i - b_j| (abs) or (a_i - b_j)^2 (sq)
  4. rescale M to [0, 1]

Rows of M are pieces in the SHUFFLED order of the dissection; columns are locations.

Usage (from XeniumPOC, venv active):
    python make_m.py --name region1
    python make_m.py --name region1 --norm rank --dist sq

Then run OT with it, e.g.
    python run_ot.py --name region1 --alpha 0   --m-file M_size_zscore_abs_kc10c_kl6c_cell_seed0.npz
    python run_ot.py --name region1 --alpha 0.5 --m-file M_size_zscore_abs_kc10c_kl6c_cell_seed0.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

DATA = Path("C:/data/xenium")
REGIONS = DATA / "regions"
DEFAULT_COSTS = "kc10c_kl6c_cell"

FEATURES = {
    # name: (piece-side array key, location-side array key, transform)
    "size": ("piece_size", "loc_size", np.log),
}


def normalize(v, how):
    if how == "zscore":
        return (v - v.mean()) / (v.std() + 1e-12)
    if how == "rank":
        return (rankdata(v) - 0.5) / len(v)          # percentiles in (0, 1)
    raise ValueError(how)


def main(a):
    outdir = REGIONS / a.name
    dis_file = f"dissection_{a.costs}_seed{a.seed}.npz"
    d = np.load(outdir / dis_file, allow_pickle=True)
    n = len(d["true_loc"])

    feats = [f.strip() for f in a.features.split(",")]
    M = np.zeros((n, len(d["loc_xy"])))
    for f in feats:
        pk, lk, transform = FEATURES[f]
        pa = normalize(transform(np.asarray(d[pk], dtype=float)), a.norm)
        lo = normalize(transform(np.asarray(d[lk], dtype=float)), a.norm)
        diff = pa[:, None] - lo[None, :]
        M += np.abs(diff) if a.dist == "abs" else diff ** 2
    M = M / M.max()

    # ---------------- how informative is M on its own? (uses the answer key - evaluation only)
    true_loc = d["true_loc"]
    m_true = M[np.arange(n), true_loc]
    rank = (M < m_true[:, None]).sum(1)                  # 0 = true location has the lowest cost
    print(f"M ({'+'.join(feats)}, {a.norm}, {a.dist}): {n} x {M.shape[1]}, range {M.min():.3f}-{M.max():.3f}")
    print(f"  true location has the lowest cost for {np.mean(rank == 0):.1%} of pieces (chance {1 / n:.1%})")
    print(f"  true location within the 10 lowest costs for {np.mean(rank < 10):.1%} (chance {10 / n:.1%})")
    print(f"  median rank of the true location: {np.median(rank):.0f} of {n} (random ~{n // 2})")

    # ---------------- scale check against the structure term at the starting plan
    C1, C2 = d["C_cell"].astype(float), d["C_loc"].astype(float)
    p = np.ones(n) / n
    q = np.ones(C2.shape[0]) / C2.shape[0]
    T0 = np.outer(p, q)
    G = (C1 ** 2 @ p)[:, None] + (C2 ** 2 @ q)[None, :] - 2.0 * C1 @ T0 @ C2.T
    print(f"  scale check - spread (max-min) of M: {np.ptp(M):.3g}, of the GW cost at the start: {np.ptp(G):.3g}")
    print("    (if these differ by >10x, alpha=0.5 is not a real 50/50 mix)")

    tag = f"M_{'+'.join(feats)}_{a.norm}_{a.dist}_{a.costs}_seed{a.seed}"
    settings = {"features": feats, "norm": a.norm, "dist": a.dist, "dissection_file": dis_file,
                "top1_alone": float(np.mean(rank == 0)), "top10_alone": float(np.mean(rank < 10))}
    np.savez(outdir / f"{tag}.npz", M=M.astype(np.float32), settings=json.dumps(settings))
    print(f"saved {outdir / (tag + '.npz')}")
    print(f"use it with:  python run_ot.py --name {a.name} --costs {a.costs} --seed {a.seed} "
          f"--alpha 0.5 --m-file {tag}.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build a feature cost matrix M from a dissection.")
    p.add_argument("--name", default="region1")
    p.add_argument("--costs", default=DEFAULT_COSTS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--features", default="size", help="comma-separated; available: size")
    p.add_argument("--norm", choices=["zscore", "rank"], default="zscore")
    p.add_argument("--dist", choices=["abs", "sq"], default="abs")
    main(p.parse_args())
