"""
make_m_type.py - build the cell-type cost M_type and combine it with the size cost M_size.

  Location side (h): each board location is matched to a HoVer-Net nucleus (he_nuclei.csv from
                     classify_he.py); its class probabilities come from the classifier.
                     Unmatched locations get uniform probabilities (no information).
  Piece side (q):    each piece's own expression-derived cell type, mapped to the same coarse
                     H&E classes with the MAPPING table below.
  M_type[i, j] = -log( q_i . h_j + 1e-6 ), rescaled to [0, 1]
  M = (1 - w) * M_size + w * M_type, rescaled to [0, 1]      (w = --w-type)

No leakage: h comes only from the H&E image, q only from the piece's expression.
The diagnostics at the end use the answer key and are evaluation only.

Usage (from XeniumPOC, main .venv; needs dissection + M_size from the earlier steps and he_nuclei.csv):
    python make_m_type.py --name s1_r0
    python make_m_type.py --name s1_r0 --w-type 0.3 --match-um 6
Then:
    python run_ot.py --name s1_r0 --alpha 0.5 --eps 0.02 --m-file <file it prints>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("C:/data/xenium")
REGIONS = DATA / "regions"
DEFAULT_COSTS = "kc10c_kl6c_cell"

CLASSES = ["neoplastic", "inflammatory", "connective", "epithelial", "dead"]

# fine expression cell type -> probabilities over CLASSES (neoplastic, inflammatory, connective, epithelial, dead)
# Hand-written from what each type looks like in H&E; ambiguous types are split.
MAPPING = {
    "Invasive_Tumor":          [0.85, 0.00, 0.00, 0.15, 0.00],
    "Prolif_Invasive_Tumor":   [0.85, 0.00, 0.00, 0.15, 0.00],
    "DCIS_1":                  [0.80, 0.00, 0.00, 0.20, 0.00],
    "DCIS_2":                  [0.80, 0.00, 0.00, 0.20, 0.00],
    "Myoepi_ACTA2+":           [0.10, 0.00, 0.40, 0.50, 0.00],
    "Myoepi_KRT15+":           [0.10, 0.00, 0.40, 0.50, 0.00],
    "Stromal":                 [0.00, 0.10, 0.90, 0.00, 0.00],
    "Endothelial":             [0.00, 0.05, 0.80, 0.15, 0.00],
    "Perivascular-Like":       [0.00, 0.05, 0.95, 0.00, 0.00],
    "CD4+_T_Cells":            [0.00, 0.85, 0.15, 0.00, 0.00],
    "CD8+_T_Cells":            [0.00, 0.85, 0.15, 0.00, 0.00],
    "B_Cells":                 [0.00, 0.85, 0.15, 0.00, 0.00],
    "Mast_Cells":              [0.00, 0.70, 0.30, 0.00, 0.00],
    "Macrophages_1":           [0.00, 0.60, 0.40, 0.00, 0.00],
    "Macrophages_2":           [0.00, 0.60, 0.40, 0.00, 0.00],
    "IRF7+_DCs":               [0.00, 0.60, 0.40, 0.00, 0.00],
    "LAMP3+_DCs":              [0.00, 0.60, 0.40, 0.00, 0.00],
    "Stromal_&_T_Cell_Hybrid": [0.00, 0.50, 0.50, 0.00, 0.00],
    "T_Cell_&_Tumor_Hybrid":   [0.50, 0.50, 0.00, 0.00, 0.00],
    # "Unlabeled" and anything not listed -> uniform
}


def piece_probs(types, floor):
    K = len(CLASSES)
    q = np.zeros((len(types), K))
    unknown = {}
    for i, t in enumerate(types):
        if t in MAPPING:
            q[i] = MAPPING[t]
        else:
            q[i] = 1.0 / K
            unknown[t] = unknown.get(t, 0) + 1
    q = (1 - floor) * q + floor / K          # small floor: no class is ever impossible
    return q / q.sum(1, keepdims=True), unknown


def location_probs(loc_xy, he, um_px, match_um, floor, method):
    """Match locations to classifier nuclei and return h (n_loc x K) plus match info."""
    K = len(CLASSES)
    n = len(loc_xy)
    h = np.full((n, K), 1.0 / K)
    matched = np.zeros(n, dtype=bool)
    match_dist = np.full(n, np.nan)

    nuc = he[he["class"].isin(CLASSES)].reset_index(drop=True)          # drops 'background'
    if len(nuc) == 0:
        return h, matched, match_dist
    D = cdist(loc_xy, nuc[["x_px", "y_px"]].to_numpy()) * um_px          # microns
    if method == "one2one":
        big = 1e6
        rows, cols = linear_sum_assignment(np.where(D <= match_um, D, big))
        pairs = [(r, c) for r, c in zip(rows, cols) if D[r, c] <= match_um]
    else:
        nearest = D.argmin(1)
        pairs = [(r, c) for r, c in enumerate(nearest) if D[r, c] <= match_um]

    for r, c in pairs:
        cls = CLASSES.index(nuc.loc[c, "class"])
        p = float(np.clip(nuc.loc[c, "prob"], 0, 1)) if np.isfinite(nuc.loc[c, "prob"]) else 0.5
        row = np.full(K, (1 - p) / (K - 1))
        row[cls] = p
        h[r] = (1 - floor) * row + floor / K
        matched[r] = True
        match_dist[r] = D[r, c]
    return h, matched, match_dist


def main(a):
    rdir = REGIONS / a.name
    dis_file = f"dissection_{a.costs}_seed{a.seed}.npz"
    d = np.load(rdir / dis_file, allow_pickle=True)
    n = len(d["true_loc"])
    um_px = float(d["he_um_per_px"])

    he_path = rdir / "he_nuclei.csv"
    if not he_path.exists():
        raise SystemExit(f"{he_path} not found - run classify_he.py (or the Colab notebook) for {a.name}")
    he = pd.read_csv(he_path)

    # ---------------- q (pieces) and h (locations)
    piece_type = np.asarray(d["piece_type"]).astype(str)
    q, unknown = piece_probs(piece_type, a.floor)
    if unknown:
        print(f"[note] types not in MAPPING (given uniform probabilities): {unknown}")
    h, matched, mdist = location_probs(np.asarray(d["loc_xy"], float), he, um_px, a.match_um, a.floor, a.match)
    print(f"{a.name}: {matched.mean():.1%} of {n} locations matched to a classifier nucleus "
          f"within {a.match_um} um ({a.match}); the rest get uniform probabilities")

    # ---------------- M_type and combined M
    M_type = -np.log(q @ h.T + 1e-6)
    M_type = (M_type - M_type.min()) / max(np.ptp(M_type), 1e-12)

    msize_file = rdir / f"M_size_zscore_abs_{a.costs}_seed{a.seed}.npz"
    if not msize_file.exists():
        raise SystemExit(f"{msize_file.name} not found - run make_m.py for this region/seed first")
    M_size = np.load(msize_file)["M"].astype(float)
    M = (1 - a.w_type) * M_size + a.w_type * M_type
    M = M / M.max()

    # ---------------- diagnostics (evaluation only: uses the answer key)
    true_loc = d["true_loc"]
    idx = np.arange(n)

    def ranks(C):
        # average rank of the true location among all locations; ties share the rank
        # (M_type has many exact ties, so counting only strictly-lower costs would flatter it)
        t = C[idx, true_loc][:, None]
        return (C < t).sum(1) + ((C == t).sum(1) - 1) / 2

    def rank_stats(C):
        r = ranks(C)
        return np.mean(r < 1), np.mean(r < 10), np.median(r)

    print("how informative each cost is on its own (rank of the true location; chance top-10 = "
          f"{10 / n:.1%}, random median rank ~{n // 2}):")
    for label, C in [("M_size", M_size), ("M_type", M_type), (f"combined (w_type={a.w_type:g})", M)]:
        t1, t10, med = rank_stats(C)
        print(f"  {label:24s} top-1 {t1:6.1%}   top-10 {t10:6.1%}   median rank {med:.0f}")

    agree_true = (q * h[true_loc]).sum(1)
    agree_rand = (q @ h.T).mean(1)
    print(f"  mean type agreement q.h: true location {agree_true.mean():.3f} vs average location "
          f"{agree_rand.mean():.3f}  (higher at the truth = M_type carries signal)")

    # confusion: piece's mapped class vs its true location's classifier class (matched locations only)
    m_true = matched[true_loc]
    piece_cls = np.where(np.ptp(q, axis=1) < 1e-9, "uniform (no type)", np.array(CLASSES)[q.argmax(1)])
    conf = pd.crosstab(pd.Series(piece_cls[m_true], name="piece class (expression)"),
                       pd.Series(np.array(CLASSES)[h.argmax(1)][true_loc][m_true], name="true location class (H&E)"),
                       normalize="index")
    print("\n(evaluation only) piece class vs its true location's H&E class, matched pairs, rows sum to 1:")
    print(conf.round(2).to_string())

    # ---------------- save
    tag_type = f"M_type_{a.costs}_seed{a.seed}"
    tag_comb = f"M_size+type{a.w_type:g}_{a.costs}_seed{a.seed}"
    settings = {"w_type": a.w_type, "match_um": a.match_um, "match": a.match, "floor": a.floor,
                "frac_locations_matched": float(matched.mean()), "unknown_types": unknown,
                "dissection_file": dis_file}
    np.savez(rdir / f"{tag_type}.npz", M=M_type.astype(np.float32), q=q, h=h, matched=matched,
             settings=json.dumps(settings))
    np.savez(rdir / f"{tag_comb}.npz", M=M.astype(np.float32), settings=json.dumps(settings))
    conf.to_csv(rdir / f"{tag_type}_confusion.csv")

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for k, (label, C) in enumerate([("M_size", M_size), ("M_type", M_type), ("combined", M)]):
        ax[0].hist(ranks(C), bins=40, histtype="step", lw=1.5, label=label)
    ax[0].set_xlabel("rank of true location (0 = best)")
    ax[0].set_title("how well each cost picks out the true location")
    ax[0].legend()
    ax[1].hist(agree_true, bins=30, alpha=0.6, label="true location")
    ax[1].hist(agree_rand, bins=30, alpha=0.6, label="average location")
    ax[1].set_xlabel("type agreement q.h")
    ax[1].legend()
    ax[1].set_title("type agreement at the truth vs on average")
    im = ax[2].imshow(conf.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax[2].set_xticks(range(conf.shape[1])); ax[2].set_xticklabels(conf.columns, rotation=45, ha="right")
    ax[2].set_yticks(range(conf.shape[0])); ax[2].set_yticklabels(conf.index)
    for i in range(conf.shape[0]):
        for j in range(conf.shape[1]):
            ax[2].text(j, i, f"{conf.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
    fig.colorbar(im, ax=ax[2], shrink=0.8)
    ax[2].set_title("evaluation only: piece class vs true location class")
    fig.tight_layout()
    fig.savefig(rdir / f"{tag_type}_check.png", dpi=150)

    print(f"\nsaved {rdir / (tag_type + '.npz')} and {rdir / (tag_comb + '.npz')}")
    print(f"run:  python run_ot.py --name {a.name} --costs {a.costs} --seed {a.seed} "
          f"--alpha 0.5 --eps 0.02 --m-file {tag_comb}.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build M_type and combine it with M_size.")
    p.add_argument("--name", default="region1")
    p.add_argument("--costs", default=DEFAULT_COSTS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--w-type", type=float, default=0.5, help="weight of M_type in the combined M (0-1)")
    p.add_argument("--match-um", type=float, default=6.0, help="max location-to-nucleus distance")
    p.add_argument("--match", choices=["one2one", "nearest"], default="one2one",
                   help="one2one: each classifier nucleus used at most once (Hungarian)")
    p.add_argument("--floor", type=float, default=0.05,
                   help="mix this much uniform probability into q and h (guards against overconfidence)")
    main(p.parse_args())
