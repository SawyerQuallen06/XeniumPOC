"""
evaluate.py - score a transport plan T (pieces x locations) against the answer key.

Imported by run_ot.py, or run on a saved plan:
    python evaluate.py --name region1 --run <run_tag>

Metric families
  Exact placement      acc@k (true location in the top k), acc within r um, distance errors
  Shape (symmetry-     neighborhood preservation, pairwise-distance correlation,
   proof)              error after best rotation/reflection (Procrustes)
  Labels               cell type at the placed location matches the piece's own type
  Uncertainty          reliability diagram + expected calibration error (ECE), entropy
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from scipy.linalg import orthogonal_procrustes
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("C:/data/xenium")
REGIONS = DATA / "regions"


def evaluate(T, true_loc, loc_xy_px, um_per_px, piece_type=None, loc_type=None,
             ks=(1, 5, 10), radii_um=(10, 25, 50), n_neighbors=10, n_bins=10, seed=0):
    n = T.shape[0]
    P = T / np.maximum(T.sum(1, keepdims=True), 1e-300)       # each row = one piece's distribution
    idx = np.arange(n)
    xy = np.asarray(loc_xy_px, dtype=float) * um_per_px        # locations in microns
    true_xy = xy[true_loc]
    m, x = {}, {}

    # ---------------- exact placement
    p_true = P[idx, true_loc]
    rank = (P > p_true[:, None]).sum(1)                        # 0 = true location is the top choice
    for k in ks:
        m[f"acc@{k}"] = float(np.mean(rank < k))
        m[f"chance@{k}"] = k / n
    pred = P.argmax(1)
    err_argmax = np.linalg.norm(xy[pred] - true_xy, axis=1)
    exp_err = (P * cdist(true_xy, xy)).sum(1)                  # expected distance from the truth
    for r in radii_um:
        m[f"acc_within_{r}um"] = float(np.mean(err_argmax <= r))
    m["median_err_argmax_um"] = float(np.median(err_argmax))
    m["mean_expected_err_um"] = float(np.mean(exp_err))
    # reference: expected error if placement were uniformly random
    m["random_expected_err_um"] = float(cdist(true_xy, xy).mean())

    # ---------------- shape (invariant to rotation / reflection of the whole map)
    bary = P @ xy                                              # each piece's average predicted position
    c_true, c_bary = true_xy.mean(0), bary.mean(0)
    R, _ = orthogonal_procrustes(bary - c_bary, true_xy - c_true)
    aligned = (bary - c_bary) @ R + c_true
    m["median_err_bary_um"] = float(np.median(np.linalg.norm(bary - true_xy, axis=1)))
    m["median_err_bary_aligned_um"] = float(np.median(np.linalg.norm(aligned - true_xy, axis=1)))
    m["procrustes_reflected"] = bool(np.linalg.det(R) < 0)
    m["bary_spread_ratio"] = float(np.std(bary - c_bary) / np.std(true_xy - c_true))  # <<1 = collapsed

    k = min(n_neighbors, n - 1)
    nn_true = NearestNeighbors(n_neighbors=k).fit(true_xy).kneighbors(return_distance=False)
    nn_pred = NearestNeighbors(n_neighbors=k).fit(bary).kneighbors(return_distance=False)
    overlap = np.array([len(set(a) & set(b)) / k for a, b in zip(nn_true, nn_pred)])
    m[f"neighborhood_overlap@{k}"] = float(overlap.mean())
    m[f"neighborhood_chance@{k}"] = k / (n - 1)

    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, n, 50_000), rng.integers(0, n, 50_000)
    keep = i != j
    i, j = i[keep], j[keep]
    m["distance_spearman"] = float(spearmanr(
        np.linalg.norm(true_xy[i] - true_xy[j], axis=1),
        np.linalg.norm(bary[i] - bary[j], axis=1)).correlation)

    # ---------------- labels
    if piece_type is not None and loc_type is not None and len(piece_type) and len(loc_type):
        piece_type = np.asarray(piece_type).astype(str)
        loc_type = np.asarray(loc_type).astype(str)
        m["type_acc_argmax"] = float(np.mean(loc_type[pred] == piece_type))
        same = loc_type[None, :] == piece_type[:, None]
        m["type_acc_expected"] = float((P * same).sum(1).mean())
        _, counts = np.unique(loc_type, return_counts=True)
        m["type_chance"] = float(((counts / counts.sum()) ** 2).sum())

    # ---------------- uncertainty / calibration
    conf = P.max(1)
    correct = (pred == true_loc).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    bin_conf, bin_acc, bin_n = [], [], []
    ece = 0.0
    for t in range(n_bins):
        s = b == t
        if s.any():
            bin_conf.append(conf[s].mean())
            bin_acc.append(correct[s].mean())
            bin_n.append(int(s.sum()))
            ece += s.mean() * abs(conf[s].mean() - correct[s].mean())
    m["ece"] = float(ece)
    m["mean_confidence"] = float(conf.mean())
    entropy = -(P * np.log(np.maximum(P, 1e-300))).sum(1)
    m["mean_entropy"] = float(entropy.mean())
    m["max_entropy"] = float(np.log(n))
    m["entropy_vs_error_spearman"] = float(spearmanr(entropy, exp_err).correlation)

    x.update(xy=xy, true_xy=true_xy, bary=bary, aligned=aligned, err_argmax=err_argmax,
             exp_err=exp_err, conf=conf, correct=correct, entropy=entropy,
             bin_conf=np.array(bin_conf), bin_acc=np.array(bin_acc), bin_n=np.array(bin_n))
    return m, x


def print_metrics(m):
    groups = {
        "Exact placement": ["acc@", "chance@", "acc_within", "median_err_argmax", "mean_expected",
                            "random_expected"],
        "Shape (symmetry-proof)": ["median_err_bary", "procrustes", "bary_spread", "neighborhood",
                                   "distance_spearman"],
        "Labels": ["type_"],
        "Uncertainty": ["ece", "mean_confidence", "mean_entropy", "max_entropy", "entropy_vs"],
    }
    for title, prefixes in groups.items():
        rows = [(k, v) for k, v in m.items() if any(k.startswith(p) for p in prefixes)]
        if rows:
            print(f"\n{title}")
            for k, v in rows:
                print(f"  {k:32s} {v:.4f}" if isinstance(v, float) else f"  {k:32s} {v}")


def plot_evaluation(m, x, out_png, title="", he=None, um_per_px=1.0):
    fig, ax = plt.subplots(2, 3, figsize=(17, 11))

    # 1 reliability diagram
    a = ax[0, 0]
    a.plot([0, 1], [0, 1], "k--", lw=0.8)
    if len(x["bin_conf"]):
        a.plot(x["bin_conf"], x["bin_acc"], "o-")
    a.set_xlabel("confidence (top probability)")
    a.set_ylabel("accuracy (top choice correct)")
    a.set_title(f"reliability  (ECE = {m['ece']:.3f})")
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)

    # 2 true vs predicted (barycentric) positions
    a = ax[0, 1]
    a.scatter(*x["true_xy"].T, s=4, c="lightgray", label="true")
    a.scatter(*x["bary"].T, s=4, c="tab:red", label="predicted (average)")
    a.set_aspect("equal")
    a.invert_yaxis()
    a.legend(fontsize=7)
    a.set_title(f"positions (spread ratio {m['bary_spread_ratio']:.2f})")

    # 3 after best rotation/reflection
    a = ax[0, 2]
    a.scatter(*x["true_xy"].T, s=4, c="lightgray")
    a.scatter(*x["aligned"].T, s=4, c="tab:blue")
    a.set_aspect("equal")
    a.invert_yaxis()
    a.set_title(f"after Procrustes (reflected={m['procrustes_reflected']}), "
                f"median err {m['median_err_bary_aligned_um']:.0f} um")

    # 4 expected error on the tissue
    a = ax[1, 0]
    if he is not None:
        a.imshow(he, extent=[0, he.shape[1] * um_per_px, he.shape[0] * um_per_px, 0])
    s = a.scatter(*x["true_xy"].T, s=8, c=x["exp_err"], cmap="magma_r")
    fig.colorbar(s, ax=a, shrink=0.7, label="expected error (um)")
    a.set_aspect("equal")
    a.set_title("expected placement error, at each piece's true location")

    # 5 confidence on the tissue
    a = ax[1, 1]
    if he is not None:
        a.imshow(he, extent=[0, he.shape[1] * um_per_px, he.shape[0] * um_per_px, 0])
    s = a.scatter(*x["true_xy"].T, s=8, c=x["entropy"], cmap="viridis")
    fig.colorbar(s, ax=a, shrink=0.7, label="entropy (higher = less sure)")
    a.set_aspect("equal")
    a.set_title("uncertainty, at each piece's true location")

    # 6 error distribution
    a = ax[1, 2]
    a.hist(x["err_argmax"], bins=50)
    a.axvline(m["random_expected_err_um"], color="k", ls="--", label="random placement (mean)")
    a.set_xlabel("distance from top choice to truth (um)")
    a.legend(fontsize=7)
    a.set_title(f"acc@1 {m['acc@1']:.3f} | acc@10 {m['acc@10']:.3f} | "
                f"within 25um {m['acc_within_25um']:.3f}")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    print(f"saved {out_png}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate a saved run.")
    p.add_argument("--name", default="region1")
    p.add_argument("--run", required=True, help="run tag: evaluates regions/<name>/run_<run>.npz")
    a = p.parse_args()
    outdir = REGIONS / a.name
    r = np.load(outdir / f"run_{a.run}.npz", allow_pickle=True)
    d = np.load(outdir / str(r["dissection_file"]), allow_pickle=True)
    um = float(d["he_um_per_px"])
    m, x = evaluate(r["T"], d["true_loc"], d["loc_xy"], um, d["piece_type"], d["truth_loc_type"])
    print_metrics(m)
    he = np.load(outdir / "he.npy") if (outdir / "he.npy").exists() else None
    plot_evaluation(m, x, outdir / f"run_{a.run}_eval.png", title=a.run, he=he, um_per_px=um)
