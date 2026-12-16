"""
rb_common.py - shared pieces of the v2 re-baseline (numpy only): windows, costs, solvers, metrics, shuffles.

A window file (windows_v2.py) holds the board in LOCATION order plus, per dissection seed, the permutation:
    piece i = the cell at location perm[i]       (true_loc = perm)
Every run - Stage 1 OT/FGW and the matcher - is scored by score() on the same windows, seeds and truth.
"""

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from identity_eval import score_plan

EPS = 2e-2
RADII = (30, 50, 100)


# ---------------------------------------------------------------- windows
def window_names(root, split=None):
    import pandas as pd
    w = pd.read_csv(Path(root).expanduser() / "windows.csv")
    return list(w[w.split == split]["name"]) if split else list(w["name"])


def load_window(root, name, seed):
    """Dissected view of one window: board (location order) + pieces (piece order) + answer key."""
    f = np.load(Path(root).expanduser() / "windows" / f"{name}.npz", allow_pickle=True)
    perm = f[f"perm_s{seed}"].astype(int)
    return {"name": name, "seed": seed, "n": len(perm), "true_loc": perm,
            "rows": f["rows"].astype(int), "cell_id": f["cell_id"].astype(str),
            "xy_um": f["xy_um"].astype(float), "loc_type": f["cell_type"].astype(str),
            "loc_size": f["nucleus_area"].astype(float), "piece_size": f[f"piece_size_s{seed}"].astype(float),
            "C_loc": f["C_loc"].astype(float), "C_cell": f["C_cell"][np.ix_(perm, perm)].astype(float),
            "piece_type": f["cell_type"].astype(str)[perm]}


# ---------------------------------------------------------------- costs
def rescale(C, q=99):
    C = np.minimum(C, np.percentile(C, q))
    return (C - C.min()) / max(np.ptp(C), 1e-12)


def size_cost(w):
    """log size, z-scored on each side separately, |difference|, rescaled to [0, 1] (make_m.py)."""
    a, b = np.log(w["piece_size"]), np.log(w["loc_size"])
    a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    M = np.abs(a[:, None] - b[None, :])
    return (M - M.min()) / max(np.ptp(M), 1e-12)


def shared_cost(w, z_exp, z_img):
    """z_exp / z_img: dicts cell_id -> row of the exported embeddings. Pieces use their own cell's expression."""
    zi = z_img[w["rows"]]
    ze = z_exp[w["rows"][w["true_loc"]]]
    return rescale(1 - ze @ zi.T)


def combine(parts):
    M = sum(wt * C for C, wt in parts)
    return M / M.max() if len(parts) > 1 else M


# ---------------------------------------------------------------- solvers
def solve(w, M, alpha, eps=EPS):
    from run_ot import entropic_fgw, sinkhorn_log
    n = w["n"]
    p = np.ones(n) / n
    if alpha == 0:
        T, _, _ = sinkhorn_log(p, p, M - M.min(), eps)
    else:
        T, _ = entropic_fgw(w["C_cell"], w["C_loc"], p, p, eps, alpha, M=M, verbose=False)
    if not np.isfinite(T).all():
        raise ValueError("non-finite plan")
    return T


# ---------------------------------------------------------------- test-time shuffles (A4 nulls)
def tercile_groups(types, size):
    g = np.empty(len(types), dtype=object)
    for t in np.unique(types):
        k = np.where(types == t)[0]
        if len(k) < 3:
            g[k] = t + "|0"
            continue
        q = np.quantile(size[k], [1 / 3, 2 / 3])
        g[k] = [f"{t}|{int(b)}" for b in np.searchsorted(q, size[k], side="right")]
    return g


def within_group_perm(groups, rng):
    """pi with groups[pi[i]] == groups[i]: piece i is given the features of piece pi[i]."""
    pi = np.arange(len(groups))
    for g in np.unique(groups):
        k = np.where(groups == g)[0]
        pi[k] = k[rng.permutation(len(k))]
    return pi


def shuffle_groups(w, kind):
    """Groups over PIECES for a test-time shuffle: 'type' or 'type_size' (type x nucleus-area tercile)."""
    if kind == "type":
        return w["piece_type"]
    return tercile_groups(w["piece_type"], w["loc_size"][w["true_loc"]])


# ---------------------------------------------------------------- metrics
def score(T, w):
    """All per-window metrics for a plan T (pieces x locations)."""
    true_loc, xy = w["true_loc"], w["xy_um"]
    m, _ = score_plan(T, true_loc, w["loc_type"], w["loc_size"])
    pred = T.argmax(1)
    err = np.linalg.norm(xy[pred] - xy[true_loc], axis=1)
    m["median_err_um"] = float(np.median(err))
    for r in RADII:
        m[f"acc_{r}um"] = float(np.mean(err <= r))
    # hard one-to-one assignment (Hungarian on the plan)
    r_, c_ = linear_sum_assignment(-T)
    hard = np.empty(len(true_loc), int)
    hard[r_] = c_
    errh = np.linalg.norm(xy[hard] - xy[true_loc], axis=1)
    m["acc@1_hard"] = float(np.mean(hard == true_loc))
    m["acc_50um_hard"] = float(np.mean(errh <= 50))
    m["median_err_um_hard"] = float(np.median(errh))
    m["n"] = int(len(true_loc))
    m["chance@10"] = float(min(1.0, 10 / len(true_loc)))
    return m


def type_oracle_row(w):
    from identity_eval import type_oracle
    m = type_oracle(w["true_loc"], w["loc_type"], w["loc_size"])
    m["n"] = int(w["n"]); m["chance@10"] = float(min(1.0, 10 / w["n"]))
    return m
