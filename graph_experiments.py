"""
graph_experiments.py - helpers for the piece-graph experiments (used by graph_threshold_refine.ipynb).

1. Threshold: how good must the piece graph (C_cell) be before it improves placement?
   Degrade the TRUE neighbour graph step by step - keep a fraction of each piece's true 10 neighbours and fill
   the rest with "near-miss" cells at the same distances the learned model's wrong partners have (realistic),
   or with random cells - then measure graph quality and run OT on each.

2. Soft refinement: alternate placement and graph.
       C_bary  = P C_loc P^T          (P = transport plan scaled so rows sum to 1; the GW-barycenter update:
                                        "distance between two pieces = distance between where they were sent")
       C_new   = (1 - W) * C_learned + W * C_bary,   W_ij = beta * min(conf_i, conf_j)
   conf = how sharply each piece is placed (1 - row entropy, as a percentile), so unsure pieces keep the learned
   graph. Then re-solve with C_new. The learned graph and M stay in every round (fresh evidence each time).

Ground truth (true positions) is used only to BUILD the threshold graphs and to SCORE graphs - never inside
the refinement loop.
"""

import inspect

import numpy as np
from scipy.stats import spearmanr

from make_c_cell import hops_from_neighbours, normalize


# ---------------------------------------------------------------- truth (evaluation / threshold only)
def true_distances(d):
    perm = np.asarray(d["true_loc"]).astype(int)
    xy = np.asarray(d["loc_xy"], float)[perm] * float(d["he_um_per_px"])
    return np.linalg.norm(xy[:, None] - xy[None], axis=-1)


def knn_from_distance(D, k):
    D = D.astype(float).copy()
    np.fill_diagonal(D, np.inf)
    return np.argsort(D, axis=1, kind="stable")[:, :k]


def graph_quality(C, D_true, true_nb, k):
    """precision@k of C's k nearest pieces against the true k nearest, and Spearman(C, true distance)."""
    nb = knn_from_distance(C, k)
    prec = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(nb, true_nb)]))
    iu = np.triu_indices(len(C), 1)
    return prec, float(spearmanr(C[iu], D_true[iu])[0])


def build_C(nbrs):
    D, _ = hops_from_neighbours(nbrs, len(nbrs))
    return normalize(D)


# ---------------------------------------------------------------- 1. degraded graphs
def wrong_partner_distances(C_learned, D_true, true_nb, k):
    """True distances (um) of the learned graph's WRONG partners - what realistic mistakes look like."""
    nb = knn_from_distance(C_learned, k)
    out = []
    for i, (a, t) in enumerate(zip(nb, true_nb)):
        wrong = [j for j in a if j not in set(t)]
        out.extend(D_true[i, wrong])
    return np.asarray(out)


def degraded_neighbours(D_true, true_nb, frac, mode, wrong_dist, rng):
    """Each piece keeps round(frac*k) of its true neighbours; the rest are near-miss or random cells."""
    n, k = true_nb.shape
    n_keep = int(round(frac * k))
    out = np.empty((n, k), dtype=int)
    for i in range(n):
        keep = list(rng.choice(true_nb[i], size=n_keep, replace=False)) if n_keep else []
        banned = set(true_nb[i]) | {i}
        cand = np.array([j for j in range(n) if j not in banned])
        need = k - n_keep
        if mode == "random":
            fill = list(rng.choice(cand, size=need, replace=False))
        else:                                                 # near-miss: match the learned errors' distances
            fill = []
            for t in rng.choice(wrong_dist, size=need):
                avail = cand[~np.isin(cand, fill)]
                gap = np.abs(D_true[i, avail] - t) + rng.uniform(0, 1e-6, len(avail))
                fill.append(int(avail[np.argmin(gap)]))
        out[i] = keep + fill
    return out


# ---------------------------------------------------------------- OT wrapper
INIT_NAMES = ["T0", "G0", "T_init", "init", "T_start"]


def init_param(fn):
    params = inspect.signature(fn).parameters
    return next((nm for nm in INIT_NAMES if nm in params), None)


def solve(entropic_fgw, C1, C2, M, eps, alpha, T0=None):
    n, m = C1.shape[0], C2.shape[0]
    p, q = np.ones(n) / n, np.ones(m) / m
    kw = {}
    nm = init_param(entropic_fgw)
    if T0 is not None and nm:
        kw[nm] = T0
    T, hist = entropic_fgw(C1, C2, p, q, eps, alpha, M=M, verbose=False, **kw)
    if not np.isfinite(T).all():
        raise ValueError("NaN/inf in T")
    return T


# ---------------------------------------------------------------- 2. refinement
def barycentric_graph(T, C_loc):
    P = T / T.sum(1, keepdims=True)                          # each piece's distribution over locations
    return (P @ C_loc @ P.T).astype(np.float32)


def confidence(T):
    """1 - normalized row entropy, converted to percentiles in [0, 1] (sharpest piece = 1)."""
    P = T / T.sum(1, keepdims=True)
    H = -(P * np.log(np.clip(P, 1e-300, None))).sum(1) / np.log(T.shape[1])
    c = 1 - H
    return (np.argsort(np.argsort(c)) + 0.5) / len(c)


def blend(C_prior, C_bary, beta, conf=None):
    W = beta if conf is None else beta * np.minimum.outer(conf, conf)
    return ((1 - W) * C_prior + W * C_bary).astype(np.float32)
