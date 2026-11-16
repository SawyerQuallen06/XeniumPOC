"""
ceilings.py - "perfect information" feature costs, to measure how far each kind of information could take placement.

Every builder returns an (n_pieces x n_locations) cost in [0, 1] (low = good match), built from the ANSWER KEY
on purpose: these are upper bounds, never usable methods. They are added on top of the current best M:
    M = (1 - w) * M_current + w * M_ceiling,  then / max

Information sources:
  type      perfect cell type at every location (fine Xenium types, or 4 coarse classes)
            = the most a better H&E cell classifier could add
  expr      expression at every location known up to prediction noise, at a chosen R^2
            (R^2 = squared correlation between prediction and truth, per PC; current ridge ~ 0.33)
            = the most a better H&E -> expression model (GHIST-style, better encoders, ...) could add
  markers   k genes measured at every location (e.g. a small multiplex IF/RNA panel on the H&E section),
            exact or with measurement noise
            = what adding a few measured markers to the H&E would be worth

CAVEAT: pieces are exact copies of their cells' expression (the dissection adds no expression noise), so any
expression-based ceiling is optimistic - a perfectly predicted location matches its piece exactly. Noise is added
on the location side, and PIECE_R2 < 1 (notebook setting) also perturbs the pieces. Random noise is also kinder
than real model errors (which are systematic), so read the RANKING of sources more than the absolute numbers.
"""

import numpy as np

COARSE = {
    "Invasive_Tumor": "neoplastic", "Prolif_Invasive_Tumor": "neoplastic", "DCIS_1": "neoplastic", "DCIS_2": "neoplastic",
    "Myoepi_ACTA2+": "epithelial", "Myoepi_KRT15+": "epithelial",
    "Stromal": "connective", "Endothelial": "connective", "Perivascular-Like": "connective",
    "CD4+_T_Cells": "inflammatory", "CD8+_T_Cells": "inflammatory", "B_Cells": "inflammatory",
    "Mast_Cells": "inflammatory", "Macrophages_1": "inflammatory", "Macrophages_2": "inflammatory",
    "IRF7+_DCs": "inflammatory", "LAMP3+_DCs": "inflammatory",
}


def location_order(d):
    """inv[j] = the piece that came from location j."""
    return np.argsort(np.asarray(d["true_loc"]).astype(int))


def rescale(C, q=99):
    C = np.minimum(C, np.percentile(C, q))
    return (C - C.min()) / max(np.ptp(C), 1e-12)


# ---------------------------------------------------------------- type
def m_type_oracle(d, coarse=False):
    pt = np.asarray(d["piece_type"]).astype(str)
    lt = np.asarray(d["truth_loc_type"]).astype(str)
    if coarse:
        pt = np.array([COARSE.get(t, "other") for t in pt])
        lt = np.array([COARSE.get(t, "other") for t in lt])
    unknown = np.isin(pt, ["Unlabeled", "other", ""])[:, None] | np.isin(lt, ["Unlabeled", "other", ""])[None, :]
    M = (pt[:, None] != lt[None, :]).astype(float)
    M[unknown] = 0.5                                          # no information either way
    return M


# ---------------------------------------------------------------- expression with noise
def noisy(Y, r2, rng):
    """Y + noise such that corr(noisy, Y)^2 = r2 for every column."""
    if r2 >= 1:
        return Y.copy()
    sd = Y.std(0) * np.sqrt(1 / r2 - 1)
    return Y + rng.normal(size=Y.shape) * sd


def m_expr_oracle(d, r2, rng, Y_pieces=None, piece_r2=1.0):
    """Location expression = its true cell's expression + prediction noise (R^2 = r2); likelihood cost.
    piece_r2 < 1 also perturbs the pieces' expression (dissociation / different assay), for realism."""
    Y = np.asarray(d["X_pca"], float) if Y_pieces is None else Y_pieces
    Yl = noisy(Y[location_order(d)], r2, rng)
    Yp = noisy(Y, piece_r2, rng)
    tot = (1 / r2 - 1) + (1 / piece_r2 - 1)
    var_e = Y.var(0) * (tot if tot > 0 else 1e-3)
    A, B = Yp / np.sqrt(var_e), Yl / np.sqrt(var_e)
    C = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return rescale(C)


# ---------------------------------------------------------------- k measured markers
def pick_markers(components, genes, k):
    """Most informative genes: walk the PCs in order, take each PC's highest-|loading| gene not yet chosen."""
    chosen = []
    for pc in range(components.shape[0]):
        for g in np.argsort(-np.abs(components[pc])):
            if g not in chosen:
                chosen.append(int(g))
                break
        if len(chosen) == k:
            break
    return chosen, [genes[g] for g in chosen]


def m_markers(G_pieces, d, marker_idx, r2, rng, piece_r2=1.0):
    """k genes measured at each location (true values, optionally with measurement noise); likelihood cost."""
    Gp = G_pieces[:, marker_idx]
    return m_expr_oracle(d, r2, rng, Y_pieces=Gp, piece_r2=piece_r2)


def combine(M_base, M_new, w):
    M = (1 - w) * M_base + w * M_new
    return M / M.max()


# ---------------------------------------------------------------- realistic expression ceiling
def neighbourhood_mean(Y_loc, xy_um, r_um):
    """For each location: mean expression of the OTHER cells within r_um (itself if it has none)."""
    D = np.linalg.norm(xy_um[:, None] - xy_um[None], axis=-1)
    W = (D <= r_um).astype(float)
    np.fill_diagonal(W, 0)
    cnt = W.sum(1, keepdims=True)
    out = Y_loc.copy()
    has = cnt[:, 0] > 0
    out[has] = (W[has] @ Y_loc) / cnt[has]
    return out


def simulate_prediction(d, spec, r_um, noise_r2, rng, shrink=0.0):
    """What an image model of cell specificity `spec` would predict at each location (location order):
         spec * own cell's expression + (1 - spec) * mean of its neighbours within r_um,
       pulled toward the average cell by `shrink`, plus a little independent noise (noise_r2).
    Returns (prediction, true expression), both in location order."""
    Y = np.asarray(d["X_pca"], float)
    Y_loc = Y[location_order(d)]
    xy_um = np.asarray(d["loc_xy"], float) * float(d["he_um_per_px"])
    pred = spec * Y_loc + (1 - spec) * neighbourhood_mean(Y_loc, xy_um, r_um)
    mu = Y_loc.mean(0)
    pred = mu + (1 - shrink) * (pred - mu)
    pred = noisy(pred, noise_r2, rng) if noise_r2 < 1 else pred
    return pred, Y_loc


def r2_score(pred, true):
    """Variance-weighted R^2 over columns (same definition as fit_ridge.py)."""
    r2 = 1 - ((true - pred) ** 2).sum(0) / ((true - true.mean(0)) ** 2).sum(0)
    v = true.var(0)
    return float((r2 * v).sum() / v.sum())


def m_expr_realistic(d, spec, r_um, noise_r2, rng, piece_r2=1.0, shrink=0.0):
    """Likelihood cost between each piece's expression and the simulated prediction at each location.
    Sigma = per-PC variance of the simulated errors (as fit_ridge.py estimates it from validation residuals)."""
    pred, Y_loc = simulate_prediction(d, spec, r_um, noise_r2, rng, shrink)
    Y = np.asarray(d["X_pca"], float)
    Yp = noisy(Y, piece_r2, rng) if piece_r2 < 1 else Y
    var_e = (pred - Y_loc).var(0) + (Y.var(0) * (1 / piece_r2 - 1) if piece_r2 < 1 else 0) + 1e-6 * Y.var(0)
    A, B = Yp / np.sqrt(var_e), pred / np.sqrt(var_e)
    C = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return rescale(C), r2_score(pred, Y_loc)


def retrieval(M, d):
    """Cost on its own: top-1 / top-10 / median rank of the true location (evaluation only)."""
    tl = np.asarray(d["true_loc"]).astype(int)
    idx = np.arange(len(tl))
    t = M[idx, tl][:, None]
    r = (M < t).sum(1) + ((M == t).sum(1) - 1) / 2
    return {"top1": float(np.mean(r < 1)), "top10": float(np.mean(r < 10)), "median_rank": float(np.median(r))}
