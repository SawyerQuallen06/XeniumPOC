"""
seeded.py - FGW / OT placement when the true positions of some cells ("anchors" / seeds) are known.

Anchors are fixed exactly: piece a sends all its mass to its true location, and that location takes nothing else.
The remaining (free) pieces and locations are solved as usual, but the structure term still sees the whole plan,
anchors included - so an anchor pulls its expression-graph neighbours towards its spatial neighbours. With alpha = 0
(no structure) anchors only remove themselves from the competition: that is the control.

    T = [ anchors: fixed one-to-one | free block: solved ]
    linearised GW cost = constC - 2 C1 T C2^T   (full T)     -> restricted to the free block each outer iteration
"""

import numpy as np

from run_ot import sinkhorn_log


def fgw_seeded(C1, C2, eps, alpha, M=None, anchors=(), anchor_locs=(), outer_iters=100, tol=1e-6,
               sinkhorn_iters=1000):
    n, m = C1.shape[0], C2.shape[0]
    p, q = np.ones(n) / n, np.ones(m) / m
    anchors, anchor_locs = np.asarray(anchors, int), np.asarray(anchor_locs, int)
    fr = np.setdiff1d(np.arange(n), anchors)
    fc = np.setdiff1d(np.arange(m), anchor_locs)
    pf, qf = p[fr], q[fc]
    T = np.zeros((n, m))
    T[anchors, anchor_locs] = p[anchors]
    T[np.ix_(fr, fc)] = np.outer(pf, qf) / pf.sum()
    Mf = None if M is None else M[np.ix_(fr, fc)]
    if alpha == 0:
        Tf, _, _ = sinkhorn_log(pf, qf, Mf - Mf.min(), eps, max_iter=sinkhorn_iters)
        T[np.ix_(fr, fc)] = Tf
        return T
    constC = (C1 ** 2 @ p)[:, None] + (C2 ** 2 @ q)[None, :]
    f = g = None
    for _ in range(outer_iters):
        G = (constC - 2.0 * C1 @ T @ C2.T)[np.ix_(fr, fc)]
        cost = alpha * G if Mf is None else (1 - alpha) * Mf + alpha * G
        Tf, f, g = sinkhorn_log(pf, qf, cost - cost.min(), eps, f, g, max_iter=sinkhorn_iters)
        change = np.abs(Tf - T[np.ix_(fr, fc)]).sum()
        T[np.ix_(fr, fc)] = Tf
        if change < tol:
            break
    return T


def pick_anchors(n, frac, strategy, xy_true, rng):
    """Indices of anchor pieces. random: uniform; spread: farthest-point sampling over the true positions."""
    k = max(1, int(round(frac * n)))
    if strategy == "random":
        return np.sort(rng.choice(n, k, replace=False))
    if strategy == "spread":
        sel = [int(rng.integers(n))]
        dmin = np.linalg.norm(xy_true - xy_true[sel[0]], axis=1)
        for _ in range(k - 1):
            j = int(dmin.argmax())
            sel.append(j)
            dmin = np.minimum(dmin, np.linalg.norm(xy_true - xy_true[j], axis=1))
        return np.sort(np.array(sel))
    raise ValueError(strategy)


def score_free(T, true_loc, anchors, xy_um, loc_type, loc_size, score_plan, dist_bins=(0, 25, 50, 100, np.inf)):
    """Accuracy on the non-anchor pieces only, over the non-anchor locations."""
    n, m = T.shape
    anchor_locs = true_loc[anchors]
    fr = np.setdiff1d(np.arange(n), anchors)
    fc = np.setdiff1d(np.arange(m), anchor_locs)
    col = -np.ones(m, int)
    col[fc] = np.arange(len(fc))
    sub = T[np.ix_(fr, fc)]
    tl = col[true_loc[fr]]
    met, _ = score_plan(sub, tl, loc_type[fc], loc_size[fc])
    pred = fc[sub.argmax(1)]
    err = np.linalg.norm(xy_um[pred] - xy_um[true_loc[fr]], axis=1)
    met["acc_within_50um"] = float(np.mean(err <= 50))
    met["median_err_um"] = float(np.median(err))
    # does the benefit stay local to the anchors?
    if len(anchors):
        d_anchor = np.min(np.linalg.norm(xy_um[true_loc[fr]][:, None] - xy_um[anchor_locs][None], axis=2), axis=1)
        for lo, hi in zip(dist_bins[:-1], dist_bins[1:]):
            k = (d_anchor >= lo) & (d_anchor < hi)
            tag = f"{lo:g}-{hi:g}um" if np.isfinite(hi) else f">{lo:g}um"
            met[f"within50 | anchor {tag}"] = float(np.mean(err[k] <= 50)) if k.any() else np.nan
            met[f"frac cells | anchor {tag}"] = float(k.mean())
    met["n_free"] = len(fr)
    return met
