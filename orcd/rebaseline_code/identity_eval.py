"""
identity_eval.py - does a cost recover INDIVIDUAL cells, or only shared cell type / volume?

Overall acc@10 rises whenever a cost sharpens cell type: any feature that says "T cell" pushes a piece towards
T-cell locations. Within-type evaluation removes that: for each piece, only the locations holding cells of its OWN
type are kept, the piece's transport row is renormalised over them, and its true location is ranked among them.
Chance is then 1 / (number of same-type cells) instead of 1 / N.

    within-type      groups = cell type of the true location ("cell_type", expression-derived)
    within-type+size groups = cell type x tercile of nucleus area (within that type, per window) - removes volume too

Reference rows:
    "type only (oracle)"  a plan that knows each piece's type perfectly and nothing else (uniform over same-type
                          locations). Its overall acc@10 = how much accuracy cell type alone buys; within type it
                          is at chance by construction.

Ranks use mid-ranks for ties (fair), so overall acc@10 can differ slightly from evaluate.py (which counts ties in
the piece's favour); for continuous plans the two agree.
"""

import numpy as np
import pandas as pd


def mid_rank(p, t):
    """Rank of value t among p (0 = largest); ties share the average rank."""
    return (p > t).sum() + ((p == t).sum() - 1) / 2


def size_groups(types, size, n_bins=3):
    """types x size tercile, terciles computed within each type."""
    out = np.empty(len(types), dtype=object)
    for t in np.unique(types):
        k = np.where(types == t)[0]
        if len(k) < n_bins:
            out[k] = [f"{t}|s0"] * len(k)
            continue
        q = np.quantile(size[k], np.linspace(0, 1, n_bins + 1)[1:-1])
        out[k] = [f"{t}|s{int(b)}" for b in np.searchsorted(q, size[k], side="right")]
    return out


def group_ranks(T, true_loc, loc_group):
    """Per piece: rank of its true location among the locations in its own group, and the group size."""
    n = T.shape[0]
    g_piece = loc_group[true_loc]
    members = {g: np.where(loc_group == g)[0] for g in np.unique(loc_group)}
    r, size = np.empty(n), np.empty(n, int)
    for i in range(n):
        cand = members[g_piece[i]]
        r[i] = mid_rank(T[i, cand], T[i, true_loc[i]])
        size[i] = len(cand)
    return r, size


def score_plan(T, true_loc, loc_type, loc_size):
    """Overall, within-type and within-type+size accuracy for one plan T (pieces x locations)."""
    n = T.shape[0]
    true_p = T[np.arange(n), true_loc]
    r_all = np.array([mid_rank(T[i], true_p[i]) for i in range(n)])
    pred = T.argmax(1)
    m = {"acc@1": float(np.mean(r_all < 1)), "acc@10": float(np.mean(r_all < 10)),
         "type_acc_argmax": float(np.mean(loc_type[pred] == loc_type[true_loc]))}
    per_piece = {"type": loc_type[true_loc]}
    for tag, groups in [("wt", loc_type), ("wts", size_groups(loc_type, loc_size))]:
        r, k = group_ranks(T, true_loc, groups)
        m[f"{tag}_acc@1"] = float(np.mean(r < 1))
        m[f"{tag}_acc@10"] = float(np.mean(r < 10))
        m[f"{tag}_chance@1"] = float(np.mean(1 / k))
        m[f"{tag}_chance@10"] = float(np.mean(np.minimum(1, 10 / k)))
        per_piece[f"{tag}_hit1"], per_piece[f"{tag}_hit10"] = r < 1, r < 10
        per_piece[f"{tag}_chance1"], per_piece[f"{tag}_chance10"] = 1 / k, np.minimum(1, 10 / k)
    return m, pd.DataFrame(per_piece)


def type_oracle(true_loc, loc_type, loc_size):
    """Expected scores of a plan that is uniform over the locations of the piece's own type (ties broken at
    random, so computed analytically rather than with mid-ranks)."""
    _, inv, cnt = np.unique(loc_type, return_inverse=True, return_counts=True)
    k = cnt[inv][true_loc]
    m = {"acc@1": float(np.mean(1 / k)), "acc@10": float(np.mean(np.minimum(1, 10 / k))), "type_acc_argmax": 1.0}
    for tag, groups in [("wt", loc_type), ("wts", size_groups(loc_type, loc_size))]:
        _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
        kg = cnt[inv][true_loc]
        m[f"{tag}_acc@1"] = m[f"{tag}_chance@1"] = float(np.mean(1 / kg))
        m[f"{tag}_acc@10"] = m[f"{tag}_chance@10"] = float(np.mean(np.minimum(1, 10 / kg)))
    return m
