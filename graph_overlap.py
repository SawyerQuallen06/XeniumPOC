"""
graph_overlap.py - does the expression graph (C_cell) agree with the spatial graph (C_loc)?

FGW assumes that cells which are neighbours in expression space are neighbours in the tissue. This measures that
directly on the true cells of a window, with the same graphs costs.py builds:
    expression graph  k-NN (default 10) on the 30 expression PCs, Euclidean, made undirected (union)
    spatial graph     k-NN (default 6) on the cell centroids, made undirected (union)

Per window:
    precision     fraction of expression edges that are also spatial edges            (chance = edge density)
    same-type     the same, for a graph that links random pairs of SAME-TYPE cells     ("same type is nearby")
    within r      fraction of expression neighbours within 25 / 50 / 100 um, vs all pairs
    spearman      rank correlation of C_cell and C_loc over all pairs (what GW actually aligns)

Per cell (for the context split):
    precision_i   fraction of the cell's expression neighbours that are its spatial neighbours
    same-type_i   fraction of its same-type cells that are its spatial neighbours (what "type only" would give)
    mixing        entropy of cell types among its spatial neighbours (0 = all one type)
    boundary      a tumour cell with a non-tumour spatial neighbour, or the reverse
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from sklearn.neighbors import kneighbors_graph

TUMOUR_KEYS = ("tumor", "dcis")


def is_tumour(t):
    s = str(t).lower()
    return any(k in s for k in TUMOUR_KEYS)


def knn_undirected(X, k):
    A = kneighbors_graph(X, n_neighbors=k, mode="connectivity", include_self=False)
    A = ((A + A.T) > 0).astype(np.int8)
    return csr_matrix(A)


def to_location_order(true_loc, n):
    """inv[j] = piece whose true location is j."""
    inv = np.empty(n, int)
    inv[true_loc] = np.arange(n)
    return inv


def window_overlap(d, k_expr=10, k_loc=6, radii=(25, 50, 100), rng=None):
    rng = rng or np.random.default_rng(0)
    true_loc = np.asarray(d["true_loc"]).astype(int)
    n = len(true_loc)
    inv = to_location_order(true_loc, n)
    X = np.asarray(d["X_pca"], float)[inv]                      # expression in location order
    xy = np.asarray(d["loc_xy"], float) * float(d["he_um_per_px"])
    types = np.asarray(d["truth_loc_type"]).astype(str)

    E = knn_undirected(X, k_expr)
    S = knn_undirected(xy, k_loc)
    iu = np.triu_indices(n, 1)
    n_pairs = len(iu[0])
    both = E.multiply(S)
    n_e, n_s, n_both = E.nnz // 2, S.nnz // 2, both.nnz // 2
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))

    # same-type random graph with the same number of edges per cell
    same = types[:, None] == types[None, :]
    np.fill_diagonal(same, False)
    st_prec = float(S.toarray()[same].mean())                  # P(spatial edge | random same-type pair)

    r = {"n": n, "k_expr": k_expr, "k_loc": k_loc,
         "precision": n_both / n_e, "recall": n_both / n_s, "chance": n_s / n_pairs,
         "same_type_precision": st_prec}
    r["lift"] = r["precision"] / r["chance"]
    r["lift_vs_same_type"] = r["precision"] / st_prec
    Ed = E.toarray().astype(bool)
    for rad in radii:
        r[f"expr_nbr_within_{rad}um"] = float((dist[Ed] <= rad).mean())
        r[f"all_pairs_within_{rad}um"] = float((dist[iu] <= rad).mean())
        r[f"same_type_within_{rad}um"] = float((dist[same] <= rad).mean())
    C_cell = np.asarray(d["C_cell"], float)[np.ix_(inv, inv)]     # piece order -> location order
    C_loc = np.asarray(d["C_loc"], float)
    r["spearman_C"] = float(spearmanr(C_cell[iu], C_loc[iu])[0])
    near = dist[iu] <= 100
    r["spearman_C_within_100um"] = float(spearmanr(C_cell[iu][near], C_loc[iu][near])[0])

    # ---- per cell
    Sd = S.toarray().astype(bool)
    deg_e = Ed.sum(1)
    prec_i = (Ed & Sd).sum(1) / np.maximum(deg_e, 1)
    within50_i = (Ed & (dist <= 50)).sum(1) / np.maximum(deg_e, 1)
    n_same = same.sum(1)
    st_i = (Sd & same).sum(1) / np.maximum(n_same, 1)
    st50_i = ((dist <= 50) & same).sum(1) / np.maximum(n_same, 1)
    mixing = np.zeros(n)
    tum = np.array([is_tumour(t) for t in types])
    boundary = np.zeros(n, bool)
    for i in range(n):
        nb = np.where(Sd[i])[0]
        if len(nb):
            _, c = np.unique(types[nb], return_counts=True)
            p = c / c.sum()
            mixing[i] = float(-(p * np.log(p)).sum())
            boundary[i] = bool((tum[nb] != tum[i]).any())
    cells = pd.DataFrame({"type": types, "tumour": tum, "boundary": boundary, "mixing": mixing,
                          "precision": prec_i, "same_type_baseline": st_i,
                          "expr_within_50um": within50_i, "same_type_within_50um": st50_i})
    return r, cells
