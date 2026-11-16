"""
make_c_cell.py - build LEARNED piece graphs (C_cell) from the neighbour models of fit_neighbors.py.

Today's C_cell (costs.py): link each piece to its 10 most expression-similar pieces, hop counts, normalize.
Here: link each piece to the 10 pieces a neighbour model rates most likely to have been its physical
neighbours, then EXACTLY the same steps as costs.py (connectivity kNN graph, undirected Dijkstra hop counts,
disconnected pairs clipped to the largest finite distance, D / max, minus the mean).

Also written, for comparison:
    similarity  rebuilt from the pieces' PCs with the same code - must equal the dissection's C_cell
                (checked: this is how we know the learned graphs are on exactly the same scale)
    oracle      the TRUE spatial graph between pieces (C_loc reordered by the answer key) = upper bound

Pieces never see positions: the learned graphs use only the pieces' expression. The oracle and the
diagnostics use the answer key and are evaluation only.

Needs (laptop):
    --models-dir with the fit_neighbors.py outputs copied from ORCD, e.g.
        C:/data/xenium/neighbor_models/pca/model_mlp.npz, model_bilinear.npz, model_contact.npz
        C:/data/xenium/neighbor_models/genes/model_mlp.npz, model_bilinear.npz
    the region's dissection_<costs>_seed<s>.npz and cells_processed.h5ad (genes models only)

Usage (from XeniumPOC, main .venv):
    python make_c_cell.py --name s1_r0 --seed 0
    python make_c_cell.py --name s1_r0 --seed 0 --models pca/mlp,genes/mlp,genes/bilinear --k 10
Writes regions/<name>/C_cell_<label>_k<k>_<costs>_seed<s>.npz  (C_cell in piece order + diagnostics)
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.stats import spearmanr

DATA = Path("C:/data/xenium")
REGIONS = DATA / "regions"
MODELS = DATA / "neighbor_models"
DEFAULT_COSTS = "kc10c_kl6c_cell"


# ---------------------------------------------------------------- neighbour-model scoring (numpy; same as fit_neighbors.py)
def mlp_features(za, zb):
    return np.hstack([za * zb, np.abs(za - zb), za + zb])


def mlp_forward(F, coefs, intercepts):
    h = F
    for k, (W, b) in enumerate(zip(coefs, intercepts)):
        h = h @ W + b
        if k < len(coefs) - 1:
            h = np.maximum(h, 0)
    return h.ravel()


def score_matrix(model, Z, types=None, max_pairs=4000):
    """max_pairs: pairs scored at once by the MLP (small = low memory; 4000 pairs x 939 features ~ 15 MB)."""
    kind = str(model["kind"])
    n = len(Z)
    chunk = max(1, max_pairs // n)
    if kind == "bilinear":
        return Z @ model["W"] @ Z.T + float(model["b"])
    if kind == "bilinear_diag":
        w1, w2 = model["w1"], model["w2"]
        q = (Z ** 2) @ w2
        return (Z * w1) @ Z.T + q[:, None] + q[None, :] - 2 * (Z * w2) @ Z.T + float(model["b"])
    if kind == "mlp":
        nl = int(model["n_layers"])
        coefs = [np.asarray(model[f"W{k}"], np.float32) for k in range(nl)]
        ints = [np.asarray(model[f"b{k}"], np.float32) for k in range(nl)]
        Z = np.asarray(Z, np.float32)
        S = np.empty((n, n), np.float32)
        for s in range(0, n, chunk):
            a = np.repeat(Z[s:s + chunk], n, axis=0)
            b = np.tile(Z, (min(chunk, n - s), 1))
            S[s:s + chunk] = mlp_forward(mlp_features(a, b), coefs, ints).reshape(-1, n)
        return (S + S.T) / 2
    if kind == "contact":
        idx = {str(t): k for k, t in enumerate(model["types"])}
        ti = np.array([idx.get(str(t), -1) for t in types])
        L = np.pad(model["L"], ((0, 1), (0, 1)))                 # unknown type -> 0
        return L[ti][:, ti]
    raise ValueError(kind)


# ---------------------------------------------------------------- graph -> C_cell (identical to costs.py)
def hops_from_neighbours(nbrs, n):
    """Directed kNN adjacency (row i -> its k partners), then costs.py's undirected unweighted Dijkstra."""
    rows = np.repeat(np.arange(n), nbrs.shape[1])
    A = csr_matrix((np.ones(len(rows)), (rows, nbrs.ravel())), shape=(n, n))
    n_comp, _ = connected_components(A, directed=False)
    D = dijkstra(A, directed=False, unweighted=True)
    frac_inf = float(np.isinf(D).mean())
    if np.isinf(D).any():
        D[np.isinf(D)] = D[np.isfinite(D)].max()
    return D, {"components": int(n_comp), "frac_disconnected": frac_inf}


def normalize(D, center=True):
    D = D / D.max()
    if center:
        D = D - D.mean()
    return D.astype(np.float32)


def topk_by_score(S, k):
    S = S.astype(float).copy()
    np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, axis=1, kind="stable")[:, :k]


def similarity_neighbours(X, k):
    """Same neighbours as sklearn.kneighbors_graph(X, k, metric='euclidean', include_self=False)."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    _, ind = nn.kneighbors(X)
    out = np.empty((len(X), k), dtype=int)
    for i, r in enumerate(ind):
        r = r[r != i][:k]
        out[i] = r
    return out


# ---------------------------------------------------------------- piece inputs
def piece_genes(rdir, d, feature_names, preprocess_model):
    """Pieces' z-scored panel genes (the inputs the genes models were trained on), in piece order.
    Finds the matrix in cells_processed.h5ad whose whole-slide PCA projection reproduces its X_pca."""
    import scanpy as sc
    import scipy.sparse as sp
    ad = sc.read_h5ad(rdir / "cells_processed.h5ad")
    ids = np.asarray(ad.obs_names.astype(str))
    if not np.array_equal(ids, np.asarray(d["truth_cell_ids"]).astype(str)):
        raise SystemExit(f"{rdir.name}: cells_processed.h5ad order differs from the dissection")
    pm = np.load(preprocess_model, allow_pickle=True)
    pm_genes = [str(g) for g in pm["genes"]]
    if list(feature_names) != pm_genes:
        raise SystemExit("model genes differ from preprocess_model.npz genes - tell Claude")
    gidx = {g: i for i, g in enumerate(ad.var_names.astype(str))}
    miss = [g for g in pm_genes if g not in gidx]
    if miss:
        raise SystemExit(f"{rdir.name}: {len(miss)} model genes not in cells_processed.h5ad, e.g. {miss[:3]}")
    cols = [gidx[g] for g in pm_genes]
    pcs = np.asarray(ad.obsm["X_pca"], float)[:, :pm["components"].shape[0]]
    cands = [("X", ad.X)] + [(f"layers['{k}']", ad.layers[k]) for k in ad.layers.keys()]
    for name, M in cands:
        M = M.toarray() if sp.issparse(M) else np.asarray(M)
        G = M[:, cols].astype(float)
        err = np.abs((G - pm["pca_mean"]) @ pm["components"].T - pcs).max()
        if err < 0.05:
            break
    else:
        raise SystemExit(f"{rdir.name}: no matrix in cells_processed.h5ad projects onto its X_pca "
                         f"(tried {[c[0] for c in cands]}) - tell Claude")
    perm = np.asarray(d["true_loc"]).astype(int)
    print(f"  genes from cells_processed.h5ad {name} ({len(cols)} genes; PCA check max diff {err:.1e})")
    return G[perm]


# ---------------------------------------------------------------- diagnostics (evaluation only)
def diagnostics(C, nbrs, true_xy, k):
    n = len(true_xy)
    D_true = np.linalg.norm(true_xy[:, None] - true_xy[None], axis=-1)
    true_nb = np.argsort(D_true + np.diag(np.full(n, np.inf)), axis=1)[:, :k]
    prec = float(np.mean([len(set(true_nb[i]) & set(nbrs[i])) / k for i in range(n)])) if nbrs is not None else np.nan
    iu = np.triu_indices(n, 1)
    rho = float(spearmanr(C[iu], D_true[iu])[0])
    return {"precision@k": prec, "spearman_vs_true_distance": rho, "chance": k / (n - 1)}


# ---------------------------------------------------------------- main
def main(a):
    rdir = Path(a.regions_dir) / a.name
    dis_file = f"dissection_{a.costs}_seed{a.seed}.npz"
    d = np.load(rdir / dis_file, allow_pickle=True)
    perm = np.asarray(d["true_loc"]).astype(int)
    n = len(perm)
    true_xy = np.asarray(d["loc_xy"], float)[perm] * float(d["he_um_per_px"])     # evaluation only
    X = np.asarray(d["X_pca"], float)
    types = np.asarray(d["piece_type"]).astype(str)
    print(f"{a.name} seed {a.seed}: {n} pieces")

    out = {}
    # similarity (rebuilt) - must match the dissection's C_cell
    nb_sim = similarity_neighbours(X[:, :30], a.k)
    D, info = hops_from_neighbours(nb_sim, n)
    C_sim = normalize(D)
    diff = float(np.abs(C_sim - d["C_cell"]).max())
    print(f"  rebuilt similarity C_cell vs dissection C_cell: max difference {diff:.2e}"
          + ("  (OK - same scale)" if diff < 1e-4 else "  <-- MISMATCH (k or settings differ from costs.py?)"))
    out["similarity"] = (C_sim, nb_sim, info)

    # oracle: true spatial graph between pieces
    C_loc = np.asarray(d["C_loc"], float)
    out["oracle"] = (C_loc[np.ix_(perm, perm)].astype(np.float32), None, {})

    # learned
    genes_cache = None
    for spec in [s.strip() for s in a.models.split(",") if s.strip()]:
        path = Path(a.models_dir) / f"{spec.split('/')[0]}" / f"model_{spec.split('/')[1]}.npz"
        m = dict(np.load(path, allow_pickle=True))
        feats = str(m.get("features", "pca"))
        if feats == "genes":
            if genes_cache is None:
                genes_cache = piece_genes(rdir, d, [str(g) for g in m["feature_names"]], a.preprocess_model)
            F = genes_cache
        else:
            F = X[:, :len(m["pc_mean"])]
        Z = (F - m["pc_mean"]) / m["pc_std"]
        S = score_matrix(m, Z, types)
        nb = topk_by_score(S, a.k)
        D, info = hops_from_neighbours(nb, n)
        out[spec.replace("/", "_")] = (normalize(D), nb, info)

    # diagnostics + save
    print(f"  (evaluation only) top-{a.k} partner precision / Spearman with true distance:")
    diag = {}
    for label, (C, nb, info) in out.items():
        diag[label] = {**diagnostics(C, nb, true_xy, a.k), **info}
        print(f"    {label:18s} precision {diag[label]['precision@k']:6.1%}   "
              f"Spearman {diag[label]['spearman_vs_true_distance']:.3f}")
        if label == "similarity":
            continue                                             # already in the dissection file
        np.savez(rdir / f"C_cell_{label}_k{a.k}_{a.costs}_seed{a.seed}.npz", C_cell=C,
                 settings=json.dumps({"label": label, "k": a.k, "dissection_file": dis_file, **diag[label]}))
    print(f"  saved {len(out) - 1} C_cell files in {rdir}")
    return diag


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Learned piece graphs (C_cell) from neighbour models.")
    p.add_argument("--name", default="s1_r0")
    p.add_argument("--costs", default=DEFAULT_COSTS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", type=int, default=10, help="partners per piece (costs.py k_cell)")
    p.add_argument("--models", default="pca/bilinear,pca/mlp,genes/bilinear,genes/mlp",
                   help="comma list of <folder>/<model> under --models-dir")
    p.add_argument("--models-dir", default=str(MODELS))
    p.add_argument("--regions-dir", default=str(REGIONS))
    p.add_argument("--preprocess-model", default=str(DATA / "preprocess_model.npz"),
                   help="whole-slide PCA (only for checking the genes models' inputs)")
    main(p.parse_args())
