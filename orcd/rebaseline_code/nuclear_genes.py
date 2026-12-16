"""
nuclear_genes.py - nucleus-only gene expression (A2), to separate real signal from 2D transcript spillover.

From outs/transcripts.parquet (Xenium), counting only transcripts with qv >= 20 (as the cell matrix does):
    nuclear    transcripts assigned to the cell AND inside its nucleus (overlaps_nucleus == 1)
    depth      the cell's whole-cell transcripts DOWNSAMPLED (without replacement) to that cell's nuclear total
               -> same depth as 'nuclear' but whole-cell composition: separates "fewer counts" from "no spillover"
Each is normalised exactly like the v2 genes (per-cell total -> train-median target, log1p, train-fit z-score),
fit on TRAIN cells of the v2 dataset only. Also reports how well section nucleus area is predicted from the
genes (R^2 on validation cells), for whole-cell and nuclear expression.

Writes genes_nuclear.npz and genes_depth.npz (cell_id, genes, Z float16) next to the v2 dataset.npz.
Usage (ORCD CPU, ~64 GB):
    python nuclear_genes.py --transcripts ~/xenium_dapi/outs/transcripts.parquet --dataset ~/celljigsaw/rebaseline/dataset.npz
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import RidgeCV


def as_str(s):
    if s.dtype == object and len(s) and isinstance(s.iloc[0], bytes):
        return s.str.decode("utf-8")
    return s.astype(str)


def counts_matrix(df, cell_index, gene_index):
    r = df["cell_id"].map(cell_index).to_numpy()
    c = df["feature_name"].map(gene_index).to_numpy()
    ok = ~(pd.isna(r) | pd.isna(c))
    return sp.csr_matrix((np.ones(ok.sum(), np.float32), (r[ok].astype(int), c[ok].astype(int))),
                         shape=(len(cell_index), len(gene_index)))


def normalise(X, train_rows, clip=10.0):
    tot = np.asarray(X.sum(1)).ravel()
    target = float(np.median(tot[train_rows][tot[train_rows] > 0])) if (tot[train_rows] > 0).any() else 1.0
    L = np.log1p((sp.diags(target / np.maximum(tot, 1)) @ X).toarray()).astype(np.float32)
    mu, sd = L[train_rows].mean(0), L[train_rows].std(0) + 1e-6
    return np.clip((L - mu) / sd, -clip, clip).astype(np.float16), target


def area_r2(Z, area, split):
    tr, va = split == "train", split == "val"
    y = np.log(np.maximum(area, 1))
    m = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(Z[tr].astype(np.float32), y[tr])
    p = m.predict(Z[va].astype(np.float32))
    return float(1 - ((y[va] - p) ** 2).sum() / ((y[va] - y[va].mean()) ** 2).sum())


def main(a):
    ds = Path(a.dataset).expanduser()
    z = np.load(ds, allow_pickle=True)
    g = np.load(ds.parent / "genes.npz", allow_pickle=True)
    cid = z["cell_id"].astype(str)
    genes = [str(x) for x in g["genes"]]
    split = z["split"].astype(str)
    train_rows = np.where(split == "train")[0]
    cell_index = pd.Series(np.arange(len(cid)), index=cid)
    gene_index = pd.Series(np.arange(len(genes)), index=genes)

    t = pd.read_parquet(Path(a.transcripts).expanduser(),
                        columns=["cell_id", "feature_name", "overlaps_nucleus", "qv"])
    t = t[t["qv"] >= a.min_qv]
    t["cell_id"] = as_str(t["cell_id"])
    t["feature_name"] = as_str(t["feature_name"])
    t = t[t["cell_id"].isin(cell_index.index) & t["feature_name"].isin(gene_index.index)]
    print(f"{len(t):,} panel transcripts (qv >= {a.min_qv}) in dataset cells; "
          f"{t['overlaps_nucleus'].astype(bool).mean():.1%} inside a nucleus")

    W = counts_matrix(t, cell_index, gene_index)                                  # whole cell
    N = counts_matrix(t[t["overlaps_nucleus"].astype(bool)], cell_index, gene_index)   # nucleus only
    wt, nt = np.asarray(W.sum(1)).ravel(), np.asarray(N.sum(1)).ravel()
    print(f"median transcripts per cell: whole-cell {np.median(wt):.0f}, nuclear {np.median(nt):.0f} "
          f"({np.median(nt / np.maximum(wt, 1)):.0%}); cells with 0 nuclear transcripts: {(nt == 0).mean():.1%}")

    # depth-matched: per cell, draw nuclear-total transcripts from its whole-cell pool without replacement
    rng = np.random.default_rng(a.seed)
    Wc = W.tocsr().astype(np.int64)
    rows, cols, vals = [], [], []
    for i in range(Wc.shape[0]):
        s, e = Wc.indptr[i], Wc.indptr[i + 1]
        if e == s or nt[i] == 0:
            continue
        cnt = Wc.data[s:e]
        k = int(min(nt[i], cnt.sum()))
        draw = rng.multivariate_hypergeometric(cnt, k)
        nz = draw > 0
        rows.append(np.full(nz.sum(), i)); cols.append(Wc.indices[s:e][nz]); vals.append(draw[nz])
    D = sp.csr_matrix((np.concatenate(vals).astype(np.float32), (np.concatenate(rows), np.concatenate(cols))),
                      shape=W.shape)

    out = {}
    for name, X in [("nuclear", N), ("depth", D)]:
        Z, target = normalise(X.astype(np.float32), train_rows)
        np.savez(ds.parent / f"genes_{name}.npz", cell_id=cid, genes=np.array(genes), Z=Z, target_sum=target)
        out[name] = Z
        print(f"saved genes_{name}.npz (train-median target {target:.1f})")

    area = z["nucleus_area"].astype(float)
    print("\nR^2 of section nucleus log-area from the 313-gene vector (validation cells):")
    for name, Z in [("whole-cell (v2 genes)", g["Z"]), ("nuclear", out["nuclear"]), ("depth-matched", out["depth"])]:
        print(f"  {name:22s} {area_r2(Z, area, split):.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--transcripts", default="~/xenium_dapi/outs/transcripts.parquet")
    p.add_argument("--dataset", default="~/celljigsaw/rebaseline/dataset.npz")
    p.add_argument("--min-qv", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
