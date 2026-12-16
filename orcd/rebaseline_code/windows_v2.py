"""
windows_v2.py - build every tuning/test window directly from the v2 dataset (no laptop region files).

Per window (cells with dataset['window'] == name, LOCATION order):
    xy_um        Xenium cell centroids (um)          -> C_loc: 6-NN graph, hop counts, /max, centred
    X_pca        train-fit PCs                        -> C_cell: 10-NN graph in PC space, hop counts, /max, centred
    cell_type, nucleus_area, cell_area, rows (into dataset.npz), cell_id
and for each dissection seed s:
    perm_s{s}        piece i = the cell at location perm_s{s}[i]
    piece_size_s{s}  simulated sorter size = nucleus area x lognormal(0, 0.2)   (used only by the size-term run)
The graphs follow costs.py exactly (connectivity weights, undirected Dijkstra, disconnected pairs = max).
Locations are in um rather than H&E pixels: the kNN graph is the same under this similarity transform.

Usage: python windows_v2.py --root ~/celljigsaw/rebaseline --seeds 0,1,2
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr
from sklearn.neighbors import kneighbors_graph


def hop_cost(X, k):
    A = kneighbors_graph(X, n_neighbors=k, mode="connectivity", include_self=False)
    D = dijkstra(A, directed=False, unweighted=True)
    if np.isinf(D).any():
        D[np.isinf(D)] = D[np.isfinite(D)].max()
    D = D / D.max()
    return (D - D.mean()).astype(np.float32)


def main(a):
    root = Path(a.root).expanduser()
    (root / "windows").mkdir(exist_ok=True)
    z = np.load(root / "dataset.npz", allow_pickle=True)
    win = z["window"].astype(str)
    wins = pd.read_csv(root / "windows.csv")
    seeds = [int(s) for s in a.seeds.split(",")]
    rows_out = []
    for _, wrow in wins.iterrows():
        rows = np.where(win == wrow["name"])[0]
        n = len(rows)
        xy = np.c_[z["x_um"][rows], z["y_um"][rows]].astype(float)
        X = z["X_pca"][rows].astype(float)
        C_loc, C_cell = hop_cost(xy, a.k_loc), hop_cost(X, a.k_cell)
        iu = np.triu_indices(n, 1)
        rho = float(spearmanr(C_cell[iu], C_loc[iu])[0])
        nuc = z["nucleus_area"][rows].astype(float)
        extra = {}
        for s in seeds:
            rng = np.random.default_rng(s)
            perm = rng.permutation(n)
            extra[f"perm_s{s}"] = perm
            extra[f"piece_size_s{s}"] = nuc[perm] * rng.lognormal(0.0, a.size_noise, n)
        np.savez(root / "windows" / f"{wrow['name']}.npz", rows=rows, cell_id=z["cell_id"][rows].astype(str),
                 xy_um=xy, cell_type=z["cell_type"][rows].astype(str), nucleus_area=nuc,
                 cell_area=z["cell_area"][rows].astype(float), C_loc=C_loc, C_cell=C_cell,
                 seeds=np.array(seeds), k_cell=a.k_cell, k_loc=a.k_loc, size_noise=a.size_noise, **extra)
        rows_out.append({"name": wrow["name"], "split": wrow["split"], "n": n, "target_cells": wrow["target_cells"],
                         "expr_space_spearman": rho})
        print(f"{wrow['name']:12s} {wrow['split']:7s} {n:5d} cells  Spearman(C_cell, C_loc) {rho:.3f}")
    pd.DataFrame(rows_out).to_csv(root / "windows_summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="~/celljigsaw/rebaseline")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--k-cell", type=int, default=10)
    p.add_argument("--k-loc", type=int, default=6)
    p.add_argument("--size-noise", type=float, default=0.2)
    main(p.parse_args())
