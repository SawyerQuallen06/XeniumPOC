"""
stage1_eval.py - Stage-1 placement (cost M + OT / FGW) on the v2 windows: tune on tuning windows, test once.

One config per call (--config):
    s1_pcs           M_shared from heads cls+c4 -> 30 PCs                      (original Stage 1, size-free)
    s1_pcs_size      (1-w) M_size + w M_shared(pcs)                             (the size-crutch version)
    s1_cls_genes     M_shared from heads cls -> genes                           (no centre pooling)
    s1_genes         M_shared from heads cls+c4 -> genes                        (A1)  + test-time shuffles (A4)
    s1_genes_shuffle M_shared from heads retrained with expression shuffled within type (identity null)
    a0_ridge_genes   ridge H&E -> genes, likelihood cost (predict-then-match, A0)
    type_oracle      reference row: perfect cell type, uniform within type (no solve)

Tuning: alpha in {0, 0.1, 0.25, 0.5} (and w in {0.25, 0.5, 0.75} for s1_pcs_size), tuning windows x seeds,
best by mean acc@10. Test: every test window x seed with OT (alpha 0) AND FGW at the best alpha > 0.
Rows -> <root>/results/stage1_<config>.csv (results_master schema).

Usage: python stage1_eval.py --root ~/celljigsaw/rebaseline --config s1_genes
"""

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from rb_common import (combine, load_window, rescale, score, shared_cost, shuffle_groups, size_cost, solve,
                       type_oracle_row, window_names, within_group_perm)

HEADS = {"s1_pcs": "pcs_c4", "s1_pcs_size": "pcs_c4", "s1_cls_genes": "genes_cls", "s1_genes": "genes_c4",
         "s1_genes_shuffle": "genes_c4_shuffle"}
ALPHAS = [0.0, 0.1, 0.25, 0.5]
WS = [0.25, 0.5, 0.75]


def cost_builder(root, config):
    if config in HEADS:
        e = np.load(root / "stage1" / HEADS[config] / "embeddings.npz", allow_pickle=True)
        zi, ze = e["z_img"].astype(np.float32), e["z_exp"].astype(np.float32)
        if config == "s1_pcs_size":
            return lambda w, wt: combine([(size_cost(w), 1 - wt), (shared_cost(w, ze, zi), wt)])
        return lambda w, wt=None: shared_cost(w, ze, zi)
    if config == "a0_ridge_genes":
        r = np.load(root / "stage1" / "ridge_genes" / "predictions.npz")
        g = np.load(root / "genes.npz")
        yhat, W, Y = r["yhat"].astype(np.float32), r["whitener"].astype(np.float32), g["Z"].astype(np.float32)

        def build(w, wt=None):
            A, B = Y[w["rows"][w["true_loc"]]] @ W, yhat[w["rows"]] @ W
            return rescale((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T)
        return build
    raise SystemExit(f"unknown config {config}")


def main(a):
    t0 = time.time()
    root = Path(a.root).expanduser()
    (root / "results").mkdir(exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    base = {"run_id": f"S1-{a.config}", "stage": "stage1", "config": a.config, "train_seed": 0}
    rows = []
    if a.config == "type_oracle":
        for name in window_names(root, "test"):
            for s in seeds:
                w = load_window(root, name, s)
                rows.append({**base, "run_id": "REF-type_oracle", "variant": "ot", "solver": "none", "alpha": np.nan,
                             "w": np.nan, "split": "test", "window": name, "seed": s, **type_oracle_row(w)})
        pd.DataFrame(rows).to_csv(root / "results" / "stage1_type_oracle.csv", index=False)
        print("saved type oracle rows"); return

    build = cost_builder(root, a.config)
    grid = [(al, wt) for al in ALPHAS for wt in (WS if a.config == "s1_pcs_size" else [None])]

    # ---- tuning
    tune = []
    for name in window_names(root, "tuning"):
        for s in seeds:
            w = load_window(root, name, s)
            for al, wt in grid:
                T = solve(w, build(w, wt), al)
                tune.append({"window": name, "seed": s, "alpha": al, "w": wt, **score(T, w)})
        print(f"tuning {name} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    tune = pd.DataFrame(tune)
    tune.to_csv(root / "results" / f"tuning_{a.config}.csv", index=False)
    g = tune.groupby(["alpha", "w"], dropna=False)["acc@10"].mean().reset_index()
    best_ot = g[g.alpha == 0].sort_values("acc@10").iloc[-1]
    best_fgw = g[g.alpha > 0].sort_values("acc@10").iloc[-1]
    chosen = {"ot": (0.0, best_ot["w"]), "fgw": (float(best_fgw["alpha"]), best_fgw["w"])}
    print("tuning (mean acc@10):\n" + g.round(4).to_string(index=False))
    print(f"locked: OT w={best_ot['w']}, FGW alpha={best_fgw['alpha']} w={best_fgw['w']}")
    (root / "results" / f"chosen_{a.config}.json").write_text(json.dumps(
        {k: {"alpha": v[0], "w": None if pd.isna(v[1]) else float(v[1])} for k, v in chosen.items()}, indent=1))

    # ---- test (once)
    for name in window_names(root, "test"):
        for s in seeds:
            w = load_window(root, name, s)
            for solver, (al, wt) in chosen.items():
                wt = None if pd.isna(wt) else float(wt)
                M = build(w, wt)
                variants = {"ot": (M, w)}
                if a.config == "s1_genes" and not a.no_shuffles:
                    for kind in ("type", "type_size"):
                        pi = within_group_perm(shuffle_groups(w, kind),
                                               np.random.default_rng(zlib.crc32(f"{name}|{s}|{kind}".encode())))
                        ws = dict(w); ws["C_cell"] = w["C_cell"][np.ix_(pi, pi)]   # piece i carries piece pi[i]'s data
                        variants[f"shuffle_{kind}"] = (M[pi], ws)
                for v, (Mv, wv) in variants.items():
                    T = solve(wv, Mv, al)
                    rows.append({**base, "variant": v, "solver": "OT" if al == 0 else "FGW", "alpha": al, "w": wt,
                                 "split": "test", "window": name, "seed": s, **score(T, w)})
        pd.DataFrame(rows).to_csv(root / "results" / f"stage1_{a.config}.csv", index=False)
        print(f"test {name} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    res = pd.DataFrame(rows)
    print(res.groupby(["solver", "variant", "n"])[["acc@1", "acc@10", "acc_50um"]].mean().round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="~/celljigsaw/rebaseline")
    p.add_argument("--config", required=True)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--no-shuffles", action="store_true")
    main(p.parse_args())
