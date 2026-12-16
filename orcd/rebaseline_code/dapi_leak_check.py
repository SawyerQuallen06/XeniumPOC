"""
dapi_leak_check.py - how well do the H&E image features predict each DAPI feature on held-out cells?

If the board's H&E features (Phikon CLS + 4-um centre tokens) predict a DAPI feature almost perfectly, that DAPI
feature is effectively a second copy of what the H&E already shows - plausible here because both images are the
SAME 5-um slice - and a real sorter (whole, rounded nucleus) would not reproduce it. Moderate R^2 = a real but
partial biological link.

Ridge on PCA-256 of the standardised image features, fit on TRAIN cells, scored on VAL cells:
    R2 overall        includes differences between cell types
    R2 within type    after removing each cell type's mean (the part that could carry individual identity)

Usage: python dapi_leak_check.py --dataset DS --feature-file TOK --dapi dapi_features.npz [dapi_features_blur2.npz ...]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV

from cell_features import load_image_features


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main(a):
    z = np.load(Path(a.dataset).expanduser(), allow_pickle=True)
    ids = z["cell_id"].astype(str)
    split = z["split"].astype(str)
    typ = z["cell_type"].astype(str)
    X = load_image_features(z, "cls+c4", a.feature_file)
    tr, va = np.where(split == "train")[0], np.where(split == "val")[0]
    rng = np.random.default_rng(0)
    tr = rng.choice(tr, min(len(tr), a.max_train), replace=False)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    pca = PCA(min(256, X.shape[1]), random_state=0).fit((X[tr] - mu) / sd)
    Ztr, Zva = pca.transform((X[tr] - mu) / sd), pca.transform((X[va] - mu) / sd)
    rows = []
    for f in a.dapi:
        d = np.load(Path(f).expanduser(), allow_pickle=True)
        pos = {c: i for i, c in enumerate(d["cell_id"].astype(str))}
        idx = np.array([pos.get(c, -1) for c in ids])
        if (idx < 0).any():
            raise SystemExit(f"{(idx < 0).sum()} dataset cells missing from {f}")
        names = [str(n) for n in d["names"]]
        F = d["F"][idx]                                 # aligned to the dataset's cell order by cell_id
        ok = (d["measured"] if "measured" in d.files else np.ones(len(d["F"]), bool))[idx]
        mt, mv = ok[tr], ok[va]                        # only cells whose nucleus was actually measured
        for k, nm in enumerate(names):
            y_tr, y_va = F[tr, k][mt], F[va, k][mv]
            m = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(Ztr[mt], y_tr)
            p = m.predict(Zva[mv])
            # within type: remove each type's TRAIN mean from truth and prediction
            ttr, tva = typ[tr][mt], typ[va][mv]
            tm = pd.Series(y_tr).groupby(ttr).mean()
            off = pd.Series(tva).map(tm).fillna(y_tr.mean()).to_numpy()
            pm = pd.Series(m.predict(Ztr[mt])).groupby(ttr).mean()
            offp = pd.Series(tva).map(pm).fillna(p.mean()).to_numpy()
            rows.append({"file": Path(f).name, "feature": nm, "R2 overall": r2(y_va, p),
                         "R2 within type": r2(y_va - off, p - offp)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.pivot(index="feature", columns="file", values=["R2 overall", "R2 within type"]).round(3).to_string())
    out.to_csv(Path(a.dataset).expanduser().parent / "dapi_leak_check.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--feature-file", required=True)
    p.add_argument("--dapi", nargs="+", required=True)
    p.add_argument("--max-train", type=int, default=40000)
    main(p.parse_args())
