"""
stage1_ridge.py - predict-then-match baseline (A0): H&E image features -> 313 genes by ridge, then match.

    image features (cls+c4) -> standardise (train) -> PCA 256 (train) -> ridge to the train-fit z-scored genes
    penalty chosen on validation cells; residual covariance Sigma from validation residuals (shrunk 1% to diag)
Saves, for every cell, the predicted genes (float16) and the whitener W (Sigma^-1 = W W^T):
    <root>/stage1/ridge_genes/predictions.npz
The evaluation cost is the likelihood distance (y_piece - yhat_loc)^T Sigma^-1 (y_piece - yhat_loc), as in v1.

Usage (ORCD CPU, ~48 GB): python stage1_ridge.py --root ~/celljigsaw/rebaseline --feature-file TOK
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from cell_features import load_image_features


def main(a):
    root = Path(a.root).expanduser()
    out = root / "stage1" / "ridge_genes"
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(root / "dataset.npz", allow_pickle=True)
    g = np.load(root / "genes.npz", allow_pickle=True)
    split = z["split"].astype(str)
    tr, va = np.where(split == "train")[0], np.where(split == "val")[0]
    E = load_image_features(z, a.features, a.feature_file)
    Y = g["Z"].astype(np.float32)
    mu, sd = E[tr].mean(0), E[tr].std(0) + 1e-6
    pca = PCA(a.n_img_pcs, random_state=0).fit((E[tr] - mu) / sd)
    P = np.vstack([pca.transform((E[s:s + 50000] - mu) / sd) for s in range(0, len(E), 50000)]).astype(np.float32)
    best = None
    for alpha in [float(x) for x in a.alphas.split(",")]:
        m = Ridge(alpha=alpha).fit(P[tr], Y[tr])
        r2 = 1 - ((Y[va] - m.predict(P[va])) ** 2).sum() / ((Y[va] - Y[va].mean(0)) ** 2).sum()
        print(f"alpha {alpha:g}: validation R^2 {r2:.4f}")
        if best is None or r2 > best[1]:
            best = (alpha, r2, m)
    alpha, r2, m = best
    yhat = m.predict(P).astype(np.float32)
    R = Y[va] - yhat[va]
    S = np.cov(R.T)
    S = (1 - a.shrink) * S + a.shrink * np.diag(np.diag(S))
    W = np.linalg.cholesky(np.linalg.inv(S)).astype(np.float32)
    np.savez(out / "predictions.npz", cell_id=z["cell_id"].astype(str), yhat=yhat.astype(np.float16), whitener=W)
    (out / "metrics.json").write_text(json.dumps({"alpha": alpha, "val_r2": float(r2), "features": a.features}, indent=1))
    print(f"saved {out}: alpha {alpha:g}, validation R^2 {r2:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="~/celljigsaw/rebaseline")
    p.add_argument("--features", default="cls+c4")
    p.add_argument("--feature-file", required=True)
    p.add_argument("--n-img-pcs", type=int, default=256)
    p.add_argument("--alphas", default="1,10,100,1000,10000")
    p.add_argument("--shrink", type=float, default=0.01)
    main(p.parse_args())
