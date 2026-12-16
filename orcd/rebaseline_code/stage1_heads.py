"""
stage1_heads.py - Stage-1 contrastive heads for the v2 re-baseline (H&E image features <-> expression).

Same recipe as train_heads.py (soft BLEEP_input targets, random batches, 512-hidden MLP heads -> 128-d,
learnable temperature, AdamW, early stopping on validation top-10), with:
    --features cls | cls+c4          image side (CLS token, + 4-um centre tokens from the _tok file)
    --target-expr pcs | genes        expression side: train-fit 30 PCs or the 313 train-fit z-scored genes
    --shuffle-within cell_type       identity null: each TRAIN cell's expression swapped with a random
                                     same-type train cell (validation/evaluation always use real pairs)
Saves z_img and z_exp for EVERY cell (float16) so the evaluation can build M_shared for any window:
    <root>/stage1/<tag>/embeddings.npz, metrics.json, history.csv

Usage (ORCD GPU):
    python stage1_heads.py --root ~/celljigsaw/rebaseline --features cls+c4 --feature-file TOK --target-expr genes --tag genes_c4
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from cell_features import load_image_features


def grow_windows(xy, n_windows, target, seed):
    rng = np.random.default_rng(seed)
    out, boxes = [], []
    for _ in range(5000):
        if len(out) == n_windows:
            break
        c = xy[rng.integers(len(xy))]
        d = np.max(np.abs(xy - c), axis=1)
        half = np.partition(d, target - 1)[target - 1] + 1e-6
        if any(abs(c[0] - b[0]) < half + b[2] and abs(c[1] - b[1]) < half + b[2] for b in boxes):
            continue
        boxes.append((c[0], c[1], half))
        out.append(np.where(d <= half)[0])
    return out


class Head(nn.Module):
    def __init__(self, d_in, d_hidden, d_out, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_hidden, d_out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def soft_ce(logits, target):
    return -(target * F.log_softmax(logits, dim=1)).sum(1).mean()


def loss_fn(zi, ze, logit_scale, xi, xe, tau_t):
    logits = logit_scale.exp() * zi @ ze.T
    with torch.no_grad():
        si = F.normalize(xi, dim=-1) @ F.normalize(xi, dim=-1).T
        se = F.normalize(xe, dim=-1) @ F.normalize(xe, dim=-1).T
        T = F.softmax((si + se) / 2 / tau_t, dim=1)
    return (soft_ce(logits, T) + soft_ce(logits.T, T.T)) / 2


@torch.no_grad()
def embed(head, X, bs=8192):
    head.eval()
    return torch.cat([head(X[i:i + bs]) for i in range(0, len(X), bs)]).cpu().numpy()


def retrieval(zi, ze, windows):
    a1, a10 = [], []
    for idx in windows:
        C = 1 - ze[idx] @ zi[idx].T
        t = np.diag(C)[:, None]
        r = (C < t).sum(1) + ((C == t).sum(1) - 1) / 2
        a1.append(np.mean(r < 1)); a10.append(np.mean(r < 10))
    return float(np.mean(a1)), float(np.mean(a10))


def main(a):
    t0 = time.time()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(a.root).expanduser()
    out = root / "stage1" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(root / "dataset.npz", allow_pickle=True)
    split = z["split"].astype(str)
    xy = np.c_[z["x_um"], z["y_um"]]
    E = load_image_features(z, a.features, a.feature_file) if a.feature_file else z["emb"].astype(np.float32)
    if a.target_expr == "genes":
        g = np.load(root / "genes.npz", allow_pickle=True)
        assert np.array_equal(g["cell_id"].astype(str), z["cell_id"].astype(str))
        Y = g["Z"].astype(np.float32)
    else:
        Y = z["X_pca"].astype(np.float32)
    tr_idx, va_idx = np.where(split == "train")[0], np.where(split == "val")[0]
    print(f"device {dev}; {len(tr_idx)} train / {len(va_idx)} val cells; image {E.shape[1]}-d, "
          f"expression {Y.shape[1]}-d ({a.target_expr})")

    e_mu, e_sd = E[tr_idx].mean(0), E[tr_idx].std(0) + 1e-6
    y_mu, y_sd = Y[tr_idx].mean(0), float(Y[tr_idx].std())
    Xi = torch.from_numpy((E - e_mu) / e_sd).to(dev)
    Xe = torch.from_numpy((Y - y_mu) / y_sd).to(dev)
    Xe_train = Xe
    if a.shuffle_within:
        lab = z[a.shuffle_within].astype(str)
        rng0 = np.random.default_rng(a.seed + 12345)
        src = tr_idx.copy()
        for gname in np.unique(lab[tr_idx]):
            k = np.where(lab[tr_idx] == gname)[0]
            src[k] = tr_idx[k][rng0.permutation(len(k))]
        perm = np.arange(len(Y)); perm[tr_idx] = src
        Xe_train = Xe[torch.from_numpy(perm).to(dev)]
        print(f"SHUFFLE CONTROL within '{a.shuffle_within}'")

    vwin = [va_idx[w] for w in grow_windows(xy[va_idx], a.n_val_windows, 300, a.seed)]
    hi = Head(E.shape[1], a.hidden, a.dim, a.dropout).to(dev)
    he = Head(Y.shape[1], a.hidden, a.dim, a.dropout).to(dev)
    logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=dev))
    opt = torch.optim.AdamW([{"params": list(hi.parameters()) + list(he.parameters()), "weight_decay": a.wd},
                             {"params": [logit_scale], "weight_decay": 0.0}], lr=a.lr)
    rng = np.random.default_rng(a.seed)
    hist, best, bad, state = [], -1.0, 0, None
    for epoch in range(1, a.epochs + 1):
        hi.train(); he.train()
        perm = rng.permutation(tr_idx)
        losses = []
        for s in range(len(perm) // a.batch_size):
            bt = torch.from_numpy(perm[s * a.batch_size:(s + 1) * a.batch_size]).to(dev)
            xi, xe = Xi[bt], Xe_train[bt]
            loss = loss_fn(hi(xi), he(xe), logit_scale, xi, xe, a.soft_temp)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            with torch.no_grad():
                logit_scale.clamp_(0, math.log(100))
            losses.append(loss.item())
        v1, v10 = retrieval(embed(hi, Xi), embed(he, Xe), vwin)
        hist.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_top1": v1, "val_top10": v10})
        print(f"epoch {epoch:3d} loss {np.mean(losses):.4f} val top1 {v1:.4f} top10 {v10:.4f}", flush=True)
        if v10 > best:
            best, bad = v10, 0
            state = ({k: v.detach().cpu().clone() for k, v in hi.state_dict().items()},
                     {k: v.detach().cpu().clone() for k, v in he.state_dict().items()})
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop"); break
    hi.load_state_dict(state[0]); he.load_state_dict(state[1])
    zi, ze = embed(hi, Xi), embed(he, Xe)              # evaluation embeddings: each cell's OWN expression
    v1, v10 = retrieval(zi, ze, vwin)
    np.savez(out / "embeddings.npz", cell_id=z["cell_id"].astype(str), z_img=zi.astype(np.float16),
             z_exp=ze.astype(np.float16))
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({"val_top1": v1, "val_top10": v10, "best_epoch":
                                                  int(np.argmax([h["val_top10"] for h in hist]) + 1),
                                                  "settings": vars(a), "minutes": (time.time() - t0) / 60},
                                                 indent=1, default=str))
    print(f"saved {out}: val top-1 {v1:.4f}, top-10 {v10:.4f} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="~/celljigsaw/rebaseline")
    p.add_argument("--features", default="cls+c4")
    p.add_argument("--feature-file", default=None)
    p.add_argument("--target-expr", choices=["pcs", "genes"], default="genes")
    p.add_argument("--shuffle-within", default="")
    p.add_argument("--tag", required=True)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--soft-temp", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--n-val-windows", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
