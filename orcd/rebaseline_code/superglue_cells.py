"""
superglue_cells.py - a lightweight SuperGlue-style learned matcher for CellJigsaw.

Instead of building a cost matrix M by hand and solving OT/FGW on it, a small attention network looks at the
whole window at once and outputs the assignment, with OT (log-Sinkhorn) as its last layer:

    board tokens  (H&E locations) = MLP(image features: CLS + 4-um centre tokens) + MLP(Fourier(x, y))
    piece tokens  (dissociated cells) = MLP(expression PCs)                  - no position: it was lost
    L blocks of:  self-attention within each set, then cross-attention both ways (SuperGlue)
    scores S_ij = <piece_i, board_j> * learned scale  ->  log-Sinkhorn (uniform marginals)  ->  plan T
    loss = - mean_i log( n * T[i, true_i] )        (likelihood of the true assignment)

Training data: random compact windows of k TRAIN cells (k in {300, 600, 1000}), shuffled = "dissected";
every step is a new window, randomly rotated/flipped. Tuning/test windows, their margins and validation
cells are never seen. Early stopping on the validation windows (same as train_heads.py).
Evaluation: the Stage 3 test windows exactly as dissected on the laptop (same pieces, same truth) - so the
numbers are directly comparable with the OT/FGW results; the current pipeline is re-run on them too.

    --layers 0                 ablation: no attention = a learned PAIRWISE cost + Sinkhorn, trained end to end
    --shuffle-within cell_type identity control: pieces carry the expression of a random same-type cell in training

Usage (ORCD GPU; see superglue.sbatch):
    python superglue_cells.py --smoke-test                                  # 1 minute, CPU ok: does it run?
    python superglue_cells.py --dataset DS --feature-file TOK --seeded-dir ~/celljigsaw/seeded --tag full
Outputs in <dataset dir>/superglue_<tag>/: model.pt, train_log.csv, test_results.csv, summary.csv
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


# ---------------------------------------------------------------- model
def log_sinkhorn(S, iters):
    """S: (B, n, n) scores. Entropic OT with uniform marginals in log space. Returns log T (rows sum to 1/n)."""
    B, n, m = S.shape
    log_mu = -math.log(n)
    log_nu = -math.log(m)
    u = torch.zeros(B, n, device=S.device, dtype=S.dtype)
    v = torch.zeros(B, m, device=S.device, dtype=S.dtype)
    for _ in range(iters):
        u = log_mu - torch.logsumexp(S + v[:, None, :], dim=2)
        v = log_nu - torch.logsumexp(S + u[:, :, None], dim=1)
    return S + u[:, :, None] + v[:, None, :]


class Fourier(nn.Module):
    def __init__(self, n_freq=8, d=128):
        super().__init__()
        self.register_buffer("freqs", 2.0 ** torch.arange(-3, n_freq - 3).float() * math.pi)
        self.mlp = nn.Sequential(nn.Linear(2 + 4 * n_freq, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, p):                                   # p: (B, n, 2) in 100-um units
        x = p[..., None] * self.freqs                       # (B, n, 2, F)
        feats = torch.cat([p, torch.sin(x).flatten(-2), torch.cos(x).flatten(-2)], dim=-1)
        return self.mlp(feats)


class Attn(nn.Module):
    """Pre-norm residual attention + feed-forward."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.nq, self.nkv, self.nf = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, x, src):
        q, kv = self.nq(x), self.nkv(src)
        x = x + self.att(q, kv, kv, need_weights=False)[0]
        return x + self.ff(self.nf(x))


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.self_b, self.self_p = Attn(d, heads, dropout), Attn(d, heads, dropout)
        self.cross_b, self.cross_p = Attn(d, heads, dropout), Attn(d, heads, dropout)

    def forward(self, b, p):
        b, p = self.self_b(b, b), self.self_p(p, p)          # context within the tissue / within the pool
        return self.cross_b(b, p), self.cross_p(p, b)        # look at the other side (both from the same state)


class Matcher(nn.Module):
    def __init__(self, d_img, d_expr, d=128, layers=4, heads=4, dropout=0.1, input_dropout=0.0, img_hidden=512):
        super().__init__()
        self.input_dropout = input_dropout
        self.enc_b = nn.Sequential(nn.Linear(d_img, img_hidden), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(img_hidden, d))
        self.enc_p = nn.Sequential(nn.Linear(d_expr, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, d))
        self.pos = Fourier(d=d)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.out_b, self.out_p = nn.Linear(d, d), nn.Linear(d, d)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.d = d

    def scores(self, img, pos, expr):
        if self.training and self.input_dropout > 0:          # feature dropout: discourages memorising cells
            img = F.dropout(img, self.input_dropout)
            expr = F.dropout(expr, self.input_dropout)
        b = self.enc_b(img) + self.pos(pos)
        p = self.enc_p(expr)
        for blk in self.blocks:
            b, p = blk(b, p)
        fb, fp = F.normalize(self.out_b(b), dim=-1), F.normalize(self.out_p(p), dim=-1)
        return self.log_scale.exp() * fp @ fb.transpose(1, 2)        # (B, pieces, locations)

    def forward(self, img, pos, expr, iters=30):
        return log_sinkhorn(self.scores(img, pos, expr), iters)


def nll(logT, true):
    n = logT.shape[1]
    lp = logT.gather(2, true[:, :, None]).squeeze(2) + math.log(n)    # log of row-normalised probability
    return -lp.mean()


# ---------------------------------------------------------------- evaluation helpers
@torch.no_grad()
def plan(model, img, pos, expr, dev, iters):
    model.eval()
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
    return model(t(img), t(pos), t(expr), iters)[0].exp().cpu().double().numpy()


@torch.no_grad()
def val_score(model, data, windows, dev, iters, rng):
    from superglue_data import batch_arrays
    a1, a10 = [], []
    for rows in windows:
        img, pos, expr, true = batch_arrays(data, [rows], rng, train=False, rotate=False)
        T = plan(model, img, pos, expr, dev, iters)
        tt = true[0]
        r = (T > T[np.arange(len(tt)), tt][:, None]).sum(1)
        a1.append(np.mean(r < 1)); a10.append(np.mean(r < 10))
    return float(np.mean(a1)), float(np.mean(a10))


# ---------------------------------------------------------------- smoke test (no data needed)
def smoke_test():
    torch.manual_seed(0)
    B, n, Di, De = 2, 64, 32, 8
    W = torch.randn(De, Di)
    model = Matcher(Di, De, d=32, layers=2, heads=4)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(150):
        expr = torch.randn(B, n, De)
        perm = torch.stack([torch.randperm(n) for _ in range(B)])
        img = torch.empty(B, n, Di)
        for b in range(B):
            img[b, perm[b]] = expr[b] @ W + 0.5 * torch.randn(n, Di)   # location perm[i] holds piece i
        pos = torch.randn(B, n, 2)
        loss = nll(model(img, pos, expr, 20), perm)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == 149:
            with torch.no_grad():
                acc = (model(img, pos, expr, 20).argmax(2) == perm).float().mean().item()
            print(f"step {step:3d}  loss {loss.item():.3f}  train acc@1 {acc:.2f}  (chance {1 / n:.3f})")
    logT = log_sinkhorn(torch.randn(1, 5, 5), 200)
    print("Sinkhorn row sums", logT.exp().sum(2).squeeze().numpy().round(3), "(should be 0.2)")
    print("smoke test OK")


# ---------------------------------------------------------------- v2 re-baseline evaluation
@torch.no_grad()
def eval_v2(model, data, a, dev):
    """Evaluate on the v2 windows (windows_v2.py), every dissection seed, with the evaluation variants:
        ot                 plan from Sinkhorn (the model as trained)
        no_ot              rows of the score matrix soft-maxed independently (no one-to-one constraint)  [A5i]
        shuffle_type       test-time: each piece gets the features of a random same-type piece            [A4]
        shuffle_type_size  test-time: same, within type x nucleus-area tercile                            [A4]
    Rows go to <windows_root>/results/matcher_<tag>.csv in the results_master schema."""
    import zlib
    from rb_common import load_window, score, shuffle_groups, within_group_perm, window_names
    import re
    model.eval()
    base_tag = re.sub(r"_s\d+$", "", a.tag)          # genes_s1 -> genes: training seeds share one run_id
    root = Path(a.windows_root).expanduser()
    (root / "results").mkdir(exist_ok=True)
    tt = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)
    rows = []
    for name in window_names(root, "test"):
        for seed in [int(s) for s in a.eval_seeds.split(",")]:
            w = load_window(root, name, seed)
            brow, prow = w["rows"], w["rows"][w["true_loc"]]
            pos = ((data.xy[brow] - data.xy[brow].mean(0)) / 100.0).astype(np.float32)
            rng = np.random.default_rng(zlib.crc32(f"{name}|{seed}|pieces".encode()))
            pf = data.piece_features(prow, rng, train=False)
            variants = {"ot": pf, "no_ot": pf}
            for kind in ("type", "type_size"):
                pi = within_group_perm(shuffle_groups(w, kind), np.random.default_rng(zlib.crc32(f"{name}|{seed}|{kind}".encode())))
                variants[f"shuffle_{kind}"] = pf[pi]
            for v, feats in variants.items():
                S = model.scores(tt(data.img[brow][None]), tt(pos[None]), tt(feats[None]))
                if v == "no_ot":
                    T = (torch.softmax(S, dim=2)[0] / w["n"]).double().cpu().numpy()
                else:
                    T = log_sinkhorn(S, a.eval_iters)[0].exp().double().cpu().numpy()
                rows.append({"run_id": f"M-{base_tag}", "stage": "matcher", "config": base_tag, "variant": v,
                             "solver": "learned+sinkhorn" if v != "no_ot" else "learned, independent rows",
                             "train_seed": a.seed, "split": "test", "window": name, "seed": seed, **score(T, w)})
        print(f"evaluated {name}", flush=True)
    res = pd.DataFrame(rows)
    f = root / "results" / f"matcher_{a.tag}.csv"
    res.to_csv(f, index=False)
    pd.set_option("display.width", 200)
    print(res.groupby(["variant", "n"])[["acc@1", "acc@10", "acc_50um", "acc@1_hard"]].mean().round(3).to_string())
    print(f"saved {f}")


# ---------------------------------------------------------------- main
def main(a):
    from superglue_data import CellData, batch_arrays, load_baselines, score, test_arrays, test_windows
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    ds = Path(a.dataset).expanduser()
    out = ds.parent / f"superglue_{a.tag}"
    out.mkdir(exist_ok=True)
    if not a.eval_only:
        (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    print(f"device {dev}; output {out}")

    data = CellData(ds, a.features, a.feature_file, a.shuffle_within, a.piece_expr,
                    a.genes_file or ds.parent / "genes.npz", a.dapi_file, a.dapi_cols, a.dye_sigma, a.tex_noise,
                    a.dapi_noise_sd)
    model = Matcher(data.img.shape[1], data.expr.shape[1], a.dim, a.layers, a.heads, a.dropout,
                    a.input_dropout, a.img_hidden).to(dev)
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, {a.layers} attention blocks")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    vwin = data.val_windows(a.n_val_windows, 300, a.seed)
    sizes = [int(k) for k in a.train_sizes.split(",")]
    log, best, bad, t0 = [], (-1.0, -1), 0, time.time()
    t = lambda x: torch.from_numpy(x).to(dev)
    if a.eval_only:
        if not (out / "model.pt").exists():
            raise SystemExit(f"--eval-only: no {out / 'model.pt'} (train first)")
        print("--eval-only: skipping training, using the saved model")
    for step in range(1, 0 if a.eval_only else a.steps + 1):
        model.train()
        k = sizes[rng.integers(len(sizes))]
        B = max(1, a.cells_per_batch // k)
        img, pos, expr, true = batch_arrays(data, [data.sample_window(k, rng) for _ in range(B)], rng, train=True)
        loss = nll(model(t(img), t(pos), t(expr), a.train_iters), t(true))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            v1, v10 = val_score(model, data, vwin, dev, a.eval_iters, np.random.default_rng(0))
            log.append({"step": step, "loss": loss.item(), "val_acc1": v1, "val_acc10": v10,
                        "scale": model.log_scale.exp().item(), "minutes": (time.time() - t0) / 60})
            print(f"step {step:6d}  loss {loss.item():.3f}  val acc@1 {v1:.3f}  acc@10 {v10:.3f}  "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
            pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
            if v10 > best[0]:
                best, bad = (v10, step), 0
                torch.save(model.state_dict(), out / "model.pt")
            else:
                bad += 1
                if bad >= a.patience:
                    print(f"early stop: no val improvement for {a.patience} evaluations")
                    break
    if not a.eval_only:
        print(f"best val acc@10 {best[0]:.3f} at step {best[1]}")
    model.load_state_dict(torch.load(out / "model.pt", map_location=dev))

    if a.windows_root:
        eval_v2(model, data, a, dev)
        return

    # ---- test windows (laptop dissections) + the current pipeline on the same windows
    wins = test_windows(data, a.seeded_dir)
    rows = []
    for w in wins:
        T = plan(model, *test_arrays(data, w), dev, a.eval_iters)
        rows.append({"region": w["region"], "seed": w["seed"], "N": w["N"], "model": f"matcher ({a.tag})", **score(T, w)})
    res = pd.DataFrame(rows)
    if a.baselines:
        base_f = Path(a.seeded_dir).expanduser() / "sweeps" / "superglue_baselines.csv"
        if base_f.exists():
            base = pd.read_csv(base_f)
        else:
            base = load_baselines(wins, a.seeded_dir)
            base_f.parent.mkdir(parents=True, exist_ok=True)
            base.to_csv(base_f, index=False)
        res = pd.concat([res, base], ignore_index=True)
    res.to_csv(out / "test_results.csv", index=False)
    cols = ["acc@1", "acc@10", "acc_within_50um", "median_err_um", "type_acc_argmax", "wt_acc@10", "wt_chance@10"]
    summ = res.groupby("model")[cols].mean()
    summ.to_csv(out / "summary.csv")
    pd.set_option("display.width", 200)
    print("\n=========== TEST WINDOWS (same pieces and truth as the laptop runs) ===========")
    print(summ.round(3).to_string())
    print("\nacc@10 by window size:")
    print(res.pivot_table(index="model", columns="N", values="acc@10").round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Lightweight SuperGlue-style learned matcher (attention + Sinkhorn).")
    p.add_argument("--smoke-test", action="store_true", help="synthetic sanity check, no data needed")
    p.add_argument("--dataset", default="~/celljigsaw/datasets/phikon-v2_0.27mpp_224px/dataset.npz")
    p.add_argument("--features", default="cls+c4")
    p.add_argument("--feature-file", default="~/celljigsaw/embeddings/phikon-v2_0.27mpp_224px_tok/embeddings.npz")
    p.add_argument("--seeded-dir", default="~/celljigsaw/seeded", help="test-window dissections + M files (seeded run)")
    p.add_argument("--tag", default="full")
    p.add_argument("--layers", type=int, default=4, help="attention blocks (0 = pairwise ablation)")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--input-dropout", type=float, default=0.0, help="dropout on the input features (regularisation)")
    p.add_argument("--img-hidden", type=int, default=512, help="hidden width of the image encoder")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--train-sizes", default="300,600,1000", help="window sizes sampled during training")
    p.add_argument("--cells-per-batch", type=int, default=2400, help="windows per step = this // window size")
    p.add_argument("--train-iters", type=int, default=30, help="Sinkhorn iterations in training")
    p.add_argument("--eval-iters", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--patience", type=int, default=8, help="evaluations without improvement before stopping")
    p.add_argument("--n-val-windows", type=int, default=10)
    p.add_argument("--shuffle-within", default="", help="cell_type = identity control")
    p.add_argument("--piece-expr", choices=["pcs", "genes"], default="pcs",
                   help="pieces carry the 30 expression PCs or the full gene panel (genes.npz)")
    p.add_argument("--genes-file", default=None, help="genes.npz (default: next to dataset.npz)")
    p.add_argument("--dapi-file", default=None, help="dapi_features.npz: add the sorter DNA-stain readout to pieces")
    p.add_argument("--dapi-cols", default="log_total,log_mean,cv,p10,p90,skew,grad,lap,bright_frac")
    p.add_argument("--dye-sigma", type=float, default=0.25, help="dye-uptake noise on DAPI intensity (log units)")
    p.add_argument("--tex-noise", type=float, default=0.1, help="noise on DAPI texture features (SD units)")
    p.add_argument("--dapi-noise-sd", type=float, default=None,
                   help="degradation curve: noise of this many SDs on EVERY DAPI feature (overrides the two above); "
                        "a feature's R^2 with the H&E falls to about R^2 / (1 + k^2)")
    p.add_argument("--baselines", action=argparse.BooleanOptionalAction, default=True,
                   help="also run the current M_shared + OT/FGW on the test windows (cached after the first run)")
    p.add_argument("--eval-only", action="store_true", help="skip training; evaluate the saved model.pt of --tag")
    p.add_argument("--windows-root", default=None, help="v2 re-baseline: evaluate on <root>/windows (windows_v2.py)")
    p.add_argument("--eval-seeds", default="0,1,2", help="dissection seeds for the v2 evaluation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    smoke_test() if a.smoke_test else main(a)
