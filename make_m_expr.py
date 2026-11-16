"""
make_m_expr.py - build the H&E-expression costs from the ORCD models and combine them with the existing M.

  Piece side:    each piece's expression (30 PCs, the same whole-slide PCA as everything else)
  Location side: computed from the H&E patch only (ridge prediction / image head), looked up by cell_id

  M_expr[i, j]   = (y_i - yhat_j)^T Sigma^-1 (y_i - yhat_j)        ridge + likelihood
  M_shared[i, j] = 1 - cos( expression head(y_i), image head(patch_j) )
  Each is clipped at its 99th percentile and rescaled to [0, 1].

  Combined (w = each of --weights):
     M_<base>+<cost><w> = (1 - w) * M_base + w * M_cost, rescaled by its max
  with base = size+type<w_type> (current best) and size (to test the shared cost without HoVer-Net types).

No leakage: location values come only from the image; pieces only from their own expression.
The models were trained on cells outside the tuning/test windows (+ 50 um).
The diagnostics use the answer key and are evaluation only.

Needs, in --export-dir (from export_for_laptop.py on ORCD): expr_costs_<heads>.npz
Usage (from XeniumPOC, main .venv; needs the dissection and M files from the earlier steps):
    python make_m_expr.py --name s1_r0
    python make_m_expr.py --name s1_r0 --seed 1 --heads soft_random,clip_random --weights 0.1,0.25,0.5
    python make_m_expr.py --name s1_r0 --show-keys       # print what the dissection file contains
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import erf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("C:/data/xenium")
REGIONS = DATA / "regions"
EXPORT = DATA / "shared_embedding"
DEFAULT_COSTS = "kc10c_kl6c_cell"
SHORT = {"soft_random": "sharedsoft", "clip_random": "sharedclip", "soft_local": "sharedsoftlocal",
         "clip_local": "sharedcliplocal"}


# ---------------------------------------------------------------- helpers
def norm_ids(x):
    """Cell ids as clean strings ('123', not '123.0' or b'123')."""
    out = []
    for v in np.asarray(x).ravel():
        if isinstance(v, bytes):
            v = v.decode()
        try:
            f = float(v)
            v = str(int(f)) if f == int(f) else str(v)
        except (TypeError, ValueError):
            v = str(v)
        out.append(v.strip())
    return np.array(out)


def show_keys(d):
    for k in d.files:
        v = d[k]
        print(f"  {k:28s} {str(v.dtype):10s} {v.shape}" + (f"   e.g. {v.ravel()[:3]}" if v.ndim <= 1 and v.size else ""))


def find_loc_ids(d, n_loc):
    cands = [k for k in d.files if ("cell" in k.lower() and "id" in k.lower()) or "barcode" in k.lower()]
    cands = [k for k in cands if d[k].ndim == 1 and len(d[k]) == n_loc]
    pref = [k for k in cands if k.lower().startswith("loc")] or cands
    return pref[0] if pref else None


def find_piece_expr(d, n, n_pc):
    cands = [k for k in d.files if d[k].ndim == 2 and d[k].shape == (n, n_pc) and d[k].dtype.kind == "f"]
    pref = [k for k in cands if any(s in k.lower() for s in ("pca", "expr", "x_"))] or cands
    pref = [k for k in pref if not k.lower().startswith(("loc", "truth"))] or pref
    return pref[0] if pref else None


def expr_head(Y, e):
    x = (Y - e["y_mean"]) / float(e["y_scale"])
    h = x @ e["W1"].T + e["b1"]
    h = 0.5 * h * (1 + erf(h / np.sqrt(2)))
    z = h @ e["W2"].T + e["b2"]
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def rescale(C, q=99):
    C = np.minimum(C, np.percentile(C, q))
    return (C - C.min()) / max(np.ptp(C), 1e-12)


def ranks(C, true_loc):
    idx = np.arange(len(true_loc))
    t = C[idx, true_loc][:, None]
    return (C < t).sum(1) + ((C == t).sum(1) - 1) / 2


# ---------------------------------------------------------------- main
def main(a):
    rdir = Path(a.regions_dir) / a.name
    dis_file = f"dissection_{a.costs}_seed{a.seed}.npz"
    d = np.load(rdir / dis_file, allow_pickle=True)
    if a.show_keys:
        print(f"{dis_file}:"); show_keys(d); return

    true_loc = np.asarray(d["true_loc"]).astype(int)
    n, n_loc = len(true_loc), len(d["loc_xy"])
    heads = [h.strip() for h in a.heads.split(",") if h.strip()]
    exports = {h: np.load(Path(a.export_dir) / f"expr_costs_{h}.npz", allow_pickle=True) for h in heads}
    e0 = exports[heads[0]]
    n_pc = e0["X_pca"].shape[1]

    # ---------------- line up locations with the exported cells
    key = a.loc_id_key or find_loc_ids(d, n_loc)
    if key is None:
        print(f"Could not find the locations' cell ids in {dis_file}. Its contents:")
        show_keys(d)
        raise SystemExit("Send this list to Claude (or pass --loc-id-key <name>).")
    loc_ids = norm_ids(d[key])
    pos = {c: i for i, c in enumerate(norm_ids(e0["cell_id"]))}
    missing = [c for c in loc_ids if c not in pos]
    if missing:
        raise SystemExit(f"{len(missing)}/{n_loc} locations not in the export (e.g. {missing[:3]}) - is "
                         f"{a.name} one of the tuning/test windows, and is '{key}' the right id column?")
    L = np.array([pos[c] for c in loc_ids])                      # location j -> row in export
    win = set(e0["window"][L])
    print(f"{a.name} seed {a.seed}: {n} pieces, {n_loc} locations; ids from '{key}'; export window(s) {win}")

    # ---------------- piece expression
    pkey = a.piece_expr_key or find_piece_expr(d, n, n_pc)
    clean = e0["X_pca"][L[true_loc]].astype(float)               # each piece's original cell, measured
    if pkey:
        Yp = np.asarray(d[pkey], float)
        r = np.corrcoef(Yp.ravel(), clean.ravel())[0, 1]
        print(f"piece expression from '{pkey}' (correlation with the original cells: {r:.3f}"
              + (" - identical, no expression noise)" if r > 0.9999 else " - includes dissection noise)"))
    else:
        Yp = clean
        print(f"[note] no {n}x{n_pc} piece-expression array in {dis_file}; using each piece's original cell "
              f"expression. Fine if dissect.py adds no expression noise; otherwise tell Claude.")

    # ---------------- costs
    yhat, W = e0["yhat"][L].astype(float), e0["whitener"].astype(float)
    A, B = Yp @ W, yhat @ W
    M_expr_raw = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    def tag_of(e):
        return str(e["feature_tag"]) if "feature_tag" in e.files else ""
    tag0 = tag_of(e0)
    expr_key = "expr" + (f"_{tag0}" if tag0 else "")              # e.g. expr_cls_c8 - never overwrites expr
    costs = {expr_key: rescale(M_expr_raw, a.clip_pct)}
    raw_truth = {"expr": float(M_expr_raw[np.arange(n), true_loc].mean())}
    for h in heads:
        e = exports[h]
        t = tag_of(e)
        base_name = h[: -len(t) - 1] if t and h.endswith("_" + t) else h
        label = SHORT.get(base_name, "shared_" + base_name) + (f"_{t}" if t else "")
        ze = expr_head(Yp, e)
        zi = e["z_img"][L].astype(float)
        costs[label] = rescale(1 - ze @ zi.T, a.clip_pct)

    bases = {f"size+type{a.w_type:g}": rdir / f"M_size+type{a.w_type:g}_{a.costs}_seed{a.seed}.npz",
             "size": rdir / f"M_size_zscore_abs_{a.costs}_seed{a.seed}.npz"}
    M_base = {}
    for b, f in bases.items():
        if f.exists():
            M_base[b] = np.load(f)["M"].astype(float)
        elif b == "size":
            raise SystemExit(f"{f.name} not found - run make_m.py for this region/seed first")
        else:
            print(f"[note] {f.name} not found (no HoVer-Net types yet) - skipping the size+type combinations")

    # ---------------- diagnostics (evaluation only)
    print(f"rank of the true location (chance top-10 = {10 / n_loc:.1%}, random median ~{n_loc // 2}):")
    diag = {}
    for label, C in list(M_base.items()) + list(costs.items()):
        r = ranks(C, true_loc)
        diag[label] = {"top1": float(np.mean(r < 1)), "top10": float(np.mean(r < 10)), "median_rank": float(np.median(r))}
        print(f"  {label:20s} top-1 {diag[label]['top1']:6.1%}   top-10 {diag[label]['top10']:6.1%}   "
              f"median rank {diag[label]['median_rank']:.0f}")
    print(f"  ridge likelihood at the truth: {raw_truth['expr']:.1f} (~{n_pc} expected) vs "
          f"{M_expr_raw.mean():.1f} on average")

    # ---------------- save
    weights = [float(w) for w in a.weights.split(",")]
    settings = {"heads": heads, "clip_pct": a.clip_pct, "w_type": a.w_type, "dissection_file": dis_file,
                "loc_id_key": key, "piece_expr_key": pkey, "diagnostics": diag}
    written = []
    for c, Mc in costs.items():
        np.savez(rdir / f"M_{c}_{a.costs}_seed{a.seed}.npz", M=Mc.astype(np.float32), settings=json.dumps(settings))
        for b, Mb in M_base.items():
            if b == "size" and c.startswith("expr") and not a.all_combos:
                continue                                         # size + expr (no type) is not in the plan
            for w in weights:
                M = (1 - w) * Mb + w * Mc
                f = f"M_{b}+{c}{'_w' if c[-1].isdigit() else ''}{w:g}_{a.costs}_seed{a.seed}.npz"
                np.savez(rdir / f, M=(M / M.max()).astype(np.float32), settings=json.dumps({**settings, "w": w}))
                written.append(f)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, C in list(M_base.items()) + list(costs.items()):
        ax.hist(ranks(C, true_loc), bins=40, histtype="step", lw=1.5, label=label)
    ax.set_xlabel("rank of the true location (0 = best)")
    ax.set_title(f"{a.name} seed {a.seed}: how well each cost picks out the true location")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(rdir / f"M_expr_check_{a.costs}_seed{a.seed}.png", dpi=140); plt.close(fig)
    print(f"saved {len(costs)} costs and {len(written)} combinations in {rdir}")
    return diag


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build M_expr (ridge) and M_shared (contrastive heads).")
    p.add_argument("--name", default="s1_r0")
    p.add_argument("--costs", default=DEFAULT_COSTS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--export-dir", default=str(EXPORT))
    p.add_argument("--regions-dir", default=str(REGIONS))
    p.add_argument("--heads", default="soft_random,clip_random")
    p.add_argument("--weights", default="0.1,0.25,0.5")
    p.add_argument("--w-type", type=float, default=0.25, help="which size+type file is the base")
    p.add_argument("--clip-pct", type=float, default=99.0)
    p.add_argument("--all-combos", action="store_true", help="also write size + expr (no type)")
    p.add_argument("--loc-id-key", default=None, help="override: dissection key with the locations' cell ids")
    p.add_argument("--piece-expr-key", default=None, help="override: dissection key with the pieces' PCs")
    p.add_argument("--show-keys", action="store_true")
    main(p.parse_args())
