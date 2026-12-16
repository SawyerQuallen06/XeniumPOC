"""
superglue_data.py - data side of the learned matcher (numpy only; no torch).

    CellData          per-cell arrays from dataset.npz (+ centre-token image features), standardised on TRAIN
    sample_window     a random compact window of k TRAIN cells (the "board"), for training
    val_windows       the same validation windows as train_heads.py / fit_ridge.py
    test_windows      the Stage 3 test windows exactly as dissected on the laptop (same pieces, same truth),
                      read from the dissection files copied to ORCD for the seeded-matching run
    score             acc@1 / acc@10 / within-type / within 50 um for a plan, like the laptop notebooks
    ot_baselines      our current pipeline on the same test windows (M_sharedsoft_cls_c4 + OT / FGW)
"""

from pathlib import Path

import zlib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from cell_features import load_image_features
from identity_eval import score_plan

COSTS_TAG = "kc10c_kl6c_cell"


def grow_windows(xy, n_windows, target, seed):
    """Identical to fit_ridge.py / train_heads.py, so the same seed gives the same validation windows."""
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


class CellData:
    def __init__(self, dataset, features="cls+c4", feature_file=None, shuffle_within="", piece_expr="pcs",
                 genes_file=None, dapi_file=None, dapi_cols="log_total,log_mean,cv,p10,p90,skew,grad,lap,bright_frac",
                 dye_sigma=0.25, tex_noise=0.1, dapi_noise_sd=None):
        z = np.load(Path(dataset).expanduser(), allow_pickle=True)
        self.cell_id = z["cell_id"].astype(str)
        self.row = {c: i for i, c in enumerate(self.cell_id)}
        self.split = z["split"].astype(str)
        self.xy = np.c_[z["x_um"], z["y_um"]].astype(np.float32)
        self.cell_type = z["cell_type"].astype(str) if "cell_type" in z.files else z["coarse_class"].astype(str)
        img = load_image_features(z, features, feature_file)
        tr = self.split == "train"
        if piece_expr == "genes":
            g = np.load(Path(genes_file).expanduser(), allow_pickle=True)
            expr = self._aligned(g, "Z").astype(np.float32)
            print(f"pieces: full gene panel, {expr.shape[1]} genes")
        else:
            expr = z["X_pca"].astype(np.float32)
            print(f"pieces: {expr.shape[1]} expression PCs")
        self.train_idx = np.where(tr)[0]
        self.val_idx = np.where(self.split == "val")[0]
        # standardise with TRAIN statistics only
        self.img = ((img - img[tr].mean(0)) / (img[tr].std(0) + 1e-6)).astype(np.float32)
        self.expr = ((expr - expr[tr].mean(0)) / (expr[tr].std(0) + 1e-6)).astype(np.float32)
        self.noise_sd = np.zeros(self.expr.shape[1], np.float32)          # per-column measurement noise (pieces)
        if dapi_file:                                                       # sorter-side DNA-stain readout
            f = np.load(Path(dapi_file).expanduser(), allow_pickle=True)
            names = [str(n) for n in f["names"]]
            cols = [c.strip() for c in dapi_cols.split(",") if c.strip()]
            D = self._aligned(f, "F")[:, [names.index(c) for c in cols]].astype(np.float32)
            sd = D[tr].std(0) + 1e-6
            Dz = (D - D[tr].mean(0)) / sd
            # dye uptake / measurement noise: sigma in log units for intensity columns, tex_noise in SD units else
            nz = np.array([dye_sigma / sd[k] if c in ("log_total", "log_mean") else tex_noise
                           for k, c in enumerate(cols)], np.float32)
            if dapi_noise_sd is not None:   # degradation curve: the same noise (in SD units) on every DAPI feature
                nz = np.full(len(cols), dapi_noise_sd, np.float32)
            self.expr = np.hstack([self.expr, Dz.astype(np.float32)])
            self.noise_sd = np.r_[self.noise_sd, nz].astype(np.float32)
            print(f"pieces: + DAPI sorter readout {cols} (dye sigma {dye_sigma}, texture noise {tex_noise})")
        # expression the CELLS carry during training (shuffle control swaps it within type; boards keep images)
        self.train_expr = self.expr
        if shuffle_within:
            rng = np.random.default_rng(12345)
            lab = self.cell_type
            src = self.train_idx.copy()
            for g in np.unique(lab[self.train_idx]):
                k = np.where(lab[self.train_idx] == g)[0]
                src[k] = self.train_idx[k][rng.permutation(len(k))]
            perm = np.arange(len(self.expr))
            perm[self.train_idx] = src
            self.train_expr = self.expr[perm]
            print(f"SHUFFLE CONTROL: training expression swapped within cell type "
                  f"({np.mean(src != self.train_idx):.0%} of train cells changed)")
        self.tree = cKDTree(self.xy[self.train_idx])
        expr = self.expr
        print(f"{len(self.cell_id)} cells: {tr.sum()} train, {len(self.val_idx)} val; "
              f"image {self.img.shape[1]}-d, expression {self.expr.shape[1]}-d")

    def _aligned(self, f, key):
        ids = f["cell_id"].astype(str)
        if len(ids) == len(self.cell_id) and np.array_equal(ids, self.cell_id):
            return f[key]
        pos = {c: i for i, c in enumerate(ids)}
        miss = [c for c in self.cell_id if c not in pos]
        if miss:
            raise SystemExit(f"{len(miss)} dataset cells missing from the {key} file, e.g. {miss[:3]}")
        return f[key][[pos[c] for c in self.cell_id]]

    def piece_features(self, rows, rng, train):
        E = (self.train_expr if train else self.expr)[rows]
        if self.noise_sd.any():
            E = E + rng.normal(size=E.shape).astype(np.float32) * self.noise_sd
        return E

    def sample_window(self, k, rng):
        """k nearest TRAIN cells around a random TRAIN cell. Returns dataset rows (board order)."""
        c = self.xy[self.train_idx[rng.integers(len(self.train_idx))]]
        _, nb = self.tree.query(c, k=k)
        return self.train_idx[np.asarray(nb)]

    def val_windows(self, n=10, target=300, seed=0):
        return [self.val_idx[w] for w in grow_windows(self.xy[self.val_idx], n, target, seed)]


def batch_arrays(data, rows_list, rng, train=True, rotate=True):
    """Stack equal-size windows. Board = locations in window order; pieces = the same cells in a random order.
    Returns img (B,n,Di), pos (B,n,2) in 100-um units centred per window (randomly rotated/flipped in training),
    expr (B,n,De) for the pieces, true (B,n): piece i's location index."""
    B, n = len(rows_list), len(rows_list[0])
    img = np.empty((B, n, data.img.shape[1]), np.float32)
    pos = np.empty((B, n, 2), np.float32)
    expr = np.empty((B, n, data.expr.shape[1]), np.float32)
    true = np.empty((B, n), np.int64)
    for b, rows in enumerate(rows_list):
        p = data.xy[rows] - data.xy[rows].mean(0)
        if rotate:
            th = rng.uniform(0, 2 * np.pi)
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
            if rng.random() < 0.5:
                R = R @ np.diag([1, -1]).astype(np.float32)
            p = p @ R.T
        perm = rng.permutation(n)                 # piece i = cell at location perm[i]
        img[b], pos[b] = data.img[rows], p / 100.0
        expr[b], true[b] = data.piece_features(rows[perm], rng, train), perm
    return img, pos, expr, true


# ---------------------------------------------------------------- test windows (laptop dissections)
def test_windows(data, seeded_dir, seeds=(0, 1)):
    """The Stage 3 test windows as dissected on the laptop. Pieces/locations in the dissection's order."""
    seeded_dir = Path(seeded_dir).expanduser()
    test = pd.read_csv(seeded_dir / "sweeps" / "stage3" / "test_regions.csv")
    out = []
    for name, N in zip(test["name"], test["target_cells"]):
        for s in seeds:
            f = seeded_dir / "regions" / name / f"dissection_{COSTS_TAG}_seed{s}.npz"
            if not f.exists():
                print(f"[skip] {f} missing")
                continue
            try:
                d = np.load(f, allow_pickle=True)
                ids = np.asarray(d["truth_cell_ids"]).astype(str)
            except Exception as ex:
                print(f"[skip] {f} unreadable ({type(ex).__name__}: {ex}) - re-copy it from the laptop")
                continue
            missing = [c for c in ids if c not in data.row]
            if missing:
                print(f"[skip] {name} seed {s}: {len(missing)} cells not in dataset.npz")
                continue
            rows = np.array([data.row[c] for c in ids])                 # location order
            true_loc = np.asarray(d["true_loc"]).astype(int)
            out.append({"region": name, "seed": s, "N": int(N), "rows": rows, "true_loc": true_loc,
                        "xy_um": np.asarray(d["loc_xy"], float) * float(d["he_um_per_px"]),
                        "loc_type": np.asarray(d["truth_loc_type"]).astype(str),
                        "loc_size": np.asarray(d["loc_size"], float), "d": d, "dir": f.parent})
    print(f"{len(out)} test windows x seeds loaded")
    return out


def test_arrays(data, w):
    """Model inputs for one dissected test window: board in location order, pieces in piece order."""
    rows = w["rows"]
    p = (data.xy[rows] - data.xy[rows].mean(0)) / 100.0
    piece_rows = rows[w["true_loc"]]
    rng = np.random.default_rng(zlib.crc32(f"{w['region']}|{w['seed']}|pieces".encode()))   # fixed test noise
    return (data.img[rows][None], p[None].astype(np.float32),
            data.piece_features(piece_rows, rng, train=False)[None])


def score(T, w):
    m, _ = score_plan(T, w["true_loc"], w["loc_type"], w["loc_size"])
    pred = T.argmax(1)
    err = np.linalg.norm(w["xy_um"][pred] - w["xy_um"][w["true_loc"]], axis=1)
    m["acc_within_50um"] = float(np.mean(err <= 50))
    m["median_err_um"] = float(np.median(err))
    return m


def best_base_alpha(seeded_dir):
    for run in ["trimodal_realistic", "trimodal"]:
        f = Path(seeded_dir).expanduser() / "sweeps" / run / "tuning.csv"
        if f.exists():
            t = pd.read_csv(f)
            t = t[(t.config == "expression only") & (t["error"].fillna("") == "")]
            if len(t):
                return float(t.groupby("alpha")["acc@10"].mean().idxmax())
    return 0.5


def load_baselines(windows, seeded_dir):
    """Current pipeline on the same windows. Reuses the no-anchor rows of the seeded-matching run (identical
    pieces, truth and scoring) when its merged results.csv exists; otherwise runs OT / FGW here."""
    f = Path(seeded_dir).expanduser() / "sweeps" / "seeded" / "results.csv"
    if f.exists():
        r = pd.read_csv(f)
        r = r[(r.fraction == 0) & (r["error"].fillna("") == "") & r.config.str.startswith("expression,")
              & ~r.config.str.contains("0.75")]
        if len(r):
            print(f"current-pipeline baselines from {f}")
            return r.assign(model="current: M_shared + " + r.config.str.replace("expression, ", "", regex=False))[
                ["region", "seed", "N", "model"] + [c for c in r.columns if c.startswith(("acc", "wt", "wts",
                                                                                          "median", "type"))]]
    print("running the current pipeline (M_shared + OT/FGW) on the same windows ...")
    return ot_baselines(windows, seeded_dir)


def ot_baselines(windows, seeded_dir, eps=2e-2):
    """Current pipeline on the same windows: M_sharedsoft_cls_c4 with plain OT and with FGW (best tuning alpha)."""
    from run_ot import entropic_fgw, sinkhorn_log
    alpha = best_base_alpha(seeded_dir)
    rows = []
    for w in windows:
        f = w["dir"] / f"M_sharedsoft_cls_c4_{COSTS_TAG}_seed{w['seed']}.npz"
        if not f.exists():
            continue
        M = np.load(f)["M"].astype(float)
        n = len(M)
        p = np.ones(n) / n
        T0, _, _ = sinkhorn_log(p, p, M - M.min(), eps)
        T1, _ = entropic_fgw(w["d"]["C_cell"].astype(float), w["d"]["C_loc"].astype(float), p, p, eps, alpha,
                             M=M, verbose=False)
        for name, T in [("current: M_shared + OT", T0), (f"current: M_shared + FGW alpha {alpha:g}", T1)]:
            rows.append({"region": w["region"], "seed": w["seed"], "N": w["N"], "model": name, **score(T, w)})
    return pd.DataFrame(rows)
