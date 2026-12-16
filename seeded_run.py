"""
seeded_run.py - seeded matching (seeded_matching.ipynb) as a script, so ORCD can run each test window x seed as a
separate Slurm array task in parallel. Same settings, same anchor draws and same result rows as the notebook.

    python seeded_run.py --data /home/squallen/celljigsaw/seeded --task 0      # one (window, seed); see --list
    python seeded_run.py --data ... --merge                                     # parts/*.csv -> results.csv

Copy results.csv into C:/data/xenium/sweeps/seeded/ and Run All in seeded_matching.ipynb (with the same settings):
every job is already done, so it only loads the results and makes the tables and figure.
Needs run_ot.py, seeded.py, identity_eval.py next to it.
"""

import argparse
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from identity_eval import score_plan
from seeded import fgw_seeded, pick_anchors, score_free

COSTS_TAG = "kc10c_kl6c_cell"
SEEDS = [0, 1]
EPS = 2e-2
SHARED = "sharedsoft_cls_c4"
FRACTIONS = [0.0, 0.01, 0.02, 0.05, 0.10]
DRAWS = 2
SPREAD_FRACTIONS = [0.05, 0.10]


def best_base_alpha(data):
    for run in ["trimodal_realistic", "trimodal"]:
        f = data / "sweeps" / run / "tuning.csv"
        if f.exists():
            t = pd.read_csv(f)
            t = t[(t.config == "expression only") & (t["error"].fillna("") == "")]
            if len(t):
                return float(t.groupby("alpha")["acc@10"].mean().idxmax())
    return 0.5


def configs(data, include_dna):
    a = best_base_alpha(data)
    c = {"expression, OT (no structure)": ([(SHARED, 1.0)], 0.0),
         f"expression, FGW alpha {a:g}": ([(SHARED, 1.0)], a),
         "expression, FGW alpha 0.75": ([(SHARED, 1.0)], 0.75),
         "graph only (alpha 1)": ([], 1.0)}
    if include_dna:
        ch = json.loads((data / "sweeps" / "trimodal_realistic" / "chosen.json").read_text())["r_s1|dna"]
        parts = [(SHARED, 1 - ch["w"]), ("img_r_s1_dna", ch["w"])]
        c["expression + dna, OT"] = (parts, 0.0)
        c[f"expression + dna, FGW alpha {ch['alpha']:g}"] = (parts, ch["alpha"])
    return c


def load_M(rdir, seed, parts):
    if not parts:
        return None
    M = sum(w * np.load(rdir / f"M_{lab}_{COSTS_TAG}_seed{seed}.npz")["M"].astype(float) for lab, w in parts)
    return M / M.max() if len(parts) > 1 else M


def run_task(data, region, seed, N, cfgs, out_csv):
    try:
        prev = pd.read_csv(out_csv)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        prev = pd.DataFrame()
    done = set(zip(prev.strategy, prev.fraction.round(4), prev.draw, prev.config)) if len(prev) else set()
    rows = prev.to_dict("records")
    rdir = data / "regions" / region
    d = np.load(rdir / f"dissection_{COSTS_TAG}_seed{seed}.npz", allow_pickle=True)
    true_loc = np.asarray(d["true_loc"]).astype(int)
    xy = np.asarray(d["loc_xy"], float) * float(d["he_um_per_px"])
    loc_type = np.asarray(d["truth_loc_type"]).astype(str)
    loc_size = np.asarray(d["loc_size"], float)
    C1, C2 = d["C_cell"].astype(float), d["C_loc"].astype(float)
    n = len(true_loc)
    jobs = [("none", 0.0, 0)] + [("random", f, k) for f in FRACTIONS[1:] for k in range(DRAWS)] \
        + [("spread", f, 0) for f in SPREAD_FRACTIONS]
    t0 = time.time()
    for strat, frac, k in jobs:
        rng = np.random.default_rng(zlib.crc32(f"{region}|{seed}|{strat}|{frac}|{k}".encode()))
        anchors = np.array([], int) if frac == 0 else pick_anchors(n, frac, strat, xy[true_loc], rng)
        for c, (parts, alpha) in cfgs.items():
            if (strat, round(frac, 4), k, c) in done:
                continue
            row = {"region": region, "seed": seed, "N": N, "strategy": strat, "fraction": frac, "draw": k,
                   "n_anchors": len(anchors), "config": c, "alpha": alpha, "error": ""}
            try:
                t1 = time.time()
                T = fgw_seeded(C1, C2, EPS, alpha, M=load_M(rdir, seed, parts), anchors=anchors,
                               anchor_locs=true_loc[anchors])
                row.update(score_free(T, true_loc, anchors, xy, loc_type, loc_size, score_plan))
                row["seconds"] = time.time() - t1
            except Exception as ex:
                row["error"] = repr(ex)
            rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"{region} seed {seed} {strat} {frac:.0%} draw {k}  ({(time.time() - t0) / 60:.1f} min)", flush=True)


def main(a):
    data = Path(a.data)
    test = pd.read_csv(data / "sweeps" / "stage3" / "test_regions.csv")
    tasks = [(r, s, int(n)) for r, n in zip(test["name"], test["target_cells"]) for s in SEEDS]
    out = data / "sweeps" / "seeded"
    (out / "parts").mkdir(parents=True, exist_ok=True)
    if a.list:
        for i, t in enumerate(tasks):
            print(i, *t)
        print(f"{len(tasks)} tasks -> #SBATCH --array=0-{len(tasks) - 1}")
        return
    if a.merge:
        parts = sorted((out / "parts").glob("*.csv"))
        res = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        res.to_csv(out / "results.csv", index=False)
        bad = res[res["error"].fillna("") != ""]
        print(f"merged {len(parts)}/{len(tasks)} tasks, {len(res)} rows, {len(bad)} failed -> {out / 'results.csv'}")
        return
    r, s, N = tasks[a.task]
    run_task(data, r, s, N, configs(data, a.include_dna), out / "parts" / f"{r}_seed{s}.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--include-dna", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--merge", action="store_true")
    main(p.parse_args())
