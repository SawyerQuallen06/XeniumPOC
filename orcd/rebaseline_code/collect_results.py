"""
collect_results.py - merge every v2 result file into results_master.csv + bootstrap summaries.

    <root>/results/stage1_*.csv, matcher_*.csv  ->  results_master.csv   (one row per run x variant x solver x
                                                                          window x dissection seed x training seed)
    results_summary.csv    mean per run/variant/solver, overall and per window size, with 95% CIs from a
                           window-level bootstrap (seeds averaged within a window first: windows are the unit)
    results_paired.csv     paired window-level bootstrap of the difference vs the references below

Usage: python collect_results.py --root ~/celljigsaw/rebaseline [--out results_master.csv]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["acc@1", "acc@10", "acc@1_hard", "acc_30um", "acc_50um", "acc_100um", "acc_50um_hard",
           "median_err_um", "median_err_um_hard", "type_acc_argmax", "wt_acc@1", "wt_acc@10", "wt_chance@10",
           "wts_acc@10", "wts_chance@10", "chance@10"]
REFS = {"S1-s1_genes|ot|OT": "Stage-1 genes + OT", "M-genes|ot|learned+sinkhorn": "matcher genes"}


def boot_ci(x, B=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(a):
    root = Path(a.root).expanduser()
    files = sorted((root / "results").glob("stage1_*.csv")) + sorted((root / "results").glob("matcher_*.csv"))
    if not files:
        raise SystemExit(f"no result files in {root / 'results'}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    wins = pd.read_csv(root / "windows.csv").set_index("name")
    df["N"] = df["window"].map(wins["target_cells"]).astype("Int64")
    df["dataset"] = "Xenium FFPE Human Breast Cancer Rep1 (Janesick 2023)"
    df["donor"] = "Rep1"
    df["pipeline_version"] = "v2: 300-um buffer, train-only preprocessing"
    df["size_term"] = np.where(df["config"].astype(str).str.contains("size"), "yes", "no")
    df["n_windows"] = df.groupby(["run_id", "variant", "solver", "train_seed"])["window"].transform("nunique")
    df["key"] = df["run_id"] + "|" + df["variant"].astype(str) + "|" + df["solver"].astype(str)
    front = ["run_id", "stage", "config", "variant", "solver", "alpha", "w", "size_term", "pipeline_version", "split",
             "dataset", "donor", "window", "N", "n", "seed", "train_seed", "n_windows"]
    cols = front + [m for m in METRICS if m in df] + [c for c in df.columns if c not in front + METRICS + ["key"]]
    master = df[cols]
    out = Path(a.out).expanduser() if a.out else root / "results" / "results_master.csv"
    master.to_csv(out, index=False)
    print(f"results_master: {len(master)} rows, {master.run_id.nunique()} runs -> {out}")

    # window-level means (average dissection seeds and training seeds within a window)
    wl = df.groupby(["key", "window", "N"])[[m for m in METRICS if m in df]].mean().reset_index()
    rows = []
    for key, g in wl.groupby("key"):
        for N, gg in [("all", g)] + [(int(n), x) for n, x in g.groupby("N")]:
            r = {"key": key, "N": N, "n_windows": len(gg)}
            for m in ["acc@1", "acc@10", "acc@1_hard", "acc_50um", "median_err_um", "wt_acc@10", "wt_chance@10"]:
                if m in gg:
                    lo, hi = boot_ci(gg[m])
                    r[m], r[f"{m}_lo"], r[f"{m}_hi"] = float(gg[m].mean()), lo, hi
            rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(out.parent / "results_summary.csv", index=False)
    pd.set_option("display.width", 220)
    show = summ[summ.N == "all"].set_index("key")[["n_windows", "acc@1", "acc@10", "acc@1_hard", "acc_50um", "wt_acc@10"]]
    print(show.round(3).to_string())

    # paired differences vs references, window-level bootstrap
    prs = []
    piv = wl.pivot_table(index="window", columns="key", values="acc@10")
    piv1 = wl.pivot_table(index="window", columns="key", values="acc@1")
    for ref in REFS:
        if ref not in piv:
            continue
        for key in piv.columns:
            if key == ref:
                continue
            for m, P in [("acc@10", piv), ("acc@1", piv1)]:
                d = (P[key] - P[ref]).dropna()
                if len(d) < 2:
                    continue
                lo, hi = boot_ci(d)
                prs.append({"key": key, "reference": REFS[ref], "metric": m, "n_windows": len(d),
                            "mean_diff": float(d.mean()), "ci_lo": lo, "ci_hi": hi,
                            "windows_better": f"{int((d > 0).sum())}/{len(d)}"})
    if prs:
        pd.DataFrame(prs).to_csv(out.parent / "results_paired.csv", index=False)
        print(f"saved results_summary.csv and results_paired.csv in {out.parent}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="~/celljigsaw/rebaseline")
    p.add_argument("--out", default=None)
    main(p.parse_args())
