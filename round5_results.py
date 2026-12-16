"""
round5_results.py - tables and the degradation curve for matcher round 5 (run on the laptop after copying).

    python round5_results.py
Reads C:/data/xenium/sweeps/superglue/superglue_<tag>/test_results.csv and
C:/data/xenium/sweeps/superglue/dapi_leak_check.csv (copied from ORCD).
Writes round5_table.csv and fig_degradation.png in the same folder.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

S = Path("C:/data/xenium/sweeps/superglue")
K = [0.5, 1, 1.5, 2, 3]
TAGS = ["full_v2", "genes", "genes_dapi", "mb", "mb_blur2", "mb_conservative", "geom",
        *[f"degr_k{k:g}" for k in K], "big_mb", "big_genes"]

parts = []
for t in TAGS:
    f = S / f"superglue_{t}" / "test_results.csv"
    if f.exists():
        parts.append(pd.read_csv(f))
    else:
        print(f"[missing] {f}")
r = pd.concat(parts).drop_duplicates(["region", "seed", "model"])
pd.set_option("display.width", 220)
tab = r.pivot_table(index="model", columns="N", values=["acc@1", "acc@10"]).round(3)
print(tab.to_string())
tab.to_csv(S / "round5_table.csv")

# degradation curve: accuracy vs how well the H&E predicts the (noisy) DAPI features
leak = pd.read_csv(S / "dapi_leak_check.csv")
leak = leak[leak.file == "dapi_features_mb.npz"].set_index("feature")["R2 within type"]
used = ["log_total", "log_mean", "cv", "p10", "p90", "skew", "grad", "lap", "bright_frac"]
r2_0 = float(leak.reindex(used).mean())
pts = [(0.0, "mb")] + [(k, f"degr_k{k:g}") for k in K]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for a_, m in zip(ax, ["acc@10", "acc@1"]):
    for N in sorted(r.N.unique()):
        xs, ys = [], []
        for k, t in pts:
            v = r[(r.model == f"matcher ({t})") & (r.N == N)][m]
            if len(v):
                xs.append(r2_0 / (1 + k ** 2)); ys.append(v.mean())
        line, = a_.plot(xs, ys, "o-", label=f"{N} cells")
        g = r[(r.model == "matcher (genes)") & (r.N == N)][m]
        if len(g):
            a_.axhline(g.mean(), color=line.get_color(), ls=":", lw=1)
    a_.set_xlabel("mean within-type R^2 between H&E and the DAPI features (after added noise)")
    a_.set_ylabel(f"{m} (test windows)"); a_.grid(alpha=0.3); a_.legend()
ax[0].set_title("Degradation curve (dotted = genes only, no DAPI)")
fig.tight_layout(); fig.savefig(S / "fig_degradation.png", dpi=140)
print(f"saved {S / 'fig_degradation.png'} (R^2 without added noise: {r2_0:.3f})")
