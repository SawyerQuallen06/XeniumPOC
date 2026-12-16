import pandas as pd, numpy as np
from pathlib import Path
S = Path("C:/data/xenium/sweeps")
parts = []
for run in ["trimodal", "trimodal_realistic"]:
    f = S / run / "test.csv"
    if f.exists():
        t = pd.read_csv(f)
        t = t[t["error"].fillna("") == ""]
        t["run"] = run
        parts.append(t)
t = pd.concat(parts)
t["config"] = np.where(t.config == "expression only", "expression only", t.features + " " + t.level)
t["solver"] = np.where(t.alpha == 0, "entropic OT (Sinkhorn)", "entropic FGW alpha=" + t.alpha.astype(str))
tab = (t.groupby(["run", "config", "w", "solver", "size_group"])[["acc@1", "acc@10", "acc_within_50um", "median_err_argmax_um"]]
         .mean().round(3).reset_index().rename(columns={"size_group": "N"}))
print(tab.to_string(index=False))
tab.to_csv(S / "trimodal_by_N.csv", index=False)
