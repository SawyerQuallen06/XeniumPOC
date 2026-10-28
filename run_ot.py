"""
run_ot.py - solve the placement with entropic (fused) Gromov-Wasserstein and evaluate it.

Objective (PASTE / POT convention: alpha weights the STRUCTURE term):
    (1 - alpha) * <M, T>  +  alpha * GW(C_cell, C_loc, T)  -  eps * H(T)
  alpha = 1  -> structure only (the no-M baseline, novoSpaRc "de novo")
  alpha < 1  -> also uses a feature cost M (pass --m-file once you have one)
  (note: novoSpaRc's alpha_linear is the opposite: it weights M)

Solver: the novoSpaRc-style loop - linearize the GW term at the current T, then run a
log-domain Sinkhorn on the resulting cost; repeat until T stops changing.

Usage (from XeniumPOC, venv active; needs a dissection file from dissect.py):
    python run_ot.py --name region1                       # baseline: alpha=1, eps=5e-3
    python run_ot.py --name region1 --eps 1e-2 --init random --tag gw_eps1e-2_rand
    python run_ot.py --name region1 --alpha 0.5 --m-file M_morph.npz      # later, with an M

Outputs (regions/<name>/):
    run_<tag>.npz        transport plan T + settings
    run_<tag>.json       metrics
    run_<tag>_eval.png   evaluation figure
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from evaluate import evaluate, print_metrics, plot_evaluation

DATA = Path("C:/data/xenium")
REGIONS = DATA / "regions"
DEFAULT_COSTS = "kc10c_kl6c_cell"


# ---------------------------------------------------------------- solvers
def sinkhorn_log(p, q, C, eps, f=None, g=None, max_iter=1000, tol=1e-7, check_every=10):
    """Log-domain Sinkhorn. Returns T and the potentials (reused as a warm start)."""
    logp, logq = np.log(p), np.log(q)
    f = np.zeros_like(p) if f is None else f
    g = np.zeros_like(q) if g is None else g
    for it in range(max_iter):
        f = eps * logp - eps * logsumexp((g[None, :] - C) / eps, axis=1)
        g = eps * logq - eps * logsumexp((f[:, None] - C) / eps, axis=0)
        if it % check_every == 0:
            logT = (f[:, None] + g[None, :] - C) / eps
            row_err = np.abs(np.exp(logsumexp(logT, axis=1)) - p).sum()
            if row_err < tol:
                break
    T = np.exp((f[:, None] + g[None, :] - C) / eps)
    return T, f, g


def entropic_fgw(C1, C2, p, q, eps, alpha=1.0, M=None, T0=None,
                 outer_iters=100, tol=1e-6, sinkhorn_iters=1000, verbose=True):
    """Entropic fused GW with square loss. alpha weights the structure (GW) term."""
    constC = (C1 ** 2 @ p)[:, None] + (C2 ** 2 @ q)[None, :]
    T = np.outer(p, q) if T0 is None else T0
    f = g = None
    history = []
    for it in range(outer_iters):
        G = constC - 2.0 * C1 @ T @ C2.T                     # linearized GW cost at current T
        cost = alpha * G if M is None else (1 - alpha) * M + alpha * G
        cost = cost - cost.min()                             # shift: same plan, better numerics
        T_new, f, g = sinkhorn_log(p, q, cost, eps, f, g, max_iter=sinkhorn_iters)
        change = np.abs(T_new - T).sum()
        T = T_new
        history.append(float(change))
        if verbose:
            print(f"  iter {it:3d}  |T change| = {change:.2e}")
        if change < tol:
            break
    return T, history


def random_init(p, q, rng, strength=0.5):
    """A perturbed starting plan (breaks the symmetry of the uniform start), projected to the marginals."""
    T0 = np.outer(p, q) * np.exp(strength * rng.standard_normal((len(p), len(q))))
    for _ in range(200):                                   # quick Sinkhorn projection
        T0 *= (p / T0.sum(1))[:, None]
        T0 *= (q / T0.sum(0))[None, :]
    return T0


# ---------------------------------------------------------------- main
def main(a):
    outdir = REGIONS / a.name
    dis_file = f"dissection_{a.costs}_seed{a.seed}.npz"
    d = np.load(outdir / dis_file, allow_pickle=True)
    C1 = d["C_cell"].astype(np.float64)                    # pieces (shuffled)
    C2 = d["C_loc"].astype(np.float64)                     # board
    n, m_loc = C1.shape[0], C2.shape[0]
    p = np.ones(n) / n
    q = np.ones(m_loc) / m_loc

    M = None
    if a.m_file:
        M = np.load(outdir / a.m_file)["M"].astype(np.float64)
        print(f"using feature cost M from {a.m_file} (range {M.min():.3g} to {M.max():.3g})")
    elif a.alpha < 1:
        raise SystemExit("alpha < 1 needs a feature cost: pass --m-file")

    rng = np.random.default_rng(a.seed)
    T0 = random_init(p, q, rng) if a.init == "random" else None

    m_label = "" if M is None else "_" + Path(a.m_file).stem.split("_" + a.costs)[0]
    tag = a.tag or (f"{'gw' if M is None else 'fgw'}{m_label}_a{a.alpha:g}_eps{a.eps:g}_{a.init}"
                    f"_{a.costs}_seed{a.seed}")
    print(f"run {tag}: {n} pieces x {m_loc} locations")
    t0 = time.time()
    T, history = entropic_fgw(C1, C2, p, q, a.eps, a.alpha, M, T0,
                              outer_iters=a.outer_iters, tol=a.tol, sinkhorn_iters=a.sinkhorn_iters)
    print(f"solved in {time.time() - t0:.1f} s ({len(history)} outer iterations)")
    if not np.isfinite(T).all():
        raise SystemExit("T has NaN/inf - try a larger --eps")

    settings = {"alpha": a.alpha, "eps": a.eps, "init": a.init, "costs": a.costs, "seed": a.seed,
                "m_file": a.m_file, "outer_iters_run": len(history), "dissection_file": dis_file}
    np.savez(outdir / f"run_{tag}.npz", T=T.astype(np.float32), history=np.array(history),
             dissection_file=dis_file, settings=json.dumps(settings))

    um = float(d["he_um_per_px"])
    metrics, extras = evaluate(T, d["true_loc"], d["loc_xy"], um, d["piece_type"], d["truth_loc_type"])
    print_metrics(metrics)
    with open(outdir / f"run_{tag}.json", "w") as fh:
        json.dump({"settings": settings, "metrics": metrics}, fh, indent=2)
    he = np.load(outdir / "he.npy") if (outdir / "he.npy").exists() else None
    plot_evaluation(metrics, extras, outdir / f"run_{tag}_eval.png", title=tag, he=he, um_per_px=um)


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description="Entropic (F)GW placement + evaluation.")
    pa.add_argument("--name", default="region1")
    pa.add_argument("--costs", default=DEFAULT_COSTS, help="costs tag used by dissect.py")
    pa.add_argument("--seed", type=int, default=0, help="dissection seed (also seeds --init random)")
    pa.add_argument("--alpha", type=float, default=1.0, help="weight on structure; 1 = GW only")
    pa.add_argument("--eps", type=float, default=5e-3, help="entropy weight (larger = softer)")
    pa.add_argument("--init", choices=["product", "random"], default="product")
    pa.add_argument("--outer-iters", type=int, default=100)
    pa.add_argument("--tol", type=float, default=1e-6)
    pa.add_argument("--sinkhorn-iters", type=int, default=1000)
    pa.add_argument("--m-file", default=None, help="npz with array 'M' (pieces x locations)")
    pa.add_argument("--tag", default=None)
    main(pa.parse_args())
