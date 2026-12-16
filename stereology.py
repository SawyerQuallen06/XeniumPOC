"""
stereology.py - 2D tissue sections vs. 3D dissociated cells, by forward simulation of ellipsoids.

The H&E shows each nucleus as the part of a 3D nucleus that falls inside a ~5 um slab. A slab through the middle
shows the full size, a slab through the tip a small cap - and a sectioned nucleus looks rounder or longer depending
on how it was cut. A dissociated cell in the sorter is the whole 3D object, projected onto the camera.

Model (per cell type):
    3D nucleus   ellipsoid, volume-equivalent radius R ~ lognormal(mu, s_R); semi-axes R * exp(s_e * (g - mean g)),
                 g ~ N(0, 1)^3 (geometric mean of the axes = R, so volume is set by R), random orientation
    BOARD        random slab of thickness t; a nucleus is seen with probability proportional to (2h + t), h = its
                 half-extent along the slab normal; the visible outline is (approximately) the largest
                 cross-section inside the slab: area = A0 (1 - (d/h)^2), d = distance from the nucleus centre
                 to the slab (0 if the slab contains the centre), A0 = central-section area. Parallel sections
                 of an ellipsoid are similar ellipses, so the aspect ratio is that of the central section.
                 Sections smaller than --min-area um^2 are missed by segmentation.
    PIECE        the whole nucleus, partly rounded in suspension (axes pulled towards the sphere of the same volume
                 by --rounding), projected onto a random viewing direction: area = pi a b c |(v/a, v/b, v/c)|.
                 Whole cell: a sphere, radius = R x cell/nucleus ratio of the type (as in
                 simulate_sorter_realistic.py) x lognormal(0, ratio_sigma).

Fitting: (mu, s_R, s_e) per type so that the simulated board sections reproduce the observed distribution of
section areas and aspect ratios (weighted quantiles) - i.e. an inverse (Wicksell-type) problem solved by grid search.

Pieces for real cells: for each real nucleus, a 3D nucleus is drawn from the fitted library of its type among the
k library entries whose simulated section looks most like the observed one (log area, aspect) - an approximate
posterior sample. So every real cell gets a plausible 3D nucleus consistent with what the H&E shows.
"""

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata, spearmanr

from simulate_sorter_realistic import TYPE_RATIOS, type_ratio


# ---------------------------------------------------------------- observed sections
def polygon_moments(v):
    """Area and aspect ratio (minor/major axis of the equivalent ellipse) of a polygon, from its exact area moments."""
    x, y = v[:, 0], v[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    c = x * y1 - x1 * y
    A = c.sum() / 2
    if abs(A) < 1e-9:
        return 0.0, np.nan
    cx = ((x + x1) * c).sum() / (6 * A)
    cy = ((y + y1) * c).sum() / (6 * A)
    Ixx = ((x ** 2 + x * x1 + x1 ** 2) * c).sum() / (12 * A) - cx ** 2
    Iyy = ((y ** 2 + y * y1 + y1 ** 2) * c).sum() / (12 * A) - cy ** 2
    Ixy = ((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * c).sum() / (24 * A) - cx * cy
    ev = np.linalg.eigvalsh(np.array([[Ixx, Ixy], [Ixy, Iyy]]))
    return abs(A), float(np.sqrt(max(ev[0], 0) / ev[1])) if ev[1] > 0 else np.nan


# ---------------------------------------------------------------- simulation
def random_unit(n, rng):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def simulate(n, mu, s_R, s_e, t_um, rng, rounding=0.5, ratio=1.7, ratio_sigma=0.15, min_area=6.0):
    """Library of n simulated nuclei: their board section (if visible) and piece projections."""
    R = np.exp(mu + s_R * rng.normal(size=n))
    g = rng.normal(size=(n, 3))
    axes = R[:, None] * np.exp(s_e * (g - g.mean(1, keepdims=True)))          # (n, 3) semi-axes, geo-mean = R
    abc = axes.prod(1)

    # board: random slab normal in the body frame
    nrm = random_unit(n, rng)
    h = np.sqrt((axes ** 2 * nrm ** 2).sum(1))                                  # half-extent along the normal
    A0 = np.pi * abc / h                                                        # central-section area
    # aspect of the central section: restrict the quadratic form diag(1/a^2) to the plane
    e1 = np.cross(nrm, np.where(np.abs(nrm[:, :1]) < 0.9, [[1, 0, 0]], [[0, 1, 0]]))
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(nrm, e1)
    Ainv = 1 / axes ** 2
    q11, q22, q12 = (e1 ** 2 * Ainv).sum(1), (e2 ** 2 * Ainv).sum(1), (e1 * e2 * Ainv).sum(1)
    tr, det = q11 + q22, q11 * q22 - q12 ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    lam_small, lam_big = tr / 2 - disc, tr / 2 + disc
    aspect = np.sqrt(lam_small / lam_big)                                       # minor / major
    # slab position: uniform over all positions that touch the nucleus -> seen with prob. ~ (2h + t)
    u = rng.uniform(-1, 1, n) * (h + t_um / 2)
    dist = np.maximum(np.abs(u) - t_um / 2, 0)
    area = A0 * np.clip(1 - (dist / h) ** 2, 0, 1)
    weight = 2 * h + t_um
    visible = area >= min_area

    # piece: nucleus partly rounded in suspension, seen from a random direction
    axes_r = R[:, None] * (axes / R[:, None]) ** (1 - rounding)
    v = random_unit(n, rng)
    proj_nuc = np.pi * axes_r.prod(1) * np.sqrt((v ** 2 / axes_r ** 2).sum(1))
    R_cell = R * ratio * np.exp(ratio_sigma * rng.normal(size=n))
    return pd.DataFrame({"R": R, "obs_logA": np.log(np.maximum(area, 1e-6)), "obs_aspect": aspect,
                         "weight": weight, "visible": visible, "piece_nuc_logA": np.log(proj_nuc),
                         "piece_cell_logA": np.log(np.pi * R_cell ** 2), "central_logA": np.log(A0)})


def wquantile(x, w, qs):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    cw = cw / cw[-1]
    return np.interp(qs, cw, x[o])


QA = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
QS = np.array([0.25, 0.5, 0.75])


def fit_type(obs_logA, obs_aspect, t_um, rng, min_area=6.0, n_sim=6000,
             s_R_grid=np.linspace(0.04, 0.4, 10), s_e_grid=np.linspace(0.0, 0.5, 11)):
    """Grid search for (mu, s_R, s_e) whose simulated visible sections match the observed quantiles."""
    oa, os_ = np.quantile(obs_logA, QA), np.nanquantile(obs_aspect, QS)
    sd_a = max(np.std(obs_logA), 1e-3)
    best = None
    mu0 = (np.median(obs_logA) - np.log(np.pi)) / 2                             # sphere-cut starting guess
    for s_R in s_R_grid:
        for s_e in s_e_grid:
            mu = mu0
            for _ in range(3):                                                  # match the median by shifting mu
                lib = simulate(n_sim, mu, s_R, s_e, t_um, np.random.default_rng(1), min_area=min_area)
                lib = lib[lib.visible]
                if len(lib) < 100:
                    mu += 0.2
                    continue
                mu += (np.median(obs_logA) - wquantile(lib.obs_logA.values, lib.weight.values, [0.5])[0]) / 2
            lib = simulate(n_sim, mu, s_R, s_e, t_um, np.random.default_rng(1), min_area=min_area)
            lib = lib[lib.visible]
            if len(lib) < 100:
                continue
            sa = wquantile(lib.obs_logA.values, lib.weight.values, QA)
            ss = wquantile(lib.obs_aspect.values, lib.weight.values, QS)
            loss = np.mean(((sa - oa) / sd_a) ** 2) + np.mean(((ss - os_) / 0.05) ** 2)
            if best is None or loss < best["loss"]:
                best = {"mu": float(mu), "s_R": float(s_R), "s_e": float(s_e), "loss": float(loss)}
    return best


def piece_for_cells(obs_logA, obs_aspect, lib, rng, k=20):
    """For each real section, draw one library nucleus among the k whose simulated section is most similar."""
    lib = lib[lib.visible].reset_index(drop=True)
    la, sa = lib.obs_logA.values, lib.obs_aspect.values
    sda, sds = max(la.std(), 1e-3), max(sa.std(), 1e-3)
    asp = np.where(np.isfinite(obs_aspect), obs_aspect, np.median(sa))
    idx = np.empty(len(obs_logA), int)
    for i, (a, s) in enumerate(zip(obs_logA, asp)):
        d = ((la - a) / sda) ** 2 + ((sa - s) / sds) ** 2
        nn = np.argpartition(d, k)[:k]
        w = lib.weight.values[nn]
        idx[i] = nn[rng.choice(k, p=w / w.sum())]
    return lib.iloc[idx].reset_index(drop=True)


# ---------------------------------------------------------------- costs (same recipe as simulate_sorter_realistic)
def normal_scores(v):
    v = np.asarray(v, float)
    v = np.where(np.isfinite(v), v, np.nanmedian(v))
    return ndtri((rankdata(v) - 0.5) / len(v))


def rank_cost(pairs):
    """pairs: list of (piece values in piece order, board values in location order)."""
    M = 0.0
    for p, b in pairs:
        M = M + np.abs(normal_scores(p)[:, None] - normal_scores(b)[None, :])
    return M / M.max()


def spearman(a, b):
    return float(spearmanr(a, b)[0])
