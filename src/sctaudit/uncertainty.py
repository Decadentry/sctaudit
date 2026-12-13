"""Does voxel-wise uncertainty (e.g. SD over samples or ensemble members) track the error?"""
from __future__ import annotations

import numpy as np
from scipy import stats


def uncertainty_error(sd: np.ndarray, abs_err: np.ndarray, mask: np.ndarray,
                      fractions=(0.0, 0.1, 0.2, 0.5), n_sample: int = 200000, seed: int = 0) -> dict:
    """Spearman correlation between SD and |error|, and MAE after discarding the most
    uncertain voxels (sparsification), compared with discarding the largest errors (oracle)."""
    m = np.asarray(mask, bool)
    s = np.asarray(sd, np.float64)[m]
    e = np.asarray(abs_err, np.float64)[m]
    if s.size < 10:
        raise ValueError("too few voxels")
    if not (np.isfinite(s).all() and np.isfinite(e).all()):
        raise ValueError("non-finite SD or error inside the mask")
    if any(not 0 <= f < 1 for f in fractions):
        raise ValueError("fractions must be in [0, 1)")
    rng = np.random.default_rng(seed)
    if s.size > n_sample:
        idx = rng.choice(s.size, n_sample, replace=False)
        s, e = s[idx], e[idx]
    rho = float(stats.spearmanr(s, e)[0])
    order_u = np.argsort(-s)
    order_o = np.argsort(-e)
    curve = {}
    for f in fractions:
        k = round(f * s.size)
        curve[f"{f:g}"] = {"mae_by_uncertainty": float(np.mean(e[order_u[k:]])),
                           "mae_oracle": float(np.mean(e[order_o[k:]]))}
    return {"spearman": rho, "sparsification": curve, "n_voxels_used": int(s.size)}
