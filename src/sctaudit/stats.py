"""Patient-level summaries with bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np


def boot_ci(x, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Mean and percentile bootstrap CI over patients."""
    a = np.asarray(x, np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        raise ValueError("no finite values")
    rng = np.random.default_rng(seed)
    if a.size == 1:
        return {"mean": float(a[0]), "lo": float(a[0]), "hi": float(a[0]), "sd": 0.0, "n": 1}
    bs = rng.choice(a, size=(n_boot, a.size), replace=True).mean(axis=1)
    return {"mean": float(a.mean()), "lo": float(np.quantile(bs, alpha / 2)),
            "hi": float(np.quantile(bs, 1 - alpha / 2)), "sd": float(a.std(ddof=1)), "n": int(a.size)}


def paired_diff(a, b, **kw) -> dict:
    """Bootstrap CI of mean(a - b) over paired patients."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have the same length")
    return boot_ci(a - b, **kw)
