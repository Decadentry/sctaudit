"""Simple CPU baselines that map CBCT intensities to HU.

They are reference points for the evaluation protocol, not competitive sCT generators
(deep networks in the literature are far stronger). Each has fit(cases) / predict(case).
A case is a dict with 'cbct', 'ct' (training only) and 'mask'.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

QUANTILES = np.linspace(0.0, 1.0, 201)


class Identity:
    """sCT = CBCT values unchanged (what you get without any correction)."""

    name = "identity"

    def fit(self, cases):
        return self

    def predict(self, case) -> np.ndarray:
        return np.asarray(case["cbct"], np.float32).copy()


class LinearHU:
    """One global least-squares line HU = a * CBCT + b fitted on training voxels in masks."""

    name = "linear"

    def __init__(self, n_per_case: int = 50000, seed: int = 0):
        self.n_per_case, self.seed = n_per_case, seed

    def fit(self, cases):
        rng = np.random.default_rng(self.seed)
        xs, ys = [], []
        for c in cases:
            idx = np.flatnonzero(np.asarray(c["mask"], bool))
            if idx.size == 0:
                raise ValueError("a training case has an empty mask")
            idx = rng.choice(idx, size=min(self.n_per_case, idx.size), replace=False)
            xs.append(np.asarray(c["cbct"]).ravel()[idx])
            ys.append(np.asarray(c["ct"]).ravel()[idx])
        x, y = np.concatenate(xs).astype(np.float64), np.concatenate(ys).astype(np.float64)
        self.a, self.b = np.polyfit(x, y, 1)
        return self

    def predict(self, case) -> np.ndarray:
        return (self.a * np.asarray(case["cbct"], np.float32) + self.b).astype(np.float32)


class CentreLinear:
    """One least-squares line per scanner/centre (``case['centre']``): a site-specific CBCT
    calibration. Falls back to the pooled line for a centre not seen in training."""

    name = "linear_centre"

    def __init__(self, n_per_case: int = 50000, seed: int = 0):
        self.n_per_case, self.seed = n_per_case, seed

    def fit(self, cases):
        cases = list(cases)
        self.pooled = LinearHU(self.n_per_case, self.seed).fit(cases)
        self.lines = {}
        for z in sorted({c.get("centre", "?") for c in cases}):
            self.lines[z] = LinearHU(self.n_per_case, self.seed).fit([c for c in cases if c.get("centre", "?") == z])
        return self

    def predict(self, case) -> np.ndarray:
        return self.lines.get(case.get("centre", "?"), self.pooled).predict(case)


def _case_quantiles(values: np.ndarray) -> np.ndarray:
    return np.quantile(values.astype(np.float64), QUANTILES)


class QuantileMap:
    """Per-patient histogram (quantile) matching to the pooled training CT distribution.

    Each test CBCT is mapped through its OWN in-mask quantiles, so a global intensity
    offset or gain of the scanner cancels out (at the cost of assuming a similar anatomy mix).
    """

    name = "quantile"

    def fit(self, cases):
        self.ct_q = np.mean([_case_quantiles(np.asarray(c["ct"])[np.asarray(c["mask"], bool)])
                             for c in cases], axis=0)
        return self

    def predict(self, case) -> np.ndarray:
        cb = np.asarray(case["cbct"], np.float32)
        m = np.asarray(case["mask"], bool)
        q = _case_quantiles(cb[m])
        q = np.maximum.accumulate(q + np.arange(q.size) * 1e-6)
        return np.interp(cb, q, self.ct_q).astype(np.float32)


def features(cbct: np.ndarray, mask: np.ndarray, normalise: bool) -> np.ndarray:
    """Per-voxel features: intensity, smoothed intensities (sigma 2 and 5 voxels), gradient
    magnitude, local SD, distance to the body outline (voxels).

    normalise=True maps intensities through the patient's own in-mask percentiles
    (1st -> 0, 99th -> 1) before computing the features.
    """
    cb = np.asarray(cbct, np.float32)
    m = np.asarray(mask, bool)
    if normalise:
        lo, hi = np.percentile(cb[m], [1, 99])
        cb = (cb - lo) / max(float(hi - lo), 1e-6)
    s2 = ndimage.gaussian_filter(cb, 2)
    s5 = ndimage.gaussian_filter(cb, 5)
    g = ndimage.gaussian_gradient_magnitude(cb, 1.5)
    sd = np.sqrt(np.maximum(ndimage.gaussian_filter(cb * cb, 2) - s2 * s2, 0))
    dist = ndimage.distance_transform_edt(m).astype(np.float32)
    return np.stack([cb, s2, s5, g, sd, dist], axis=-1)


_SAMPLE_CACHE: dict = {}


def _training_sample(case: dict, normalise: bool, n: int, sample_seed: int):
    """Feature rows and targets for a fixed random subset of in-mask voxels of one case.

    Cached by array identity (cbct, ct, mask), so several models (e.g. ensemble members) trained
    on the same case reuse the features. Do not modify case arrays in place after fitting; call
    :func:`clear_cache` if you do.
    """
    key = (id(case["cbct"]), id(case["ct"]), id(case["mask"]), normalise, n, sample_seed)
    if key not in _SAMPLE_CACHE:
        m = np.asarray(case["mask"], bool)
        f = features(case["cbct"], m, normalise)
        idx = np.flatnonzero(m)
        rng = np.random.default_rng(sample_seed)
        idx = rng.choice(idx, size=min(n, idx.size), replace=False)
        _SAMPLE_CACHE[key] = (f.reshape(-1, f.shape[-1])[idx], np.asarray(case["ct"]).ravel()[idx].copy(),
                              (case["cbct"], case["ct"], case["mask"]))  # keep arrays alive so ids stay unique
    x, y, _ = _SAMPLE_CACHE[key]
    return x, y


def clear_cache() -> None:
    _SAMPLE_CACHE.clear()


class GBMMapper:
    """Histogram gradient boosting on local CBCT features (voxel-wise regression).

    ``seed`` controls boosting and the bootstrap over training cases; ``sample_seed`` controls
    which voxels are sampled from each case (kept fixed so samples can be cached).
    """

    def __init__(self, normalise: bool = True, n_per_case: int = 30000, max_iter: int = 200,
                 seed: int = 0, bootstrap: bool = False, sample_seed: int = 0):
        self.normalise, self.n_per_case, self.max_iter = normalise, n_per_case, max_iter
        self.seed, self.bootstrap, self.sample_seed = seed, bootstrap, sample_seed
        self.name = "gbm_norm" if normalise else "gbm_raw"

    def fit(self, cases):
        from sklearn.ensemble import HistGradientBoostingRegressor

        rng = np.random.default_rng(self.seed)
        cases = list(cases)
        if self.bootstrap:
            cases = [cases[i] for i in rng.integers(0, len(cases), len(cases))]
        X, y = [], []
        for c in cases:
            xc, yc = _training_sample(c, self.normalise, self.n_per_case, self.sample_seed)
            X.append(xc)
            y.append(yc)
        self.model = HistGradientBoostingRegressor(max_iter=self.max_iter, learning_rate=0.1,
                                                   max_leaf_nodes=63, random_state=self.seed)
        self.model.fit(np.concatenate(X), np.concatenate(y))
        return self

    def predict(self, case) -> np.ndarray:
        cb = np.asarray(case["cbct"], np.float32)
        m = np.asarray(case["mask"], bool)
        out = np.full(cb.shape, -1000.0, np.float32)
        f = features(cb, m, self.normalise)
        out[m] = self.model.predict(f[m]).astype(np.float32)
        return out


def ensemble_predict(models, case) -> tuple[np.ndarray, np.ndarray]:
    """Mean and voxel-wise SD of several fitted models' predictions."""
    preds = np.stack([mdl.predict(case) for mdl in models])
    return preds.mean(axis=0), preds.std(axis=0, ddof=1) if len(models) > 1 else np.zeros_like(preds[0])


BASELINES = {"identity": Identity, "linear": LinearHU, "linear_centre": CentreLinear, "quantile": QuantileMap,
             "gbm_raw": lambda: GBMMapper(normalise=False), "gbm_norm": lambda: GBMMapper(normalise=True)}
