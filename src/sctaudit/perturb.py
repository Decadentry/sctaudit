"""Controlled HU error fields with a fixed in-mask MAE (for the structured-error experiment)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _scale_to_mae(field: np.ndarray, mask: np.ndarray, target_mae: float) -> np.ndarray:
    cur = float(np.mean(np.abs(field[mask])))
    if cur == 0:
        raise ValueError("error field is zero inside the mask")
    return (field * (target_mae / cur)).astype(np.float32)


def error_field(kind: str, ref: np.ndarray, mask: np.ndarray, target_mae: float,
                sigma_mm: float = 20.0, spacing_mm: float = 1.0, seed: int = 0) -> np.ndarray:
    # NOTE: pass the real voxel size as spacing_mm; sigma in voxels = sigma_mm / spacing_mm.
    """Return an additive HU error field whose mean |error| inside ``mask`` is ``target_mae``.

    kind:
      "iid"     independent Gaussian noise per voxel;
      "smooth"  Gaussian noise low-pass filtered with ``sigma_mm`` (spatially correlated);
      "offset"  one constant shift (+);
      "bone"    error proportional to (HU - 200) in voxels with HU >= 200 (bone scaling error).
    """
    rng = np.random.default_rng(seed)
    m = np.asarray(mask, bool)
    if not m.any():
        raise ValueError("mask is empty")
    if spacing_mm <= 0:
        raise ValueError("spacing_mm must be > 0")
    if target_mae < 0:
        raise ValueError("target_mae must be >= 0")
    if target_mae == 0:
        return np.zeros(ref.shape, np.float32)
    if kind == "iid":
        f = rng.standard_normal(ref.shape).astype(np.float32)
    elif kind == "smooth":
        f = ndimage.gaussian_filter(rng.standard_normal(ref.shape).astype(np.float32),
                                    sigma=sigma_mm / spacing_mm)
    elif kind == "offset":
        f = np.ones(ref.shape, np.float32)
    elif kind == "bone":
        f = np.where(ref >= 200.0, ref - 200.0, 0.0).astype(np.float32)
        if not (f[m] > 0).any():
            raise ValueError("no bone voxels (HU >= 200) inside the mask")
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return _scale_to_mae(f, m, target_mae)
