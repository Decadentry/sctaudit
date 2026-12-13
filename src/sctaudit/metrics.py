"""Image-similarity metrics for synthetic CT with every convention made explicit.

Published sCT studies report MAE, PSNR and SSIM but rarely state the region (body mask or
whole field of view), the HU clipping window, the PSNR peak value or the SSIM intensity
scaling. These choices change the numbers. A :class:`Convention` fixes all of them, and
:func:`evaluate` always returns the convention next to the values.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

HU_BANDS: dict[str, tuple[float, float]] = {
    "low_density": (-np.inf, -200.0),
    "soft_tissue": (-200.0, 200.0),
    "bone": (200.0, np.inf),
}


@dataclass(frozen=True)
class Convention:
    """All choices that change MAE / PSNR / SSIM for the same pair of volumes.

    region: "mask" (voxels inside the body mask) or "fov" (every voxel of the array).
    clip: HU window applied to both volumes before computing, or None.
    psnr_peak: "window" (peak = clip width), "ref_range" (max-min of the reference in the
        region) or a number in HU.
    ssim_scale: "hu" (SSIM on HU with data range = clip width or reference range) or
        "unit" (both volumes min-max scaled to [0, 1] with the clip window).
    ssim_mode: "3d" (one 3D SSIM map) or "2d" (mean of axial-slice SSIMs).
    ssim_region: "mask" (mean of the SSIM map inside the mask) or "fov".
    """

    name: str = "C0"
    region: Literal["mask", "fov"] = "mask"
    clip: tuple[float, float] | None = (-1024.0, 3000.0)
    psnr_peak: str | float = "window"
    ssim_scale: Literal["hu", "unit"] = "hu"
    ssim_mode: Literal["3d", "2d"] = "3d"
    ssim_region: Literal["mask", "fov"] = "mask"

    def __post_init__(self):
        if self.region not in ("mask", "fov"):
            raise ValueError("region must be 'mask' or 'fov'")
        if self.ssim_scale not in ("hu", "unit"):
            raise ValueError("ssim_scale must be 'hu' or 'unit'")
        if self.ssim_mode not in ("3d", "2d"):
            raise ValueError("ssim_mode must be '3d' or '2d'")
        if self.ssim_region not in ("mask", "fov"):
            raise ValueError("ssim_region must be 'mask' or 'fov'")
        if self.clip is not None and not (len(self.clip) == 2 and self.clip[1] > self.clip[0]):
            raise ValueError("clip must be (lo, hi) with hi > lo, or None")
        if isinstance(self.psnr_peak, str):
            if self.psnr_peak not in ("window", "ref_range"):
                raise ValueError("psnr_peak must be 'window', 'ref_range' or a positive number")
        elif not float(self.psnr_peak) > 0:
            raise ValueError("psnr_peak must be > 0")

    def describe(self) -> str:
        c = "none" if self.clip is None else f"[{self.clip[0]:g}, {self.clip[1]:g}] HU"
        return (f"{self.name}: region={self.region}, clip={c}, PSNR peak={self.psnr_peak}, "
                f"SSIM on {self.ssim_scale} ({self.ssim_mode}, mean over {self.ssim_region})")


CONVENTIONS: dict[str, Convention] = {
    "C0": Convention("C0"),
    "C1": Convention("C1", region="fov"),
    "C2": Convention("C2", clip=(-1000.0, 2000.0)),
    "C3": Convention("C3", psnr_peak="ref_range"),
    "C4": Convention("C4", clip=None, psnr_peak="ref_range"),
    "C5": Convention("C5", ssim_scale="unit"),
    "C6": Convention("C6", ssim_mode="2d"),
    "C7": Convention("C7", ssim_region="fov"),
    "C8": Convention("C8", region="fov", clip=(-1000.0, 2000.0), ssim_scale="unit",
                     ssim_mode="2d", ssim_region="fov"),
}


def _check(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    pred = np.asarray(pred)
    ref = np.asarray(ref)
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs ref {ref.shape}")
    if pred.ndim not in (2, 3):
        raise ValueError("volumes must be 2D or 3D")
    if mask is None:
        m = np.ones(ref.shape, dtype=bool)
    else:
        m = np.asarray(mask).astype(bool)
        if m.shape != ref.shape:
            raise ValueError(f"mask shape {m.shape} differs from volume shape {ref.shape}")
    if not m.any():
        raise ValueError("mask is empty")
    if not (np.isfinite(pred[m]).all() and np.isfinite(ref[m]).all()):
        raise ValueError("non-finite values inside the evaluation region")
    return m


def mae(pred, ref, mask=None) -> float:
    """Mean absolute error in HU inside ``mask`` (whole array if None)."""
    m = _check(pred, ref, mask)
    return float(np.mean(np.abs(np.asarray(pred, np.float64)[m] - np.asarray(ref, np.float64)[m])))


def me(pred, ref, mask=None) -> float:
    """Mean error (bias) in HU, pred minus ref."""
    m = _check(pred, ref, mask)
    return float(np.mean(np.asarray(pred, np.float64)[m] - np.asarray(ref, np.float64)[m]))


def band_mae(pred, ref, mask=None, bands: dict[str, tuple[float, float]] | None = None) -> dict:
    """MAE and voxel count per HU band, bands defined on the reference CT."""
    m = _check(pred, ref, mask)
    bands = bands or HU_BANDS
    p = np.asarray(pred, np.float64)
    r = np.asarray(ref, np.float64)
    out = {}
    for k, (lo, hi) in bands.items():
        sel = m & (r >= lo) & (r < hi)
        n = int(sel.sum())
        out[k] = {"mae": float(np.mean(np.abs(p[sel] - r[sel]))) if n else None,
                  "me": float(np.mean(p[sel] - r[sel])) if n else None, "n_voxels": n}
    return out


def psnr(pred, ref, mask=None, peak: float | None = None) -> float:
    """PSNR in dB: 10 log10(peak^2 / MSE) inside the mask. Peak defaults to ref range."""
    m = _check(pred, ref, mask)
    p = np.asarray(pred, np.float64)[m]
    r = np.asarray(ref, np.float64)[m]
    mse = float(np.mean((p - r) ** 2))
    if peak is None:
        peak = float(r.max() - r.min())
    if peak <= 0:
        raise ValueError("PSNR peak must be > 0")
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(peak ** 2 / mse))


def ssim(pred, ref, mask=None, data_range: float | None = None, mode: str = "3d",
         win_size: int = 7) -> float:
    """Mean SSIM (Wang et al. 2004, Gaussian-free 7-voxel window as in scikit-image).

    The local SSIM map is averaged over ``mask`` (whole array if None), excluding a border of
    (win_size - 1) // 2 voxels where the window leaves the array (as scikit-image does for its
    mean SSIM). mode "2d" averages per-axial-slice maps (last axis = slice axis), weighted by
    mask voxels; slices without mask voxels are skipped.
    """
    from skimage.metrics import structural_similarity

    m = _check(pred, ref, mask)
    p = np.asarray(pred, np.float64)
    r = np.asarray(ref, np.float64)
    if not (np.isfinite(p).all() and np.isfinite(r).all()):
        raise ValueError("non-finite values in the arrays: SSIM windows also read voxels outside the mask; "
                         "fill them (e.g. with -1000 HU) before computing SSIM")
    if data_range is None:
        data_range = float(r[m].max() - r[m].min())
    if data_range <= 0:
        raise ValueError("SSIM data_range must be > 0")
    pad = (win_size - 1) // 2

    def interior(shape):
        keep = np.zeros(shape, bool)
        keep[tuple(slice(pad, n - pad) for n in shape)] = True
        return keep

    if mode == "3d" or p.ndim == 2:
        if min(p.shape) < win_size:
            raise ValueError(f"volume smaller than SSIM window ({win_size})")
        _, smap = structural_similarity(r, p, data_range=data_range, win_size=win_size, full=True)
        sel = m & interior(m.shape)
        if not sel.any():
            raise ValueError("no mask voxels away from the array border")
        return float(smap[sel].mean())
    if mode != "2d":
        raise ValueError("mode must be '3d' or '2d'")
    vals, weights = [], []
    for k in range(p.shape[-1]):
        mk = m[..., k] & interior(m.shape[:-1])
        if not mk.any():
            continue
        _, smap = structural_similarity(r[..., k], p[..., k], data_range=data_range,
                                        win_size=win_size, full=True)
        vals.append(float(smap[mk].mean()))
        weights.append(int(mk.sum()))
    if not vals:
        raise ValueError("no mask voxels away from the slice border (slices smaller than the SSIM window?)")
    return float(np.average(vals, weights=weights))


def _get_convention(convention) -> Convention:
    if isinstance(convention, Convention):
        return convention
    if convention not in CONVENTIONS:
        raise ValueError(f"unknown convention {convention!r}; built-ins: {', '.join(CONVENTIONS)}")
    return CONVENTIONS[convention]


def evaluate(pred, ref, mask=None, convention: Convention | str = "C0",
             with_ssim: bool = True, with_bands: bool = True) -> dict:
    """MAE, ME, PSNR, SSIM (+ HU-band MAE) under one explicit convention."""
    conv = _get_convention(convention)
    p = np.asarray(pred, np.float32)
    r = np.asarray(ref, np.float32)
    m = _check(p, r, mask)
    region = m if conv.region == "mask" else np.ones_like(m)
    if conv.clip is not None:
        lo, hi = conv.clip
        if hi <= lo:
            raise ValueError("clip window must have hi > lo")
        p = np.clip(p, lo, hi)
        r = np.clip(r, lo, hi)
        width = hi - lo
    else:
        width = None
    rr = r[region]
    ref_range = float(rr.max() - rr.min())
    if conv.psnr_peak == "window":
        peak = width if width is not None else ref_range  # no clip: window falls back to reference range
    elif conv.psnr_peak == "ref_range":
        peak = ref_range
    else:
        peak = float(conv.psnr_peak)
    out = {"convention": asdict(conv), "mae": mae(p, r, region), "me": me(p, r, region),
           "psnr": psnr(p, r, region, peak=peak), "psnr_peak": peak,
           "n_voxels": int(region.sum())}
    if with_ssim:
        ssim_region = m if conv.ssim_region == "mask" else np.ones_like(m)
        if conv.ssim_scale == "unit":
            lo = conv.clip[0] if conv.clip else float(r.min())
            hi = conv.clip[1] if conv.clip else float(r.max())
            if hi <= lo:
                raise ValueError("reference is constant: cannot scale to [0, 1]")
            ps, rs, dr = (p - lo) / (hi - lo), (r - lo) / (hi - lo), 1.0
        else:
            ps, rs, dr = p, r, (width if width is not None else ref_range)
        out["ssim"] = ssim(ps, rs, ssim_region, data_range=dr, mode=conv.ssim_mode)
    if with_bands:
        out["bands"] = band_mae(p, r, m)
    return out


def convention_grid(pred, ref, mask, conventions: dict[str, Convention] | None = None,
                    with_ssim: bool = True) -> dict[str, dict]:
    """Evaluate one prediction under several conventions (default: all built-ins)."""
    conventions = conventions or CONVENTIONS
    return {k: evaluate(pred, ref, mask, c, with_ssim=with_ssim, with_bands=False)
            for k, c in conventions.items()}
