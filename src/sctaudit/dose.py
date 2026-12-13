"""Dose-relevant proxy: HU -> relative electron density (RED) and radiological path length.

This is NOT a dose calculation. It integrates RED along straight parallel rays through the
body (radiological / water-equivalent path length, RPL), which is the quantity through which
HU errors first reach photon attenuation and particle range. Spatially correlated HU errors
add up along a ray; uncorrelated voxel noise largely cancels. RPL error therefore shows the
"spatial distribution" point that a global MAE hides.

The default HU->RED curve is an ILLUSTRATIVE piecewise-linear curve (air -1000 HU -> 0, water 0 HU
-> 1.0, then shallower soft-tissue/bone segments; values below -1000 HU map to 0).
It is not the calibration of any scanner. For anything
beyond method comparison supply your own calibration points.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEFAULT_POINTS: tuple[tuple[float, float], ...] = (
    (-1024.0, 0.0), (-1000.0, 0.0), (0.0, 1.0), (100.0, 1.07), (3000.0, 2.45))


@dataclass(frozen=True)
class HUtoRED:
    """Piecewise-linear HU -> RED calibration (clamped outside the given points)."""

    points: tuple[tuple[float, float], ...] = field(default=DEFAULT_POINTS)

    def __post_init__(self):
        hu = [p[0] for p in self.points]
        if len(self.points) < 2:
            raise ValueError("need at least two calibration points")
        if any(b <= a for a, b in zip(hu, hu[1:])):
            raise ValueError("calibration HU values must be strictly increasing")
        if not all(np.isfinite(p[0]) and np.isfinite(p[1]) for p in self.points):
            raise ValueError("calibration points must be finite")
        if any(p[1] < 0 for p in self.points):
            raise ValueError("RED must be >= 0")

    @classmethod
    def from_csv(cls, path: str) -> HUtoRED:
        """Read 'hu,red' rows. A header row, blank lines and lines starting with '#' are skipped;
        comma or semicolon delimiters; UTF-8 with or without BOM."""
        import csv

        pts = []
        with open(path, encoding="utf-8-sig", newline="") as fh:
            text = fh.read()
        delim = ";" if text.count(";") > text.count(",") else ","
        for n, row in enumerate(csv.reader(text.splitlines(), delimiter=delim), start=1):
            row = [c.strip() for c in row]
            if not row or not row[0] or row[0].startswith("#"):
                continue
            try:
                hu, red = float(row[0]), float(row[1])
            except (ValueError, IndexError):
                if not pts and n == 1:  # header
                    continue
                raise ValueError(f"line {n}: expected 'hu,red' numbers, got {row!r}") from None
            pts.append((hu, red))
        return cls(tuple(pts))

    def __call__(self, hu: np.ndarray) -> np.ndarray:
        x = np.array([p[0] for p in self.points])
        y = np.array([p[1] for p in self.points])
        return np.interp(np.asarray(hu, np.float64), x, y).astype(np.float32)


def rpl(red: np.ndarray, mask: np.ndarray, axis: int, spacing_mm: float) -> np.ndarray:
    """Line integral of RED (mm) along ``axis`` over the mask, one value per ray."""
    red = np.asarray(red, np.float32)
    m = np.asarray(mask, bool)
    return (np.where(m, red, 0.0).sum(axis=axis) * spacing_mm).astype(np.float64)


def rpl_errors(pred_hu, ref_hu, mask, spacing_mm: tuple[float, ...] = (1.0, 1.0, 1.0),
               axes: tuple[int, ...] = (0, 1), calib: HUtoRED | None = None,
               min_rpl_mm: float = 50.0, tol_pct: tuple[float, ...] = (1.0, 2.0, 3.0)) -> dict:
    """Compare RPL of the synthetic CT with RPL of the reference CT.

    Rays are lines along each axis in ``axes`` (default the two in-plane axes of an axial
    volume). A ray is kept when its REFERENCE radiological path length is at least
    ``min_rpl_mm`` (water-equivalent mm), so rays that cross only air inside a loose body mask
    do not produce meaningless relative errors. Returns mean absolute and signed error (mm and
    %) and the share of rays within each tolerance.
    """
    calib = calib or HUtoRED()
    if min_rpl_mm < 0:
        raise ValueError("min_rpl_mm must be >= 0")
    m = np.asarray(mask, bool)
    if np.asarray(pred_hu).shape != m.shape or np.asarray(ref_hu).shape != m.shape:
        raise ValueError("pred, ref and mask must have the same shape")
    if not (np.isfinite(np.asarray(pred_hu)[m]).all() and np.isfinite(np.asarray(ref_hu)[m]).all()):
        raise ValueError("non-finite values inside the mask")
    rp, rr = calib(pred_hu), calib(ref_hu)
    out: dict = {"axes": {}, "calibration_points": [list(p) for p in calib.points]}
    all_err, all_rel = [], []
    for ax in axes:
        sp = float(spacing_mm[ax])
        b_all = rpl(rr, m, ax, sp)
        keep = (b_all > 0) & (b_all >= min_rpl_mm)
        if not keep.any():
            continue
        a = rpl(rp, m, ax, sp)[keep]
        b = b_all[keep]
        err = a - b
        rel = 100.0 * err / b
        all_err.append(err)
        all_rel.append(rel)
        out["axes"][str(ax)] = {"n_rays": int(keep.sum()), "mean_abs_mm": float(np.mean(np.abs(err))),
                                "mean_abs_pct": float(np.mean(np.abs(rel)))}
    if not all_err:
        raise ValueError("no ray reaches the minimum reference RPL; lower min_rpl_mm")
    e = np.concatenate(all_err)
    r = np.concatenate(all_rel)
    out.update({
        "n_rays": int(e.size), "mean_abs_mm": float(np.mean(np.abs(e))), "mean_mm": float(np.mean(e)),
        "mean_abs_pct": float(np.mean(np.abs(r))), "mean_pct": float(np.mean(r)),
        "p95_abs_pct": float(np.percentile(np.abs(r), 95)),
        "within_pct": {f"{t:g}": float(np.mean(np.abs(r) <= t)) for t in tol_pct},
    })
    return out
