"""A reporting card: every metric printed with the convention that produced it."""
from __future__ import annotations

import json

import numpy as np

from .dose import HUtoRED, rpl_errors
from .metrics import Convention, _get_convention, evaluate

DISCLAIMER = "Research and education use only. Not a medical device. RPL is a proxy, not a dose calculation."


def card(pred, ref, mask, spacing=(1.0, 1.0, 1.0), convention: Convention | str = "C0",
         calib: HUtoRED | None = None, with_ssim: bool = True, min_rpl_mm: float = 50.0) -> dict:
    """Image metrics (one explicit convention), HU-band MAE and the RPL proxy."""
    conv = _get_convention(convention)
    res = evaluate(pred, ref, mask, conv, with_ssim=with_ssim)
    out = {"convention_text": conv.describe(), "image": res,
           "disclaimer": DISCLAIMER}
    if np.asarray(ref).ndim == 3:
        out["rpl"] = rpl_errors(pred, ref, mask, spacing_mm=spacing, calib=calib, min_rpl_mm=min_rpl_mm)
    return out


def to_markdown(c: dict) -> str:
    im = c["image"]
    lines = ["# Synthetic CT evaluation card", "", f"Convention: {c['convention_text']}", "",
             "| Metric | Value |", "|---|---|",
             f"| MAE (HU) | {im['mae']:.1f} |", f"| ME (HU) | {im['me']:+.1f} |",
             f"| PSNR (dB, peak {im['psnr_peak']:g}) | {im['psnr']:.2f} |"]
    if "ssim" in im:
        lines.append(f"| SSIM | {im['ssim']:.4f} |")
    for k, v in im.get("bands", {}).items():
        if v["mae"] is not None:
            lines.append(f"| MAE {k} (HU, n={v['n_voxels']}) | {v['mae']:.1f} |")
    if "rpl" in c:
        r = c["rpl"]
        lines += [f"| RPL mean abs error (mm) | {r['mean_abs_mm']:.2f} |",
                  f"| RPL mean abs error (%) | {r['mean_abs_pct']:.2f} |",
                  f"| Rays within 2% RPL | {100 * r['within_pct']['2']:.1f}% |"]
    lines += ["", c["disclaimer"], ""]
    return "\n".join(lines)


def _clean(o):
    """Replace inf/NaN by None so the output is strict JSON."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def dumps(c: dict) -> str:
    return json.dumps(_clean(c), indent=2, allow_nan=False)
