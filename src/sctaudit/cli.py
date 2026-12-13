"""Command line: sctaudit evaluate | conventions | demo."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import __version__
from .metrics import CONVENTIONS, convention_grid


def _load(path):
    from .io import load_volume

    try:
        return load_volume(path)
    except FileNotFoundError:
        raise SystemExit(f"error: file not found: {path}") from None
    except Exception as e:  # nibabel raises several types for bad files
        raise SystemExit(f"error: cannot read {path}: {e}") from e


def _cmd_evaluate(a) -> int:
    from .dose import HUtoRED
    from .report import card, dumps, to_markdown

    pred, sp = _load(a.pred)
    ref, _ = _load(a.ref)
    mask = _load(a.mask)[0] > 0.5 if a.mask else np.ones(ref.shape, bool)
    try:
        calib = HUtoRED.from_csv(a.calibration) if a.calibration else None
    except (OSError, ValueError) as e:
        raise SystemExit(f"error: calibration {a.calibration}: {e}") from e
    if a.min_rpl_mm < 0:
        raise SystemExit("error: --min-rpl-mm must be >= 0")
    try:
        c = card(pred, ref, mask, spacing=sp, convention=a.convention, calib=calib,
                 with_ssim=not a.no_ssim, min_rpl_mm=a.min_rpl_mm)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from e
    print(dumps(c) if a.json else to_markdown(c))
    return 0


def _cmd_conventions(a) -> int:
    if a.pred is None:
        if a.ref is not None or a.mask is not None:
            raise SystemExit("error: --pred is required with --ref/--mask")
        for c in CONVENTIONS.values():
            print(c.describe())
        return 0
    if a.ref is None:
        raise SystemExit("error: --ref is required with --pred")
    pred, _ = _load(a.pred)
    ref, _ = _load(a.ref)
    mask = _load(a.mask)[0] > 0.5 if a.mask else np.ones(ref.shape, bool)
    try:
        g = convention_grid(pred, ref, mask, with_ssim=not a.no_ssim)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from e
    rows = {k: {kk: v[kk] for kk in ("mae", "psnr", "ssim") if kk in v} for k, v in g.items()}
    from .report import _clean

    print(json.dumps(_clean(rows), indent=2, allow_nan=False))
    return 0


def _cmd_demo(a) -> int:
    from .baselines import Identity, LinearHU, QuantileMap
    from .phantom import head_phantom
    from .report import card

    train = [head_phantom(seed=s) for s in range(3)]
    test = head_phantom(seed=10, cbct_offset=1100.0)
    print("Synthetic phantom demo (no patient data). Test CBCT has a +100 unit scanner offset.")
    for m in (Identity(), LinearHU(), QuantileMap()):
        m.fit(train)
        c = card(m.predict(test), test["ct"], test["mask"], with_ssim=False)
        print(f"{m.name:9s} MAE {c['image']['mae']:7.1f} HU  ME {c['image']['me']:+7.1f} HU  "
              f"RPL error {c['rpl']['mean_abs_pct']:5.2f}%")
    print("Research and education use only. Not a medical device.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sctaudit", description="Standardised evaluation "
                                "of CBCT-to-CT synthetic CT with a dose-relevant proxy (research use only).")
    p.add_argument("--version", action="version", version=f"sctaudit {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate", help="metrics card for one synthetic CT")
    e.add_argument("--pred", required=True, help="synthetic CT NIfTI (HU)")
    e.add_argument("--ref", required=True, help="reference CT NIfTI (HU)")
    e.add_argument("--mask", help="body mask NIfTI (default: whole array)")
    e.add_argument("--convention", default="C0", choices=sorted(CONVENTIONS))
    e.add_argument("--calibration", help="CSV of hu,red points for the RPL proxy")
    e.add_argument("--min-rpl-mm", type=float, default=50.0,
                   help="rays kept for the RPL proxy need a reference RPL of at least this many water-equivalent mm (default 50)")
    e.add_argument("--no-ssim", action="store_true")
    e.add_argument("--json", action="store_true")
    e.set_defaults(func=_cmd_evaluate)
    c = sub.add_parser("conventions", help="list conventions, or evaluate one pair under all")
    c.add_argument("--pred")
    c.add_argument("--ref")
    c.add_argument("--mask")
    c.add_argument("--no-ssim", action="store_true")
    c.set_defaults(func=_cmd_conventions)
    d = sub.add_parser("demo", help="run on a synthetic phantom")
    d.set_defaults(func=_cmd_demo)
    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
