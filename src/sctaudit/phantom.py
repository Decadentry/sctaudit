"""Small synthetic head phantom (no patient data) for tests and the demo."""
from __future__ import annotations

import numpy as np


def head_phantom(shape: tuple[int, int, int] = (64, 64, 48), seed: int = 0,
                 cbct_gain: float = 0.9, cbct_offset: float = 1000.0, cbct_noise: float = 25.0,
                 cupping: float = 60.0) -> dict[str, np.ndarray]:
    """Ellipsoidal head: soft tissue, skull shell, brain, air cavity.

    Returns dict with ``ct`` (HU), ``cbct`` (arbitrary CBCT units = gain*HU + offset, plus
    radial cupping and noise) and ``mask`` (body).
    """
    rng = np.random.default_rng(seed)
    z, y, x = [np.linspace(-1, 1, n, dtype=np.float32) for n in shape]
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    r_out = (Z / 0.9) ** 2 + (Y / 0.85) ** 2 + (X / 0.95) ** 2
    r_skull = (Z / 0.8) ** 2 + (Y / 0.75) ** 2 + (X / 0.85) ** 2
    r_brain = (Z / 0.72) ** 2 + (Y / 0.67) ** 2 + (X / 0.77) ** 2
    cavity = ((Z - 0.3) / 0.15) ** 2 + ((Y + 0.5) / 0.12) ** 2 + (X / 0.2) ** 2 < 1
    ct = np.full(shape, -1000.0, np.float32)
    ct[r_out < 1] = 40.0
    ct[r_skull < 1] = 1200.0
    ct[r_brain < 1] = 30.0
    ct[cavity] = -900.0
    mask = r_out < 1
    rad = np.sqrt(Y ** 2 + X ** 2)
    cb = cbct_gain * ct + cbct_offset - cupping * (1 - rad)
    cb = cb + rng.normal(0, cbct_noise, shape).astype(np.float32)
    cb[~mask] = cbct_gain * -1000.0 + cbct_offset
    return {"ct": ct, "cbct": cb.astype(np.float32), "mask": mask}
