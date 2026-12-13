"""Loading NIfTI volumes (CBCT, CT, mask) for one case."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_volume(path: str | Path) -> tuple[np.ndarray, tuple[float, ...]]:
    """Return (array float32, voxel spacing in mm) from a NIfTI file."""
    import nibabel as nib

    img = nib.load(str(path))
    arr = np.asarray(img.dataobj, dtype=np.float32)
    return arr, tuple(float(z) for z in img.header.get_zooms()[: arr.ndim])


def save_volume(arr: np.ndarray, like: str | Path, path: str | Path) -> None:
    """Write ``arr`` with the affine/header of ``like``."""
    import nibabel as nib

    ref = nib.load(str(like))
    nib.save(nib.Nifti1Image(np.asarray(arr, np.float32), ref.affine, ref.header), str(path))


def load_case(folder: str | Path) -> dict:
    """SynthRAD2023-style folder with cbct.nii.gz, ct.nii.gz and mask.nii.gz."""
    folder = Path(folder)
    cbct, _ = load_volume(folder / "cbct.nii.gz")
    ct, sp2 = load_volume(folder / "ct.nii.gz")
    mask, _ = load_volume(folder / "mask.nii.gz")
    if cbct.shape != ct.shape or mask.shape != ct.shape:
        raise ValueError(f"{folder}: shapes differ")
    return {"id": folder.name, "centre": folder.name[2] if len(folder.name) > 2 else "?",
            "cbct": cbct, "ct": ct, "mask": mask > 0.5, "spacing": sp2}
