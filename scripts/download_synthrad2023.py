"""Download a subset of the SynthRAD2023 Task 2 (CBCT -> CT) brain training data.

Data: SynthRAD2023 Grand Challenge dataset, Zenodo doi:10.5281/zenodo.7260705
(Thummerer A, van der Bijl E, et al.), licence CC BY-NC 4.0.
The data are NOT redistributed with this repository. This script reads only the
requested members of the remote Task2.zip with HTTP range requests and writes them
to data/synthrad2023/Task2/brain/<patient>/ (cbct.nii.gz, ct.nii.gz, mask.nii.gz).
Non-commercial research use only; please cite the dataset paper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

URL = "https://zenodo.org/api/records/7260705/files/Task2.zip/content"
FILES = ("cbct.nii.gz", "ct.nii.gz", "mask.nii.gz")


def _read(z, member: str, tries: int = 8) -> bytes:
    """Read one zip member, retrying transient HTTP errors from the server."""
    import time

    for k in range(tries):
        try:
            return z.read(member)
        except Exception as e:  # remotezip raises RemoteIOError on HTTP 5xx
            if k == tries - 1:
                raise
            wait = min(60, 5 * 2 ** k)
            print(f"  retry {member} in {wait}s ({e.__class__.__name__})", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="data/synthrad2023")
    p.add_argument("--per-centre", type=int, default=20,
                   help="patients per centre (A, B, C), first N by ID (default 20)")
    a = p.parse_args(argv)
    try:
        from remotezip import RemoteZip
    except ImportError:  # pragma: no cover
        print("pip install remotezip", file=sys.stderr)
        return 2
    out = Path(a.out)
    manifest = {}
    with RemoteZip(URL) as z:
        names = [i.filename for i in z.infolist()]
        pats = sorted({n.split("/")[2] for n in names
                       if n.startswith("Task2/brain/2B") and n.count("/") >= 3})
        chosen = []
        for c in "ABC":
            chosen += [q for q in pats if q[2] == c][: a.per_centre]
        extra = [n for n in names if n.startswith("Task2/brain/overview/") and n.endswith((".xlsx", ".xls", ".csv"))]
        for k, pid in enumerate(chosen):
            for f in FILES:
                member = f"Task2/brain/{pid}/{f}"
                dest = out / member
                if not (dest.exists() and dest.stat().st_size > 0):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_suffix(".part")
                    tmp.write_bytes(_read(z, member))
                    tmp.replace(dest)
                manifest[member] = hashlib.sha256(dest.read_bytes()).hexdigest()
            print(f"[{k + 1}/{len(chosen)}] {pid}", flush=True)
        for member in extra:
            dest = out / member
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(_read(z, member))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"done: {len(chosen)} patients -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
