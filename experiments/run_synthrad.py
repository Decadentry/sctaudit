"""All experiments on SynthRAD2023 Task 2 brain (CBCT -> CT), CPU only.

Run scripts/download_synthrad2023.py first. Writes results/*.json. Fixed seeds.
E0 cohort + CBCT intensity scale per centre
E1 metric-convention sensitivity (same predictions, nine conventions)
E2 baselines: pooled 3-fold CV (patient level, stratified by centre) and leave-one-centre-out
E3 HU-band MAE and RPL proxy per method
E4 structured vs uncorrelated error fields at equal MAE (on the reference CTs)
E5 scanner/protocol shift: CBCT offset and gain applied to test patients
E6 ensemble uncertainty vs error
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from sctaudit.baselines import CentreLinear, GBMMapper, Identity, LinearHU, QuantileMap, ensemble_predict
from sctaudit.dose import rpl_errors
from sctaudit.io import load_case
from sctaudit.metrics import CONVENTIONS, band_mae, evaluate
from sctaudit.perturb import error_field
from sctaudit.uncertainty import uncertainty_error

RES = Path("results")


def crop(case: dict, margin: int = 4, factor: int = 1) -> dict:
    """Crop all volumes to the mask bounding box (+margin); optionally downsample by an integer
    factor (block mean for CBCT/CT, majority vote for the mask) to fit a small CPU budget."""
    idx = np.argwhere(case["mask"])
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, case["mask"].shape)
    if factor > 1:
        hi = lo + ((hi - lo) // factor) * factor
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    out = dict(case)
    for k in ("cbct", "ct", "mask"):
        v = case[k][sl]
        if factor > 1:
            sh = [n // factor for n in v.shape]
            v = v.astype(np.float32).reshape(sh[0], factor, sh[1], factor, sh[2], factor).mean(axis=(1, 3, 5))
            v = v >= 0.5 if k == "mask" else v.astype(np.float32)
        out[k] = v.copy()
    out["spacing"] = tuple(float(z) * factor for z in case["spacing"])
    return out


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def dump(name: str, obj) -> None:
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=1, default=float))


def primary(pred, case, ssim=True) -> dict:
    r = evaluate(pred, case["ct"], case["mask"], "C0", with_ssim=ssim, with_bands=True)
    rp = rpl_errors(pred, case["ct"], case["mask"], spacing_mm=case["spacing"])
    return {"mae": r["mae"], "me": r["me"], "psnr": r["psnr"], "ssim": r.get("ssim"),
            "bands": r["bands"], "rpl_mean_abs_pct": rp["mean_abs_pct"], "rpl_mean_pct": rp["mean_pct"],
            "rpl_mean_abs_mm": rp["mean_abs_mm"], "rpl_p95_abs_pct": rp["p95_abs_pct"],
            "rpl_within_2pct": rp["within_pct"]["2"], "rpl_n_rays": rp["n_rays"]}


def folds_pooled(cases, k=3):
    by_c = {}
    for i, c in enumerate(cases):
        by_c.setdefault(c["centre"], []).append(i)
    f = [[] for _ in range(k)]
    for idxs in by_c.values():
        for j, i in enumerate(idxs):
            f[j % k].append(i)
    return [(sorted(set(range(len(cases))) - set(t)), t) for t in f]


def folds_loco(cases):
    centres = sorted({c["centre"] for c in cases})
    return [([i for i, c in enumerate(cases) if c["centre"] != z], [i for i, c in enumerate(cases) if c["centre"] == z], z)
            for z in centres]


def make_models(seed=0):
    return [Identity(), LinearHU(seed=seed), CentreLinear(seed=seed), QuantileMap(), GBMMapper(normalise=False, seed=seed),
            GBMMapper(normalise=True, seed=seed)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/synthrad2023/Task2/brain")
    p.add_argument("--per-centre", type=int, default=8)
    p.add_argument("--factor", type=int, default=2, help="integer downsampling factor (default 2 -> 2 mm voxels)")
    p.add_argument("--ens", type=int, default=3)
    p.add_argument("--shift-per-centre", type=int, default=2)
    p.add_argument("--parts", default="cohort,pooled,loco,struct",
                   help="comma-separated subset of cohort,pooled,loco,struct (to run parts in parallel)")
    a = p.parse_args(argv)
    ids = sorted(d.name for d in Path(a.data).iterdir() if d.name.startswith("2B") and (d / "mask.nii.gz").exists())
    chosen = []
    for z in "ABC":
        chosen += [i for i in ids if i[2] == z][: a.per_centre]
    log(f"loading {len(chosen)} cases")
    cases = [crop(load_case(Path(a.data) / i), factor=a.factor) for i in chosen]

    parts = set(a.parts.split(","))
    # E0 cohort
    coh = {"n": len(cases), "patients": chosen, "voxel_mm": list(cases[0]["spacing"]), "per_centre": {}}
    for z in "ABC":
        cz = [c for c in cases if c["centre"] == z]
        if not cz:
            continue
        soft = []
        for c in cz:
            sel = c["mask"] & (c["ct"] > 0) & (c["ct"] < 80)
            soft.append([float(np.median(c["cbct"][sel])), float(np.median(c["ct"][sel]))])
        soft = np.array(soft)
        coh["per_centre"][z] = {"n": len(cz), "shape_example": list(cz[0]["ct"].shape),
                                "cbct_median_in_ct_0_80HU": [float(soft[:, 0].min()), float(np.median(soft[:, 0])),
                                                             float(soft[:, 0].max())],
                                "ct_median_in_ct_0_80HU": float(np.median(soft[:, 1])),
                                "mask_voxels_median": float(np.median([c["mask"].sum() for c in cz]))}
    if "cohort" in parts:
        dump("cohort.json", coh)
    log("E0 done")

    # E2/E3 pooled CV + E1 conventions + E6 uncertainty + E5 shift (pooled-CV models)
    pooled = {}
    conv = {}
    unc = {}
    shift = {}
    shift_ids = set()
    for z in "ABC":
        shift_ids |= set([c["id"] for c in cases if c["centre"] == z][: a.shift_per_centre])
    for fi, (tr, te) in enumerate(folds_pooled(cases) if "pooled" in parts else []):
        log(f"pooled fold {fi}: train {len(tr)} test {len(te)}")
        train = [cases[i] for i in tr]
        models = [m.fit(train) for m in make_models(seed=fi)]
        ens = [GBMMapper(normalise=True, seed=100 + 10 * fi + s, bootstrap=True, max_iter=150).fit(train)
               for s in range(a.ens)]
        log(f"  fitted (linear a={models[1].a:.3f} b={models[1].b:.1f})")
        for i in te:
            c = cases[i]
            preds = {m.name: m.predict(c) for m in models}
            for name, pr in preds.items():
                pooled.setdefault(name, {})[c["id"]] = {"centre": c["centre"], "fold": fi, **primary(pr, c)}
            conv[c["id"]] = {}
            for name in ("linear", "gbm_norm"):
                conv[c["id"]][name] = {k: {kk: v[kk] for kk in ("mae", "psnr", "ssim")}
                                       for k, v in ((k, evaluate(preds[name], c["ct"], c["mask"], cv, with_bands=False))
                                                    for k, cv in CONVENTIONS.items())}
            mean, sd = ensemble_predict(ens, c)
            pooled.setdefault("gbm_norm_ens", {})[c["id"]] = {"centre": c["centre"], "fold": fi, **primary(mean, c)}
            unc[c["id"]] = {"centre": c["centre"], **uncertainty_error(sd, np.abs(mean - c["ct"]), c["mask"]),
                            "mean_sd": float(sd[c["mask"]].mean())}
            if c["id"] in shift_ids:
                shift[c["id"]] = {"centre": c["centre"]}
                for sname, fn in (("none", lambda x: x), ("offset+100", lambda x: x + 100.0), ("gain1.1", lambda x: x * 1.1)):
                    cs = dict(c)
                    cs["cbct"] = fn(c["cbct"]).astype(np.float32)
                    shift[c["id"]][sname] = {}
                    for m in models[1:]:
                        pr = m.predict(cs)
                        shift[c["id"]][sname][m.name] = {
                            "mae": evaluate(pr, c["ct"], c["mask"], "C0", with_ssim=False, with_bands=False)["mae"],
                            "rpl_mean_abs_pct": rpl_errors(pr, c["ct"], c["mask"], spacing_mm=c["spacing"])["mean_abs_pct"]}
            log(f"  {c['id']} done: " + ", ".join(f"{k} {pooled[k][c['id']]['mae']:.0f}" for k in pooled))
            dump("pooled_cv.json", pooled)
            dump("conventions.json", conv)
            dump("uncertainty.json", unc)
            dump("shift.json", shift)

    # LOCO
    loco = {}
    for tr, te, z in folds_loco(cases) if "loco" in parts else []:
        log(f"LOCO test centre {z}")
        train = [cases[i] for i in tr]
        models = [m.fit(train) for m in make_models(seed=7)]
        for i in te:
            c = cases[i]
            for m in models:
                if m.name == "linear_centre":  # test centre unseen -> identical to pooled linear
                    continue
                loco.setdefault(m.name, {})[c["id"]] = {"centre": z, **primary(m.predict(c), c, ssim=False)}
        dump("loco.json", loco)

    # E4 structured vs uncorrelated errors (reference CTs)
    log("E4 structured errors")
    struct = {}
    kinds = [("iid", {}), ("smooth10", {"sigma_mm": 10}), ("smooth30", {"sigma_mm": 30}), ("offset", {}), ("bone", {})]
    for ci, c in enumerate(cases if "struct" in parts else []):
        struct[c["id"]] = {"centre": c["centre"]}
        for kname, kw in kinds:
            f = error_field(kname.rstrip("0123456789") if kname.startswith("smooth") else kname, c["ct"], c["mask"], 40.0,
                            seed=1000 + ci, spacing_mm=c["spacing"][0], **kw)
            pr = c["ct"] + f
            r = evaluate(pr, c["ct"], c["mask"], "C0", with_ssim=True, with_bands=False)
            rp = rpl_errors(pr, c["ct"], c["mask"], spacing_mm=c["spacing"])
            struct[c["id"]][kname] = {"mae": r["mae"], "psnr": r["psnr"], "ssim": r["ssim"],
                                      "rpl_mean_abs_pct": rp["mean_abs_pct"], "rpl_within_2pct": rp["within_pct"]["2"],
                                      "bone_mae": band_mae(pr, c["ct"], c["mask"])["bone"]["mae"]}
        dump("structured_errors.json", struct)
    log("all done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
