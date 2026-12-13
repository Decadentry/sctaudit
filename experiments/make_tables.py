"""Markdown tables from results/summary.json and results/*.json -> docs/results_tables.md."""
import json
from pathlib import Path

s = json.loads(Path("results/summary.json").read_text())
coh = json.loads(Path("results/cohort.json").read_text())
prot = json.loads(Path("results/protocols.json").read_text())
L = []


def ci(d, f="{:.1f}"):
    return f"{f.format(d['mean'])} ({f.format(d['lo'])}-{f.format(d['hi'])})"


L += ["### Cohort and CBCT scale per centre (E0)", "",
      "| Centre | n | CBCT scanner (kVp) | median CBCT value where CT is 0-80 HU (min-max over patients) |", "|---|---|---|---|"]
for z, v in coh["per_centre"].items():
    p = prot["CBCT"][z]
    m = v["cbct_median_in_ct_0_80HU"]
    L.append(f"| {z} | {v['n']} | {', '.join(p['model'])} ({', '.join(f'{k:g}' for k in p['kvp'])}) | {m[1]:.0f} ({m[0]:.0f} to {m[2]:.0f}) |")
L += ["", "Raw CBCT values are on different scales at each centre (centre A is not in HU at all).", ""]

names = {"identity": "identity (raw CBCT)", "linear": "linear, pooled", "linear_centre": "linear, per centre",
         "quantile": "quantile mapping", "gbm_raw": "GBM, raw intensities", "gbm_norm": "GBM, normalised",
         "gbm_norm_ens": "GBM ensemble (3, bootstrap)"}
L += ["### Baselines, pooled 3-fold CV, convention C0 (E2, E3)", "",
      "Mean over 24 patients (95% bootstrap CI over patients). RPL: radiological path length proxy, rays along the two "
      "in-plane axes with reference RPL >= 50 mm.", "",
      "| Method | MAE (HU) | ME (HU) | PSNR (dB) | SSIM | MAE soft / bone (HU) | RPL mean abs error (%) | rays within 2% |",
      "|---|---|---|---|---|---|---|---|"]
for m, v in s["pooled"].items():
    L.append(f"| {names[m]} | {ci(v['mae'])} | {v['me']['mean']:+.1f} | {v['psnr']['mean']:.2f} | {v['ssim']['mean']:.3f} | "
             f"{v['mae_soft_tissue']['mean']:.0f} / {v['mae_bone']['mean']:.0f} | {ci(v['rpl_mean_abs_pct'], '{:.2f}')} | "
             f"{100 * v['rpl_within_2pct']['mean']:.0f}% |")
L += ["", "Patient-level Spearman correlation with the RPL error (24 patients; no CIs, n = 24 so roughly +-0.4 for small values). "
      "Part of the mean-error link is mechanical: the RPL error is a line integral of the HU error.", "",
      "| Method | MAE | SSIM | abs(ME) |", "|---|---|---|---|"]
for m, v in s["spearman_patient_level"].items():
    L.append(f"| {names[m]} | {v['mae_vs_rpl']:.2f} | {v['ssim_vs_rpl']:.2f} | {v['me_abs_vs_rpl']:.2f} |")

L += ["", "### Same predictions, nine conventions (E1)", "",
      "Mean over 24 patients; last row: mean within-patient range (max - min over the nine conventions).", "",
      "| Convention | linear MAE | linear PSNR | linear SSIM | GBM-norm MAE | GBM-norm PSNR | GBM-norm SSIM |",
      "|---|---|---|---|---|---|---|"]
cl, cg = s["conventions"]["linear"], s["conventions"]["gbm_norm"]
for k in cg["mean_by_convention"]:
    a, b = cl["mean_by_convention"][k], cg["mean_by_convention"][k]
    L.append(f"| {k} | {a['mae']:.1f} | {a['psnr']:.2f} | {a['ssim']:.3f} | {b['mae']:.1f} | {b['psnr']:.2f} | {b['ssim']:.3f} |")
a, b = cl["mean_within_patient_range"], cg["mean_within_patient_range"]
L.append(f"| within-patient range | {a['mae']:.1f} | {a['psnr']:.2f} | {a['ssim']:.3f} | {b['mae']:.1f} | {b['psnr']:.2f} | {b['ssim']:.3f} |")

st = s["structured"]
lab = {"iid": "iid noise", "smooth10": "smooth, sigma 10 mm", "smooth30": "smooth, sigma 30 mm", "offset": "constant offset",
       "bone": "bone scaling"}
L += ["", "### Error fields with equal MAE (E4)", "",
      "Fields scaled to a mean absolute error of 40 HU inside the body mask, added to each reference CT (24 patients), "
      "then scored with C0 (the [-1024, 3000] HU clip lowers some MAEs slightly). Smoothing sigma in mm at the 2 mm voxel size. "
      "Bone scaling concentrates the whole error in bone voxels, so its bone-band MAE is large.", "",
      "| Error field | MAE (HU) | MAE in bone (HU) | PSNR (dB) | SSIM | RPL mean abs error (%) | rays within 2% |", "|---|---|---|---|---|---|---|"]
for k, v in st.items():
    L.append(f"| {lab[k]} | {v['mae']['mean']:.1f} | {v['bone_mae']['mean']:.0f} | {v['psnr']['mean']:.2f} | {v['ssim']['mean']:.3f} | "
             f"{ci(v['rpl_mean_abs_pct'], '{:.2f}')} | {100 * v['rpl_within_2pct']['mean']:.0f}% |")

lo = s["loco"]
L += ["", "### Unseen centre: leave-one-centre-out (E2)", "", "Mean MAE in HU (RPL mean abs error %) for the 8 patients of the held-out centre; in brackets after the slash: "
      "mean MAE of the same patients in pooled CV (centre seen in training). Identity has no training, so its values do not change. "
      "8 patients per cell, no CIs.", "",
      "| Method | A | B | C |", "|---|---|---|---|"]
for m, v in lo.items():
    pc = s["pooled"][m]["by_centre_mae"]
    L.append(f"| {names[m]} | " + " | ".join(f"{v[z]['mae']:.0f} ({v[z]['rpl_mean_abs_pct']:.1f}%) / {pc[z]:.0f}" for z in "ABC") + " |")

sh = s["shift"]
L += ["", f"### CBCT offset and gain on test patients (E5, n = {sh['n']}, pooled-CV models)", "",
      "Quantile mapping and normalised GBM map each CBCT through its own percentiles, so they are unchanged by an "
      "offset or gain by construction. No CIs (n = 6).", "",
      "| Method | none | +100 offset | x1.1 gain |", "|---|---|---|---|"]
for m in sh["none"]:
    L.append(f"| {names[m]} | " + " | ".join(f"{sh[k][m]['mae']:.0f} HU ({sh[k][m]['rpl_mean_abs_pct']:.1f}%)"
                                          for k in ("none", "offset+100", "gain1.1")) + " |")
u = s["uncertainty"]
L += ["", "### Ensemble uncertainty vs error (E6)", "",
      f"Voxel SD of the 3-member GBM ensemble (bootstrap over training patients, 150 boosting iterations) vs absolute error: "
      f"mean of the per-patient voxel-level Spearman correlations {ci(u['spearman'], '{:.2f}')} (CI over patients). "
      f"MAE of all voxels {u['mae_all']['mean']:.1f} HU; after discarding the 20% most uncertain voxels "
      f"{u['mae_drop20_unc']['mean']:.1f} HU; after discarding the 20% largest errors (oracle) {u['mae_drop20_oracle']['mean']:.1f} HU.", ""]
Path("docs/results_tables.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
