"""Figures and summary tables from results/*.json (no data needed)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sctaudit.stats import boot_ci  # noqa: E402

R = Path("results")
F = Path("docs/figures")
F.mkdir(parents=True, exist_ok=True)
summary = {}

pooled = json.loads((R / "pooled_cv.json").read_text())
methods = [m for m in ("identity", "linear", "linear_centre", "quantile", "gbm_raw", "gbm_norm", "gbm_norm_ens") if m in pooled]
summary["pooled"] = {}
for m in methods:
    rows = list(pooled[m].values())
    s = {}
    for k in ("mae", "me", "psnr", "ssim", "rpl_mean_abs_pct", "rpl_within_2pct"):
        s[k] = boot_ci([r[k] for r in rows])
    for b in ("low_density", "soft_tissue", "bone"):
        s[f"mae_{b}"] = boot_ci([r["bands"][b]["mae"] for r in rows if r["bands"][b]["mae"] is not None])
    s["by_centre_mae"] = {z: float(np.mean([r["mae"] for r in rows if r["centre"] == z])) for z in "ABC"}
    summary["pooled"][m] = s
# paired: gbm_norm vs linear, rank agreement MAE vs RPL across patients
if "gbm_norm" in pooled and "linear" in pooled:
    ids = sorted(pooled["linear"])
    from sctaudit.stats import paired_diff
    summary["paired_gbm_norm_minus_linear"] = {
        k: paired_diff([pooled["gbm_norm"][i][k] for i in ids], [pooled["linear"][i][k] for i in ids])
        for k in ("mae", "rpl_mean_abs_pct")}
from scipy import stats  # noqa: E402

rho = {}
for m in methods:
    rows = list(pooled[m].values())
    rp = [r["rpl_mean_abs_pct"] for r in rows]
    rho[m] = {"mae_vs_rpl": float(stats.spearmanr([r["mae"] for r in rows], rp).statistic),
              "ssim_vs_rpl": float(stats.spearmanr([r["ssim"] for r in rows], rp).statistic),
              "me_abs_vs_rpl": float(stats.spearmanr([abs(r["me"]) for r in rows], rp).statistic)}
summary["spearman_patient_level"] = rho

if (R / "loco.json").exists():
    loco = json.loads((R / "loco.json").read_text())
    summary["loco"] = {m: {z: {q: float(np.mean([r[q] for r in v.values() if r["centre"] == z]))
                               for q in ("mae", "rpl_mean_abs_pct")} for z in "ABC"} for m, v in loco.items()}

conv = json.loads((R / "conventions.json").read_text())
summary["conventions"] = {}
for m in ("linear", "gbm_norm"):
    per = {}
    for k in conv[next(iter(conv))][m]:
        per[k] = {q: float(np.mean([conv[i][m][k][q] for i in conv])) for q in ("mae", "psnr", "ssim")}
    span = {q: [min(v[q] for v in per.values()), max(v[q] for v in per.values())] for q in ("mae", "psnr", "ssim")}
    # within-patient spread across conventions
    wp = {q: float(np.mean([max(conv[i][m][k][q] for k in conv[i][m]) - min(conv[i][m][k][q] for k in conv[i][m])
                            for i in conv])) for q in ("mae", "psnr", "ssim")}
    summary["conventions"][m] = {"mean_by_convention": per, "range_of_means": span, "mean_within_patient_range": wp}

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
keys = list(summary["conventions"]["gbm_norm"]["mean_by_convention"])
for ax, q, lab in zip(axes, ("mae", "psnr", "ssim"), ("MAE (HU)", "PSNR (dB)", "SSIM")):
    for m, col in (("linear", "#94a3b8"), ("gbm_norm", "#0f766e")):
        vals = [[conv[i][m][k][q] for i in conv] for k in keys]
        pos = np.arange(len(keys)) + (0.18 if m == "gbm_norm" else -0.18)
        ax.boxplot(vals, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=col, alpha=0.6), medianprops=dict(color="k"))
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, fontsize=8)
    ax.set_title(lab, fontsize=10)
axes[0].plot([], [], color="#94a3b8", lw=6, label="linear")
axes[0].plot([], [], color="#0f766e", lw=6, label="gbm_norm")
axes[0].legend(fontsize=8, frameon=False)
fig.suptitle("Same predictions, nine metric conventions (24 patients, pooled CV)", fontsize=10)
fig.tight_layout()
fig.savefig(F / "conventions.png", dpi=160)

if (R / "structured_errors.json").exists():
    st = json.loads((R / "structured_errors.json").read_text())
    kinds = ["iid", "smooth10", "smooth30", "offset", "bone"]
    summary["structured"] = {k: {q: boot_ci([v[k][q] for v in st.values()]) for q in ("mae", "psnr", "ssim", "rpl_mean_abs_pct",
                                                                                     "rpl_within_2pct", "bone_mae")} for k in kinds}
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0))
    lab = ["iid noise", "smooth 10 mm", "smooth 30 mm", "offset", "bone scale"]
    for ax, q, t in zip(axes, ("ssim", "rpl_mean_abs_pct"), ("SSIM (C0)", "RPL mean |error| (%)")):
        means = [summary["structured"][k][q]["mean"] for k in kinds]
        lo = [summary["structured"][k][q]["mean"] - summary["structured"][k][q]["lo"] for k in kinds]
        hi = [summary["structured"][k][q]["hi"] - summary["structured"][k][q]["mean"] for k in kinds]
        ax.bar(range(5), means, yerr=[lo, hi], color=["#94a3b8", "#5eead4", "#14b8a6", "#0f766e", "#f59e0b"])
        ax.set_xticks(range(5))
        ax.set_xticklabels(lab, fontsize=8, rotation=20)
        ax.set_title(t, fontsize=10)
        if q == "ssim":
            ax.set_ylim(min(means) - 0.02, 1.0)
    fig.suptitle("Error fields with the same MAE (40 HU) on the reference CTs", fontsize=10)
    fig.tight_layout()
    fig.savefig(F / "structured_errors.png", dpi=160)

if (R / "uncertainty.json").exists():
    un = json.loads((R / "uncertainty.json").read_text())
    summary["uncertainty"] = {"spearman": boot_ci([v["spearman"] for v in un.values()]),
                              "mae_all": boot_ci([v["sparsification"]["0"]["mae_by_uncertainty"] for v in un.values()]),
                              "mae_drop20_unc": boot_ci([v["sparsification"]["0.2"]["mae_by_uncertainty"] for v in un.values()]),
                              "mae_drop20_oracle": boot_ci([v["sparsification"]["0.2"]["mae_oracle"] for v in un.values()]),
                              "mean_sd": boot_ci([v["mean_sd"] for v in un.values()])}
if (R / "shift.json").exists():
    sh = json.loads((R / "shift.json").read_text())
    summary["shift"] = {}
    for s in ("none", "offset+100", "gain1.1"):
        summary["shift"][s] = {m: {q: float(np.mean([v[s][m][q] for v in sh.values()])) for q in ("mae", "rpl_mean_abs_pct")}
                               for m in next(iter(sh.values()))[s]}
    summary["shift"]["n"] = len(sh)
(R / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k != "conventions"}, indent=1)[:6000])
