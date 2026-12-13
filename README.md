# sctaudit

[![tests](https://github.com/Decadentry/sctaudit/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/sctaudit/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25165287.svg)](https://doi.org/10.5281/zenodo.25165287)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)

**Standardised evaluation of CBCT-to-CT synthetic CT with a dose-relevant proxy.**
A small Python library and command line tool that scores a synthetic CT (sCT) against a reference CT
with *every* metric convention printed next to the number, adds HU-band errors and a radiological
path length (RPL) proxy for dose relevance, and comes with controlled error fields, an uncertainty
check and simple CPU baselines.

> Research and education use only. Not a medical device. The RPL proxy is not a dose calculation.

Technical note (4 pages): [doi:10.5281/zenodo.25165319](https://doi.org/10.5281/zenodo.25165319) (also `docs/technical_note.pdf`).

## Why

Altalib, Li and Perelli reviewed conditional diffusion models for CBCT-to-CT synthesis
([Tomography 2026;12(5):64](https://doi.org/10.3390/tomography12050064)). Their central finding is
heterogeneity: studies report different endpoints (MAE, PSNR, SSIM, gamma pass rate) in different
settings, so results cannot be pooled; they ask for standardised reporting, dose-aware validation
("the clinical relevance of these metrics ultimately depends on the spatial distribution of residual
HU errors rather than their global average"), uncertainty estimates and attention to scanner and
protocol variability. sctaudit is an open, tested toolkit for exactly those checks. It does not
implement the reviewed diffusion models, and it is not endorsed by the review's authors.

CBCT grey values are also a long-standing problem in dental and maxillofacial imaging
(Pauwels et al., [BJR 2013](https://doi.org/10.1259/bjr.20120135);
[DMFR 2015](https://doi.org/10.1259/dmfr.20140238)); the same evaluation applies to any CBCT HU-correction method.

## Install

```bash
pip install git+https://github.com/Decadentry/sctaudit
sctaudit demo          # synthetic phantom, no data needed
```

## Quick start

```bash
# one sCT against its reference CT, convention C0 (default), markdown card
sctaudit evaluate --pred sct.nii.gz --ref ct.nii.gz --mask mask.nii.gz
# the same pair under all nine conventions
sctaudit conventions --pred sct.nii.gz --ref ct.nii.gz --mask mask.nii.gz
# list conventions
sctaudit conventions
```

```python
from sctaudit import evaluate, rpl_errors, Convention
res = evaluate(sct, ct, mask, "C0")                     # MAE, ME, PSNR, SSIM, HU-band MAE + the convention
rpl = rpl_errors(sct, ct, mask, spacing_mm=(1, 1, 1))   # per-ray radiological path length error
custom = Convention("mine", region="mask", clip=(-1000, 2000), psnr_peak="window", ssim_scale="hu")
```

## What it does

| Module | Content |
|---|---|
| `metrics` | MAE, ME, PSNR, SSIM (3D or slice-wise, Wang et al. 2004 via scikit-image), HU-band MAE (low density < -200, soft tissue -200 to 200, bone >= 200 HU on the reference); `Convention` fixes region (mask / field of view), HU clip window, PSNR peak (window width / reference range / number), SSIM scaling (HU / [0, 1]), SSIM mode and averaging region; nine named conventions C0-C8 |
| `dose` | HU -> relative electron density (piecewise linear; *illustrative* default, or your scanner's curve from CSV), RPL along the two in-plane axes, error per ray in mm and %, share of rays within 1/2/3 % |
| `perturb` | additive HU error fields with a fixed in-mask MAE: iid noise, smooth (Gaussian-filtered, sigma in mm), constant offset, bone scaling |
| `uncertainty` | Spearman correlation of voxel SD with absolute error; MAE after discarding the most uncertain voxels vs discarding the largest errors (oracle) |
| `baselines` | identity (raw CBCT), pooled linear, per-centre linear, per-patient quantile mapping, gradient boosting on local features with raw or per-patient-normalised intensities, bootstrap ensembles |
| `report`, `cli` | evaluation card (markdown / JSON) that always prints the convention; `sctaudit evaluate / conventions / demo` |

Conventions (all built-ins differ from C0 in the listed choices only):

| | region | HU clip | PSNR peak | SSIM |
|---|---|---|---|---|
| C0 | mask | [-1024, 3000] | window (4024) | HU, 3D, mean in mask |
| C1 | **field of view** | | | |
| C2 | | **[-1000, 2000]** | | |
| C3 | | | **reference range** | |
| C4 | | **none** | **reference range** | |
| C5 | | | | **[0, 1] scaled** |
| C6 | | | | **2D slice-wise** |
| C7 | | | | **mean over field of view** |
| C8 | **field of view** | **[-1000, 2000]** | | **[0, 1], 2D, field of view** |

## Experiments (SynthRAD2023 brain CBCT, CPU only)

Data: SynthRAD2023 Task 2 brain training set (Thummerer et al., Med Phys 2023,
[doi:10.1002/mp.16529](https://doi.org/10.1002/mp.16529); Zenodo
[10.5281/zenodo.7260705](https://doi.org/10.5281/zenodo.7260705), **CC BY-NC 4.0**), first 8 patients of each
of the three Dutch centres (24 patients). `scripts/download_synthrad2023.py` reads only those files from the
remote archive; the data are not redistributed here. Volumes were cropped to the body mask and averaged to
2 mm voxels to fit a two-core CPU budget. Plan: `docs/SPEC.md` (written before the runs; the per-centre linear
baseline and the 2 mm resampling were added before the final run). Re-run:

```bash
pip install -e ".[experiments]"
python scripts/download_synthrad2023.py --per-centre 8
python experiments/run_synthrad.py          # ~20 min on 2 cores -> results/*.json
python experiments/cohort_protocols.py      # results/protocols.json
python experiments/make_figures.py          # results/summary.json, docs/figures/*.png
```

### Main findings

- **Conventions move the numbers as much as close competitors differ.** For the *same* GBM predictions, PSNR
  ranged from 24.87 to 27.42 dB and SSIM from 0.754 to 0.824 across the nine conventions; within one patient the
  spread averaged 36.2 HU (MAE), 4.60 dB and 0.113. That is as large as the gap between the two best methods here
  (normalised GBM vs per-centre linear: 39.0 HU, 0.94 dB at C0). The biggest MAE change (109.9 HU in the body mask,
  74.9 HU over the field of view) comes mostly from how predictions are filled outside the mask: the GBM writes
  -1000 HU there, where the reference is also air, so those voxels add almost no error (the pooled linear model moved
  the other way, 419 to 450 HU). A paper that does not state its convention cannot be compared with another.
- **Equal MAE, very different dose-relevant error.** Error fields with the same MAE (40 HU) gave a mean RPL error of
  0.50% for iid noise but 2.60% for a smooth field (sigma 30 mm) and 3.95% for a constant offset; bone scaling had the
  same SSIM as iid noise (0.945) but 5 times its RPL error (2.71%), because it puts the whole error into bone
  (bone-band MAE 357 HU). This illustrates the review's point that the spatial distribution of HU errors, not their
  average, matters.
- **Bias tracks the RPL proxy.** Across patients, |mean error| correlated with RPL error at Spearman 0.72-0.97 for all
  seven methods, MAE at 0.21-0.94 (no CIs; part of this link is mechanical, since RPL integrates the HU error).
- **Scanner/centre variability dominates simple methods.** Raw CBCT values were on different scales at the three
  centres. With the centre left out of training, every trained baseline was worse on at least one unseen centre than
  in pooled CV (normalised GBM on centre B: 400 vs 82 HU); quantile mapping was the most consistent across held-out
  centres (209-224 HU) but poor overall.
- **Uncertainty is informative but not sufficient.** Ensemble SD correlated with voxel error (mean per-patient Spearman
  0.63); dropping the 20% most uncertain voxels lowered MAE from 113.2 to 81.8 HU, against 51.5 HU for an oracle.

#### Cohort and CBCT scale per centre (E0)

| Centre | n | CBCT scanner (kVp) | median CBCT value where CT is 0-80 HU (min-max over patients) |
|---|---|---|---|
| A | 8 | ELEKTA Elekta XVI (100) | 1212 (1056 to 1293) |
| B | 8 | IBA Proteus 235 - P+ (80) | -322 (-342 to -203) |
| C | 8 | not recorded (120) | -25 (-70 to 7) |

Raw CBCT values are on different scales at each centre (centre A is not in HU at all).

#### Baselines, pooled 3-fold CV, convention C0 (E2, E3)

Mean over 24 patients (95% bootstrap CI over patients). RPL: radiological path length proxy, rays along the two in-plane axes with reference RPL >= 50 mm.

| Method | MAE (HU) | ME (HU) | PSNR (dB) | SSIM | MAE soft / bone (HU) | RPL mean abs error (%) | rays within 2% |
|---|---|---|---|---|---|---|---|
| identity (raw CBCT) | 527.8 (361.3-720.0) | +269.3 | 19.72 | 0.218 | 545 / 578 | 46.08 (31.61-62.76) | 6% |
| linear, pooled | 419.0 (395.5-445.1) | -0.3 | 18.53 | 0.123 | 301 / 626 | 31.00 (26.39-36.37) | 1% |
| linear, per centre | 148.9 (127.0-176.3) | +4.7 | 26.48 | 0.621 | 111 / 241 | 8.49 (6.83-10.49) | 16% |
| quantile mapping | 188.2 (162.4-217.8) | -4.8 | 23.67 | 0.517 | 138 / 288 | 15.43 (12.20-18.88) | 10% |
| GBM, raw intensities | 113.8 (86.3-145.7) | +4.4 | 27.49 | 0.755 | 69 / 232 | 6.22 (4.51-8.19) | 39% |
| GBM, normalised | 109.9 (87.9-138.9) | +2.1 | 27.42 | 0.776 | 66 / 246 | 6.21 (4.69-8.00) | 35% |
| GBM ensemble (3, bootstrap) | 113.3 (91.2-142.8) | +5.3 | 27.31 | 0.770 | 66 / 249 | 6.59 (5.06-8.48) | 32% |

Patient-level Spearman correlation with the RPL error (24 patients; no CIs, n = 24 so roughly +-0.4 for small values). Part of the mean-error link is mechanical: the RPL error is a line integral of the HU error.

| Method | MAE | SSIM | abs(ME) |
|---|---|---|---|
| identity (raw CBCT) | 0.94 | -0.96 | 0.97 |
| linear, pooled | 0.85 | 0.08 | 0.95 |
| linear, per centre | 0.21 | -0.20 | 0.93 |
| quantile mapping | 0.92 | -0.59 | 0.92 |
| GBM, raw intensities | 0.85 | -0.92 | 0.72 |
| GBM, normalised | 0.76 | -0.84 | 0.87 |
| GBM ensemble (3, bootstrap) | 0.78 | -0.86 | 0.91 |

#### Same predictions, nine conventions (E1)

Mean over 24 patients; last row: mean within-patient range (max - min over the nine conventions).

| Convention | linear MAE | linear PSNR | linear SSIM | GBM-norm MAE | GBM-norm PSNR | GBM-norm SSIM |
|---|---|---|---|---|---|---|
| C0 | 419.0 | 18.53 | 0.123 | 109.9 | 27.42 | 0.776 |
| C1 | 449.9 | 18.50 | 0.123 | 74.9 | 27.41 | 0.776 |
| C2 | 418.7 | 15.99 | 0.112 | 109.6 | 24.89 | 0.754 |
| C3 | 419.0 | 17.63 | 0.123 | 109.9 | 26.51 | 0.776 |
| C4 | 419.0 | 17.63 | 0.119 | 109.9 | 26.51 | 0.768 |
| C5 | 419.0 | 18.53 | 0.560 | 109.9 | 27.42 | 0.824 |
| C6 | 419.0 | 18.53 | 0.135 | 109.9 | 27.42 | 0.765 |
| C7 | 419.0 | 18.53 | 0.319 | 109.9 | 27.42 | 0.824 |
| C8 | 449.5 | 15.96 | 0.343 | 74.4 | 24.87 | 0.808 |
| within-patient range | 63.2 | 3.67 | 0.456 | 36.2 | 4.60 | 0.113 |

#### Error fields with equal MAE (E4)

Fields scaled to a mean absolute error of 40 HU inside the body mask, added to each reference CT (24 patients), then scored with C0 (the [-1024, 3000] HU clip lowers some MAEs slightly). Smoothing sigma in mm at the 2 mm voxel size. Bone scaling concentrates the whole error in bone voxels, so its bone-band MAE is large.

| Error field | MAE (HU) | MAE in bone (HU) | PSNR (dB) | SSIM | RPL mean abs error (%) | rays within 2% |
|---|---|---|---|---|---|---|
| iid noise | 38.1 | 40 | 38.47 | 0.945 | 0.50 (0.46-0.53) | 98% |
| smooth, sigma 10 mm | 38.1 | 40 | 38.43 | 0.884 | 1.73 (1.66-1.82) | 67% |
| smooth, sigma 30 mm | 37.8 | 39 | 38.54 | 0.890 | 2.60 (2.46-2.76) | 49% |
| constant offset | 40.0 | 40 | 40.05 | 0.914 | 3.95 (3.69-4.23) | 0% |
| bone scaling | 39.9 | 357 | 29.24 | 0.945 | 2.71 (2.49-2.94) | 52% |

#### Unseen centre: leave-one-centre-out (E2)

Mean MAE in HU (RPL mean abs error %) for the 8 patients of the held-out centre; in brackets after the slash: mean MAE of the same patients in pooled CV (centre seen in training). Identity has no training, so its values do not change. 8 patients per cell, no CIs.

| Method | A | B | C |
|---|---|---|---|
| identity (raw CBCT) | 1151 (99.9%) / 1151 | 273 (28.1%) / 273 | 160 (10.2%) / 160 |
| linear, pooled | 1278 (108.0%) / 472 | 519 (45.7%) / 429 | 384 (22.8%) / 356 |
| quantile mapping | 211 (21.6%) / 189 | 224 (22.1%) / 167 | 209 (13.1%) / 208 |
| GBM, raw intensities | 910 (82.1%) / 89 | 225 (10.3%) / 71 | 379 (28.7%) / 182 |
| GBM, normalised | 124 (10.1%) / 88 | 400 (35.7%) / 82 | 147 (7.6%) / 160 |

#### CBCT offset and gain on test patients (E5, n = 6, pooled-CV models)

Quantile mapping and normalised GBM map each CBCT through its own percentiles, so they are unchanged by an offset or gain by construction. No CIs (n = 6).

| Method | none | +100 offset | x1.1 gain |
|---|---|---|---|
| linear, pooled | 404 HU (27.7%) | 402 HU (26.0%) | 411 HU (29.4%) |
| linear, per centre | 162 HU (6.7%) | 188 HU (10.3%) | 178 HU (9.3%) |
| quantile mapping | 189 HU (12.6%) | 189 HU (12.6%) | 189 HU (12.6%) |
| GBM, raw intensities | 120 HU (5.3%) | 150 HU (8.2%) | 137 HU (6.5%) |
| GBM, normalised | 125 HU (6.2%) | 125 HU (6.2%) | 125 HU (6.2%) |

#### Ensemble uncertainty vs error (E6)

Voxel SD of the 3-member GBM ensemble (bootstrap over training patients, 150 boosting iterations) vs absolute error: mean of the per-patient voxel-level Spearman correlations 0.63 (0.60-0.66) (CI over patients). MAE of all voxels 113.2 HU; after discarding the 20% most uncertain voxels 81.8 HU; after discarding the 20% largest errors (oracle) 51.5 HU.


## Limitations

- The baselines are simple reference points (best MAE about 110 HU here), far weaker than the deep-learning
  models in the review (reported MAE roughly 15-50 HU on other data). The experiments test the evaluation
  protocol, not sCT methods.
- RPL is a straight-line, parallel-ray proxy with an illustrative HU -> RED curve; it ignores scatter, beam
  geometry, energy and stopping-power ratios. It shows how error *structure* propagates; it does not replace
  a dose calculation or gamma analysis.
- 24 brain patients, 2 mm voxels (block mean, which smooths both images), rigidly registered pairs (residual
  misregistration counts as error). "Field of view" means the mask bounding box plus a 4-voxel margin, and the
  provided body masks include air (gaps, cavities), so even in-mask MAE depends on the mask definition.
- The per-centre linear baseline uses the centre label at test time; the other methods do not.
  The "uncertainty" comes from a bootstrap ensemble of gradient-boosting models, not from diffusion sampling.
- Head-and-neck/dental CBCT was not evaluated: the public SynthRAD2025 head-and-neck data carry a
  challenge-only licence for part of the data, so they were not used.

## Intended use

Research and teaching on how sCT results are reported and compared. Not for clinical decisions, treatment
planning or any individual patient.

## How to cite

Software DOI [10.5281/zenodo.25165287](https://doi.org/10.5281/zenodo.25165287) (v1.0.0; all versions [10.5281/zenodo.25165286](https://doi.org/10.5281/zenodo.25165286)); see `CITATION.cff`. Please also cite the review that motivated this work and the dataset:

- Altalib A, Li C, Perelli A. Conditional Diffusion Models for CT Image Synthesis from CBCT: A Systematic Review.
  Tomography 2026;12(5):64. doi:10.3390/tomography12050064
- Thummerer A, et al. SynthRAD2023 Grand Challenge dataset: Generating synthetic CT for radiotherapy.
  Med Phys 2023;50(7):4664-4674. doi:10.1002/mp.16529

## Acknowledgement

Built independently by Hossein Boustani Hezarani (Decadentry) after reading the review by Altalib, Li and
Perelli; no code from the reviewed studies was used. SynthRAD2023 data were provided by the SynthRAD2023
organisers under CC BY-NC 4.0. MIT licence (code only).
