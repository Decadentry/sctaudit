### Cohort and CBCT scale per centre (E0)

| Centre | n | CBCT scanner (kVp) | median CBCT value where CT is 0-80 HU (min-max over patients) |
|---|---|---|---|
| A | 8 | ELEKTA Elekta XVI (100) | 1212 (1056 to 1293) |
| B | 8 | IBA Proteus 235 - P+ (80) | -322 (-342 to -203) |
| C | 8 | not recorded (120) | -25 (-70 to 7) |

Raw CBCT values are on different scales at each centre (centre A is not in HU at all).

### Baselines, pooled 3-fold CV, convention C0 (E2, E3)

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

### Same predictions, nine conventions (E1)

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

### Error fields with equal MAE (E4)

Fields scaled to a mean absolute error of 40 HU inside the body mask, added to each reference CT (24 patients), then scored with C0 (the [-1024, 3000] HU clip lowers some MAEs slightly). Smoothing sigma in mm at the 2 mm voxel size. Bone scaling concentrates the whole error in bone voxels, so its bone-band MAE is large.

| Error field | MAE (HU) | MAE in bone (HU) | PSNR (dB) | SSIM | RPL mean abs error (%) | rays within 2% |
|---|---|---|---|---|---|---|
| iid noise | 38.1 | 40 | 38.47 | 0.945 | 0.50 (0.46-0.53) | 98% |
| smooth, sigma 10 mm | 38.1 | 40 | 38.43 | 0.884 | 1.73 (1.66-1.82) | 67% |
| smooth, sigma 30 mm | 37.8 | 39 | 38.54 | 0.890 | 2.60 (2.46-2.76) | 49% |
| constant offset | 40.0 | 40 | 40.05 | 0.914 | 3.95 (3.69-4.23) | 0% |
| bone scaling | 39.9 | 357 | 29.24 | 0.945 | 2.71 (2.49-2.94) | 52% |

### Unseen centre: leave-one-centre-out (E2)

Mean MAE in HU (RPL mean abs error %) for the 8 patients of the held-out centre; in brackets after the slash: mean MAE of the same patients in pooled CV (centre seen in training). Identity has no training, so its values do not change. 8 patients per cell, no CIs.

| Method | A | B | C |
|---|---|---|---|
| identity (raw CBCT) | 1151 (99.9%) / 1151 | 273 (28.1%) / 273 | 160 (10.2%) / 160 |
| linear, pooled | 1278 (108.0%) / 472 | 519 (45.7%) / 429 | 384 (22.8%) / 356 |
| quantile mapping | 211 (21.6%) / 189 | 224 (22.1%) / 167 | 209 (13.1%) / 208 |
| GBM, raw intensities | 910 (82.1%) / 89 | 225 (10.3%) / 71 | 379 (28.7%) / 182 |
| GBM, normalised | 124 (10.1%) / 88 | 400 (35.7%) / 82 | 147 (7.6%) / 160 |

### CBCT offset and gain on test patients (E5, n = 6, pooled-CV models)

Quantile mapping and normalised GBM map each CBCT through its own percentiles, so they are unchanged by an offset or gain by construction. No CIs (n = 6).

| Method | none | +100 offset | x1.1 gain |
|---|---|---|---|
| linear, pooled | 404 HU (27.7%) | 402 HU (26.0%) | 411 HU (29.4%) |
| linear, per centre | 162 HU (6.7%) | 188 HU (10.3%) | 178 HU (9.3%) |
| quantile mapping | 189 HU (12.6%) | 189 HU (12.6%) | 189 HU (12.6%) |
| GBM, raw intensities | 120 HU (5.3%) | 150 HU (8.2%) | 137 HU (6.5%) |
| GBM, normalised | 125 HU (6.2%) | 125 HU (6.2%) | 125 HU (6.2%) |

### Ensemble uncertainty vs error (E6)

Voxel SD of the 3-member GBM ensemble (bootstrap over training patients, 150 boosting iterations) vs absolute error: mean of the per-patient voxel-level Spearman correlations 0.63 (0.60-0.66) (CI over patients). MAE of all voxels 113.2 HU; after discarding the 20% most uncertain voxels 81.8 HU; after discarding the 20% largest errors (oracle) 51.5 HU.

