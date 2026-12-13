# sctaudit - specification (written before the experiments)

## Problem
Altalib, Li and Perelli (Tomography 2026;12(5):64, doi:10.3390/tomography12050064) reviewed eleven
studies of conditional diffusion models for CBCT-to-CT synthesis. Their main finding is heterogeneity:
studies report different endpoints (MAE, PSNR, SSIM, gamma pass rate) in different settings, so
results cannot be pooled, and they call for standardised reporting, dose-aware validation (HU errors
matter through their spatial distribution, not their global mean), uncertainty quantification and
explicit study of scanner/protocol variability (sections 7, 8.5-8.7 and 9).

## What sctaudit is
A small, tested Python library and CLI that evaluates a synthetic CT against a reference CT with
every convention stated, and adds a dose-relevant proxy. It is not an sCT generator and not a
dose engine. Research and education use only; not a medical device.

1. Metrics with explicit conventions (region, HU clip window, PSNR peak, SSIM scaling, 2D/3D SSIM,
   SSIM averaging region); nine named conventions C0-C8; HU-band MAE (reference-defined bands).
2. Radiological path length (RPL) proxy: HU -> RED (illustrative bilinear default or user CSV),
   line integrals along the two in-plane axes, error per ray (mm, %), share within 1/2/3 %.
3. Controlled error fields at equal MAE (iid, smooth sigma 10/30 mm, constant offset, bone scaling).
4. Ensemble-uncertainty vs error (Spearman, sparsification vs oracle).
5. Patient-level bootstrap CIs; reporting card (markdown/JSON) that prints the convention.
6. CPU reference baselines: identity, global linear, per-patient quantile mapping, gradient boosting
   on local features (raw and per-patient-normalised intensities).

## Data
SynthRAD2023 Task 2 brain training set (Thummerer et al., Zenodo doi:10.5281/zenodo.7260705,
CC BY-NC 4.0): rigidly registered CBCT/CT/mask, three Dutch centres. 8 patients per centre (first IDs),
fetched by scripts/download_synthrad2023.py with HTTP range requests; never redistributed.
(SynthRAD2025, used in the authors' own EqDiff-CT paper, Altalib et al., Med Phys 2026;53(8):e70617, doi:10.1002/mp.70617, carries a challenge-only limited-use licence
for part of the data and is therefore not used.)

## Pre-specified experiments
E0 cohort and CBCT intensity scale per centre. E1 metric values of the same predictions under C0-C8.
E2 baselines, pooled 3-fold CV (patient level, stratified by centre) and leave-one-centre-out.
E3 HU-band MAE and RPL error. E4 error fields at MAE 40 HU on the reference CTs: MAE, PSNR, SSIM, RPL.
E5 CBCT offset (+100) and gain (x1.1) on test patients (2 per centre). E6 3-member bootstrap GBM ensemble.

## Acceptance
Tests pass on Python 3.10-3.12; ruff clean; every number in README/tech note read from results/*.json;
honest framing: baselines are far below published deep-learning results and are only reference points.

## Amendments (before the final run, after a first partial run)
- Volumes averaged to 2 mm voxels (2x2x2 block mean) to fit the CPU budget (a 1 mm run ran out of memory).
- Added the per-centre linear baseline after seeing that raw CBCT scales differ by centre.
- After the independent review: E4 smoothing sigma now converted with the 2 mm voxel size (the first run used
  1 mm by mistake, i.e. 20/60 mm); E4 re-run; reported values are the corrected ones.
