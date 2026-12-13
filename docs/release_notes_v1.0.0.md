sctaudit v1.0.0 - first public release.

Python library and CLI for standardised evaluation of CBCT-to-CT synthetic CT, following the reporting gaps described by Altalib, Li and Perelli (Tomography 2026; doi:10.3390/tomography12050064).

- MAE, mean error, PSNR and SSIM under nine named conventions (region, HU window, PSNR peak, SSIM scaling/mode/region), HU-band MAE.
- Radiological path length (RPL) proxy: HU -> relative electron density (illustrative or user curve), per-ray errors.
- Error fields with equal MAE, ensemble uncertainty vs error, patient-level bootstrap CIs, a report card that prints the convention.
- CPU baselines and pre-specified experiments on 24 SynthRAD2023 brain CBCT/CT pairs (data fetched by script, CC BY-NC 4.0, not redistributed); 4-page technical note attached.

Research and education use only; not a medical device. Independent work, not endorsed by the review's authors.
