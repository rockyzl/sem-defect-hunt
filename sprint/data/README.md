# Numerical models

All files needed for inference are included here. The Python dependencies are
pinned in [requirements.txt](../../requirements.txt). After installation the
models load from this directory with NumPy pickle support disabled. The
[manifest](sha256.json) checks file integrity. Run
`python -m unittest discover -s tests -v` from the repository root to check the
archive contents, array types and hashes.

## SciencesLoop models

The team generated calibration standards with the public Virtual SEM simulator
by Diogo Aguiam and Joana Santos at INL. This package includes the derived
profiles and regression parameters. It omits the simulator, training images
and experimental captures. The supplied weights support inference. Rebuilding
the standards requires a separate rendering environment.

| File | Role |
| --- | --- |
| `sciencesloop-speed.npz` | Main wall profiles indexed by radius and angle |
| `sciencesloop-extended.npz` | Extended radius range for small pillars |
| `sciencesloop-edges.npz` | Corner edge regression trained on 1,152 synthetic examples |
| `sciencesloop-angles.npz` | Single-view angle regression with 1,360 feature vectors |
| `profile-0.npz` through `profile-3.npz` | Four radial profile regressors using 3,280 synthetic standards each |

## Reference profiles

The files under [reference/](reference/) derive from the
[PEEKPerformer/semhunt numerical data at revision d2e600b](https://github.com/PEEKPerformer/semhunt/tree/d2e600b310ef1b9c6352482799f297dc0a1a91ad/src/semhunt/solvers/data).
Copyright (c) 2026 PEEKPerformer. The [MIT notice](reference/LICENSE) accompanies
these derivatives. The upstream link identifies the original files if needed
for inspection. The offline demo requires no separate download.

- `cone_bank.npz` retains the radius, angle, distance and profile arrays.
  Missing radial samples in the source table are represented by NaN. The
  interpolator uses finite samples only.
- `cone_server_templates.npz` and `cone_server_templates_1p.npz` contain
  numeric residuals and interpolation grids. Text metadata is excluded.
- `calibration.npz` stores the local linear correction table and four fitted
  kernel models derived from `cone_server_cal_1p.json`. The table represents
  fitted angle, radius and angular bias across 551 standards. The kernel
  regressions use 412 samples after reserving pitch groups where the rounded
  pitch in tens of nanometres has remainder one modulo four. Their features,
  coefficients and support vectors are sufficient for the [transfer
  checks](../reference.py).

The camera fixture renders the team's main profile family. The review compares
those observations against the reference family. The two corrected fits share
a common template bank and their agreement is only a sensitivity check.
