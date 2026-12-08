# Data License & Attribution

The experimental multiaxial fatigue dataset bundled in `data/multiaxial_np_v1.json.gz`
and audited in `data/audit_manifest.json` is derived exclusively from the open-access
**CC BY 4.0** dataset:

- **Dataset:** Chen, J., Bai, X., Zhou, Y., & Yang, L. (2024). *A deep learning dataset for
  metal multiaxial fatigue life prediction* (2nd revised edition). Materials Cloud Archive.
  DOI: `10.24435/materialscloud:ad-xk`
  URL: https://archive.materialscloud.org/doi/10.24435/materialscloud:ad-xk
- **Companion Data Descriptor:** Chen, J., Bai, X., Zhou, Y., & Yang, L. (2024). *A deep
  learning dataset for metal multiaxial fatigue life prediction*. Scientific Data, 11, 1022.
  DOI: `10.1038/s41597-024-03862-4`
- **Upstream Archive File:** `A Deep Learning Dataset for Metal Multiaxial Fatigue Life Prediction_2nd_revised.zip`
- **Upstream SHA-256:** `f657869967484e112989d7875493b85f0ffef8711a4b4d539c6b0903857b2dc9`
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
  (https://creativecommons.org/licenses/by/4.0/)

## Modifications Made

No numerical strain values or fatigue lives were altered from the upstream archive.
The derived bundle `data/multiaxial_np_v1.json.gz` performs strictly deterministic
subsetting and physics-based audit filtering documented in `data/audit_manifest.json`:

1. Restricts to strain-controlled alloys containing at least 3 uniaxial (`U`), 2 pure-torsion
   (`T`), and 3 non-proportional (`NP`) specimens (initially 16 alloys, 661 specimens).
2. Excludes 22 individually audited files with verified upstream transcription or scaling
   errors (3 decimal-point typos by 10x–28x and 19 `CuZn37-NPR3/NPR4` waveforms scaled by
   `pi/2 = 1.5708` relative to their nominal filename amplitudes).
3. Excludes 1 alloy (`1Cr18Ni9T`, 14 specimens) due to verified shear-strain unit
   inconsistency (`gamma_a / eps_a` at `N_f = 10^4` equals `1.234` vs `[1.515, 2.996]` for
   all other 15 alloys, and `sqrt(2)` amplitude scaling on its 4 NP files).

The resulting audited benchmark corpus contains **15 metallic alloys** and **625 specimens**
(`103 U`, `105 T`, `100 P`, `317 NP` [`156` synchronous + `161` asynchronous]).
All code in this repository is released under the MIT License unless noted otherwise.
