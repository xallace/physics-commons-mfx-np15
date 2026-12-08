# Data License & Attribution

The experimental multiaxial fatigue dataset bundled in `data/mfx_dev_v2.json.gz` and
`data/mfx_holdout_inputs_v2.json.gz` (and audited in `data/audit_manifest.json`) is derived
exclusively from the open-access **CC BY 4.0** dataset:

- **Dataset:** Chen, S., Bai, Y., Zhou, X., & Yang, A. (2024). *A deep learning dataset for
  metal multiaxial fatigue life prediction* (2nd revised edition). Materials Cloud Archive.
  DOI: `10.24435/materialscloud:ad-xk`
  URL: https://archive.materialscloud.org/doi/10.24435/materialscloud:ad-xk
- **Companion Data Descriptor:** Chen, S., Bai, Y., Zhou, X., & Yang, A. (2024). *A deep
  learning dataset for metal multiaxial fatigue life prediction*. Scientific Data, 11, 1027.
  DOI: `10.1038/s41597-024-03862-4`
- **Upstream Archive File:** `A Deep Learning Dataset for Metal Multiaxial Fatigue Life Prediction_2nd_revised.zip`
- **Upstream SHA-256:** `f657869967484e112989d7875493b85f0ffef8711a4b4d539c6b0903857b2dc9`
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
  (https://creativecommons.org/licenses/by/4.0/)

## Modifications & Audit Reconciliation (Revision 1 / v2)

All derived transformations are deterministic, reproducible from the upstream archive via
`data/build_audited_dataset.py`, and logged verbatim in `data/audit_manifest.json`:

1. **Common physical life unit ($N_b$):** Converts heterogeneous upstream life units across the
   15 source studies (`2*N_exp` reversals for `CuZn37`, `2*min(N_a, N_t)` / `2*N_a` / `2*N_t`
   reversals for `E235`, `E355`, `X5CrNi`, and `PA38`, and cycles/blocks `N_f = N_b` for the
   remaining 10 alloys) to a single common physical unit: **$N_b$ = complete repetitions of the
   supplied 241-point periodic loading block to failure**, storing $\log_{10}(N_b)$ alongside
   the exact upstream value and divisor for every specimen. Zero censored runouts occur in the
   589 kept failure records.
2. **Two individually reconciled upstream waveform defects (`repaired_files`):**
   - `HRB335-0.00693.csv`: Upstream CSV was a bit-for-bit duplicate of 90° circular
     `HRB335-90-0.004-00693.csv`, while its target life ($N_f = 3{,}327$ cycles) matches the
     published pure-torsion test ($\varepsilon_a = 0$, $\gamma_a = 0.00693$, sinusoidal,
     replicates $3{,}112/2{,}170/4{,}700$, mean $3{,}327$) in Table 3 & Eq. (1) of Huang, Qin
     & Liang (2026, *Buildings* 16(3), 671, DOI `10.3390/buildings16030671`, citing Gang 2015).
     Reconciled to $\varepsilon_{xx}=0$, $\gamma_{xy}=0.00693\sin(2\pi k/240)$ and reassigned
     `NP -> T`.
   - `45mild-0.008-0.00693-11.csv`: Upstream shear channel was shifted forward by 1 sample with
     duplicated tail `gam[239]=gam[240]` (residual $5.0\times 10^{-11}$ against
     $-0.00693\cos(2\pi(k+1)/240)$). Realigned by 1 sample to restore exact joint closure.
3. **Audited exclusions (`58` files + `1` alloy):**
   - Excludes `1Cr18Ni9T` (14 specimens) for verified shear-strain unit inconsistency.
   - Excludes 58 individually documented upstream files: 3 decimal typos (`10x-28x`), 19
     `CuZn37-NPR3/NPR4` waveforms scaled by $\pi/2$, 9 `CuZn37-NPR2` and 7 `PA38-T6-ASN5`
     frequency-inverted files, 3 non-closed/discontinuous histories (`S45C-AAT03`, `S460N-g-*`),
     3 static-axial-preload torsion tests (`S460N-m-*`), 9 variable-amplitude blocks mixed into
     constant-amplitude `U`/`T`/`P` splits (`S45C-AVAR/TVAR/PVAR02`), and 5 amplitude/phase
     transcription errors (`CuZn37-NPR-*`, `E235-2-1-0-0.0016-0.0028`, `q235b-0.00230-00398`).
4. **Frozen Dev / Holdout split (589 specimens across 15 alloys):**
   - Public Dev (`data/mfx_dev_v2.json.gz`, 8 alloys, 343 specimens, WITH labels):
     `45mild`, `AZ61A`, `E235`, `PA38`, `S45C`, `S460N`, `X5CrNi`, `q235b`.
   - Public Holdout Inputs (`data/mfx_holdout_inputs_v2.json.gz`, 7 alloys, 94 `U+T` calibration
     records + 152 anonymized `P`/`NP` test paths, **NO test labels**):
     `1045HR`, `AISI 316L`, `AZ31B`, `CuZn37`, `E355`, `HRB335`, `TC4`.
   - Private Holdout Labels (`mfx_holdout_labels_v2.json.gz`, **not committed**, SHA-256
     commitment `c1ff6b4bca873783444ea7261842db7563f47333c62feff37d42b01d018915e3`): held
     privately by the benchmark maintainer for isolated scoring via `check.py --split holdout --labels`.

All code in this repository is released under the MIT License unless noted otherwise.
