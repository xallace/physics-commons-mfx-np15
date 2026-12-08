# MFX-NP-15: Non-Proportional Multiaxial Fatigue Life Prediction Without Multiaxial Refitting

Deterministic open-data benchmark and pure-stdlib verifier (`check.py`) for multiaxial strain-controlled fatigue life prediction across **15 metallic alloys** spanning FCC austenitic steels, FCC aluminum/brass, BCC carbon/structural steels, and HCP titanium/magnesium alloys — calibrated **strictly on uniaxial + pure-torsion tests only** (zero multiaxial refitting).

## Audited Open Dataset (`CC BY 4.0`)

Derived without altering any numerical values from **Chen, Bai, Zhou & Yang (2024)**, *A deep learning dataset for metal multiaxial fatigue life prediction* (Materials Cloud Archive [`10.24435/materialscloud:ad-xk`](https://archive.materialscloud.org/doi/10.24435/materialscloud:ad-xk), *Scientific Data* 11, 1022, `10.1038/s41597-024-03862-4`, `CC BY 4.0`).

- **Upstream ZIP SHA-256:** `f657869967484e112989d7875493b85f0ffef8711a4b4d539c6b0903857b2dc9`
- **Audited Bundle (`data/multiaxial_np_v1.json.gz`, 558.6 KB) SHA-256:** `37e68757bdc8e7da42416e3139d5a245d58a5151b9a1c7dc7582a8b70002f841`
- **Transparency Audit (`data/audit_manifest.json`):** Excludes 22 individually verified upstream transcription/scaling errors (3 decimal typos 10×–28× and 19 `CuZn37-NPR3/NPR4` waveforms scaled by $\pi/2$) and 1 alloy (`1Cr18Ni9T`, 14 specimens) with inconsistent shear-strain units (`gamma_a/eps_a` at $N_f=10^4$ of `1.234` vs `[1.515, 2.996]` across all 15 kept alloys). Minimum calibration $R^2$ across all 30 uniaxial/torsion curves rises from `0.149` to `0.853`.
- **Corpus Split (`625` specimens across `15` alloys incl. `AISI 316L`):**
  - Calibration ONLY (`208`): `103` Uniaxial (`U`) + `105` Pure Torsion (`T`)
  - Held-out Control (`100`): Proportional multiaxial (`P`)
  - Held-out Target (`317`): **`156` synchronous non-proportional** + **`161` asynchronous multi-frequency non-proportional** (`NP`)

## Quick Start

`check.py` requires **only Python 3.10+ standard library** (zero dependencies):

```bash
python check.py --selftest
python -m unittest discover -s tests
```

Reference critical-plane baselines (require `numpy` + `scipy`):

```bash
python check.py submissions/baseline_fatemi_socie.py
python check.py submissions/baseline_bm_max.py
```

To rebuild `data/multiaxial_np_v1.json.gz` from the upstream Materials Cloud archive from scratch:

```bash
python data/build_audited_dataset.py
```

## Pinned Reference Baselines (Strict U+T Calibration Only)

| Criterion | `P` RMSE (F2) | **`NP` RMSE** | Macro NP | `NP` Bias | `NP` F2 / F3 | Sync / Async | Worst Alloy | P-Gate ($\le 0.270$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| von Mises (`U+T`) | **0.2220** (86.0 %) | 0.6916 | 0.6496 | +0.6076 | 14.2 % / 30.0 % | 0.6885 / 0.6946 | `CuZn37` (0.927) | PASS |
| Tresca max-shear (`T`) | 0.3881 (61.0 %) | 0.8903 | 0.8104 | +0.7881 | 12.0 % / 20.5 % | 0.8275 / 0.9471 | `AISI 316L` (1.308) | FAIL |
| Shang–Wang (std.) | 0.2386 (83.0 %) | 0.5729 | 0.5327 | +0.4032 | 26.5 % / 48.6 % | 0.5482 / 0.5958 | `AISI 316L` (0.814) | PASS |
| Wang–Brown + Rainflow | 0.2689 (78.0 %) | 0.5287 | 0.4230 | -0.1923 | 48.6 % / 67.5 % | 0.3933 / 0.6329 | `X5CrNi` (0.967) | PASS |
| KBM critical plane | 0.2747 (78.0 %) | 0.4546 | 0.3806 | -0.1461 | 53.3 % / 71.9 % | 0.3791 / 0.5174 | `X5CrNi` (0.842) | FAIL |
| Fatemi–Socie (`J2-RO`, exact tie-break) | 0.2553 (83.0 %) | 0.3820 | 0.3503 | +0.1572 | 49.2 % / 78.5 % | 0.3561 / 0.4056 | `S460N` (0.569) | **PASS** |
| **Brown–Miller max-damage (`BM-max`)** | 0.2530 (83.0 %) | **0.3618** | 0.3326 | +0.1887 | 51.4 % / **80.1 %** | 0.3479 / 0.3748 | `HRB335` (0.483) | **PASS** |
| Itoh (universal $\alpha = 0.5$) | 0.3068 (74.0 %) | *0.3545* | *0.3301* | +0.0908 | *54.6 %* / 82.0 % | 0.3265 / 0.3797 | `PA38` (0.474) | FAIL |
