# MFX-NP-15 (v2): Non-Proportional Multiaxial Fatigue Life Prediction from Uniaxial & Pure-Torsion Calibration Only

Deterministic open-data benchmark and process-isolated pure-stdlib verifier (`check.py`) for multiaxial strain-controlled fatigue life prediction across **15 metallic alloys** spanning FCC austenitic steels, FCC aluminum/brass, BCC carbon/structural steels, and HCP titanium/magnesium alloys — calibrated **strictly per alloy on uniaxial (`U`) and pure-torsion (`T`) tests only**, with an explicit **8-alloy Public Development / 7-alloy Independent Private-Label Holdout** partition and freeze-before-validation protocol.

## Audited Open Dataset (`CC BY 4.0`)

Derived deterministically from **Chen, S., Bai, Y., Zhou, X., & Yang, A. (2024)**, *A deep learning dataset for metal multiaxial fatigue life prediction* (Materials Cloud Archive [`10.24435/materialscloud:ad-xk`](https://archive.materialscloud.org/doi/10.24435/materialscloud:ad-xk), *Scientific Data* 11, 1027, `10.1038/s41597-024-03862-4`, `CC BY 4.0`).

- **Upstream ZIP SHA-256:** `f657869967484e112989d7875493b85f0ffef8711a4b4d539c6b0903857b2dc9`
- **Common physical life unit ($N_b$):** All targets are converted from their documented source study units (reversals $2N_{\exp}$ / $2\min(N_a, N_t)$ / $2N_a$ / $2N_t$ vs. cycles/blocks $N_f$) to a single physical quantity: **$N_b$ = complete repetitions of the supplied 241-point periodic loading block to failure** (target $\log_{10} N_b$; **0** censored runouts).
- **Paired sampling grid & engineering shear units:** Every kept specimen is a strictly jointly closed 241-point history $(\varepsilon_{xx}(t_k), \gamma_{xy}(t_k))$ on uniform normalized block phase $t_k/T = k/240$ ($k = 0,\dots,240$, $|\Delta\varepsilon|,|\Delta\gamma| \le 10^{-12}$), where $\varepsilon_{xx}$ is dimensionless axial strain and $\gamma_{xy} = 2\varepsilon_{xy}$ is engineering shear strain (rad).
- **Reconciliations & exclusions (`data/audit_manifest.json`):**
  - **2 individually reconciled upstream defects:** `HRB335-0.00693.csv` (upstream bit-for-bit duplicate of 90° circular `HRB335-90-0.004-00693.csv`; reconciled to published pure-torsion $\varepsilon=0, \gamma=0.00693\sin(2\pi k/240)$, $N_f=3{,}327$ cycles per Huang, Qin & Liang 2026 *Buildings* 16(3), 671 / Gang 2015, reassigned `NP -> T`) and `45mild-0.008-0.00693-11.csv` (1-sample shear shift repaired to restore exact closure).
  - **58 excluded upstream files + 1 excluded alloy (`1Cr18Ni9T`, 14 specimens):** 3 decimal typos (`10x–28x`), 19 `CuZn37-NPR3/NPR4` $\pi/2$-scaled waveforms, 9 `CuZn37-NPR2` & 7 `PA38-T6-ASN5` frequency-inverted files, 3 non-closed/discontinuous histories (`S45C-AAT03`, `S460N-g-*`), 3 static-axial-preload torsion tests (`S460N-m-*`), 9 variable-amplitude blocks mixed into constant-amplitude `U`/`T`/`P` splits (`S45C-AVAR/TVAR/PVAR02`), and 5 amplitude/phase transcription errors. Minimum calibration $R^2 \ge 0.853$ (median $0.978$) across all 30 `U`/`T` curves.

### Frozen Disjoint Alloy Partition (`589` Audited Specimens)

| Partition | Alloys (`15` total) | Specimens | `U` / `T` (Cal) | `P` (Control) | `NP` Target (`sync` / `async` / `block_va`) | Bundle SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Public Dev** (`data/mfx_dev_v2.json.gz`, WITH labels) | `45mild`, `AZ61A`, `E235`, `PA38`, `S45C`, `S460N`, `X5CrNi`, `q235b` (`8`) | 343 | 52 / 52 (`104`) | 53 | **186** (`85` / `94` / `7`) | `c10388e2a274d1c2...f1fab8d` |
| **Independent Holdout** (`data/mfx_holdout_inputs_v2.json.gz`, **NO test labels**) | `1045HR`, `AISI 316L`, `AZ31B`, `CuZn37`, `E355`, `HRB335`, `TC4` (`7`) | 246 | 48 / 46 (`94`) | 45 | **107** (`62` / `45` / `0`) | `91f03172089c1b6f...007eba` |
| **Total** | **15 alloys** (all 4 crystal classes + sync & async in both splits) | **589** | **100 / 98 (`198`)** | **98** | **293** (`147` / `139` / `7`) | Private labels commit: `c1ff6b4bca873783...18915e3` |

## Allowed Data, Freeze-Before-Validation & Process Isolation

1. **Allowed training & model selection:** Solvers may use general continuum/constitutive physics, published external literature priors, and the **8-alloy Public Development split (`mfx_dev_v2.json.gz`)** for architecture/hyperparameter selection. Solvers must **NOT** train or tune on any multiaxial test labels from the 7 Holdout alloys (and must not hard-code alloy-lookup tables). At inference time, `predict_alloy(alloy_meta, cal_records, test_paths)` receives only anonymous monotonic constants `(E_GPa, TS_MPa, YS_MPa, nu)` and that single alloy's `U+T` calibration curves.
2. **Freeze-before-validation & isolated scoring:** Before official validation on the 7-alloy Independent Holdout, a solver file is frozen by its SHA-256 digest (`--expected-solver-sha256`). `check.py` never imports the submission into the scorer process: each alloy runs in a fresh isolated child subprocess (`python -E -P`) inside an empty temporary working directory with a stripped environment, exchanging only anonymous inputs and float predictions via JSON stdin/stdout. Private holdout labels never cross the process boundary.

## Quick Start

`check.py` requires **only Python 3.10+ standard library** (zero third-party dependencies):

```bash
python check.py --selftest
python -m unittest discover -s tests -v
```

Evaluate a frozen submission locally on Public Dev (scored) and run a blind dry-run on Holdout inputs (invariance + predictions export, no private labels needed):

```bash
python check.py submissions/baseline_bm_rainflow.py --split dev --json-out verdict_dev.json
python check.py submissions/baseline_bm_rainflow.py --split holdout --predictions-out holdout_preds.json
```

Official isolated scoring on Holdout (run by the maintainer with the private labels bundle outside the repository):

```bash
python check.py submissions/baseline_bm_rainflow.py --split holdout \
  --labels /path/to/private/mfx_holdout_labels_v2.json.gz \
  --expected-solver-sha256 <frozen_sha256> \
  --json-out verdict_holdout.json
```

To rebuild `data/mfx_dev_v2.json.gz`, `data/mfx_holdout_inputs_v2.json.gz`, and `data/audit_manifest.json` from the upstream Materials Cloud archive:

```bash
python data/build_audited_dataset.py
```

## Pinned Reference Solvers (`MFX-NP-15 v2`, Common Unit $\log_{10} N_b$)

All 6 runnable reference solvers in `submissions/` were executed through the isolated subprocess verifier (`results/verdict_*_{dev,holdout}.json`) with exact invariance residuals $\le 2.1\times 10^{-12}$.

### Independent Holdout Split (`7` alloys, `n_P = 45`, `n_NP = 107` [`62 sync`, `45 async`])

| Reference Solver | Calibration / Tuning | `P` RMSE (F2) | **`NP` RMSE** | Macro NP | `NP` Bias | `NP` F2 / F3 | Sync / Async | Worst Alloy | All 6 Gates |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `baseline_von_mises.py` | U+T only (0 NP params) | **0.2076** (86.7 %) | 0.7956 | 0.7202 | +0.7347 | 7.5 % / 20.6 % | 0.7314 / 0.8764 | `CuZn37` (0.935) | PASS |
| `baseline_shang_wang.py` | U+T only (0 NP params) | 0.2310 (82.2 %) | 0.4580 | 0.4309 | +0.3020 | 39.3 % / 68.2 % | 0.4477 / 0.4719 | `AISI 316L` (0.723) | PASS |
| `baseline_fatemi_socie.py` | U+T only (single-cycle) | 0.2437 (84.4 %) | 0.4515 | 0.3730 | +0.2898 | 42.1 % / 73.8 % | 0.3558 / 0.5571 | `E355` (0.584) | PASS |
| `baseline_bm_max.py` | U+T only (single-cycle) | 0.2276 (84.4 %) | 0.4212 | 0.3645 | +0.3215 | 47.7 % / 75.7 % | 0.3552 / 0.4980 | `E355` (0.508) | PASS |
| **`baseline_bm_rainflow.py`** | **U+T only (0 NP params, block RF)** | 0.2245 (84.4 %) | **0.3436** | 0.3361 | +0.2460 | 57.9 % / 86.0 % | 0.3554 / 0.3268 | `HRB335` (0.504) | **PASS** |
| **`baseline_itoh_bm_rainflow.py`** | **U+T + Dev-tuned $\alpha=0.15$ (1 param)** | 0.2245 (84.4 %) | **0.2651** | **0.2687** | +0.0888 | **75.7 %** / **91.6 %** | 0.2792 / 0.2444 | `HRB335` (0.396) | **PASS** |

### Public Development Split (`8` alloys, `n_P = 53`, `n_NP = 186` [`85 sync`, `94 async`, `7 block_va`])

| Reference Solver | `P` RMSE (F2) | **`NP` RMSE** | Macro NP | `NP` Bias | `NP` F2 / F3 | Sync / Async / VA | Worst Alloy | All 6 Gates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `baseline_von_mises.py` | **0.2291** (86.8 %) | 0.7410 | 0.6611 | +0.6722 | 11.3 % / 25.3 % | 0.6474 / 0.8239 / 0.6190 | `X5CrNi` (0.943) | PASS |
| `baseline_shang_wang.py` | 0.2436 (86.8 %) | 0.4187 | 0.3820 | +0.2779 | 46.2 % / 71.0 % | 0.3758 / 0.4521 / 0.4457 | `X5CrNi` (0.528) | PASS |
| `baseline_bm_max.py` | 0.2659 (84.9 %) | 0.3789 | 0.3413 | +0.2653 | 51.6 % / 78.0 % | 0.3401 / 0.4145 / 0.3235 | `E235` (0.514) | PASS |
| `baseline_fatemi_socie.py` | 0.2970 (73.6 %) | 0.3476 | 0.3069 | +0.1613 | 58.6 % / 82.3 % | 0.3103 / 0.3847 / 0.2305 | `E235` (0.490) | FAIL (`P>0.27`) |
| `baseline_bm_rainflow.py` | 0.2540 (84.9 %) | 0.3330 | 0.3114 | +0.1786 | 57.5 % / 82.8 % | 0.3405 / 0.3323 / 0.2364 | `E235` (0.434) | PASS |
| **`baseline_itoh_bm_rainflow.py`** | 0.2580 (81.1 %) | **0.2963** | **0.2973** | +0.0414 | **64.0 %** / **91.9 %** | 0.3010 / 0.2985 / 0.1887 | `AZ61A` (0.384) | PASS |

## Milestone Thresholds (Independent Holdout, All 6 Gates Passing)

- **(a) First contribution:** $\mathrm{RMSE}_{\mathrm{NP}} \le 0.2450$, $\mathrm{RMSE}_{\mathrm{P}} \le 0.2700$, $\mathrm{F2}_{\mathrm{NP}} \ge 78.0\%$, $|\mathrm{bias}_{\mathrm{NP}}| \le 0.0600$, worst-alloy $\mathrm{RMSE}_{\mathrm{NP}} \le 0.3500$ (beats Dev-tuned `Itoh+BM-RF` `0.2651` by $\ge 7.6\%$, beats even oracle-tuned constant-$\alpha$ Itoh `0.2588`, and beats zero-NP-parameter `BM-RF` `0.3436` by $\ge 28.7\%$).
- **(b) Strong progress:** $\mathrm{RMSE}_{\mathrm{NP}} \le 0.2280$, $\mathrm{RMSE}_{\mathrm{P}} \le 0.2450$, $\mathrm{F2}_{\mathrm{NP}} \ge 82.0\%$, $\mathrm{F3}_{\mathrm{NP}} \ge 93.0\%$, $|\mathrm{bias}_{\mathrm{NP}}| \le 0.0400$, worst-alloy $\mathrm{RMSE}_{\mathrm{NP}} \le 0.3100$.
- **(c) Proportional parity (target resolution):** $\mathrm{RMSE}_{\mathrm{NP}} \le 0.2100$, $\mathrm{RMSE}_{\mathrm{P}} \le 0.2200$, $\mathrm{F2}_{\mathrm{NP}} \ge 85.0\%$, $\mathrm{F3}_{\mathrm{NP}} \ge 95.0\%$, $|\mathrm{bias}_{\mathrm{NP}}| \le 0.0300$, worst-alloy $\mathrm{RMSE}_{\mathrm{NP}} \le 0.2700$ (matching the Holdout proportional transfer floor `0.2076` of `von Mises U+T`).
