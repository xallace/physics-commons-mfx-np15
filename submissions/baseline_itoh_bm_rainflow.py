"""
Reference Baseline Submission for MFX-NP-15 (v2, common physical unit N_b):
  Dev-Tuned Universal Itoh (1995) Non-Proportional Factor (alpha = 0.15) +
  Block-Consistent Brown-Miller Maximum-Damage-Plane + ASTM E1049 Rainflow.

Model-selection provenance (strict freeze-before-validation protocol):
  The single universal non-proportional hardening constant alpha = 0.15 was
  selected strictly on the 8-alloy Public Development split (mfx_dev_v2.json.gz,
  minimizing Dev NP RMSE at 0.2963), then frozen before blind validation on the
  7-alloy Independent Holdout split. All other parameters (S_opt, a_opt, b_opt)
  are calibrated per alloy strictly from that alloy's U + T cal_records.
"""

import math
import os
import sys
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_bm_max import _extract_planes
from baseline_bm_rainflow import (
    _A1_NU,
    _A1_X,
    _A2_NU,
    _A2_X,
    _B1,
    _B2,
    _CA12,
    _N_SUB,
    _NX2,
    _NXNY,
    _NYZ2,
    _SA12,
    _block_damage_on_signal,
)

# Single global scalar selected strictly on Public Dev (8 alloys), then frozen
ALPHA_ITOH_DEV_TUNED = 0.15


def _itoh_fnp(eps, gam):
    """Tie-safe Itoh (1995) path non-proportionality factor f_NP in [0, 1].

    Exact invariance under cyclic shift, time reversal, shear sign-flip, and
    full sign inversion; equals 0.0 on uniaxial, pure-torsion, and proportional
    paths and 1.0 on equal-equivalent-amplitude 90-degree circular paths.
    """
    e = np.asarray(eps[:-1], dtype=np.float64)
    g = np.asarray(gam[:-1], dtype=np.float64)
    x = e
    y = g / math.sqrt(3.0)
    r = np.hypot(x, y)
    rmax = float(r.max())
    if rmax < 1e-12:
        return 0.0
    tied = np.nonzero(r >= rmax * (1.0 - 1e-9))[0]
    vals = []
    for imax in tied:
        ux = x[imax] / rmax
        uy = y[imax] / rmax
        cross = np.abs(x * uy - y * ux)
        vals.append(float((math.pi / 2.0) * np.mean(cross) / rmax))
    return float(np.mean(vals))


def predict_alloy(alloy_meta, cal_records, test_paths):
    cal_p = [_extract_planes(r["eps"], r["gam"], alloy_meta) for r in cal_records]
    y_cal = np.array([r.get("log10_nb", r.get("log10_nf")) for r in cal_records], dtype=np.float64)

    def fit_sse(S):
        d = np.array([float(np.max(ga + S * ena)) for ga, ena in cal_p], dtype=np.float64)
        x = np.log10(np.maximum(d, 1e-12))
        b, a = np.polyfit(x, y_cal, 1)
        if b > -0.2:
            b = -0.2
        return float(np.sum((a + b * x - y_cal) ** 2))

    res = minimize_scalar(fit_sse, bounds=(0.0, 3.0), method="bounded")
    S_opt = float(res.x)
    d_cal = np.array([float(np.max(ga + S_opt * ena)) for ga, ena in cal_p], dtype=np.float64)
    b_opt, a_opt = np.polyfit(np.log10(np.maximum(d_cal, 1e-12)), y_cal, 1)
    if b_opt > -0.2:
        b_opt = -0.2

    E_MPa = alloy_meta["E_GPa"] * 1000.0
    nu = alloy_meta["nu"]
    YS = alloy_meta["YS_MPa"]
    ey = YS / E_MPa

    out = []
    for p in test_paths:
        eps = np.asarray(p["eps"], dtype=np.float64)
        gam = np.asarray(p["gam"], dtype=np.float64)
        ea = 0.5 * (float(eps.max()) - float(eps.min()))
        ga = 0.5 * (float(gam.max()) - float(gam.min()))
        eq = math.hypot(ea, ga / math.sqrt(3.0))
        nu_eff = nu if eq <= ey else (nu * ey + 0.5 * (eq - ey)) / eq

        a1 = _A1_X + nu_eff * _A1_NU
        a2 = _A2_X + nu_eff * _A2_NU
        en_all = (_NX2 - nu_eff * _NYZ2) * eps[None, :] + _NXNY * gam[None, :]
        en_amps = 0.5 * (en_all.max(axis=1) - en_all.min(axis=1))
        g1 = a1[:, None] * eps[None, :] + _B1[:, None] * gam[None, :]
        g2 = a2[:, None] * eps[None, :] + _B2[:, None] * gam[None, :]

        max_D = 1e-15
        for pi in range(len(_N_SUB)):
            gp = _CA12 * g1[pi : pi + 1, :] + _SA12 * g2[pi : pi + 1, :]
            rngs = gp.max(axis=1) - gp.min(axis=1)
            rmax = float(rngs.max())
            if rmax < 1e-12:
                continue
            tied = np.nonzero(rngs >= rmax * (1.0 - 1e-9))[0]
            en_a = float(en_amps[pi])
            for ai in tied:
                D_p = _block_damage_on_signal(gp[ai], en_a, S_opt, a_opt, b_opt)
                if D_p > max_D:
                    max_D = D_p

        y_bm_rf = -math.log10(max_D)
        fnp = _itoh_fnp(eps, gam)
        y_pred = y_bm_rf + float(b_opt) * math.log10(1.0 + ALPHA_ITOH_DEV_TUNED * fnp)
        out.append(float(y_pred))
    return out
