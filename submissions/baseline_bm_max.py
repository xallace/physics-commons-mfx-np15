"""
Reference Baseline Submission for MFX-NP-15:
  Brown-Miller Maximum-Damage-Plane Criterion (BM-max),
  calibrated strictly per alloy on Uniaxial (U) + Pure-Torsion (T) data only.
"""

import math
import os
import sys
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_fatemi_socie import _N_VEC, _plane_shear_amps_fast

_NX2 = _N_VEC[:, 0:1] ** 2
_NYZ2 = _N_VEC[:, 1:2] ** 2 + _N_VEC[:, 2:3] ** 2
_NXNY = _N_VEC[:, 0:1] * _N_VEC[:, 1:2]


def _extract_planes(eps_list, gam_list, meta):
    eps = np.asarray(eps_list, dtype=np.float64)
    gam = np.asarray(gam_list, dtype=np.float64)
    if len(eps) > 2 and abs(eps[0] - eps[-1]) < 1e-12 and abs(gam[0] - gam[-1]) < 1e-12:
        eps = eps[:-1]
        gam = gam[:-1]

    E_MPa = meta["E_GPa"] * 1000.0
    nu = meta["nu"]
    YS = meta["YS_MPa"]
    ea = 0.5 * (float(eps.max()) - float(eps.min()))
    ga = 0.5 * (float(gam.max()) - float(gam.min()))
    eq = math.hypot(ea, ga / math.sqrt(3.0))
    ey = YS / E_MPa
    nu_eff = nu if eq <= ey else (nu * ey + 0.5 * (eq - ey)) / eq

    gam_amp_p = _plane_shear_amps_fast(eps, gam, nu_eff)
    en = (_NX2 - nu_eff * _NYZ2) * eps[None, :] + _NXNY * gam[None, :]
    en_amp_p = 0.5 * (en.max(axis=1) - en.min(axis=1))
    return gam_amp_p, en_amp_p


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

    out = []
    for p in test_paths:
        ga, ena = _extract_planes(p["eps"], p["gam"], alloy_meta)
        d = max(float(np.max(ga + S_opt * ena)), 1e-12)
        out.append(float(a_opt + b_opt * math.log10(d)))
    return out
