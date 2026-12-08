"""
Reference Baseline Submission for MFX-NP-15 (v2, common physical unit N_b):
  Block-Consistent Brown-Miller Maximum-Damage-Plane + ASTM E1049 4-Point Rainflow
  (BM-max + Rainflow), calibrated strictly per alloy on Uniaxial (U) + Pure-Torsion (T) only.

Counts every closed shear subcycle on each candidate 3D critical plane over the supplied
241-point periodic loading block and accumulates Palmgren-Miner damage per block to predict
log10(N_b) directly, with exact invariance under cyclic shift, time reversal, shear sign-flip,
and zero-mean load inversion.
"""

import math
import os
import sys
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_fatemi_socie import _make_plane_basis
from baseline_bm_max import _extract_planes

# Even-symmetric 3D hemisphere grid (18 azimuth x 10 elevation -> 163 planes)
_N_SUB, _T1_SUB, _T2_SUB = _make_plane_basis(18, 10)
_NX2 = _N_SUB[:, 0:1] ** 2
_NYZ2 = _N_SUB[:, 1:2] ** 2 + _N_SUB[:, 2:3] ** 2
_NXNY = _N_SUB[:, 0:1] * _N_SUB[:, 1:2]

_A1_X = 2.0 * (_T1_SUB[:, 0] * _N_SUB[:, 0])
_A1_NU = -2.0 * (_T1_SUB[:, 1] * _N_SUB[:, 1] + _T1_SUB[:, 2] * _N_SUB[:, 2])
_B1 = _T1_SUB[:, 0] * _N_SUB[:, 1] + _T1_SUB[:, 1] * _N_SUB[:, 0]

_A2_X = 2.0 * (_T2_SUB[:, 0] * _N_SUB[:, 0])
_A2_NU = -2.0 * (_T2_SUB[:, 1] * _N_SUB[:, 1] + _T2_SUB[:, 2] * _N_SUB[:, 2])
_B2 = _T2_SUB[:, 0] * _N_SUB[:, 1] + _T2_SUB[:, 1] * _N_SUB[:, 0]

_ANG12 = np.linspace(0.0, np.pi, 12, endpoint=False)
_CA12 = np.cos(_ANG12)[:, None]
_SA12 = np.sin(_ANG12)[:, None]


def _rainflow_periodic_1d(sig):
    """ASTM E1049 4-point rainflow on a closed periodic 1D sequence (vectorized turning points)."""
    s = np.asarray(sig, dtype=np.float64)
    if len(s) > 2 and abs(s[0] - s[-1]) < 1e-12:
        s = s[:-1]
    n = len(s)
    if n < 3:
        return []
    # Rotate to global maximum so the largest closed excursion wraps cleanly
    imax = int(np.argmax(s))
    s = np.concatenate((s[imax:], s[:imax], s[imax : imax + 1]))

    # Vectorized turning-point extraction (removing flat plateaus first)
    diffs = np.diff(s)
    keep = np.abs(diffs) > 1e-13
    if not np.any(keep):
        return []
    idx_nz = np.concatenate(([0], np.nonzero(keep)[0] + 1))
    s_nz = s[idx_nz]
    if len(s_nz) < 3:
        return [(0.5 * abs(float(s_nz[-1] - s_nz[0])), 0.5)]
    d_nz = np.diff(s_nz)
    turn_mask = (d_nz[:-1] * d_nz[1:]) < 0.0
    tp = np.concatenate(([s_nz[0]], s_nz[1:-1][turn_mask], [s_nz[-1]]))

    stack = []
    cycs = []
    for x in tp.tolist():
        stack.append(x)
        while len(stack) >= 4:
            r0 = abs(stack[-3] - stack[-4])
            r1 = abs(stack[-2] - stack[-3])
            r2 = abs(stack[-1] - stack[-2])
            if r1 <= r0 + 1e-14 and r1 <= r2 + 1e-14:
                cycs.append((0.5 * r1, 1.0))
                stack.pop(-2)
                stack.pop(-2)
            else:
                break
    for i in range(len(stack) - 1):
        cycs.append((0.5 * abs(stack[i + 1] - stack[i]), 0.5))
    return cycs


def _block_damage_on_signal(g_sig, en_amp, S_opt, a_opt, b_opt):
    """Symmetrized rainflow damage (exact under sign-flip g -> -g and time reversal)."""
    def _dmg(sig):
        cycs = _rainflow_periodic_1d(sig)
        if not cycs:
            return 1e-15
        g_max_a = max((a for a, _ in cycs), default=1e-12)
        if g_max_a < 1e-12:
            return 1e-15
        inv_gmax = 1.0 / g_max_a
        D = 0.0
        for ga_c, cnt in cycs:
            if ga_c < 1e-10:
                continue
            d_c = max(ga_c + S_opt * en_amp * (ga_c * inv_gmax), 1e-12)
            D += cnt / (10.0 ** (a_opt + b_opt * math.log10(d_c)))
        return max(D, 1e-15)

    return 0.5 * (_dmg(g_sig) + _dmg(-g_sig))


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
            # Exact tie-break across equal-range shear directions on this plane
            tied = np.nonzero(rngs >= rmax * (1.0 - 1e-9))[0]
            en_a = float(en_amps[pi])
            for ai in tied:
                D_p = _block_damage_on_signal(gp[ai], en_a, S_opt, a_opt, b_opt)
                if D_p > max_D:
                    max_D = D_p
        out.append(float(-math.log10(max_D)))
    return out
