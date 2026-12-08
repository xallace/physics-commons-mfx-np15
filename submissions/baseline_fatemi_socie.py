"""
Reference Baseline Submission for MFX-NP-15:
  Fatemi-Socie Critical-Plane Criterion (J2 Ramberg-Osgood Stress Estimate),
  calibrated strictly per alloy on Uniaxial (U) + Pure-Torsion (T) data only.

Uses the exact 2D support-function factorization of linear projections of (eps(t), gam(t))
onto all 649 3D hemisphere planes (runs the full 15-alloy benchmark + 150 probes in ~2 s).
"""

import math
import numpy as np
from scipy.optimize import minimize_scalar


def _make_plane_basis(n_theta=36, n_phi=19):
    thetas = np.linspace(0.0, np.pi, n_theta, endpoint=False)
    phis = np.linspace(0.0, 0.5 * np.pi, n_phi)
    normals, t1s, t2s = [], [], []
    for phi in phis:
        sp, cp = math.sin(phi), math.cos(phi)
        th_list = [0.0] if sp < 1e-9 else thetas
        for th in th_list:
            ct, st = math.cos(th), math.sin(th)
            n = np.array([sp * ct, sp * st, cp], dtype=np.float64)
            ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            u = np.cross(n, ref)
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            normals.append(n)
            t1s.append(u)
            t2s.append(v)
    return np.array(normals), np.array(t1s), np.array(t2s)


_N_VEC, _T1_VEC, _T2_VEC = _make_plane_basis(36, 19)
_NX, _NY, _NZ = _N_VEC[:, 0], _N_VEC[:, 1], _N_VEC[:, 2]
_U1X, _U1Y, _U1Z = _T1_VEC[:, 0], _T1_VEC[:, 1], _T1_VEC[:, 2]
_U2X, _U2Y, _U2Z = _T2_VEC[:, 0], _T2_VEC[:, 1], _T2_VEC[:, 2]

_ALPHAS = np.linspace(0.0, np.pi, 72, endpoint=False)[None, :]  # (1, 72)
_COS_A = np.cos(_ALPHAS)
_SIN_A = np.sin(_ALPHAS)

_N_BETA = 360
_BETAS = np.linspace(0.0, np.pi, _N_BETA, endpoint=False)
_COS_B = np.cos(_BETAS)[:, None]  # (360, 1)
_SIN_B = np.sin(_BETAS)[:, None]  # (360, 1)

# Precomputed plane coefficients independent of nu_eff
_A1_X = 2.0 * (_U1X * _NX)
_A1_NU = -2.0 * (_U1Y * _NY + _U1Z * _NZ)
_A2_X = 2.0 * (_U2X * _NX)
_A2_NU = -2.0 * (_U2Y * _NY + _U2Z * _NZ)
_B1 = _U1X * _NY + _U1Y * _NX
_B2 = _U2X * _NY + _U2Y * _NX
_CY_PA = _B1[:, None] * _COS_A + _B2[:, None] * _SIN_A  # (P, 72)


def _plane_shear_amps_fast(eps, gam, nu_eff):
    """Exact 2D shear-path diameter on all 649 planes via support-function factorization."""
    # Step 1: 1D directional width W(beta) of (eps(t), gam(t)) for 360 angles in [0, pi)
    proj_b = _COS_B * eps[None, :] + _SIN_B * gam[None, :]  # (360, T)
    W_b = proj_b.max(axis=1) - proj_b.min(axis=1)           # (360,)

    # Step 2: linear map coefficients (cx, cy) for every (plane p, shear direction alpha)
    a1 = _A1_X + nu_eff * _A1_NU
    a2 = _A2_X + nu_eff * _A2_NU
    cx = a1[:, None] * _COS_A + a2[:, None] * _SIN_A        # (P, 72)
    cy = _CY_PA                                             # (P, 72)
    R = np.hypot(cx, cy)
    beta = np.arctan2(cy, cx) % np.pi
    # Linear interpolation on periodic W_b(beta)
    pos = beta * (_N_BETA / np.pi)
    i0 = np.floor(pos).astype(np.int32) % _N_BETA
    i1 = (i0 + 1) % _N_BETA
    frac = pos - np.floor(pos)
    W_interp = (1.0 - frac) * W_b[i0] + frac * W_b[i1]
    return 0.5 * (R * W_interp).max(axis=1)


def _extract_fs_pair(eps_list, gam_list, meta):
    eps = np.asarray(eps_list, dtype=np.float64)
    gam = np.asarray(gam_list, dtype=np.float64)
    if len(eps) > 2 and abs(eps[0] - eps[-1]) < 1e-12 and abs(gam[0] - gam[-1]) < 1e-12:
        eps = eps[:-1]
        gam = gam[:-1]

    E_MPa = meta["E_GPa"] * 1000.0
    nu = meta["nu"]
    YS = meta["YS_MPa"]
    TS = max(meta["TS_MPa"], YS * 1.05)

    ea = 0.5 * (float(eps.max()) - float(eps.min()))
    ga = 0.5 * (float(gam.max()) - float(gam.min()))
    eq = math.hypot(ea, ga / math.sqrt(3.0))
    ey = YS / E_MPa
    nu_eff = nu if eq <= ey else (nu * ey + 0.5 * (eq - ey)) / eq

    gam_amp_p = _plane_shear_amps_fast(eps, gam, nu_eff)
    gmax = float(gam_amp_p.max())

    # Monotonic-derived J2 Ramberg-Osgood secant stress estimate (zero multiaxial refit)
    n_ro = max(0.05, min(0.35, math.log(TS / YS) / max(math.log(0.10 / ey), 0.5)))
    c_g = math.sqrt(3.0) / (2.0 * (1.0 + nu_eff))
    e_eq_t = np.sqrt(eps * eps + (c_g * gam) ** 2)
    sig_eq_t = np.where(e_eq_t <= ey, E_MPa * e_eq_t, YS * (np.maximum(e_eq_t, ey) / ey) ** n_ro)
    E_sec = np.where(e_eq_t > 1e-12, sig_eq_t / np.maximum(e_eq_t, 1e-12), E_MPa)
    sig_xx = E_sec * eps
    tau_xy = (E_sec / (2.0 * (1.0 + nu_eff))) * gam

    crit_idx = np.where(gam_amp_p >= gmax * (1.0 - 1e-6))[0]
    best_sn = 0.0
    for cp in crit_idx:
        n = _N_VEC[cp]
        sn_t = (n[0] * n[0]) * sig_xx + 2.0 * n[0] * n[1] * tau_xy
        sn_m = float(np.max(sn_t))
        if sn_m > best_sn:
            best_sn = sn_m

    return gmax, max(best_sn, 0.0) / max(YS, 1.0)


def predict_alloy(alloy_meta, cal_records, test_paths):
    cal_pairs = [_extract_fs_pair(r["eps"], r["gam"], alloy_meta) for r in cal_records]
    y_cal = np.array([r.get("log10_nb", r.get("log10_nf")) for r in cal_records], dtype=np.float64)

    def fit_sse(k):
        d = np.array([g * (1.0 + k * sn) for g, sn in cal_pairs], dtype=np.float64)
        x = np.log10(np.maximum(d, 1e-12))
        b, a = np.polyfit(x, y_cal, 1)
        if b > -0.2:
            b = -0.2
        return float(np.sum((a + b * x - y_cal) ** 2))

    res = minimize_scalar(fit_sse, bounds=(0.0, 3.0), method="bounded")
    k_opt = float(res.x)
    d_cal = np.array([g * (1.0 + k_opt * sn) for g, sn in cal_pairs], dtype=np.float64)
    b_opt, a_opt = np.polyfit(np.log10(np.maximum(d_cal, 1e-12)), y_cal, 1)
    if b_opt > -0.2:
        b_opt = -0.2

    out = []
    for p in test_paths:
        g, sn = _extract_fs_pair(p["eps"], p["gam"], alloy_meta)
        d = max(g * (1.0 + k_opt * sn), 1e-12)
        out.append(float(a_opt + b_opt * math.log10(d)))
    return out
