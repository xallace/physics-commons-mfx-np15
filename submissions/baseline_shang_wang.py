"""
Reference Baseline Submission for MFX-NP-15 (v2):
  Shang-Wang Critical-Plane Equivalent Strain Criterion (U+T calibrated).
"""

import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_bm_max import _extract_planes


def _sw_param(eps_list, gam_list, meta):
    ga, ena = _extract_planes(eps_list, gam_list, meta)
    gmax = float(ga.max())
    crit = np.where(ga >= gmax * (1.0 - 1e-6))[0]
    en_m = float(np.max(ena[crit]))
    return math.sqrt(en_m * en_m + (gmax * gmax) / 3.0)


def predict_alloy(alloy_meta, cal_records, test_paths):
    xc = np.array([math.log10(max(_sw_param(r["eps"], r["gam"], alloy_meta), 1e-12)) for r in cal_records])
    yc = np.array([r.get("log10_nb", r.get("log10_nf")) for r in cal_records], dtype=np.float64)
    b_opt, a_opt = np.polyfit(xc, yc, 1)
    if b_opt > -0.2:
        b_opt = -0.2
    return [
        float(a_opt + b_opt * math.log10(max(_sw_param(p["eps"], p["gam"], alloy_meta), 1e-12)))
        for p in test_paths
    ]
