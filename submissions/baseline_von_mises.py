"""
Reference Baseline Submission for MFX-NP-15 (v2):
  von Mises Equivalent Strain Criterion (pure Python stdlib, U+T calibrated).
"""

import math


def predict_alloy(alloy_meta, cal_records, test_paths):
    E = alloy_meta["E_GPa"] * 1000.0
    nu = alloy_meta["nu"]
    YS = alloy_meta["YS_MPa"]

    def vm_amp(eps, gam):
        ea = 0.5 * (max(eps) - min(eps))
        ga = 0.5 * (max(gam) - min(gam))
        eq = math.hypot(ea, ga / math.sqrt(3.0))
        ey = YS / E
        nu_eff = nu if eq <= ey else (nu * ey + 0.5 * (eq - ey)) / eq
        cg = math.sqrt(3.0) / (2.0 * (1.0 + nu_eff))
        xs = eps[:-1]
        ys = [cg * g for g in gam[:-1]]
        m = 0.0
        n = len(xs)
        for i in range(n):
            xi, yi = xs[i], ys[i]
            for j in range(i + 1, n):
                d2 = (xi - xs[j]) ** 2 + (yi - ys[j]) ** 2
                if d2 > m:
                    m = d2
        return 0.5 * math.sqrt(m)

    xs_c = [math.log10(max(vm_amp(r["eps"], r["gam"]), 1e-12)) for r in cal_records]
    ys_c = [r.get("log10_nb", r.get("log10_nf")) for r in cal_records]
    mx = sum(xs_c) / len(xs_c)
    my = sum(ys_c) / len(ys_c)
    sxx = sum((x - mx) ** 2 for x in xs_c)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs_c, ys_c))
    b = min(-0.2, sxy / max(sxx, 1e-12))
    a = my - b * mx
    return [a + b * math.log10(max(vm_amp(p["eps"], p["gam"]), 1e-12)) for p in test_paths]
