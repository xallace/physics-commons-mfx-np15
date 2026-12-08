#!/usr/bin/env python3
"""
Deterministic Physics Commons Verifier for:
  Non-Proportional Multiaxial Fatigue Life Prediction Without Multiaxial Refitting
  (Benchmark ID: MFX-NP-15)

Pure Python stdlib — zero third-party dependencies required to run check.py.

Solver interface:
  A submission Python file must define:
      predict_alloy(alloy_meta: dict, cal_records: list[dict], test_paths: list[dict]) -> list[float]
  where:
    - alloy_meta = {"E_GPa": float, "TS_MPa": float, "YS_MPa": float, "nu": float}
      (No alloy name, crystal class, or specimen IDs are provided.)
    - cal_records = list of {"eps": list[float], "gam": list[float], "log10_nf": float}
      containing ONLY uniaxial (U) and pure-torsion (T) calibration specimens for that alloy.
    - test_paths = list of {"eps": list[float], "gam": list[float]}
      containing anonymized, shuffled proportional (P), non-proportional (NP), and
      invariance-probe loading paths for that alloy.
    - Returns list of predicted log10(N_f) values (finite floats), one per test path.
"""

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BUNDLE = os.path.join(REPO_DIR, "data", "multiaxial_np_v1.json.gz")
EXPECTED_BUNDLE_SHA256 = "37e68757bdc8e7da42416e3139d5a245d58a5151b9a1c7dc7582a8b70002f841"

LOG10_2 = math.log10(2.0)
LOG10_3 = math.log10(3.0)

# Gate thresholds
INVARIANCE_TOL = 1.0e-3
PERTURB_MAX_JUMP = 0.05
PROP_GATE_RMSE = 0.2700

# Pinned reference record (Brown-Miller max-damage plane BM-max, passing all 6 gates incl. P_RMSE <= 0.2700)
PINNED_RECORD_NP_RMSE = 0.3618
PINNED_UNCONSTRAINED_ITOH_NP_RMSE = 0.3545

MILESTONES = {
    "A_first_contribution": {
        "NP_rmse_max": 0.3100,
        "P_rmse_max": 0.2700,
        "NP_f2_min": 0.6200,
        "worst_alloy_np_rmse_max": 0.4500,
    },
    "B_strong_progress": {
        "NP_rmse_max": 0.2650,
        "P_rmse_max": 0.2550,
        "NP_f2_min": 0.7200,
        "NP_f3_min": 0.9000,
        "abs_NP_bias_max": 0.0500,
        "worst_alloy_np_rmse_max": 0.3800,
    },
    "C_proportional_parity": {
        "NP_rmse_max": 0.2300,
        "P_rmse_max": 0.2300,
        "NP_f2_min": 0.8000,
        "NP_f3_min": 0.9500,
        "worst_alloy_np_rmse_max": 0.3200,
    },
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bundle(bundle_path=DEFAULT_BUNDLE):
    actual = sha256_file(bundle_path)
    if actual != EXPECTED_BUNDLE_SHA256:
        raise ValueError(
            f"Dataset bundle SHA-256 mismatch: got {actual}, expected {EXPECTED_BUNDLE_SHA256}"
        )
    with gzip.open(bundle_path, "rt", encoding="utf-8") as gz:
        return json.load(gz)


def load_solver_module(solver_path):
    abs_path = os.path.abspath(solver_path)
    spec = importlib.util.spec_from_file_location("pc_mfx_submission", abs_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load solver from {abs_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "predict_alloy") or not callable(mod.predict_alloy):
        raise AttributeError("Submission module must define a callable predict_alloy(alloy_meta, cal_records, test_paths)")
    return mod


def roll_closed_cycle(vals, shift):
    """Cyclically shift a closed periodic cycle (where vals[0] == vals[-1])."""
    if len(vals) < 3:
        return list(vals)
    has_closure = abs(vals[0] - vals[-1]) < 1e-12
    core = vals[:-1] if has_closure else list(vals)
    k = shift % len(core)
    shifted = core[k:] + core[:k]
    if has_closure:
        shifted.append(shifted[0])
    return shifted


def compute_stats(errors):
    n = len(errors)
    if n == 0:
        return {"n": 0, "rmse": float("nan"), "mae": float("nan"), "bias": float("nan"), "f2": 0.0, "f3": 0.0}
    rmse = math.sqrt(sum(e * e for e in errors) / n)
    mae = sum(abs(e) for e in errors) / n
    bias = sum(errors) / n
    f2 = sum(1 for e in errors if abs(e) <= LOG10_2) / n
    f3 = sum(1 for e in errors if abs(e) <= LOG10_3) / n
    return {"n": n, "rmse": rmse, "mae": mae, "bias": bias, "f2": f2, "f3": f3}


def evaluate_solver(predict_fn, bundle, check_invariance=True, seed=20261208):
    t0 = time.perf_counter()
    rng = random.Random(seed)

    errs_P = []
    errs_NP = []
    errs_sync = []
    errs_async = []
    per_alloy_np = {}
    per_alloy_p = {}
    predictions_out = {}

    inv_max = {
        "time_shift": 0.0,
        "time_reversal": 0.0,
        "shear_sign_flip": 0.0,
        "full_sign_inversion": 0.0,
        "property_smoothness": 0.0,
    }

    for alloy_name in sorted(bundle["alloys"].keys()):
        adata = bundle["alloys"][alloy_name]
        alloy_meta = {
            "E_GPa": float(adata["E_GPa"]),
            "TS_MPa": float(adata["TS_MPa"]),
            "YS_MPa": float(adata["YS_MPa"]),
            "nu": float(adata["nu"]),
        }

        cal_specs = [s for s in adata["specimens"] if s["split"] in ("U", "T")]
        test_specs = [s for s in adata["specimens"] if s["split"] in ("P", "NP")]

        # Build anonymous calibration list (fresh copies to prevent mutation)
        cal_records = [
            {"eps": list(s["eps"]), "gam": list(s["gam"]), "log10_nf": float(s["log10_nf"])}
            for s in cal_specs
        ]

        # Build shuffled test list + embedded invariance probes (2 NP probes per alloy)
        query_items = []
        for idx, s in enumerate(test_specs):
            query_items.append(("real", idx, {"eps": list(s["eps"]), "gam": list(s["gam"])}))

        probe_pairs = []  # (kind, real_idx, probe_slot_id)
        if check_invariance:
            np_indices = [i for i, s in enumerate(test_specs) if s["split"] == "NP"]
            chosen = np_indices[:2]  # first 2 NP specimens per alloy -> 30 probes per symmetry!
            for ridx in chosen:
                s = test_specs[ridx]
                eps = list(s["eps"])
                gam = list(s["gam"])
                # Only test full sign inversion if path is zero-mean (within 1e-6)
                em = 0.5 * (max(eps) + min(eps))
                gm = 0.5 * (max(gam) + min(gam))
                probes = [
                    ("time_shift", {"eps": roll_closed_cycle(eps, 57), "gam": roll_closed_cycle(gam, 57)}),
                    ("time_reversal", {"eps": list(reversed(eps)), "gam": list(reversed(gam))}),
                    ("shear_sign_flip", {"eps": list(eps), "gam": [-g for g in gam]}),
                ]
                if abs(em) < 1e-6 and abs(gm) < 1e-6:
                    probes.append(("full_sign_inversion", {"eps": [-e for e in eps], "gam": [-g for g in gam]}))
                for kind, ppath in probes:
                    pid = len(probe_pairs)
                    probe_pairs.append((kind, ridx, pid))
                    query_items.append(("probe", pid, ppath))

        # Deterministically shuffle query order so solver cannot rely on file ordering
        order = list(range(len(query_items)))
        rng.shuffle(order)
        shuffled_paths = [query_items[i][2] for i in order]

        preds_shuffled = predict_fn(dict(alloy_meta), cal_records, shuffled_paths)
        if not isinstance(preds_shuffled, (list, tuple)) or len(preds_shuffled) != len(shuffled_paths):
            raise ValueError(
                f"Alloy {alloy_name}: expected {len(shuffled_paths)} predictions, "
                f"got {type(preds_shuffled).__name__} len={len(preds_shuffled) if hasattr(preds_shuffled, '__len__') else 'N/A'}"
            )

        real_preds = [None] * len(test_specs)
        probe_preds = {}
        for pos, orig_i in enumerate(order):
            val = float(preds_shuffled[pos])
            if not math.isfinite(val):
                raise ValueError(f"Alloy {alloy_name}: non-finite prediction {val}")
            tag, idx_or_pid, _ = query_items[orig_i]
            if tag == "real":
                real_preds[idx_or_pid] = val
            else:
                probe_preds[idx_or_pid] = val

        # Check symmetry invariance deltas
        for kind, ridx, pid in probe_pairs:
            delta = abs(probe_preds[pid] - real_preds[ridx])
            if delta > inv_max[kind]:
                inv_max[kind] = delta

        # Check 0.2% material property perturbation smoothness (catches hard-coded alloy lookup tables!)
        if check_invariance:
            pert_meta = {
                "E_GPa": alloy_meta["E_GPa"] * 1.002,
                "TS_MPa": alloy_meta["TS_MPa"] * 1.002,
                "YS_MPa": alloy_meta["YS_MPa"] * 1.002,
                "nu": alloy_meta["nu"],
            }
            np_sample_idx = [i for i, s in enumerate(test_specs) if s["split"] == "NP"][:2]
            pert_paths = [{"eps": list(test_specs[i]["eps"]), "gam": list(test_specs[i]["gam"])} for i in np_sample_idx]
            cal_copy = [{"eps": list(s["eps"]), "gam": list(s["gam"]), "log10_nf": float(s["log10_nf"])} for s in cal_specs]
            pert_preds = predict_fn(pert_meta, cal_copy, pert_paths)
            for k_i, ridx in enumerate(np_sample_idx):
                delta = abs(float(pert_preds[k_i]) - real_preds[ridx])
                if delta > inv_max["property_smoothness"]:
                    inv_max["property_smoothness"] = delta

        # Accumulate accuracy metrics
        a_np = []
        a_p = []
        for s, y_hat in zip(test_specs, real_preds):
            err = y_hat - float(s["log10_nf"])
            predictions_out[s["id"]] = round(y_hat, 6)
            if s["split"] == "P":
                errs_P.append(err)
                a_p.append(err)
            else:
                errs_NP.append(err)
                a_np.append(err)
                if s["is_async"]:
                    errs_async.append(err)
                else:
                    errs_sync.append(err)
        per_alloy_np[alloy_name] = compute_stats(a_np)
        if a_p:
            per_alloy_p[alloy_name] = compute_stats(a_p)

    st_P = compute_stats(errs_P)
    st_NP = compute_stats(errs_NP)
    st_sync = compute_stats(errs_sync)
    st_async = compute_stats(errs_async)
    macro_np_rmse = sum(v["rmse"] for v in per_alloy_np.values()) / len(per_alloy_np)
    worst_alloy = max(per_alloy_np.items(), key=lambda kv: kv[1]["rmse"])

    gates = {
        "time_shift_pass": inv_max["time_shift"] <= INVARIANCE_TOL,
        "time_reversal_pass": inv_max["time_reversal"] <= INVARIANCE_TOL,
        "shear_sign_flip_pass": inv_max["shear_sign_flip"] <= INVARIANCE_TOL,
        "full_sign_inversion_pass": inv_max["full_sign_inversion"] <= INVARIANCE_TOL,
        "property_smoothness_pass": inv_max["property_smoothness"] <= PERTURB_MAX_JUMP,
        "proportional_gate_pass": st_P["rmse"] <= PROP_GATE_RMSE,
    }
    all_invariance_pass = all(
        gates[k] for k in (
            "time_shift_pass", "time_reversal_pass", "shear_sign_flip_pass",
            "full_sign_inversion_pass", "property_smoothness_pass"
        )
    )
    all_gates_pass = all_invariance_pass and gates["proportional_gate_pass"]

    milestones_met = {
        "A_first_contribution": bool(
            all_gates_pass
            and st_NP["rmse"] <= MILESTONES["A_first_contribution"]["NP_rmse_max"]
            and st_NP["f2"] >= MILESTONES["A_first_contribution"]["NP_f2_min"]
            and worst_alloy[1]["rmse"] <= MILESTONES["A_first_contribution"]["worst_alloy_np_rmse_max"]
        ),
        "B_strong_progress": bool(
            all_invariance_pass
            and st_P["rmse"] <= MILESTONES["B_strong_progress"]["P_rmse_max"]
            and st_NP["rmse"] <= MILESTONES["B_strong_progress"]["NP_rmse_max"]
            and st_NP["f2"] >= MILESTONES["B_strong_progress"]["NP_f2_min"]
            and st_NP["f3"] >= MILESTONES["B_strong_progress"]["NP_f3_min"]
            and abs(st_NP["bias"]) <= MILESTONES["B_strong_progress"]["abs_NP_bias_max"]
            and worst_alloy[1]["rmse"] <= MILESTONES["B_strong_progress"]["worst_alloy_np_rmse_max"]
        ),
        "C_proportional_parity": bool(
            all_invariance_pass
            and st_P["rmse"] <= MILESTONES["C_proportional_parity"]["P_rmse_max"]
            and st_NP["rmse"] <= MILESTONES["C_proportional_parity"]["NP_rmse_max"]
            and st_NP["f2"] >= MILESTONES["C_proportional_parity"]["NP_f2_min"]
            and st_NP["f3"] >= MILESTONES["C_proportional_parity"]["NP_f3_min"]
            and worst_alloy[1]["rmse"] <= MILESTONES["C_proportional_parity"]["worst_alloy_np_rmse_max"]
        ),
    }

    return {
        "benchmark_id": "MFX-NP-15",
        "bundle_sha256": EXPECTED_BUNDLE_SHA256,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "metrics": {
            "P": st_P,
            "NP": st_NP,
            "NP_sync": st_sync,
            "NP_async": st_async,
            "NP_macro_rmse": macro_np_rmse,
            "worst_alloy": worst_alloy[0],
            "worst_alloy_np_rmse": worst_alloy[1]["rmse"],
        },
        "invariance_max_delta": inv_max,
        "gates": gates,
        "all_invariance_pass": all_invariance_pass,
        "all_gates_pass": all_gates_pass,
        "milestones_met": milestones_met,
        "per_alloy_np": per_alloy_np,
    }


def _selftest(bundle):
    print("Running check.py --selftest ...")

    # Test 1: Simple deterministic von Mises (U+T) pure-stdlib solver must pass ALL 5 invariance gates + P gate
    def vm_ut_solver(meta, cal_records, test_paths):
        E = meta["E_GPa"] * 1000.0
        nu = meta["nu"]
        YS = meta["YS_MPa"]

        def vm_amp(eps, gam):
            ea = 0.5 * (max(eps) - min(eps))
            ga = 0.5 * (max(gam) - min(gam))
            eq = math.hypot(ea, ga / math.sqrt(3.0))
            ey = YS / E
            nu_eff = nu if eq <= ey else (nu * ey + 0.5 * (eq - ey)) / eq
            cg = math.sqrt(3.0) / (2.0 * (1.0 + nu_eff))
            # Exact pairwise max over all points of closed cycle (no parity-breaking subsampling)
            xs = eps
            ys = [cg * g for g in gam]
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
        ys_c = [r["log10_nf"] for r in cal_records]
        mx = sum(xs_c) / len(xs_c)
        my = sum(ys_c) / len(ys_c)
        sxx = sum((x - mx) ** 2 for x in xs_c)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs_c, ys_c))
        b = min(-0.2, sxy / max(sxx, 1e-12))
        a = my - b * mx
        return [a + b * math.log10(max(vm_amp(p["eps"], p["gam"]), 1e-12)) for p in test_paths]

    res1 = evaluate_solver(vm_ut_solver, bundle, check_invariance=True)
    assert res1["all_gates_pass"], f"Expected von Mises U+T to pass gates, got {res1['gates']}"
    assert abs(res1["metrics"]["P"]["rmse"] - 0.2220) < 0.005, f"Unexpected P_RMSE {res1['metrics']['P']['rmse']}"
    assert abs(res1["metrics"]["NP"]["rmse"] - 0.6916) < 0.005, f"Unexpected NP_RMSE {res1['metrics']['NP']['rmse']}"
    assert not res1["milestones_met"]["A_first_contribution"], "von Mises must NOT pass Milestone A"
    print(f"  [PASS] Test 1 (von Mises U+T): P={res1['metrics']['P']['rmse']:.4f}, NP={res1['metrics']['NP']['rmse']:.4f}, all_gates=True")

    # Test 2: Adversarial time-order-dependent cheat solver MUST fail time_shift/time_reversal invariance
    def bad_time_solver(meta, cal_records, test_paths):
        return [3.5 + 200.0 * p["eps"][0] for p in test_paths]

    res2 = evaluate_solver(bad_time_solver, bundle, check_invariance=True)
    assert not res2["gates"]["time_shift_pass"], "Time-dependent cheat should fail time_shift_pass"
    print("  [PASS] Test 2 (time-shift cheat rejected)")

    # Test 3: Adversarial alloy-property lookup cheat MUST fail property_smoothness_pass
    def bad_lookup_solver(meta, cal_records, test_paths):
        is_316l = (abs(meta["E_GPa"] - 193.0) < 1e-6 and abs(meta["YS_MPa"] - 272.0) < 1e-6)
        val = 3.0 if is_316l else 4.0
        return [val for _ in test_paths]

    res3 = evaluate_solver(bad_lookup_solver, bundle, check_invariance=True)
    assert not res3["gates"]["property_smoothness_pass"], "Exact-property lookup table should fail property_smoothness_pass"
    print("  [PASS] Test 3 (property lookup cheat rejected)")

    # Test 4: Shear sign-flip cheat MUST fail shear_sign_flip_pass
    def bad_sign_solver(meta, cal_records, test_paths):
        return [3.5 + 50.0 * max(p["gam"]) for p in test_paths]

    # Note: symmetric gam has max(gam)==max(-gam), so use asymmetric first-half shear sum
    def bad_sign_solver2(meta, cal_records, test_paths):
        return [3.5 + 50.0 * sum(p["gam"][:20]) for p in test_paths]

    res4 = evaluate_solver(bad_sign_solver2, bundle, check_invariance=True)
    assert not res4["gates"]["shear_sign_flip_pass"], "Shear-sign cheat should fail shear_sign_flip_pass"
    print("  [PASS] Test 4 (shear-sign cheat rejected)")
    print("ALL SELFTESTS PASSED (4/4).")


def main():
    ap = argparse.ArgumentParser(description="Deterministic verifier for MFX-NP-15 multiaxial fatigue benchmark.")
    ap.add_argument("solver", nargs="?", help="Path to solver .py file defining predict_alloy().")
    ap.add_argument("--bundle", default=DEFAULT_BUNDLE, help="Path to audited multiaxial_np_v1.json.gz.")
    ap.add_argument("--json-out", default=None, help="Optional path to write full JSON verdict.")
    ap.add_argument("--selftest", action="store_true", help="Run internal verifier self-tests.")
    args = ap.parse_args()

    bundle = load_bundle(args.bundle)
    if args.selftest:
        _selftest(bundle)
        return

    if not args.solver:
        ap.error("Provide a solver .py path or --selftest.")

    mod = load_solver_module(args.solver)
    res = evaluate_solver(mod.predict_alloy, bundle, check_invariance=True)

    m = res["metrics"]
    print(f"=== MFX-NP-15 VERIFIER REPORT ({os.path.basename(args.solver)}) ===")
    print(f"  Bundle SHA-256 : {res['bundle_sha256']}")
    print(f"  Elapsed        : {res['elapsed_s']:.2f} s")
    print(f"  Proportional P : RMSE={m['P']['rmse']:.4f} | bias={m['P']['bias']:+.4f} | F2={100*m['P']['f2']:.1f}% | n={m['P']['n']}")
    print(f"  Non-Prop    NP : RMSE={m['NP']['rmse']:.4f} | macro={m['NP_macro_rmse']:.4f} | bias={m['NP']['bias']:+.4f} | F2={100*m['NP']['f2']:.1f}% | F3={100*m['NP']['f3']:.1f}% | n={m['NP']['n']}")
    print(f"    sync / async : sync={m['NP_sync']['rmse']:.4f} (n={m['NP_sync']['n']}) | async={m['NP_async']['rmse']:.4f} (n={m['NP_async']['n']})")
    print(f"    worst alloy  : {m['worst_alloy']} (RMSE={m['worst_alloy_np_rmse']:.4f})")
    print(f"  Invariance max : " + ", ".join(f"{k}={v:.2e}" for k, v in res["invariance_max_delta"].items()))
    print(f"  Gates          : all_invariance={res['all_invariance_pass']} | P_gate(<={PROP_GATE_RMSE})={res['gates']['proportional_gate_pass']}")
    print(f"  Milestones     : A={res['milestones_met']['A_first_contribution']} | B={res['milestones_met']['B_strong_progress']} | C={res['milestones_met']['C_proportional_parity']}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fp:
            json.dump(res, fp, indent=2, sort_keys=True)
            fp.write("\n")


if __name__ == "__main__":
    main()
