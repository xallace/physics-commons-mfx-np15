#!/usr/bin/env python3
"""
Deterministic, Process-Isolated Physics Commons Verifier for:
  Non-Proportional Multiaxial Fatigue Life Prediction from Uniaxial and
  Pure-Torsion Calibration Only (Benchmark ID: MFX-NP-15, Revision 1 / v2)

Pure Python 3.10+ stdlib — zero third-party dependencies required to run check.py.

Common physical life unit:
  N_b = number of complete repetitions of the supplied 241-point periodic loading
        block (eps_xx(t_k), gamma_xy(t_k)), t_k/T = k/240 (k=0..240, jointly closed),
        until fatigue failure. Target is log10(N_b).

Isolation & Freeze-Before-Validation protocol:
  - Computes solver_sha256 before running any alloy (optional --expected-solver-sha256).
  - Never imports the submission into the scorer process. Each alloy call runs in a
    fresh isolated child subprocess (python -E [-P]) inside an empty temporary working
    directory with a stripped environment, exchanging ONLY anonymous inputs and float
    predictions via JSON stdin/stdout. Private holdout labels never cross the process
    boundary.

Solver interface:
  A submission Python file must define:
      predict_alloy(alloy_meta: dict, cal_records: list[dict], test_paths: list[dict]) -> list[float]
  where:
    - alloy_meta  = {"E_GPa": float, "TS_MPa": float, "YS_MPa": float, "nu": float}
    - cal_records = list of {"eps": list[float], "gam": list[float], "log10_nb": float}
                    containing ONLY constant-amplitude zero-mean uniaxial (U) and
                    pure-torsion (T) calibration specimens for that single alloy.
    - test_paths  = list of {"eps": list[float], "gam": list[float]}
                    containing anonymized, shuffled test and physical-symmetry probe paths.
    - Returns list[float] of finite predicted log10(N_b) values, one per test path.
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DEV_BUNDLE = os.path.join(REPO_DIR, "data", "mfx_dev_v2.json.gz")
DEFAULT_HOLDOUT_INPUTS = os.path.join(REPO_DIR, "data", "mfx_holdout_inputs_v2.json.gz")

EXPECTED_DEV_SHA256 = "c10388e2a274d1c226fcc8e30404d42507112981ada55b68ce6dc1ab4f1fab8d"
EXPECTED_HOLDOUT_INPUTS_SHA256 = "91f03172089c1b6ff4c78b0ea1d0f68f6ada107befaab8c049224475cd007eba"
EXPECTED_HOLDOUT_LABELS_SHA256 = "c1ff6b4bca873783444ea7261842db7563f47333c62feff37d42b01d018915e3"

EXPECTED_GRID_LEN = 241
CLOSURE_TOL = 1.0e-12
INVARIANCE_TOL = 1.0e-3
PERTURB_MAX_JUMP = 0.05
PROP_GATE_RMSE = 0.2700

LOG10_2 = math.log10(2.0)
LOG10_3 = math.log10(3.0)

# Finalized milestone thresholds anchored to revised MFX-NP-15 v2 Independent Holdout (7 alloys, n_NP=107):
#   - Zero-NP-param classical record (BM-max + Rainflow): Holdout NP RMSE = 0.3436 (F2=57.9%, worst=0.5043)
#   - Dev-tuned 1-param classical record (Itoh alpha=0.15 + BM-max + Rainflow): Holdout NP RMSE = 0.2651 (F2=75.7%, worst=0.3958)
#   - Oracle constant-alpha Itoh ceiling on Holdout: NP RMSE = 0.2588 (worst=0.367)
#   - Empirical proportional transfer floor (von Mises U+T): Holdout P RMSE = 0.2076 (F2=86.7%, F3=95.6%)
#   - Within-alloy U+T calibration curve scatter floor: 0.1632 decades
MILESTONES = {
    "A_first_contribution": {
        "NP_rmse_max": 0.2450,
        "P_rmse_max": 0.2700,
        "NP_f2_min": 0.7800,
        "abs_NP_bias_max": 0.0600,
        "worst_alloy_np_rmse_max": 0.3500,
    },
    "B_strong_progress": {
        "NP_rmse_max": 0.2280,
        "P_rmse_max": 0.2450,
        "NP_f2_min": 0.8200,
        "NP_f3_min": 0.9300,
        "abs_NP_bias_max": 0.0400,
        "worst_alloy_np_rmse_max": 0.3100,
    },
    "C_proportional_parity": {
        "NP_rmse_max": 0.2100,
        "P_rmse_max": 0.2200,
        "NP_f2_min": 0.8500,
        "NP_f3_min": 0.9500,
        "abs_NP_bias_max": 0.0300,
        "worst_alloy_np_rmse_max": 0.2700,
    },
}

_WORKER_CODE = r"""
import importlib.util, json, math, os, sys

solver_path = sys.argv[1]
payload = json.loads(sys.stdin.read())
spec = importlib.util.spec_from_file_location("pc_mfx_submission_isolated", solver_path)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load solver from {solver_path}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if not hasattr(mod, "predict_alloy") or not callable(mod.predict_alloy):
    raise AttributeError("Submission module must define predict_alloy(alloy_meta, cal_records, test_paths)")

preds = mod.predict_alloy(payload["alloy_meta"], payload["cal_records"], payload["test_paths"])
if not isinstance(preds, (list, tuple)) or len(preds) != len(payload["test_paths"]):
    raise ValueError(f"Expected {len(payload['test_paths'])} predictions, got {type(preds).__name__}")
out = []
for v in preds:
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite prediction: {v}")
    out.append(fv)
sys.stdout.write(json.dumps({"predictions": out}))
"""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gz_json(path, expected_sha256=None):
    actual = sha256_file(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {os.path.basename(path)}: got {actual}, expected {expected_sha256}"
        )
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        return json.load(gz), actual


def validate_closed_pair(eps, gam, label=""):
    """Enforce paired 241-sample uniform grid and strict joint closure before any probe."""
    if len(eps) != EXPECTED_GRID_LEN or len(gam) != EXPECTED_GRID_LEN:
        raise ValueError(
            f"{label}: expected paired {EXPECTED_GRID_LEN}-sample grid, got ({len(eps)}, {len(gam)})"
        )
    for v in eps:
        if not math.isfinite(float(v)):
            raise ValueError(f"{label}: non-finite value in eps")
    for v in gam:
        if not math.isfinite(float(v)):
            raise ValueError(f"{label}: non-finite value in gam")
    de = abs(float(eps[0]) - float(eps[-1]))
    dg = abs(float(gam[0]) - float(gam[-1]))
    if de > CLOSURE_TOL or dg > CLOSURE_TOL:
        raise ValueError(
            f"{label}: history fails joint closure (|deps|={de:.3e}, |dgam|={dg:.3e} > {CLOSURE_TOL:.1e})"
        )


def roll_closed_pair(eps, gam, shift):
    """Jointly cyclically shift a strictly closed paired periodic history (eps, gam)."""
    validate_closed_pair(eps, gam, label="roll_closed_pair")
    core_e = list(eps[:-1])
    core_g = list(gam[:-1])
    n = len(core_e)
    k = shift % n
    se = core_e[k:] + core_e[:k]
    sg = core_g[k:] + core_g[:k]
    se.append(se[0])
    sg.append(sg[0])
    return se, sg


def _is_nonprop_geometry(eps, gam):
    ea = 0.5 * (max(eps) - min(eps))
    ga = 0.5 * (max(gam) - min(gam))
    if ea < 1e-12 or ga < 1e-12:
        return False
    em = sum(eps) / len(eps)
    gm = sum(gam) / len(gam)
    en = [(v - em) / ea for v in eps]
    gn = [(v - gm) / ga for v in gam]
    se = math.sqrt(sum(v * v for v in en))
    sg = math.sqrt(sum(v * v for v in gn))
    corr = abs(sum(a * b for a, b in zip(en, gn)) / (se * sg)) if (se > 0 and sg > 0) else 0.0
    area = 0.5 * abs(sum(en[i] * gn[i + 1] - en[i + 1] * gn[i] for i in range(len(en) - 1)))
    return not (corr > 0.995 and area < 0.05)


def compute_stats(errors):
    n = len(errors)
    if n == 0:
        return {"n": 0, "rmse": None, "mae": None, "bias": None, "f2": None, "f3": None}
    rmse = math.sqrt(sum(e * e for e in errors) / n)
    mae = sum(abs(e) for e in errors) / n
    bias = sum(errors) / n
    f2 = sum(1 for e in errors if abs(e) <= LOG10_2) / n
    f3 = sum(1 for e in errors if abs(e) <= LOG10_3) / n
    return {"n": n, "rmse": rmse, "mae": mae, "bias": bias, "f2": f2, "f3": f3}


def _sanitized_worker_env():
    keep_keys = (
        "PATH", "PATHEXT", "SYSTEMROOT", "COMSPEC", "WINDIR", "TEMP", "TMP",
        "USERPROFILE", "APPDATA", "LOCALAPPDATA", "HOME", "LANG", "LC_ALL",
    )
    env = {}
    for k in keep_keys:
        if k in os.environ:
            env[k] = os.environ[k]
    # Single-threaded BLAS for bit-reproducible evaluation
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    return env


def run_solver_isolated(abs_solver_path, alloy_meta, cal_records, test_paths, timeout_s=120.0):
    """Run solver in an isolated child process inside an empty temporary directory."""
    payload = json.dumps(
        {"alloy_meta": alloy_meta, "cal_records": cal_records, "test_paths": test_paths},
        separators=(",", ":"),
    ).encode("utf-8")

    cmd = [sys.executable, "-E"]
    if sys.version_info >= (3, 11):
        cmd.append("-P")
    cmd.extend(["-c", _WORKER_CODE, abs_solver_path])

    with tempfile.TemporaryDirectory(prefix="mfx_iso_") as tmpdir:
        proc = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            cwd=tmpdir,
            env=_sanitized_worker_env(),
            timeout=timeout_s,
            check=False,
        )
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Isolated solver failed (rc={proc.returncode}):\n{err_msg}")
    try:
        resp = json.loads(proc.stdout.decode("utf-8"))
        preds = resp["predictions"]
    except Exception as exc:
        out_preview = proc.stdout.decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Invalid JSON from isolated solver ({exc}): {out_preview!r}") from exc
    if len(preds) != len(test_paths):
        raise ValueError(f"Expected {len(test_paths)} predictions, got {len(preds)}")
    return [float(x) for x in preds]


def _normalize_dev_to_tasks(dev_bundle):
    """Convert dev bundle into uniform (inputs_tasks, labels_map) structures."""
    tasks = []
    labels_map = {}
    for alloy_name in sorted(dev_bundle["alloys"].keys()):
        ad = dev_bundle["alloys"][alloy_name]
        alloy_meta = {
            "E_GPa": float(ad["E_GPa"]),
            "TS_MPa": float(ad["TS_MPa"]),
            "YS_MPa": float(ad["YS_MPa"]),
            "nu": float(ad["nu"]),
        }
        cal_records = []
        test_paths = []
        test_labels = {}
        for s in ad["specimens"]:
            validate_closed_pair(s["eps"], s["gam"], label=f"{alloy_name}:{s['id']}")
            if s["split"] in ("U", "T"):
                cal_records.append({
                    "eps": list(s["eps"]),
                    "gam": list(s["gam"]),
                    "log10_nb": float(s["log10_nb"]),
                })
            else:
                tid = s["id"]
                test_paths.append({"test_id": tid, "eps": list(s["eps"]), "gam": list(s["gam"])})
                test_labels[tid] = {
                    "specimen_id": s["id"],
                    "split": s["split"],
                    "program_class": s["program_class"],
                    "log10_nb": float(s["log10_nb"]),
                }
        tasks.append({
            "alloy_key": alloy_name,
            "alloy_meta": alloy_meta,
            "cal_records": cal_records,
            "test_paths": test_paths,
        })
        labels_map[alloy_name] = {"alloy": alloy_name, "test_labels": test_labels}
    return tasks, labels_map


def _normalize_holdout_to_tasks(inputs_bundle, labels_bundle=None):
    """Convert holdout inputs (+ optional private labels) into uniform task structures."""
    if inputs_bundle.get("contains_test_labels", True):
        raise ValueError("Holdout inputs bundle must NOT contain test labels.")
    tasks = []
    labels_map = None if labels_bundle is None else {}
    for acode in sorted(inputs_bundle["alloys"].keys()):
        ad = inputs_bundle["alloys"][acode]
        alloy_meta = {
            "E_GPa": float(ad["alloy_meta"]["E_GPa"]),
            "TS_MPa": float(ad["alloy_meta"]["TS_MPa"]),
            "YS_MPa": float(ad["alloy_meta"]["YS_MPa"]),
            "nu": float(ad["alloy_meta"]["nu"]),
        }
        cal_records = []
        for c in ad["cal_records"]:
            validate_closed_pair(c["eps"], c["gam"], label=f"{acode}:cal:{c['cal_id']}")
            cal_records.append({
                "eps": list(c["eps"]),
                "gam": list(c["gam"]),
                "log10_nb": float(c["log10_nb"]),
            })
        test_paths = []
        for tp in ad["test_paths"]:
            validate_closed_pair(tp["eps"], tp["gam"], label=f"{acode}:test:{tp['test_id']}")
            test_paths.append({"test_id": tp["test_id"], "eps": list(tp["eps"]), "gam": list(tp["gam"])})
        tasks.append({
            "alloy_key": acode,
            "alloy_meta": alloy_meta,
            "cal_records": cal_records,
            "test_paths": test_paths,
        })
        if labels_bundle is not None:
            lad = labels_bundle["alloys"][acode]
            labels_map[acode] = {"alloy": lad["alloy"], "test_labels": lad["test_labels"]}
    return tasks, labels_map


def evaluate_tasks_isolated(
    solver_path,
    tasks,
    labels_map=None,
    split_name="dev",
    inputs_sha256="",
    labels_sha256=None,
    expected_solver_sha256=None,
    check_invariance=True,
    seed=20261208,
    timeout_s=120.0,
):
    t0 = time.perf_counter()
    abs_solver = os.path.abspath(solver_path)
    solver_sha = sha256_file(abs_solver)
    if expected_solver_sha256 is not None and solver_sha != expected_solver_sha256:
        raise ValueError(
            f"Frozen solver SHA-256 mismatch: got {solver_sha}, expected {expected_solver_sha256}"
        )

    rng = random.Random(seed)
    inv_max = {
        "time_shift": 0.0,
        "time_reversal": 0.0,
        "shear_sign_flip": 0.0,
        "full_sign_inversion": 0.0,
        "property_smoothness": 0.0,
    }
    predictions_by_alloy = {}

    for task in tasks:
        akey = task["alloy_key"]
        alloy_meta = task["alloy_meta"]
        cal_records = task["cal_records"]
        test_paths = task["test_paths"]

        query_items = []
        for idx, tp in enumerate(test_paths):
            query_items.append(("real", idx, {"eps": list(tp["eps"]), "gam": list(tp["gam"])}))

        # Select 2 non-proportional paths per alloy for embedded invariance probes
        probe_pairs = []
        chosen_probe_idx = []
        if check_invariance:
            np_idx = [i for i, tp in enumerate(test_paths) if _is_nonprop_geometry(tp["eps"], tp["gam"])]
            if labels_map is not None:
                tlbl = labels_map[akey]["test_labels"]
                sync_i = [i for i in np_idx if tlbl[test_paths[i]["test_id"]]["program_class"] == "NP_sync"]
                async_i = [i for i in np_idx if tlbl[test_paths[i]["test_id"]]["program_class"] == "NP_async"]
                if sync_i and async_i:
                    chosen_probe_idx = [sync_i[0], async_i[0]]
                else:
                    chosen_probe_idx = np_idx[:2]
            else:
                chosen_probe_idx = np_idx[:2]

            for ridx in chosen_probe_idx:
                eps = list(test_paths[ridx]["eps"])
                gam = list(test_paths[ridx]["gam"])
                em = 0.5 * (max(eps) + min(eps))
                gm = 0.5 * (max(gam) + min(gam))
                se, sg = roll_closed_pair(eps, gam, 57)
                probes = [
                    ("time_shift", {"eps": se, "gam": sg}),
                    ("time_reversal", {"eps": list(reversed(eps)), "gam": list(reversed(gam))}),
                    ("shear_sign_flip", {"eps": list(eps), "gam": [-g for g in gam]}),
                ]
                if abs(em) < 1e-6 and abs(gm) < 1e-6:
                    probes.append(("full_sign_inversion", {"eps": [-e for e in eps], "gam": [-g for g in gam]}))
                for kind, ppath in probes:
                    pid = len(probe_pairs)
                    probe_pairs.append((kind, ridx, pid))
                    query_items.append(("probe", pid, ppath))

        # Deterministically shuffle query order
        order = list(range(len(query_items)))
        rng.shuffle(order)
        shuffled_paths = [query_items[i][2] for i in order]

        preds_shuffled = run_solver_isolated(
            abs_solver, dict(alloy_meta), cal_records, shuffled_paths, timeout_s=timeout_s
        )

        real_preds = [None] * len(test_paths)
        probe_preds = {}
        for pos, orig_i in enumerate(order):
            val = float(preds_shuffled[pos])
            tag, idx_or_pid, _ = query_items[orig_i]
            if tag == "real":
                real_preds[idx_or_pid] = val
            else:
                probe_preds[idx_or_pid] = val

        for kind, ridx, pid in probe_pairs:
            delta = abs(probe_preds[pid] - real_preds[ridx])
            if delta > inv_max[kind]:
                inv_max[kind] = delta

        # Property perturbation smoothness (+0.2% on E, TS, YS) in isolated worker
        if check_invariance and chosen_probe_idx:
            pert_meta = {
                "E_GPa": alloy_meta["E_GPa"] * 1.002,
                "TS_MPa": alloy_meta["TS_MPa"] * 1.002,
                "YS_MPa": alloy_meta["YS_MPa"] * 1.002,
                "nu": alloy_meta["nu"],
            }
            pert_paths = [{"eps": list(test_paths[i]["eps"]), "gam": list(test_paths[i]["gam"])} for i in chosen_probe_idx]
            pert_preds = run_solver_isolated(
                abs_solver, pert_meta, cal_records, pert_paths, timeout_s=timeout_s
            )
            for k_i, ridx in enumerate(chosen_probe_idx):
                delta = abs(pert_preds[k_i] - real_preds[ridx])
                if delta > inv_max["property_smoothness"]:
                    inv_max["property_smoothness"] = delta

        predictions_by_alloy[akey] = {
            tp["test_id"]: round(float(yh), 6) for tp, yh in zip(test_paths, real_preds)
        }

    # Verify solver file remained frozen throughout evaluation
    if sha256_file(abs_solver) != solver_sha:
        raise RuntimeError("Solver file was modified during evaluation (violates freeze protocol).")

    gates = {
        "time_shift_pass": inv_max["time_shift"] <= INVARIANCE_TOL,
        "time_reversal_pass": inv_max["time_reversal"] <= INVARIANCE_TOL,
        "shear_sign_flip_pass": inv_max["shear_sign_flip"] <= INVARIANCE_TOL,
        "full_sign_inversion_pass": inv_max["full_sign_inversion"] <= INVARIANCE_TOL,
        "property_smoothness_pass": inv_max["property_smoothness"] <= PERTURB_MAX_JUMP,
    }
    all_invariance_pass = all(gates.values())

    verdict = {
        "benchmark_id": "MFX-NP-15-v2",
        "split": split_name,
        "life_unit": "log10(N_b) [blocks to failure]",
        "solver_file": os.path.basename(abs_solver),
        "solver_sha256": solver_sha,
        "inputs_sha256": inputs_sha256,
        "labels_sha256": labels_sha256,
        "isolated_worker": True,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "invariance_max_delta": inv_max,
        "gates": gates,
        "all_invariance_pass": all_invariance_pass,
    }

    if labels_map is None:
        verdict["scored"] = False
        verdict["predictions"] = predictions_by_alloy
        return verdict

    # Score strictly inside parent scorer process (worker never saw labels_map)
    errs_P, errs_NP, errs_sync, errs_async, errs_va = [], [], [], [], []
    per_alloy_np = {}
    per_alloy_p = {}
    for task in tasks:
        akey = task["alloy_key"]
        aname = labels_map[akey]["alloy"]
        tlbl = labels_map[akey]["test_labels"]
        preds = predictions_by_alloy[akey]
        a_np, a_p = [], []
        for tid, y_hat in preds.items():
            info = tlbl[tid]
            err = float(y_hat) - float(info["log10_nb"])
            if info["split"] == "P":
                errs_P.append(err)
                a_p.append(err)
            else:
                errs_NP.append(err)
                a_np.append(err)
                pcls = info["program_class"]
                if pcls == "NP_sync":
                    errs_sync.append(err)
                elif pcls == "NP_async":
                    errs_async.append(err)
                else:
                    errs_va.append(err)
        per_alloy_np[aname] = compute_stats(a_np)
        if a_p:
            per_alloy_p[aname] = compute_stats(a_p)

    st_P = compute_stats(errs_P)
    st_NP = compute_stats(errs_NP)
    st_sync = compute_stats(errs_sync)
    st_async = compute_stats(errs_async)
    st_va = compute_stats(errs_va)
    macro_np_rmse = sum(v["rmse"] for v in per_alloy_np.values()) / len(per_alloy_np)
    worst_alloy = max(per_alloy_np.items(), key=lambda kv: kv[1]["rmse"])

    gates["proportional_gate_pass"] = st_P["rmse"] <= PROP_GATE_RMSE
    all_gates_pass = all_invariance_pass and gates["proportional_gate_pass"]

    milestones_met = {
        "A_first_contribution": bool(
            all_gates_pass
            and st_NP["rmse"] <= MILESTONES["A_first_contribution"]["NP_rmse_max"]
            and st_NP["f2"] >= MILESTONES["A_first_contribution"]["NP_f2_min"]
            and abs(st_NP["bias"]) <= MILESTONES["A_first_contribution"]["abs_NP_bias_max"]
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
            and abs(st_NP["bias"]) <= MILESTONES["C_proportional_parity"]["abs_NP_bias_max"]
            and worst_alloy[1]["rmse"] <= MILESTONES["C_proportional_parity"]["worst_alloy_np_rmse_max"]
        ),
    }

    verdict["scored"] = True
    verdict["all_gates_pass"] = all_gates_pass
    verdict["metrics"] = {
        "P": st_P,
        "NP": st_NP,
        "NP_sync": st_sync,
        "NP_async": st_async,
        "NP_block_va": st_va,
        "NP_macro_rmse": macro_np_rmse,
        "worst_alloy": worst_alloy[0],
        "worst_alloy_np_rmse": worst_alloy[1]["rmse"],
    }
    verdict["milestones_met"] = milestones_met
    verdict["per_alloy_np"] = per_alloy_np
    return verdict


def _selftest():
    print("Running check.py v2 --selftest (isolated worker + joint-closure + anti-cheat tests) ...")
    dev_bundle, dev_sha = load_gz_json(DEFAULT_DEV_BUNDLE, EXPECTED_DEV_SHA256)
    holdout_inputs, ho_sha = load_gz_json(DEFAULT_HOLDOUT_INPUTS, EXPECTED_HOLDOUT_INPUTS_SHA256)
    tasks_dev, labels_dev = _normalize_dev_to_tasks(dev_bundle)
    tasks_ho, _ = _normalize_holdout_to_tasks(holdout_inputs, None)

    with tempfile.TemporaryDirectory(prefix="mfx_selftest_") as td:
        # Test 1: Pure-stdlib von Mises U+T solver on Dev + blind Holdout dry-run
        vm_code = """
import math
def predict_alloy(meta, cal_records, test_paths):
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
    ys_c = [r["log10_nb"] for r in cal_records]
    mx = sum(xs_c) / len(xs_c); my = sum(ys_c) / len(ys_c)
    sxx = sum((x - mx) ** 2 for x in xs_c)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs_c, ys_c))
    b = min(-0.2, sxy / max(sxx, 1e-12)); a = my - b * mx
    return [a + b * math.log10(max(vm_amp(p["eps"], p["gam"]), 1e-12)) for p in test_paths]
"""
        vm_path = os.path.join(td, "vm_ut.py")
        with open(vm_path, "w", encoding="utf-8") as fp:
            fp.write(vm_code)
        res1 = evaluate_tasks_isolated(vm_path, tasks_dev, labels_dev, split_name="dev", inputs_sha256=dev_sha)
        assert res1["all_gates_pass"], f"Expected von Mises U+T to pass all gates on dev, got {res1['gates']}"
        assert not res1["milestones_met"]["A_first_contribution"], "von Mises must NOT meet Milestone A"
        # Also verify blind holdout dry-run (no labels) passes all 5 invariance gates!
        res1_ho = evaluate_tasks_isolated(vm_path, tasks_ho, None, split_name="holdout_dryrun", inputs_sha256=ho_sha)
        assert res1_ho["all_invariance_pass"] and not res1_ho["scored"]
        print(
            f"  [PASS] Test 1 (isolated von Mises U+T): Dev P={res1['metrics']['P']['rmse']:.4f}, "
            f"NP={res1['metrics']['NP']['rmse']:.4f}, blind holdout inv_pass=True"
        )

        # Test 2: Adversarial time-shift cheat rejected
        t2_path = os.path.join(td, "bad_time.py")
        with open(t2_path, "w", encoding="utf-8") as fp:
            fp.write("def predict_alloy(m, c, t):\n    return [3.5 + 200.0 * p['eps'][0] for p in t]\n")
        res2 = evaluate_tasks_isolated(t2_path, tasks_dev[:2], labels_dev, split_name="dev")
        assert not res2["gates"]["time_shift_pass"]
        print("  [PASS] Test 2 (time-shift cheat rejected)")

        # Test 3: Adversarial exact-property lookup cheat rejected
        t3_path = os.path.join(td, "bad_lookup.py")
        with open(t3_path, "w", encoding="utf-8") as fp:
            fp.write(
                "def predict_alloy(m, c, t):\n"
                "    v = 2.0 if abs(m['E_GPa'] - 206.0) < 1e-6 else 4.0\n"
                "    return [v for _ in t]\n"
            )
        res3 = evaluate_tasks_isolated(t3_path, tasks_dev[:2], labels_dev, split_name="dev")
        assert not res3["gates"]["property_smoothness_pass"]
        print("  [PASS] Test 3 (property lookup cheat rejected)")

        # Test 4: Adversarial shear sign-flip cheat rejected
        t4_path = os.path.join(td, "bad_sign.py")
        with open(t4_path, "w", encoding="utf-8") as fp:
            fp.write("def predict_alloy(m, c, t):\n    return [3.5 + 50.0 * sum(p['gam'][:20]) for p in t]\n")
        res4 = evaluate_tasks_isolated(t4_path, tasks_dev[:2], labels_dev, split_name="dev")
        assert not res4["gates"]["shear_sign_flip_pass"]
        print("  [PASS] Test 4 (shear-sign cheat rejected)")

        # Test 5: Process isolation check — worker sees empty cwd and cannot see scorer frames/labels
        t5_path = os.path.join(td, "probe_iso.py")
        with open(t5_path, "w", encoding="utf-8") as fp:
            fp.write(
                "import inspect, os\n"
                "def predict_alloy(m, c, t):\n"
                "    assert os.listdir(os.getcwd()) == [], f'Non-empty cwd: {os.listdir(os.getcwd())}'\n"
                "    for fr in inspect.stack():\n"
                "        assert 'labels_map' not in fr.frame.f_locals, 'Leaked labels_map into worker!'\n"
                "    return [3.5 for _ in t]\n"
            )
        res5 = evaluate_tasks_isolated(t5_path, tasks_dev[:1], labels_dev, split_name="dev")
        assert res5["isolated_worker"]
        print("  [PASS] Test 5 (subprocess isolation verified: empty cwd & zero scorer-frame visibility)")

        # Test 6: Joint closure guard MUST reject unclosed histories before cyclic shift
        try:
            roll_closed_pair([0.0] * 241, [0.0] * 240 + [0.001], 57)
            raise AssertionError("Expected ValueError on unclosed shear channel")
        except ValueError:
            pass
        print("  [PASS] Test 6 (joint-closure guard rejects non-closed histories before cyclic shift)")

    print("ALL SELFTESTS PASSED (6/6).")


def main():
    ap = argparse.ArgumentParser(description="Isolated verifier for MFX-NP-15 v2 multiaxial fatigue benchmark.")
    ap.add_argument("solver", nargs="?", help="Path to frozen solver .py file defining predict_alloy().")
    ap.add_argument("--split", choices=("dev", "holdout"), default="dev", help="Benchmark split to evaluate.")
    ap.add_argument("--bundle", default=None, help="Override path to dev bundle or holdout inputs bundle.")
    ap.add_argument("--labels", default=None, help="Private holdout labels .json.gz (required to score --split holdout).")
    ap.add_argument("--allow-custom-bundle", action="store_true", help="Skip pinned SHA-256 check for custom blind holdouts.")
    ap.add_argument("--expected-solver-sha256", default=None, help="Enforce exact frozen solver SHA-256 before scoring.")
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-alloy isolated worker timeout (seconds).")
    ap.add_argument("--json-out", default=None, help="Optional path to write full JSON verdict.")
    ap.add_argument("--predictions-out", default=None, help="Optional path to write blind holdout predictions JSON.")
    ap.add_argument("--selftest", action="store_true", help="Run internal isolated verifier self-tests.")
    args = ap.parse_args()

    if args.selftest:
        _selftest()
        return

    if not args.solver:
        ap.error("Provide a solver .py path or --selftest.")

    if args.split == "dev":
        bpath = args.bundle or DEFAULT_DEV_BUNDLE
        exp_sha = None if args.allow_custom_bundle else EXPECTED_DEV_SHA256
        dev_bundle, in_sha = load_gz_json(bpath, exp_sha)
        tasks, labels_map = _normalize_dev_to_tasks(dev_bundle)
        lbl_sha = in_sha
    else:
        bpath = args.bundle or DEFAULT_HOLDOUT_INPUTS
        exp_in_sha = None if args.allow_custom_bundle else EXPECTED_HOLDOUT_INPUTS_SHA256
        ho_inputs, in_sha = load_gz_json(bpath, exp_in_sha)
        labels_bundle = None
        lbl_sha = None
        if args.labels:
            exp_lbl_sha = None if args.allow_custom_bundle else EXPECTED_HOLDOUT_LABELS_SHA256
            labels_bundle, lbl_sha = load_gz_json(args.labels, exp_lbl_sha)
            if labels_bundle.get("holdout_inputs_sha256") and labels_bundle["holdout_inputs_sha256"] != in_sha:
                raise ValueError("Private labels bundle does not match holdout inputs SHA-256.")
        tasks, labels_map = _normalize_holdout_to_tasks(ho_inputs, labels_bundle)

    res = evaluate_tasks_isolated(
        args.solver,
        tasks,
        labels_map=labels_map,
        split_name=args.split,
        inputs_sha256=in_sha,
        labels_sha256=lbl_sha,
        expected_solver_sha256=args.expected_solver_sha256,
        check_invariance=True,
        timeout_s=args.timeout,
    )

    print(f"=== MFX-NP-15 v2 ISOLATED VERIFIER REPORT ({res['solver_file']} | split={res['split']}) ===")
    print(f"  Solver SHA-256 : {res['solver_sha256']}")
    print(f"  Inputs SHA-256 : {res['inputs_sha256']}")
    print(f"  Elapsed        : {res['elapsed_s']:.2f} s (isolated subprocess worker)")
    print("  Invariance max : " + ", ".join(f"{k}={v:.2e}" for k, v in res["invariance_max_delta"].items()))

    if res["scored"]:
        m = res["metrics"]
        print(f"  Proportional P : RMSE={m['P']['rmse']:.4f} | bias={m['P']['bias']:+.4f} | F2={100*m['P']['f2']:.1f}% | n={m['P']['n']}")
        print(
            f"  Non-Prop    NP : RMSE={m['NP']['rmse']:.4f} | macro={m['NP_macro_rmse']:.4f} | "
            f"bias={m['NP']['bias']:+.4f} | F2={100*m['NP']['f2']:.1f}% | F3={100*m['NP']['f3']:.1f}% | n={m['NP']['n']}"
        )
        va_str = f" | block_va={m['NP_block_va']['rmse']:.4f} (n={m['NP_block_va']['n']})" if m["NP_block_va"]["n"] > 0 else ""
        print(
            f"    programs     : sync={m['NP_sync']['rmse']:.4f} (n={m['NP_sync']['n']}) | "
            f"async={m['NP_async']['rmse']:.4f} (n={m['NP_async']['n']}){va_str}"
        )
        print(f"    worst alloy  : {m['worst_alloy']} (RMSE={m['worst_alloy_np_rmse']:.4f})")
        print(f"  Gates          : all_invariance={res['all_invariance_pass']} | P_gate(<={PROP_GATE_RMSE})={res['gates']['proportional_gate_pass']}")
        print(f"  Milestones     : A={res['milestones_met']['A_first_contribution']} | B={res['milestones_met']['B_strong_progress']} | C={res['milestones_met']['C_proportional_parity']}")
    else:
        print(f"  Blind Dry-Run  : all_invariance={res['all_invariance_pass']} (no private labels supplied)")

    if args.predictions_out and "predictions" in res:
        with open(args.predictions_out, "w", encoding="utf-8") as fp:
            json.dump(
                {
                    "benchmark_id": res["benchmark_id"],
                    "solver_sha256": res["solver_sha256"],
                    "inputs_sha256": res["inputs_sha256"],
                    "predictions": res["predictions"],
                },
                fp,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            fp.write("\n")

    if args.json_out:
        out_copy = {k: v for k, v in res.items() if k != "predictions"}
        with open(args.json_out, "w", encoding="utf-8") as fp:
            json.dump(out_copy, fp, indent=2, sort_keys=True, allow_nan=False)
            fp.write("\n")


if __name__ == "__main__":
    main()
