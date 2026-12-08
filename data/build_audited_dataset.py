#!/usr/bin/env python3
"""
Deterministic builder and SHA-256 verifier for MFX-NP-15 v2 (Revision 1):
Non-Proportional Multiaxial Fatigue Life Prediction from Uniaxial & Pure-Torsion
Calibration Only (Materials Cloud ad-xk, CC BY 4.0).

Pure Python stdlib — zero third-party dependencies.

Produces:
  1. Public Development Bundle  : data/mfx_dev_v2.json.gz       (8 dev alloys WITH labels)
  2. Public Holdout Inputs Only : data/mfx_holdout_inputs_v2.json.gz (7 holdout alloys, NO P/NP labels)
  3. Audit & Provenance Manifest: data/audit_manifest.json      (all exclusions, repairs, conversions, SHA-256s)
  4. Private Holdout Labels     : <private-out>/mfx_holdout_labels_v2.json.gz
                                  (ONLY written when --private-out is explicitly passed;
                                   NEVER committed to the public repository.)
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import urllib.request
import zipfile
from collections import Counter, defaultdict

SCHEMA_VERSION = "multiaxial-np-v2"
UPSTREAM_DOI = "10.24435/materialscloud:ad-xk"
UPSTREAM_PAPER_DOI = "10.1038/s41597-024-03862-4"
UPSTREAM_URL = (
    "https://archive.materialscloud.org/api/records/ed9q1-h0m33/files/"
    "A%20Deep%20Learning%20Dataset%20for%20Metal%20Multiaxial%20Fatigue%20Life%20Prediction_2nd_revised.zip/content"
)
UPSTREAM_SHA256 = "f657869967484e112989d7875493b85f0ffef8711a4b4d539c6b0903857b2dc9"

# Frozen disjoint alloy partition (Point 1: 8 public Dev alloys / 7 independent Holdout alloys)
DEV_ALLOYS = (
    "45mild",
    "AZ61A",
    "E235",
    "PA38",
    "S45C",
    "S460N",
    "X5CrNi",
    "q235b",
)
HOLDOUT_ALLOYS = (
    "1045HR",
    "AISI 316L",
    "AZ31B",
    "CuZn37",
    "E355",
    "HRB335",
    "TC4",
)

CRYSTAL_CLASS = {
    "AISI 316L": "FCC_austenitic_steel",
    "X5CrNi": "FCC_austenitic_steel",
    "CuZn37": "FCC_brass",
    "PA38": "FCC_aluminum",
    "1045HR": "BCC_carbon_steel",
    "45mild": "BCC_carbon_steel",
    "S45C": "BCC_carbon_steel",
    "E235": "BCC_structural_steel",
    "E355": "BCC_structural_steel",
    "S460N": "BCC_structural_steel",
    "HRB335": "BCC_structural_steel",
    "q235b": "BCC_structural_steel",
    "TC4": "HCP_BCC_titanium",
    "AZ31B": "HCP_magnesium",
    "AZ61A": "HCP_magnesium",
}

EXCLUDED_ALLOYS = {
    "1Cr18Ni9T": (
        "Shear-strain unit inconsistency: pure-torsion/uniaxial amplitude ratio at N_b=10^4 is 1.234 "
        "(vs [1.515, 2.996] for all 15 kept alloys) and NP filenames encode equivalent strain with 1/sqrt(2) scaling."
    ),
}

# Individually verified upstream-corrupted, unclosed, non-pure-calibration, or frequency-inverted specimen files
EXCLUDED_FILES = {
    # Decimal typos (10x-28x)
    "AZ31B-1-0.0045.csv": "10x decimal typo: CSV eps_a=0.04500 vs filename 0.0045 (log10 Nf=4.055).",
    "E355-0-0.0104.csv": "10x decimal typo: CSV gam_a=0.00104 vs filename 0.0104 (log10 Nf=3.688).",
    "PA38-T6-ASN2a-0.0019-0.0933.csv": "28x decimal typo: CSV gam_a=0.09330 with log10 Nf=5.233.",
    # Unclosed / truncated / discontinuous upstream waveforms (Point 4)
    "S45C-AAT03.csv": "Fails joint closure: gam[0]=0.0, gam[240]=-0.0045 (missing closing return leg).",
    "S460N-g-0.00173-0.003.csv": "Fails joint closure: discontinuous jump gam[120->121]=0->0.0029 and gam[240]=+0.003 != 0.",
    "S460N-g-0.0026-0.0045.csv": "Fails joint closure: discontinuous jump gam[120->121]=0->0.00435 and gam[240]=+0.0045 != 0.",
    # Static axial preload misclassified as pure torsion T
    "S460N-m-0.0025.csv": "Static axial preload eps_m=+0.00231 (Jiang et al. 2007 Path m; not zero-mean pure torsion T).",
    "S460N-m-0.003.csv": "Static axial preload eps_m=+0.00231 (Jiang et al. 2007 Path m; not zero-mean pure torsion T).",
    "S460N-m-0.004.csv": "Static axial preload eps_m=+0.00231 (Jiang et al. 2007 Path m; not zero-mean pure torsion T).",
    # Variable-amplitude multi-cycle blocks mixed into constant-amplitude U/T/P splits
    "S45C-AVAR02.csv": "Variable-amplitude multi-cycle uniaxial block (excluded from constant-amplitude U calibration).",
    "S45C-AVAR04.csv": "Variable-amplitude multi-cycle uniaxial block (excluded from constant-amplitude U calibration).",
    "S45C-AVAR06.csv": "Variable-amplitude multi-cycle uniaxial block (excluded from constant-amplitude U calibration).",
    "S45C-TVAR02.csv": "Variable-amplitude multi-cycle torsion block (excluded from constant-amplitude T calibration).",
    "S45C-TVAR03.csv": "Variable-amplitude multi-cycle torsion block (excluded from constant-amplitude T calibration).",
    "S45C-TVAR04.csv": "Variable-amplitude multi-cycle torsion block (excluded from constant-amplitude T calibration).",
    "S45C-TVAR05.csv": "Variable-amplitude multi-cycle torsion block (excluded from constant-amplitude T calibration).",
    "S45C-TVAR07.csv": "Variable-amplitude multi-cycle torsion block (excluded from constant-amplitude T calibration).",
    "S45C-PVAR02.csv": "Variable-amplitude proportional block (excluded from constant-amplitude P control).",
    # Amplitude / phase encoding errors
    "CuZn37-NPR-0.0057-0.0098.csv": "Phase encoding error: filename NPR (2Nf=974) encoded as in-phase proportional (corr=+1.000).",
    "CuZn37-NPR-0.0067-0.0111.csv": "Amplitude mismatch: CSV has eps_a=0.0057, gam_a=0.0098 vs filename 0.0067-0.0111.",
    "CuZn37-NPR-0.003-0.0001.csv": "Shear amplitude typo: CSV gam_a=0.00010 (nearly uniaxial) under NPR label.",
    "E235-2-1-0-0.0016-0.0028.csv": "Swapped axial/shear amplitudes: CSV has eps_a=0.0028, gam_a=0.0016 vs filename 0.0016-0.0028.",
    "q235b-0.00230-00398.csv": "Shear amplitude typo: CSV has gam_a=0.00230 vs filename 0.00398 (=0.00230*sqrt(3)).",
}

# Verified per-alloy source provenance, life unit, conversion to common unit N_b (blocks to failure),
# failure criterion, and runout audit (Point 3).
SOURCE_PROVENANCE = {
    "1045HR": {
        "citation": "Fatemi, A., & Socie, D. F. (1988). FFEMS, 11(3), 149-165. DOI: 10.1111/j.1460-2695.1988.tb01169.x",
        "upstream_life_unit": "cycles N_f (single-cycle 1:1 paths -> N_b = N_f)",
        "conversion_to_Nb": "N_b = 10**log10_nf / 1.0 (verified against published Coffin-Manson curve and Table 2)",
        "failure_criterion": "10% load drop / 1 mm surface crack (tubular specimens, strain-controlled)",
        "runouts": "0 runouts (all 28 specimens failed; max N_b=1,391,710 is a verified failure)",
        "waveform_grid": "241 paired samples on uniform normalized period t_k/T = k/240 (sinusoidal); col1=eps_xx, col2=gamma_xy=2*eps_xy",
    },
    "45mild": {
        "citation": "Shang, D., & Wang, D. (2007). Multiaxial Fatigue Strength (in Chinese). Science Press.",
        "upstream_life_unit": "cycles N_f (single-cycle 1:1 paths -> N_b = N_f)",
        "conversion_to_Nb": "N_b = 10**log10_nf / 1.0",
        "failure_criterion": "Macro-crack / load-drop LCF failure criterion (tubular normalized 45# steel, N_b in [278, 3881])",
        "runouts": "0 runouts (all 21 specimens failed in LCF regime)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240 (sinusoidal; 45mild-0.008-0.00693-11 repaired for 1-sample phase shift)",
    },
    "AISI 316L": {
        "citation": "Feng, E. S., Wang, X. G., & Jiang, C. (2019). Int. J. Fatigue, 122, 1-8. DOI: 10.1016/j.ijfatigue.2018.12.025",
        "upstream_life_unit": "cycles N_f (single-cycle 1:1 paths -> N_b = N_f)",
        "conversion_to_Nb": "N_b = 10**log10_nf / 1.0 (verified against published Path A-E lives: 5910, 85850, 13559, 6546, 2415 cycles)",
        "failure_criterion": "5% drop in stabilized axial/torsional stress amplitude (tubular specimens, 0.1 Hz)",
        "runouts": "0 runouts (all 25 specimens failed; max N_b=85,850)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240 (triangular/piecewise-linear); col1=eps_xx, col2=gamma_xy",
    },
    "AZ31B": {
        "citation": "Xiong, Y., Yu, Q., & Jiang, Y. (2012). Mater. Sci. Eng. A, 546, 119-128. DOI: 10.1016/j.msea.2012.03.039",
        "upstream_life_unit": "cycles N_f (single-cycle 1:1 paths -> N_b = N_f)",
        "conversion_to_Nb": "N_b = 10**log10_nf / 1.0",
        "failure_criterion": "5% load drop relative to stabilized cyclic response (thin-walled extruded tubular specimens)",
        "runouts": "0 runouts (all 36 kept specimens failed; max N_b=556,020)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240 (sinusoidal); col1=eps_xx, col2=gamma_xy",
    },
    "AZ61A": {
        "citation": "Yu, Q., Zhang, J., Jiang, Y., & Li, Q. (2011). Int. J. Fatigue, 33(3), 437-447. DOI: 10.1016/j.ijfatigue.2010.09.020",
        "upstream_life_unit": "cycles N_f (single-cycle 1:1 paths -> N_b = N_f)",
        "conversion_to_Nb": "N_b = 10**log10_nf / 1.0",
        "failure_criterion": "5% load drop relative to stabilized cyclic response (thin-walled extruded tubular specimens)",
        "runouts": "0 runouts (all 47 specimens failed; max N_b=641,840)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240 (sinusoidal); col1=eps_xx, col2=gamma_xy",
    },
    "CuZn37": {
        "citation": "Skibicki, D., & Pejkowski, L. (2017). Int. J. Fatigue, 102, 18-36. DOI: 10.1016/j.ijfatigue.2017.04.011; Karolczuk, Skibicki & Pejkowski (2022), Materials 15, 7797 (PMC9659309).",
        "upstream_life_unit": "reversals 2*N_exp of lower-frequency channel (verified verbatim from PMC9659309: 2*N_exp in [383, 191000])",
        "conversion_to_Nb": "N_b = 10**log10_nf / 2.0 (min(k_eps, k_gam)=1 for all kept CuZn37 paths: TC, TOR, PRO, NPR, NPR1 2:1, NPR2 1:2)",
        "failure_criterion": "10% drop in axial force or torque (ASTM E2207-02, tubular specimens, 0.25 Hz)",
        "runouts": "0 runouts (all 38 kept specimens failed; max N_b=81,006)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240 (sinusoidal); col1=eps_xx, col2=gamma_xy",
    },
    "E235": {
        "citation": "Pejkowski, L., & Skibicki, D. (2019). Int. J. Fatigue, 128, 105202. DOI: 10.1016/j.ijfatigue.2019.105202",
        "upstream_life_unit": "reversals 2*N'_f = 2*min(N_a, N_t) of lower-frequency channel",
        "conversion_to_Nb": "N_b = (10**log10_nf) / (2 * min(k_eps, k_gam)): /2 for TC/TOR/IP/90/1-4/2-1/4-1; /4 for 6-4 (k_eps=3, k_gam=2)",
        "failure_criterion": "5% (or greater) drop in axial load or torque relative to midlife value",
        "runouts": "0 runouts (all 54 kept specimens failed; max N_b=39,919)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240 (sinusoidal); col1=eps_xx, col2=gamma_xy",
    },
    "E355": {
        "citation": "Pejkowski, L., & Skibicki, D. (2019). Int. J. Fatigue, 128, 105202; verified row-by-row vs Table 5 of Scorza (2023), Metals 13(3), 636.",
        "upstream_life_unit": "reversals 2*N'_f = 2*min(N_a, N_t) (exact factor 2.0000 vs Table 5 cycles across all paths)",
        "conversion_to_Nb": "N_b = (10**log10_nf) / (2 * min(k_eps, k_gam)): /2 for TC/TOR/IP/90/2-1/2-8/8-2/2-12; /14 for 20-14 (k_eps=10, k_gam=7)",
        "failure_criterion": "5% (or greater) drop in axial load or torque relative to midlife value",
        "runouts": "0 runouts (all 58 kept specimens failed; max N_b=79,399)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240 (sinusoidal); col1=eps_xx, col2=gamma_xy",
    },
    "HRB335": {
        "citation": "Gang, Z. (2015). Master's thesis, Guangxi University; constant-amplitude table published verbatim in Huang, Qin & Liang (2026), Buildings 16(3), 671, Table 3 (DOI: 10.3390/buildings16030671).",
        "upstream_life_unit": "cycles / blocks N_f = N_b (verified verbatim against Table 3: mean of 2-3 replicates, e.g. T 0.00693 -> 3327 cycles; LX 2:1 butterfly N_b=N_slow)",
        "conversion_to_Nb": "N_b = 10**log10_nf / 1.0",
        "failure_criterion": "Macro-crack / load-drop failure on MTS809-250KN at 1 Hz (tubular specimens, R=-1)",
        "runouts": "0 runouts (all 23 specimens failed; max N_b=47,458)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240; HRB335-0.00693 reconciled to pure-torsion sine per Eq. (1) of Huang et al. (2026)",
    },
    "PA38": {
        "citation": "Pejkowski, L., & Skibicki, D. (2019). Int. J. Fatigue, 128, 105202. DOI: 10.1016/j.ijfatigue.2019.105202",
        "upstream_life_unit": "reversals 2*N'_f for TC/TOR/IP/OP/ASN1/ASN3a; reversals 2*N_t (exact 4x / 8x multiples of 2*N_a, gcd=4 and gcd=8) for ASN2a (1:4) and ASN4c (1:8)",
        "conversion_to_Nb": "/2 for TC/TOR/IP/OP/ASN1(2:1)/ASN3a(5:1); /8 for ASN2a(1:4); /16 for ASN4c(1:8). ASN5 (7 files) excluded due to upstream 7:10 vs published 10:7 frequency inversion.",
        "failure_criterion": "5% (or greater) drop in axial load or torque relative to midlife value",
        "runouts": "0 runouts (all 56 kept specimens failed; max N_b=46,051)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240 (sinusoidal); col1=eps_xx, col2=gamma_xy",
    },
    "S45C": {
        "citation": "Kim, K. S., Park, J. C., & Lee, J. W. (1999). J. Eng. Mater. Technol., 121(3), 286-293. DOI: 10.1115/1.2812377",
        "upstream_life_unit": "cycles N_f (=N_b) for CA paths (AC, TC, CPRO, COP, B) and blocks N_b for VA/alternating blocks (AAT01-02, AP01-02, PVAR01, R01-02)",
        "conversion_to_Nb": "N_b = 10**log10_nf / 1.0 (AVAR/TVAR/PVAR02 excluded from CA U/T/P splits; AAT03 excluded for non-closure)",
        "failure_criterion": "Macro-crack / load-drop failure on MTS axial-torsional frame (0.5-1 Hz, tubular specimens)",
        "runouts": "0 runouts (all 31 kept specimens failed; max N_b=886,700)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240 (piecewise-linear triangular / block); col1=eps_xx, col2=gamma_xy",
    },
    "S460N": {
        "citation": "Jiang, Y., Hertel, O., & Vormwald, M. (2007). Int. J. Fatigue, 29(8), 1490-1502. DOI: 10.1016/j.ijfatigue.2006.10.028",
        "upstream_life_unit": "cycles / blocks N_b (1 block = 1 cycle for paths a-f, ten, tor; 1 slow cycle + 2 fast cycles for paths h 2:1 and i 1:2)",
        "conversion_to_Nb": "N_b = 10**log10_nf / 1.0 (Paths m static-preload excluded from pure-T; Path g excluded for non-closure)",
        "failure_criterion": "Technical crack initiation (~1 mm surface crack length on polished tubular specimens, 2 Hz)",
        "runouts": "0 runouts (all 34 kept specimens failed; max N_b=574,600)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240 (sinusoidal & piecewise-linear); col1=eps_xx, col2=gamma_xy",
    },
    "TC4": {
        "citation": "Wu, Z. R., Hu, X. T., & Song, Y. D. (2014). Int. J. Fatigue, 59, 170-175. DOI: 10.1016/j.ijfatigue.2013.09.001",
        "upstream_life_unit": "cycles N_f (single-cycle 1:1 paths -> N_b = N_f; verified: 60048, 69269, 47195, 20953 cycles)",
        "conversion_to_Nb": "N_b = 10**log10_nf / 1.0",
        "failure_criterion": "Load-drop / macro-crack failure on MTS 809 at 0.5-1.0 Hz (heat-treated tubular specimens)",
        "runouts": "0 runouts (all 38 specimens failed; max N_b=69,269)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240 (sinusoidal); col1=eps_xx, col2=gamma_xy",
    },
    "X5CrNi": {
        "citation": "Pejkowski, L., & Skibicki, D. (2019). Int. J. Fatigue, 128, 105202; verified row-by-row vs Table 4 of Scorza (2023), Metals 13(3), 636.",
        "upstream_life_unit": "reversals 2*N'_f = 2*min(N_a, N_t) for TC/TOR/IP/90/2-1/1-4/10-2/2-12; reversals 2*N_a (= 20*N_b) for 20-14 (verified to 4 sig. figs. vs Table 4)",
        "conversion_to_Nb": "/2 for TC/TOR/IP/90/2-1/1-4/10-2/2-12; /20 for 20-14 (k_eps=10, k_gam=7)",
        "failure_criterion": "5% (or greater) drop in axial load or torque relative to midlife value",
        "runouts": "0 runouts (all 63 specimens failed; max N_b=50,395)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240 (sinusoidal); col1=eps_xx, col2=gamma_xy",
    },
    "q235b": {
        "citation": "Zhang, X. (2013). Research on multiaxial low-cycle fatigue and life evaluation for Q235 steel. Master's thesis, Guangxi University.",
        "upstream_life_unit": "cycles N_f (single-cycle 1:1 paths -> N_b = N_f)",
        "conversion_to_Nb": "N_b = 10**log10_nf / 1.0",
        "failure_criterion": "Macro-crack / load-drop failure on MTS809-250KN at 1 Hz (tubular specimens)",
        "runouts": "0 runouts (all 37 kept specimens failed; max N_b=40,914)",
        "waveform_grid": "241 paired samples on uniform t_k/T = k/240 (sinusoidal & triangular L45/L90); col1=eps_xx, col2=gamma_xy",
    },
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dominant_harmonic(vals, max_k=40):
    """Return dominant integer harmonic k in 1..max_k of a closed periodic signal."""
    n = len(vals)
    if n < 4:
        return 1
    seq = vals[:-1] if abs(vals[0] - vals[-1]) < 1e-12 else vals
    m = len(seq)
    mean_v = sum(seq) / m
    centered = [v - mean_v for v in seq]
    if sum(v * v for v in centered) < 1e-24:
        return 0
    best_k, best_p = 1, -1.0
    two_pi_over_m = 2.0 * math.pi / m
    for k in range(1, min(max_k, m // 2) + 1):
        re = 0.0
        im = 0.0
        ang_step = two_pi_over_m * k
        for i, v in enumerate(centered):
            ang = ang_step * i
            re += v * math.cos(ang)
            im -= v * math.sin(ang)
        pwr = re * re + im * im
        if pwr > best_p:
            best_p = pwr
            best_k = k
    return best_k


def classify_initial(eps, gam):
    ea = 0.5 * (max(eps) - min(eps))
    ga = 0.5 * (max(gam) - min(gam))
    if ea > 1e-12 and ga < 1e-12:
        return "U", ea, ga
    if ga > 1e-12 and ea < 1e-12:
        return "T", ea, ga
    em = sum(eps) / len(eps)
    gm = sum(gam) / len(gam)
    en = [(v - em) / ea for v in eps]
    gn = [(v - gm) / ga for v in gam]
    se = math.sqrt(sum(v * v for v in en))
    sg = math.sqrt(sum(v * v for v in gn))
    corr = abs(sum(a * b for a, b in zip(en, gn)) / (se * sg)) if (se > 0 and sg > 0) else 0.0
    area = 0.5 * abs(sum(en[i] * gn[i + 1] - en[i + 1] * gn[i] for i in range(len(en) - 1)))
    if corr > 0.995 and area < 0.05:
        return "P", ea, ga
    return "NP", ea, ga


def conversion_divisor_to_Nb(alloy, fname):
    """Return exact divisor converting upstream 10**log10_nf to blocks-to-failure N_b."""
    if alloy == "CuZn37":
        return 2.0
    if alloy == "E235":
        return 4.0 if fname.startswith("E235-6-4-") else 2.0
    if alloy == "E355":
        return 14.0 if fname.startswith("E355-20-14-") else 2.0
    if alloy == "X5CrNi":
        return 20.0 if fname.startswith("X5CrNi-20-14-") else 2.0
    if alloy == "PA38":
        if "-ASN2a-" in fname:
            return 8.0
        if "-ASN4c-" in fname:
            return 16.0
        return 2.0
    return 1.0


def verified_program_class(alloy, fname, split, ke, kg):
    """Map specimen to its source-verified loading-program class (Point 4)."""
    if split in ("U", "T", "P"):
        return split
    # S45C (Kim, Park & Lee 1999): AAT, AP, PVAR, R01/R02 are piecewise alternating / variable-amplitude blocks,
    # NOT sinusoidal asynchronous multi-frequency paths.
    if alloy == "S45C" and any(fname.startswith(p) for p in ("S45C-AAT", "S45C-AP", "S45C-PVAR", "S45C-R0")):
        return "NP_block_va"
    if ke != kg:
        return "NP_async"
    return "NP_sync"


def write_deterministic_gz(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    raw = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with gzip.GzipFile(path, mode="wb", mtime=0) as gz:
        gz.write(raw)
    return sha256_file(path)


def opaque_id(salt, key):
    return hashlib.sha256(f"{salt}:{key}".encode("utf-8")).hexdigest()[:16]


def build_from_zip(zip_path, out_dir, private_out_dir=None):
    actual_sha = sha256_file(zip_path)
    if actual_sha != UPSTREAM_SHA256:
        raise ValueError(f"SHA-256 mismatch: got {actual_sha}, expected {UPSTREAM_SHA256}")

    with zipfile.ZipFile(zip_path) as zf:
        strain_map = {
            os.path.basename(n): n
            for n in zf.namelist()
            if "/All data_Strain/" in n and n.endswith(".csv")
        }
        table_path = (
            "A Deep Learning Dataset for Metal Multiaxial Fatigue Life Prediction/"
            "data_all_strain-controlled.csv"
        )
        txt = zf.read(table_path).decode("utf-8-sig", errors="replace")
        rows = list(csv.reader(io.StringIO(txt)))

        by_key = defaultdict(list)
        for r in rows[1:]:
            if not r or not r[0].strip():
                continue
            fname = r[0].strip()
            E = float(r[1].strip())
            TS = float(r[2].strip())
            YS = float(r[3].strip())
            nu = float(r[4].strip())
            log_nf_raw = float(r[6].strip())
            raw_bytes = zf.read(strain_map[fname])
            raw = raw_bytes.decode("utf-8-sig", errors="replace")
            eps, gam = [], []
            for ln in raw.splitlines():
                parts = [p.strip() for p in ln.split(",") if p.strip() != ""]
                if len(parts) >= 2:
                    try:
                        eps.append(float(parts[0]))
                        gam.append(float(parts[1]))
                    except ValueError:
                        pass
            split0, ea, ga = classify_initial(eps, gam)
            prefix = fname.split("-")[0]
            by_key[(E, TS, YS, nu)].append({
                "fname": fname,
                "prefix": prefix,
                "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "E_GPa": E,
                "TS_MPa": TS,
                "YS_MPa": YS,
                "nu": nu,
                "log10_nf_raw": log_nf_raw,
                "split0": split0,
                "ea": ea,
                "ga": ga,
                "eps": eps,
                "gam": gam,
            })

    excluded_file_log = {}
    excluded_alloy_log = {}
    repaired_file_log = {}
    alloys_all = {}

    for key, items in sorted(by_key.items(), key=lambda kv: Counter(x["prefix"] for x in kv[1]).most_common(1)[0][0]):
        cnt = Counter(x["split0"] for x in items)
        if not (cnt["U"] >= 3 and cnt["T"] >= 2 and cnt["NP"] >= 3):
            continue
        alloy_name = Counter(x["prefix"] for x in items).most_common(1)[0][0]
        if alloy_name in EXCLUDED_ALLOYS:
            excluded_alloy_log[alloy_name] = {
                "n_specimens": len(items),
                "reason": EXCLUDED_ALLOYS[alloy_name],
            }
            continue

        kept = []
        for it in sorted(items, key=lambda z: z["fname"]):
            fn = it["fname"]
            if fn in EXCLUDED_FILES:
                excluded_file_log[fn] = EXCLUDED_FILES[fn]
                continue
            if fn.startswith("CuZn37-NPR3-") or fn.startswith("CuZn37-NPR4-"):
                excluded_file_log[fn] = (
                    "pi/2 waveform scaling artifact: CSV strain amplitudes are exactly pi/2 (1.5708x) "
                    "larger than nominal filename amplitudes."
                )
                continue
            if alloy_name == "PA38" and "-ASN5-" in fn:
                excluded_file_log[fn] = (
                    "Frequency-program mismatch & ambiguous channel target: upstream CSV encodes k_eps=7, k_gam=10 "
                    "(f_gam/f_eps=10/7) vs published Pejkowski & Skibicki (2019) ASN5 (f_gam/f_eps=0.70, k_eps=10, k_gam=7)."
                )
                continue
            if alloy_name == "CuZn37" and "-NPR2-" in fn and fn != "CuZn37-NPR2-0.0023-0.0040.csv":
                excluded_file_log[fn] = (
                    "Frequency-ratio encoding swap: upstream CSV encodes k_eps=2, k_gam=1 (duplicating NPR1) "
                    "instead of k_eps=1, k_gam=2 as in CuZn37-NPR2-0.0023-0.0040.csv."
                )
                continue

            eps = list(it["eps"])
            gam = list(it["gam"])
            split = it["split0"]

            # Point 2: Reconcile HRB335-0.00693.csv with published pure-torsion test
            if fn == "HRB335-0.00693.csv":
                eps = [0.0] * 241
                gam = [round(0.00693 * math.sin(2.0 * math.pi * k / 240.0), 10) for k in range(241)]
                gam[-1] = gam[0]
                split = "T"
                repaired_file_log[fn] = {
                    "upstream_csv_sha256": it["raw_sha256"],
                    "issue": (
                        "Upstream CSV was a bit-for-bit duplicate of 90-deg circular HRB335-90-0.004-00693.csv "
                        "(max|deps|=0, max|dgam|=0), while its target life N_f=3327 cycles matches the published "
                        "pure-torsion test (eps_a=0, gam_a=0.00693, replicates 3112/2170/4700, mean 3327 cycles; "
                        "Table 3 & Eq. (1) of Huang, Qin & Liang 2026, Buildings 16(3), 671 / Gang 2015)."
                    ),
                    "repaired_waveform": "eps_xx(t_k)=0, gamma_xy(t_k)=0.00693*sin(2*pi*k/240), k=0..240 (exact closure 0.0).",
                    "reassigned_split": "NP -> T (pure-torsion calibration; HRB335 T count 5 -> 6, R^2=0.9863).",
                }

            # Point 4: Repair 45mild-0.008-0.00693-11.csv 1-sample phase shift in gam
            if fn == "45mild-0.008-0.00693-11.csv":
                gam = [round(-0.00693 * math.cos(2.0 * math.pi * k / 240.0), 10) for k in range(241)]
                gam[-1] = gam[0]
                repaired_file_log[fn] = {
                    "upstream_csv_sha256": it["raw_sha256"],
                    "issue": (
                        "Upstream gam column was shifted forward by 1 sample (matching -0.00693*cos(2*pi*(k+1)/240) "
                        "to 5.0e-11 for k=0..239 with duplicated tail gam[239]=gam[240]=-0.00693, failing joint closure by 2.37e-6)."
                    ),
                    "repaired_waveform": "gamma_xy(t_k)=-0.00693*cos(2*pi*k/240), k=0..240 (aligned with eps_xx=0.008*sin(2*pi*k/240), exact closure 0.0).",
                    "reassigned_split": "unchanged (NP_sync).",
                }

            # Strict paired-grid and joint-closure assertions (Point 4)
            if len(eps) != 241 or len(gam) != 241:
                raise ValueError(f"{fn}: expected 241 paired samples, got ({len(eps)}, {len(gam)})")
            if abs(eps[0] - eps[-1]) > 1e-12 or abs(gam[0] - gam[-1]) > 1e-12:
                raise ValueError(
                    f"{fn}: failed joint closure (|deps|={abs(eps[0]-eps[-1]):.3e}, |dgam|={abs(gam[0]-gam[-1]):.3e})"
                )

            ea = 0.5 * (max(eps) - min(eps))
            ga = 0.5 * (max(gam) - min(gam))
            ke = dominant_harmonic(eps) if ea > 1e-12 else 0
            kg = dominant_harmonic(gam) if ga > 1e-12 else 0
            pcls = verified_program_class(alloy_name, fn, split, ke, kg)
            div = conversion_divisor_to_Nb(alloy_name, fn)
            log10_nb = round(it["log10_nf_raw"] - math.log10(div), 9)

            kept.append({
                "id": fn,
                "split": split,
                "program_class": pcls,
                "k_eps": ke,
                "k_gam": kg,
                "freq_ratio": round(float(max(ke, kg)) / float(min(ke, kg)), 6) if (pcls == "NP_async" and min(ke, kg) > 0) else 1.0,
                "eps_amp": round(ea, 10),
                "gam_amp": round(ga, 10),
                "upstream_log10_nf": it["log10_nf_raw"],
                "nb_conversion_divisor": div,
                "log10_nb": log10_nb,
                "eps": eps,
                "gam": gam,
            })

        E, TS, YS, nu = key
        alloys_all[alloy_name] = {
            "alloy": alloy_name,
            "partition": "dev" if alloy_name in DEV_ALLOYS else "holdout",
            "crystal_class": CRYSTAL_CLASS[alloy_name],
            "E_GPa": E,
            "TS_MPa": TS,
            "YS_MPa": YS,
            "nu": nu,
            "counts": dict(Counter(x["split"] for x in kept)),
            "program_counts": dict(Counter(x["program_class"] for x in kept)),
            "specimens": kept,
        }

    if set(alloys_all.keys()) != set(DEV_ALLOYS) | set(HOLDOUT_ALLOYS):
        raise ValueError(f"Alloy set mismatch: got {sorted(alloys_all.keys())}")

    # 1. Public Development Bundle (8 dev alloys WITH full log10_nb labels)
    dev_alloys_dict = {k: alloys_all[k] for k in DEV_ALLOYS}
    dev_bundle = {
        "schema_version": SCHEMA_VERSION,
        "partition": "public_dev",
        "life_unit": "N_b (complete repetitions of the supplied 241-point periodic loading block to failure)",
        "sampling_grid": "241 paired samples on uniform normalized block phase t_k/T = k/240, k=0..240, jointly closed",
        "strain_units": "eps_xx dimensionless (m/m); gamma_xy = 2*eps_xy engineering shear strain (rad)",
        "upstream_doi": UPSTREAM_DOI,
        "upstream_paper_doi": UPSTREAM_PAPER_DOI,
        "upstream_license": "CC-BY-4.0",
        "upstream_sha256": UPSTREAM_SHA256,
        "n_alloys": len(dev_alloys_dict),
        "n_specimens": sum(len(a["specimens"]) for a in dev_alloys_dict.values()),
        "split_totals": dict(Counter(s["split"] for a in dev_alloys_dict.values() for s in a["specimens"])),
        "program_totals": dict(Counter(s["program_class"] for a in dev_alloys_dict.values() for s in a["specimens"])),
        "alloys": dev_alloys_dict,
    }
    dev_path = os.path.join(out_dir, "mfx_dev_v2.json.gz")
    dev_sha = write_deterministic_gz(dev_path, dev_bundle)

    # 2. Public Holdout Inputs Bundle (7 holdout alloys, ANONYMIZED, ZERO P/NP labels!)
    # 3. Private Holdout Labels Bundle (keyed by opaque alloy_code & specimen_code)
    holdout_inputs_alloys = {}
    holdout_labels_alloys = {}
    for idx_a, an in enumerate(HOLDOUT_ALLOYS, start=1):
        ad = alloys_all[an]
        acode = f"H{idx_a:02d}_{opaque_id('mfx-v2-alloy', an)[:8]}"
        cal_out = []
        test_in_out = []
        test_lbl_out = {}
        for s in ad["specimens"]:
            if s["split"] in ("U", "T"):
                cal_out.append({
                    "cal_id": opaque_id("mfx-v2-cal", f"{an}:{s['id']}"),
                    "split": s["split"],
                    "eps": s["eps"],
                    "gam": s["gam"],
                    "log10_nb": s["log10_nb"],
                })
            else:
                tid = opaque_id("mfx-v2-test", f"{an}:{s['id']}")
                test_in_out.append({
                    "test_id": tid,
                    "eps": s["eps"],
                    "gam": s["gam"],
                })
                test_lbl_out[tid] = {
                    "specimen_id": s["id"],
                    "split": s["split"],
                    "program_class": s["program_class"],
                    "k_eps": s["k_eps"],
                    "k_gam": s["k_gam"],
                    "log10_nb": s["log10_nb"],
                }
        # Sort anonymized test entries by test_id so file ordering conveys zero split/amplitude info
        test_in_out.sort(key=lambda z: z["test_id"])
        holdout_inputs_alloys[acode] = {
            "alloy_code": acode,
            "alloy_meta": {
                "E_GPa": ad["E_GPa"],
                "TS_MPa": ad["TS_MPa"],
                "YS_MPa": ad["YS_MPa"],
                "nu": ad["nu"],
            },
            "cal_records": cal_out,
            "test_paths": test_in_out,
        }
        holdout_labels_alloys[acode] = {
            "alloy_code": acode,
            "alloy": an,
            "crystal_class": ad["crystal_class"],
            "test_labels": test_lbl_out,
        }

    holdout_inputs_bundle = {
        "schema_version": SCHEMA_VERSION,
        "partition": "independent_holdout_inputs_only",
        "contains_test_labels": False,
        "life_unit": dev_bundle["life_unit"],
        "sampling_grid": dev_bundle["sampling_grid"],
        "strain_units": dev_bundle["strain_units"],
        "upstream_doi": UPSTREAM_DOI,
        "upstream_license": "CC-BY-4.0",
        "n_alloys": len(holdout_inputs_alloys),
        "n_cal": sum(len(a["cal_records"]) for a in holdout_inputs_alloys.values()),
        "n_test": sum(len(a["test_paths"]) for a in holdout_inputs_alloys.values()),
        "alloys": holdout_inputs_alloys,
    }
    holdout_inputs_path = os.path.join(out_dir, "mfx_holdout_inputs_v2.json.gz")
    holdout_inputs_sha = write_deterministic_gz(holdout_inputs_path, holdout_inputs_bundle)

    holdout_labels_bundle = {
        "schema_version": SCHEMA_VERSION,
        "partition": "private_holdout_labels",
        "holdout_inputs_sha256": holdout_inputs_sha,
        "life_unit": dev_bundle["life_unit"],
        "n_alloys": len(holdout_labels_alloys),
        "split_totals": dict(
            Counter(
                lbl["split"]
                for a in holdout_labels_alloys.values()
                for lbl in a["test_labels"].values()
            )
        ),
        "program_totals": dict(
            Counter(
                lbl["program_class"]
                for a in holdout_labels_alloys.values()
                for lbl in a["test_labels"].values()
            )
        ),
        "alloys": holdout_labels_alloys,
    }
    # Compute cryptographic SHA-256 commitment for private labels (even if not written to repo)
    tmp_labels_bytes = io.BytesIO()
    with gzip.GzipFile(fileobj=tmp_labels_bytes, mode="wb", mtime=0) as gz:
        gz.write(json.dumps(holdout_labels_bundle, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    holdout_labels_sha = hashlib.sha256(tmp_labels_bytes.getvalue()).hexdigest()

    if private_out_dir:
        os.makedirs(private_out_dir, exist_ok=True)
        priv_path = os.path.join(private_out_dir, "mfx_holdout_labels_v2.json.gz")
        with open(priv_path, "wb") as fp:
            fp.write(tmp_labels_bytes.getvalue())
        print(f"Wrote PRIVATE holdout labels to {priv_path} (SHA256={holdout_labels_sha})")

    # 4. Audit & Provenance Manifest
    all_specs = [s for a in alloys_all.values() for s in a["specimens"]]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "upstream_doi": UPSTREAM_DOI,
        "upstream_paper_doi": UPSTREAM_PAPER_DOI,
        "upstream_license": "CC-BY-4.0",
        "upstream_zip_sha256": UPSTREAM_SHA256,
        "common_physical_life_unit": dev_bundle["life_unit"],
        "sampling_grid_spec": dev_bundle["sampling_grid"],
        "strain_units_spec": dev_bundle["strain_units"],
        "bundles": {
            "public_dev": {
                "file": "mfx_dev_v2.json.gz",
                "sha256": dev_sha,
                "alloys": list(DEV_ALLOYS),
                "n_specimens": dev_bundle["n_specimens"],
                "split_totals": dev_bundle["split_totals"],
                "program_totals": dev_bundle["program_totals"],
            },
            "independent_holdout_inputs": {
                "file": "mfx_holdout_inputs_v2.json.gz",
                "sha256": holdout_inputs_sha,
                "contains_test_labels": False,
                "alloys": list(HOLDOUT_ALLOYS),
                "n_cal": holdout_inputs_bundle["n_cal"],
                "n_test": holdout_inputs_bundle["n_test"],
            },
            "private_holdout_labels": {
                "file": "mfx_holdout_labels_v2.json.gz (NOT committed to public repo)",
                "sha256_commitment": holdout_labels_sha,
                "split_totals": holdout_labels_bundle["split_totals"],
                "program_totals": holdout_labels_bundle["program_totals"],
            },
        },
        "total_alloys": len(alloys_all),
        "total_specimens": len(all_specs),
        "total_split_counts": dict(Counter(s["split"] for s in all_specs)),
        "total_program_counts": dict(Counter(s["program_class"] for s in all_specs)),
        "alloys_summary": {
            k: {
                "partition": v["partition"],
                "crystal_class": v["crystal_class"],
                "E_GPa": v["E_GPa"],
                "TS_MPa": v["TS_MPa"],
                "YS_MPa": v["YS_MPa"],
                "nu": v["nu"],
                "counts": v["counts"],
                "program_counts": v["program_counts"],
            }
            for k, v in alloys_all.items()
        },
        "source_provenance": SOURCE_PROVENANCE,
        "repaired_files_count": len(repaired_file_log),
        "repaired_files": dict(sorted(repaired_file_log.items())),
        "excluded_files_count": len(excluded_file_log),
        "excluded_files": dict(sorted(excluded_file_log.items())),
        "excluded_alloys": excluded_alloy_log,
    }
    manifest_path = os.path.join(out_dir, "audit_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2, sort_keys=True)
        fp.write("\n")

    print(f"Built {dev_path} ({os.path.getsize(dev_path)/1024:.1f} KB), SHA256={dev_sha}")
    print(f"Built {holdout_inputs_path} ({os.path.getsize(holdout_inputs_path)/1024:.1f} KB), SHA256={holdout_inputs_sha}")
    print(f"Private holdout labels SHA256 commitment = {holdout_labels_sha}")
    print(f"Total kept={len(all_specs)} | Splits={manifest['total_split_counts']} | Programs={manifest['total_program_counts']}")
    print(f"Repaired={len(repaired_file_log)}, Excluded files={len(excluded_file_log)}, Excluded alloys={len(excluded_alloy_log)}")


def main():
    ap = argparse.ArgumentParser(description="Build audited MFX-NP-15 v2 Dev/Holdout benchmark bundles.")
    ap.add_argument("--zip", dest="zip_path", default=None, help="Path to local Materials Cloud ad-xk zip.")
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)), help="Public data output dir.")
    ap.add_argument(
        "--private-out",
        default=None,
        help="Optional separate directory outside the public repo to emit private holdout labels.",
    )
    args = ap.parse_args()

    zip_path = args.zip_path
    if zip_path is None:
        zip_path = os.path.join(args.out_dir, "_upstream_mc_adxk.zip")
        if not os.path.exists(zip_path):
            print(f"Downloading {UPSTREAM_DOI} ...")
            req = urllib.request.Request(UPSTREAM_URL, headers={"User-Agent": "multiaxial-np-benchmark/2.0"})
            data = urllib.request.urlopen(req, timeout=90).read()
            with open(zip_path, "wb") as fp:
                fp.write(data)
    build_from_zip(zip_path, args.out_dir, private_out_dir=args.private_out)


if __name__ == "__main__":
    main()
