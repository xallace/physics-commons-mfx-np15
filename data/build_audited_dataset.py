#!/usr/bin/env python3
"""
Deterministic builder and SHA-256 verifier for the audited multiaxial
non-proportional fatigue benchmark corpus (Materials Cloud ad-xk, CC BY 4.0).

Pure Python stdlib — zero third-party dependencies.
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

UPSTREAM_DOI = "10.24435/materialscloud:ad-xk"
UPSTREAM_URL = (
    "https://archive.materialscloud.org/api/records/ed9q1-h0m33/files/"
    "A%20Deep%20Learning%20Dataset%20for%20Metal%20Multiaxial%20Fatigue%20Life%20Prediction_2nd_revised.zip/content"
)
UPSTREAM_SHA256 = "f657869967484e112989d7875493b85f0ffef8711a4b4d539c6b0903857b2dc9"

# Verified upstream-corrupted specimen files (documented in audit_manifest.json)
EXCLUDED_FILES = {
    "AZ31B-1-0.0045.csv": "10x decimal typo: CSV eps_a=0.04500 vs filename 0.0045 (log10 Nf=4.055)",
    "E355-0-0.0104.csv": "10x decimal typo: CSV gam_a=0.00104 vs filename 0.0104 (log10 Nf=3.688)",
    "PA38-T6-ASN2a-0.0019-0.0933.csv": "28x decimal typo: CSV gam_a=0.09330 with log10 Nf=5.233",
}

EXCLUDED_ALLOYS = {
    "1Cr18Ni9T": (
        "Shear-strain unit inconsistency: pure-torsion/uniaxial amplitude ratio at Nf=10^4 is 1.234 "
        "(vs [1.515, 2.996] for all other 15 alloys) and NP filenames encode equivalent strain with 1/sqrt(2) scaling."
    ),
}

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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dominant_harmonic(vals, max_k=12):
    """Return dominant integer harmonic k in 1..max_k of a periodic closed signal."""
    n = len(vals)
    if n < 4:
        return 1
    # Drop duplicate closing endpoint if periodic
    seq = vals[:-1] if abs(vals[0] - vals[-1]) < 1e-12 else vals
    m = len(seq)
    mean_v = sum(seq) / m
    centered = [v - mean_v for v in seq]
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


def classify_path(eps, gam):
    ea = 0.5 * (max(eps) - min(eps))
    ga = 0.5 * (max(gam) - min(gam))
    if ea > 1e-12 and ga < 1e-12:
        return "U", False, 1.0, ea, ga
    if ga > 1e-12 and ea < 1e-12:
        return "T", False, 1.0, ea, ga
    em = sum(eps) / len(eps)
    gm = sum(gam) / len(gam)
    en = [(v - em) / ea for v in eps]
    gn = [(v - gm) / ga for v in gam]
    se = math.sqrt(sum(v * v for v in en))
    sg = math.sqrt(sum(v * v for v in gn))
    corr = abs(sum(a * b for a, b in zip(en, gn)) / (se * sg)) if (se > 0 and sg > 0) else 0.0
    area = 0.5 * abs(sum(en[i] * gn[i + 1] - en[i + 1] * gn[i] for i in range(len(en) - 1)))
    if corr > 0.995 and area < 0.05:
        return "P", False, 1.0, ea, ga
    ke = dominant_harmonic(eps)
    kg = dominant_harmonic(gam)
    is_async = (ke != kg)
    fr = float(max(ke, kg)) / float(min(ke, kg)) if is_async else 1.0
    return "NP", is_async, fr, ea, ga


def build_from_zip(zip_path, out_dir):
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
            log_nf = float(r[6].strip())
            raw = zf.read(strain_map[fname]).decode("utf-8-sig", errors="replace")
            eps, gam = [], []
            for ln in raw.splitlines():
                parts = [p.strip() for p in ln.split(",") if p.strip() != ""]
                if len(parts) >= 2:
                    try:
                        eps.append(float(parts[0]))
                        gam.append(float(parts[1]))
                    except ValueError:
                        pass
            ptype, is_async, fr, ea, ga = classify_path(eps, gam)
            prefix = fname.split("-")[0]
            by_key[(E, TS, YS, nu)].append({
                "fname": fname,
                "prefix": prefix,
                "E_GPa": E,
                "TS_MPa": TS,
                "YS_MPa": YS,
                "nu": nu,
                "log10_nf": log_nf,
                "ptype": ptype,
                "is_async": is_async,
                "freq_ratio": fr,
                "ea": ea,
                "ga": ga,
                "eps": eps,
                "gam": gam,
            })

    # Identify qualifying alloys (>=3 U, >=2 T, >=3 NP)
    excluded_file_log = {}
    excluded_alloy_log = {}
    alloys_out = {}

    for key, items in sorted(by_key.items(), key=lambda kv: Counter(x["prefix"] for x in kv[1]).most_common(1)[0][0]):
        cnt = Counter(x["ptype"] for x in items)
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
            kept.append({
                "id": fn,
                "split": it["ptype"],
                "is_async": it["is_async"],
                "freq_ratio": it["freq_ratio"],
                "eps_amp": round(it["ea"], 10),
                "gam_amp": round(it["ga"], 10),
                "log10_nf": it["log10_nf"],
                "eps": it["eps"],
                "gam": it["gam"],
            })

        E, TS, YS, nu = key
        alloys_out[alloy_name] = {
            "alloy": alloy_name,
            "crystal_class": CRYSTAL_CLASS[alloy_name],
            "E_GPa": E,
            "TS_MPa": TS,
            "YS_MPa": YS,
            "nu": nu,
            "counts": dict(Counter(x["split"] for x in kept)),
            "n_np_sync": sum(1 for x in kept if x["split"] == "NP" and not x["is_async"]),
            "n_np_async": sum(1 for x in kept if x["split"] == "NP" and x["is_async"]),
            "specimens": kept,
        }

    bundle = {
        "schema_version": "multiaxial-np-v1",
        "upstream_doi": UPSTREAM_DOI,
        "upstream_paper_doi": "10.1038/s41597-024-03862-4",
        "upstream_license": "CC-BY-4.0",
        "upstream_sha256": UPSTREAM_SHA256,
        "n_alloys": len(alloys_out),
        "n_specimens": sum(len(a["specimens"]) for a in alloys_out.values()),
        "split_totals": dict(Counter(s["split"] for a in alloys_out.values() for s in a["specimens"])),
        "np_sync_total": sum(a["n_np_sync"] for a in alloys_out.values()),
        "np_async_total": sum(a["n_np_async"] for a in alloys_out.values()),
        "alloys": alloys_out,
    }

    os.makedirs(out_dir, exist_ok=True)
    bundle_path = os.path.join(out_dir, "multiaxial_np_v1.json.gz")
    raw_json = json.dumps(bundle, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with gzip.GzipFile(bundle_path, mode="wb", mtime=0) as gz:
        gz.write(raw_json)
    bundle_sha = sha256_file(bundle_path)

    manifest = {
        "schema_version": "multiaxial-np-v1",
        "upstream_doi": UPSTREAM_DOI,
        "upstream_paper_doi": "10.1038/s41597-024-03862-4",
        "upstream_license": "CC-BY-4.0",
        "upstream_zip_sha256": UPSTREAM_SHA256,
        "bundle_file": "multiaxial_np_v1.json.gz",
        "bundle_sha256": bundle_sha,
        "n_alloys": bundle["n_alloys"],
        "n_specimens": bundle["n_specimens"],
        "split_totals": bundle["split_totals"],
        "np_sync_total": bundle["np_sync_total"],
        "np_async_total": bundle["np_async_total"],
        "alloys_summary": {
            k: {
                "crystal_class": v["crystal_class"],
                "E_GPa": v["E_GPa"],
                "TS_MPa": v["TS_MPa"],
                "YS_MPa": v["YS_MPa"],
                "nu": v["nu"],
                "counts": v["counts"],
                "n_np_sync": v["n_np_sync"],
                "n_np_async": v["n_np_async"],
            }
            for k, v in alloys_out.items()
        },
        "excluded_files_count": len(excluded_file_log),
        "excluded_files": dict(sorted(excluded_file_log.items())),
        "excluded_alloys": excluded_alloy_log,
    }
    manifest_path = os.path.join(out_dir, "audit_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2, sort_keys=True)
        fp.write("\n")

    print(f"Built {bundle_path} ({os.path.getsize(bundle_path)/1024:.1f} KB), SHA256={bundle_sha}")
    print(f"Alloys={bundle['n_alloys']}, Specimens={bundle['n_specimens']}, Splits={bundle['split_totals']}, sync={bundle['np_sync_total']}, async={bundle['np_async_total']}")
    print(f"Excluded files={len(excluded_file_log)}, Excluded alloys={len(excluded_alloy_log)}")


def main():
    ap = argparse.ArgumentParser(description="Build audited multiaxial fatigue benchmark dataset.")
    ap.add_argument("--zip", dest="zip_path", default=None, help="Path to local Materials Cloud ad-xk zip.")
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)), help="Output directory.")
    args = ap.parse_args()

    zip_path = args.zip_path
    if zip_path is None:
        zip_path = os.path.join(args.out_dir, "_upstream_mc_adxk.zip")
        if not os.path.exists(zip_path):
            print(f"Downloading {UPSTREAM_DOI} ...")
            req = urllib.request.Request(UPSTREAM_URL, headers={"User-Agent": "multiaxial-np-benchmark/1.0"})
            data = urllib.request.urlopen(req, timeout=90).read()
            with open(zip_path, "wb") as fp:
                fp.write(data)
    build_from_zip(zip_path, args.out_dir)


if __name__ == "__main__":
    main()
