import json
import math
import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import check


class TestMFXNP15v2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev_bundle, cls.dev_sha = check.load_gz_json(
            check.DEFAULT_DEV_BUNDLE, check.EXPECTED_DEV_SHA256
        )
        cls.ho_inputs, cls.ho_sha = check.load_gz_json(
            check.DEFAULT_HOLDOUT_INPUTS, check.EXPECTED_HOLDOUT_INPUTS_SHA256
        )
        with open(os.path.join(REPO, "data", "audit_manifest.json"), encoding="utf-8") as fp:
            cls.manifest = json.load(fp)

    def test_bundle_sha256_counts_and_privacy(self):
        self.assertEqual(self.manifest["schema_version"], "multiaxial-np-v2")
        self.assertEqual(self.manifest["total_alloys"], 15)
        self.assertEqual(self.manifest["total_specimens"], 589)
        self.assertEqual(
            self.manifest["total_split_counts"],
            {"U": 100, "T": 98, "P": 98, "NP": 293},
        )
        self.assertEqual(
            self.manifest["total_program_counts"],
            {"U": 100, "T": 98, "P": 98, "NP_sync": 147, "NP_async": 139, "NP_block_va": 7},
        )
        self.assertEqual(self.manifest["excluded_files_count"], 58)
        self.assertEqual(self.manifest["repaired_files_count"], 2)

        dev_alloys = set(self.manifest["bundles"]["public_dev"]["alloys"])
        ho_alloys = set(self.manifest["bundles"]["independent_holdout_inputs"]["alloys"])
        self.assertEqual(len(dev_alloys), 8)
        self.assertEqual(len(ho_alloys), 7)
        self.assertEqual(dev_alloys & ho_alloys, set())

        # Holdout public inputs MUST NOT contain any test labels or split/program leakage
        self.assertIs(self.ho_inputs["contains_test_labels"], False)
        n_cal, n_test = 0, 0
        for acode, ad in self.ho_inputs["alloys"].items():
            self.assertNotIn("alloy", ad)
            n_cal += len(ad["cal_records"])
            n_test += len(ad["test_paths"])
            for tp in ad["test_paths"]:
                self.assertEqual(set(tp.keys()), {"test_id", "eps", "gam"})
        self.assertEqual(n_cal, 94)
        self.assertEqual(n_test, 152)

    def test_paired_grid_and_joint_closure_all_public_records(self):
        dev_count = 0
        for aname, ad in self.dev_bundle["alloys"].items():
            for s in ad["specimens"]:
                check.validate_closed_pair(s["eps"], s["gam"], label=f"dev:{aname}:{s['id']}")
                dev_count += 1
        self.assertEqual(dev_count, 343)

        for acode, ad in self.ho_inputs["alloys"].items():
            for c in ad["cal_records"]:
                check.validate_closed_pair(c["eps"], c["gam"], label=f"ho:{acode}:{c['cal_id']}")
            for tp in ad["test_paths"]:
                check.validate_closed_pair(tp["eps"], tp["gam"], label=f"ho:{acode}:{tp['test_id']}")

    def test_repaired_hrb335_and_45mild(self):
        repaired = self.manifest["repaired_files"]
        self.assertIn("HRB335-0.00693.csv", repaired)
        self.assertIn("45mild-0.008-0.00693-11.csv", repaired)
        self.assertEqual(self.manifest["alloys_summary"]["HRB335"]["counts"], {"U": 5, "T": 6, "NP": 12})

        # Verify repaired HRB335-0.00693 pure-torsion calibration record in holdout inputs
        hrb_entries = [
            ad for ad in self.ho_inputs["alloys"].values()
            if abs(ad["alloy_meta"]["E_GPa"] - 210.0) < 1e-6
            and abs(ad["alloy_meta"]["TS_MPa"] - 520.0) < 1e-6
        ]
        self.assertEqual(len(hrb_entries), 1)
        hrb_cal = hrb_entries[0]["cal_records"]
        self.assertEqual(len(hrb_cal), 11)  # 5 U + 6 T
        matched_t = [
            c for c in hrb_cal
            if max(abs(e) for e in c["eps"]) == 0.0
            and abs(0.5 * (max(c["gam"]) - min(c["gam"])) - 0.00693) < 1e-6
        ]
        self.assertEqual(len(matched_t), 1)
        self.assertAlmostEqual(matched_t[0]["log10_nb"], math.log10(3327.0), places=3)

        # Verify repaired 45mild-0.008-0.00693-11 in dev bundle
        s_45 = [
            s for s in self.dev_bundle["alloys"]["45mild"]["specimens"]
            if s["id"] == "45mild-0.008-0.00693-11.csv"
        ]
        self.assertEqual(len(s_45), 1)
        self.assertEqual(abs(s_45[0]["gam"][0] - s_45[0]["gam"][-1]), 0.0)
        self.assertAlmostEqual(s_45[0]["gam"][0], -0.00693, places=6)

    def test_source_provenance_and_life_conversions(self):
        prov = self.manifest["source_provenance"]
        self.assertEqual(len(prov), 15)
        required_keys = {
            "citation",
            "upstream_life_unit",
            "conversion_to_Nb",
            "failure_criterion",
            "runouts",
            "waveform_grid",
        }
        for alloy, entry in prov.items():
            self.assertTrue(required_keys.issubset(entry.keys()), f"Missing provenance keys for {alloy}")
            for k in required_keys:
                self.assertTrue(bool(entry[k]), f"Empty {k} for {alloy}")

        # Verify reversal-to-block divisors on all specimens in key multi-cycle dev families
        prefix_div_check = [
            ("E235", "E235-6-4-", 4.0),
            ("X5CrNi", "X5CrNi-20-14-", 20.0),
            ("PA38", "PA38-T6-ASN2a-", 8.0),
            ("PA38", "PA38-T6-ASN4c-", 16.0),
        ]
        for alloy, prefix, exp_div in prefix_div_check:
            matches = [
                s for s in self.dev_bundle["alloys"][alloy]["specimens"]
                if s["id"].startswith(prefix)
            ]
            self.assertGreater(len(matches), 0, f"No specimens found for {alloy}:{prefix}*")
            for m in matches:
                self.assertAlmostEqual(m["nb_conversion_divisor"], exp_div, places=6)
                self.assertAlmostEqual(
                    m["log10_nb"], m["upstream_log10_nf"] - math.log10(exp_div), places=5
                )

    def test_roll_closed_pair_and_unclosed_rejection(self):
        e = [math.sin(2.0 * math.pi * k / 240.0) for k in range(241)]
        g = [math.cos(2.0 * math.pi * k / 240.0) for k in range(241)]
        e[-1] = e[0]
        g[-1] = g[0]
        se, sg = check.roll_closed_pair(e, g, 57)
        check.validate_closed_pair(se, sg, label="rolled")
        self.assertAlmostEqual(se[0], e[57], places=12)
        self.assertAlmostEqual(sg[0], g[57], places=12)

        with self.assertRaises(ValueError):
            check.roll_closed_pair(e, g[:-1] + [0.5], 57)
        with self.assertRaises(ValueError):
            check.validate_closed_pair(e[:-1], g[:-1], label="short")

    def test_freeze_sha256_enforcement(self):
        tasks_dev, labels_dev = check._normalize_dev_to_tasks(self.dev_bundle)
        vm_path = os.path.join(REPO, "submissions", "baseline_von_mises.py")
        good_sha = check.sha256_file(vm_path)
        with self.assertRaises(ValueError):
            check.evaluate_tasks_isolated(
                vm_path, tasks_dev[:1], labels_dev, expected_solver_sha256="0" * 64
            )
        res = check.evaluate_tasks_isolated(
            vm_path, tasks_dev[:1], labels_dev, expected_solver_sha256=good_sha
        )
        self.assertTrue(res["isolated_worker"])
        self.assertEqual(res["solver_sha256"], good_sha)

    def test_selftest(self):
        check._selftest()


if __name__ == "__main__":
    unittest.main()
