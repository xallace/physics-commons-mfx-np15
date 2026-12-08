import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import check


class TestMFXNP15(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = check.load_bundle()

    def test_bundle_integrity_and_counts(self):
        self.assertEqual(self.bundle["n_alloys"], 15)
        self.assertEqual(self.bundle["n_specimens"], 625)
        self.assertEqual(self.bundle["split_totals"], {"U": 103, "T": 105, "P": 100, "NP": 317})
        self.assertEqual(self.bundle["np_sync_total"], 156)
        self.assertEqual(self.bundle["np_async_total"], 161)

    def test_selftest(self):
        check._selftest(self.bundle)


if __name__ == "__main__":
    unittest.main()
