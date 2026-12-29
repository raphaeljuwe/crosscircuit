import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))
from crosscircuit.evaluate.sae_quality import (
    quality_report, cap_verdict, norm_ratio_ok, to_markdown)

class TestSAEQuality(unittest.TestCase):
    def test_unmeasured_not_estimated(self):
        rows = quality_report()
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertIsNone(r["explained_variance"])
            self.assertIn("NOT MEASURED", r["status"])
        self.assertIsNone(rows[1]["norm_matching_ok"])
        self.assertIn("NOT MEASURED", to_markdown(rows))

    def test_batch8_norms_fail(self):
        self.assertFalse(quality_report()[0]["norm_matching_ok"])

    def test_cap_rule(self):
        self.assertEqual(cap_verdict("PASS", {"1": 145.4}, 0.9)[0],
                         "INCONCLUSIVE")
        self.assertEqual(cap_verdict("PASS", {"1": 1.2}, None)[0],
                         "INCONCLUSIVE")
        self.assertEqual(cap_verdict("PASS", {"1": 1.2}, 0.9),
                         ("PASS", []))
        self.assertFalse(norm_ratio_ok({}))

if __name__ == "__main__":
    unittest.main()
