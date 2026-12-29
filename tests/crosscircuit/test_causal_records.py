import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))

from crosscircuit.evaluate.faithfulness import score_gap_closed
from crosscircuit.evaluate.from_causal_records import (
    load_causal_records, to_scoring_records, summarise,
)
from crosscircuit.evaluate.faithfulness import score_circuit

@unittest.skipUnless(
    os.path.exists("fixtures/causal_records_7b.json"),
    "causal records not present",
)
class TestCausalRecords(unittest.TestCase):
    def test_conversion(self):
        records, meta = load_causal_records()
        self.assertEqual(len(records), 1104)
        self.assertEqual(meta["status"], "inconclusive")

        scoring = to_scoring_records(records)
        self.assertEqual(len(scoring), 46)
        self.assertTrue(all(
            set(r) >= {"full", "circuit_only",
                       "circuit_removed", "baseline"}
            for r in scoring
        ))

        scores = score_circuit(scoring)
        self.assertEqual(
            set(scores),
            {"faithfulness", "completeness", "minimality"},
        )
        print("batch8 scores:", scores)
        gap = score_gap_closed(scoring)
        self.assertEqual(gap["scoring"], "gap_closed_excess_over_random")
        self.assertEqual(gap["gap_floor"], 0.5)
        self.assertIsNone(gap["minimality"])
        print("batch8 gap-closed scores:", gap)

    def test_summary_has_random_control(self):
        records, _ = load_causal_records()
        summary = summarise(records)
        self.assertIn("sufficiency/feature_set", summary)
        self.assertIn("sufficiency/random_k", summary)
        self.assertIn(
            "sufficiency/feature_set_minus_random_k", summary
        )

if __name__ == "__main__":
    unittest.main()