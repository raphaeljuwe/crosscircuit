import sys, os, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))

from crosscircuit import Pipeline
from crosscircuit.actions.base import GateRefused
from crosscircuit.circuit import CircuitArtifact, Component

class TestDay1(unittest.TestCase):
    def test_true_passes_acts_and_exports(self):
        p = Pipeline("fake-vlm", task="rest")
        p.discover()
        self.assertEqual(
            p.evaluate(norm_ratios={"10": 1.0, "11": 1.1},
                       explained_variance=0.9)["verdict"], "PASS")
        p.act("steer", alpha=1.0)
        with tempfile.TemporaryDirectory() as d:
            p.export(os.path.join(d, "ckpt"))
            self.assertTrue(os.path.exists(
                os.path.join(d, "ckpt", "crosscircuit_provenance.json")
            ))

    def test_batch8_like_refused(self):
        p = Pipeline("fake-vlm", task="rest")
        p.discover()
        ev = p.evaluate(norm_ratios={"15589": 145.4})
        self.assertEqual(ev["verdict"], "INCONCLUSIVE")
        with self.assertRaises(GateRefused):
            p.act("steer")

    def test_circular_not_evaluable(self):
        p = Pipeline("fake-vlm", task="rest")
        circuit = CircuitArtifact(
            "fake-vlm", "rest", "x",
            [Component("sae_feature", 18, "mlp_out", 10)],
            selection_item_ids=p.task.evaluation_ids,
            evaluation_item_ids=p.task.evaluation_ids,
        )
        p.discover(circuit=circuit)
        self.assertEqual(p.evaluate()["verdict"], "NOT_EVALUABLE")

    def test_missing_and_spurious(self):
        cases = [([10], "completeness"), ([10, 11, 99], "minimality")]
        for features, key in cases:
            p = Pipeline("fake-vlm", task="rest")
            circuit = CircuitArtifact(
                "fake-vlm", "rest", "x",
                [Component("sae_feature", 18, "mlp_out", i)
                 for i in features],
                selection_item_ids=p.task.selection_ids,
                evaluation_item_ids=p.task.evaluation_ids,
            )
            p.discover(circuit=circuit)
            self.assertLess(p.evaluate()["scores"][key], 0.6)

if __name__ == "__main__":
    unittest.main()