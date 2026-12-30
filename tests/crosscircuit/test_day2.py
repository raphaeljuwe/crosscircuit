import json, os, sys, tempfile, unittest
sys.path.insert(0, "src")
from crosscircuit.actions import MATURITY
from crosscircuit.actions.edit import rank_one_delta
from crosscircuit.circuit import CircuitArtifact, Component
from crosscircuit.export import verify_export, ExportAuditError
from crosscircuit.adapters.qwen25vl import Qwen25VLAdapter, NotEvaluable

class Day2(unittest.TestCase):
    def circuit(self):
        return CircuitArtifact("m", "rest", "x",
            [Component("sae_feature", 18, "mlp_out", 10)],
            evaluation_item_ids=[1, 2])

    def test_tiers_honest(self):
        self.assertIn("experimental", MATURITY["quantize"])
        self.assertIn("diagnostic", MATURITY["steer"])

    def test_rank_one(self):
        d = rank_one_delta([1.0, 0.0], [0.0, 0.0], [2.0, 4.0])
        self.assertEqual(d, [[2.0, 0.0], [4.0, 0.0]])

    def test_adapter_refuses_fabrication(self):
        a = Qwen25VLAdapter("Qwen/Qwen2.5-VL-3B-Instruct")  # no frozen artifact: must refuse
        with self.assertRaises(NotEvaluable):
            a.discover(None, "x")
        with self.assertRaises(NotEvaluable):
            a.evaluate_records(self.circuit(), None)

    def test_export_audit_blocks_fake_audited(self):
        with tempfile.TemporaryDirectory() as d:
            json.dump({}, open(os.path.join(d, "config.json"), "w"))
            json.dump({"audit_status": "AUDITED",
                       "evaluation": {"verdict": "INCONCLUSIVE"}},
                      open(os.path.join(d, "crosscircuit_provenance.json"), "w"))
            with self.assertRaises(ExportAuditError):
                verify_export(d)

    def test_export_unaudited_stamped_ok(self):
        with tempfile.TemporaryDirectory() as d:
            json.dump({}, open(os.path.join(d, "config.json"), "w"))
            json.dump({"audit_status": "UNAUDITED",
                       "evaluation": {"verdict": "INCONCLUSIVE"}},
                      open(os.path.join(d, "crosscircuit_provenance.json"), "w"))
            r = verify_export(d, reload_fn=lambda p: {"RER": 0.5},
                              expected_metrics={"RER": 0.5})
            self.assertTrue(r["reloaded"])

if __name__ == "__main__":
    unittest.main()
