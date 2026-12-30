import unittest, os
from crosscircuit import Pipeline
from crosscircuit.export import verify_fresh_process
class TestDay2Complete(unittest.TestCase):
    def test_ledger_and_fresh_reload(self):
        p = Pipeline("fake-vlm", task="rest"); p.discover()
        p.evaluate(norm_ratios={"10": 1.0, "11": 1.1}, explained_variance=0.9)
        r = p.act("steer", site="mlp_out:18", strength=1.0)
        self.assertEqual(r.ledger_entry["label"], "AUDITED_ACTION")
        self.assertAlmostEqual(r.ledger_entry["delta"]["RER"], 0.2)
        p.export("/tmp/crosscircuit-day2")
        for f in ("config.json","crosscircuit_provenance.json","circuit_artifact.json","ledger.json","README.md"):
            self.assertTrue(os.path.exists("/tmp/crosscircuit-day2/" + f), f)
        v = verify_fresh_process("/tmp/crosscircuit-day2")
        self.assertTrue(v["reloaded"] and v["fresh_process"])
    def test_capabilities(self):
        from crosscircuit.adapters.qwen25vl import Qwen25VLAdapter
        for k in ("load","capture","discover","steer","ablate","prune","quantize","edit","lora","export"):
            self.assertIn(k, Qwen25VLAdapter.capabilities)
if __name__ == "__main__":
    unittest.main()
