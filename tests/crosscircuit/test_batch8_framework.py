import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))

from crosscircuit import Pipeline
from crosscircuit.actions.base import GateRefused
from crosscircuit.discovery.from_artifacts import (
    circuit_from_batch8, BATCH8_NORM_RATIOS,
)
from crosscircuit.evaluate.pillars import evaluate_circuit

class TestBatch8Framework(unittest.TestCase):
    def test_batch8_discovered_evaluated_refused(self):
        pipe = Pipeline("Qwen/Qwen2.5-VL-7B-Instruct", task="rest")
        circuit = circuit_from_batch8()
        pipe.discover(circuit=circuit)

        self.assertEqual(
            [c.index for c in circuit.components],
            [15589, 6606, 2071, 15056, 7044],
        )
        self.assertTrue(all(
            c.layer == 18 and c.site == "mlp_out"
            for c in circuit.components
        ))

        pipe.evaluation = evaluate_circuit(
            circuit, records=[], norm_ratios=BATCH8_NORM_RATIOS
        )
        self.assertEqual(pipe.evaluation["verdict"], "INCONCLUSIVE")

        with self.assertRaises(GateRefused):
            pipe.act("steer", alpha=1.0)
        with self.assertRaises(GateRefused):
            pipe.export("/tmp/batch8_checkpoint")

if __name__ == "__main__":
    unittest.main()