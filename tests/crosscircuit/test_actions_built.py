import unittest
try:
    import torch
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "torch not in this venv")
class TestActionsBuilt(unittest.TestCase):
    def tiny(self):
        torch.manual_seed(0)
        return torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(),
                                   torch.nn.Linear(8, 4))
    def test_prune_zeroes(self):
        from crosscircuit.actions.prune import zero_out
        m = self.tiny(); r = zero_out(m, protected=("2",), fraction=0.5)
        self.assertIn("0", r); self.assertGreater(r["0"]["zeroed"], 0)
        self.assertEqual(int((m[0].weight == 0).sum()), r["0"]["zeroed"])
    def test_quantize(self):
        from crosscircuit.actions.quantize import quantize_dynamic
        q, r = quantize_dynamic(self.tiny())
        self.assertEqual(q(torch.randn(2, 8)).shape, (2, 4))
    def test_edit(self):
        from crosscircuit.actions.edit import apply_rank_one
        lin = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad(): lin.weight.zero_()
        apply_rank_one(lin, [1.0, 0.0], [0.0, 0.0], [2.0, 4.0])
        self.assertEqual(lin.weight.tolist(), [[2.0, 0.0], [4.0, 0.0]])
    def test_lora_train(self):
        from crosscircuit.actions.lora import wrap_lora, train_step
        m = self.tiny(); r = wrap_lora(m, ["0"], rank=2)
        self.assertEqual(r["replaced"], ["0"])
        self.assertTrue(all(".A" in n or ".B" in n for n in r["trainable"]))
        loss = train_step(m, torch.randn(4, 8), torch.randn(4, 4))
        self.assertIsInstance(loss, float)
if __name__ == "__main__":
    unittest.main()
