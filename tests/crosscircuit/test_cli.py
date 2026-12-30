import unittest
from crosscircuit.cli import main

class TestCLI(unittest.TestCase):
    def test_demo_full_loop(self):
        self.assertEqual(main(["demo", "--out", "/tmp/crosscircuit-test-demo"]), 0)
        self.assertEqual(main(["verify", "--path", "/tmp/crosscircuit-test-demo"]), 0)

    def test_discover_real_model_refuses(self):
        self.assertEqual(
            main(["discover", "--model", "Qwen/Qwen2.5-VL-3B-Instruct"]), 3)
        self.assertEqual(
            main(["discover", "--model", "Qwen/Qwen2.5-VL-7B-Instruct"]), 0)

    def test_act_refused_without_pass(self):
        self.assertEqual(
            main(["act", "--verdict", "INCONCLUSIVE", "--action", "steer"]), 3)
        self.assertEqual(
            main(["act", "--verdict", "INCONCLUSIVE", "--action", "steer",
                  "--diagnostic"]), 0)

if __name__ == "__main__":
    unittest.main()
