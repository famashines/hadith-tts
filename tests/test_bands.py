import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("numpy is not installed")

import bands


class Gate(unittest.TestCase):
    def test_gate(self):
        bands.test()
        usual = {group: np.array([1.0, 2, 3, 9 if group == "ʃ" else 4, 5 if group == "ʃ" else 9, 1, 1]) for group in bands.GROUPS}
        moved = {**usual, "ʃ": usual["ʃ"][[0, 1, 2, 4, 3, 5, 6]]}
        lines = bands.gate(moved, usual)
        self.assertEqual([line[:4] for line in lines], ["PASS", "FAIL", *["PASS"] * 6])
        self.assertIn("top band 4-6 kHz (must be 3-4)", lines[1])
