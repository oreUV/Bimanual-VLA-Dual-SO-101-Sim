import unittest
from pathlib import Path

import numpy as np

from commands import parse
from learned import Learned
from perception import localize


class AutonomyTests(unittest.TestCase):
    def test_instructions(self):
        self.assertEqual(parse("Put the mug in the drawer and close it."), "close")
        self.assertEqual(parse("stow mug and leave drawer open"), "open")
        for phrase in ("do not move the cup", "move the plate", ""):
            with self.assertRaises(ValueError):
                parse(phrase)

    def test_missing_mug(self):
        with self.assertRaises(ValueError):
            localize(np.zeros((320, 320, 3), np.uint8))

    def test_portable(self):
        policy = Learned(Path(__file__).parent / "models", "portable")
        self.assertEqual(policy.mean.shape, (720, 19))
        y = policy.net([np.zeros((1, 22), np.float32)])[0]
        self.assertTrue(np.isfinite(y).all())
        self.assertEqual(y.size, 24)
