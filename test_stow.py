import tempfile
import unittest
from pathlib import Path

from lab import DualArmSceneGenerator, Lab, setup
from stow import Pickup, configure


class StowTest(unittest.TestCase):
    def test_sequence(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            setup(root)
            tree = configure(DualArmSceneGenerator(name).build_scene_tree())
            tree.write(root / "stow.xml", encoding="utf-8")
            lab = Lab(root, "stow.xml")
            for _ in range(2):
                task = Pickup(lab)
                self.assertFalse(lab.sim.assist_on)
                self.assertEqual(lab.m.neq, 0)
                for _step in range(8100):
                    task.step()
                    self.assertEqual(lab.d.actuator("drawer_slide").force[0], 0)
                    if lab.d.time < 5.8:
                        self.assertLess(task.slide.qpos[0], 0.005)
                    if task.done:
                        break
                self.assertTrue(task.success, task.status)
                self.assertGreater(task.peak_lift, 0.05)
                self.assertTrue(task.pulled)
                self.assertGreater(task.slide.qpos[0], 0.15)
                self.assertGreater(task.settled, 1)
