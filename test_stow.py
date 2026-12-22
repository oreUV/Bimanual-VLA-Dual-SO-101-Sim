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
                for _step in range(12100):
                    task.step()
                    self.assertEqual(lab.d.actuator("drawer_slide").force[0], 0)
                    if lab.d.time < 5.8:
                        self.assertLess(task.slide.qpos[0], 0.005)
                    if task.done:
                        break
                self.assertTrue(task.success, task.status)
                self.assertGreater(task.peak_lift, 0.05)
                self.assertTrue(task.pulled)
                self.assertGreater(task.max_open, 0.15)
                self.assertLess(task.slide.qpos[0], 0.01)
                self.assertTrue(task.closed_by_arm)
                self.assertTrue(task.placed)
                plate = lab.d.body("prop_dinner_plate")
                x, y, z = plate.xpos - task.drawer.xpos
                self.assertAlmostEqual(x, -0.062, delta=0.005)
                self.assertAlmostEqual(y, -0.095, delta=0.01)
                self.assertAlmostEqual(z, -0.022, delta=0.005)
                self.assertGreater(plate.xmat[8], 0.98)
                self.assertGreater(task.mug.xpos[0] - plate.xpos[0], 0.103)
