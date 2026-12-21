import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab import Lab, demo, evaluate, setup, train


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        setup(cls.root)
        cls.lab = Lab(cls.root)

    def setUp(self):
        self.lab.reset()

    def test_controls(self):
        sim = self.lab.sim
        initial = sim.assist_on
        sim.apply_key(ord("b"))
        self.assertLess(sim.targets["left"][4], sim.smooth["left"][4])
        self.assertEqual(initial, sim.assist_on)
        sim.apply_key(ord("g"))
        self.assertNotEqual(initial, sim.assist_on)

    def test_capture(self):
        lab = self.lab
        for _ in range(30):
            lab.step()
        self.assertAlmostEqual(lab.d.time, 1.0)
        path = self.root / "sample.npz"
        lab.save(path, "human")
        z = lab.load(path)
        self.assertEqual(z["action"].shape, (30, 19))
        self.assertEqual(z["state"].shape, (30, 19))
        np.testing.assert_allclose(z["time"], np.arange(30) / 30, atol=0.001)
        with self.assertRaises(FileExistsError):
            lab.save(path, "human")
        np.savez(self.root / "bad.npz", scene="different")
        with self.assertRaises(ValueError):
            lab.load(self.root / "bad.npz")

    def test_imitation(self):
        lab = self.lab
        path = self.root / "ref.npz"
        demo(lab, path)
        ref = lab.load(path)
        self.assertGreater(np.ptp(ref["state"][:, lab.sim.drawer_act_id]), 0.14)
        self.assertGreater(np.ptp(ref["state"][:, 0]), 0.15)
        self.assertGreater(np.ptp(ref["state"][:, 6]), 0.15)
        model = self.root / "policy.xml"
        train(lab, [path], model)
        lab.reset()
        evaluate(lab, path, model, "CPU")
        rollout = next(self.root.glob("policy-*.npz"))
        z = lab.load(rollout)
        self.assertLess(np.max(abs(ref["state"] - z["state"])), 0.05)
        self.assertNotIn("__DATA__", rollout.with_suffix(".html").read_text())

    def test_record_protocol(self):
        from unittest.mock import patch

        from lab import record

        with (
            patch("lab.cv2.imshow"),
            patch("lab.cv2.destroyAllWindows"),
            patch(
                "lab.cv2.waitKey", side_effect=[13, ord("q"), 8, 13, ord("y"), 13, 27]
            ),
            patch("lab.mj.Renderer") as renderer,
        ):
            renderer.return_value.__enter__.return_value.render.return_value = np.zeros(
                (480, 640, 3), np.uint8
            )
            record(self.lab, self.root)
        files = list(self.root.glob("human-*.npz"))
        self.assertEqual(len(files), 1)
        episode = self.lab.load(files[0])
        self.assertEqual(len(episode["time"]), 2)
        self.assertGreater(episode["action"][1, self.lab.sim.drawer_act_id], 0)
