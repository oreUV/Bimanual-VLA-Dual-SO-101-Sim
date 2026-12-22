"""Chunked inference with interpolation from 30 Hz demonstrations to 500 Hz."""

import numpy as np

from perception import ORIGIN, RANGE


class Learned:
    def __init__(self, folder, variant="fp16"):
        try:
            import openvino as ov
        except ImportError:
            if variant not in ("fp16", "portable"):
                raise
            variant = "portable"
        if variant == "portable":
            from portable import decoder

            self.net = decoder(folder)
        self.mean = np.load(folder / "mean.npy")
        if variant != "portable":
            self.net = ov.Core().compile_model(
                folder / f"{variant}.xml",
                "CPU",
                {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 2},
            )
        self.reset()

    def reset(self):
        self.index = -1
        self.commands = self.mean.copy()

    def apply(self, task):
        lab = task.lab
        frame = min(lab.d.time * 30, 719)
        i = int(frame)
        # Request the next chunk one sample early for continuous interpolation.
        chunk = min((i + 1) // 12, 59)
        if chunk != self.index:
            self.index = chunk
            off = chunk * 12
            obs = np.r_[
                lab.d.qpos[lab.indices], (task.detected - ORIGIN) / RANGE, off / 720
            ].astype("f")
            delta = self.net([obs[None]])[0][0]
            self.commands[off : off + 12, 16:18] = self.mean[
                off : off + 12, 16:18
            ] + 0.04 * np.clip(delta, -1.2, 1.2)
        lab.d.ctrl[:] = self.commands[i] + (frame - i) * (
            self.commands[min(i + 1, 719)] - self.commands[i]
        )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from lab import Lab
    from stow import Pickup

    p = argparse.ArgumentParser()
    p.add_argument(
        "--variant", default="fp16", choices=["fp32", "fp16", "int8", "portable"]
    )
    p.add_argument("--folder", type=Path, default=Path("runs/act"))
    p.add_argument("--data", type=Path, default=Path("runs/auto"))
    args = p.parse_args()
    l = Lab(Path("runs"), "stow.xml")
    agent = Learned(args.folder, args.variant)
    with (args.folder / f"rollouts-{args.variant}.jsonl").open("w") as output:
        for i in range(80, 100):
            with np.load(args.data / f"{i:05d}.npz") as episode:
                agent.reset()
                task = Pickup(
                    l, episode["initial"] - ORIGIN, lambda lab: episode["survey"]
                )
                task.policy = agent
                while not task.done:
                    task.step()
                print(
                    json.dumps(
                        {
                            "seed": i,
                            "result": task.status,
                            "success": bool(task.success),
                        }
                    ),
                    file=output,
                    flush=True,
                )
