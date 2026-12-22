"""Generate autonomous demonstrations and evaluate the contact controller."""

import argparse
import json
import logging
import multiprocessing as mp
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from lab import ROOT, DualArmSceneGenerator, Lab
from perception import RANGE, capture
from stow import Pickup, configure


def prepare():
    folder = ROOT / "runs"
    configure(DualArmSceneGenerator(str(folder)).build_scene_tree()).write(
        folder / "stow.xml", encoding="utf-8"
    )


def init():
    global lab, renderer
    logging.getLogger("gen_scene").setLevel(logging.WARNING)
    lab = Lab(ROOT / "runs", "stow.xml")
    renderer = mj.Renderer(lab.m, 320, 320)


def run(args):
    seed, folder = args
    rng = np.random.default_rng(seed)
    offset = rng.uniform(-RANGE, RANGE)
    task = Pickup(lab, offset, lambda l: capture(renderer, l))
    frames = []
    start = time.perf_counter()
    while not task.done:
        if len(frames) < 720 and round(len(frames) / 30 / lab.m.opt.timestep) == round(
            lab.d.time / lab.m.opt.timestep
        ):
            frames.append((lab.d.time, lab.d.qpos.copy(), lab.d.ctrl.copy()))
        task.step()
    t, q, a = map(np.asarray, zip(*frames))
    dest = folder / f"{seed:05d}.npz"
    np.savez_compressed(
        dest,
        time=t,
        qpos=q,
        state=q[:, lab.indices],
        action=a,
        names=lab.names,
        source="autonomous",
        assist=np.zeros(len(t), bool),
        scene=lab.digest,
        fps=30,
        survey=task.image,
        detected=task.detected,
        initial=task.initial,
        success=task.success,
    )
    return {
        "seed": seed,
        "success": bool(task.success),
        "result": task.status,
        "grasp": bool(task.peak_lift > 0.05),
        "pulled": task.pulled,
        "placed": task.placed,
        "closed": task.closed_by_arm,
        "seconds": round(lab.d.time, 3),
        "wall_s": round(time.perf_counter() - start, 3),
        "peak_mm": round(task.peak_lift * 1000, 2),
        "open_mm": round(task.max_open * 1000, 2),
        "detection_mm": round(
            float(np.linalg.norm(task.detected - task.initial) * 1000), 3
        ),
        "target_error_mm": round(
            float(
                np.linalg.norm((task.mug.xpos - task.drawer.xpos)[:2] - [0.05, -0.06])
                * 1000
            ),
            2,
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "auto")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    prepare()
    jobs = [(i, args.out) for i in range(args.seed, args.seed + args.count)]
    with (
        mp.get_context("spawn").Pool(args.workers, initializer=init) as pool,
        (args.out / "results.jsonl").open("w") as output,
    ):
        for row in pool.imap(run, jobs):
            print(json.dumps(row), file=output, flush=True)
            print(row["seed"], row["result"], flush=True)


if __name__ == "__main__":
    main()
