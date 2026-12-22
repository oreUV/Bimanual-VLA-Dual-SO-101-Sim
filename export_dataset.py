"""Write LeRobot state/action episodes with detected mug positions."""

import argparse
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

TASK = "Stow the mug next to the plate and close the drawer"


def export(folder, target):
    files = sorted(folder.glob("[0-9]*.npz"))
    if not files:
        raise ValueError("No automatic episodes")
    with np.load(files[0]) as first:
        names = first["names"].tolist()
    features = {
        k: {"dtype": "float32", "shape": (len(cols),), "names": cols}
        for k, cols in [
            ("observation.state", names),
            ("action", names),
            ("observation.mug_xy", ["x", "y"]),
        ]
    }
    data = LeRobotDataset.create(
        "local/so101_stow",
        fps=30,
        features=features,
        root=target,
        robot_type="dual_so101_sim",
        use_videos=False,
    )
    count = 0
    for path in files:
        with np.load(path) as z:
            if not z["success"]:
                continue
            if z["names"].tolist() != names:
                raise ValueError("Wrong actuator order")
            for state, action in zip(z["state"], z["action"], strict=True):
                data.add_frame(
                    {
                        "observation.state": state.astype("f"),
                        "action": action.astype("f"),
                        "observation.mug_xy": z["detected"].astype("f"),
                        "task": TASK,
                    }
                )
                count += 1
            data.save_episode()
    data.finalize()
    loaded = LeRobotDataset("local/so101_stow", root=target)
    assert len(loaded) == count and loaded[count - 1]["action"].shape == (19,)
    print(loaded.num_episodes, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("runs/auto"))
    parser.add_argument("--target", type=Path, default=Path("runs/lerobot"))
    args = parser.parse_args()
    export(args.data, args.target)
