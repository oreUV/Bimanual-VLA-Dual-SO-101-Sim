"""Launcher for the extracted SO-101 Windows bundle."""

import subprocess
import sys

from lab import DualArmSceneGenerator, ROOT, setup


def run(script, *args):
    subprocess.run([sys.executable, script, *args], cwd=ROOT, check=True)


def main():
    folder = ROOT / "runs"
    scene = DualArmSceneGenerator(str(folder))
    if not scene.validate_workspace():
        setup(folder)
    elif not scene.write_scene(scene.build_scene_tree()):
        raise RuntimeError("Cannot write the simulation XML")
    while True:
        print(
            "\nSO-101  |  1 Simulator   2 Record   3 Demo + train + evaluate   4 Exit"
        )
        choice = input("Press Enter to launch the simulator: ").strip()
        if choice in ("", "1"):
            run("studio.py", "--root", folder)
        elif choice == "2":
            run("lab.py", "record")
        elif choice == "3":
            run("lab.py", "demo")
            episode = max(folder.glob("demo-*.npz"), key=lambda p: p.stat().st_mtime_ns)
            run("lab.py", "replay", episode)
            run("lab.py", "train", episode)
            run("lab.py", "eval", episode)
            print("Open the newest policy HTML report in runs.")
        elif choice == "4":
            return


if __name__ == "__main__":
    main()
