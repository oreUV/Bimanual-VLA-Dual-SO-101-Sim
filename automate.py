"""Run the automated experiment in a lab environment with prepared assets."""

import os
import subprocess
import sys
from pathlib import Path


def run(script, *args):
    subprocess.run(
        [sys.executable, script, *args], check=True, cwd=Path(__file__).parent
    )


if __name__ == "__main__":
    if sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("LP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    run("trials.py")
    run("learn.py")
    for mode in ("portable", "fp32", "fp16", "int8"):
        run("learned.py", "--variant", mode)
