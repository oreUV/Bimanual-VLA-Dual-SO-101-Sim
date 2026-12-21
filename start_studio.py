"""Windowed launcher with a readable log even when Python has no console."""

import os
import sys
import tempfile
import traceback
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    log = Path(tempfile.gettempdir()) / "SO101-Studio.log"
    if sys.stdout is None:
        sys.stdout = sys.stderr = log.open("w", encoding="utf8", buffering=1)
    try:
        os.chdir(root)
        from studio import launch

        launch(root / "runs")
    except (Exception, SystemExit) as exc:
        traceback.print_exc()
        if os.name == "nt":
            import ctypes

            msg = f"{exc}\n\nExtract the whole ZIP into a writable folder. For missing DLL errors, check the Microsoft Visual C++ x64 runtime.\n\nLog: {log}"
            ctypes.windll.user32.MessageBoxW(
                None, msg, "SO-101 Studio could not start", 16
            )
        raise


if __name__ == "__main__":
    main()
