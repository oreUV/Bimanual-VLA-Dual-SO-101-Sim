"""Display integration check. Run after lab setup with a working OpenGL desktop."""

import tempfile
from pathlib import Path

import glfw
import numpy as np

from studio import ROOT, Studio


def smoke():
    if not glfw.init():
        raise RuntimeError("Desktop display required")
    try:
        win = glfw.create_window(900, 610, "Integration test", None, None)
        glfw.make_context_current(win)
        app = Studio(win, ROOT / "runs")
        try:
            with tempfile.TemporaryDirectory() as folder:
                app.folder = Path(folder)
                app.loop(2)

                def press(k):
                    app.key(win, k, 0, glfw.PRESS, 0)
                    app.key(win, k, 0, glfw.RELEASE, 0)

                def click(name):
                    x, y, w, h, _ = next(hit for hit in app.ui.hits if hit[-1] == name)
                    assert app.ui.hit(x + w / 2, y + h / 2) == name
                    app.action(name)

                for i in range(4):
                    click("cam" + str(i))
                    app.loop(2)
                    assert app.view.index == i
                click("cam0")
                cam = app.view.cam
                azimuth = cam.azimuth
                app.drag = (250, 200, glfw.MOUSE_BUTTON_LEFT)
                app.motion(win, 290, 210)
                assert cam.azimuth != azimuth
                target = cam.lookat.copy()
                app.drag = (250, 200, glfw.MOUSE_BUTTON_RIGHT)
                app.motion(win, 260, 220)
                assert not np.allclose(cam.lookat, target)
                app.drag = None
                distance = cam.distance
                app.scroll(win, 0, 1)
                assert cam.distance < distance
                app.loop(2)
                click("pickup")
                for _ in range(750):
                    app.update(1 / 30)
                assert app.paused and app.pickup.success
                assert not app.retry
                press(glfw.KEY_F9)
                app.update(0.03)
                assert app.playhead is not None
                press(glfw.KEY_F7)
                press(glfw.KEY_F8)
                press(glfw.KEY_F10)
                app.loop(2)
                assert app.agent and len(app.thumbs) == 2
                for _ in range(750):
                    app.update(1 / 30)
                assert app.pickup.success and not app.retry
                assert not app.lab.sim.assist_on
                press(glfw.KEY_F6)
                assert not app.paused and app.lab.d.time == 0
                click("reset")
                app.loop(2)
                click("pause")
                t = app.lab.d.time
                app.update(0.1)
                assert app.lab.d.time == t
                press(glfw.KEY_SPACE)
                click("base")
                assert app.lab.sim.active_robot == "right"
                click("reset")
                click("record")
                press(glfw.KEY_Q)
                press(glfw.KEY_U)
                press(glfw.KEY_Y)
                for _ in range(60):
                    app.update(1 / 60)
                press(glfw.KEY_ENTER)
                take = next(app.folder.glob("human*.npz"))
                data = app.lab.load(take)
                assert data["state"].shape == (30, 19)
                assert np.all(data["action"][-1, [0, 6, 12]] > 0)
                assert all(idx >= 0 for idx in app.lab.sim.site_ids.values())
                click("record")
                app.update(0.05)
                press(glfw.KEY_BACKSPACE)
                assert not app.recording and len(list(app.folder.iterdir())) == 1
                print(
                    "PASS: handle grasp, passive drawer, upright placement, cameras, pause, base switch, reset, recording, both arms, drawer, discard"
                )
        finally:
            app.view.context.free()
    finally:
        glfw.terminate()


if __name__ == "__main__":
    smoke()
