"""Single-window dual SO-101 teleoperation and recording."""

import argparse
import logging
import time
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from PIL import Image

from commands import parse
from lab import FPS, ROOT, DualArmSceneGenerator, Lab, setup
from perception import RANGE
from stow import Pickup, configure
from studio_render import View
from studio_ui import UI


class Studio:
    def __init__(self, window, folder, full=False):
        self.win = window
        self.folder = folder
        self.root = folder
        self.full = full
        self.task_mode = None
        self.load_scene(True)
        self.ui = UI()
        self.ui.layout(*glfw.get_framebuffer_size(window))
        self.paused = False
        self.recording = False
        self.fps = 0
        self.notice = ""
        self.notice_end = 0
        self.drag = None
        self.held = {}
        self.debt = 0
        self.pickup = None

        self.command = None
        self.agent = None
        self.close_drawer = True
        self.rng = np.random.default_rng()
        self.playhead = None
        self.trace = []
        self.cinematic = False
        self.feeds = False
        self.thumbs = []
        self.feed_due = 0
        glfw.set_char_callback(window, self.enter_command)
        glfw.set_key_callback(window, self.key)
        glfw.set_mouse_button_callback(window, self.click)
        glfw.set_cursor_pos_callback(window, self.motion)
        glfw.set_scroll_callback(window, self.scroll)
        glfw.set_window_focus_callback(window, self.focus)

    def load_scene(self, task):
        if self.task_mode == task:
            return
        if task:
            tree = configure(DualArmSceneGenerator(str(self.root)).build_scene_tree())
            from studio_render import furnish

            furnish(tree)
            tree.write(self.root / "stow.xml", encoding="utf-8")
            lab = Lab(self.root, "stow.xml")
        else:
            lab = Lab(self.root)
        if self.task_mode is not None:
            self.view.context.free()
        self.lab = lab
        self.view = View(lab, self.full)
        self.task_mode = task

    def focus(self, win, focused):
        if not focused:
            self.held.clear()
            self.drag = None

    def tell(self, message):
        self.notice = message
        self.notice_end = time.monotonic() + 2.4
        self.ui.next = 0

    def save(self):
        if self.lab.rows:
            path = self.folder / f"human-{time.time_ns()}.npz"
            self.lab.save(path, "human")
            self.tell(f"Saved {len(self.lab.rows)} samples in runs")
            self.lab.rows.clear()
        self.recording = False

    def enter_command(self, win, code):
        if self.command is not None and 32 <= code < 127 and code != 47:
            self.command = (self.command + chr(code))[:96]
            self.ui.next = 0

    def submit(self):
        text = self.command
        self.command = None
        self.paused = self.was_paused
        try:
            intent = parse(text)
        except ValueError as exc:
            self.tell(str(exc))
            return
        if intent in ("open", "close", "repeat"):
            if intent != "repeat":
                self.close_drawer = intent == "close"
            self.action("pickup")
        elif intent == "replay":
            self.action("replay")
        elif intent in ("manual", "reset", "stop"):
            self.action("reset")
        else:
            self.paused = intent == "pause"

    def begin(self, offset, retry=False):
        self.debt = 0
        self.retry = retry
        self.trace = []
        self.playhead = None
        self.pickup = Pickup(
            self.lab,
            offset,
            lambda lab: self.view.camera_rgb("survey"),
            self.close_drawer,
        )
        if self.agent is not None and not retry:
            self.agent.reset()
            self.pickup.policy = self.agent
        self.view.cam.elevation = -42
        self.view.cam.azimuth = -78
        self.paused = False

    def action(self, cmd):
        self.ui.next = 0
        s = self.lab.sim
        if cmd == "prompt":
            if self.command is None:
                self.was_paused = self.paused
                self.paused = True
                self.held.clear()
                self.command = ""
            return
        if cmd == "replay":
            if self.pickup and self.pickup.done and self.trace:
                self.playhead = 0.0
                self.paused = False
            else:
                self.tell("Finish a run before replay")
            return
        if cmd == "feeds":
            self.feeds = not self.feeds
            self.feed_due = 0
            return
        if cmd == "cinema":
            self.cinematic = not self.cinematic
            self.view.select(0)
            return
        if cmd == "policy":
            if self.recording:
                return
            if self.agent is None:
                try:
                    from learned import Learned

                    self.agent = Learned(ROOT / "models")
                except (ImportError, RuntimeError, OSError):
                    self.tell("Cannot load controller. Check models folder.")
                    return
            else:
                self.agent = None
            cmd = "pickup"
        if cmd == "pickup":
            if self.recording:
                self.tell("Save or discard the current take first")
                return
            self.held.clear()
            self.debt = 0
            self.paused = False
            self.notice_end = 0
            self.load_scene(True)
            self.view.select(0)
            try:
                self.begin(self.rng.uniform(-RANGE, RANGE))
            except ValueError:
                self.begin(np.zeros(2), True)
                self.tell("Scan failed - reset to center")
            return
        if self.pickup:
            if cmd in ("record", "reset"):
                self.pickup = None
                self.playhead = None
                self.load_scene(False)
                s = self.lab.sim
                self.paused = False
                s.assist_on = True
            elif cmd == "pause" and self.pickup.done and self.playhead is None:
                self.action("pickup")
                return
            elif not cmd.startswith("cam") and cmd not in ("shadow", "pause"):
                self.tell("Press C for manual control")
                return
        if cmd.startswith("cam"):
            self.view.select(int(cmd[-1]))
        elif cmd.startswith("key"):
            s.apply_key(ord(cmd[-1]))
        elif cmd == "pause":
            self.held.clear()
            self.paused = not self.paused
            self.debt = 0
        elif cmd == "shadow":
            self.view.shadows = not self.view.shadows
            self.tell("Shadows on" if self.view.shadows else "Shadows off")
        elif cmd == "record":
            if self.recording:
                self.save()
            else:
                self.lab.reset()
                self.held.clear()
                self.paused = False
                self.recording = True
                self.debt = 0
                self.tell("Recording from home")
        elif cmd == "discard" and self.recording:
            self.recording = False
            self.lab.reset()
            self.tell("Take discarded")
        elif cmd == "reset":
            if self.recording:
                self.tell("Save or discard this take before reset")
                return
            self.held.clear()
            self.lab.reset()
            self.view.select(0)
            self.tell("Home pose restored")
        elif cmd in ("drawer", "assist", "base"):
            s.apply_key(ord({"drawer": "y", "assist": "g", "base": "0"}[cmd]))

    def key(self, win, key, scan, event, mods):
        if event == glfw.RELEASE:
            self.held.pop(key, None)
            return
        if event != glfw.PRESS:
            return
        if self.command is not None:
            if key == glfw.KEY_ESCAPE:
                self.command = None
                self.paused = self.was_paused
            elif key == glfw.KEY_BACKSPACE:
                self.command = self.command[:-1]
            elif key == glfw.KEY_ENTER:
                self.submit()
            self.ui.next = 0
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
            return
        if key == glfw.KEY_V:
            self.action("cam" + str((self.view.index + 1) % 4))
            return
        if glfw.KEY_F1 <= key <= glfw.KEY_F4:
            self.action("cam" + str(key - glfw.KEY_F1))
            return
        commands = {
            glfw.KEY_SLASH: "prompt",
            glfw.KEY_F7: "feeds",
            glfw.KEY_F8: "cinema",
            glfw.KEY_F9: "replay",
            glfw.KEY_F10: "policy",
            glfw.KEY_F6: "pickup",
            glfw.KEY_ENTER: "record",
            glfw.KEY_KP_ENTER: "record",
            glfw.KEY_BACKSPACE: "discard",
            glfw.KEY_SPACE: "pause",
            glfw.KEY_C: "reset",
            glfw.KEY_F5: "shadow",
            glfw.KEY_Y: "drawer",
            glfw.KEY_G: "assist",
            glfw.KEY_0: "base",
        }
        if key in commands:
            self.action(commands[key])
        elif key in (glfw.KEY_EQUAL, glfw.KEY_MINUS):
            self.scroll(win, 0, 1 if key == glfw.KEY_EQUAL else -1)
        elif key > 0 and not self.pickup:
            self.lab.sim.apply_key(key)
            if self.lab.sim.mapper.resolve(key) or key in (
                50,
                52,
                54,
                56,
                262,
                263,
                264,
                265,
                322,
                324,
                326,
                328,
            ):
                self.held[key] = time.monotonic() + 0.22
            self.ui.next = 0

    def click(self, win, button, event, mods):
        self.drag = None
        if event != glfw.PRESS:
            return
        x, y = glfw.get_cursor_pos(win)
        w, h = glfw.get_window_size(win)
        fx, fy = x * self.ui.w / max(w, 1), y * self.ui.h / max(h, 1)
        cmd = self.ui.hit(fx, fy)
        if cmd and button == glfw.MOUSE_BUTTON_LEFT:
            self.action(cmd)
        elif (
            fx < self.ui.w - self.ui.sidebar
            and self.ui.top <= fy < self.ui.h - self.ui.bottom
        ):
            self.drag = (x, y, button)

    def motion(self, win, x, y):
        if self.drag is None:
            return
        ox, oy, button = self.drag
        h = max(1, glfw.get_window_size(win)[1])
        action = (
            mj.mjtMouse.mjMOUSE_ROTATE_H if button == 0 else mj.mjtMouse.mjMOUSE_MOVE_V
        )
        self.view.move(action, (x - ox) / h, (y - oy) / h)
        self.drag = x, y, button

    def scroll(self, win, dx, dy):
        self.view.move(mj.mjtMouse.mjMOUSE_ZOOM, 0, dy * 0.065)

    def update(self, elapsed):
        if self.paused:
            return
        now = time.monotonic()
        for key, due in self.held.items():
            if now >= due:
                self.lab.sim.apply_key(key)
                self.held[key] = now + 0.06
        self.debt = min(0.1, self.debt + elapsed)
        if self.pickup:
            if self.playhead is not None:
                self.playhead += elapsed * 30
                i = min(int(self.playhead), len(self.trace) - 1)
                self.lab.d.time, self.lab.d.qpos[:], self.pickup.status = self.trace[i]
                mj.mj_forward(self.lab.m, self.lab.d)
                if i == len(self.trace) - 1:
                    self.paused = True
                    self.playhead = None
                return
            dt = self.lab.m.opt.timestep
            while self.debt >= dt:
                self.pickup.step()
                self.debt -= dt
                if self.lab.d.time * 30 >= len(self.trace) or self.pickup.done:
                    self.trace.append(
                        (self.lab.d.time, self.lab.d.qpos.copy(), self.pickup.status)
                    )
                if self.pickup.done:
                    if not self.pickup.success and not self.retry:
                        self.begin(np.zeros(2), True)
                        self.tell("Retrying from reset with the planner")
                        break
                    self.paused = True
                    self.ui.next = 0
                    break
        elif self.recording:
            while self.debt >= 1 / FPS:
                self.lab.step()
                self.debt -= 1 / FPS
        else:
            dt = self.lab.m.opt.timestep
            count = int(self.debt / dt)
            self.debt -= count * dt
            s = self.lab.sim
            if count:
                # Keep control smoothing close to 60 Hz during slower frames.
                batch = max(1, round(1 / (60 * dt)))
                while count:
                    n = min(count, batch)
                    s._slew_commands()
                    s._step_assist()
                    mj.mj_step(self.lab.m, self.lab.d, nstep=n)
                    count -= n
                if not np.isfinite(self.lab.d.qpos).all():
                    raise RuntimeError("Non-finite simulation state")

    def render(self, w, h, start):
        if self.pickup and self.cinematic and not self.view.index:
            t = self.lab.d.time
            self.view.cam.azimuth = -74 - 19 * np.sin(0.28 * t)
            self.view.cam.elevation = -36 - 18 * np.exp(-(((t - 13) / 4) ** 2))
            self.view.cam.distance = 1.05 - 0.20 * np.sin(np.pi * t / 24) ** 2
            self.view.cam.lookat[:] = (
                0,
                -0.22 - 0.11 * np.exp(-(((t - 4) / 3) ** 2)),
                0.59,
            )
        if self.pickup and self.feeds and start >= self.feed_due:
            self.thumbs = [
                self.view.camera_rgb(n, 144)
                for n in ("left_wrist_cam", "right_wrist_cam")
            ]
            self.feed_due = start + 0.25
        self.view.draw(self.ui.layout(w, h))
        self.ui.draw(self)

    def loop(self, frames=0, snapshot=None):
        frames_done = 0
        begin = mark = prev = time.perf_counter()
        sample = 0
        while not glfw.window_should_close(self.win):
            glfw.poll_events()
            w, h = glfw.get_framebuffer_size(self.win)
            if w < 100 or h < 100 or glfw.get_window_attrib(self.win, glfw.ICONIFIED):
                glfw.wait_events_timeout(0.15)
                prev = time.perf_counter()
                continue
            start = time.perf_counter()
            self.update(start - prev)
            prev = start
            self.render(w, h, start)
            frames_done += 1
            if snapshot and frames_done == frames:
                rgb = np.empty((h, w, 3), np.uint8)
                mj.mjr_readPixels(rgb, None, mj.MjrRect(0, 0, w, h), self.view.context)
                Image.fromarray(rgb[::-1]).save(snapshot)
            glfw.swap_buffers(self.win)
            sample += 1
            now = time.perf_counter()
            if now - mark >= 0.5:
                self.fps = sample / (now - mark)
                mark = now
                sample = 0
            if frames and frames_done >= frames:
                print(
                    f"{frames_done} frames, {self.view.triangles} mesh triangles, {frames_done / (now - begin):.1f} mean FPS"
                )
                break
            remaining = 1 / 60 - (now - start)
            if remaining > 0.001:
                glfw.wait_events_timeout(remaining)
        if self.recording:
            self.save()


def launch(folder, frames=0, snapshot=None, full=False):
    logging.getLogger("gen_scene").setLevel(logging.WARNING)
    scene = DualArmSceneGenerator(str(folder))
    if not scene.validate_workspace():
        setup(folder)
    elif not scene.write_scene(scene.build_scene_tree()):
        raise RuntimeError("Unable to write the scene file.")
    if not glfw.init():
        raise RuntimeError("GLFW could not access a display.")
    try:
        mode = glfw.get_video_mode(glfw.get_primary_monitor())
        w, h = min(1280, mode.size.width - 64), min(800, mode.size.height - 110)
        window = glfw.create_window(
            max(840, w), max(590, h), "SO-101 Studio  /  3.0", None, None
        )
        if not window:
            raise RuntimeError(
                "OpenGL window creation failed. Check the graphics driver."
            )
        glfw.set_window_size_limits(window, 840, 590, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        app = Studio(window, folder, full)
        app.action("pickup")
        try:
            app.loop(frames, snapshot)
        finally:
            app.view.context.free()
    finally:
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "runs")
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    launch(args.root, args.frames, args.snapshot, args.full)
