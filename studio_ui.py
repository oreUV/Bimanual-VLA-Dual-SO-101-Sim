"""Cached, clickable instruments composited inside the GLFW framebuffer."""

import os
import time
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = "#101820"
PANEL = "#141e28"
CARD = "#202e3c"
LINE = "#344454"
TEXT = "#edf4fa"
MUTED = "#a9bbcc"
TEAL = "#59e1cd"
ORANGE = "#ffab68"
RED = "#ff736e"
KEYS = ("QWERTZ", "ASDFBX", "UIOP[N", "JKL;'M")
LABELS = (
    "Shoulder pan",
    "Shoulder lift",
    "Elbow",
    "Wrist pitch",
    "Wrist roll",
    "Gripper",
)


@lru_cache(None)
def font(size, bold=False):
    path = (
        Path(os.environ.get("WINDIR", "C:/Windows"))
        / "Fonts"
        / ("segoeuib.ttf" if bold else "segoeui.ttf")
    )
    if not path.exists():
        path = Path("/usr/share/fonts/truetype/dejavu") / (
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        )
    return (
        ImageFont.truetype(str(path), size)
        if path.exists()
        else ImageFont.load_default(size=size)
    )


class Panel:
    def __init__(self, ui, x, y, w, h, bg):
        self.ui = ui
        self.x = x
        self.y = y
        self.image = Image.new("RGB", (w, h), bg)
        self.d = ImageDraw.Draw(self.image)
        self.w = w
        self.h = h

    def text(self, x, y, s, size=13, color=TEXT, bold=False, align="lm"):
        self.d.text((x, y), s, fill=color, font=font(size, bold), anchor=align)

    def button(self, x, y, w, h, label, command, fg=TEXT, bg=CARD, size=12):
        self.d.rounded_rectangle((x, y, x + w - 1, y + h - 1), 7, fill=bg)
        self.text(x + w / 2, y + h / 2 - 1, label, size, fg, True, "mm")
        self.ui.hits.append((x + self.x, y + self.y, w, h, command))

    def finish(self):
        self.ui.panels.append(
            (
                np.ascontiguousarray(np.asarray(self.image)[::-1]),
                mj.MjrRect(self.x, self.ui.h - self.y - self.h, self.w, self.h),
            )
        )


class UI:
    def __init__(self):
        self.next = 0
        self.hits = []
        self.panels = []
        self.w = self.h = 0

    def hit(self, x, y):
        for left, top, w, h, command in self.hits:
            if left <= x < left + w and top <= y < top + h:
                return command
        return None

    def layout(self, w, h):
        if (w, h) != (self.w, self.h):
            self.w, self.h = w, h
            self.next = 0
        self.sidebar = 304 if w >= 1100 else 272
        self.top = 60
        self.bottom = 40
        return mj.MjrRect(0, self.bottom, w - self.sidebar, h - self.top - self.bottom)

    def draw(self, app):
        now = time.monotonic()
        if now >= self.next:
            self.panels.clear()
            self.hits.clear()
            self.header(app)
            self.controls(app)
            self.footer(app)
            self.next = now + 0.10
        for pixels, rect in self.panels:
            mj.mjr_drawPixels(pixels.ravel(), None, rect, app.view.context)

    def header(self, app):
        p = Panel(self, 0, 0, self.w, self.top, BG)
        for i, c in enumerate((TEAL, ORANGE)):
            x = 18 + i * 12
            p.d.polygon([(x, 40), (x + 8, 18), (x + 16, 18), (x + 8, 40)], fill=c)
        p.text(60, 29, "SO-101", 19, TEXT, True)
        if self.w >= 1060:
            p.text(146, 30, "/   STUDIO", 14, MUTED, True)
        x = 260 if self.w >= 1060 else 151
        for i, label in enumerate(("Orbit", "Top", "L wrist", "R wrist")):
            selected = app.view.index == i
            p.button(
                x,
                13,
                82,
                34,
                label,
                "cam" + str(i),
                BG if selected else MUTED,
                TEAL if selected else CARD,
            )
            x += 88
        p.button(x + 4, 13, 110, 34, "Pick cup  F6", "pickup", BG, ORANGE)
        if self.w - x > 400:
            p.text(self.w - 205, 30, f"{app.fps:.0f} FPS", 13, MUTED, True, "rm")
        p.button(self.w - 185, 13, 76, 34, "Play" if app.paused else "Pause", "pause")
        p.button(self.w - 99, 13, 80, 34, "Reset", "reset")
        p.finish()

    def controls(self, app):
        s = app.lab.sim
        p = Panel(
            self,
            self.w - self.sidebar,
            self.top,
            self.sidebar,
            self.h - self.top,
            PANEL,
        )
        w = p.w
        gap = min(49, (p.h - 265) // 6)
        p.text(18, 24, "JOINT CONTROL", 12, MUTED, True)
        p.text(w - 17, 24, "+   /   −", 13, MUTED, True, "rm")
        p.text(18, 57, "Axis", 12, MUTED)
        p.text(w - 124, 57, "Left", 13, TEAL, True, "mm")
        p.text(w - 48, 57, "Right", 13, ORANGE, True, "mm")
        y = 78
        for j, title in enumerate(LABELS):
            p.text(17, y + 11, title, 12 if w < 290 else 13)
            for k, arm in enumerate(("left", "right")):
                x = w - 157 + 76 * k
                color = TEAL if k == 0 else ORANGE
                for offset in (0, 1):
                    key = KEYS[2 * k + offset][j]
                    p.button(x + 34 * offset, y, 30, 23, key, "key" + key, color)
                if gap >= 31:
                    lo, hi = s.lo[arm][j], s.hi[arm][j]
                    f = np.clip((s.targets[arm][j] - lo) / max(hi - lo, 1e-6), 0, 1)
                    p.d.line((x, y + 27, x + 63, y + 27), fill=LINE, width=2)
                    p.d.line((x, y + 27, x + int(63 * f), y + 27), fill=color, width=2)
            y += gap
        y += 5
        p.d.line((17, y, w - 17, y), fill=LINE)
        p.text(18, y + 22, "MOBILE BASE", 12, MUTED, True)
        arm = s.active_robot
        p.button(
            w - 118,
            y + 9,
            100,
            27,
            arm.title() + "   [0]",
            "base",
            TEAL if arm == "left" else ORANGE,
        )
        p.text(18, y + 50, "8 / 2  Drive      4 / 6  Steer      5  Home", 12, MUTED)
        y += 72
        d = s.data.qpos[s.drawer_qpos_adr] * 1000
        p.button(17, y, (w - 44) // 2, 34, "Drawer  [Y]", "drawer")
        p.button(
            w // 2 + 5,
            y,
            (w - 44) // 2,
            34,
            "Assist  [G]",
            "assist",
            TEAL if s.assist_on else MUTED,
            "#1b3e40" if s.assist_on else CARD,
        )
        p.text(18, y + 52, f"{d:.0f} mm", 12, MUTED)
        p.text(
            w - 18,
            y + 52,
            "Assist on" if s.assist_on else "Assist off",
            12,
            MUTED,
            False,
            "rm",
        )
        if p.h - y > 152:
            p.button(
                17,
                y + 75,
                w - 34,
                30,
                "Shadows  /  " + ("On" if app.view.shadows else "Off") + "     [F5]",
                "shadow",
                MUTED,
            )
        title = (
            "Save take    /    Enter" if app.recording else "Record take    /    Enter"
        )
        p.button(
            17,
            p.h - 55,
            w - 34,
            39,
            title,
            "record",
            BG,
            RED if app.recording else TEAL,
            14,
        )
        p.finish()

    def footer(self, app):
        p = Panel(self, 0, self.h - self.bottom, self.w - self.sidebar, self.bottom, BG)
        live = app.recording
        color = RED if live else (ORANGE if app.paused else TEAL)
        p.d.ellipse((18, 16, 26, 24), fill=color)
        status = "REC" if live else ("PAUSED" if app.paused else "LIVE")
        p.text(36, 20, f"{status}   {app.lab.d.time:05.1f} s", 12, color, True)
        message = "Drag to orbit   /   Right drag to pan   /   Scroll to zoom"
        if app.view.index:
            message = "Fixed view   /   V cycles cameras"
        if app.pickup:
            message = app.pickup.status + "   /   C for manual"
        if live:
            message = "Enter saves    /    Backspace discards"
        if time.monotonic() < app.notice_end:
            message = app.notice
        p.text(173, 20, message, 12, MUTED)
        p.finish()
