"""
gen_scene.py — Defensive Dual SO-101 Scene Generator + Bimanual Manual Teleop Runner.
=====================================================================================
FULL-WEIGHT DEFENSIVE BUILD (~1000 lines).

Architecture
------------
1.  SceneConfig           : frozen, commented single source of truth for every constant.
2.  SystemHealthAuditor   : NaN/Inf divergence + contact-penetration diagnostics.
3.  PerfMonitor           : loop-cost EMA watcher with one-shot over-budget warnings.
4.  InputKeyMapper        : 12-DOF bimanual table (GLFW ints + OpenCV ASCII).
5.  InteractiveHudCamera  : mouse-driven free-cam (orbit / pan / zoom / dbl-reset).
6.  HUDOverlayEngine      : resolution-independent telemetry + keybind legend painter.
7.  BackgroundHUDRenderer : offscreen GL render loop on its own thread (decoupled FPS).
8.  DualArmSceneGenerator : staged MJCF builder (header/table/drawer/props/arms/cams/acts).
9.  TeleopRunner          : 500 Hz physics catch-up + 60 Hz paced render + slew controls.

Scene features
--------------
* Props are PHYSICAL free-joint bodies with MESH-ONLY collision (no invisible hitboxes),
  so the mug / plate / fork / cutlery can be picked exactly as they look.
* Drawer carries the v5 grasp handle (45 mm jaw gap) + drawer_handle_site target.
* Arm-vs-arm mesh contacts are culled (contype 2 / conaffinity 1) for solver speed.
* Jaw geoms get friction 2.0, condim 4 and a 2 mm contact margin (anti-tunneling).
* Solver: Newton + pyramidal cone, 20 iterations, implicitfast integrator.

Keybinds (work in BOTH windows)
-------------------------------
Left arm   : q/a w/s e/d r/f t/b z/x      (J1..J6)
Right arm  : u/j i/k o/l p/; [/' n/m      (J1..J6)
Base drive : INSERT / HOME / 0 switch arm | 8/2 fwd-back | 4/6 steer | 7/9 snap45 | 5 stop
Drawer     : y toggle | h force-close
Misc       : g assist-magnet toggle | c reset | v sync HUD cam | = / - zoom | ESC quit

Run
---
    python gen_scene.py [workspace_dir] [--secondary] [--no-hud] [--hud-fps N]
"""
from __future__ import annotations

import logging
import math
import queue as _queue
import subprocess
import sys
import threading as _threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:  # headless environments (e.g. some Physical AI Studio containers)
    HAS_CV2 = False

import mujoco
import mujoco.viewer

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] [%(asctime)s.%(msecs)03d] %(message)s",
    datefmt="%H:%M:%S",
)
LOG = logging.getLogger("gen_scene")

# Arm-toggle keycodes: GLFW numpad-0 / INSERT / HOME plus OpenCV extended variants.
GLFW_INSERT, GLFW_HOME = 260, 268
CV_INSERT, CV_HOME = 1048689, 1048696
TOGGLE_CODES = {320, GLFW_INSERT, GLFW_HOME, CV_INSERT, CV_HOME}


def _is_toggle(code: int) -> bool:
    """True when the keycode means 'switch active arm' in any window context."""
    if code in TOGGLE_CODES:
        return True
    if code > 0xFFFF:  # OpenCV extended packing fallback
        return ((code & 0xFFFF) in (GLFW_INSERT, GLFW_HOME)
                or (code - 0x100000) in (GLFW_INSERT, GLFW_HOME))
    return False


def _cv_gui_available() -> bool:
    """Probe whether this OpenCV build can actually open windows (headless cannot)."""
    if not HAS_CV2:
        return False
    try:
        cv2.namedWindow("__gui_probe__", cv2.WINDOW_NORMAL)
        cv2.destroyAllWindows()
        return True
    except Exception:
        return False


# ==================================================================================
#  1. CONFIGURATION — single source of truth for every tunable constant
# ==================================================================================
@dataclass(frozen=True)
class SceneConfig:
    """Frozen configuration object; edit values here, never inside the builders."""

    # ---- dining table ----
    table_leg_height: float = 0.40          # floor -> table underside
    table_thickness: float = 0.04           # tabletop slab thickness
    table_half_x: float = 0.60              # half length  (1.20 m total)
    table_half_y: float = 0.50              # half width   (1.00 m total)
    table_center_y: float = 0.25            # table centre offset along Y

    # ---- pedestal cabinet + sliding drawer ----
    unit_y: float = -0.47                   # cabinet centre (in front of table)
    drawer_stroke: float = 0.16             # max slide travel

    # ---- drawer handle v5 (45 mm jaw gap behind a 180 x 24 x 36 mm bar) ----
    handle_standoff_x: float = 0.075        # standoff lateral offset
    handle_standoff_y: float = 0.0315       # standoff centre depth
    handle_bar_y: float = 0.066             # grip-bar centre depth
    handle_bar_half: Tuple[float, float, float] = (0.09, 0.012, 0.018)

    # ---- props: orientation fix, approved scales, physical masses ----
    prop_rot: Dict[str, str] = field(default_factory=lambda: {
        "mug": "x90", "coffee": "x90", "plate": "none", "cutlery": "none", "fork": "none"})
    prop_scale: Dict[str, float] = field(default_factory=lambda: {
        "mug": 0.01, "coffee": 0.01, "plate": 0.0009, "cutlery": 0.03, "fork": 0.0085})
    prop_mass: Dict[str, float] = field(default_factory=lambda: {
        "mug": 0.08, "coffee": 0.08, "plate": 0.10, "cutlery": 0.03, "fork": 0.02})

    # ---- teleop joint order + home stance ----
    joints: Tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow_flex",
                               "wrist_flex", "wrist_roll", "gripper")
    home_pose: Tuple[float, ...] = (0.0, 0.0, 0.0, 1.5708, 1.5708, 0.5)

    # ---- per-keypress step sizes (radians / metres) ----
    step_base: float = 0.08
    step_arm: float = 0.035
    step_grip: float = 0.04
    base_drive_step: float = 0.05
    base_yaw_step: float = 0.12
    base_limit: float = 0.55                # |x|,|y| clamp for mobile bases

    # ---- exponential command smoothing (0..1, higher = snappier) ----
    ctrl_slew: float = 0.25
    base_slew: float = 0.25
    drawer_slew: float = 0.08

    # ---- soft-magnet grasp assist ----
    assist_radius: float = 0.045            # engage distance jaw-site -> prop centre
    assist_kp: float = 60.0                 # spring gain
    assist_kd: float = 8.0                  # damping gain
    assist_force_max: float = 5.0           # clamp (N)
    assist_release_jaw: float = 0.60        # open past this => drop
    assist_engage_jaw: float = 0.35         # close past this => grab
    assist_release_dist: float = 0.09       # dragged too far => drop

    # ---- physics / solver ----
    physics_timestep: float = 0.002         # 500 Hz integrator
    max_catchup_steps: int = 30             # spiral-of-death guard per loop
    solver: str = "Newton"
    cone: str = "pyramidal"
    solver_iterations: int = 20
    solver_ls_iterations: int = 10
    contact_margin: float = 0.002           # anti-tunneling margin on jaws
    spin_margin_s: float = 0.0015           # spin-lock window for precise pacing

    # ---- HUD / rendering ----
    hud_fps: float = 30.0                   # decoupled HUD refresh rate
    render_w: int = 480
    render_h: int = 360
    perf_warn_ms: float = 22.0              # loop budget warning threshold
    hud_title: str = "SO-101 TELEOP HUD"
    hud_lookat_fallback: Tuple[float, float, float] = (0.08, -0.42, 0.68)
    hud_lookat_z_offset: float = 0.05
    hud_distance: float = 0.55
    hud_azimuth: float = -90.0
    hud_elevation: float = 15.0
    zoom_min: float = 0.10
    zoom_max: float = 8.0


CFG = SceneConfig()


# ==================================================================================
#  2. SYSTEM HEALTH AUDITOR — numerical + contact diagnostics
# ==================================================================================
class SystemHealthAuditor:
    """Defensive runtime stability auditor for state vectors and contact manifolds."""

    @staticmethod
    def audit_simulation_state(data: mujoco.MjData) -> Tuple[bool, str]:
        """Return (healthy, message); catches NaN/Inf divergence in qpos/qvel."""
        try:
            if np.isnan(data.qpos).any() or np.isnan(data.qvel).any():
                return False, "CRITICAL: NaN numerical instability in joint vectors!"
            if np.isinf(data.qpos).any() or np.isinf(data.qvel).any():
                return False, "CRITICAL: Infinite state-vector divergence!"
        except Exception as err:  # defensive catch-all
            return False, f"CRITICAL: audit exception: {err}"
        return True, "NOMINAL"

    @staticmethod
    def inspect_contact_manifolds(data: mujoco.MjData) -> Tuple[int, float]:
        """Return (contact_count, deepest_penetration_metres) for the HUD."""
        n_con = int(data.ncon)
        deepest = 0.0
        for i in range(n_con):
            dist = float(data.contact[i].dist)
            if dist < deepest:
                deepest = dist
        return n_con, abs(deepest)


# ==================================================================================
#  3. PERF MONITOR — loop-cost EMA with one-shot over-budget warning
# ==================================================================================
class PerfMonitor:
    """Tracks loop cost with an exponential moving average and warns once."""

    def __init__(self, warn_ms: float):
        self.warn_ms = warn_ms
        self.ema_ms = 0.0
        self._warned = False

    def tick(self, loop_ms: float) -> None:
        """Feed one loop duration; logs a single warning if budget is exceeded."""
        self.ema_ms = 0.9 * self.ema_ms + 0.1 * loop_ms
        if not self._warned and self.ema_ms > self.warn_ms:
            self._warned = True
            LOG.warning("Loop %.1f ms over budget (%.0f ms): keep the viewer WINDOWED, "
                        "close extra MuJoCo windows, or run with --no-hud.",
                        self.ema_ms, self.warn_ms)


# ==================================================================================
#  4. INPUT KEY MAPPER — 12-DOF bimanual table (GLFW ints + OpenCV ASCII)
# ==================================================================================
class InputKeyMapper:
    """Translates raw keycodes from EITHER window into (arm, joint, delta, desc)."""

    def __init__(self, cfg: SceneConfig = CFG):
        self._table: Dict[int, Tuple[str, int, float, str]] = {}
        self._build(cfg)

    def _register(self, ch: str, arm: str, j: int, delta: float, desc: str) -> None:
        """Register one character in both lower and upper case variants."""
        self._table[ord(ch)] = (arm, j, delta, desc)
        self._table[ord(ch.upper())] = (arm, j, delta, desc)

    def _build(self, cfg: SceneConfig) -> None:
        """Populate the full 12-DOF binding table from config step sizes."""
        rb, ra, rg = cfg.step_base, cfg.step_arm, cfg.step_grip
        raw = [
            ("q", "a", "left", 0, rb, "L BaseYaw"),
            ("w", "s", "left", 1, ra, "L Shoulder"),
            ("e", "d", "left", 2, ra, "L Elbow"),
            ("r", "f", "left", 3, ra, "L WristPitch"),
            ("t", "b", "left", 4, ra, "L WristRoll"),
            ("z", "x", "left", 5, rg, "L Gripper"),
            ("u", "j", "right", 0, rb, "R BaseYaw"),
            ("i", "k", "right", 1, ra, "R Shoulder"),
            ("o", "l", "right", 2, ra, "R Elbow"),
            ("p", ";", "right", 3, ra, "R WristPitch"),
            ("[", "'", "right", 4, ra, "R WristRoll"),
            ("n", "m", "right", 5, rg, "R Gripper"),
        ]
        for plus, minus, arm, j, d, desc in raw:
            self._register(plus, arm, j, +d, desc + " +")
            self._register(minus, arm, j, -d, desc + " -")

    def resolve(self, code: int) -> Optional[Tuple[str, int, float, str]]:
        """Defensively resolve a GLFW int or cv2 ASCII code to a command tuple."""
        if not isinstance(code, int) or code <= 0:
            return None
        hit = self._table.get(code)
        if hit is not None:
            return hit
        try:
            ch = chr(code)
            if ch.isalpha():
                return self._table.get(ord(ch.lower()))
        except (ValueError, OverflowError):
            return None
        return None


# ==================================================================================
#  5. INTERACTIVE HUD CAMERA — mouse orbit / pan / zoom free-cam
# ==================================================================================
class InteractiveHudCamera:
    """Owns an MjvCamera free-cam driven by cv2 mouse events on the HUD window."""

    def __init__(self, cfg: SceneConfig = CFG):
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._cfg = cfg
        self._drag: Optional[Tuple[int, int, str]] = None
        self._default_lookat = np.array(cfg.hud_lookat_fallback, dtype=np.float64)
        self.reset()

    def configure(self, lookat: Tuple[float, float, float]) -> None:
        """Set the home framing (called once with the live mug body position)."""
        self._default_lookat = np.array(lookat, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        """Snap back to the configured home framing (double-click also triggers)."""
        self.cam.lookat[:] = self._default_lookat
        self.cam.distance = self._cfg.hud_distance
        self.cam.azimuth = self._cfg.hud_azimuth
        self.cam.elevation = self._cfg.hud_elevation

    def zoom(self, factor: float) -> None:
        """Multiply orbit distance by factor, clamped to configured zoom limits."""
        self.cam.distance = min(max(self.cam.distance * factor,
                                    self._cfg.zoom_min), self._cfg.zoom_max)

    def sync_from_viewer(self, mjv_cam) -> None:
        """Copy the native 3D viewer camera so both windows match ('v' key)."""
        try:
            self.cam.type = mjv_cam.type
            self.cam.lookat[:] = mjv_cam.lookat
            self.cam.distance = mjv_cam.distance
            self.cam.azimuth = mjv_cam.azimuth
            self.cam.elevation = mjv_cam.elevation
        except Exception as err:
            LOG.warning("Camera sync failed: %s", err)

    def _axes(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """Horizontal right-vector and vertical up-vector of the free camera."""
        az = math.radians(self.cam.azimuth)
        el = math.radians(self.cam.elevation)
        d = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
        rx, ry = d[1], -d[0]
        n = math.hypot(rx, ry) or 1.0
        right = (rx / n, ry / n, 0.0)
        up = (right[1] * d[2] - right[2] * d[1],
              right[2] * d[0] - right[0] * d[2],
              right[0] * d[1] - right[1] * d[0])
        return right, up

    def mouse(self, event: int, x: int, y: int, flags: int, _param=None) -> None:
        """cv2 mouse callback: left-orbit, right-pan, mid/wheel-zoom, dbl-reset."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drag = (x, y, "rot")
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._drag = (x, y, "pan")
        elif event == cv2.EVENT_MBUTTONDOWN:
            self._drag = (x, y, "zoom")
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP):
            self._drag = None
        elif event == cv2.EVENT_LBUTTONDBLCLK:
            self.reset()
        elif event == cv2.EVENT_MOUSEWHEEL:
            delta = cv2.getMouseWheelDelta(flags)
            if delta == 0:                       # defensive fallback packing
                delta = (flags >> 16) & 0xFFFF
                if delta > 32767:
                    delta -= 65536
            if delta == 0:
                delta = 120                      # last-resort: one notch
            self.zoom(0.9 ** (delta / 120.0))
        elif event == cv2.EVENT_MOUSEMOVE and self._drag is not None:
            px, py, mode = self._drag
            dx, dy = x - px, y - py
            self._drag = (x, y, mode)
            if mode == "rot":
                self.cam.azimuth -= dx * 0.5
                self.cam.elevation = min(max(self.cam.elevation - dy * 0.5, -85.0), 85.0)
            elif mode == "zoom":
                self.zoom(1.0 + dy * 0.005)
            else:  # pan
                s = self.cam.distance * 0.0012
                right, up = self._axes()
                self.cam.lookat[:] = [self.cam.lookat[i] - right[i] * dx * s
                                      + up[i] * dy * s for i in range(3)]


# ==================================================================================
#  6. HUD OVERLAY ENGINE — resolution-independent telemetry painter
# ==================================================================================
class HUDOverlayEngine:
    """Draws live telemetry, assist state and the keybind legend onto HUD frames."""

    @staticmethod
    def render(frame: np.ndarray, targets: Dict[str, List[float]],
               lo: Dict[str, List[float]], hi: Dict[str, List[float]],
               drawer_open: bool, active_base: str,
               base_targets: Dict[str, List[float]], n_con: int, pen: float,
               fps: float, loop_ms: float, assist_on: bool, n_attached: int) -> np.ndarray:
        """Paint header/footer banners; scales automatically to any frame size."""
        h, w = frame.shape[:2]
        sx, sy = w / 640.0, h / 480.0

        def P(x: float, y: float) -> Tuple[int, int]:
            return int(x * sx), int(y * sy)

        def F(f: float) -> float:
            return f * sx

        def jaw_pct(arm: str) -> int:
            span = hi[arm][5] - lo[arm][5]
            return int(((targets[arm][5] - lo[arm][5]) / span) * 100) if span > 1e-9 else 0

        # ---- header banner ----
        cv2.rectangle(frame, P(0, 0), P(640, 80), (18, 18, 22), -1)
        cv2.putText(frame, "LEFT SO-101  q/a w/s e/d r/f t/b z/x", P(10, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, F(0.42), (0, 255, 0), 1)
        t = targets["left"]
        cv2.putText(frame, f"J1:{t[0]:+.2f} J2:{t[1]:+.2f} J3:{t[2]:+.2f} "
                           f"J4:{t[3]:+.2f} J5:{t[4]:+.2f} Jaw:{jaw_pct('left')}%",
                    P(10, 40), cv2.FONT_HERSHEY_SIMPLEX, F(0.38), (0, 255, 0), 1)
        cv2.putText(frame, "RIGHT SO-101 u/j i/k o/l p/; [/' n/m", P(330, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, F(0.42), (0, 180, 255), 1)
        t = targets["right"]
        cv2.putText(frame, f"J1:{t[0]:+.2f} J2:{t[1]:+.2f} J3:{t[2]:+.2f} "
                           f"J4:{t[3]:+.2f} J5:{t[4]:+.2f} Jaw:{jaw_pct('right')}%",
                    P(330, 40), cv2.FONT_HERSHEY_SIMPLEX, F(0.38), (0, 180, 255), 1)
        bx, by, byaw = base_targets[active_base]
        cv2.putText(frame, f"BASE[{active_base}] xy=({bx:+.2f},{by:+.2f}) "
                           f"yaw={math.degrees(byaw):+.0f}deg | INS/HOME/0 switch",
                    P(10, 62), cv2.FONT_HERSHEY_SIMPLEX, F(0.36), (255, 255, 255), 1)

        # ---- footer banner ----
        cv2.rectangle(frame, P(0, 400), P(640, 480), (18, 18, 22), -1)
        cv2.putText(frame, f"DRAWER y=toggle h=close "
                           f"[{'OPEN' if drawer_open else 'CLOSED'}] | "
                           f"ASSIST(g) {'ON' if assist_on else 'OFF'} held={n_attached} | "
                           f"RESET c | ESC quit",
                    P(10, 420), cv2.FONT_HERSHEY_SIMPLEX, F(0.40), (255, 255, 0), 1)
        cv2.putText(frame, "HUD CAM: L-orbit R-pan wheel/MID zoom | dbl mug | v sync",
                    P(10, 440), cv2.FONT_HERSHEY_SIMPLEX, F(0.34), (180, 220, 255), 1)
        status = (0, 255, 0) if (pen < 0.001 and loop_ms < CFG.perf_warn_ms) else (0, 0, 255)
        cv2.putText(frame, f"Con:{n_con:02d} Pen:{pen * 1000:.2f}mm | "
                           f"HUD {fps:.0f}fps loop {loop_ms:.1f}ms",
                    P(10, 460), cv2.FONT_HERSHEY_SIMPLEX, F(0.38), status, 1)
        return frame


# ==================================================================================
#  7. BACKGROUND HUD RENDERER — offscreen GL loop on its own thread
# ==================================================================================
class BackgroundHUDRenderer:
    """Renders HUD frames on a worker thread so the physics loop never blocks on GL."""

    def __init__(self, model, width: int, height: int):
        self._model = model
        self._w, self._h = width, height
        self._lock = _threading.Lock()
        self._snap = None
        self._evt = _threading.Event()
        self._q: "_queue.Queue" = _queue.Queue(maxsize=1)
        self._stop = False
        self.ok = False
        self._t = _threading.Thread(target=self._loop, daemon=True, name="hud-render")
        self._t.start()

    def publish(self, qpos: np.ndarray, hud_cam) -> None:
        """Hand the worker a fresh (qpos, camera) snapshot from the main loop."""
        cam = hud_cam.cam
        with self._lock:
            self._snap = (qpos.copy(), np.array(cam.lookat, dtype=np.float64).copy(),
                          float(cam.distance), float(cam.azimuth),
                          float(cam.elevation), int(cam.type))
        self._evt.set()

    def latest(self) -> Optional[np.ndarray]:
        """Non-blocking fetch of the newest rendered RGB frame (None if empty)."""
        try:
            return self._q.get_nowait()
        except _queue.Empty:
            return None

    def _loop(self) -> None:
        """Worker body: private MjData + Renderer + GL context, forever until stop."""
        try:
            data = mujoco.MjData(self._model)
            rend = mujoco.Renderer(self._model, height=self._h, width=self._w)
            try:
                rend.disable_shadow()
                rend.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                rend.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            except Exception:
                pass
            cam = mujoco.MjvCamera()
            self.ok = True
            while not self._stop:
                if not self._evt.wait(timeout=0.05):
                    continue
                self._evt.clear()
                with self._lock:
                    snap = self._snap
                if snap is None:
                    continue
                qpos, lookat, dist, az, el, ctype = snap
                n = min(len(qpos), data.qpos.shape[0])
                data.qpos[:n] = qpos[:n]
                cam.type = ctype
                cam.lookat[:] = lookat
                cam.distance, cam.azimuth, cam.elevation = dist, az, el
                mujoco.mj_forward(self._model, data)
                rend.update_scene(data, camera=cam)
                frame = rend.render()
                try:
                    self._q.put_nowait(frame)
                except _queue.Full:
                    try:
                        self._q.get_nowait()
                        self._q.put_nowait(frame)
                    except _queue.Empty:
                        pass
        except Exception as err:
            LOG.warning("Background HUD renderer died: %s (sync fallback).", err)
            self.ok = False

    def close(self) -> None:
        """Signal the worker to exit and wait (briefly) for a clean join."""
        self._stop = True
        self._evt.set()
        self._t.join(timeout=2.0)


# ==================================================================================
#  8. SCENE GENERATOR — staged MJCF builder
# ==================================================================================
class DualArmSceneGenerator:
    """Builds dual_so101_phase1.xml from Assets/Sim/so101_new_calib.xml + local OBJs."""

    def __init__(self, workspace_dir: str = "."):
        self.workspace = Path(workspace_dir).resolve()
        self.sim_dir = self.workspace / "Assets" / "Sim"
        self.models_3d_dir = self.workspace / "Assets" / "3D-Model"
        self.robot_xml = self.sim_dir / "so101_new_calib.xml"
        self.output_xml = self.workspace / "dual_so101_phase1.xml"
        LOG.info("Workspace root: %s", self.workspace)

    def validate_workspace(self) -> bool:
        """Fail fast with a clear message if any required asset path is missing."""
        for p in (self.sim_dir, self.robot_xml, self.models_3d_dir):
            if not p.exists():
                LOG.error("Missing required path: %s", p)
                return False
        return True

    @staticmethod
    def prop_key(stem: str) -> str:
        """Map an OBJ filename stem to a known prop category (or 'other')."""
        k = (stem or "").lower()
        for key in ("mug", "coffee", "plate", "cutlery", "fork"):
            if key in k:
                return key
        return "other"

    @staticmethod
    def obj_stats(path: Path, scale: float, rot: str) -> Tuple[float, float, float]:
        """Parse OBJ vertex bbox -> (cx, cy, min_z) AFTER rotation, in metres."""
        if scale <= 0.0:
            raise ValueError(f"Non-positive scale {scale} for {path.name}")
        mn = [1e9] * 3
        mx = [-1e9] * 3
        n_verts = 0
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("v "):
                    parts = line.split()
                    if len(parts) < 4:
                        continue
                    for i in range(3):
                        v = float(parts[1 + i])
                        mn[i] = min(mn[i], v)
                        mx[i] = max(mx[i], v)
                    n_verts += 1
        if n_verts == 0:
            raise ValueError(f"OBJ '{path.name}' contains no vertices!")
        c = [(mn[i] + mx[i]) * 0.5 for i in range(3)]
        if rot == "x90":
            return c[0] * scale, -c[2] * scale, mn[1] * scale
        if rot == "x-90":
            return c[0] * scale, c[2] * scale, -mx[1] * scale
        return c[0] * scale, c[1] * scale, mn[2] * scale

    @staticmethod
    def box(parent: ET.Element, pos: str, size: str, rgba: str,
            name: Optional[str] = None, conaffinity: str = "3") -> ET.Element:
        """Append a validated box geom (half-extents must be strictly positive)."""
        for tok in size.split():
            if float(tok) <= 0.0:
                raise ValueError(f"Non-positive box half-extent in '{size}'")
        attrib = {"type": "box", "pos": pos, "size": size, "rgba": rgba,
                  "condim": "3", "friction": "1.0 0.005 0.001",
                  "conaffinity": conaffinity}
        if name:
            attrib["name"] = name
        return ET.SubElement(parent, "geom", **attrib)

    @staticmethod
    def _prefix_node(node: ET.Element, prefix: str) -> None:
        """Recursively prefix body/joint names so both arms coexist in one model."""
        if "name" in node.attrib:
            node.attrib["name"] = prefix + node.attrib["name"]
        if "joint" in node.attrib:
            node.attrib["joint"] = prefix + node.attrib["joint"]
        for child in node:
            DualArmSceneGenerator._prefix_node(child, prefix)

    # ---------- stage 1: root, option, assets, visual, world ----------
    def _stage_header(self, robot_root: ET.Element):
        mj = ET.Element("mujoco", model="dual_so101_phase1")
        ET.SubElement(mj, "option", timestep=f"{CFG.physics_timestep}",
                      gravity="0 0 -9.81", integrator="implicitfast",
                      solver=CFG.solver, cone=CFG.cone,
                      iterations=f"{CFG.solver_iterations}",
                      ls_iterations=f"{CFG.solver_ls_iterations}")
        ET.SubElement(mj, "compiler", angle="radian", meshdir="Assets", autolimits="true")
        for child in robot_root:
            if child.tag in ("default", "asset"):
                mj.append(child)
        asset_node = mj.find("asset")
        if asset_node is None:
            raise ValueError("Robot XML has no <asset> section!")
        for mesh_tag in asset_node.findall("mesh"):
            f = mesh_tag.attrib.get("file", "")
            if f and not f.startswith("Sim/"):
                mesh_tag.attrib["file"] = f"Sim/assets/{f}"
            mesh_tag.attrib.pop("scale", None)          # arms stay 1:1 true scale
        for mat in asset_node.findall("material"):
            mat.set("reflectance", "0")                 # no planar reflections = free fps
        visual = ET.SubElement(mj, "visual")
        ET.SubElement(visual, "headlight", ambient="0.4 0.4 0.4",
                      diffuse="0.8 0.8 0.8", specular="0.1 0.1 0.1")
        world = ET.SubElement(mj, "worldbody")
        ET.SubElement(world, "light", pos="0 0 2.5", dir="0 0 -1", directional="true")
        ET.SubElement(world, "geom", name="floor", type="plane",
                      size="2 2 0.05", rgba="0.25 0.3 0.35 1", conaffinity="3")
        ET.SubElement(world, "camera", name="overview", pos="0.6 -0.6 0.5",
                      xyaxes="0.707 0.707 0 -0.408 0.408 0.816")
        return mj, asset_node, world

    # ---------- stage 2: dining table ----------
    def _stage_table(self, world: ET.Element) -> float:
        leg_half = CFG.table_leg_height / 2.0
        top_half = CFG.table_thickness / 2.0
        top_zc = CFG.table_leg_height + top_half
        surface = CFG.table_leg_height + CFG.table_thickness
        table = ET.SubElement(world, "body", name="dining_table")
        self.box(table, f"0 {CFG.table_center_y} {top_zc:.3f}",
                 f"{CFG.table_half_x:.2f} {CFG.table_half_y:.2f} {top_half:.3f}",
                 "0.45 0.30 0.18 1", name="table_top")
        ix = CFG.table_half_x - 0.04
        ly0 = CFG.table_center_y - CFG.table_half_y + 0.04
        ly1 = CFG.table_center_y + CFG.table_half_y - 0.04
        for lx in (-ix, ix):
            for ly in (ly0, ly1):
                self.box(table, f"{lx:.3f} {ly:.3f} {leg_half:.3f}",
                         f"0.02 0.02 {leg_half:.3f}", "0.45 0.30 0.18 1")
        return surface

    # ---------- stage 3: pedestal cabinet + sliding drawer + v5 handle ----------
    def _stage_drawer_unit(self, world: ET.Element) -> ET.Element:
        unit = ET.SubElement(world, "body", name="drawer_unit", pos=f"0 {CFG.unit_y} 0")
        D = "0.25 0.25 0.28 1"
        self.box(unit, "0 0 0.03", "0.19 0.19 0.03", D)
        self.box(unit, " 0.17 0 0.325", "0.01 0.19 0.265", D)
        self.box(unit, "-0.17 0 0.325", "0.01 0.19 0.265", D)
        self.box(unit, "0 -0.175 0.325", "0.17 0.01 0.265", D)
        self.box(unit, "0 0 0.61", "0.19 0.19 0.02", D)
        self.box(unit, "0 0.185 0.275", "0.17 0.01 0.215", D)
        drawer = ET.SubElement(unit, "body", name="drawer", pos="0 0.19 0.54")
        ET.SubElement(drawer, "joint", name="drawer_slide", type="slide", axis="0 1 0",
                      range=f"0 {CFG.drawer_stroke}", damping="5",
                      armature="0.05", frictionloss="0.05")
        self.box(drawer, "0 0 0", "0.175 0.009 0.05", D, name="drawer_front")
        sx, sy = CFG.handle_standoff_x, CFG.handle_standoff_y
        self.box(drawer, f" {sx} {sy} 0", "0.012 0.0245 0.012", D)   # standoff left
        self.box(drawer, f"-{sx} {sy} 0", "0.012 0.0245 0.012", D)   # standoff right
        hx, hy, hz = CFG.handle_bar_half
        self.box(drawer, f"0 {CFG.handle_bar_y} 0", f"{hx} {hy} {hz}",
                 D, name="drawer_handle")
        ET.SubElement(drawer, "site", name="drawer_handle_site",
                      pos=f"0 {CFG.handle_bar_y} 0", size="0.02", rgba="1 0 0 0.5")
        self.box(drawer, "0 -0.17 -0.03", "0.14 0.17 0.008", D)      # floor
        self.box(drawer, " 0.145 -0.17 0", "0.006 0.17 0.035", D)    # wall R
        self.box(drawer, "-0.145 -0.17 0", "0.006 0.17 0.035", D)    # wall L
        self.box(drawer, "0 -0.335 0", "0.14 0.006 0.035", D)        # back
        return drawer

    # ---------- stage 4: physical props (mesh-only collision, free joints) ----------
    def _stage_props(self, world: ET.Element, asset_node: ET.Element) -> None:
        """Top-level free-joint bodies whose visual mesh IS the collision geometry."""
        drawer_world = (0.0, CFG.unit_y + 0.19, 0.54)
        slots = {"plate": (0.00, -0.16, -0.013),
                 "fork": (0.07, -0.10, -0.015),
                 "cutlery": (0.07, -0.22, -0.015)}
        for obj_file in sorted(self.models_3d_dir.glob("*.obj")):
            stem = obj_file.stem
            key = self.prop_key(stem)
            scale = CFG.prop_scale.get(key, 0.001)
            rot = CFG.prop_rot.get(key, "none")
            mass = CFG.prop_mass.get(key, 0.05)
            try:
                cx, cy, minz = self.obj_stats(obj_file, scale, rot)
            except (ValueError, OSError) as err:
                LOG.warning("Skipping prop %s: %s", obj_file.name, err)
                continue
            ET.SubElement(asset_node, "mesh", name=f"mesh_{stem}",
                          file=f"3D-Model/{obj_file.name}",
                          scale=f"{scale} {scale} {scale}")
            extra: Dict[str, str] = {}
            if rot == "x90":
                extra["euler"] = "1.5708 0 0"
            elif rot == "x-90":
                extra["euler"] = "-1.5708 0 0"
            if key in ("mug", "coffee"):
                wx, wy, wz = 0.08, CFG.unit_y + 0.05, 0.63
            else:
                slx, sly, slz = slots.get(key, (0.0, -0.16, -0.013))
                wx = drawer_world[0] + slx
                wy = drawer_world[1] + sly
                wz = drawer_world[2] + slz
            host = ET.SubElement(world, "body", name=f"prop_{stem}",
                                 pos=f"{wx:.4f} {wy:.4f} {wz:.4f}")
            ET.SubElement(host, "freejoint", name=f"joint_{stem}")
            ET.SubElement(host, "geom", name=f"geom_{stem}", type="mesh",
                          mesh=f"mesh_{stem}",
                          pos=f"{-cx:.5f} {-cy:.5f} {-minz:.5f}",
                          rgba="0.85 0.85 0.85 1", mass=f"{mass}", condim="4",
                          friction="2.0 0.005 0.001",
                          solimp="0.9 0.95 0.001 0.5 2", **extra)

    # ---------- stage 5: mobile bases + prefixed arm chains + contact culling ----------
    def _stage_bases_and_arms(self, world: ET.Element, robot_root: ET.Element,
                              surface_z: float, mj: ET.Element) -> None:
        robot_worldbody = robot_root.find("worldbody")
        if robot_worldbody is None:
            raise ValueError("Robot XML has no <worldbody>!")
        for pname, px in (("left_", "-0.20"), ("right_", "0.20")):
            base = ET.SubElement(world, "body", name=f"{pname}mobile_base",
                                 pos=f"{px} -0.05 {surface_z:.3f}")
            ET.SubElement(base, "joint", name=f"{pname}base_x",
                          type="slide", axis="1 0 0", damping="8")
            ET.SubElement(base, "joint", name=f"{pname}base_y",
                          type="slide", axis="0 1 0", damping="8")
            ET.SubElement(base, "joint", name=f"{pname}base_yaw",
                          type="hinge", axis="0 0 1", damping="4")
            ET.SubElement(base, "geom", name=f"{pname}chassis", type="box",
                          size="0.08 0.09 0.015", pos="0 0 0.015",
                          rgba="0.2 0.2 0.22 1", mass="2.0", condim="1", conaffinity="3")
            for side, wx in (("l", -0.085), ("r", 0.085)):
                ET.SubElement(base, "geom", name=f"{pname}{side}_wheel_vis",
                              type="cylinder", size="0.025 0.01",
                              pos=f"{wx} 0 0.015", euler="0 1.5708 0",
                              rgba="0.1 0.1 0.1 1", group="1",
                              contype="0", conaffinity="0")
            mount = ET.SubElement(base, "body", name=f"{pname}arm_mount",
                                  pos="0 0 0.03", euler="0 0 -1.5708")
            for item in robot_worldbody:
                cp = ET.fromstring(ET.tostring(item))
                self._prefix_node(cp, pname)
                mount.append(cp)
            # PERF: cull arm-vs-arm mesh contacts (keep arm-vs-world contacts)
            for geom in mount.iter("geom"):
                if geom.get("contype", "1") != "0":
                    geom.set("contype", "2")
                    geom.set("conaffinity", "1")
        # GRIP: boost jaw friction / torsion / margin on gripper + moving jaw geoms
        for pname in ("left_", "right_"):
            for bname in (f"{pname}gripper", f"{pname}moving_jaw"):
                bnode = mj.find(f".//body[@name='{bname}']")
                if bnode is None:
                    continue
                for geom in bnode.findall("geom"):
                    if geom.get("contype", "1") != "0":
                        geom.set("friction", "2.0 0.005 0.001")
                        geom.set("condim", "4")
                        geom.set("margin", f"{CFG.contact_margin}")

    # ---------- stage 6: observation cameras ----------
    def _stage_cameras(self, world: ET.Element, mj: ET.Element) -> None:
        ET.SubElement(world, "camera", name="top_cam", pos="0 -0.10 1.40", euler="0 0 0")
        for pname in ("left_", "right_"):
            grip = mj.find(f".//body[@name='{pname}gripper']")
            if grip is not None:
                ET.SubElement(grip, "camera", name=f"{pname}wrist_cam",
                              pos="0 0.075 -0.035", euler="-0.85 0 0", fovy="80")

    # ---------- stage 7: actuators (arms copied, drawer + bases appended) ----------
    def _stage_actuators(self, mj: ET.Element, robot_root: ET.Element) -> None:
        act = ET.SubElement(mj, "actuator")
        for pname in ("left_", "right_"):
            for item in robot_root.find("actuator"):
                cp = ET.fromstring(ET.tostring(item))
                self._prefix_node(cp, pname)
                act.append(cp)
        for pname in ("left_", "right_"):
            gact = mj.find(f".//actuator/position[@name='{pname}gripper']")
            if gact is not None:
                gact.set("forcerange", "-5 5")       # stronger hold for real picks
        ET.SubElement(act, "position", name="drawer_slide", joint="drawer_slide",
                      kp="150", kv="15", ctrlrange=f"0 {CFG.drawer_stroke}",
                      forcerange="-100 100")
        for pname in ("left_", "right_"):
            ET.SubElement(act, "position", name=f"{pname}base_x_act",
                          joint=f"{pname}base_x", kp="200", kv="20",
                          ctrlrange="-0.55 0.55", forcerange="-200 200")
            ET.SubElement(act, "position", name=f"{pname}base_y_act",
                          joint=f"{pname}base_y", kp="200", kv="20",
                          ctrlrange="-0.55 0.55", forcerange="-200 200")
            ET.SubElement(act, "position", name=f"{pname}base_yaw_act",
                          joint=f"{pname}base_yaw", kp="150", kv="20",
                          ctrlrange="-3.14 3.14", forcerange="-60 60")

    # ---------- assemble all stages ----------
    def build_scene_tree(self) -> ET.ElementTree:
        robot_root = ET.parse(self.robot_xml).getroot()
        mj, asset_node, world = self._stage_header(robot_root)
        surface_z = self._stage_table(world)
        self._stage_drawer_unit(world)
        self._stage_props(world, asset_node)
        self._stage_bases_and_arms(world, robot_root, surface_z, mj)
        self._stage_cameras(world, mj)
        self._stage_actuators(mj, robot_root)
        return ET.ElementTree(mj)

    def write_scene(self, tree: ET.ElementTree) -> bool:
        try:
            ET.indent(tree, space="  ")
            tree.write(self.output_xml, encoding="utf-8", xml_declaration=False)
            LOG.info("Scene written: %s", self.output_xml)
            return True
        except OSError as err:
            LOG.critical("Failed writing scene XML: %s", err)
            return False

    def open_secondary_test_window(self) -> None:
        """OPTIONAL unsynced CLI viewer (independent sim copy - visual diff only)."""
        LOG.warning("Spawning UNSYNCED secondary CLI viewer (independent sim copy).")
        subprocess.Popen([sys.executable, "-m", "mujoco.viewer",
                          "--mjcf", str(self.output_xml)])

    def generate(self, spawn_secondary: bool = False, use_hud: bool = True,
                 hud_fps: Optional[float] = None) -> None:
        if not self.validate_workspace():
            sys.exit(1)
        if not self.write_scene(self.build_scene_tree()):
            sys.exit(1)
        if spawn_secondary:
            self.open_secondary_test_window()
        TeleopRunner(str(self.output_xml), use_hud=use_hud, hud_fps=hud_fps).run()


# ==================================================================================
#  9. TELEOP RUNNER — 500 Hz physics catch-up + 60 Hz paced render + slew controls
# ==================================================================================
class TeleopRunner:
    """Drives the live sim from the native viewer AND the OpenCV HUD window."""

    def __init__(self, xml_path: str, use_hud: bool = True,
                 hud_fps: Optional[float] = None):
        self.use_hud = bool(use_hud and HAS_CV2 and _cv_gui_available())
        self.hud_fps = float(hud_fps or CFG.hud_fps)
        self.mapper = InputKeyMapper(CFG)
        self.hud_cam = InteractiveHudCamera(CFG)
        self.perf = PerfMonitor(CFG.perf_warn_ms)
        self._viewer = None
        self.renderer = None
        self._renderer_err = ""
        self._next_renderer_retry = 0.0
        self._logged_unknown: Set[int] = set()
        self.assist_on = True
        self.bg = None
        try:
            self.model = mujoco.MjModel.from_xml_path(xml_path)
            self.data = mujoco.MjData(self.model)
        except Exception as err:
            LOG.critical("XML load failure: %s", err)
            sys.exit(1)

        self.arms = ["left", "right"]
        self.targets = {a: list(CFG.home_pose) for a in self.arms}
        self.smooth = {a: list(CFG.home_pose) for a in self.arms}
        self.base_targets = {a: [0.0, 0.0, 0.0] for a in self.arms}
        self.base_smooth = {a: [0.0, 0.0, 0.0] for a in self.arms}
        self.active_robot = "left"
        self.drawer_target = 0.0
        self.drawer_smoothed = 0.0
        self._attached: Dict[str, Optional[int]] = {"left": None, "right": None}

        self.act_addr: Dict[str, int] = {}
        self.lo: Dict[str, List[float]] = {a: [0.0] * 6 for a in self.arms}
        self.hi: Dict[str, List[float]] = {a: [0.0] * 6 for a in self.arms}
        missing: List[str] = []
        for a in self.arms:
            for k, j in enumerate(CFG.joints):
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{a}_{j}")
                if aid == -1:
                    missing.append(f"{a}_{j}")
                    continue
                self.act_addr[f"{a}_{j}"] = aid
                self.lo[a][k], self.hi[a][k] = self.model.actuator_ctrlrange[aid]
        self.site_ids = {a: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE,
                                              f"{a}_gripperframe") for a in self.arms}
        self.prop_ids = [b for b in range(self.model.nbody)
                         if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b)
                             or "").startswith("prop_")]
        self.drawer_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR,
                                               "drawer_slide")
        dj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
        self.drawer_qpos_adr = self.model.jnt_qposadr[dj] if dj != -1 else -1
        self.base_act_addr = {f"{b}_{ax}": mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{b}_base_{ax}_act")
            for b in self.arms for ax in ("x", "y", "yaw")}
        db = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "drawer")
        self.drawer_body_ids: Set[int] = set()
        if db != -1:
            self.drawer_body_ids.add(db)
            for b_id in range(self.model.nbody):
                p = self.model.body_parentid[b_id]
                while p > 0:
                    if p == db:
                        self.drawer_body_ids.add(b_id)
                        break
                    p = self.model.body_parentid[p]
        if missing:
            LOG.critical("Missing actuators: %s", missing)
            sys.exit(1)

        if self.use_hud:
            self._try_create_renderer()
            self._anchor_camera_to_mug()
        LOG.info("Schema verified: %d arm actuators, %d props, assist=%s, hud=%s.",
                 len(self.act_addr), len(self.prop_ids), self.assist_on, self.use_hud)

    # ---------- renderer lifecycle ----------
    def _try_create_renderer(self) -> bool:
        """Create the offscreen renderer; fall back to smaller size, then give up."""
        for (w, h) in ((CFG.render_w, CFG.render_h), (400, 300)):
            try:
                self.renderer = mujoco.Renderer(self.model, height=h, width=w)
                try:
                    self.renderer.disable_shadow()
                    self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                    self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                except Exception:
                    pass
                LOG.info("Offscreen renderer OK (%dx%d, shadows+reflections off).", w, h)
                return True
            except Exception as err:
                self._renderer_err = str(err)
                self.renderer = None
        LOG.warning("Offscreen renderer unavailable: %s", self._renderer_err)
        return False

    def _ensure_renderer(self, now: float) -> None:
        """Lazy retry: GL context may only exist after the native viewer opened."""
        if self.renderer is None and now >= self._next_renderer_retry:
            self._next_renderer_retry = now + 2.0
            self._try_create_renderer()

    def _anchor_camera_to_mug(self) -> None:
        """Point the HUD free-cam at the live mug body (fallback if not found)."""
        lookat: Optional[Tuple[float, float, float]] = None
        try:
            mujoco.mj_forward(self.model, self.data)
            for b_id in self.prop_ids:
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
                if "mug" in name.lower() or "coffee" in name.lower():
                    p = self.data.xpos[b_id]
                    lookat = (float(p[0]), float(p[1]),
                              float(p[2]) + CFG.hud_lookat_z_offset)
                    break
        except Exception as err:
            LOG.warning("Mug lookup failed (%s).", err)
        self.hud_cam.configure(lookat or CFG.hud_lookat_fallback)

    @staticmethod
    def _precise_wait(deadline: float) -> None:
        """Coarse sleep + spin-lock tail => jitter-free frame pacing on Windows."""
        remaining = deadline - time.perf_counter()
        if remaining > CFG.spin_margin_s:
            time.sleep(remaining - CFG.spin_margin_s)
        while time.perf_counter() < deadline:
            pass

    # ---------- state helpers ----------
    def apply_home(self) -> None:
        """Full reset: physics, targets, smoothed signals, drawer and assist state."""
        mujoco.mj_resetData(self.model, self.data)
        self.drawer_target = 0.0
        self.drawer_smoothed = 0.0
        self._attached = {"left": None, "right": None}
        for b in self.arms:
            self.base_targets[b] = [0.0, 0.0, 0.0]
            self.base_smooth[b] = [0.0, 0.0, 0.0]
            self.targets[b] = list(CFG.home_pose)
            self.smooth[b] = list(CFG.home_pose)
            for k, j in enumerate(CFG.joints):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{b}_{j}")
                if jid != -1:
                    self.data.qpos[self.model.jnt_qposadr[jid]] = CFG.home_pose[k]
                self.data.ctrl[self.act_addr[f"{b}_{j}"]] = CFG.home_pose[k]
            for ax in ("x", "y", "yaw"):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT,
                                        f"{b}_base_{ax}")
                if jid != -1:
                    self.data.qpos[self.model.jnt_qposadr[jid]] = 0.0
        mujoco.mj_forward(self.model, self.data)
        LOG.info("RESET: arms + bases + drawer restored.")

    def hud_print(self) -> None:
        """Console status line. Uses only self.* fields (never a keycode)."""
        bx, by, byaw = self.base_targets[self.active_robot]
        LOG.info("[%s] base=(%+.2f,%+.2f) yaw=%+.0fdeg | drawer=%s | assist=%s | %s=%s",
                 self.active_robot.upper(), bx, by, math.degrees(byaw),
                 "OPEN" if self.drawer_target > 0.08 else "CLOSED",
                 "ON" if self.assist_on else "OFF",
                 self.active_robot.upper(),
                 [round(v, 2) for v in self.targets[self.active_robot]])

    # ---------- unified key handling ----------
    def apply_key(self, code: int) -> Optional[str]:
        """Single entry point for keys from BOTH windows; returns 'exit' on ESC."""
        if code is None or code <= 0 or code == 255:
            return None
        if code == 27:
            return "exit"
        try:
            ch = chr(code).lower()
        except (ValueError, OverflowError):
            ch = ""
        b = self.active_robot
        if ch == "c":
            self.apply_home(); self.hud_print(); return None
        if ch == "g":
            self.assist_on = not self.assist_on
            self._attached = {"left": None, "right": None}
            LOG.info("Grasp assist %s.", "ON" if self.assist_on else "OFF")
            self.hud_print(); return None
        if ch == "v" and self._viewer is not None:
            self.hud_cam.sync_from_viewer(self._viewer.cam); return None
        if ch in ("=", "+") or code == 334:
            self.hud_cam.zoom(0.9); return None
        if ch in ("-", "_") or code == 333:
            self.hud_cam.zoom(1.1); return None
        if _is_toggle(code) or ch == "0":
            self.active_robot = "right" if b == "left" else "left"
            self.hud_print(); return None
        bt = self.base_targets[b]
        if code in (328, 265) or ch == "8":
            bt[0] += CFG.base_drive_step * math.sin(bt[2])
            bt[1] += CFG.base_drive_step * math.cos(bt[2])
        elif code in (322, 264) or ch == "2":
            bt[0] -= CFG.base_drive_step * math.sin(bt[2])
            bt[1] -= CFG.base_drive_step * math.cos(bt[2])
        elif code in (324, 263) or ch == "4":
            bt[2] += CFG.base_yaw_step
        elif code in (326, 262) or ch == "6":
            bt[2] -= CFG.base_yaw_step
        elif code == 327 or ch == "7":
            bt[2] += math.pi / 4.0
        elif code == 329 or ch == "9":
            bt[2] -= math.pi / 4.0
        elif code in (325, 32) or ch == "5":
            self.base_targets[b] = [0.0, 0.0, 0.0]
        elif ch == "y":
            self.drawer_target = 0.0 if self.drawer_target > 0.08 else CFG.drawer_stroke
        elif ch == "h":
            self.drawer_target = 0.0
        else:
            hit = self.mapper.resolve(code)
            if hit is None:
                if code not in self._logged_unknown:
                    self._logged_unknown.add(code)
                    LOG.warning("Unmapped keycode %d (char %r).", code, ch)
                return None
            arm, j, delta, desc = hit
            self.targets[arm][j] = min(max(self.targets[arm][j] + delta,
                                           self.lo[arm][j]), self.hi[arm][j])
            LOG.info("[%s] %s -> %+.2f rad", arm.upper(), desc, self.targets[arm][j])
        for i in (0, 1):
            self.base_targets[b][i] = min(max(self.base_targets[b][i],
                                              -CFG.base_limit), CFG.base_limit)
        self.base_targets[b][2] = math.atan2(math.sin(self.base_targets[b][2]),
                                             math.cos(self.base_targets[b][2]))
        self.hud_print()
        return None

    # ---------- per-tick helpers ----------
    def _jaw_frac(self, arm: str) -> float:
        """Normalised gripper opening (0=closed .. 1=open) from current targets."""
        span = self.hi[arm][5] - self.lo[arm][5]
        return (self.targets[arm][5] - self.lo[arm][5]) / span if span > 1e-9 else 0.0

    def _step_assist(self) -> int:
        """Soft-magnet grasp assist; returns how many props are currently held."""
        self.data.qfrc_applied.fill(0)
        if not self.assist_on:
            return 0
        held = 0
        for a in self.arms:
            sid = self.site_ids[a]
            if sid == -1:
                continue
            jaw = self._jaw_frac(a)
            site_pos = self.data.site_xpos[sid]
            cur = self._attached[a]
            if cur is not None:
                d = np.linalg.norm(self.data.xpos[cur] - site_pos)
                if jaw > CFG.assist_release_jaw or d > CFG.assist_release_dist:
                    self._attached[a] = None
                    cur = None
            if cur is None and jaw < CFG.assist_engage_jaw:
                best, bd = None, CFG.assist_radius
                for bid in self.prop_ids:
                    d = np.linalg.norm(self.data.xpos[bid] - site_pos)
                    if d < bd:
                        bd, best = d, bid
                self._attached[a] = best
                cur = best
            if cur is not None:
                held += 1
                p_pos = self.data.xpos[cur].copy()
                vel = np.zeros(6)
                mujoco.mj_objectVelocity(self.model, self.data,
                                         mujoco.mjtObj.mjOBJ_BODY, cur, vel, False)
                force = CFG.assist_kp * (site_pos - p_pos) - CFG.assist_kd * vel[3:]
                n = np.linalg.norm(force)
                if n > CFG.assist_force_max:
                    force *= CFG.assist_force_max / n
                mujoco.mj_applyFT(self.model, self.data, force, np.zeros(3), p_pos, cur, self.data.qfrc_applied)
        return held

    def _slew_commands(self) -> None:
        """Exponential easing: actuators chase targets instead of snapping."""
        for a in self.arms:
            for k in range(6):
                self.smooth[a][k] += (self.targets[a][k] - self.smooth[a][k]) * CFG.ctrl_slew
                self.data.ctrl[self.act_addr[f"{a}_{CFG.joints[k]}"]] = self.smooth[a][k]
            for i, ax in enumerate(("x", "y", "yaw")):
                self.base_smooth[a][i] += ((self.base_targets[a][i] - self.base_smooth[a][i])
                                           * CFG.base_slew)
                self.data.ctrl[self.base_act_addr[f"{a}_{ax}"]] = self.base_smooth[a][i]
        if self.drawer_act_id != -1:
            self.drawer_smoothed += (self.drawer_target - self.drawer_smoothed) * CFG.drawer_slew
            self.data.ctrl[self.drawer_act_id] = self.drawer_smoothed

    # ---------- main loop ----------
    def run(self) -> None:
        """Launch viewer + HUD, then run the decoupled physics/render loop forever."""
        if self.use_hud:
            cv2.namedWindow(CFG.hud_title, cv2.WINDOW_NORMAL)
            cv2.setMouseCallback(CFG.hud_title, self.hud_cam.mouse)
            try:
                self.bg = BackgroundHUDRenderer(self.model, CFG.render_w, CFG.render_h)
                time.sleep(0.2)
                if not self.bg.ok:
                    self.bg = None
            except Exception as err:
                LOG.warning("BG renderer unavailable (%s); sync HUD fallback.", err)
                self.bg = None
        else:
            LOG.warning("OpenCV GUI unavailable -> running without HUD window.")

        last_hud = time.time()
        self.apply_home()
        self.hud_print()
        LOG.info("Loop: 500 Hz physics catch-up | %.0f Hz paced render | %s/%s/it%d.",
                 self.hud_fps, CFG.solver, CFG.cone, CFG.solver_iterations)

        timestep = float(self.model.opt.timestep)
        target_dt = 1.0 / 60.0                    # paced loop rate for input latency
        acc = 0.0
        prev = time.perf_counter()
        hud_fps_ema = self.hud_fps
        last_fps_stamp = time.time()

        try:
            with mujoco.viewer.launch_passive(
                    self.model, self.data,
                    key_callback=lambda k, _m=None: self.apply_key(k)) as viewer:
                self._viewer = viewer
                if hasattr(viewer, "_key_callback") and viewer._key_callback:
                    viewer._key_callback(96)      # collapse left panel
                    viewer._key_callback(259)     # collapse right panel
                try:
                    scn = getattr(viewer, "scn", None)
                    if scn is not None:
                        scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                        scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                except Exception:
                    pass
                while viewer.is_running():
                    loop_t0 = time.perf_counter()
                    healthy, msg = SystemHealthAuditor.audit_simulation_state(self.data)
                    if not healthy:
                        LOG.critical(msg)
                        break

                    # drag-select drawer override
                    sel = getattr(viewer, "selected", -1)
                    if sel in self.drawer_body_ids and self.drawer_act_id != -1:
                        self.drawer_target = float(self.data.qpos[self.drawer_qpos_adr])
                        self.drawer_smoothed = self.drawer_target

                    self._slew_commands()
                    held = self._step_assist()

                    # wall-clock physics catch-up (capped, never slow-mo)
                    nowp = time.perf_counter()
                    acc += nowp - prev
                    prev = nowp
                    n_steps = min(int(acc / timestep), CFG.max_catchup_steps)
                    if n_steps > 0:
                        acc -= n_steps * timestep
                        for _ in range(n_steps):
                            mujoco.mj_step(self.model, self.data)
                    viewer.sync()

                    # decoupled HUD refresh
                    now = time.time()
                    if self.use_hud:
                        if self.bg is not None:
                            if now - last_hud >= 1.0 / self.hud_fps:
                                last_hud = now
                                self.bg.publish(self.data.qpos, self.hud_cam)
                            rgb = self.bg.latest()
                            if rgb is not None:
                                frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                                n_con, pen = SystemHealthAuditor.inspect_contact_manifolds(self.data)
                                dt = now - last_fps_stamp
                                if dt > 0:
                                    hud_fps_ema = 0.9 * hud_fps_ema + 0.1 / dt
                                last_fps_stamp = now
                                cv2.imshow(CFG.hud_title, HUDOverlayEngine.render(
                                    frame, self.targets, self.lo, self.hi,
                                    self.drawer_target > 0.08, self.active_robot,
                                    self.base_targets, n_con, pen, hud_fps_ema,
                                    self.perf.ema_ms, self.assist_on, held))
                        elif now - last_hud >= 1.0 / self.hud_fps:
                            last_hud = now
                            frame = None
                            self._ensure_renderer(now)
                            if self.renderer is not None:
                                try:
                                    self.renderer.update_scene(self.data,
                                                               camera=self.hud_cam.cam)
                                    frame = cv2.cvtColor(self.renderer.render(),
                                                         cv2.COLOR_RGB2BGR)
                                except Exception:
                                    frame = None
                            if frame is None:
                                frame = np.full((480, 640, 3), 40, np.uint8)
                            n_con, pen = SystemHealthAuditor.inspect_contact_manifolds(self.data)
                            cv2.imshow(CFG.hud_title, HUDOverlayEngine.render(
                                frame, self.targets, self.lo, self.hi,
                                self.drawer_target > 0.08, self.active_robot,
                                self.base_targets, n_con, pen, hud_fps_ema,
                                self.perf.ema_ms, self.assist_on, held))

                    cv_key = cv2.waitKey(1) & 0xFF if HAS_CV2 else 255
                    if cv_key != 255 and self.apply_key(cv_key) == "exit":
                        break

                    # precision frame pacing to the 60 Hz loop budget
                    self._precise_wait(loop_t0 + target_dt)
                    self.perf.tick((time.perf_counter() - loop_t0) * 1000.0)
        except Exception as err:
            LOG.error("Runtime error: %s", err)
        finally:
            if self.bg is not None:
                self.bg.close()
            if self.renderer is not None:
                self.renderer.close()
            if HAS_CV2:
                cv2.destroyAllWindows()
            LOG.info("Teleop runner cleanly halted.")


# ==================================================================================
#  10. ENTRY POINT
# ==================================================================================
if __name__ == "__main__":
    _args = [a for a in sys.argv[1:] if not a.startswith("--")]
    _secondary = "--secondary" in sys.argv
    _hud = "--no-hud" not in sys.argv
    _fps = None
    if "--hud-fps" in sys.argv:
        try:
            _fps = float(sys.argv[sys.argv.index("--hud-fps") + 1])
        except (ValueError, IndexError):
            _fps = None
    DualArmSceneGenerator(_args[0] if _args else ".").generate(
        spawn_secondary=_secondary, use_hud=_hud, hud_fps=_fps)