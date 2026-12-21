"""SO-101 capture, playback and state-based imitation lab."""

import argparse
import base64
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from gen_scene import DualArmSceneGenerator, TeleopRunner

try:
    import cv2
except ImportError:
    cv2 = None  # Only required by the legacy recorder and offline video export.

ROOT = Path(__file__).resolve().parent
CAMERAS = ("top_cam", "left_wrist_cam", "right_wrist_cam")
FPS = 30


def setup(root):
    import libarchive

    for name in ("Sim", "3D-Model"):
        with libarchive.file_reader(str(ROOT / (name + ".rar"))) as archive:
            for entry in archive:
                path = root / "Assets" / entry.pathname
                if not entry.isfile or path.suffix.lower() not in (
                    ".stl",
                    ".obj",
                    ".xml",
                ):
                    continue
                if not path.resolve().is_relative_to((root / "Assets").resolve()):
                    raise ValueError(path)
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_bytes(b"".join(entry.get_blocks()))
    g = DualArmSceneGenerator(str(root))
    if not g.validate_workspace() or not g.write_scene(g.build_scene_tree()):
        raise RuntimeError("Scene generation failed")
    mj.MjModel.from_xml_path(str(g.output_xml))


class Lab:
    def __init__(self, root, scene_file="dual_so101_phase1.xml"):
        xml = root / scene_file
        self.digest = hashlib.sha256(xml.read_bytes()).hexdigest()
        self.sim = TeleopRunner(str(xml), use_hud=False)
        self.m, self.d = self.sim.model, self.sim.data
        self.m.vis.quality.offsamples = 0
        self.indices = self.m.jnt_qposadr[self.m.actuator_trnid[:, 0]]
        self.names = [self.m.actuator(i).name for i in range(self.m.nu)]
        self.reset()

    def reset(self):
        self.sim.apply_home()
        self.tick = 0
        self.rows = []

    def step(self, action=None):
        if action is None:
            self.sim._slew_commands()
            self.sim._step_assist()
        else:
            self.d.ctrl[:] = action
        self.rows.append(
            (
                self.d.time,
                self.d.qpos.copy(),
                self.d.ctrl.copy(),
                action is None and self.sim.assist_on,
            )
        )
        self.tick += 1
        dt = self.m.opt.timestep
        count = round(self.tick / (FPS * dt)) - round(self.d.time / dt)
        mj.mj_step(self.m, self.d, nstep=count)
        if (
            not np.isfinite(self.d.qpos).all()
            or abs(self.d.time - self.tick / FPS) > dt
        ):
            raise RuntimeError("Physics diverged or reset")

    def save(self, path, source):
        t, q, a, assist = map(np.asarray, zip(*self.rows))
        with path.open("xb") as f:
            np.savez_compressed(
                f,
                time=t,
                qpos=q,
                state=q[:, self.indices],
                action=a,
                names=self.names,
                assist=assist,
                source=source,
                scene=self.digest,
                fps=FPS,
            )
        print(path, len(t), "frames")

    def load(self, path):
        with np.load(path, allow_pickle=False) as z:
            if z["scene"] != self.digest or list(z["names"]) != self.names:
                raise ValueError("Scene or actuator order mismatch")
            return dict(z)


def record(lab, folder):
    active = False
    with mj.Renderer(lab.m, height=480, width=640) as renderer:
        while True:
            start = time.monotonic()
            renderer.update_scene(lab.d, camera="top_cam")
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            label = (
                f"REC  {lab.tick / FPS:.1f}s" if active else "ENTER to record from home"
            )
            cv2.putText(frame, label, (16, 32), 0, 0.7, (40, 180, 255), 2)
            cv2.imshow("SO-101 | Enter save / Backspace discard / Esc quit", frame)
            key = (
                cv2.waitKey(max(1, int(1000 * (1 / FPS - time.monotonic() + start))))
                & 255
            )
            if key == 27:
                break
            if key in (13, 10, 8, 127, ord("c")):
                if active and key in (13, 10):
                    lab.save(folder / f"human-{time.time_ns()}.npz", "human")
                active = not active and key in (13, 10)
                lab.reset()
            elif active:
                lab.sim.apply_key(key)
            if active:
                lab.step()
    cv2.destroyAllWindows()


def demo(lab, path):
    lab.sim.assist_on = False
    events = {
        10: "y",
        20: "qu",
        25: "qu",
        30: "qu",
        40: "wi",
        55: "wi",
        70: "sk",
        80: "sk",
        85: "aj",
        90: "aj",
        95: "aj",
        110: "h",
    }
    for i in range(150):
        for key in events.get(i, ""):
            lab.sim.apply_key(ord(key))
        lab.step()
    lab.save(path, "scripted")


def replay(lab, path):
    z = lab.load(path)
    frames = np.lib.format.open_memmap(
        path.with_suffix(".npy"),
        mode="w+",
        dtype="uint8",
        shape=(len(z["time"]), 3, 240, 320, 3),
    )
    encoder = shutil.which("ffmpeg")
    if not encoder:
        from imageio_ffmpeg import get_ffmpeg_exe

        encoder = get_ffmpeg_exe()
    cmd = [
        encoder,
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "960x336",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path.with_suffix(".mp4")),
    ]
    with (
        mj.Renderer(lab.m, height=240, width=320) as r,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc,
    ):
        for i, q in enumerate(z["qpos"]):
            lab.d.qpos[:] = q
            mj.mj_forward(lab.m, lab.d)
            canvas = np.full((336, 960, 3), (12, 20, 30), np.uint8)
            for j, cam in enumerate(CAMERAS):
                r.update_scene(lab.d, camera=cam)
                r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                frames[i, j] = r.render()
                x = j * 320
                canvas[48:288, x : x + 320] = frames[i, j]
                cv2.putText(
                    canvas,
                    f"0{j + 1}   {cam.upper()}",
                    (x + 16, 30),
                    0,
                    0.57,
                    (105, 234, 206),
                    1,
                    16,
                )
            drawer = z["state"][i, lab.sim.drawer_act_id] * 1000
            label = f"SO-101    /    {str(z['source']).upper()}      {z['time'][i]:05.2f} s        DRAWER   {drawer:5.1f} mm"
            cv2.putText(canvas, label, (16, 317), 0, 0.58, (230, 238, 249), 1, 16)
            canvas[-4:, : round(960 * (i + 1) / len(frames))] = (105, 234, 206)
            proc.stdin.write(canvas.tobytes())
    frames.flush()
    if proc.returncode:
        raise RuntimeError("Video encoding failed")


def train(lab, paths, output):
    """Fit regularized regression on measured joints and smooth phase features."""
    import openvino as ov
    from openvino import opset13 as op

    episodes = [lab.load(p) for p in paths]
    if any(len(z["time"]) < 2 for z in episodes):
        raise ValueError("Training requires at least two samples per episode")

    def inputs(z):
        return np.column_stack([z["state"], np.linspace(0, 1, len(z["time"]))])

    x = np.vstack([inputs(z) for z in episodes])
    y = np.vstack([z["action"] for z in episodes])
    centers = np.linspace(0, 1, 48)[None, :].astype("f")
    basis = np.exp(-(((x[:, -1:] - centers) * 35) ** 2))
    design = np.column_stack([x, basis])
    weights = np.linalg.solve(
        design.T @ design + 0.05 * np.eye(design.shape[1]), design.T @ y
    ).astype("f")
    param = op.parameter([1, 20], np.float32, name="state_phase")
    phase = op.gather(param, [19], 1)
    delta = (phase - op.constant(centers)) * op.constant(np.float32(35))
    features = op.concat([param, op.exp(op.negative(delta * delta))], 1)
    pred = op.matmul(features, weights, False, False)
    model = ov.Model([pred], [param], "SO101_Ridge")
    model.set_rt_info(lab.digest, ["scene"])
    ov.save_model(model, output, compress_to_fp16=True)


def evaluate(lab, path, model_path, device):
    import openvino as ov

    z = lab.load(path)
    if len(z["time"]) < 2:
        raise ValueError("Evaluation requires at least two samples")
    core = ov.Core()
    model = core.read_model(model_path)
    if model.get_rt_info(["scene"]).value != lab.digest:
        raise ValueError("Policy scene mismatch")
    policy = core.compile_model(model, device, {"INFERENCE_PRECISION_HINT": "f32"})
    latency = []
    lo, hi = lab.m.actuator_ctrlrange.T
    for phase in np.linspace(0, 1, len(z["time"])):
        x = np.append(lab.d.qpos[lab.indices], phase).astype("f")[None]
        start = time.perf_counter_ns()
        action = policy([x])[0][0].copy()
        latency.append((time.perf_counter_ns() - start) / 1e6)
        lab.step(np.clip(action, lo, hi))
    states = np.array([row[1] for row in lab.rows])[:, lab.indices]
    drawer = lab.sim.drawer_act_id
    error = states - z["state"]
    stats = {
        "device": core.get_property(device, "FULL_DEVICE_NAME"),
        "reference": path.name,
        "frames": len(states),
        "arm_rmse_rad": float(np.sqrt(np.mean(error[:, :12] ** 2))),
        "drawer_rmse_mm": float(1000 * np.sqrt(np.mean(error[:, drawer] ** 2))),
        "peak_drawer_mm": float(1000 * states[:, drawer].max()),
        "median_call_ms": float(np.median(latency[1:])),
    }
    out = path.with_name(f"policy-{time.time_ns()}.npz")
    lab.save(out, "policy")
    report = json.dumps(stats, indent=2)
    out.with_suffix(".json").write_text(report)
    print(report)
    video = path.with_suffix(".mp4")
    payload = dict(
        stats,
        ref=z["state"].tolist(),
        pred=states.tolist(),
        names=lab.names,
        time=z["time"].tolist(),
        source=str(z["source"]),
        video="data:video/mp4;base64," + base64.b64encode(video.read_bytes()).decode()
        if video.exists()
        else None,
    )
    template = (ROOT / "report.html").read_text()
    out.with_suffix(".html").write_text(
        template.replace("__DATA__", json.dumps(payload).replace("<", r"\u003c"))
    )
    print(out.with_suffix(".html"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "runs")
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name in ("setup", "demo", "record", "replay", "train", "eval"):
        sub = commands.add_parser(name)
        if name in ("replay", "eval"):
            sub.add_argument("episode", type=Path)
        if name == "train":
            sub.add_argument("episodes", type=Path, nargs="+")
        if name == "eval":
            sub.add_argument("--device", default="CPU")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.cmd == "setup":
        return setup(root)
    lab = Lab(root)
    model = root / "policy.xml"
    if args.cmd == "demo":
        demo(lab, root / f"demo-{time.time_ns()}.npz")
    elif args.cmd == "record":
        record(lab, root)
    elif args.cmd == "replay":
        replay(lab, args.episode)
    elif args.cmd == "train":
        train(lab, args.episodes, model)
    else:
        evaluate(lab, args.episode, model, args.device)


if __name__ == "__main__":
    main()
