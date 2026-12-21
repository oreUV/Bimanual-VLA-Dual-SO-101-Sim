# Dual SO-101 • Bimanual imitation lab

Record two simulated SO-101 arms, reconstruct synchronized camera views, and compare a learned controller against a reference trajectory on an Intel CPU.

**Start with the [motion review](docs/motion-review.html).** Download the HTML file and open it locally. Choose a joint, scrub the video, and compare measured positions with the policy rollout. The five-second example moves both arms and operates a separately actuated drawer. It tests the software pipeline. This baseline does not train the scripted drawer sequence.

## Studio 2.3 • Handle to drawer

At launch the orange right arm grips the mug by its handle. The teal left arm pulls the drawer open while the right holds the mug, then the right lowers the mug into the drawer and releases it. F6 repeats the sequence. Space pauses it. C returns to the original manual scene and Enter starts a manual recording.

The timed trajectory assumes the supplied scene. Studio generates a separate stow.xml with a 14 cm side plate, a centered two-post pull, a smaller drawer front, a mug with a separately collidable handle, and high-friction fingertip pads. The mug shell uses a cylindrical collision proxy. The drawer motor has zero gain. No attachment or magnetic assist is used. Success requires a handle lift over 5 cm, a left-hand pull, and at least one second of stable upright support inside the drawer after release.

## Studio controls

![Single-window desktop simulator](docs/studio.png)

**Windows x64 portable edition** — extract the entire ZIP and open `START.bat`. The bundled interpreter runs only the simulator and capture tools. Use `LAB.bat` for the optional training environment. See [START-HERE.txt](START-HERE.txt) for controls and troubleshooting.

**From a checkout** — install the lab dependencies below, run `python lab.py setup`, then `python studio.py` from a graphical terminal. One GLFW window displays the active camera, joint controls, drawer, assist and recording status. Click controls or use the keyboard. Enter begins a take from home. Press Enter again to save, or Backspace to discard. Closing Studio saves a nonempty active take.

Press F1–F4 to switch between orbit, top and the wrist cameras. Drag to orbit, right-drag to pan, scroll to zoom. F5 toggles shadows. Space pauses simulation. The compact display meshes are for interactive rendering only. The simulation and offline data pipeline use original model geometry. Run `python studio.py --full` for original display meshes. To regenerate `preview.npz` after changing assets, install `meshoptimizer==0.2.30a0` and run `python build_preview.py` after setup. Run `python check_studio.py` with a display to check the interactive path.

## Run the experiment

Use Python 3.12, system libarchive with RAR5 support, and FFmpeg with libx264. The cloud machine already has a virtual environment at `/workspace/so101/venv`. Activate it with `source /workspace/so101/venv/bin/activate`. For a fresh Linux checkout run the following first.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lab.txt
```

From the repository root, run the following in Bash. The replay step requires OpenGL. On headless Linux with Mesa use EGL as shown. Omit the EGL setting when using a desktop.

```bash
python lab.py setup
python lab.py demo
episode=$(ls -t runs/demo-*.npz | head -1)
MUJOCO_GL=egl python lab.py replay "$episode"
python lab.py train "$episode"
python lab.py eval "$episode"
python -m unittest -v
```

Setup extracts missing meshes and model definitions from the bundled archives, then builds and validates the MJCF. Use `--root DIRECTORY` before the command to isolate different experiments. Training replaces the current policy in that directory. Evaluation writes a new trajectory, JSON metrics and HTML report each time. Run replay before evaluation to embed the reference video. Replay replaces the episode's derived NPY and MP4 files.

## Record a human demonstration

For the legacy OpenCV recorder, run `python lab.py record` in a graphical terminal. Focus the top camera window. Enter starts from home, Enter again saves, Backspace or C discards, and Esc exits without saving the active take. The recorder advances 30 samples per simulated second. Software rendering can make wall-clock capture slower. For the separate free-camera viewer with the full HUD run `python gen_scene.py runs`.

| Control | Keys |
| --- | --- |
| Left arm, joint pairs 1–6 | Q/A · W/S · E/D · R/F · T/B · Z/X |
| Right arm, joint pairs 1–6 | U/J · I/K · O/L · P/; · [/' · N/M |
| Select base, move, rotate, return to origin | 0 · 8/2/4/6 · 7/9 · 5 |
| Toggle drawer, close drawer, toggle grasp assist | Y · H · G |

Train on one or more explicit `runs/human-*.npz` paths. Reserve separate episodes for evaluation. Use the same task and similar timing. The policy starts from home and uses the reference duration. It runs without grasp assistance. Record unassisted examples for comparable results.

## What the numbers mean

- Each NPZ stores simulation time, full qpos, 19 measured joint positions and commands in actuator order, names, assist flags, source, sampling rate and scene XML fingerprint. Back up `runs/` separately. It is ignored by Git.
- Replay reconstructs each pose and renders RGB uint8 arrays shaped [frames, 3, 240, 320, 3] in top, left wrist, right wrist order. Budget about 20 MiB per simulated second.
- The baseline fits ridge regression on current joint positions and 48 radial basis functions of normalized time. OpenVINO saves FP16-compressed weights and requests FP32 inference. The controller reads its own simulated state each step. Camera pixels are for review and future vision training.
- Arm RMSE aggregates twelve revolute joints. Drawer RMSE measures displacement in millimeters. Median call time excludes the first inference and includes Python dispatch. The sample uses its training episode as reference, so it measures reproduction only.
- Next experiment: disable direct drawer control and grasp assist, record human attempts, and evaluate on unseen object placements. Report drawer opening, stable lift, successful release and task completion separately. LeRobot export, visual ACT training, INT8 calibration and physical hardware validation remain open.

## Original design notes

## The Vision and Core Idea

When approaching this challenge, I wanted to avoid the common pitfall of simply dropping a robot arm into an empty, frictionless void. Real-world robotics requires dealing with articulated environments, diverse object geometries, and strict spatial constraints.

My core idea was to build a meaningful, physically accurate task environment: a dual-arm workstation facing a dining table equipped with a sliding drawer. The drawer contains everyday objects (a dinner plate and a fork), while an inverted coffee mug sits on the table surface. This setup is not just for visual appeal; it is specifically designed to test complex manipulation skills. The arms must navigate around the table, interact with the articulated drawer joint, and handle objects with varying centers of mass and grasp profiles.

Technical Implementation Details
Dynamic Scene Generation
Instead of manually writing and maintaining a massive, error-prone MuJoCo XML file, I engineered a Python script using xml.etree.ElementTree. This script programmatically constructs the entire simulation environment. If I need to lower the table by 5 centimeters or widen the drawer, I change a single variable in the Python script, and the XML regenerates instantly with all spatial relationships and clearances automatically recalculated.

Physics Tuning for Articulated Objects
Making the drawer slide realistically required careful tuning of the MuJoCo physics engine. I implemented a slide joint with specific damping, armature, and friction loss parameters. The actuator controlling the drawer was given a strict control range and force limit to simulate the mechanical resistance of a real wooden drawer.

Challenges
Spatial Clipping and Collisions: Initially, when the drawer slid out, it clipped directly through the underside of the dining table. I implemented strict mathematical clearance mapping in the generation script, ensuring a guaranteed physical clearance gap regardless of table height adjustments.

Inverted and Floating Objects: The coffee mug would frequently spawn upside down or halfway through the table surface due to differing 3D modeling conventions. By calculating the minimum Z-bound of the raw mesh and offsetting the spawn position by that exact value, I guaranteed a perfect ground-plane alignment every time.

Slow Iteration Cycles: Hardcoding the XML meant that testing a new table dimension took several minutes of manual coordinate recalculation. Pivoting entirely to the programmatic Python generation approach reduced iteration time from minutes to milliseconds.


Acknowledgments
TheRobotStudio for the open-source SO-ARM100 / SO-101 robot assets and kinematic definitions.
Hugging Face for the LeRobot framework, which provides the standard for robotic data collection and formatting.
Intel for providing the Physical AI Studio challenge and the OpenVINO toolkit, which inspired the optimization goals of this project.
