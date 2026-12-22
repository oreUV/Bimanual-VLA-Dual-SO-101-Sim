# Dual SO-101 Studio 3.0

[Windows download and demo](https://github.com/oreUV/Bimanual-VLA-Dual-SO-101-Sim/releases/tag/v3.0.0) · [Results](docs/benchmarks) · [Controls](START-HERE.txt)

Extract the Windows x64 ZIP and run **START.bat**. The orange arm grips a mug by its handle while the teal arm pulls open a passive drawer. The orange arm lowers the mug beside the plate. Once the mug settles, the teal arm pushes the drawer shut and both arms return home. No manual demonstrations are required.

![Handle transfer and live wrist views](docs/studio.png)

| Key | Action |
| --- | --- |
| F6 | Start again with a new mug position |
| F7 | Toggle two wrist feeds at 4 Hz |
| F8 | Follow the transfer with a moving camera |
| F9 | Replay the last finished attempt |
| F10 | Switch between the default planner and learned controller and restart |
| / | Type “stow mug and leave drawer open” or “put the cup in the drawer and close it” and press Enter |
| Space / C | Pause or resume / return to manual mode |

The instruction parser accepts a limited local grammar. The calibrated overhead camera estimates the orange rim position with the handle facing a fixed direction. Planar inverse kinematics shifts the right mobile base. A timed path, fitted contact pads and cylindrical mug proxy handle the grasp. There is no magnetic attachment or powered drawer in this scene. Studio allows one reset to the centered planner on failure. The cutlery on the table is decorative.

## Autonomous experiment

The planner completed 100/100 simulated runs with randomized mug centers across an 80 × 68 mm area. Mean localization error was 1.02 mm. Seeds 0–79 trained an ACT-style conditional transformer. It predicts 12-frame corrections for two base axes over an averaged 19-axis trajectory, using the measured state, phase and detected mug position. The held-out tests below reused the first camera scan from each of seeds 80–99 and ran the physics again without retries.

| Controller | Completed | Median CPU call | Base error |
| --- | ---: | ---: | ---: |
| Portable NumPy | 20/20 | — | — |
| OpenVINO FP32 | 20/20 | 0.115 ms | 0.032 mm |
| OpenVINO FP16 weights | 20/20 | 0.112 ms | 0.032 mm |
| OpenVINO INT8 experimental | 3/20 | 0.138 ms | 3.727 mm |

FP16 uses compressed weights with FP32 inference requested. Timing covers one inference call on the cloud CPU. Error is mean absolute prediction error on held-out base commands. INT8 is excluded from Studio controls. This experiment covers one simulated task with a fixed drawer and mug orientation. Real hardware, GPU and NPU performance remain untested.

### Reproduce with Python 3.12

With the system dependencies below installed, use a fresh environment in the repository root.

```bash
python -m pip install -r requirements-auto.txt
python lab.py setup
python automate.py
```

The runner generates 100 trials in a new runs/auto directory, trains and exports to runs/act, then evaluates all four variants. Keep Studio closed during generation because both write runs/stow.xml. The bundled Studio models stay in models/. To use the downloaded data, extract auto/ into runs/ and run python learn.py followed by python learned.py --variant portable.

The data ZIP includes raw NPZ episodes with the initial survey image and a separate LeRobot dataset of state, action and detected XY at 30 Hz. To regenerate the latter, use a separate environment with lerobot[dataset]==0.7.1 and run python export_dataset.py with runs/lerobot absent. The exporter reopens the dataset and checks frame count and action shape.

## Studio controls

[View the separate five-second baseline experiment](docs/motion-review.html)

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
