# Bimanual-VLA-Dual-SO-101-Sim
A custom MuJoCo simulation environment for dual LeRobot SO-101 arms, interactive dining props, and planar mobile base teleoperation.
# Dual SO-101 Arm Simulation & Manipulation Setup

This repository documents the design, implementation, and iterative development of a dual-arm robotic simulation environment using MuJoCo. Built specifically for the Intel Physical AI Studio challenge, this project establishes a realistic, interactive household manipulation scene (Phase 1) that serves as the foundation for LeRobot data collection and OpenVINO-optimized inference in subsequent phases.

## The Vision and Core Idea

When approaching this challenge, I wanted to avoid the common pitfall of simply dropping a robot arm into an empty, frictionless void. Real-world robotics requires dealing with articulated environments, diverse object geometries, and strict spatial constraints. 

My core idea was to build a meaningful, physically accurate task environment: a dual-arm workstation facing a dining table equipped with a sliding drawer. The drawer contains everyday objects (a dinner plate and a fork), while an inverted coffee mug sits on the table surface. This setup is not just for visual appeal; it is specifically designed to test complex manipulation skills. The arms must navigate around the table, interact with the articulated drawer joint, and handle objects with varying centers of mass and grasp profiles.

## System Architecture and File Structure

The project is structured to separate raw 3D assets from the simulation logic, ensuring the repository remains clean and the scene generation is fully reproducible.

```text
├── Assets/
│   ├── Sim/assets/          # Official SO-101 STL meshes (robot kinematics)
│   └── 3D-Model/            # Household OBJ models (mug, plate, fork)
├── generate_scene.py        # Core Python script for dynamic XML generation and viewer launch
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

Install the required Python dependencies:
pip install -r requirements.txt

Prepare your 3D Assets:
Place your downloaded assets into the correct directories to keep the repository lightweight:
Place the official SO-101 STL files into Assets/Sim/assets/.
Place your household .obj models (mug, plate, fork) into Assets/3D-Model/.

Generate the scene and launch the viewer:
python gen_scene.py
This command will dynamically generate the MuJoCo XML environment and immediately open the interactive viewer.

Technical Implementation Details
Dynamic Scene Generation
Instead of manually writing and maintaining a massive, error-prone MuJoCo XML file, I engineered a Python script using xml.etree.ElementTree. This script programmatically constructs the entire simulation environment. If I need to lower the table by 5 centimeters or widen the drawer, I change a single variable in the Python script, and the XML regenerates instantly with all spatial relationships and clearances automatically recalculated.

Physics Tuning for Articulated Objects
Making the drawer slide realistically required careful tuning of the MuJoCo physics engine. I implemented a slide joint with specific damping, armature, and friction loss parameters. The actuator controlling the drawer was given a strict control range and force limit to simulate the mechanical resistance of a real wooden drawer.

Challenges
Spatial Clipping and Collisions: Initially, when the drawer slid out, it clipped directly through the underside of the dining table. I implemented strict mathematical clearance mapping in the generation script, ensuring a guaranteed physical clearance gap regardless of table height adjustments.

Inverted and Floating Objects: The coffee mug would frequently spawn upside down or halfway through the table surface due to differing 3D modeling conventions. By calculating the minimum Z-bound of the raw mesh and offsetting the spawn position by that exact value, I guaranteed a perfect ground-plane alignment every time.

Slow Iteration Cycles: Hardcoding the XML meant that testing a new table dimension took several minutes of manual coordinate recalculation. Pivoting entirely to the programmatic Python generation approach reduced iteration time from minutes to milliseconds.


The Roadmap
Phase 1 established a stable, interactive physical environment. The upcoming phases will transition this project from a manual simulation to a fully autonomous, optimized AI pipeline.
Phase 2: Dynamic Grasping and Physics. I will transition the static drawer objects into dynamic bodies by adding free joints. This will allow the SO-101 grippers to physically interact with, grasp, and manipulate the objects using MuJoCo's contact physics.
Phase 3: LeRobot Data Collection. I will integrate the Hugging Face LeRobot framework to record teleoperation demonstration data, generating a high-quality dataset of the system navigating to the table, opening the drawer, and retrieving the mug.
Phase 4: OpenVINO Optimization on Intel Core Ultra. The ultimate goal of this project. I will train a lightweight Vision-Language-Action (VLA) model on the collected data and deploy the inference pipeline using Intel OpenVINO, specifically targeting the heterogeneous compute architecture of the Intel Core Ultra processor to maximize throughput and minimize latency.
Acknowledgments
TheRobotStudio for the open-source SO-ARM100 / SO-101 robot assets and kinematic definitions.
Hugging Face for the LeRobot framework, which provides the standard for robotic data collection and formatting.
Intel for providing the Physical AI Studio challenge and the OpenVINO toolkit, which inspired the optimization goals of this project.
