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
