# WNOJ-LIO based LiDAR-IMU Fusion for High-Dynamic Motion Estimation

This repository contains open-source code for the paper *"WNOJ-LIO based LiDAR-IMU Fusion for High-Dynamic Motion Estimation"*.

## Contents

Upon release, this repository will include:

- **Python-based simulation code** — a `numpy`/`matplotlib` implementation of both **WNOJ-EKF-LIO** (the proposed method) and a **FAST-LIO-style** baseline, reproducing all simulation experiments in the paper (IMU denoising, scan de-distortion, and odometry under normal and large inertial noise).
- **C++ implementation of WNOJ-EKF-LIO** — the real-time ROS/C++ system used for the real racing-car experiments.

## Status

**The code will be released after the paper is published.** The real racing-car dataset (Fly-Eagle/A2RL) release is pending data-usage approval (TBD).

## Contact

For any inquiries, please contact: [lyu.johny@gmail.com](mailto:lyu.johny@gmail.com)
