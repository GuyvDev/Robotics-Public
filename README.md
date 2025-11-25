# Mobile Robotics Projects | Path Planning, Control Systems & Localization

A comprehensive collection of autonomous navigation algorithms including RRT, PRM, Kalman Filter, and PID control implementations in Python.

## 🚀 Projects Overview

### Kinodynamic RRT Path Planner
Advanced motion planning for autonomous robots navigating complex environments with kinematic constraints.

- Implemented Kinodynamic RRT algorithm achieving **60% success rate** in maze navigation
- Integrated collision detection with real-time obstacle avoidance
- Optimized path generation for efficient computational performance
- Applied Pure Pursuit controller for smooth trajectory following

**Tech Stack**: Python, RRT, Collision Detection, NumPy, Matplotlib

![Kinodynamic RRT Result](HW2/kino_rrt_overall_best_path.png)

---

### Probabilistic Roadmap (PRM) Planner
Sampling-based motion planning using graph algorithms for holonomic robot navigation.

- Designed PRM algorithm with efficient graph construction and A* search
- Processed environments with 100+ obstacles successfully
- Optimized roadmap generation to reduce overall path length
- Validated collision-free paths in complex simulation environments

**Tech Stack**: Python, PRM, A* Algorithm, Graph Search, Data Structures

---

### Extended Kalman Filter (EKF) Localization
Real-time state estimation for mobile robots with noisy sensor measurements.

- Developed EKF for nonlinear system state estimation and sensor fusion
- Fused odometry, GPS, and IMU data for high-accuracy localization
- Significantly reduced estimation error compared to odometry-only approach
- Implemented Jacobian calculations for linearization of nonlinear models

**Tech Stack**: Python, EKF, Sensor Fusion, Linear Algebra, NumPy

![EKF Results](HW3/kalman_filter.png)

---

### Particle Filter Localization
Monte Carlo localization system for global position estimation in known environments.

- Implemented 500+ particle system for robust state estimation
- Designed resampling algorithm to improve convergence speed
- Handled kidnapped robot problem with particle dispersal recovery
- Achieved real-time performance with optimized particle updates

**Tech Stack**: Python, Particle Filter, Monte Carlo Methods, Probabilistic Robotics

![Particle Filter Results](HW3/particle_filter.png)

---

### PID Wall Following Controller
Autonomous wall-following behavior using PID control and distance sensors.

- Tuned PID parameters achieving stable wall tracking
- Implemented real-time feedback control loop for responsive navigation
- Reduced oscillation through derivative term optimization
- Handled dynamic obstacles and corner navigation scenarios

**Tech Stack**: Python, PID Control, Feedback Systems, Control Theory

---

### Pure Pursuit Path Tracking
Geometric controller for accurate trajectory following in car-like robots.

- Implemented lookahead distance optimization to minimize cross-track error
- Achieved smooth trajectory following for complex curved paths
- Handled kinematic constraints of Ackermann steering geometry
- Integrated with motion planning algorithms for end-to-end autonomous navigation

**Tech Stack**: Python, Pure Pursuit, Ackermann Steering, Kinematics

---

## 📊 Performance Metrics

| Algorithm | Key Metric | Result |
|-----------|-----------|--------|
| Kinodynamic RRT | Success Rate | 60% |
| PRM | Path Length | Optimized |
| EKF | Localization Accuracy | High Precision |
| Particle Filter | Convergence | Fast Convergence |
| PID Control | Tracking | Stable |
| Pure Pursuit | Cross-track Error | Minimized |

## 🗂️ Repository Structure

```
├── HW1/                            # Control Systems & Path Following
│   ├── PID_wall_following.py       # PID controller
│   └── PurePursuit.py              # Pure Pursuit algorithm
│
├── HW2/                            # Motion Planning
│   ├── py_PRM.py                   # Probabilistic Roadmap
│   ├── py_KinoRRT.py               # Kinodynamic RRT
│   ├── car_simulator.py            # Robot simulator
│   ├── PurePursuit.py              # Pure Pursuit implementation
│   ├── utils.py                    # Utility functions
│   └── py_Utils.py                 # Python utilities
│
└── HW3/                            # Localization & State Estimation
    ├── extended_kalman_filter.py   # EKF implementation
    ├── particle_filter.py          # Particle filter
    └── utils.py                    # Utility functions
```

## 🛠️ Technologies & Algorithms

**Motion Planning**: RRT (Rapidly-Exploring Random Trees), Kinodynamic RRT, Probabilistic Roadmap (PRM), A* Search, Collision Detection, Obstacle Avoidance, Path Optimization, Trajectory Planning

**Control Systems**: PID Control (Proportional-Integral-Derivative), Pure Pursuit, Geometric Path Tracking, Feedback Control, Parameter Tuning, Real-time Control

**Localization & Estimation**: Extended Kalman Filter (EKF), Particle Filter, Monte Carlo Localization, Sensor Fusion, Bayesian Filtering, State Estimation, Nonlinear Filtering

**Kinematics**: Differential Drive, Ackermann Steering, Forward Kinematics, Inverse Kinematics, Motion Models

**Programming**: Python, NumPy, Matplotlib, Object-Oriented Programming, Algorithm Development, Data Structures, Git

## 🔑 Core Contributions

- Implemented 6+ robotics algorithms from scratch
- Developed reusable simulation framework for mobile robot testing
- Optimized algorithms for real-time performance and improved accuracy
- Created comprehensive documentation with validation metrics
- Integrated motion planning, control, and localization for complete autonomous navigation stack

## 💼 Technical Skills

**Robotics & Autonomous Systems**: Motion Planning, Path Planning, SLAM, Autonomous Navigation, Mobile Robotics, Control Systems, Localization, Sensor Fusion, Autonomous Vehicles, Drone Technology

**Algorithms**: RRT, Kinodynamic RRT, PRM, A* Search, Kalman Filtering, Particle Filtering, PID Control, Pure Pursuit, Monte Carlo Methods, Graph Algorithms, Optimization

**Programming & Tools**: Python, NumPy, Matplotlib, Git, GitHub, Algorithm Development, Data Structures, Object-Oriented Programming, Simulation, Real-time Systems

**Robotics Theory**: Kinematics, Dynamics, Probability Theory, Linear Algebra, Control Theory, State Estimation, Bayesian Filtering, Feedback Systems

