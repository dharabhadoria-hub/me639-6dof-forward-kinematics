# 6-DOF Manipulator — Forward Kinematics & Animation (ME639, HW2)

Python implementation of the forward kinematics of a 6-DOF serial manipulator
(link lengths L1=0.5, L2=0.5, L3=0.35, L4=0.1 m) and a 3D animation of the
kinematic chain A–B–C–D–E. Written for ME639 Introduction to Robotics, IIT Gandhinagar.

| File | Purpose |
|---|---|
| `transforms.py` | `transforms(θ1…θ6, L1…L4, unit)` → six 4×4 homogeneous transforms H1in0 … H6in5 |
| `position.py` | `position(...)` → base-frame positions of points A, B, C, D, E (+ static 3D plot) |
| `plot_robot.py` | `plot_robot(x, y, z, Ts, viewPoint)` → static plot or animation of the chain |
| `solution.py` | Driver: sinusoidal joint trajectories over t = 0:0.1:10 s, then animates |
| `figures/` | Saved plots from the submission |

## Run
```bash
pip install -r requirements.txt
python transforms.py      # prints the 6 transforms for a test pose
python position.py        # prints A..E and shows the static chain
python solution.py        # animation
python solution.py --save # headless: saves the final frame to figures/
```

## Notes
- Angles: `transforms()` defaults to radians, `position()` defaults to degrees — pass `unit=` explicitly.
- All rotation blocks were checked to be orthonormal with det = +1.
