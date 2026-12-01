"""
solution.py — ME639 HW2 driver script (Python port of the MATLAB driver).

Computes the forward kinematics of the 6-DOF manipulator over t = 0:0.1:10 s
for sinusoidal joint trajectories and animates the chain A-B-C-D-E.

Run:
    python solution.py            # interactive animation
    python solution.py --save     # headless: saves figures/robot_animation_last_frame.png
"""
from __future__ import annotations

import argparse
from math import pi

import numpy as np

from position import position


def compute_trajectory(Ts: float = 0.1, t_end: float = 10.0):
    """Return t and (5, N) arrays x, y, z of points A..E over time."""
    t = np.arange(0.0, t_end + 1e-9, Ts)
    n_pts = 5  # A, B, C, D, E
    x = np.zeros((n_pts, t.size))
    y = np.zeros((n_pts, t.size))
    z = np.zeros((n_pts, t.size))

    for i, ti in enumerate(t):
        # Joint trajectories (radians)
        theta1 = 0.5 * pi * np.sin(ti * 0.5)
        theta2 = 0.5 * pi * (1 - np.cos(ti))
        theta3 = 0.5 * pi * (1 - np.cos(ti))
        theta4 = 0.5 * pi * np.sin(ti)
        theta5 = 0.5 * pi * np.sin(ti * 0.7)
        theta6 = 0.0

        A, B, C, D, E = position(theta1, theta2, theta3, theta4, theta5, theta6,
                                 unit="rad")
        pts = np.column_stack([A, B, C, D, E])  # (3, 5)
        x[:, i], y[:, i], z[:, i] = pts[0], pts[1], pts[2]

    return t, x, y, z


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save", action="store_true",
                        help="run headless and save the final frame instead of animating")
    args = parser.parse_args()

    Ts = 0.1
    t, x, y, z = compute_trajectory(Ts=Ts)
    print(f"Computed {t.size} kinematic configurations.")

    if args.save:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(x[:, -1], y[:, -1], z[:, -1], "o-", lw=3)
        for j, lbl in enumerate("ABCDE"):
            ax.text(x[j, -1], y[j, -1], z[j, -1], lbl)
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
        ax.set_title(f"Robot configuration at t = {t[-1]:.1f} s")
        fig.savefig("figures/robot_animation_last_frame.png", dpi=150)
        print("Saved figures/robot_animation_last_frame.png")
    else:
        from plot_robot import plot_robot
        plot_robot(x, y, z, Ts=Ts, viewPoint=[30, 45])
        print("Animation finished.")


if __name__ == "__main__":
    main()
