# position.py
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from transforms import transforms  # Import your transform.py module

Array = np.ndarray

def position(theta1: float,
             theta2: float,
             theta3: float,
             theta4: float,
             theta5: float,
             theta6: float,
             L1: float = 0.5,
             L2: float = 0.5,
             L3: float = 0.35,
             L4: float = 0.1,
             unit: str = "deg"
             ) -> tuple[Array, Array, Array, Array, Array]:
    """
    Compute positions of points A, B, C, D, E in the base frame using transforms.py.

    - A: Base origin (Frame 0)
    - B: Origin of Frame 1
    - C: Origin of Frame 2
    - D: Origin of Frame 4
    - E: Origin of Frame 6 (End-effector)
    """
    # Get transforms from transforms.py
    H1in0, H2in1, H3in2, H4in3, H5in4, H6in5 = transforms(
        theta1, theta2, theta3, theta4, theta5, theta6,
        L1=L1, L2=L2, L3=L3, L4=L4, unit=unit
    )

    # Homogeneous coordinates of origins
    origin = np.array([0.0, 0.0, 0.0, 1.0])

    # Compute positions in base frame
    A = origin[:3]
    B = (H1in0 @ origin)[:3]
    C = (H1in0 @ H2in1 @ origin)[:3]
    D = (H1in0 @ H2in1 @ H3in2 @ H4in3 @ origin)[:3]
    E = (H1in0 @ H2in1 @ H3in2 @ H4in3 @ H5in4 @ H6in5 @ origin)[:3]

    return A, B, C, D, E

def plot_positions(A, B, C, D, E):
    """Plot the robot kinematic chain in 3D."""
    points = np.array([A, B, C, D, E])
    labels = ['A', 'B', 'C', 'D', 'E']

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')

    # Plot the robot links
    ax.plot(points[:,0], points[:,1], points[:,2], 'o-', linewidth=3, markersize=6, color='blue')

    # Label each joint
    for i, (x, y, z) in enumerate(points):
        ax.text(x, y, z, f' {labels[i]}', color='red', fontsize=12)

    # Axis labels and title
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('6-DOF Robot Kinematic Chain')

    # Set equal aspect ratio
    max_range = np.array([points[:,0].max()-points[:,0].min(),
                          points[:,1].max()-points[:,1].min(),
                          points[:,2].max()-points[:,2].min()]).max() / 2.0

    mid_x = (points[:,0].max()+points[:,0].min()) * 0.5
    mid_y = (points[:,1].max()+points[:,1].min()) * 0.5
    mid_z = (points[:,2].max()+points[:,2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.show()

if __name__ == "__main__":
    # Quick test
    Ain, Bin, Cin, Din, Ein = position(10, 20, 30, 40, 50, 60,
                                       L1=0.5, L2=0.5, L3=0.35, L4=0.1,
                                       unit='deg')
    print("Positions in Base Frame:")
    print("A:", np.round(Ain, 4))
    print("B:", np.round(Bin, 4))
    print("C:", np.round(Cin, 4))
    print("D:", np.round(Din, 4))
    print("E:", np.round(Ein, 4))

    # Plot the positions
    plot_positions(Ain, Bin, Cin, Din, Ein)

