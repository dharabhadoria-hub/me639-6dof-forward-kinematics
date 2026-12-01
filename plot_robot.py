from __future__ import annotations
import math
from typing import Optional, Sequence
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D # Import for clarity

def _safe_limits(vmin, vmax, pad_frac=0.05):
    """Safely calculates axis limits with padding."""
    if vmin == vmax:
        delta = 1.0 if vmin == 0 else abs(vmin) * 0.5
        return vmin - delta, vmax + delta
    span = vmax - vmin
    pad = span * pad_frac
    return vmin - pad, vmax + pad

def _set_equal_3d(ax, xlim, ylim, zlim):
    """Sets equal aspect ratio for 3D plot."""
    xmid = (xlim[0] + xlim[1]) / 2.0
    ymid = (ylim[0] + ylim[1]) / 2.0
    zmid = (zlim[0] + zlim[1]) / 2.0
    xr = (xlim[1] - xlim[0]) / 2.0
    yr = (ylim[1] - ylim[0]) / 2.0
    zr = (zlim[1] - zlim[0]) / 2.0
    r = max(xr, yr, zr)
    ax.set_xlim(xmid - r, xmid + r)
    ax.set_ylim(ymid - r, ymid + r)
    ax.set_zlim(zmid - r, zmid + r)
    try:
        ax.set_box_aspect([1, 1, 1])
    except Exception:
        pass

def _view_from_vector(vx, vy, vz):
    """Converts a view vector to Matplotlib's (elev, azim) angles."""
    azim = math.degrees(math.atan2(vy, vx))
    r_xy = math.hypot(vx, vy)
    elev = math.degrees(math.atan2(vz, r_xy))
    return elev, azim

def plot_robot(x, y, z, Ts: Optional[float] = None, viewPoint: Optional[Sequence[float]] = None):
    """
    Plots a robot configuration and animates it if multiple time steps are provided.
    
    Parameters
    ----------
    x, y, z : numpy.ndarray
        2D arrays shaped (n_points, t_size) where n_points is the number of
        joints/points (A, B, C, D, E) and t_size is the number of time steps (frames).
    Ts : float, optional
        Time step between frames for animation. Set to None for a static plot (t_size=1).
    viewPoint : Sequence[float], optional
        Viewpoint specified as [elev, azim] (length 2) or [vx, vy, vz] (length 3).
    """
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float); z = np.asarray(z, dtype=float)
    
    if x.ndim != 2 or y.ndim != 2 or z.ndim != 2:
        raise ValueError("x, y, z must be 2D arrays shaped (n, t_size)")
    if x.shape[0] != y.shape[0] or x.shape[0] != z.shape[0]:
        raise ValueError("x, y, z must have the same number of points (rows)")
        
    t_frames = int(min(x.shape[1], y.shape[1], z.shape[1]))
    if t_frames < 1:
        raise ValueError("t_size must be >= 1")

    # Calculate overall limits for a fixed axis scale
    xmin, xmax = float(np.min(x)), float(np.max(x))
    ymin, ymax = float(np.min(y)), float(np.max(y))
    zmin, zmax = float(np.min(z)), float(np.max(z))
    xlim = _safe_limits(xmin, xmax)
    ylim = _safe_limits(ymin, ymax)
    zlim = _safe_limits(zmin, zmax)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot the initial frame (j=0)
    (line,) = ax.plot(x[:, 0], y[:, 0], z[:, 0], marker='o', markersize=8, color='b', linewidth=3, linestyle='-')
    
    # Label the points A, B, C, D, E
    labels = ['A', 'B', 'C', 'D', 'E']
    text_objects = []
    for i in range(x.shape[0]):
        # Store the created text object for later updates
        text_obj = ax.text(x[i, 0], y[i, 0], z[i, 0], labels[i], color='k', fontsize=12, zorder=10, 
                           bbox=dict(facecolor='yellow', alpha=0.5, boxstyle="round,pad=0.3"))
        text_objects.append(text_obj)
        
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
    ax.set_title("Robot Kinematic Chain Positions")
    ax.grid(True)

    # Set fixed limits and equal aspect ratio
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_zlim(zlim)
    _set_equal_3d(ax, xlim, ylim, zlim)

    # Set view angle
    if viewPoint is None:
        ax.view_init(elev=20, azim=-60)
    else:
        vp = list(viewPoint)
        if len(vp) == 2:
            elev, azim = vp[0], vp[1]
        elif len(vp) == 3:
            elev, azim = _view_from_vector(vp[0], vp[1], vp[2])
        else:
            raise ValueError("viewPoint must be length-2 [elev, azim] or length-3 [vx, vy, vz].")
        ax.view_init(elev=elev, azim=azim)

    # Animation loop setup
    is_animating = t_frames > 1 and Ts is not None
    
    if is_animating:
        plt.ion() # Turn interactive mode on for animation
        plt.show(block=False)
    
    for j in range(t_frames):
        # Update line data
        line.set_data(x[:, j], y[:, j])
        if hasattr(line, "set_3d_properties"):
            line.set_3d_properties(z[:, j])
        elif hasattr(line, "set_3dproperties"):
            line.set_3dproperties(z[:, j])
        elif hasattr(line, "set_data_3d"):
            line.set_data_3d(x[:, j], y[:, j], z[:, j])
        else:
            raise AttributeError("Your Matplotlib Line3D object lacks a 3D update method.")
            
        # FIX: Update text label positions for animation
        if is_animating:
            for i, text_obj in enumerate(text_objects):
                text_obj.set_position((x[i, j], y[i, j]))
                # Use set_3d_properties if available for robustness in 3D plotting
                if hasattr(text_obj, "set_3d_properties"):
                    text_obj.set_3d_properties(z[i, j], zdir='z')

            fig.canvas.draw_idle()
            plt.pause(max(Ts, 1e-3))

    # Final show call
    if not is_animating:
        # If it's a single static plot, ensure it blocks until closed
        plt.show(block=True) 
    else:
        # If animated, turn interactive mode off and show the final frame
        plt.ioff()
        plt.show() 
        
    return fig, ax
