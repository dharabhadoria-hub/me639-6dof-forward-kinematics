

from __future__ import annotations
import numpy as np
from typing import Tuple

Array = np.ndarray


def _to_radians(vals, unit: str):
    """Convert list of angles to radians if unit='deg'."""
    unit = (unit or "rad").strip().lower()
    vals = np.asarray(vals, dtype=float)
    if unit.startswith("deg"):
        return np.deg2rad(vals), unit
    return vals, unit


def transforms(theta1: float, theta2: float, theta3: float,
               theta4: float, theta5: float, theta6: float,
               L1: float = 0.5, L2: float = 0.5, L3: float = 0.35, L4: float = 0.1,
               unit: str = "rad"
               ) -> Tuple[Array, Array, Array, Array, Array, Array]:
    """Return six 4x4 homogeneous transforms T1in0 ... T6in5 as NumPy arrays."""
    thetas, unit = _to_radians([theta1, theta2, theta3, theta4, theta5, theta6], unit)
    th1, th2, th3, th4, th5, th6 = thetas

    c1, s1 = np.cos(th1), np.sin(th1)
    c2, s2 = np.cos(th2), np.sin(th2)
    c3, s3 = np.cos(th3), np.sin(th3)
    c4, s4 = np.cos(th4), np.sin(th4)
    c5, s5 = np.cos(th5), np.sin(th5)
    c6, s6 = np.cos(th6), np.sin(th6)

    # Transform of frame {1} in frame {0}
    H1in0 = np.array([
        [-s1,  0.0,  c1, 0.0],
        [ c1,  0.0,  s1, 0.0],
        [ 0.0, 1.0, 0.0,  L1],
        [ 0.0, 0.0, 0.0, 1.0]
    ], dtype=float)

    # Transform of frame {2} in frame {1}
    H2in1 = np.array([
        [ c2, -s2, 0.0, L2 * c2],
        [ s2,  c2, 0.0, L2 * s2],
        [ 0.0, 0.0, 1.0,      0.0],
        [ 0.0, 0.0, 0.0,      1.0]
    ], dtype=float)

    # Transform of frame {3} in frame {2}
    H3in2 = np.array([
        [-s3, 0.0,  c3, 0.0],
        [ c3, 0.0,  s3, 0.0],
        [ 0.0, 1.0, 0.0, 0.0],
        [ 0.0, 0.0, 0.0, 1.0]
    ], dtype=float)

    # Transform of frame {4} in frame {3}
    H4in3 = np.array([
        [ c4, 0.0, -s4, 0.0],
        [ s4, 0.0,  c4, 0.0],
        [ 0.0, -1.0, 0.0, L3],
        [ 0.0, 0.0, 0.0, 1.0]
    ], dtype=float)

    # Transform of frame {5} in frame {4}
    H5in4 = np.array([
        [ c5, 0.0,  s5, 0.0],
        [ s5, 0.0, -c5, 0.0],
        [ 0.0, 1.0, 0.0, 0.0],
        [ 0.0, 0.0, 0.0, 1.0]
    ], dtype=float)

    # Transform of frame {6} in frame {5}
    H6in5 = np.array([
        [ s6,  c6, 0.0, 0.0],
        [-c6,  s6, 0.0, 0.0],
        [ 0.0, 0.0, 1.0,  L4],
        [ 0.0, 0.0, 0.0, 1.0]
    ], dtype=float)

    return H1in0, H2in1, H3in2, H4in3, H5in4, H6in5


def transforms_with_unit(*args, **kwargs):
    """Same as transforms(), but also returns the unit string (angleIN)."""
    unit = kwargs.get('unit', 'rad')
    Hs = transforms(*args, **kwargs)
    return (*Hs, unit)


if __name__ == "__main__":
    # Quick test
    Hs = transforms(10, 20, 30, 40, 50, 60,
                    L1=0.5, L2=0.5, L3=0.35, L4=0.1, unit="deg")
    for i, H in enumerate(Hs, start=1):
        print(f"H{i} shape: {H.shape}\n{H}\n")
