"""RoboDojo ARX X5, world origin at tabletop height, metres and radians.

Source for x5/X5A.urdf and its meshes:
https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/Assets/Robots/x5
Bases and reset configuration follow RoboDojo 1c17559, env_cfg/robot/dual_x5.yml
and env/robot_manager/robot_config/x5.py. The default table top is at 0.765 m.
"""

from math import acos, atan2, cos, hypot, pi, sin, sqrt
from pathlib import Path
import os
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


X5 = Path(os.environ["X5_ROBOT_DIR"])
URDF = X5 / "X5A.urdf"
MESHES = [str(X5 / "meshes" / (name + ".STL"))
          for name in ["base_link", *(f"link{i}" for i in range(1, 9))]]
HOME = np.zeros((2, 6))
BASE = np.array([[-0.3, -0.45, 0.0], [0.3, -0.45, 0.0]])
# Midpoint of the foremost faces of link7.STL and link8.STL in link6.
TIP = np.array([0.157570, -0.000002, -0.00014011])


def _chain():
    root = ET.parse(URDF)
    chain = np.tile(np.eye(4), (8, 1, 1))
    axes = np.zeros((6, 3))
    for i, transform in enumerate(chain):
        joint = root.find(f"joint[@name='joint{i+1}']")
        origin = joint.find("origin")
        transform[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        rpy = np.fromstring(origin.get("rpy"), sep=" ")
        transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        if i < 6:
            axes[i] = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
    return chain, axes


_ORIGINS, _AXES = _chain()
_BASE_T = np.tile(np.eye(4), (2, 1, 1))
_BASE_T[:, :3, 3] = BASE
_BASE_T[:, :2, :2] = [[0, -1], [1, 0]]


def fk(side, q6):
    """World-from-link matrices for base and links 1–8. Both slides are at zero."""
    out = np.empty((9, 4, 4))
    out[0] = _BASE_T[side]
    transforms = _ORIGINS.copy()
    rot = Rotation.from_rotvec(_AXES * np.asarray(q6)[:, None]).as_matrix()
    transforms[:6, :3, :3] = _ORIGINS[:6, :3, :3] @ rot
    for i in range(6):
        out[i + 1] = out[i] @ transforms[i]
    out[7:] = out[6] @ transforms[6:]
    return out


def ik(side, xyz, yaw, prev=None):
    """Top-down, elbow-up IK. The world closing axis is (cos(yaw),sin(yaw),0).

    xyz is the fingertip midpoint. An unreachable target raises ValueError,
    so a clipped pose cannot silently enter a training trajectory.
    """
    c, s = cos(yaw), sin(yaw)
    goal = np.array([[0., c, s], [0., s, -c], [-1., 0., 0.]])
    wrist = np.asarray(xyz) - goal @ TIP
    x, y, z = wrist - BASE[side]
    # With joint5 straight, the two wrist z-offsets cancel. Joint4 to link6
    # contributes 96.7 mm down and 0.5 mm laterally.
    r = sqrt(x*x + y*y - 0.0005**2)
    heading = atan2(y, x) + atan2(0.0005, r)
    radial, height = r - 0.020, z + 0.0967 - 0.1005
    upper, fore = 0.264, hypot(0.245, 0.056)
    bend_cos = (radial**2 + height**2 - upper**2 - fore**2) / (2 * upper * fore)
    if abs(bend_cos) > 1.0:
        raise ValueError(f"X5 side {side} cannot reach downward at {xyz}")
    bend = acos(bend_cos)
    shoulder = pi - atan2(height, radial) - atan2(fore * sin(bend), upper + fore * bend_cos)
    elbow = pi - atan2(0.056, 0.245) - bend
    q = np.array([heading - pi/2, shoulder, elbow, shoulder - elbow - pi/2,
                  0., heading + pi/2 - yaw])
    reference = HOME[side] if prev is None else np.asarray(prev)
    q += 2*pi * np.rint((reference - q) / (2*pi))

    # The URDF uses 3.1416 for two fixed rotations. One Newton step removes
    # their small bias while keeping the selected analytic branch.
    t = fk(side, q)[1:7]
    axes = (t[:, :3, :3] @ _AXES[..., None])[..., 0]
    jac = np.hstack((np.cross(axes, t[-1, :3, 3] - t[:, :3, 3]), axes)).T
    err = np.r_[wrist - t[-1, :3, 3], Rotation.from_matrix(goal @ t[-1, :3, :3].T).as_rotvec()]
    q += np.linalg.solve(jac, err)
    if abs(q[5]) > 3.14:
        raise ValueError("X5 joint6 limit: use the opposite grasp orientation (yaw + pi)")
    return q
