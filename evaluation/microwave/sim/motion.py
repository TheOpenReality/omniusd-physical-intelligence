"""Geometric X5 inverse kinematics for the microwave station.

Angles supplied by a controller are in degrees. Positions are metres at the
midpoint of the two finger tips, in the tabletop frame. No USD state is moved.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R
import robot

BASES = np.array([[-.365, -.300, 0.], [.155, -.654, 0.]])
HZ = 120


def target(side, pose, prev=None):
    x, y, z, yaw, pitch, roll, half_open = pose
    rotation = R.from_euler("ZYX", [yaw, pitch, roll], degrees=True).as_matrix()
    wrist = np.array([x, y, z]) - rotation @ robot.TIP + robot.BASE[side] - BASES[side]
    if prev is None:
        u, v, _ = wrist - robot.BASE[side]
        a = np.arctan2(v, u)
        q = np.array([a - np.pi/2, 2., 1.4, .6 - np.deg2rad(pitch),
                      a - np.deg2rad(yaw), np.deg2rad(roll)])
    else:
        q = prev[:6].copy()
    for _ in range(40):
        links = robot.fk(side, q)[1:7]
        err = np.r_[wrist - links[-1, :3, 3],
                    R.from_matrix(rotation @ links[-1, :3, :3].T).as_rotvec()]
        if np.max(abs(err)) < 1e-7:
            if np.any(abs(q) > [10, 10, 10, 10, 10, 3.14]) or not 0 <= half_open <= .044:
                raise ValueError(f"Joint limit {q} for pose {pose}")
            return np.r_[q, half_open, half_open]
        axes = (links[:, :3, :3] @ robot._AXES[..., None])[..., 0]
        jac = np.hstack((np.cross(axes, links[-1, :3, 3] - links[:, :3, 3]), axes)).T
        dq = np.linalg.lstsq(jac, err, rcond=1e-7)[0]
        q += dq / max(1., np.max(abs(dq)) / .28)
    raise ValueError(f"Unreachable X5 target {side}, {pose}, residual {err}")
