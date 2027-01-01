"""Convert only RGB, calibration and measured X5 readings to policy messages."""
import json
import os
from pathlib import Path

import numpy as np

import robot
import XPolicyLab.policy

# Make the external policy visible in its expected namespace without editing XPolicyLab.
os.environ['HF_HUB_OFFLINE'] = '1'
XPolicyLab.policy.__path__.append(str(Path(os.environ['JUSTRUA_ROOT']) / 'policy'))
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import pose as eef
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.types import Observation
from uni_robot_agent.integrations.robodojo.environment import kinematics as rua
from uni_robot_agent.services.environment.snapshots import CameraFrame, CapturedObservation

NAMES = {'high': 'cam_head', 'left_wrist': 'cam_left_wrist', 'right_wrist': 'cam_right_wrist'}


def snapshot(raw, remaining, task, hz, slide):
    cameras, geometry, sizes = {}, {}, {}
    for short, key in NAMES.items():
        rgb = raw['images'][key]
        def calibration(field):
            items = raw[field]
            return items[key] if key in items else items[short]
        p = calibration('intrinsics')
        k = np.array([[p['fx'], 0, p['cx']], [0, p['fy'], p['cy']], [0, 0, 1.]]) if isinstance(p, dict) else np.asarray(p)
        t = np.asarray(calibration('world_from_usd_camera')) @ np.diag([1., -1., -1., 1.])
        cameras[key] = CameraFrame(rgb, intrinsic_K=k, T_world_from_optical=t)
        sizes[key] = list(rgb.shape[1::-1])
        geometry[key] = dict(K=k.round(4).tolist(), T_world_from_optical=t.round(6).tolist())
    step = int(raw['step'])
    q, bases = np.asarray(raw['arms'], float), np.asarray(raw['bases'], float)
    capture = CapturedObservation('microwave', step, step / hz, {'arms': q.tolist()}, cameras).freeze()
    state, sensor = {}, {}
    for i, arm in enumerate(eef.ARMS):
        flange = robot.fk(i, q[i, :6])[6]
        flange[:3, 3] += bases[i] - robot.BASE[i]
        pose = rua.pose(flange)
        state[arm + '_ee_pose'] = np.r_[pose['position'], pose['quaternion_wxyz']]
        state[arm + '_arm_joint_state'] = q[i, :6].copy()
        state[arm + '_ee_joint_state'] = np.array([np.clip(q[i, 6:].mean() / slide, 0, 1)])
        sensor[arm] = dict(base_xyz_m=bases[i].tolist(), slides_mm=(q[i, 6:]*1000).round(3).tolist())
    state['justrua_sensors'] = dict(physics_step=step * 4, calibrated_sizes=sizes,
                                    text=json.dumps(dict(robot=sensor, cameras=geometry)))
    return Observation({key: val.rgb for key, val in capture.cameras.items()}, state, task, step, remaining)
