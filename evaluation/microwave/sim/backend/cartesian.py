"""Open-RUA X5 path in grasp-site coordinates. Never play solver iterations."""
import numpy as np
from scipy.spatial.transform import Rotation

import robot
from backend.observations import eef, rua


def plan_open(ep, *, arm, target_pose):
    from backend.agent_policy import LIMIT

    i = eef.ARMS.index(arm)
    root = robot.fk(i, np.zeros(6))[0]
    root[:3, 3] = ep.bases[i]
    limits = np.column_stack([-LIMIT, LIMIT])
    current = np.asarray(ep.obs.state[arm + '_arm_joint_state'], float)
    start = root @ ep.ik.matrix(current)
    goal = rua.transform(target_pose[:3], target_pose[3:]) @ rua.T_NATIVE_FROM_GRASP
    delta = goal[:3, 3] - start[:3, 3]
    rotation = Rotation.from_matrix(goal[:3, :3] @ start[:3, :3].T).as_rotvec()
    angle = np.linalg.norm(rotation)
    count = max(1, int(np.ceil(max(np.linalg.norm(delta)/.010, angle/.08))))

    def solve(q, pose):
        target = rua.pose(pose)
        for _ in range(150):
            proposed, stats = ep.ik.bounded_target(q, limits, root, target)
            if stats['target_position_error_m'] < .0005 and stats['target_rotation_error_rad'] < .005:
                return q
            q = proposed
        return None

    path = [current]
    for fraction in np.arange(1, count+1)/count:
        pose = start.copy()
        pose[:3, 3] += fraction * delta
        pose[:3, :3] = Rotation.from_rotvec(fraction*rotation).as_matrix() @ start[:3, :3]
        end = solve(path[-1], pose)
        if end is None:
            # A large reorientation may cross an unreachable intermediate wrist pose.
            # A converged endpoint allows a joint-space transit, never a partial move.
            end = solve(current, goal) if angle > .35 else None
            if end is None:
                return dict(status='X5 bounded DLS unreachable')
            path = [current, end]
            break
        path.append(end)

    # Preserve converged knots and bound local joint increments even when a
    # segment near a singularity has greater travel than the path average.
    points = [current]
    for a, b in zip(path, path[1:]):
        steps = max(1, int(np.ceil(np.max(np.abs(b-a))/.05)))
        points.extend(np.linspace(a, b, steps+1)[1:])
    return dict(status='Success', position=np.asarray(points))
