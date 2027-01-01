"""Optional motion timing on both local adapters. No scene access."""
import numpy as np

USAGE = (' Three optional integer timing keys go INSIDE targets alongside arm keys. '
         'move_steps sets a minimum number of 30Hz arm controls with ease-in and ease-out, '
         'jaw_steps gradually ramps the gripper setpoint after arrival, and hold_steps holds the '
         'final command before returning. Allowed values 0 to 120. Defaults use normal speed. '
         'The command phases are sequential and all count towards the step and prefix limits. '
         'To wait without moving, specify hold_steps with one unchanged gripper command.')


def ease(t):
    return t*t*t*(10.+t*(-15.+6.*t))


class TimedMotion:
    def _build_tools(self, spec):
        tools = super()._build_tools(spec)
        move = tools[0]['function']
        move['description'] += USAGE
        move['parameters']['properties']['targets']['description'] += USAGE
        return tools

    def _handle_motion(self, name, arguments, observation):
        if name != 'move_eef' or not isinstance(arguments.get('targets'), dict):
            return super()._handle_motion(name, arguments, observation)
        targets = dict(arguments['targets'])
        timing = [targets.pop(k, 0) for k in ('move_steps', 'jaw_steps', 'hold_steps')]
        if any(not isinstance(t, (float, int)) or not 0 <= t <= 120 or int(t) != t for t in timing):
            return self._repair('Timing must be whole control steps from 0 to 120.')
        self.move_n, self.jaw_n, self.hold_n = map(int, timing)
        self.start_jaw = {
            arm: self._gripper_goals.get(arm, self._measured_gripper(observation, arm))
            for arm in ('left', 'right') if arm + '_gripper' in targets
        }
        result = super()._handle_motion(name, dict(arguments, targets=targets), observation)
        if result.chunk is None:
            return result
        trace = result.chunk.meta['trace']
        trace['timing'] = timing
        first = trace['arm_waypoints']
        n = trace['gripper_waypoints'] - self.hold_n
        if self.jaw_n and n:
            for i, action in enumerate(result.chunk.actions[first:], 1):
                for arm, old in self.start_jaw.items():
                    end = targets[arm + '_gripper']
                    action.data[arm + '_ee_joint_state'][:] = old + (end - old)*ease(min(i/n, 1.))
        return result

    def _arm_steps(self, paths):
        if not paths:
            return 0
        # Keep every waypoint and at least one control for a stationary pose with a moving jaw.
        n = max(super()._arm_steps(paths), 1, max(len(p) - 1 for p in paths.values()))
        # Respect the joint step bound at the steepest point of the eased interpolation.
        for arm, path in paths.items():
            if len(path) < 2:
                continue
            limit = self._arm_step_limits[arm]
            peak = (len(path) - 1) * np.max(np.abs(np.diff(path, axis=0)) / limit)
            n = max(n, int(np.ceil(peak * (1.875 if self.move_n else 1))))
        return max(n, self.move_n)

    def _gripper_steps(self, grippers):
        n = super()._gripper_steps(grippers)
        if grippers and self.jaw_n:
            n = max(n, self.jaw_n, *(int(np.ceil(1.875 * abs(end - self.start_jaw[a]) / self._gripper_step_limits[a]))
                                    for a, (_, end) in grippers.items()))
        return n + self.hold_n

    def _resample_path(self, path, steps):
        if not self.move_n:
            return super()._resample_path(path, steps)
        grid = np.linspace(0., 1., len(path))
        t = ease(np.arange(1, steps + 1, dtype=float) / steps)
        return np.stack([np.interp(t, grid, p) for p in path.T], axis=1).astype('f')


def just_path(i, current, end, tip, rotation):
    """Subdivide translation with the JustRUA adapter's own local IK solver."""
    from scipy.spatial.transform import Rotation
    import motion
    import robot

    start = robot.fk(i, current)[6]
    origin = start[:3, 3] + start[:3, :3] @ robot.TIP + motion.BASES[i] - robot.BASE[i]
    orientation = Rotation.from_matrix(start[:3, :3])
    angle = (rotation * orientation.inv()).as_rotvec()
    steps = max(1, int(np.ceil(max(np.linalg.norm(tip-origin)/.010, np.linalg.norm(angle)/.08))))
    points = [current]
    for u in np.arange(1, steps + 1) / steps:
        r = Rotation.from_rotvec(angle * u) * orientation
        goal = np.r_[origin + u * (tip-origin), r.as_euler('ZYX', degrees=True), 0.]
        try:
            q = motion.target(i, goal, points[-1])[:6]
        except ValueError:
            if np.linalg.norm(angle) > .35:
                return dict(status='Success', position=np.stack([current, end]))
            return dict(status='X5 IK unreachable')
        prev = points[-1]
        n = max(1, int(np.ceil(np.max(np.abs(q-prev))/.05)))
        points.extend(np.linspace(prev, q, n + 1)[1:])
    return dict(status='Success', position=np.stack(points))
