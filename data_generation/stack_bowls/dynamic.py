"""Two-arm stacking demonstrations with a moving wrist while carrying."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
import varied_rim as core
here = Path(__file__).resolve().parent

def dynamic(scene, xy, first, mesh, dz, bearing, tilt, notes, vertical, phases):
    """Rotate around the estimated bowl origin and return to the initial grip frame."""
    robot = core.robot
    a = np.c_[robot.HOME.copy(), np.ones(2)]

    def move(q, grip, n):
        old = a[side].copy()
        for t in core.curve(n):
            a[side] = old * (1 - t) + t * np.r_[q, grip]
            yield a.ravel().copy()

    def line(p, q, g, n, carry=False):
        for t in core.curve(n):
            prev = a[side, :6]
            point = p * (1 - t) + q * t
            goal = rot
            if carry:
                h = np.sin(np.pi * t) ** 2
                tilt_rad = np.deg2rad(params['pitch_peak_deg'][side]) * h
                yaw_rad = np.deg2rad(params['yaw_peak_deg'][side]) * h
                delta_R = R.from_rotvec([0, 0, yaw_rad]).as_matrix() @ R.from_rotvec(rot[:, 2] * tilt_rad).as_matrix()
                point = point - delta + delta_R @ delta + [0, 0, 0.012 * h]
                goal = delta_R @ rot
            u = core.solve(side, point, goal, prev)
            if np.max(abs(u - prev)) > 0.18:
                raise ValueError('joint discontinuity')
            a[side] = np.r_[u, g]
            yield a.ravel().copy()
    for _ in range(3):
        yield a.ravel().copy()
    support = 1
    for side in [int(first), 1 - int(first)]:
        times = iter(phases[side])
        delta, rot, info = core.grasp(mesh, side, bearing[side], tilt[side], vertical)
        source = scene.record()[2][2 * side, :3, 3]
        start = source + delta
        high = mesh.bounds[1, 2] + 0.095
        up = start.copy()
        up[2] = high
        q = core.solve(side, up, rot, robot.ik(side, up, np.pi))
        yield from move(q, 0.45, next(times))
        yield from line(up, start, 0.45, next(times))
        yield from move(a[side, :6].copy(), 0.0, next(times))
        yield from line(start, up, 0.0, next(times))
        anchor = scene.record()[2][support, :3, 3]
        end = anchor + delta + [0, 0, dz + 0.006]
        above = end.copy()
        above[2] = high
        notes.append(dict(side=side, support=int(support), anchor=anchor.tolist(), **info))
        yield from line(up, above, 0.0, next(times), True)
        yield from line(above, end, 0.0, next(times))
        yield from move(a[side, :6].copy(), 0.45, next(times))
        yield from line(end, above, 0.45, next(times))
        yield from move(robot.HOME[side], 1.0, next(times))
        support = 2 * side
    for _ in range(18):
        yield a.ravel().copy()

def measure(folder):
    r = core.read(folder / 'result.json')
    if r['trial']['frames']:
        data = np.load(folder / 'rollouts' / r['trial']['file'])
        r['carry'] = []
        t = 3
        for side in [r['first'], 1 - r['first']]:
            p = r['phases'][side]
            span = slice(t + sum(p[:4]), t + sum(p[:5]))
            wrist = data['robot_T'][span, side, 6, :3, :3]
            actual = R.from_matrix(wrist @ wrist[0].T).magnitude()
            bowl = data['bowls_T'][span, 2 * side]
            dual = (data['contacts'][span, side * 2:side * 2 + 2, side * 2] > 0).all(axis=1)
            r['carry'].append(dict(side=side, frames=len(wrist), pinched_frames=int(dual.sum()), wrist_excursion_deg=float(np.rad2deg(actual.max())), peak_bowl_tilt_deg=float(np.rad2deg(np.arccos(np.clip(bowl[:, 2, 2], -1, 1))).max())))
            t += sum(p)
    return r
if __name__ == '__main__':
    folder = Path(sys.argv[1])
    params = core.read(folder / 'params.json')
    core.process(folder, params, dynamic)
    r = measure(folder)
    if r['status'] == 'passed':
        from label import label
        report = label(folder, r)
        r['label_replay'] = report['passed']
        r['label_failed'] = report['failed']
        if not r['label_replay']:
            r['status'] = 'label_failed'
    import resource, time
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    r['cpu_s'] = time.process_time() + c.ru_utime + c.ru_stime
    (folder / 'result.json').write_text(json.dumps(r, indent=2, allow_nan=False))
