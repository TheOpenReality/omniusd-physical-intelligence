"""Self-built X5 scene. Plan in the local frame of the rim, using native contact geometry."""
from pathlib import Path
import argparse, sys, json, hashlib, os
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R
from prepare import SCENE as ROOT

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def curve(n):
    t = np.linspace(0.0, 1.0, n + 1)[1:]
    return t ** 2 * (3.0 - 2.0 * t)

def section(mesh, h, bearing):
    u = np.array([np.cos(bearing), np.sin(bearing), 0.0])
    v = np.array([-u[1], u[0], 0])
    lines = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, h])
    a, b = (lines[:, 0], lines[:, 1])
    x, y = (a @ v, b @ v)
    keep = (x >= 0) != (y >= 0)
    p = a[keep] + (b - a)[keep] * (x[keep] / (x - y)[keep])[:, None]
    z = np.sort(np.unique(np.round((p @ u)[p @ u > 0.0], 8)))
    if len(z) != 2:
        raise ValueError('Expected one inner and one outer wall surface: ' + str(z))
    return z

def grasp(mesh, side, bearing_delta, tilt_delta, vertical):
    h = mesh.bounds[1, 2]
    ang = (np.pi if side == 0 else 0.0) + np.deg2rad(bearing_delta)

    def rim(a, depth):
        x = section(mesh, h - depth, a)
        return np.r_[x.mean() * np.array([np.cos(a), np.sin(a)]), h - depth]
    contact = rim(ang, 0.0045)
    tangent = rim(ang + 0.018, 0.0045) - rim(ang - 0.018, 0.0045)
    normal = np.cross(tangent, [0, 0, 1.0])
    normal /= np.linalg.norm(normal)
    diff = rim(ang, 0.004) - rim(ang, 0.01)
    slope = np.rad2deg(np.arctan2(normal @ diff, diff[2]))
    tilt = 0.0 if vertical else np.clip(slope + tilt_delta, 4.0, 36.0)
    angle = np.deg2rad(tilt)
    e = -np.sin(angle) * normal - [0, 0, np.cos(angle)]
    g = (1 - 2 * side) * (np.cos(angle) * normal - [0, 0, np.sin(angle)])
    rot = np.stack([e, g, np.cross(e, g)], axis=1)
    assert np.allclose(rot.T @ rot, np.eye(3)) and np.linalg.det(rot) > 0.99999
    tip = contact + rot @ np.array([0.006, 0.0, 0.0001])
    return (tip, rot, dict(contact_m=contact.tolist(), slope_deg=float(slope), tilt_deg=float(tilt), bearing_delta_deg=bearing_delta))

def solve(side, xyz, rot, q):
    wrist = xyz - rot @ robot.TIP
    for _ in range(18):
        T = robot.fk(side, q)[1:7]
        ee = T[-1]
        err = np.r_[wrist - ee[:3, 3], R.from_matrix(rot @ ee[:3, :3].T).as_rotvec()]
        if np.linalg.norm(err) < 1e-07:
            break
        axes = (T[:, :3, :3] @ robot._AXES[..., None])[..., 0]
        J = np.column_stack([np.cross(axes, ee[:3, 3] - T[:, :3, 3]), axes]).T
        dq = np.linalg.solve(J, err)
        q = q + dq / max(1.0, np.max(abs(dq)) / 0.2)
    else:
        raise ValueError('unreachable IK')
    if not np.isfinite(q).all() or np.any(abs(q) > [10] * 5 + [3.14]):
        raise ValueError('URDF joint bound')
    return q

def simulate(model, xy, first, controls, init=None):
    scene = sim.Scene(model, xy, robot.HOME)
    rows = []
    for u in controls(scene):
        s, a, b = scene.record()
        c, p, h = scene.step(np.asarray(u, dtype=float))
        ids = scene.geom[scene.d.contact.geom]
        base = np.any((ids.min(axis=1) == 0) & (ids.max(axis=1) == scene.bid[1]))
        rows.append((s, u, a, b, c, p, -h, base))
    vals = {key: np.asarray(v) for key, v in zip(('state', 'action', 'robot_T', 'bowls_T', 'contacts', 'pairs', 'depth', 'base_support'), zip(*rows))}
    vals.update(xy=xy, first=first)
    return vals

def inspect(vals):
    from collect import evaluate
    from clearance import inspect as geometry
    rep = evaluate(vals)
    geom = geometry(vals['robot_T'], vals['bowls_T'])
    v = vals['state']
    out = []
    for k in range(2):
        keep = (vals['contacts'][:, 2 * k:2 * k + 2, 2 * k] > 0).all(1) & (vals['bowls_T'][:, 2 * k, 2, 3] > 0.025)
        angle = np.rad2deg(np.arccos(np.clip(-vals['robot_T'][keep, k, 6, 2, 0], -1, 1)))
        out.append(dict(held_frames=len(angle), tilt_deg=float(np.median(angle)) if len(angle) else None, peak_q5=float(np.max(abs(v[keep, 7 * k + 4]))) if len(angle) else None))
    rep.update(geometry=geom, held=out)
    if not geom['pass']:
        rep['failed'].append('mesh')
    return rep

def process(folder, spec, adaptive):
    global sim, robot
    import time, resource
    base = ROOT / spec['collector']
    sys.path.insert(0, str(base))
    import sim, robot, trajectory, export, audit, replay

    def usage():
        c = resource.getrusage(resource.RUSAGE_CHILDREN)
        return time.process_time() + c.ru_utime + c.ru_stime
    then, cpu = (time.time(), usage())
    src = read(base / 'source.json')
    assert sha(base / 'source.json') == spec['digest']
    assert all((sha(base / k) == v for k, v in src['output'].items()))
    mesh = trimesh.load_mesh(base / 'bowl.obj', process=False)
    dz, = [a['first_contact_dz_mm'] * 0.001 for a in read(ROOT / 'bowl_asset_audit.json')['nesting'] if a['lower'] == a['upper'] == src['asset'] and a['yaw_deg'] == 0]
    dz *= src['scale']
    model = sim.compile_sim()
    assert np.isclose(model.body('b0').mass[0], src['kg'])
    assert np.allclose(mesh.bounds * 1000, np.array(src['bounds_mm']), atol=0.0001)
    xy, first = trajectory.layout(spec['seed'])
    assert first == spec['first'] and np.array_equal(xy, spec['xy'])
    out = dict(**spec, asset_name=src['asset'], root_sha=src['root_sha'], nesting_dz_m=dz, notes=[], status='simulation_failed', audit=False, replay=False)
    st, cp = (time.monotonic(), time.process_time())
    raw = folder / 'rollouts'
    raw.mkdir()
    trial = dict(trial=spec['attempt'], seed=spec['seed'], first=first, frames=0, failed=[])
    try:
        result = simulate(model, xy, first, lambda s: adaptive(s, xy, first, mesh, dz, spec['bearing'], spec['tilt'], out['notes'], False, spec['phases']))
        result.update(seed=spec['seed'])
        trial.update(frames=len(result['state']), **inspect(result))
        assert trial['frames'] == 459
        dest = raw / ('failed.npz' if trial['failed'] else 'episode_000000.npz')
        np.savez_compressed(dest, **result)
        trial.update(file=dest.name, bytes=dest.stat().st_size)
    except (ValueError, np.linalg.LinAlgError) as e:
        trial['failed'].append(str(e))
    trial.update(wall_s=time.monotonic() - st, cpu_s=time.process_time() - cp)
    out['trial'] = trial
    (raw / 'attempts.jsonl').write_text(json.dumps(trial) + '\n')
    if not trial['failed']:
        out['status'] = 'check_failed'
        data = folder / 'lerobot'
        (data / 'export').mkdir(parents=True)
        export.cv2.setNumThreads(1)
        row, _ = export.export_episode(data, dest, 0, 0, None, False, export.renderer_digest())
        export.finalize(data, [row])
        timing = dict(start_utc=then, end_utc=time.time(), elapsed_s=time.time() - then, cpu_s=usage() - cpu, workers=1, accepted=1)
        (folder / 'timing.json').write_text(json.dumps(timing, indent=2))
        audit.main(folder)
        out['audit'] = True
        tab = export.pq.ParquetFile(export.episode_paths(data, 0)[0]).read(use_threads=False)
        targets = np.array(tab['action'].to_pylist(), dtype=np.float32)
        assert np.array_equal(targets, result['action'].astype(np.float32))
        check = simulate(sim.compile_sim(), xy, first, lambda s: targets)
        report = inspect(check)
        report.update(passed=int(not report['failed']), max_arm_delta_rad=float(abs((check['state'] - np.array(tab['observation.state'].to_pylist())).reshape(-1, 7)[:, :6]).max()))
        (folder / 'replay.json').write_text(json.dumps(report, indent=2))
        out['replay'] = bool(report['passed'])
        out['replay_failed'] = report['failed']
        if out['replay']:
            out['status'] = 'passed'
    out.update(seconds=time.time() - then)
    (folder / 'result.json').write_text(json.dumps(out, indent=2, allow_nan=False))
    print(out['folder'], out['status'], trial['failed'], out.get('replay_failed'))
