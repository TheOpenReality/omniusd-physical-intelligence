"""Run one autonomous dual-X5 microwave trial from the schedule in OUT/plan.json."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

from runtime import configure, launch

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))

ACTION_HZ = 30
MAX_ACTIONS = 1800
AFTER_STOP_S = .5


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def controller(out, framework, client, initial):
    import numpy as np
    from motion import BASES, HZ
    from render_worker import CameraWorker
    # The SDK overlay can include different binary wheels. Keep it out of Kit startup.
    if os.environ.get('RUA_POLICY_DEPS'):
        sys.path.insert(0, os.environ['RUA_POLICY_DEPS'])
    from backend.agent_policy import run_agent

    def run(step, snapshot, links, parts, rows):
        flags = ('grasped', 'on_plate', 'timer_set', 'start_pressed')
        if rows[0]['door_fraction'] > .05 or any(rows[0][k] for k in flags):
            raise RuntimeError('Invalid appliance reset before agent start')
        cams = CameraWorker(out, links, parts)
        actions, last = 0, initial

        def observe():
            rgb, info = cams.observe(snapshot(), actions)
            images = dict(cam_head=rgb['high'], cam_left_wrist=rgb['left_wrist'],
                          cam_right_wrist=rgb['right_wrist'])
            return dict(info, images=images, step=actions, bases=BASES.copy(), arms=np.array(info['arms']))

        def act(q):
            nonlocal actions, last
            if actions >= MAX_ACTIONS:
                raise TimeoutError('Action budget exhausted')
            if np.shape(q) != (2, 8) or not np.isfinite(q).all():
                raise ValueError('Invalid dual X5 command')
            for _ in range(HZ // ACTION_HZ):
                step('control', q)
            actions += 1
            last = q

        try:
            result = run_agent(framework, observe, act, [], out / 'policy', client)
            for _ in range(round(HZ * AFTER_STOP_S)):
                step('after_stop', last)
            client.close()
            return dict(result, controller='adapted_' + framework, api_calls=0, codex_decisions=client.calls)
        finally:
            cams.close()

    return run


def episode(out, trial, xy, assets, client):
    import numpy as np
    from grader import grade
    from motion import BASES, HZ, target
    from station import APERTURE_DEG, MOUNT, build, simulate

    role = trial['model']
    stage, spec = build(role, assets['oven'], assets['food'], assets['robot'], xy)
    stage.GetRootLayer().Export(str(out / 'scene.usda'))
    begin = time.monotonic()
    initial = np.stack([target(0, [-.15, -.35, .43, 0., 30., 0., .03]),
                        target(1, [.359, -.344, .191, 90., 45., 0., .032])])
    grading = dict(start_mode='timer' if role == 'M2' else 'button',
                   height_min_m=.012, height_max_m=.045, max_speed_m_s=.08)
    limits = dict(physics_hz=HZ, action_hz=ACTION_HZ, damping=[2., 2.], max_depenetration_m_s=1.,
                  timer='plus_1.5mm' if role == 'M4' else 'turn_20deg',
                  start_m=None if role == 'M2' else .0015, aperture_deg=APERTURE_DEG[role],
                  decisions=60, max_actions=MAX_ACTIONS, after_stop_s=AFTER_STOP_S,
                  oven_self_collisions=role != 'M4', timing='optional quintic ramps and dwell',
                  image_history='dedicated session, current observation at each decision',
                  profile='native-height-v3')
    sources = [HERE.parent / 'grader.py', *HERE.glob('*.py'), *(HERE / 'backend').glob('*.py')]
    meta = dict(
        trial=trial, purpose='practice' if trial['phase'] == 'practice' else 'formal',
        payload='sweet_potato', grading=grading, control_limits=limits,
        layout=dict(food_xy_m=xy, oven_mount=MOUNT[role], bases=BASES.tolist(), initial=initial.tolist()),
        asset_versions={name: checksum(path) for name, path in assets.items()},
        camera_config=dict(file=checksum(HERE / 'views.py'), worker=checksum(HERE / 'render_worker.py')),
        model=client.model, reasoning=client.effort, transport=client.transport,
        reference_hashes=[], features_hash=None,
        autonomous_sha256=hashlib.sha256(client.autonomous.encode()).hexdigest() if client.autonomous else None,
        source_sha256={str(p.relative_to(HERE.parent)): checksum(p) for p in sorted(sources)},
    )
    save(out / 'setup.json', meta)
    control = controller(out, trial['framework'], client, initial)
    rows, result = simulate(stage, spec, role, out, initial, control)
    score = grade(rows, **grading)
    save(out / 'score.json', score)
    save(out / 'run.json', dict(meta, runtime_s=time.monotonic() - begin, result=result))
    print('RESULT', score, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='Initialized run directory')
    parser.add_argument('--channel', required=True, help='J01–J03, O01–O03 or A01–A36')
    args = parser.parse_args()

    from protocol import assigned, memory
    root = args.out.resolve()
    trial, xy, channel = assigned(root, args.channel)
    note = memory(root, trial)
    paths = json.loads(Path(os.environ['RUA_ASSET_CONFIG']).read_text())
    assets = dict(oven=Path(paths[trial['model']]).resolve(strict=True),
                  food=Path(paths['food']).resolve(strict=True),
                  robot=(Path(os.environ['X5_ROBOT_DIR']) / 'ARX.usd').resolve(strict=True))
    out = root / trial['id']
    out.mkdir(exist_ok=False)
    configure(root, channel)
    from backend.codex_session import Client
    client = Client(trial['id'], out)
    client.autonomous = note
    client.native = client.transfer = True
    app = launch(out)
    try:
        episode(out, trial, xy, assets, client)
    except BaseException:
        # Kit's immediate shutdown can otherwise hide a failed episode.
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    app.close(skip_cleanup=True)


if __name__ == '__main__':
    main()
