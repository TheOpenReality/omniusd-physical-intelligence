"""Replay exactly the own training signal. Its 458 actions exclude the last state."""
from pathlib import Path
import sys, json, time
import numpy as np
import pyarrow.parquet as pq
import varied_rim as core

def label(folder, r):
    t = time.time()
    sys.path.insert(0, str(core.ROOT / r['collector']))
    import sim, robot, export
    core.sim, core.robot = (sim, robot)
    tab = pq.ParquetFile(export.episode_paths(folder / 'lerobot', 0)[0]).read(use_threads=False)
    s, a = [np.array(tab[k].to_pylist(), dtype=np.float32) for k in ['observation.state', 'action']]
    # Arm joints use the next measured state. Keep both original gripper commands.
    labels = s[1:].copy()
    labels[:, 6::7] = a[:-1, 6::7]
    assert labels.shape == (458, 14) and np.isfinite(labels).all()
    data = core.simulate(sim.compile_sim(), np.asarray(r['xy']), r['first'], lambda scene: labels)
    report = core.inspect(data)
    t0 = 3
    report['carry'] = []
    for side in [r['first'], 1 - r['first']]:
        p = r['phases'][side]
        span = slice(t0 + sum(p[:4]), t0 + sum(p[:5]))
        dual = (data['contacts'][span, side * 2:side * 2 + 2, side * 2] > 0).all(axis=1)
        report['carry'].append(dict(side=side, frames=len(dual), pinched_frames=int(dual.sum())))
        if not dual.all():
            report['failed'].append('carry')
        t0 += sum(p)
    report.update(frames=len(labels), passed=not report['failed'], elapsed_s=time.time() - t)
    (folder / 'label_replay.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
if __name__ == '__main__':
    folder = Path(sys.argv[1])
    print(folder, label(folder, core.read(folder / 'result.json'))['failed'])
