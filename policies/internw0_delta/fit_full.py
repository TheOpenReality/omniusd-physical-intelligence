"""Locked 4-way model-parallel training using upstream InternW0-delta loss and solver."""
import math
import os
import time
from pathlib import Path
import torch
from pipeline import sync, peaks, NOGRAD, Split, Masters
from iw_model import seed, trainables, frame_training_loss, BASESHA, FeatureStore
from paths import BOWLS as J, FULL as F
from iw_model import sha, put, read
from mix import Mixed
import resume_state
from sample_eval import sample, err, quick
import numpy as np
import json, shutil, datetime, collections
from wam.training.checkpoint import save_wam_checkpoint

def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

def check(x, msg):
    if not x:
        raise RuntimeError(str(msg))

def append(p, row):
    with p.open('a') as f:
        print(json.dumps(row, allow_nan=False), file=f)

def sanity(m, b):
    """Compare single-device and 4-way gradients against repeated BF16 jitter."""

    def get():
        m.zero_grad(set_to_none=True)
        seed(761129)
        loss, parts = frame_training_loss(m, b, global_step=5)
        loss.backward()
        missing = {k for k, p in trainables(m).items() if p.grad is None}
        check(missing == NOGRAD, missing)
        g = {k: p.grad.detach().flatten()[::max(1, p.numel() // 256)].clone().float().cpu() for k, p in trainables(m).items() if p.grad is not None}
        m.zero_grad(set_to_none=True)
        return ([loss.item(), *[v.item() for v in parts.values()]], g)
    a0, g0 = get()
    a1, g1 = get()
    jitter = {}
    for name in ('blocks', 'all'):
        kk = [k for k in g0 if name == 'all' or '.blocks.' in k]
        u = torch.cat([g0[k] for k in kk])
        v = torch.cat([g1[k] for k in kk])
        jitter[name] = ((u - v).norm() / u.norm()).item()
    print('repeat_single_card', a0, a1, jitter, flush=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    a, g = get()
    sp = Split(m, [7, 8, 8, 7], mb=4)
    x, h = get()
    diagnostics = {}
    for group in ('blocks', 'conditioning', 'all'):
        kk = [k for k in g if group == 'all' or ('.blocks.' in k) == (group == 'blocks')]
        u = torch.cat([g[k] for k in kk])
        v = torch.cat([h[k] for k in kk])
        diagnostics[group] = dict(relative=((u - v).norm() / u.norm()).item(), cosine=torch.nn.functional.cosine_similarity(u.double(), v.double(), dim=0).item(), norm_ratio=(v.norm() / u.norm()).item(), maxdiff=(u - v).abs().max().item())
    report = dict(stochastic_single_repeat=jitter, single=a, split=x, gradients=diagnostics, unused=sorted(NOGRAD))
    print('cross-check', report, flush=True)
    put(F / 'checks/gradients.json', report)
    check(max((abs(q - r) for q, r in zip(a, x))) < 1e-05, 'loss mismatch')
    check(diagnostics['blocks']['relative'] <= min(0.02, 0.001 + 1.5 * jitter['blocks']) and diagnostics['all']['relative'] < 0.02 and (diagnostics['all']['cosine'] > 0.9998) and (abs(diagnostics['all']['norm_ratio'] - 1) < 0.01), 'gradient check')
    torch.use_deterministic_algorithms(False)
    return sp

def export(m, out, name, step):
    sync()
    p = out / (name + '.pt')
    tmp = out / (name + '.partial')
    check(shutil.disk_usage(F).free > 17 * 2 ** 30, 'disk')
    save_wam_checkpoint(m, tmp, step=step)
    ck = torch.load(tmp, map_location='cpu', mmap=True, weights_only=True)
    assert ck['step'] == step and (not ck.get('understanding'))
    for n in ('mot', 'proprio_encoder', 'action_proprio_encoder'):
        vals = getattr(m, n).state_dict()
        assert set(vals) == set(ck[n])
        for k, v in vals.items():
            t = ck[n][k]
            check(torch.equal(t, v.detach().cpu()) and torch.isfinite(t).all().item(), ('export error', n, k))
    del ck
    digest = sha(tmp)
    os.replace(tmp, p)
    put(out / (name + '.json'), dict(step=step, sha256=digest, bytes=p.stat().st_size, date=stamp()))
    print('saved', p, digest, stamp(), flush=True)
    return digest

def main(m, arm):
    """Run one frozen schedule. Long runs resume at the saved midpoint."""
    assert arm in ('S', 'A', 'B', 'C') and torch.cuda.device_count() == 4
    st = time.monotonic()

    def sec():
        return round(time.monotonic() - st, 3)
    S = arm == 'S'
    out = F / 'runs' / arm
    out.mkdir(exist_ok=True)
    restarting = (out / 'loss.jsonl').exists()
    resume = out / 'recovery'
    check(not restarting or (not S and (resume / 'state.json').exists() and (not (out / 'done.json').exists())), 'refuse overwrite')
    planfile = F / 'plans/schedule.json'
    plan = read(planfile)
    sched = F / f'plans/{arm}.json'
    check(sha(planfile) == '09bffadf0d02aa2a66f519f8fe0ff1d82b4dd50687a9ca8b39d982b01a5fc06d' and plan['arms'][arm]['sha256'] == sha(sched), 'schedule changed')
    for p, h in plan['sources'].items():
        check(sha(F / p) == h, p)
    order = read(sched)
    batch = 16
    steps = len(order) // batch
    assert steps == (360 if S else 3600)
    mixed = arm in ('B', 'C')
    ds = Mixed(True, mixed, mixed)
    if mixed:
        check(len(ds.stores['P'].ready_ids()) == 9626, 'pickup cache incomplete')
    init = BASESHA
    if not S:
        path = F / 'runs/S/final.pt'
        init = read(F / 'runs/S/done.json')['sha256']
        check(sha(path) == init, 'common model changed')
        ck = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        for n in ('mot', 'proprio_encoder', 'action_proprio_encoder'):
            getattr(m, n).load_state_dict(ck[n], strict=True)
        del ck
    m.set_trainable_modules()
    if S:
        sp = sanity(m, ds.batch(order[:2]))
    else:
        sp = Split(m, [7, 8, 8, 7], mb=4)
    opt = Masters(m)
    peak = 1.6e-05 if S else 1e-05
    floor = 7e-06 if S else 1e-06
    warm = 24 if S else 90
    cfg = dict(arm=arm, start=stamp(), gpus=os.environ.get('CUDA_VISIBLE_DEVICES', 'all'), layout=sp.layout, micro=sp.mb, batch=batch, steps=steps, seed=plan['noise'], peak=peak, floor=floor, warmup=warm, init=init, active=opt.active, schedule=sha(sched), source_files={n.name: sha(n) for n in Path(__file__).resolve().parent.glob('*.py')}, precision='BF16 compute, FP32 AdamW 0.9/0.95 wd=0.01, clip norm 1')
    identity = {k: cfg[k] for k in ['arm', 'init', 'schedule', 'batch', 'steps', 'peak', 'floor', 'warmup', 'seed', 'active', 'layout', 'micro', 'precision']}
    identity['code'] = {k: cfg['source_files'][k] for k in ['fit_full.py', 'pipeline.py', 'mix.py', 'resume_state.py']}
    if not restarting:
        put(out / 'init.json', cfg)
    print('TRAIN', stamp(), arm, 'steps', steps, flush=True)
    dev = FeatureStore(root=J / 'features')

    @torch.no_grad()
    def val(j, full):
        sp.place(False)
        ids = list(range(2160, 2220)) if full else quick('official')
        ys = []
        gt = []
        for ix in ids:
            y = sample(m, dev.batch([ix], source='official', inference=True), 90831 + ix)
            ys.append(y.detach().cpu().numpy())
            gt.append(dev.tensors('official')['gt'][ix].numpy())
        ys = np.stack(ys)
        gt = np.stack(gt)
        mask = np.isin(ids, quick('official'))
        np.savez(out / f'dev-{j}.npz', pred=ys, gt=gt, ids=ids)
        metrics = dict(step=j, n=len(ids), probe=err(ys[mask], gt[mask]), all=err(ys, gt), sec=sec(), date=stamp())
        append(out / 'validation.jsonl', metrics)
        print('VALIDATE', metrics, flush=True)
        sp.place(True)
        for rp, mp in zip(opt.real, opt.master):
            check(all((p.device == w.device for p, w in zip(rp, mp))), 'incorrect device after validation')
        return metrics['probe']['arm10']
    start = 0
    bad = 0
    history = []
    spikes = 0
    if restarting:
        start = resume_state.restore(resume, opt, identity)
        archived = out / ('interrupted-' + str(int(time.time())))
        archived.mkdir()
        for key in ('loss', 'validation'):
            path = out / (key + '.jsonl')
            records = [json.loads(l) for l in path.read_bytes().splitlines(keepends=True) if l.endswith(b'\n') and json.loads(l)['step'] <= start]
            if key == 'loss':
                assert [r['step'] for r in records] == list(range(1, start + 1))
                history = [r['loss'] for r in records]
                for j, x in enumerate(history):
                    spikes = spikes + 1 if j >= 20 and x > 5 * np.median(history[j - 20:j]) else 0
            else:
                baseline = records[0]['probe']['arm10']
                for r in records:
                    bad = bad + 1 if r['step'] >= 100 and r['probe']['arm10'] > baseline * 1.3 else 0
            shutil.copyfile(path, archived / path.name)
            tmp = path.with_suffix('.new')
            tmp.write_text(''.join((json.dumps(r) + '\n' for r in records)))
            os.replace(tmp, path)
        put(archived / 'restart.json', dict(step=start, stamp=stamp()))
    else:
        baseline = val(0, False)
    checks = {32, 100, 200, steps} if S else {100, 360, 720, 1080, 1440, 1800, 2160, 2520, 2880, 3240, steps}
    for j in range(start + 1, steps + 1):
        if (F / 'STOP').exists() or (out / 'STOP').exists():
            raise RuntimeError('stop requested')
        ids = order[(j - 1) * batch:j * batch]
        lr = peak * j / warm if j <= warm else floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * (j - warm) / (steps - warm)))
        t = time.monotonic()
        data = ds.batch(ids)
        seed(plan['noise'] + j + (0 if S else 10000))
        loss, parts = frame_training_loss(m, data, tiled=False, global_step=j)
        x = loss.item()
        check(math.isfinite(x), 'nonfinite loss')
        spikes = spikes + 1 if len(history) >= 20 and x > 5 * np.median(history[-20:]) else 0
        check(spikes < 4, 'sustained loss spikes')
        history.append(x)
        loss.backward()
        norm = opt.apply(lr)
        sync()
        row = dict(step=j, date=stamp(), sec=sec(), update_s=round(time.monotonic() - t, 3), lr=lr, loss=x, grad=norm, peak_GiB=peaks(), sources=dict(collections.Counter((k for k, i in ids))), **{k: v.item() for k, v in parts.items()})
        append(out / 'loss.jsonl', row)
        if j < 6 or j % 10 == 0:
            print('STEP', j, row['date'], round(np.mean(history[-25:]), 6), 'act', round(row['loss_action'], 5), 'norm', round(norm, 4), 'seconds', row['update_s'], 'peak', peaks(), flush=True)
        if j in checks:
            current = val(j, j == steps or j % 720 == 0)
            bad = bad + 1 if j >= 100 and current > baseline * 1.3 else 0
            check(bad < 2, 'persistent validation degradation')
        if j == steps or (S and j == 100) or (not S and j in (720, 1800, 2880)):
            digest = export(m, out, 'final' if j == steps else 'progress', j)
        if not S and j == 1800:
            resume_state.save(resume, opt, j, identity)
    put(out / 'done.json', dict(arm=arm, steps=steps, sha256=digest, date=stamp(), elapsed=sec(), initial=init, examples=len(order)))
    print('DONE', arm, stamp(), flush=True)
