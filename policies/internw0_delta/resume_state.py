"""One intermediate, exact optimizer state per long run. BF16 deploy files are separate."""
import os, shutil, json, hashlib, time, fcntl
from pathlib import Path
import torch

def write(path, content):
    stage = path.with_suffix('.tmp')
    with open(stage, 'xb') as f:
        torch.save(content, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(stage, path)

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def save(path, opt, step, identity):
    with (path.parent.parent / 'writer.lock').open('a') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        if shutil.disk_usage(path.parent).free < 96 * 2 ** 30:
            print('Skipping optional optimizer checkpoint due to disk pressure', flush=True)
            return
        path.mkdir()
        info = dict(step=step, identity=identity, checks={})
        for i, (mp, optimizer, names) in enumerate(zip(opt.master, opt.opts, opt.names)):
            file = path / f'rank{i}.pt'
            write(file, dict(master=[w.detach() for w in mp], optimizer=optimizer.state_dict(), names=names))
            info['checks'][file.name] = digest(file)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        temp = path / 'state.tmp'
        temp.write_text(json.dumps(info))
        os.replace(temp, path / 'state.json')
        print('Verified serialized recovery files', step, time.ctime(), flush=True)

@torch.no_grad()
def restore(path, opt, identity):
    info = json.loads((path / 'state.json').read_text())
    if identity != info['identity']:
        raise ValueError('training recipe changed')
    assert len(opt.master) == len(info['checks'])
    for i, (mp, rp, optimizer, names) in enumerate(zip(opt.master, opt.real, opt.opts, opt.names)):
        file = path / f'rank{i}.pt'
        if info['checks'][file.name] != digest(file):
            raise ValueError(str(file))
        obj = torch.load(file, weights_only=True, mmap=True, map_location='cpu')
        assert names == obj['names'] and len(mp) == len(obj['master'])
        for m, w in zip(mp, obj['master']):
            m.copy_(w)
        torch._foreach_copy_(rp, mp)
        optimizer.load_state_dict(obj['optimizer'])
        assert all((int(optimizer.state[w]['step']) == info['step'] for w in mp))
        del obj
    return info['step']
