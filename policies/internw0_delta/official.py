"""RoboDojo X5, six tasks. Memory-map frozen features with global window IDs."""
import hashlib
import json
from pathlib import Path

import torch

from paths import FULL
ROOT = FULL / 'official'
OUTPUTS = ROOT.parents[1]
RET = OUTPUTS / 'intern_retention'
BOW = OUTPUTS / 'intern_bowls'
TASKS = (2, 10, 17, 18, 27, 30)
STRINGS = dict(video_layout='single', video_view_names='canvas', video_canvas_layout='robotwin',
               video_canvas_view_names='cam_high|cam_left_wrist|cam_right_wrist')
LABELS = ('gt', 'action', 'action_mask', 'action_is_pad')
VLM = ('vlm_context_cache', 'vlm_mask_cache')


def _load(path):
    return torch.load(path, weights_only=True, mmap=True, map_location='cpu')


class OfficialStore:
    """Use train_ids for optimization. Fetch held-out conditions with inference=True."""
    def __init__(self, device='cpu'):
        self.device = torch.device(device)
        raw = (ROOT / 'windows.json').read_bytes()
        receipt = json.loads((ROOT / 'validated.json').read_text())
        if hashlib.sha256(raw).hexdigest() != receipt['files']['windows.json']:
            raise ValueError('Window index changed after verification')
        self.rows = json.loads(raw)
        self.paths = dict(bowls=BOW/'features/official.pt', A=RET/'features/A.pt', dev=RET/'features/dev.pt')
        self.paths.update({f'extra{r}':ROOT/f'extra{r}.pt' for r in range(4)})
        self.stores = {name:_load(path) for name,path in self.paths.items()}
        self.text = _load(RET/'features/text.pt')
        self.train_ids = [r['sample_id'] for r in self.rows if r['split']=='train']
        self.dev_ids = [r['sample_id'] for r in self.rows if r['split']=='dev']
        self.train_by_task = {k:[i for i in self.train_ids if self.rows[i]['task']==k] for k in TASKS}
        self.dev_by_task = {k:[i for i in self.dev_ids if self.rows[i]['task']==k] for k in TASKS}
        if len(self.train_ids) != 5760 or len(self.dev_ids) != 220:
            raise ValueError('Unexpected window counts')

    def __len__(self):
        return len(self.rows)

    def _get(self, sample_ids):
        ids = torch.as_tensor(sample_ids, device='cpu')
        if ids.ndim != 1 or ids.numel()==0 or ids.dtype not in (torch.int32,torch.int64):
            raise ValueError('Expected a nonempty sequence of integer IDs')
        if ids.min() < 0 or ids.max() >= len(self.rows):
            raise IndexError('Window outside the index')
        rows = [self.rows[i] for i in ids.tolist()]
        return ids.long(), rows, [(self.stores[r['cache']],r['local']) for r in rows]

    def ground_truth(self, sample_ids, device=None):
        _, _, refs = self._get(sample_ids)
        return torch.stack([s['gt'][i] for s,i in refs]).to(self.device if device is None else device)

    def batch(self, sample_ids, source='official', inference=False, device=None):
        if source not in ('official', None):
            raise ValueError(source)
        ids, rows, refs = self._get(sample_ids)
        if not inference and any(r['split'] == 'dev' for r in rows):
            raise ValueError('Use inference=True on held-out episodes, ground_truth(ids) for evaluation')
        out = {'sample_id':ids}
        for k in self.stores['bowls']:
            if k == 'sample_id' or k in VLM or (inference and k in LABELS):
                continue
            values = [s[k][j] for s,j in refs]
            if inference:
                if k == 'video_latents':
                    values = [v[:,:1] for v in values]
                elif k == 'image_is_pad':
                    values = [v[:1] for v in values]
            out[k] = torch.stack(values)
        if inference:
            out['video_shape'][:,1] = 1
        lengths = [int(s['vlm_mask_cache'][j].sum()) for s,j in refs]
        for k in VLM:
            v = refs[0][0][k]
            batch = v.new_zeros((len(refs),max(lengths),*v.shape[2:]))
            for dst,n,(s,j) in zip(batch,lengths,refs):
                dst[:n].copy_(s[k][j,:n])
            out[k] = batch
        tx = [self.text[r['task']] for r in rows]
        for k in ('context','context_mask'):
            out[k] = torch.stack([t[k] for t in tx])
        out['prompt'] = [t['prompt'] for t in tx]
        out.update({k:[v]*len(rows) for k,v in STRINGS.items()})
        target = torch.device(self.device if device is None else device)
        if target.type != 'cpu':
            out = {k:v.to(target,non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in out.items()}
        return out
