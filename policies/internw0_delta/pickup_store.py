"""Memory-map X5 pickup shards with exact training IDs, instructions and variable Rynn lengths."""
import hashlib
import json
from pathlib import Path
import torch

from paths import FULL
HERE = FULL / 'pickup'
STRINGS = dict(video_layout='single',video_view_names='canvas',video_canvas_layout='robotwin',
               video_canvas_view_names='cam_high|cam_left_wrist|cam_right_wrist')
VLM = ('vlm_context_cache','vlm_mask_cache')
LABELS = ('gt','action','action_mask','action_is_pad')
SIZE = 96


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


class PickupStore:
    """Row numbers always refer to train.jsonl. Shards become readable after their receipt is written."""
    def __init__(self,root=HERE,verify=False,device='cpu'):
        self.root=Path(root)
        self.verify=verify
        self.device=torch.device(device)
        self.info=json.loads((self.root/'prepare.json').read_text())
        raw=(self.root/'train.jsonl').read_bytes()
        require(hashlib.sha256(raw).hexdigest()==self.info['files']['train.jsonl'],'Manifest changed')
        self.rows=[json.loads(s) for s in raw.splitlines()]
        held=set(self.info['excluded'])
        require(len(self.rows)==self.info['n'] and all(r['sample_id']==i and r['split']=='train' and
                r['template'] not in held for i,r in enumerate(self.rows)), 'Training ID mismatch')
        self.train_ids=list(range(len(self.rows)))
        self.dev_ids=[]
        self.maps={}
        path=self.root/'text.pt'
        require(sha(path)==json.loads(path.with_suffix('.json').read_text())['sha256'],'Text changed')
        self.text=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
        require(len(self.text)==68 and all(self.text[r['task_index']]['prompt'].endswith(r['task']) for r in self.rows),
                'Task remap mismatch')

    def __len__(self):
        return len(self.rows)

    def ready_ids(self):
        ready={int(p.stem[1:]) for p in (self.root/'parts').glob('s[0-9][0-9][0-9][0-9].json')}
        return [i for i in self.train_ids if i//SIZE in ready]

    def _shard(self,key):
        if key not in self.maps:
            path=self.root/'parts'/f's{key:04d}.pt'
            receipt=path.with_suffix('.json')
            if not receipt.is_file():
                raise FileNotFoundError(f'Pickup shard not ready {receipt}')
            meta=json.loads(receipt.read_text())
            lo=key*SIZE
            hi=min(lo+SIZE,len(self))
            require(meta['start']==lo and meta['end']==hi and meta['inputs']==self.info['files']
                    and path.stat().st_size==meta['nbytes'],f'Invalid receipt {path}')
            if self.verify:
                require(sha(path)==meta['sha256'],f'Shard changed {path}')
            data=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
            require(torch.equal(data['sample_id'],torch.arange(lo,hi)) and
                    all(len(v)==hi-lo for v in data.values()),f'Invalid shard IDs {path}')
            self.maps[key]=data
        return self.maps[key]

    def batch(self,sample_ids,source=None,inference=False,device=None):
        require(source in (None,'pickup'),f'Unexpected pickup source {source}')
        ids=torch.as_tensor(sample_ids,device='cpu')
        require(ids.ndim==1 and ids.numel() and ids.dtype in (torch.int32,torch.int64),'Nonempty integer IDs required')
        if ids.min()<0 or ids.max()>=len(self):
            raise IndexError('Pickup ID outside train.jsonl')
        indices=ids.tolist()
        refs=[(self._shard(i//SIZE),i%SIZE) for i in indices]
        out={}
        for k in refs[0][0]:
            if k in VLM or (inference and k in LABELS):
                continue
            values=[s[k][i] for s,i in refs]
            if inference:
                if k=='video_latents':
                    values=[v[:,:1] for v in values]
                if k=='image_is_pad':
                    values=[v[:1] for v in values]
            out[k]=torch.stack(values)
        if inference:
            out['video_shape'][:,1]=1
        lengths=[int(s['vlm_mask_cache'][i].sum()) for s,i in refs]
        for k in VLM:
            v=refs[0][0][k]
            out[k]=v.new_zeros((len(refs),max(lengths),*v.shape[2:]))
            for dest,n,(s,i) in zip(out[k],lengths,refs):
                dest[:n].copy_(s[k][i,:n])
        text=[self.text[self.rows[i]['task_index']] for i in indices]
        for k in ('context','context_mask'):
            out[k]=torch.stack([t[k] for t in text])
        out['prompt']=[t['prompt'] for t in text]
        out.update({k:[v]*len(refs) for k,v in STRINGS.items()})
        target=self.device if device is None else torch.device(device)
        if target.type!='cpu':
            out={k:v.to(target,non_blocking=True) if torch.is_tensor(v) else v for k,v in out.items()}
        return out
