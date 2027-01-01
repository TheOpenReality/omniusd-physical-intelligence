"""Layer-parallel wrapper for the upstream eager WAM, with float32 AdamW masters."""
import copy, math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from iw_model import trainables

def sync():
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)

def peaks():
    return [round(torch.cuda.max_memory_allocated(i) / 2 ** 30, 2) for i in range(torch.cuda.device_count())]

def stage(mot, start, end):
    local = copy.copy(mot)
    local._modules = mot._modules.copy()
    local.num_layers = end - start
    experts = nn.ModuleDict()
    for k, ex in mot.mixtures.items():
        e = copy.copy(ex)
        e._modules = ex._modules.copy()
        e.blocks = ex.blocks[start:end]
        experts[k] = e
    local.mixtures = experts
    return local

def move(obj, device):
    if isinstance(obj, dict):
        return {k: move(v, device) for k, v in obj.items()}
    if isinstance(obj, torch.Tensor):
        return obj.to(device=device, non_blocking=True)
    return obj

class Split:
    """Run overlapping microbatches on contiguous ranges of video/action blocks."""

    def __init__(self, m, layout, mb=4, ck=False):
        self.m = m
        self.layout = layout
        self.mb = mb
        self.ck = ck
        assert sum(layout) == 30
        self.orig = m.mot.forward
        self.stages = []
        s = 0
        for i, length in enumerate(layout):
            self.stages.append((s, s + length, stage(m.mot, s, s + length)))
            s += length
        self.place(True)

    def place(self, distributed):
        for i, (lo, hi, st) in enumerate(self.stages):
            dev = i if distributed else 0
            for ex in st.mixtures.values():
                ex.blocks.to(device=f'cuda:{dev}')
        self.m.mot.forward = self.forward if distributed else self.orig
        if distributed:
            self.m.set_trainable_modules()
        else:
            self.m.eval()

    def forward(self, **inputs):
        x = inputs.pop('embeds_all')
        cap = inputs.pop('capture_layers')
        assert cap == {'video': {8, 20}} and (not inputs.get('capture_batch_masks'))
        b = len(x['video'])
        size = self.mb
        outs = []
        caps = {8: [], 20: []}

        def slice_(v, l, h):
            if isinstance(v, dict):
                return {k: slice_(a, l, h) for k, a in v.items()}
            if isinstance(v, torch.Tensor):
                assert v.size(0) == b, (v.shape, b)
                return v[l:h]
            return v
        packs = []
        for i, (start, end, local) in enumerate(self.stages):
            dev = torch.device('cuda', i)
            packs.append({k: move(v, dev) for k, v in inputs.items()})

        def step(local, s, e, emb, kw):
            ids = {j - s for j in cap['video'] if s <= j < e}
            ret = local._forward_eager(embeds_all=emb, capture_layers={'video': ids} if ids else None, **kw)
            if ids:
                y, z = ret
                return (y, {j + s: v for j, v in z['video'].items()})
            return (ret, {})
        chunks = [slice_(x, j, j + size) for j in range(0, b, size)]
        captured = {}
        for tick in range(len(chunks) + len(self.stages) - 1):
            for i in reversed(range(len(self.stages))):
                j = tick - i
                if not 0 <= j < len(chunks):
                    continue
                start, end, local = self.stages[i]
                device = torch.device('cuda', i)
                with torch.cuda.device(device):
                    emb = move(chunks[j], device)
                    kw = {k: v if k in ('freqs_all', 'attention_mask') else slice_(v, j * size, (j + 1) * size) for k, v in packs[i].items()}
                    if self.ck:
                        y, z = checkpoint(step, local, start, end, emb, kw, use_reentrant=False, preserve_rng_state=False)
                    else:
                        y, z = step(local, start, end, emb, kw)
                    chunks[j] = y
                    for idx, feat in z.items():
                        captured[j, idx] = feat
        device = torch.device('cuda', 0)

        def cat(seq):
            return torch.cat([move(t, device) for t in seq], dim=0)
        return ({k: cat((c[k] for c in chunks)) for k in x}, {'video': {a: cat((captured[j, a] for j in range(len(chunks)))) for a in caps}})
NOGRAD = {'mot.mixtures.action.text_embedding.' + i + '.' + p for i in ['0', '2'] for p in ('weight', 'bias')}

class Masters:
    """Keep optimizer states and FP32 master weights on each block’s device."""

    def __init__(self, m):
        pp = trainables(m)
        assert sum((p.numel() for p in pp.values())) == 6211551888
        self.opts = []
        self.master = []
        self.real = []
        self.names = []
        for i in range(torch.cuda.device_count()):
            sel = [(name, p) for name, p in pp.items() if p.device.index == i and name not in NOGRAD]
            names = [k for k, p in sel]
            if not names:
                continue
            rp = [p for k, p in sel]
            mp = [nn.Parameter(p.detach().float()) for p in rp]
            self.opts.append(torch.optim.AdamW(mp, lr=1e-05, weight_decay=0.01, betas=(0.9, 0.95), fused=True))
            self.master.append(mp)
            self.real.append(rp)
            self.names.append(names)
        self.active = sum((v.numel() for group in self.real for v in group))
        print('active', self.active, 'per device', [sum((v.numel() for v in g)) for g in self.real], flush=True)

    @torch.no_grad()
    def apply(self, lr):
        sums = []
        for names, rp, mp in zip(self.names, self.real, self.master):
            for name, p, w in zip(names, rp, mp):
                if p.grad is None:
                    raise RuntimeError('missing gradient ' + name)
                w.grad = p.grad.float()
                p.grad = None
            norms = torch._foreach_norm([w.grad for w in mp])
            sums.append(torch.stack(norms).square().sum())
        norm = math.sqrt(sum((float(s) for s in sums)))
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError(f'bad gradient {norm}')
        for opt, mp, rp in zip(self.opts, self.master, self.real):
            opt.param_groups[0]['lr'] = lr
            if norm > 1:
                torch._foreach_mul_([w.grad for w in mp], 1 / (norm + 1e-06))
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch._foreach_copy_(rp, mp)
        return norm
