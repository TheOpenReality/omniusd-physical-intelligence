"""Merge records without changing action targets, masks, prompts, or slot order."""
import torch
from official import OfficialStore
from omni import OmniStore
from collections import defaultdict

class Mixed:

    def __init__(self, official=True, omni=False, pickup=False):
        self.stores = {}
        if official:
            self.stores['D'] = OfficialStore()
        if omni:
            self.stores['O'] = OmniStore()
        if pickup:
            from pickup_store import PickupStore
            self.stores['P'] = PickupStore()

    def batch(self, items):
        by = defaultdict(list)
        for n, (s, ix) in enumerate(items):
            by[s].append((n, ix))
        parts = []
        order = []
        for k, g in by.items():
            order.extend((n for n, _ in g))
            ids = [ix for _, ix in g]
            a = self.stores[k].batch(ids)
            parts.append(a)
        ix = torch.tensor(order).argsort()
        keys = [k for k in parts[0] if k not in ('task', 'source', 'sample_id', 'state', 'gt')]
        result = {}
        mx = max((a['vlm_mask_cache'].size(1) for a in parts))
        for key in keys:
            if isinstance(parts[0][key], list):
                cat = sum([a[key] for a in parts], [])
                result[key] = [cat[i] for i in ix.tolist()]
                continue
            ts = [a[key] for a in parts]
            if key in ('vlm_context_cache', 'vlm_mask_cache'):
                ts = [t if t.size(1) == mx else torch.cat([t, t.new_zeros(len(t), mx - t.size(1), *t.shape[2:])], 1) for t in ts]
            result[key] = torch.cat(ts, 0).index_select(0, ix)
        assert result['action'].shape == (len(items), 32, 80) and result['proprio'].shape == (len(items), 1, 80)
        assert torch.isfinite(result['action']).all() and torch.isfinite(result['proprio']).all()
        assert (result['action_dim_is_pad'].sum(dim=-1) == 66).all()
        return result
