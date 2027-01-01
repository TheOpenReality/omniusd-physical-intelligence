"""Memory-mapped frozen X5 features and labels, keyed by (source, sample_id)."""
from pathlib import Path

import torch

from bowls_windows import CAMERAS, PROMPT

from paths import BOWLS
HERE = BOWLS / 'features'
STRINGS = dict(prompt=PROMPT, video_layout='single', video_view_names='canvas',
               video_canvas_layout='robotwin', video_canvas_view_names='|'.join(CAMERAS))


class FeatureStore:
    """Use global IDs within a source. The held-out IDs follow its training IDs."""

    def __init__(self, root=HERE, source='official'):
        self.root = Path(root)
        self.source = source
        self.stores = {}
        self.text = None

    def tensors(self, source=None):
        source = self.source if source is None else source
        if source not in ('official', 'omni'):
            raise ValueError(source)
        if source not in self.stores:
            rows = torch.load(self.root / f'{source}.pt', map_location='cpu', mmap=True, weights_only=True)
            n = len(rows['sample_id'])
            if not torch.equal(rows['sample_id'], torch.arange(n)) or any(len(x) != n for x in rows.values()):
                raise ValueError(f'Incorrect {source} feature IDs')
            self.stores[source] = rows
        return self.stores[source]

    def batch(self, sample_ids, source=None, inference=False):
        ids = torch.as_tensor(sample_ids, device='cpu')
        if ids.ndim != 1 or ids.numel() == 0 or ids.dtype not in (torch.long, torch.int):
            raise ValueError('Expected nonempty vector of integer sample IDs')
        rows = self.tensors(source)
        if self.text is None:
            text = torch.load(self.root / 'text.pt', map_location='cpu', weights_only=True)
            if text['prompt'] != PROMPT or text['context'].shape != (128, 4096):
                raise ValueError('Unexpected T5 prompt or dimensions')
            self.text = {k: text[k] for k in ('context', 'context_mask')}
        out = {}
        for key, value in rows.items():
            if inference:
                if key in ('action', 'gt', 'action_is_pad', 'action_mask'):
                    continue
                if key == 'video_latents':
                    value = value[:, :, :1]
                if key == 'image_is_pad':
                    value = value[:, :1]
            out[key] = value.index_select(0, ids)
        if inference:
            out['video_shape'][:, 1] = 1
        out.update({k: v.unsqueeze(0).expand(len(ids), *v.shape) for k, v in self.text.items()})
        out.update({k: [v] * len(ids) for k, v in STRINGS.items()})
        return out
