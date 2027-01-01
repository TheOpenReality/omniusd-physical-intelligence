"""Use upstream online solver with independently encoded current and history latents, no oracle state."""
import torch
from iw_model import Codec, build_frame_vlm_pack
from unittest.mock import patch
import wam.inference.online_action_policy as online
from functools import lru_cache


@lru_cache(maxsize=1)
def get_codec():
    return Codec()


@torch.no_grad()
def sample(m, b, v=9023):
    """Use the current image latent and cached VLM context in place of raw RGB."""
    assert b['video_latents'].shape == (1, 48, 1, 24, 16)
    assert not {'gt', 'action'} & set(b)
    assert b['proprio'].shape == (1, 1, 80)
    mem = {k: t for k, t in b.items() if ('_latents' in k or '_is_pad' in k) and 'video' in k}

    def vlm(model, *, proprio, **kw):
        return build_frame_vlm_pack(model, inputs={'vlm_context_cache': b['vlm_context_cache'].to(model.device, model.torch_dtype), 'vlm_mask_cache': b['vlm_mask_cache'].to(model.device, torch.bool), 'current_proprio': proprio})
    with patch.object(online, '_get_online_vlm_pack', vlm):
        y = online.infer_online_action_chunk(m, prompt=None, input_image=torch.zeros(1, 3, 384, 256), action_horizon=32, memory_inputs=mem, context=b['context'], context_mask=b['context_mask'], proprio=b['proprio'][:, 0], action_dim_is_pad=b['action_dim_is_pad'][0], num_inference_steps=10, seed=v, rand_device='cpu', video_layout='single', video_view_names='canvas')
    a = get_codec().decode(y['action'])
    assert a.shape == (32, 14) and torch.isfinite(a).all()
    a[:, 6::7].clamp_(0, 1)
    return a

def err(pred, gt):
    e = abs(pred - gt).reshape(len(gt), 32, 2, 7)
    return {f'{name}{n}': float((e[:, :n, :, :6] if name == 'arm' else e[:, :n, :, 6]).mean()) for name in ('arm', 'jaw') for n in (10, 32)}

def quick(source):
    if source != 'official':
        raise ValueError(source)
    return [2160 + 6 * i + (j + i % 2) % 6 for i in range(10) for j in (0, 3)]
