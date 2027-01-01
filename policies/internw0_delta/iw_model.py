"""Standalone InternW0-Delta training adapter; keep the upstream tree read-only."""
import gc, hashlib, json, os, random
import numpy as np
import torch
from pathlib import Path
from wam.utils.config_resolvers import register_default_resolvers
from hydra.utils import instantiate
from omegaconf import OmegaConf
from wam.training.losses import frame_training_loss
from wam.model.modules.understanding.sequence_conditioning import build_frame_vlm_pack
from bowls_windows import Codec
from feature_store import FeatureStore
BASE = Path(os.environ['WAM_PRETRAIN_CHECKPOINT'])
BASESHA = 'a6bcf7a1eb2cf3d303e02faca05579cf77f4ac90863a15ff896b7e85ef884a08'

def read(p):
    return json.loads(Path(p).read_text())

def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def put(p, obj):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name(p.name + '.tmp.' + str(os.getpid()))
    if p.suffix == '.pt':
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(p)

def seed(v):
    torch.manual_seed(v)
    torch.cuda.manual_seed_all(v)
    np.random.seed(v)
    random.seed(v)

def model_init(config, checkpoint=BASE):
    seed(1008)
    register_default_resolvers()
    cfg = OmegaConf.load(config)
    mc = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    mc.load_text_encoder = False
    mc.mot_attention_backend = 'sdpa'
    mc.mot_checkpoint_mixed_attn = False
    mc.action_dit_config.use_gradient_checkpointing = False
    mc.video_dit_config.use_gradient_checkpointing = False
    model = instantiate(mc, model_dtype=torch.bfloat16, device='cuda:' + str(torch.cuda.current_device()))
    model.requires_grad_(False).eval()
    assert model.understanding_enabled and (not model.understanding.train_vlm) and model.future_delta_enabled
    assert model.understanding.adapter_state_dict() == {} and model.track_bridge is None
    if checkpoint == BASE and sha(BASE) != BASESHA:
        raise ValueError('Base checkpoint digest mismatch')
    ck = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')
    for name in ('mot', 'proprio_encoder', 'action_proprio_encoder'):
        m = getattr(model, name)
        m.load_state_dict(ck[name], strict=True)
        assert all((torch.equal(v.cpu(), ck[name][k].to(v.dtype)) for k, v in m.state_dict().items()))
    assert not ck.get('understanding') and (checkpoint != BASE or ck.get('step') == 10000)
    del ck
    model.understanding.cpu()
    model.vae.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    return model

def trainables(m):
    return {k: v for k, v in m.named_parameters() if v.requires_grad}
