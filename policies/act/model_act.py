"""LeRobot ACT with shared observation preprocessing and YCB training-set statistics."""
from pathlib import Path
import hashlib, json, os
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.modeling_act import ACTConfig, ACTPolicy

ROOT = Path(os.environ['AO'])
STATS = ROOT / 'data/stats.npz'
PRETRAIN = Path(os.environ['TORCH_HOME']) / 'hub/checkpoints/resnet18-f37072fd.pth'
PRETRAIN_HASH = 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
CAMERAS = ['observation.images.' + k for k in ('high', 'left_wrist', 'right_wrist')]
HORIZON, STRIDE = 50, 10
SETTINGS = dict(chunk_size=HORIZON, n_action_steps=STRIDE, use_vae=True,
                kl_weight=10.0, optimizer_lr=5e-5, optimizer_lr_backbone=1e-5,
                optimizer_weight_decay=1e-4, push_to_hub=False)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def atomic(path, d):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def build(pretrained=False):
    if pretrained:
        assert sha(PRETRAIN) == PRETRAIN_HASH
    inputs = {'observation.state': PolicyFeature(FeatureType.STATE, (14,))}
    inputs.update({k: PolicyFeature(FeatureType.VISUAL, (3, 192, 256)) for k in CAMERAS})
    config = ACTConfig(device='cpu', input_features=inputs,
                       output_features={'action': PolicyFeature(FeatureType.ACTION, (14,))},
                       pretrained_backbone_weights='ResNet18_Weights.IMAGENET1K_V1' if pretrained else None,
                       **SETTINGS)
    assert list(config.image_features) == CAMERAS
    return ACTPolicy(config)

def save(policy, path, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pending')
    tensors = {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}
    save_file(tensors, str(tmp), metadata={'protocol': json.dumps(meta, sort_keys=True)})
    tmp.replace(path)
    return sha(path)

def load(path, device):
    with safe_open(str(path), framework='pt') as f:
        meta = json.loads(f.metadata()['protocol'])
    assert meta['settings'] == SETTINGS and meta['cameras'] == CAMERAS and meta['stats'] == sha(STATS)
    model = build()
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.to(device).eval(), meta

class Transform:
    def __init__(self, device, stats=STATS):
        self.device = torch.device(device)
        def tensor(a):
            return torch.as_tensor(a, dtype=torch.float32, device=self.device)
        with np.load(stats, allow_pickle=False) as f:
            for field in ('state_mean', 'state_std', 'action_mean', 'action_std'):
                a = f[field]
                assert a.shape == (14,) and np.isfinite(a).all()
                if field.endswith('std'):
                    assert a.min() > 0
                setattr(self, field, tensor(a))
        self.mean = tensor([0.485, 0.456, 0.406])
        self.std = tensor([0.229, 0.224, 0.225])

    def batch(self, state, rgb, actions=None, valid=None):
        assert state.ndim == 2 and state.shape[1] == 14
        assert rgb.shape == (len(state), 3, 192, 256, 3) and rgb.dtype == np.uint8
        obs = torch.as_tensor(state, device=self.device, dtype=torch.float32)
        x = torch.as_tensor(rgb, device=self.device).float().div_(255.)
        x.sub_(self.mean).div_(self.std)
        inputs = {'observation.state': (obs - self.state_mean) / self.state_std}
        for i, key in enumerate(CAMERAS):
            inputs[key] = x[:, i].permute(0, 3, 1, 2)
        if actions is not None:
            assert actions.shape == (len(state), HORIZON, 14) and valid.shape == actions.shape[:2]
            y = torch.as_tensor(actions, device=self.device, dtype=torch.float32)
            inputs['action'] = (y - self.action_mean) / self.action_std
            inputs['action_is_pad'] = ~torch.as_tensor(valid, device=self.device, dtype=torch.bool)
        return inputs

    @torch.inference_mode()
    def predict(self, net, state, rgb):
        assert not net.training
        pred = net.predict_action_chunk(self.batch(state, rgb))
        cmds = pred * self.action_std + self.action_mean
        assert cmds.shape == (len(state), HORIZON, 14) and torch.isfinite(cmds).all()
        cmds[..., 6::7].clamp_(0, 1)
        return cmds.cpu().numpy().astype(np.float32, copy=False)
