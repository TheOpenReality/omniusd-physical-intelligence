"""Canonical RoboDojo 14-D ↔ 80-D state/action mapping used in Figure 7(c)."""
import hashlib
import json
import torch
from paths import UPSTREAM as WAM

CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
DIMS = [0, 1, 2, 3, 4, 5, 16, 40, 41, 42, 43, 44, 45, 56]
TASK = 'Stack the three bowls together.'
PROMPT = "A video recorded from a robot's point of view executing the following instruction: " + TASK



def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, checksum=None):
    raw = path.read_bytes()
    if checksum is not None:
        require(hashlib.sha256(raw).hexdigest() == checksum, f'Changed input {path}')
    return json.loads(raw)


class Codec:
    def __init__(self):
        stats = read(WAM / 'assets/stats/robodojo.json',
                     '5e1ebd20f92c3e11e8611901814868571032528213beb82b80a4c0af590c2910')
        self.norm = {}
        for k in ['action', 'state']:
            st = stats[k]['default']
            mean = torch.tensor(st['global_mean'], dtype=torch.float32)
            den = torch.tensor(st['global_std'], dtype=torch.float32) + 1e-8
            self.norm[k] = (1. / den, -mean / den)
        self.pad = torch.ones(80, dtype=torch.bool)
        self.pad[DIMS] = False

    def encode(self, x, field='action'):
        scale, bias = self.norm[field]
        out = x.new_zeros((*x.shape[:-1], 80))
        out[..., DIMS] = (x * scale.to(x) + bias.to(x)).clamp(-5., 5.)
        return out

    def decode(self, x, field='action'):
        scale, bias = self.norm[field]
        return (x[..., DIMS] - bias.to(x)) / scale.to(x)


