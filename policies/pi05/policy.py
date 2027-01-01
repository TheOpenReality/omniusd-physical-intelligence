"""Frozen LeRobot π0.5 Base with the X5 rank-16 LoRA adapter used in Figure 7(a)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import sentencepiece
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers.modeling_utils import no_init_weights
from transformers.models.gemma import modeling_gemma as gemma

BASE_SHA = "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f"
TOKENIZER_SHA = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
SETTINGS = dict(kind="relative", r=16, mode="both", checkpoint=False, attention="sdpa")
LOW = np.tile(np.array([-1.60, -.3, -.15, -2., -1.4, -1.65, 0.], np.float32), 2)
HIGH = np.tile(np.array([1.60, 2.9, 3., .65, 1.4, 1.65, 1.], np.float32), 2)
DELTA = np.tile(np.array([.85, 1.9, 1.9, 1.65, .8, 1.5, .5], np.float32), 2)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def origin(state):
    # Joint commands are relative to the observation. Both grippers use a fixed center.
    value = state.copy()
    value[:, 6::7] = .5
    return value[:, None, :]


def sdpa(module, query, key, value, attention_mask, scaling, dropout=0., **kwargs):
    k = gemma.repeat_kv(key, module.num_key_value_groups)
    v = gemma.repeat_kv(value, module.num_key_value_groups)
    mask = None if attention_mask is None else attention_mask[:, :, :, :k.size(2)].to(query.dtype)
    y = F.scaled_dot_product_attention(query, k, v, attn_mask=mask,
                                        dropout_p=dropout if module.training else 0., scale=scaling)
    return y.transpose(1, 2).contiguous(), None


def use_sdpa():
    if gemma.eager_attention_forward == sdpa:
        return

    class Dummy:
        num_key_value_groups = 8
        training = False

    # Check our replacement against the pinned Gemma implementation on this device.
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(892)
        q, k, v = [torch.randn((2, n, length, 256), device="cuda", dtype=torch.bfloat16)
                   for n, length in ((8, 50), (1, 224), (1, 224))]
        mask = torch.zeros((2, 1, 50, 224), device="cuda")
        mask[:, :, :, 170:184] = -2.3819763e38
        ref = gemma.eager_attention_forward(Dummy, q, k, v, mask, 1 / 16)[0]
        candidate = sdpa(Dummy, q, k, v, mask, 1 / 16)[0]
        err = (ref - candidate).float().abs()
        if err.mean() >= .0015 or err.max() > .012:
            raise RuntimeError("SDPA does not match the reference attention")
    gemma.eager_attention_forward = sdpa


class Policy:
    def __init__(self, workdir):
        model_dir = workdir / "models/pi05_base"
        weights_path = model_dir / "model.safetensors"
        tokenizer = workdir / "cache/pi05/paligemma_tokenizer.model"
        if sha(weights_path) != BASE_SHA or sha(tokenizer) != TOKENIZER_SHA:
            raise ValueError("Unexpected π0.5 Base or tokenizer checksum")
        use_sdpa()
        cfg = PreTrainedConfig.from_pretrained(model_dir, local_files_only=True)
        cfg.device = "cuda"
        cfg.dtype = "bfloat16"
        cfg.push_to_hub = False
        cfg.input_features["observation.state"].shape = (14,)
        cfg.output_features["action"].shape = (14,)
        cfg.gradient_checkpointing = False
        cfg.compile_model = False
        cfg.freeze_vision_encoder = True
        cfg.train_expert_only = False
        self.keys = list(cfg.image_features)
        if self.keys != ["observation.images.base_0_rgb", "observation.images.left_wrist_0_rgb",
                         "observation.images.right_wrist_0_rgb"]:
            raise ValueError("Unexpected π0.5 camera order")
        with no_init_weights():
            net = PI05Policy(cfg)
        model = net.model
        weights = load_file(str(weights_path), device="cpu")
        embed = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
        lm = "paligemma_with_expert.paligemma.lm_head.weight"
        if embed in model.state_dict() and embed not in weights:
            weights[embed] = weights[lm]
        model.load_state_dict(weights, strict=True)
        del weights
        pg = model.paligemma_with_expert.paligemma
        pg.tie_weights()
        if pg.lm_head.weight.data_ptr() != pg.model.language_model.embed_tokens.weight.data_ptr():
            pg.lm_head.weight = pg.model.language_model.embed_tokens.weight
        net.requires_grad_(False)
        target = (r"(.*\.(gemma_expert\.model|paligemma\.model\.language_model)"
                  r"\.layers\.\d+\.self_attn\.(q|v)_proj|model\.(action_in_proj|action_out_proj))")
        adapter = LoraConfig(r=16, lora_alpha=32, lora_dropout=0., target_modules=target,
                             init_lora_weights=True, bias="none")
        # PEFT expects a mapping while injecting. LeRobot uses its original dataclass.
        net.config = {"model_type": "pi05", "tie_word_embeddings": True}
        try:
            inject_adapter_in_model(adapter, net)
        finally:
            net.config = cfg
        self.params = {name: p for name, p in net.named_parameters() if p.requires_grad}
        targets = ["paligemma.model.language_model", "gemma_expert.model", "action_in_proj", "action_out_proj"]
        if any(".lora_" not in key for key in self.params) or any(
            not any(t in k for k in self.params) for t in targets
        ):
            raise RuntimeError("Unexpected adapter target set")
        for p in self.params.values():
            p.data = p.data.float()
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer))
        self.net = net

    def export(self, path, metadata):
        tmp = path.with_suffix(".part")
        save_file({key: p.detach().cpu().contiguous() for key, p in self.params.items()}, str(tmp),
                  metadata={"settings": json.dumps(SETTINGS), "metadata": json.dumps(metadata)})
        tmp.replace(path)

    def load(self, path):
        weights = load_file(str(path))
        if self.params.keys() != weights.keys():
            raise ValueError("Unexpected adapter keys")
        with torch.no_grad():
            for key, p in self.params.items():
                p.copy_(weights[key])

    def batch(self, state, rgb, prompts):
        obs = ((state - LOW) * 2. / (HIGH - LOW) - 1.).clip(-1., 1.)
        disc = np.digitize(np.pad(obs, ((0, 0), (0, 18))), np.linspace(-1, 1, 257)[:-1]) - 1
        tasks = [t.strip().replace("_", " ").replace("\n", " ") for t in prompts]
        inputs = [f"Task: {task}, State: {' '.join(map(str, row))};\nAction: "
                  for task, row in zip(tasks, disc, strict=True)]
        tokens = self.tokenizer.encode(inputs, add_bos=True, num_threads=1)
        ids = np.zeros((len(state), 200), dtype=np.int64)
        for row, t in zip(ids, tokens, strict=True):
            row[:len(t)] = t
        mask = np.arange(200)[None, :] < np.asarray([len(t) for t in tokens])[:, None]
        image = torch.as_tensor(rgb, device="cuda").permute(0, 1, 4, 2, 3).float() / 255.
        data = {k: image[:, i] for i, k in enumerate(self.keys)}
        data["observation.state"] = torch.as_tensor(obs, device="cuda")
        data[OBS_LANGUAGE_TOKENS] = torch.as_tensor(ids, device="cuda")
        data[OBS_LANGUAGE_ATTENTION_MASK] = torch.as_tensor(mask, device="cuda")
        return data

    def loss(self, state, rgb, actions, prompts):
        batch = self.batch(state, rgb, prompts)
        batch["action"] = torch.as_tensor((actions - origin(state)) / DELTA, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.net(batch)[0]

    @torch.inference_mode()
    def predict(self, state, rgb, prompts, noise):
        self.net.eval()
        self.net.reset()
        batch = self.batch(state, rgb, prompts)
        noise = torch.as_tensor(noise, device="cuda", dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = self.net.predict_action_chunk(batch, noise=noise, num_steps=10)
        if y.shape != (len(state), 50, 14) or not torch.isfinite(y).all():
            raise ValueError("Invalid predicted action chunk")
        return y.cpu().float().numpy() * DELTA + origin(state)
