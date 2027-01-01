"""InternW0-delta reconstruction for the local X5 RoboDojo stacking protocol."""
import asyncio
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from XPolicyLab.policy.InternW0_delta import model as upstream
from XPolicyLab.utils.process_data import (get_robot_action_dim_info, pack_robot_state,
                                          unpack_robot_state, encode_image_bit)
from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from client_server.ws.model_client import WsModelClient

from records import EVIDENCE, INSTRUCTION, PROTOCOL, TASK, noise, save_json, sha, stage

DIMS = get_robot_action_dim_info("arx_x5")
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def append(path, obj):
    with path.open("a") as f:
        f.write(json.dumps(obj, allow_nan=False) + "\n")


def fixture(path):
    if path:
        with np.load(path) as data:
            images = [data[name] for name in ("high", "left_wrist", "right_wrist")]
            state = data["state"]
            if str(data["task"]) != INSTRUCTION:
                raise ValueError("Expected X5 bowl stacking")
    else:
        images = [np.full((480, 640, 3), shade, np.uint8) for shade in (64, 128, 192)]
        state = np.zeros(14, np.float32)
    return dict(env_idx=0, instruction=INSTRUCTION,
                state=unpack_robot_state(state, "joint", DIMS),
                vision={key: {"color": encode_image_bit(rgb)}
                        for key, rgb in zip(CAMERAS, images, strict=True)})


def place_text_encoder(index):
    """Route UMT5 at WAM import time, without modifying the upstream checkout."""
    target = torch.device("cuda", index)
    activate = upstream._activate_runtime

    class FrozenTextEncoder(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder
            self.dim = encoder.dim

        def _apply(self, fn, recurse=True):
            # Preserve this frozen module's placement when WAM moves all children.
            return self

        def forward(self, ids, mask):
            return self.encoder(ids.to(target), mask.to(target)).to(ids.device)

    def activate_split(root):
        activate(root)
        from wam.model.backbones.wan22.helpers import loader
        load_model = loader._load_registered_model

        def split(path, model_name, **options):
            if model_name != "wan_video_text_encoder":
                return load_model(path, model_name, **options)
            options["device"] = str(target)
            return FrozenTextEncoder(load_model(path, model_name, **options))

        loader._load_registered_model = split

    upstream._activate_runtime = activate_split


def check_tensors(runtime, receipt):
    """Reject a partial load even if the upstream compatibility loader proceeds."""
    source = torch.load(runtime.checkpoint_path, weights_only=True, map_location="cpu", mmap=True)
    if source["step"] != receipt["checkpoint_step"] or source.get("understanding"):
        raise ValueError("Unexpected step or understanding weights")
    slots = (~runtime.action_dim_is_pad.bool()).nonzero().flatten().tolist()
    if slots != receipt["state_action_slots"]:
        raise ValueError(f"Wrong action slots {slots}")
    counts = {}
    for name in ("mot", "proprio_encoder", "action_proprio_encoder"):
        values = getattr(runtime.model, name).state_dict()
        state = source[name]
        if state.keys() != values.keys() or len(values) != receipt["tensor_counts"][name]:
            raise ValueError(f"Incomplete {name} loading")
        for key, tensor in state.items():
            current = values[key].detach().cpu()
            if not torch.equal(current, tensor.to(current.dtype)):
                raise ValueError(f"Weight value mismatch {name}.{key}")
        counts[name] = len(values)
    return counts


class PairedPolicy(upstream.Model):
    """One memory stream per slot. Enforce the frozen diffusion seed per decision."""
    def __init__(self, config, stage, dest):
        super().__init__(config)
        self.stage, self.dest = stage, dest
        self.reset_id = 0
        self.calls = {}
        if (not self.session.use_memory or self.session.memory_video_anchor_frames != 1
                or self.session.memory_video_recent_frames != 1):
            raise ValueError("Expected one initial and one 32-step-recent observation")

        # Keep the original 32 steps before the upstream session queues ten for execution.
        class TraceSession(self.session_factory.func):
            def _infer_action_chunk(self, observation, instruction):
                chunk, normalized = super()._infer_action_chunk(observation, instruction)
                self.full_chunk = np.array(chunk, dtype=np.float32, copy=True)
                return chunk, normalized

        factory = self.session_factory
        self.session_factory = lambda: TraceSession(*factory.args, **factory.keywords)

    def reset(self):
        super().reset()
        # RoboDojo calls reset once in eval_env, then again in deploy.eval_one_episode_batch.
        self.reset_id += 1
        self.calls.clear()

    def update_obs_batch(self, obs_list):
        if self.reset_id not in self.stage["reset_ids"]:
            raise ValueError(f"Unexpected reset {self.reset_id}")
        super().update_obs_batch(obs_list)
        for slot in self.env_order:
            obs, task = self.env_obs[slot]
            tick = self.env_sessions[slot].step_count
            if task != INSTRUCTION or not 0 <= slot < 5 or tick >= 800:
                raise ValueError(f"Invalid task/slot/tick: {task}, {slot}, {tick}")
            state = obs["joint_action"]["vector"]
            cameras = obs["observation"]
            rgb = np.stack([cameras[k]["rgb"] for k in ("head_camera", "left_camera", "right_camera")])
            if rgb.shape != (3, 480, 640, 3):
                raise ValueError(f"Unexpected camera input {rgb.shape}")
            append(self.dest / "history.jsonl", dict(reset=self.reset_id, slot=slot, tick=tick,
                   state=state.tolist(), rgb_sha256=hashlib.sha256(rgb).hexdigest()))

    @torch.no_grad()
    def get_action_batch(self, env_idx_list=None):
        order = self.env_order if env_idx_list is None else list(map(int, env_idx_list))
        if order != self.env_order:
            raise ValueError("Expected the active slots from the current observation")
        result = []
        for slot in order:
            session = self.env_sessions[slot]
            call = self.calls.get(slot, 0)
            tick = 10 * call
            if session.step_count != tick or session.pending_model_actions:
                raise ValueError("Replan before ten commands were acknowledged")
            session.seed = noise(self.stage["seed"], self.reset_id, slot, call)
            obs, task = self.env_obs[slot]
            commands = self._predict(session, obs, task)
            chunk = session.full_chunk
            if len(commands) != 10 or chunk.shape != (32, 14) or not np.isfinite(chunk).all():
                raise ValueError("Invalid 32-step policy prediction")
            key = f"{self.reset_id}_{slot}_{call}"
            save_rgb = call % 20 == 0
            if save_rgb:
                recording = self.dest / "frames"
                recording.mkdir(exist_ok=True)
                images = obs["observation"]
                rgb = np.stack([images[k]["rgb"] for k in ("head_camera", "left_camera", "right_camera")])
                with (recording / f"{key}.npy").open("xb") as f:
                    np.save(f, rgb)
            append(self.dest / "policy.jsonl", dict(key=key, env=slot, call=call, tick=tick,
                   seed=session.seed, task=task, anchor_tick=0, recent_tick=max(0, tick-32),
                   recent_padding=tick < 32, state=obs["joint_action"]["vector"].tolist(),
                   chunk=chunk.tolist(), rgb_saved=save_rgb))
            self.calls[slot] = call + 1
            result.append(commands)
        return result


def load(args, config):
    cfg = stage(args.phase)
    receipt = dict(PROTOCOL, checkpoint_step=9090 if args.arm == "P" else 3600,
                   sha256=EVIDENCE["checkpoint_sha256"][args.arm])
    config.update(action_type="joint", env_cfg_type="arx_x5", action_horizon=32, replan_steps=10,
                  action_hz=25, num_inference_steps=10, rand_device="cpu",
                  mixed_precision="bf16", allow_dummy_policy=False, device="cuda")
    if args.text_device is not None:
        place_text_encoder(args.text_device)
    start = time.monotonic()
    policy = PairedPolicy(config, cfg, args.out / "policy")
    if Path(policy.runtime.checkpoint_path) != Path(config["checkpoint_path"]):
        raise ValueError("Unexpected checkpoint path resolved by XPolicyLab")
    policy.runtime.model.eval().requires_grad_(False)
    counts = check_tensors(policy.runtime, receipt)
    policy.dest.mkdir()
    details = dict(mode=args.mode, task=TASK, variant=args.arm, sha256=receipt["sha256"],
                   step=receipt["checkpoint_step"], tensor_counts=counts, seed=cfg["seed"],
                   yaml_sha256=sha(Path(config["train_config_path"])), stats_sha256=PROTOCOL["stats_sha256"],
                   torch_version=torch.__version__, load_seconds=time.monotonic()-start,
                   text_device=args.text_device, status="reconstructed")
    save_json(policy.dest / "loaded.json", details)
    print("Loaded full checkpoint", details["variant"], counts, flush=True)
    return policy


def request(url, path):
    client = WsModelClient(url=url, evaluation_id="fixture", trial_id="observation",
                           request_timeout_s=900)
    try:
        for _ in range(2):
            client.call(func_name="reset")
        client.call(func_name="update_obs_batch", obs=[fixture(path)])
        result = client.call(func_name="get_action_batch", obs=[0])[0]
    finally:
        client.close()
    controls = np.stack([pack_robot_state({"state": step}, "joint", DIMS) for step in result])
    if controls.shape != (10, 14) or not np.isfinite(controls).all():
        raise ValueError("Invalid X5 commands")
    return controls


async def serve(args, policy):
    server = PolicyServer(policy, PolicyServerConfig(host="127.0.0.1", port=args.port))
    await server.start()
    try:
        print("Ready", server.url, flush=True)
        if args.mode == "serve":
            await asyncio.Event().wait()
        elif args.mode == "run":
            from simulator import run
            await run(args, server.url)
        else:
            t = time.monotonic()
            actions = await asyncio.to_thread(request, server.url, args.fixture)
            first = np.array(policy.env_sessions[0].full_chunk[:10])
            first[:, [6, 13]] = np.clip(first[:, [6, 13]], 0., 1.)
            np.testing.assert_array_equal(actions, first)
            report = dict(fixture_sha256=sha(args.fixture) if args.fixture else None,
                          prediction=[32, 14], actions=list(actions.shape),
                          seconds=time.monotonic()-t, gpu_peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                          closed_loop=False, observation="supplied NPZ" if args.fixture else "synthetic")
            save_json(args.out / "fixture.json", report)
            print(json.dumps(report, indent=2))
    finally:
        await server.stop()
