"""Per-environment instruction, observation, noise and control adapter for ARX X5."""
import hashlib
import json

import av
import numpy as np

KEYS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
STRIDE = 10
IS_JOINT = np.arange(14) % 7 != 6
LIMITS = np.where(IS_JOINT, .155, .20)


def resize(image):
    rgb = np.ascontiguousarray(image[:, :, :3])
    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
    return frame.reformat(width=256, height=192, format="rgb24", interpolation="AREA").to_ndarray()


def commands(prediction, previous):
    out = []
    for row in prediction[:STRIDE]:
        desired = row.copy()
        desired[~IS_JOINT] = np.clip(desired[~IS_JOINT], 0, 1)
        desired[[5, 12]] = np.clip(desired[[5, 12]], -3.14, 3.14)
        previous = (previous + np.clip(desired - previous, -LIMITS, LIMITS)).astype("f")
        out.append(previous)
    return np.asarray(out)


class Adapter:
    def __init__(self, model, seed):
        from XPolicyLab.utils import process_data

        self.process = process_data
        self.dims = process_data.get_robot_action_dim_info("arx_x5")
        self.model = model
        self.seed = seed
        self.episodes = -1
        self.reset()

    def reset(self):
        self.cache = {}
        self.previous = {}
        self.counter = {}
        self.episodes += 1

    def update_obs_batch(self, batch):
        for obs in batch:
            self.cache[int(obs["env_idx"])] = obs

    def get_action_batch(self, indices):
        indices = [int(i) for i in indices]
        rows = [self.cache[i] for i in indices]
        state = np.asarray([self.process.pack_robot_state(obs, "joint", self.dims) for obs in rows],
                           dtype="f")
        prompts = [obs["instruction"] for obs in rows]
        if any(not text.strip() or "<target>" in text for text in prompts):
            raise ValueError("Missing target instruction")
        images = np.array([[resize(obs["vision"][k]["color"]) for k in KEYS] for obs in rows])
        noise = []
        for i in indices:
            if i not in self.previous:
                self.previous[i] = np.zeros(14, dtype="f")
                self.previous[i][6::7] = 1.
            pos = self.counter.get(i, 0)
            self.counter[i] = pos + STRIDE
            seed = np.random.SeedSequence([self.seed, self.episodes, i, pos])
            noise.append(np.random.default_rng(seed).standard_normal((50, 32), dtype="f"))
        noise = np.array(noise)
        samples = []
        for j in range(0, len(rows), 4):
            s = slice(j, j + 4)
            samples.extend(self.model.predict(state[s], images[s], prompts[s], noise[s]))
        outputs = []
        for i, prediction in zip(indices, samples, strict=True):
            chunk = commands(prediction, self.previous[i])
            if chunk.shape != (STRIDE, 14) or not np.isfinite(chunk).all():
                raise ValueError("Invalid X5 command")
            self.previous[i] = chunk[-1].copy()
            outputs.append(self.process.unpack_robot_state(chunk, "joint", self.dims))
        trace = [dict(env=i, step=self.counter[i] - STRIDE,
                      instruction=hashlib.sha256(prompt.encode()).hexdigest(),
                      noise=hashlib.sha256(z.tobytes()).hexdigest())
                 for i, prompt, z in zip(indices, prompts, noise, strict=True)]
        print("PREDICT", json.dumps(dict(batch=self.episodes, items=trace)), flush=True)
        return outputs
