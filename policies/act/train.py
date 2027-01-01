"""Train the matched ACT branches and select a common step by development error."""
import argparse
import contextlib
import fcntl
import json
import math
from pathlib import Path
import shutil
import time

import lerobot
import numpy as np
import torch
from safetensors import safe_open

from data_act import Episodes
from model_act import (ROOT, CAMERAS, SETTINGS, STATS, Transform, atomic, load, save,
                       sha, build, PRETRAIN_HASH)
from schedule import (SEEDS, ARMS, N, BATCH, EVERY, CANDIDATES, EVAL_HORIZON,
                      TRAIN_CFG, SAMPLING, phase_map, schedule, balanced_scores, choose)

if not __debug__:
    raise RuntimeError("ACT checks require assertions enabled")

READY = ROOT / "data/ready.json"


def initialize():
    """Start both branches at the exact same weights for this training seed."""
    with lock("initialize"):
        if INITIAL.exists():
            return
        torch.manual_seed(SEED)
        net = build(pretrained=True)
        meta = dict(settings=SETTINGS, cameras=CAMERAS, stats=sha(STATS), dataset=sha(READY),
                    seed=SEED, lerobot=lerobot.__version__, torch=str(torch.__version__),
                    pretrained_resnet18=PRETRAIN_HASH, parameters=sum(p.numel() for p in net.parameters()))
        save(net, INITIAL, meta)


def read(path):
    return json.loads(path.read_bytes())


@contextlib.contextmanager
def lock(name):
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / (name + ".lock")).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"ACT {name} already running") from e
        yield


def stop(arm=None):
    paths = [ROOT/"STOP", BASE.parent/"STOP", BASE/"STOP"]
    if arm:
        paths.append(BASE/arm/"STOP")
    for path in paths:
        if path.exists():
            raise InterruptedError(f"Stopped by {path}. Incomplete phases restart from the last finished phase.")


def configuration():
    meta, ready = checkpoint_meta(INITIAL), read(READY)
    assert meta["seed"] == SEED and meta["dataset"] == sha(READY)
    assert meta["stats"] == sha(STATS) == ready["stats_sha256"]
    assert meta["settings"] == SETTINGS and meta["cameras"] == CAMERAS
    assert ready["passed"] and ready["stats_split"] == "train"
    assert [ready["splits"][k]["episodes"] for k in ("train", "dev", "omni")] == [40, 8, 100]
    entries = {}
    for k in ("train", "dev", "omni"):
        rec = ready["splits"][k]
        path = ROOT/"data"/f"{k}.npz"
        assert sha(path) == rec["sha256"]
        with np.load(path) as z:
            assert len(z["ids"]) == rec["episodes"] and len(z["state"]) == rec["frames"]
            entries[k] = z["ids"].tolist()
    all_ids = sum(entries.values(), [])
    assert len(all_ids) == len(set(all_ids)) == 148
    sources = [Path(__file__).with_name(name) for name in
               ("train.py", "model_act.py", "schedule.py", "data_act.py")]
    return dict(passed=True, training_seed=SEED, **TRAIN_CFG, settings=SETTINGS,
                cameras=CAMERAS, sampling=SAMPLING, arms={a: [a, "target"] for a in ARMS},
                initialization_sha256=sha(INITIAL), dataset=meta["dataset"], stats=meta["stats"],
                inputs=entries, sources={p.name: sha(p) for p in sources})


def prepare():
    with lock("prepare"):
        stop()
        if PLAN.exists():
            verify()
            print("Already frozen", PLAN, sha(PLAN), flush=True)
            return
        cfg = configuration()
        phases = {}
        for label, (split, seed) in PHASES.items():
            with np.load(ROOT/"data"/f"{split}.npz") as data:
                order, labels, metadata = schedule(data["lengths"], data["action"], seed)
            path = BASE / (label + ".npz")
            tmp = path.with_suffix(".pending.npz")
            np.savez(tmp, order=order, pool=labels)
            tmp.replace(path)
            phases[label] = dict(split=split, seed=seed, order_sha256=sha(path), **metadata)
        atomic(PLAN, dict(cfg, phases=phases, pool_codes={"0":"all", "1":"startup", "2":"closing"}))
        verify()
        print("Frozen", PLAN, sha(PLAN), flush=True)


def verify():
    plan = read(PLAN)
    assert all(plan[k] == v for k, v in configuration().items())
    assert set(plan["phases"]) == set(PHASES)
    for name, (split, seed) in PHASES.items():
        path = BASE/(name+".npz")
        with np.load(ROOT/"data"/(split+".npz")) as data:
            order, labels, metrics = schedule(data["lengths"], data["action"], seed)
        assert plan["phases"][name] == dict(split=split, seed=seed, order_sha256=sha(path), **metrics)
        with np.load(path) as z:
            assert np.array_equal(z["order"], order) and np.array_equal(z["pool"], labels)
    return plan


@torch.inference_mode()
def evaluate(net, dev, trans, batch_size=32):
    """No privileged observation is provided to ACT. Mask the end of every short chunk separately."""
    net.eval()
    err = torch.zeros((len(dev), 5), dtype=torch.float64, device=trans.device)
    try:
        for start in range(0, len(dev), batch_size):
            idx = np.arange(start, min(start+batch_size, len(dev)))
            obs, rgb, a, valid = dev.read(idx)
            y = net.predict_action_chunk(trans.batch(obs, rgb))[:, :EVAL_HORIZON]
            cmd = y * trans.action_std + trans.action_mean
            cmd[..., 6::7].clamp_(0., 1.)
            raw = (cmd - torch.as_tensor(a[:, :EVAL_HORIZON], device=trans.device)).abs()
            mask = torch.as_tensor(valid[:, :EVAL_HORIZON], device=trans.device)
            for i, e in enumerate((raw/trans.action_std, raw)):
                grouped = e.reshape(len(idx), EVAL_HORIZON, 2, 7)
                err[start:start+len(idx), 2*i] = (grouped[..., :6].mean((-1, -2)) * mask).sum(1)
                err[start:start+len(idx), 2*i+1] = (grouped[..., 6].mean(-1) * mask).sum(1)
            err[start:start+len(idx), 4] = mask.sum(1)
        assert torch.isfinite(err).all()
        parts = np.add.reduceat(err.cpu().numpy(), dev.starts, axis=0)
        total = parts.sum(0)
        return dict(**balanced_scores(parts[:, 0], parts[:, 1], parts[:, 4]),
                    joint_mae_rad_20=float(total[2]/total[4]), gripper_mae_20=float(total[3]/total[4]))
    finally:
        net.train()


def checkpoint_meta(path):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return json.loads(f.metadata()["protocol"])


def phase_info(arm, number, parent, plan):
    label = plan["arms"][arm][number]
    spec = plan["phases"][label]
    return dict(arm=arm, phase=label, stage=number, split=spec["split"], seed=spec["seed"],
                parent_sha256=parent, initialization_sha256=plan["initialization_sha256"],
                order_sha256=spec["order_sha256"], design=sha(PLAN), dataset=plan["dataset"],
                settings=SETTINGS, cameras=CAMERAS, stats=plan["stats"])


def point_path(arm, step):
    return BASE/arm/("aux.safetensors" if step == N else f"step_{step}.safetensors")


def verify_checkpoint(meta, step):
    p = point_path(meta["arm"], step)
    rec = read(p.with_suffix(".json"))
    expected = dict(**meta, step=step, seen=step*BATCH)
    assert all(rec[k] == v for k, v in expected.items())
    assert rec["passed"] and rec["checkpoint"] == str(p) and rec["sha256"] == sha(p)
    assert checkpoint_meta(p) == expected
    val = rec["validation"]
    assert len(val["per_episode"]) == 8
    assert math.isclose(val["score"], float(np.mean(val["per_episode"])), abs_tol=1e-12)
    assert math.isclose(val["score"], (val["normalized_joint_mae_20"] + val["normalized_gripper_mae_20"])/2)
    return rec


def publish_weight(src, dest, digest):
    if dest.exists():
        assert sha(dest) == digest
        return
    tmp = dest.with_suffix(".copy")
    shutil.copyfile(src, tmp)
    assert sha(tmp) == digest
    tmp.replace(dest)


def log(arm, row):
    folder = BASE/arm
    x = dict(time=time.time(), arm=arm, **row)
    line = json.dumps(x, allow_nan=False)
    with (folder/"loss.jsonl").open("a") as f:
        f.write(line+"\n")
    atomic(folder/"latest.json", x)
    print(line, flush=True)


def run_phase(arm, number, parent, src, plan, dev, trans):
    stop(arm)
    meta = phase_info(arm, number, parent, plan)
    label = meta["phase"]
    dest = point_path(arm, (number+1)*N)
    if dest.with_suffix(".json").is_file():
        return verify_checkpoint(meta, (number+1)*N)
    assert sha(src) == parent
    with np.load(BASE/(label+".npz")) as file:
        order = file["order"]
    data = Episodes(meta["split"])
    net, _ = load(src, trans.device)
    net.train()
    torch.manual_seed(meta["seed"])
    optimizer = torch.optim.AdamW(net.get_optim_params(), lr=SETTINGS["optimizer_lr"],
                                  weight_decay=SETTINGS["optimizer_weight_decay"], fused=True)
    lrs = [g["lr"] for g in optimizer.param_groups]
    assert lrs == [SETTINGS["optimizer_lr"], SETTINGS["optimizer_lr_backbone"]]
    tag = dict(phase=label, stage=number, attempt=str(time.time_ns()))
    log(arm, dict(**tag, kind="start", step=number*N, initial=parent, order=meta["order_sha256"]))
    started = tick = time.monotonic()
    recent = []
    for i, batch in enumerate(order, 1):
        step = number*N+i
        if i == 1 or i % 10 == 0:
            stop(arm)
        progress = (i-plan["warmup"])/(N-plan["warmup"])
        factor = (i / plan["warmup"] if i <= plan["warmup"] else
                  plan["lr_end_factor"] + (1-plan["lr_end_factor"])*(1+math.cos(math.pi*progress))/2)
        for group, lr in zip(optimizer.param_groups, lrs, strict=True):
            group["lr"] = factor * lr
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = net(trans.batch(*data.read(batch)))
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), plan["grad_clip"], error_if_nonfinite=True)
        optimizer.step()
        recent.append((loss.item(), metrics["l1_loss"], metrics["kld_loss"], grad.item()))
        if i in (1, 10) or i % 50 == 0:
            means = np.mean(recent, axis=0)
            log(arm, dict(**tag, kind="train", phase_step=i, step=step, seen=step*BATCH,
                          lr=lrs[0]*factor, loss=means[0], l1=means[1], kl=means[2], grad_norm=means[3],
                          mean_over=len(recent), sec_per_step=(time.monotonic()-tick)/len(recent),
                          peak_gb=torch.cuda.max_memory_allocated()/1e9))
            recent.clear()
            tick = time.monotonic()
        if i % EVERY == 0:
            stop(arm)
            val = evaluate(net, dev, trans)
            log(arm, dict(**tag, kind="validation", phase_step=i, step=step, seen=step*BATCH, **val))
            if number == 1 or i == N:
                p = point_path(arm, step)
                proof = dict(**meta, step=step, seen=step*BATCH)
                digest = save(net, p, proof)
                assert checkpoint_meta(p) == proof
                if i == N:
                    # Re-open both phase boundaries. There is no further training in this phase.
                    restored, original = load(p, "cpu")
                    assert original == proof
                    cpu = restored.state_dict()
                    for k, v in net.state_dict().items():
                        assert torch.equal(v.cpu(), cpu[k]), k
                    del restored, cpu
                rec = dict(**proof, passed=True, sha256=digest, checkpoint=str(p), validation=val,
                           elapsed_s=time.monotonic()-started, attempt=tag["attempt"])
                atomic(p.with_suffix(".json"), rec)
            tick = time.monotonic()
    return verify_checkpoint(meta, (number+1)*N)


def train(arm):
    plan = verify()
    with lock(arm):
        stop(arm)
        folder = BASE/arm
        folder.mkdir(exist_ok=True)
        if (folder/"complete.json").exists():
            completed(arm, plan)
            print("Already completed", arm, flush=True)
            return
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expose one GPU for each process"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dev = Episodes("dev")
        x = Transform("cuda")
        aux = run_phase(arm, 0, plan["initialization_sha256"], INITIAL, plan, dev, x)
        last = run_phase(arm, 1, aux["sha256"], point_path(arm, N), plan, dev, x)
        stop(arm)
        final = folder/"final.safetensors"
        publish_weight(point_path(arm, 2*N), final, last["sha256"])
        recs = candidates(arm, plan)
        atomic(folder/"complete.json", dict(last, complete=True, checkpoint=str(final),
            snapshots={str(step): sha(Path(rec["checkpoint"]).with_suffix(".json"))
                       for step, rec in recs.items()}))
        print("Complete", arm, last["step"], last["sha256"], flush=True)


def candidates(arm, plan):
    aux = verify_checkpoint(phase_info(arm, 0, plan["initialization_sha256"], plan), N)
    meta = phase_info(arm, 1, aux["sha256"], plan)
    recs = {step: verify_checkpoint(meta, step) for step in CANDIDATES}
    assert len({rec["attempt"] for rec in recs.values()}) == 1
    return recs


def completed(arm, plan):
    folder = BASE/arm
    final = read(folder/"complete.json")
    assert final["passed"] and final["complete"] and final["arm"] == arm
    recs = candidates(arm, plan)
    for step in CANDIDATES:
        assert sha(point_path(arm, step).with_suffix(".json")) == final["snapshots"][str(step)]
    assert final["sha256"] == sha(folder/"final.safetensors") == recs[2*N]["sha256"]
    return recs


def select():
    with lock("select"), lock("repeat"), lock("omni100"):
        stop()
        plan = verify()
        all_recs = {arm: completed(arm, plan) for arm in ARMS}
        scores = {arm: {step: rec["validation"]["score"] for step, rec in recs.items()}
                  for arm, recs in all_recs.items()}
        step, means = choose(scores)
        selected = {}
        for arm in ARMS:
            rec = all_recs[arm][step]
            target = BASE/arm/"selected.safetensors"
            publish_weight(Path(rec["checkpoint"]), target, rec["sha256"])
            model, meta = load(target, "cpu")
            assert meta["arm"] == arm and meta["step"] == step
            del model
            selected[arm] = dict(rec, checkpoint=str(target), source=rec["checkpoint"])
        for key in ("step", "seen", "seed", "order_sha256", "initialization_sha256", "stats"):
            assert selected["repeat"][key] == selected["omni100"][key]
        result = dict(passed=True, complete=True, step=step, seen=step*BATCH,
                      design=sha(PLAN), score=means[step], scores=scores, means=means,
                      selection=plan["selection"], metric=plan["metric"], arms=selected)
        atomic(BASE/"selected.json", result)
        print("Selected", step, means[step], BASE/"selected.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", *ARMS, "select"])
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    SEED = args.seed
    BASE = ROOT / "runs" / str(SEED)
    PLAN = BASE / "frozen.json"
    INITIAL = BASE / "initial.safetensors"
    PHASES = phase_map(SEED)
    torch.set_num_threads(2)
    if args.command == "prepare":
        initialize()
        prepare()
    elif args.command == "select":
        select()
    else:
        train(args.command)
