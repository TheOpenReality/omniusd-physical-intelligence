"""Train one common or continuation X5 adapter. See README.md for the two stages."""
import argparse
import json
import math
import os
from datetime import timedelta
from pathlib import Path

import numpy as np

from frames import BOUNDARY, Frames, RUNS, SPEC, schedule


def learning_rate(step, common):
    warm, total, peak, initial = (200, 9898, 1e-4, 0.) if common else (100, 2000, 3e-5, 1e-5)
    if step <= warm:
        return initial + (peak - initial) * step / warm
    fraction = (step - warm) / (total - warm)
    return 1e-5 + (peak - 1e-5) * (1 + math.cos(math.pi * fraction)) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RUNS)
    parser.add_argument("--x5", type=Path, help="Root of the indexed X5 10k snapshot")
    parser.add_argument("--parent", type=Path, help="Common LoRA for a continuation")
    parser.add_argument("--out", type=Path, help="New run directory")
    parser.add_argument("--micro", type=int, choices=(4, 8), default=8)
    parser.add_argument("--plan-only", action="store_true", help="Verify indices without GPUs or datasets")
    args = parser.parse_args()

    common = args.run == "common"
    seed = 812 if common else int(args.run.rsplit("_s", 1)[1])
    order = schedule(args.run).reshape(-1, 32)
    count = int((order >= BOUNDARY).sum())
    if args.plan_only:
        print(args.run, "seed", seed, "steps", len(order), "batch 32, X5 windows", count)
        return
    if common and args.parent:
        parser.error("common starts from the frozen base without a parent adapter")
    if count and not args.x5:
        parser.error("mixed runs require --x5")

    work = Path(os.environ["THEOMNIUSD_WORKDIR"])
    root = work / "outputs/pi05"
    out = args.out or root / args.run
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if 32 % (args.micro * world):
        parser.error("world size times microbatch size must divide 32")
    device = int(os.environ.get("LOCAL_RANK", 0))
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[device]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    import torch
    import torch.distributed as dist
    from safetensors import safe_open
    from policy import BASE_SHA, SETTINGS, Policy, sha

    torch.cuda.set_device(0)
    if world > 1:
        dist.init_process_group("gloo", timeout=timedelta(minutes=60))
    data = Frames(work / "cache/pi05/official", args.x5 if count else None)
    torch.manual_seed(seed)
    model = Policy(work)
    metadata = dict(seed=seed, train="dojo_common" if common else args.run, base=BASE_SHA,
                    dataset_revision="7289160159f99f9a65d3dc56921b053e14676326",
                    world=world, micro=args.micro, batch=32,
                    order_sha256=SPEC["common_order_sha256"] if common else SPEC["runs"][args.run]["order_sha256"])
    if not common:
        parent = args.parent or root / "common/iter_09898.safetensors"
        with safe_open(str(parent), framework="pt") as file:
            info = file.metadata()
            prior = json.loads(info["metadata"])
        if (prior["train"], prior["base"], prior["step"], json.loads(info["settings"])) != (
            "dojo_common", BASE_SHA, 9898, SETTINGS
        ):
            raise ValueError("Expected the common step-9898 LoRA")
        metadata["parent_sha256"] = sha(parent)
        model.load(parent)

    params = list(model.params.values())
    optimizer = torch.optim.AdamW(params, lr=learning_rate(1, common), betas=(.9, .95),
                                  weight_decay=.01, eps=1e-8, fused=True)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        (out / "recipe.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if world > 1:
        dist.barrier()
    model.net.train()
    for step, slots in enumerate(order, 1):
        local = slots.reshape(world, -1)[rank]
        optimizer.zero_grad(set_to_none=True)
        lr = learning_rate(step, common)
        optimizer.param_groups[0]["lr"] = lr
        torch.manual_seed(seed + step * 32 + rank)
        total = torch.zeros(1, device="cuda")
        for block in np.split(local, len(local) // args.micro):
            loss = model.loss(*data.read(block)) * (args.micro / len(local))
            loss.backward()
            total += loss.detach().float()

        # Gloo CPU reductions mirror the original four-worker implementation.
        if world > 1:
            if step == 1:
                mask = torch.tensor([int(p.grad is not None) for p in params])
                dist.all_reduce(mask)
                if not ((mask == 0) | (mask == world)).all():
                    raise RuntimeError("Adapter gradient sets differ across workers")
            gradients = [p.grad for p in params if p.grad is not None]
            flat = torch.nn.utils.parameters_to_vector(gradients).cpu()
            dist.all_reduce(flat)
            torch.nn.utils.vector_to_parameters(flat.cuda().div_(world), gradients)
            total = total.cpu()
            dist.all_reduce(total)
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        if rank == 0 and (step == 1 or step % 20 == 0 or step == len(order)):
            print(json.dumps(dict(step=step, loss=total.item() / world, lr=lr, grad_norm=norm.item())),
                  flush=True)
        if step % 500 == 0 or step == len(order):
            if rank == 0:
                model.export(out / f"iter_{step:05d}.safetensors", dict(metadata, step=step))
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
