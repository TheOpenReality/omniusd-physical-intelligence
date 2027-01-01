"""Inspect pinned inputs, serve an X5 policy or launch one local bowl stacking panel."""
import argparse
import asyncio
import os
from pathlib import Path
import sys

from records import PHASES, resolve, stage, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    check = commands.add_parser("verify", help="Verify paired diffusion noise without loading models")
    check.add_argument("--archive", type=Path)
    for mode in ("inspect", "fixture", "serve", "layouts", "run"):
        command = commands.add_parser(mode)
        command.add_argument("--dojo", type=Path, default=os.getenv("ROBODOJO_ROOT"))
        command.add_argument("--phase", choices=PHASES, default="main")
        if mode != "inspect":
            command.add_argument("--out", type=Path, required=True, help="New output directory")
        if mode in ("layouts", "run"):
            scenes = command.add_mutually_exclusive_group(required=True)
            scenes.add_argument("--archive", type=Path, help="Original IW-full-final.zip")
            scenes.add_argument("--layouts", type=Path, help="Local folder with numbered scene JSON files")
        if mode != "layouts":
            command.add_argument("--arm", choices=list("PABC"), default="P")
            command.add_argument("--root", type=Path, required=True, help="Directory from prepare_iw_inputs.py")
            command.add_argument("--weights", type=Path, help="Override ROOT/checkpoints")
            command.add_argument("--checkpoint", type=Path, help="Override the selected arm's checkpoint")
            command.add_argument("--stats", type=Path, help="Override ROOT/robodojo.json")
            command.add_argument("--assets", type=Path, help="Override ROOT/assets")
        if mode in ("fixture", "run", "serve"):
            command.add_argument("--text-device", type=int, help="Optional separate visible CUDA index for UMT5")
            command.add_argument("--port", type=int, default=0, help="Loopback port, 0 selects a free port")
        if mode == "fixture":
            command.add_argument("--fixture", type=Path, help="Supply a real frame instead of the synthetic smoke input")
        if mode == "run":
            command.add_argument("--sim-python", type=Path, default=os.getenv("SIMPY"))
            command.add_argument("--sim-device", type=int, required=True, help="Visible CUDA index for Isaac Sim")
    args = parser.parse_args()
    if args.mode == "verify":
        verify(args.archive)
        return
    if not args.dojo:
        parser.error("Set ROBODOJO_ROOT or pass --dojo")
    args.dojo = args.dojo.resolve(strict=True)
    if args.mode == "run" and not args.sim_python:
        parser.error("Set SIMPY or pass --sim-python")
    if args.mode != "layouts" and args.arm not in stage(args.phase)["arms"]:
        parser.error(f"The {args.phase} panel excludes {args.arm}")
    if args.mode != "inspect":
        args.out = args.out.resolve()
        if args.out.exists():
            parser.error("--out must be a new directory")
    if args.mode in ("layouts", "run"):
        from layouts import prepare
        prepare(args)
        if args.mode == "layouts":
            return
    config = resolve(args)
    print("Verified XPolicyLab, checkpoint, stats and auxiliary files for", args.arm, flush=True)
    if args.mode == "inspect":
        return
    if args.mode != "run":
        args.out.mkdir(parents=True)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DIFFSYNTH_SKIP_DOWNLOAD="true",
                      NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    sys.path[1:1] = [str(args.dojo), str(args.dojo / "XPolicyLab")]
    from adapter import load, serve
    asyncio.run(serve(args, load(args, config)))
    if args.mode == "run":
        from audit import audit
        audit(args.out, args.archive)


if __name__ == "__main__":
    main()
