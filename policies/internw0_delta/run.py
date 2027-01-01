"""InternW0-Δ training and held-out action prediction for the X5 stacking study."""
import argparse
import json
import os
import sys
from pathlib import Path

import plan


def budget():
    """Compute the deterministic window allocations without opening any datasets."""
    print("stage steps official_stack official_other synthetic_stack synthetic_pickup")
    print("S     360   2160           3600           0               0")
    official_stack = sum(plan.STACK_PER_EPOCH)
    total = 16 * 3600
    for stage, multiplier in [('A', 0), ('B', 2), ('C', 5)]:
        pickup = sum(n * multiplier // 5 for n in plan.PICKUP_PER_EPOCH)
        stack = sum((1440 - n) * multiplier // 5 for n in plan.PICKUP_PER_EPOCH)
        print(stage, 3600, official_stack - stack, total - official_stack - pickup,
              stack, pickup, sep='\t')


def predict(args):
    from paths import BOWLS
    from iw_model import model_init
    from sample_eval import sample
    from feature_store import FeatureStore

    model = model_init(args.config, args.checkpoint)
    batch = FeatureStore(root=BOWLS / 'features').batch([args.index], inference=True)
    result = sample(model, batch, v=90831 + args.index)
    print(json.dumps({'index': args.index, 'action': result.float().cpu().tolist()},
                     allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('budget', help='Show the allocation of training windows.')
    commands.add_parser('verify', help='Rebuild the four frozen training orders offline.')
    restore = commands.add_parser('restore-manifests', help='Restore only the six pinned manifests.')
    restore.add_argument('archive', type=Path)
    commands.add_parser('schedule', help='Build schedules from the six frozen manifests.')
    train = commands.add_parser('train', help='Run one four-GPU training stage.')
    train.add_argument('stage', choices=list('SABC'))
    infer = commands.add_parser('infer', help='Decode one held-out feature window.')
    infer.add_argument('--checkpoint', type=Path, required=True)
    infer.add_argument('--index', type=int, choices=range(2160, 2220),
                       metavar='2160..2219', default=2160)
    for sub in (train, infer):
        sub.add_argument('--config', type=Path, required=True,
                         help='Trusted resolved experiment YAML containing "model".')
    args = parser.parse_args()
    if args.command == 'budget':
        budget()
        return
    if not __debug__:
        parser.error('Run without -O so the original source and split checks are active.')
    if args.command == 'verify':
        plan.verify()
        return
    if not os.environ.get('THEOMNIUSD_WORKDIR'):
        parser.error('Set THEOMNIUSD_WORKDIR to the external workspace.')
    if args.command == 'restore-manifests':
        plan.restore(args.archive)
        return
    if args.command == 'schedule':
        plan.build()
        return

    from paths import FULL, UPSTREAM, WORK
    sys.path.insert(0, str(UPSTREAM / 'src'))
    os.environ.setdefault('WAM_PRETRAIN_CHECKPOINT', str(WORK / 'checkpoints/pretrain.pt'))
    if args.command == 'infer':
        predict(args)
        return

    import torch
    if torch.cuda.device_count() != 4:
        parser.error('This training recipe requires exactly four visible CUDA devices.')
    import fit_full
    from iw_model import model_init
    (FULL / 'runs').mkdir(parents=True, exist_ok=True)
    fit_full.main(model_init(args.config), args.stage)


if __name__ == '__main__':
    main()
