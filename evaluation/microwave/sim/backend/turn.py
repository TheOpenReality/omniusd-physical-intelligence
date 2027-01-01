"""Read one blind policy request or submit one action and wait for the next request."""
import argparse
import base64
import json
import os
import sys
import time

if __package__:
    from .codex_session import inbox, publish, validate_action
else:
    from codex_session import inbox, publish, validate_action


def exchange(root, turn, action, wait, inline_images):
    closed = root / 'closed.json'
    if action is not None:
        validate_action(action)
        folder = root / f'{turn:03d}'
        if closed.exists() or not (folder / 'request.json').is_file() or (folder / 'action.json').exists():
            raise RuntimeError('No pending request at this turn')
        publish(folder / 'action.json', action)
        turn += 1
    request = root / f'{turn:03d}' / 'request.json'
    deadline = time.monotonic() + wait
    while not request.is_file():
        if closed.is_file():
            return json.loads(closed.read_text(encoding='utf-8'))
        if time.monotonic() >= deadline:
            return dict(waiting_for=turn)
        time.sleep(.08)
    packet = json.loads(request.read_text(encoding='utf-8'))
    if inline_images:
        images = []
        for name in packet['images']:
            path = request.parent / name
            mime = {'.jpg': 'image/jpeg', '.png': 'image/png'}[path.suffix]
            encoded = base64.b64encode(path.read_bytes()).decode('ascii')
            images.append(f'data:{mime};base64,{encoded}')
        packet['images'] = images
    return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('channel', help='Assigned channel ID, e.g. J01')
    parser.add_argument('turn', type=int, help='Decision number, starting at 1')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('json_action', metavar='JSON', nargs='?', help='A single JSON action')
    source.add_argument('--action', type=argparse.FileType('r', encoding='utf-8'), metavar='FILE',
                        help='Read the action from a JSON file or use - for stdin')
    parser.add_argument('--inline-images', action='store_true', help='Replace image names with data URIs')
    parser.add_argument('--wait', type=float, default=90., help='Seconds to wait for a request (default 90)')
    args = parser.parse_args()
    if os.environ.get('RUA_CHANNEL', args.channel) != args.channel:
        parser.error('Channel does not match RUA_CHANNEL')
    if args.turn < 1:
        parser.error('Turn numbers start at 1')
    action = None
    if args.action or args.json_action is not None:
        action = json.load(args.action) if args.action else json.loads(args.json_action)
        if not isinstance(action, dict):
            parser.error('Expected one JSON action object')
    packet = exchange(inbox(args.channel), args.turn, action, args.wait, args.inline_images)
    json.dump(packet, sys.stdout, ensure_ascii=False)
    print()


if __name__ == '__main__':
    main()
