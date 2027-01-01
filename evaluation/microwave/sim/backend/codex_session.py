"""Pass one observation and one robot action per turn through a fresh local inbox."""
import base64
import json
import os
from pathlib import Path
import time


def inbox(channel):
    if not channel.isalnum():
        raise ValueError('Expected an alphanumeric channel ID')
    return Path(os.environ['RUA_WORK']) / 'channels' / channel / 'inbox'


def publish(path, data):
    """Make the complete JSON document visible once, never replacing an existing turn."""
    payload = json.dumps(data, allow_nan=False, ensure_ascii=False)
    tmp = path.with_suffix('.pending')
    with tmp.open('x', encoding='utf-8') as f:
        f.write(payload + '\n')
    try:
        path.hardlink_to(tmp)
    finally:
        tmp.unlink()


def validate_action(action):
    if action['name'] not in ('move_eef', 'finish') or not isinstance(action['arguments'], dict):
        raise ValueError('Expected one move_eef or finish call with an arguments object')


def request_packet(folder, turn, messages, tools):
    text, images = [], []
    for message in messages:
        role = message['role']
        if role == 'assistant':
            continue
        content = message.get('content')
        if isinstance(content, str):
            text.append(role + '\n' + content)
            continue
        for part in content or []:
            if part['type'] == 'text':
                text.append(part['text'])
            elif part['type'] == 'image_url':
                prefix, encoded = part['image_url']['url'].split(',', 1)
                ext = {'data:image/jpeg;base64': 'jpg', 'data:image/png;base64': 'png'}[prefix]
                image = folder / f'view{len(images)}.{ext}'
                image.write_bytes(base64.b64decode(encoded, validate=True))
                images.append(image.name)
                text.append(f'[Image {len(images)}]')
            else:
                raise ValueError('Unknown sensor format')
    if turn == 1:
        text.append('Tools\n' + json.dumps(tools, ensure_ascii=False))
    return dict(turn=turn, prompt='\n'.join(text), images=images)


class Client:
    transport = 'file_session'
    native = transfer = True

    def __init__(self, trial, out):
        self.trial = trial
        self.out = Path(out)
        self.autonomous = ''
        self.model = os.environ.get('RUA_MODEL', 'external')
        self.effort = os.environ.get('RUA_EFFORT', 'unspecified')
        self.root = inbox(os.environ['RUA_CHANNEL'])
        self.root.mkdir(parents=True, exist_ok=False)
        self.calls = self.previous = 0

    def complete(self, messages, tools):
        if self.calls >= 60:
            raise RuntimeError('Decision budget exceeded')
        self.calls += 1
        folder = self.root / f'{self.calls:03d}'
        folder.mkdir()
        # The external session retains earlier turns. Send only new feedback and observations.
        request = request_packet(folder, self.calls, messages[self.previous:], tools)
        self.previous = len(messages)
        before = time.monotonic()
        publish(folder / 'request.json', request)
        print('Waiting for action', self.calls, 'images', len(request['images']), flush=True)
        action_path = folder / 'action.json'
        while not action_path.is_file():
            if time.monotonic() - before > 3600:
                raise TimeoutError('No decision within one hour')
            time.sleep(.08)
        action = json.loads(action_path.read_text(encoding='utf-8'))
        validate_action(action)
        ident = f'codex-{self.calls:03d}'
        fn = dict(name=action['name'], arguments=json.dumps(action['arguments'], allow_nan=False))
        call = dict(id=ident, type='function', function=fn)
        record = dict(turn=self.calls, elapsed_s=time.monotonic() - before,
                      action=action, images=len(request['images']))
        with (self.out / 'codex_actions.jsonl').open('a') as f:
            f.write(json.dumps(record, allow_nan=False) + '\n')
        message = dict(role='assistant', content=None, tool_calls=[call])
        return dict(id=ident, model=self.model, choices=[dict(message=message)], usage={})

    def close(self):
        publish(self.root / 'closed.json', dict(closed=True, decisions=self.calls))
