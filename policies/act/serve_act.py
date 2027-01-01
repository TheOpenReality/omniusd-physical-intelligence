"""Stateless ACT IPC. Inputs are robot state and RGB only. No planner or scene metadata."""
from contextlib import closing
from pathlib import Path
import argparse
import socket
import struct
import av
import numpy as np
from model_act import Transform, load, sha

def receive(connection, n):
    buf = bytearray(n)
    view = memoryview(buf)
    while view:
        count = connection.recv_into(view)
        if not count:
            raise EOFError()
        view = view[count:]
    return buf

def preprocess(pixels):
    frames = [av.VideoFrame.from_ndarray(img, format='rgb24').reformat(
        width=256, height=192, format='rgb24', interpolation='AREA').to_ndarray() for img in pixels]
    return np.stack(frames)[None]

def run(address, checkpoint, device):
    digest = sha(checkpoint)
    model, meta = load(checkpoint, device)
    assert sha(checkpoint) == digest
    transform = Transform(device)
    address.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    if address.exists():
        raise FileExistsError(address)
    with closing(socket.socket(socket.AF_UNIX)) as server:
        server.bind(str(address))
        try:
            address.chmod(0o600)
            server.listen(2)
            print('READY', digest, flush=True)
            while True:
                with closing(server.accept()[0]) as client:
                    try:
                        index = struct.unpack('!i', receive(client,4))[0]
                        if index == -1:
                            return
                        assert index == 0
                        client.sendall(bytes.fromhex(digest) + struct.pack('!I', 1))
                        while True:
                            receive(client, 8)  # fixed-size protocol field, ACT needs no noise seed
                            state = np.frombuffer(receive(client, 14 * 4), np.float32).reshape(1,14)
                            pixels = np.frombuffer(receive(client, 3*480*640*3), np.uint8).reshape(3,480,640,3)
                            assert np.isfinite(state).all()
                            actions = transform.predict(model, state, preprocess(pixels))
                            client.sendall(actions.tobytes(order='C'))
                    except (EOFError, BrokenPipeError, ConnectionResetError):
                        continue
        finally:
            address.unlink(missing_ok=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('socket', type=Path)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    args = p.parse_args()
    run(args.socket, args.checkpoint, args.device)
