"""Synchronous RTX child. Its Kit stage must not invalidate the parent's PhysX views."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

class CameraWorker:
    def __init__(self, out, links, parts):
        self.root = out/'observations'
        self.root.mkdir()
        self.count = 0
        self.links, self.parts = links, parts
        r,w = os.pipe()
        self.ack = os.fdopen(r, 'rb')
        with (out/'renderer.log').open('xb') as log:
            self.p = subprocess.Popen([sys.executable,'-B','-u',__file__,str(out),str(w)],
                                      pass_fds=(w,),stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT)
        os.close(w)

    def observe(self, snapshot, step):
        packet = dict(links=self.links,parts=self.parts,states=[x.tolist() for x in snapshot],step=step)
        self.p.stdin.write((json.dumps(packet,allow_nan=False)+'\n').encode())
        self.p.stdin.flush()
        if self.ack.read(1)!=b'1':
            raise RuntimeError('Camera process exited. See renderer.log')
        folder = self.root/f'{self.count:03}'
        self.count += 1
        info = json.loads((folder/'sensors.json').read_text())
        rgb = {name:np.asarray(Image.open(folder/(name+'.png'))) for name in info['intrinsics']}
        return rgb, info

    def close(self):
        self.p.stdin.close()
        self.ack.close()
        if self.p.wait():
            raise RuntimeError("Renderer failed. See renderer.log")


def main(out, ack):
    from runtime import launch
    from views import Cameras

    app = launch(out, cameras=True)
    cams = None
    try:
        for i,line in enumerate(sys.stdin):
            data = json.loads(line)
            if cams is None:
                cams = Cameras(app,out/'scene.usda',data['links'],data['parts'])
            rgb,info = cams.observe(*(np.array(x) for x in data['states']))
            folder = out/'observations'/f'{i:03}'
            folder.mkdir()
            (folder/'sensors.json').write_text(json.dumps(dict(info,step=data['step']),allow_nan=False))
            for name, image in rgb.items():
                Image.fromarray(image).save(folder/(name+'.png'))
            os.write(ack,b'1')
        if cams is not None:
            cams.close()
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
    app.close(skip_cleanup=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]))
