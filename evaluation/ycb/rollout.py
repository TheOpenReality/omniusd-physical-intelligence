"""Receding-horizon evaluation. The genuine YCB test path never reads the planner's actions."""
from pathlib import Path
import json,os,hashlib,socket,struct,runpy
import numpy as np
OUT=Path(os.environ['OUT'])
GEN=Path(os.environ['GEN'])
ARMS=np.arange(14)%7!=6
def read_exact(s,n):
    buf=bytearray(n)
    v=memoryview(buf)
    while v:
        count=s.recv_into(v)
        if not count:raise EOFError()
        v=v[count:]
    return buf
class Control:
 def __init__(self,studio,matrices,req,sock,noise_seed):
    self.studio=studio;self.matrices=matrices;self.sock=sock
    self.stride=req.get('stride',10);self.blend=req.get('blend',0.)
    self.frames=[];self.states=[];self.pred=[];self.rgb=[];self.noises=[]
    self.pixels=[]
    self.masks=[]
    self.previous=np.zeros(14,dtype=np.float32);self.previous[6::7]=1.
    self.noise_seed=noise_seed;self.clips=0
    self.upper=np.array(req['upper']*2)
 def setup(self,info,names,paths):
    self.studio.frame_stamps=[]
    self.new=self.studio.setup(dict(name=info['name'],seed=info['seed']),names,paths)
 def command(self,f,obs,links,item):
    s=self.studio
    s.pose(self.matrices(links),self.matrices(item))
    if not f:
        for _ in range(20 if self.new else 4):s.capture(False)
        import omni.usd
        for _ in range(240):
            if not omni.usd.get_context().get_stage_loading_status()[2]:break
            s.capture(False)
        for _ in range(4):s.capture(False)
    pix=s.capture()
    # Logged only on the simulator. No segmentation data enters the socket.
    self.masks.append([self.mask_metrics(ann) for ann in s.seg])
    self.frames.append(f);self.states.append(obs.copy())
    self.rgb.append(pix[:,::3,::3].copy())
    n=self.noise_seed+f
    self.noises.append(n)
    payload=pix.tobytes()
    self.pixels.append(payload)
    self.sock.sendall(struct.pack('!Q',n)+obs.tobytes()+payload)
    chunk=np.frombuffer(read_exact(self.sock,50*14*4),np.float32).reshape(50,14).copy()
    if not np.isfinite(chunk).all():raise ValueError('nonfinite output')
    self.pred.append(chunk)
    out=[]
    for i in range(self.stride):
        if self.blend>0:
            index=np.arange(len(self.pred)-1,-1,-1)*self.stride+i
            recent=np.flatnonzero(index<50)
            desired=np.average([self.pred[j][index[j]] for j in recent],axis=0,
                               weights=np.exp(-(index[recent]-i)/self.blend))
        else:desired=chunk[i]
        # Same low-level limits for all policies, no scripted grasp, IK or state-based correction.
        bounded=desired.copy()
        bounded[~ARMS]=np.clip(bounded[~ARMS],0,1)
        bounded[[5,12]]=np.clip(bounded[[5,12]],-3.14,3.14)
        bounded[[1,2,8,9]]=np.clip(bounded[[1,2,8,9]],0,self.upper)
        if f+i<10:
            u=(f+i)/10.
            bounded[ARMS]*=u*u*(3.-2.*u)
        allowed=np.where(ARMS,.03 if f+i<10 else .155,.20)
        rate=np.clip(bounded-self.previous,-allowed,allowed)
        q=(self.previous+rate).astype(np.float32)
        self.clips+=int((abs(q-desired)>1e-5).sum())
        self.previous=q;out.append(q)
    return np.array(out)


def run(app, req):
    trial = runpy.run_path(str(GEN / "simulate.py"))["trial"]
    render = runpy.run_path(str(GEN / "render.py"))
    dest = OUT / "evaluation" / req["label"]
    studio = None
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(240.)
        sock.connect(req["socket"])
        sock.sendall(struct.pack("!i", 0))
        sha = read_exact(sock, 32).hex()
        forwards = struct.unpack("!I", read_exact(sock, 4))[0]
        assert sha == req["sha256"] and forwards == req["steps"] == 1
        try:
            for stem in req["stems"]:
                print("EVAL_START", stem, flush=True)
                with np.load(OUT / "plan" / f"{stem}.npz") as f:
                    assert f.files == ["info"]
                    info = json.loads(str(f["info"]))
                info.update(transit="act", policy_sha256=sha)
                if studio is not None and studio.objname != info["name"]:
                    studio.close()
                    studio = None
                if studio is None:
                    studio = render["Studio"](app, qa=True)
                token = f"{req['seed']}|{stem}".encode()
                noise_seed = int(hashlib.sha256(token).hexdigest()[:14], 16)
                control = Control(studio, render["matrices"], req, sock, noise_seed)
                control.mask_metrics = render["mask_metrics"]
                actions = np.zeros((req["frames"], 14), np.float32)
                phase = np.full(req["frames"], -1, np.int8)
                data = trial(info, actions, phase, False, controller=control)
                assert np.array_equal(np.stack(control.states), data["state"][control.frames])
                pixels = b"".join(control.pixels)
                path = dest / "sensors" / f"{stem}.rgb"
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(pixels)
                np.savez(dest / f"{stem}.npz", **data, queries=control.frames,
                         query_states=control.states, query_rgb=control.rgb,
                         noise_seeds=control.noises, raw_predictions=control.pred,
                         clip_count=control.clips, request=json.dumps(req),
                         frame_stamps=studio.frame_stamps, policy_finger_forces=control.finger_forces,
                         scene=json.dumps(studio.scene), query_masks=control.masks,
                         sensor_sha256=hashlib.sha256(pixels).hexdigest())
        finally:
            if studio is not None:
                studio.close()
