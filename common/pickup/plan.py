"""Pose and approach randomization with 25 Hz position-control commands."""
from pathlib import Path
import os,json,time,sys
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import CubicSpline
from robot import ik
OUT=Path(os.environ['OUT'])
CAT={v['id']:v for path in [OUT/'inventory.jsonl',OUT/'ycb_inventory.jsonl'] if path.exists() for v in map(json.loads,path.read_text().splitlines())}
DEV='toy_boat_ferry'
def smooth(n):
    p=np.arange(1,n+1)/n
    return p**3*(10-15*p+6*p*p)
def generate(a,c,side,xy,yaw,transit,seed):
    rng=np.random.default_rng(seed)
    init=np.array([*xy,-a['bounds'][2]])
    tip=init+R.from_euler('z',yaw).apply(c['local'])
    orient=c['yaw']+yaw
    lift=rng.uniform(.128,.157)
    up=tip.copy()
    up[2]=max(tip[2]+rng.uniform(.092,.134),a['mm'][2]*.001+.042)
    end=tip.copy();end[2]+=lift
    # Remove physically equivalent half-turns with excessive wrist rotation.
    options=[]
    for phi in [orient,orient+np.pi]:
        try:
            q=ik(side,up,phi)
            bot=ik(side,tip,phi,q)
            high=ik(side,end,phi,bot)
            options.append((np.linalg.norm(q),phi,q))
        except (ValueError,np.linalg.LinAlgError):continue
    if not options:raise ValueError('IK')
    _,phi,pre=min(options,key=lambda r:r[0])
    if transit is not None:
        path=transit.plan(pre)
        if path is None:raise ValueError('transit')
        dist=np.linalg.norm(np.diff(path,axis=0),axis=1)
        ix=np.r_[True,dist>1e-5];path=path[ix]
        path[0]=0;path[-1]=pre
        if len(path)<3:raise ValueError('path_length')
        spl=CubicSpline(np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()],path)
        extent=spl.x[-1]
    else:
        path=np.stack([pre*0,pre])
    num=int(rng.integers(36,46))
    move=pre*smooth(num)[:,None] if transit is None else spl(smooth(num)*extent)
    grip=1.
    poses=[];phase=[]
    def add(q,g,key):
        both=np.zeros((2,7))
        both[:,6]=1
        both[side,:6]=q;both[side,6]=g
        poses.append(both.ravel());phase.append(key)
    for _ in range(4): add(np.zeros(6),1.,0)
    for q in move:add(q,1.,1)
    for s in smooth(int(rng.integers(18,24))):
        q=ik(side,up+s*(tip-up),phi,q)
        add(q,1.,2)
    for _ in range(2):add(q,1.,2)
    delta=rng.uniform(.0055,.008)
    target=np.clip((c['width']*.5-.0004-delta+.010)/.054,.015,.94)
    for s in smooth(int(rng.integers(10,15))):
        add(q,1.+s*(target-1.),3)
    for _ in range(4):add(q,target,3)
    for s in smooth(int(rng.integers(19,27))):
        q=ik(side,tip+s*(end-tip),phi,q)
        add(q,target,4)
    for _ in range(30):add(q,target,5)
    action=np.asarray(poses,np.float32)
    if np.max(np.abs(np.diff(action[:,np.arange(14)%7!=6],axis=0)))>.16:raise ValueError('joint_jump')
    return dict(name=a['id'],xy=xy,angle=float(yaw),side=int(side),candidate=c,seed=int(seed),
        transit='cuRobo' if transit else 'analytic_debug',tip=tip.tolist(),pre=up.tolist(),lift=lift,
        width_cmd=float(target),phi=phi),action,np.asarray(phase,np.int8)
def store(stem,data):
    info,action,phase=data
    np.savez(OUT/'plan'/f'{stem}.npz',info=json.dumps(info),action=action,phase=phase)
if __name__=='__main__':
    a=CAT[DEV]
    for i,c in enumerate(json.load(open(OUT/'candidates'/f'{DEV}.json'))['candidates'][:5]):
        store(f'debug{i}',generate(a,c,1,[.22,-.17],0,None,14))
