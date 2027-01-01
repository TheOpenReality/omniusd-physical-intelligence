"""Each proposal puts all ten objects in view, checks clearance, and plans both approaches."""
import csv,json,os,sys,time,math,hashlib
from pathlib import Path
import numpy as np
from plan import generate,CAT,OUT,ik
from robot import BASE
from transit import Transit
from curobo.scene import Scene
D=Path(os.environ['PI'])/'named9000'
payload=(D/'plan.json').read_bytes()
digest=hashlib.sha256(payload).hexdigest()
assert digest==os.environ['EXP_PLAN_SHA256']
plan=json.loads(payload)
bank=json.loads((D/'checks/grasp_bank.json').read_text())
assert len(bank)==plan['counts']['assets'] and len(plan['episodes'])==9000
def rot(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]])
def dims(a):
    b=np.reshape(CAT[a]['bounds'],(2,3))
    return b.mean(0), (b[1]-b[0])/2
def sep(u,v):
    c,m,e=u;b,n,f=v
    ax=np.vstack([m.T,n.T])
    return (np.abs(ax@(b-c))-np.abs(ax@m)@e-np.abs(ax@n)@f).max()
def uv(rect,h):
    c,m,r=rect
    xy=c+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*r@m.T
    x,y,z=(np.c_[np.vstack([xy,xy]),np.repeat([0.,h],4)]-[0,-.41,.543]).T
    v=np.array([x,-(.8660254*y+.5*z)])/(.5*y-.8660254*z)*6400/22.212
    return np.r_[v.min(1),v.max(1)]+[320,240,320,240]
def cover(a,b):
    z=np.maximum(0.,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    return np.prod(z)/np.prod(a[2:]-a[:2])
def layout(scene,pair,t,rng):
    targets={e['asset_id']:e for e in pair}
    chosen={}
    for a,e in targets.items():
        choices=bank[a][str(int(e['arm_plan']=='right'))]
        v=choices[int(rng.integers(len(choices)))]
        chosen[a]=(v['ref'],v)
    placed={};pts={};boxes={};handles={};poses={};extras=0
    # Larger objects go first within each set. The order on stage is always the frozen order.
    order=list(rng.permutation(list(targets)))+sorted(set(scene['objects'])-set(targets),key=lambda a:(-np.prod(dims(a)[1][:2]),a))
    for a in order:
        a=str(a)
        mid,ext=dims(a)
        for draw in range(250):
            xy=rng.uniform([-.437,-.287],[.437,.044]);angle=float(rng.uniform(-math.pi,math.pi))
            if a in targets and draw<45 and (t%10 in (1,3,5,7,8) or t>=40 or a=='cook_timer_dial'):
                # Perturb a safe approach on hard retries. Always solve a new joint trajectory.
                old=chosen[a][1]['pose']
                delta=[.05,.027,.009,.016,.035][t%5]
                angle=float(old['angle']+rng.uniform(-delta*4,delta*4))
                xy=np.asarray(old['xy'])+rot(old['angle'])@mid[:2]+rng.uniform(-delta,delta,2)
            m=rot(angle);rect=xy,m,ext[:2]
            if any(sep(rect,q)<.025 for q in placed.values()):continue
            if any(sep(rect,q)<.009 for q in handles.values()):continue
            b=uv(rect,2*ext[2])
            if min(b[:2])<6 or (b[2:]>[634,474]).any():continue
            if t>=30:
                u,vv=b.reshape(2,2).mean(0)
                if abs(u-320)>139 and vv>238:continue
            if any(max(cover(b,q),cover(q,b))>(.14 if a in targets or k in targets else .28) for k,q in boxes.items()):continue
            pos=xy-m@mid[:2]
            if a in targets:
                key,v=chosen[a];hand=int(targets[a]['arm_plan']=='right')
                c=v['candidate'];grip=pos+m@np.array(c['local'][:2])
                handle=grip,rot(angle+c['yaw']),np.array([.061,.026])
                if any(sep(handle,q)<.009 for q in placed.values()):continue
                try:
                    info,act,_=generate(CAT[a],c,hand,pos.tolist(),angle,None,v['seed'])
                except (ValueError,np.linalg.LinAlgError):continue
                if np.max(np.abs(act[:,hand*7+5]))>1.63:continue
                handles[a]=handle
            else:
                for side in [0,1]:
                    try:
                        ik(side,[*xy,max(.14,ext[2]*2+.05)],angle)
                        extras+=1;break
                    except (ValueError,np.linalg.LinAlgError):pass
            boxes[a]=b;placed[a]=rect;pts[a]=(pos.tolist(),angle)
            poses[a]=dict(name=a,xy=pos.tolist(),angle=angle,box=b.tolist(),center=xy.tolist(),dims=(2*ext).tolist())
            break
        else:raise ValueError('placement')
    if extras<3:raise ValueError('extra IK')
    return [poses[a] for a in scene['objects']],chosen,extras
def world(poses,hand):
    cuboids={'table':dict(dims=[.94,1.6,.05],pose=[.53,0,-.025,1.,0.,0.,0.])}
    for i,v in enumerate(poses):
        x,y=v['center']-BASE[hand,:2]
        half=(v['angle']-np.pi/2)/2
        cuboids['item%d'%i]=dict(dims=v['dims'],pose=[float(y),float(-x),v['dims'][2]/2,math.cos(half),0.,0.,math.sin(half)])
    return dict(cuboid=cuboids)
planner=None
def make(i,t):
    global planner
    scene=plan['scenes'][i-1];sid=scene['scene']
    path=D/'plans'/f'{sid}_{t:03d}.npz'
    if path.exists() or (D/'scenes'/sid/'accepted.json').exists():return
    pair=plan['episodes'][2*i-2:2*i]
    rng=np.random.default_rng([scene['sequence_seed'],t])
    for j in range(80):
        try:
            poses,chosen,extras=layout(scene,pair,t,rng)
            results={}
            for e in pair:
                a=e['asset_id'];hand=int(e['arm_plan']=='right')
                pose=next(x for x in poses if x['name']==a)
                key,v=chosen[a];w=world(poses,hand)
                if planner is None:planner=Transit(w)
                else:planner.planner.update_world(Scene.create(w))
                info,action,phase=generate(CAT[a],v['candidate'],hand,pose['xy'],pose['angle'],planner,v['seed'])
                assert info['transit']=='cuRobo'
                info.update(episode=e['episode'],reference=key,prompt=e['prompt_draft'],awake=True)
                letter=e['order']
                results[letter+'info']=json.dumps(info)
                results[letter+'action']=action
                results[letter+'phase']=phase
            data=dict(scene=sid,attempt=t,poses=poses,extra_IK=extras,seed=int(rng.integers(2**30)),restarts=j,
                      plan_sha256=digest)
            tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,layout=json.dumps(data),**results)
            tmp.replace(path)
            print('READY',path.name,'after',j+1,'extra',extras,flush=True)
            return
        except ValueError as exc:
            print('REJECT',sid,t,j,str(exc)[:130],flush=True)
    raise RuntimeError((sid,t))
if __name__=='__main__':
    gpu=int(sys.argv[1])
    for i in map(int,os.environ['NAMED_TABLES'].split(',')):
        folder=D/f'scenes/S{i:03d}';folder.mkdir(exist_ok=True)
        if (folder/'accepted.json').exists(): continue
        start=int(os.environ['EXP_ATTEMPT'])
        try:
            for t in range(start,start+10):
                try:make(i,t)
                except RuntimeError as e:print('PLAN_SKIP',i,t,e,flush=True)
        finally:(folder/f'planned_{start}').write_text('done')
