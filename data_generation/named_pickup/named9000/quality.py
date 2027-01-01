"""Gate raw and independently re-executed traces. No renderer or planner dependency."""
import argparse,collections,hashlib,json,os,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
SUB=10
HOLD=250
def norm(x):return np.linalg.norm(x,axis=-1)
def world_centers(d):
    parts=d['item'].astype(float)
    return np.stack([p[:,:3]+R.from_quat(p[:,3:]).apply(offset)
                   for p,offset in zip(parts.transpose(1,0,2),d['com'])],axis=1)
def audit(d,demonstration=True):
    fail=[]
    def test(value,reason):
        if not value:fail.append(reason)
    info=json.loads(str(d['info']));side=info['side']
    act,q,state=d['action'],d['qpos'],d['state']
    n=len(act)
    assert act.shape==state.shape==(n,14) and n>25
    assert q.shape==(n*SUB+1,2,8)
    assert d['link_names'][6]=='link6'
    assert d['contact'].shape==(n*SUB,6)
    assert (d['masses']>0).all()
    for k in d:
        if d[k].dtype.kind=='f':assert np.isfinite(d[k]).all(),k
    if demonstration:
        test(len(np.unique(d['phase']))==6,'phase_incomplete')
        test(info['transit']=='cuRobo','unplanned')
    state_obs=state.reshape(-1,2,7)
    test(np.array_equal(q[:-1:SUB,:,:6],state_obs[:,:,:6]) and
         np.array_equal(state[1:,6::7],act[:-1,6::7]) and np.all(state[0,6::7]==1),'observation_mismatch')
    test(np.all((act[:,6::7]>=0)&(act[:,6::7]<=1)),'gripper_cmd')
    test(np.max(abs(q[:,:,5]))<3.141 and np.max(abs(q[:,:,:5]))<10 and
         q[:,:,6:].max()<=.0443 and q[:,:,6:].min()>=-.0003,'joint_limit')
    max_step=np.max(abs(np.diff(act[:,np.arange(14)%7!=6],axis=0)))
    peak_vel=np.max(abs(np.diff(q[:,:,:6],axis=0)))/.004
    test(max_step<=.16001 and peak_vel<=5.1,'joint_jump')
    c=d['contact'].astype(float)
    centers=world_centers(d)
    # First 0.4 s must remain settled while the gripper is still distant.
    init=norm(centers[:101]-centers[0]).max()
    test(init<.002,'unsettled')
    test(c[:100,2].mean()>.01,'no_initial_support')
    lifts=(centers[:, :,2]-centers[0,:,2])
    low=lifts[-HOLD-1:].min(axis=0)
    test(low[0]>=.100,'height')
    test(low.min()>=.100,'part_height')
    forces=c[-HOLD:,:2]
    test(forces.min()>.02,'bilateral_contact')
    if 'contact_by_body' in d:
        main=d['contact_by_body'][-HOLD:,:,0]
        test(main.min()>.02,'main_body')
    elif len(d['masses'])>1:test(False,'unknown_part')
    test(c[-HOLD:,2].max()<.01,'supported')
    test(c[:,3].max()<.05,'unintended_contact')
    test(c[:,4].max()<.05,'self_collision')
    test(c[:,5].max()<.0015,'penetration')
    test(c[:,:2].max()<60,'force_spike')
    # Contact points must lie on opposing pads in the moving link6 frame.
    l=d['links'][-HOLD:,side,6,:]
    inv=R.from_quat(l[:,3:]).inv()
    pad=np.stack([inv.apply(x-l[:,:3]) for x in d['contact_xyz'][-HOLD:].transpose(1,0,2)],1)
    normals=np.stack([inv.apply(x) for x in d['contact_normals'][-HOLD:].transpose(1,0,2)],1)
    normal_y=np.abs(normals[:,:,1])
    test(pad[:,:,0].min()>.139 and pad[:,:,0].max()<.159 and
         np.max(abs(pad[:,:,2]))<.0125 and pad[:,0,1].min()>0 and pad[:,1,1].max()<0,'off_pad')
    test(normal_y.min()>.55,'contact_direction')
    # Measure drift of COM and of the body coordinate system relative to the hand.
    rel=inv.apply(centers[-HOLD:,0]-l[:,:3])
    slip=norm(rel-rel[:1]).max()
    rot=inv*R.from_quat(d['item'][-HOLD:,0,3:])
    spin=np.rad2deg((rot[0].inv()*rot).magnitude().max())
    test(slip<.004 and spin<5.,'slip')
    wobble=norm(centers[-HOLD:,0]-centers[-HOLD,0]).max()
    test(wobble<.005,'unsteady_hold')
    test(np.max(norm(np.diff(centers,axis=0)))<.01,'jump')
    return dict(name=info['name'],seed=info['seed'],control=info.get('control','regular'),side=side,
                frames=n,passed=not fail,reasons=fail,lift_mm=float(low[0]*1000),
                lowest_part_mm=float(low.min()*1000),hold_min_N=forces.min(0).tolist(),
                contact_samples=int(np.sum((forces>.02).all(1))),hold_support_N=float(c[-HOLD:,2].max()),
                peak_N=float(c[:,:2].max()),max_unexpected_N=float(c[:,3:5].max()),
                penetration_mm=float(c[:,5].max()*1000),slip_mm=float(slip*1000),
                spin_deg=float(spin),unsteady_mm=float(wobble*1000),init_drift_mm=float(init*1000),
                pad_x_mm=(1000*np.array([pad[:,:,0].min(),pad[:,:,0].max()])).tolist(),
                pad_max_abs_z_mm=float(1000*np.max(abs(pad[:,:,2]))),min_normal_y=float(normal_y.min()),
                peak_joint_vel=float(peak_vel),max_step=float(max_step),seconds=float(d['runtime']))

def validate(trace):
    d={k:np.asarray(v) for k,v in trace.items()}
    info=json.loads(str(d['info']))
    take=d['owner']==info['name']
    assert take.any() and (~take).any() and len(set(d['owner']))==10
    target=dict(d,item=d['item'][:,take],masses=d['masses'][take],com=d['com'][take],
                paths=d['paths'][take],contact_by_body=d['contact_by_body'][:,:,take])
    out=audit(target)
    centers=world_centers(d)
    rise=centers[:,:,2]-centers[:1,:,2]
    out['per_asset_peak_mm']={str(a):float(1000*rise[:,d['owner']==a].max()) for a in sorted(set(d['owner']))}
    out['other_rise_mm']=float(1000*rise[:,~take].max())
    out['other_drift_mm']=float(1000*norm(centers[:,~take]-centers[:1,~take]).max())
    out['all_initial_drift_mm']=float(1000*norm(centers[:101]-centers[:1]).max())
    for bad,tag in [(out['other_rise_mm']>50,'wrong_lift'),(out['other_drift_mm']>5,'disturbed'),
                    (out['all_initial_drift_mm']>=2,'unstable_table'),(out['lowest_part_mm']<=100,'height_min')]:
        if bad:out['reasons'].append(tag)
    out['passed']=not out['reasons']
    return out
