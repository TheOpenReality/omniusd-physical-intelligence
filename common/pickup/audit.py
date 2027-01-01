"""Gate raw and independently re-executed traces. No renderer or planner dependency."""
import argparse,collections,hashlib,json,os,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
import pyarrow.parquet as pq
from runtime_guard import reason
from export import episode_table,digest,save_json
OUT=Path(os.environ['OUT'])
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
def check(path,write=True):
    with np.load(path) as f:d=dict(f)
    result=audit(d)
    stem=path.stem
    result['stem']=stem;result['sha256']=digest(path)
    blocked=reason(result['name'])
    if blocked:
        result['passed']=False;result['reasons'].append(blocked)
    if 'device' in d:result['device']=int(d['device'])
    if path.parent.name=='raw' and result['passed'] and result['control']=='regular' and write:
        file=OUT/'actions'/(stem+'.parquet')
        tab,cols=episode_table(path,0,0)
        pq.write_table(tab,file)
        back=pq.ParquetFile(file).read(use_threads=False)
        assert back.equals(tab)
        action=back['action'].combine_chunks().values.to_numpy().reshape(-1,14)
        assert np.array_equal(action,d['action'])
        np.save(str(file)+'.actions.npy',action)
        result['parquet_sha256']=digest(file)
    if path.parent.name in ('replay','cpu'):
        with np.load(OUT/'raw'/path.name) as f:
            assert str(f['info'])==str(d['info']) and np.array_equal(f['action'],d['action'])
            result['state_max_diff']=float(np.max(abs(f['state']-d['state'])))
            result['com_max_diff_mm']=float(norm(world_centers(f)-world_centers(d)).max()*1000)
            if path.parent.name=='replay' and (result['state_max_diff']>.01 or result['com_max_diff_mm']>3.):
                result['passed']=False;result['reasons'].append('divergence')
    if write:save_json(OUT/'audit'/(path.parent.name+'_'+stem+'.json'),result)
    return result
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('pats',nargs='+')
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--replay',action='store_true')
    group.add_argument('--cpu',action='store_true')
    group.add_argument('--gpu-stress',action='store_true')
    ap.add_argument('--skip',action='store_true')
    args=ap.parse_args()
    h=OUT/('replay' if args.replay else 'cpu' if args.cpu else 'gpu_stress' if args.gpu_stress else 'raw')
    results=[]
    for p in sorted(set(x for pat in args.pats for x in h.glob(pat+'.npz') if '.' not in x.stem)):
        if args.skip and (OUT/'audit'/(h.name+'_'+p.stem+'.json')).is_file():continue
        r=check(p)
        results.append(r)
        print(p.stem,r['name'],round(r['lift_mm'],1),round(r['slip_mm'],2),round(r['penetration_mm'],3),r['reasons'],flush=True)
    print('passed',sum(r['passed'] for r in results),'of',len(results),collections.Counter(x for r in results for x in r['reasons']))
if __name__=='__main__':main()
