"""Independent closed-loop scoring. Keep a complete matched ledger, including all failures."""
import json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation as R
from audit import OUT,audit,world_centers

def longest(flags):
    bounds=np.flatnonzero(np.diff(np.r_[False,flags,False].astype(int)))
    return int((bounds[1::2]-bounds[::2]).max(initial=0))
def closest(d,t):
    tx=np.array([.157570,-.000002,-.00014011])
    xyz=[]
    for arm in [0,1]:
        link=d['links'][:,arm,6,:]
        mid=link[:,:3]+R.from_quat(link[:,3:]).apply(tx)
        xyz.append(np.linalg.norm(mid-t,axis=1))
    return float(np.min(xyz)*1000)
def score(d,stem):
    a=audit(d,demonstration=False)
    info=json.loads(str(d['info']))
    com=world_centers(d)
    z=(com[:,:,2]-com[0:1,:,2]).min(1)
    c=d['contact']
    hit=c[:,:2]>.02
    pair=hit.all(1)
    high=(z[:-1]>=.1)&(z[1:]>=.1)&(c[:,2]<.01)&pair
    # Window-free lift and bilateral diagnostics do not change the acceptance decision.
    best=longest(high)
    reach=closest(d,com[:,0])
    maxz=float(z.max()*1000)
    side=int(info.get('layout_side',a['side']))
    if a['passed']:stage='success'
    elif best>=250:stage='lifted_1s_but_strict_failure'
    elif maxz>=100:stage='brief_lift'
    elif maxz>=20:stage='low_lift'
    elif pair.any():stage='bilateral_no_lift'
    elif hit.any():stage='one_finger_only'
    elif reach<55:stage='near_without_contact'
    else:stage='miss'
    q=d['qpos'][:,:,:6]
    active=int(np.max(abs(q-q[:1]),axis=(0,2)).argmax())
    return dict(stem=stem,asset=a['name'],seed=a['seed'],side=side,arm_motion=active,side_match=int(side==active),
       passed=int(a['passed']),stage=stage,reasons='|'.join(a['reasons']),any_finger=int(hit.any()),
       bilateral=int(pair.any()),contact_100ms=int(longest(pair)>=25),bilateral_max_s=longest(pair)/250.,
       closest_tip_mm=reach,peak_lift_mm=maxz,ever_20mm=int(maxz>=20),ever_100mm=int(maxz>=100),
       sustained_1s=int(best>=250),longest_high_s=best/250.,final_1s_lowest_mm=a['lowest_part_mm'],
       hold_contact=a['contact_samples'],peak_finger_N=a['peak_N'],unexpected_N=a['max_unexpected_N'],
       penetration_mm=a['penetration_mm'],final_1s_wobble_mm=a['unsteady_mm'],slip_mm=a['slip_mm'],
       velocity=a['peak_joint_vel'],queries=len(d.get('queries',[])),clipped_cmd_values=int(d.get('clip_count',0)),
       elapsed_s=a['seconds'],frames=a['frames'])
def integrity(d,spec,stem):
    meta=json.loads(str(d['info']));req=json.loads(str(d['request']))
    assert req['sha256']==meta['policy_sha256']==spec['sha256'] and req['operation']=='policy'
    assert spec['label']==req['label'] and stem in spec['stems']
    for k in ['stride','frames','blend','seed','steps']:assert spec[k]==req[k]
    with np.load(OUT/'plan'/f'{stem}.npz') as p:plan=json.loads(str(p['info']))
    for k in ['xy','angle','name','seed','awake']:assert plan[k]==meta[k],k
    assert meta['layout_side']==plan['side']
    q=np.arange(0,spec['frames'],spec['stride'])
    assert len(d['state'])==spec['frames'] and np.array_equal(q,d['queries'])
    assert np.array_equal(d['query_states'],d['state'][q])
    assert d['raw_predictions'].shape==(len(q),50,14)
    assert d['query_rgb'].shape==(len(q),3,160,214,3)
    assert d['query_rgb'].dtype==np.uint8
    assert np.std(d['query_rgb'][:,0],axis=(1,2,3)).min()>1.
    assert len(d['frame_stamps'])==len(q) and np.diff(d['frame_stamps']).min()>0
    scene=json.loads(str(d['scene']))
    assert scene['seed']==meta['seed']+90123 and scene['isolated_asset']==meta['name']
    assert d['query_masks'].shape==(len(q),3,7)
    from silhouette import check_camera
    check_camera(d,scene,stem)
    seed=int(hashlib.sha256((str(spec['seed'])+'|'+stem).encode()).hexdigest()[:14],16)
    assert np.array_equal(seed+q,d['noise_seeds'])


def reconstruct(d, spec, cap):
    pred=d['raw_predictions']
    h=spec['stride']
    assert np.isfinite(pred).all()
    hist=d['action'].reshape(-1,2,7)
    assert hist.shape==(160,2,7)
    prev=np.zeros((2,7),np.float32);prev[:,6]=1.
    count=0
    for t,actual in enumerate(hist):
        if spec['blend']>0:
            rows=np.arange(max(0,(t-50)//h+1),t//h+1)
            delta=t-rows*h
            raw=np.average(pred[rows,delta],axis=0,weights=np.exp(-(delta-delta.min())/spec['blend']))
        else:raw=pred[t//h,t%h].copy()
        target=raw.reshape(2,7).copy()
        target[:,6]=target[:,6].clip(0,1)
        target[:,5]=target[:,5].clip(-3.14,3.14)
        target[:,1:3]=target[:,1:3].clip(0,cap)
        if t<10:
            u=t/10.
            target[:,:6]*=u*u*(3-2*u)
        limit=np.asarray([.03 if t<10 else .155]*6+[.20])
        cmd=(prev+(target-prev).clip(-limit,limit)).astype(np.float32)
        assert np.array_equal(cmd,actual), (t,cmd,actual)
        assert np.array_equal(d['state'][t,6::7],prev[:,6])
        count+=int(np.count_nonzero(abs(actual.ravel()-raw)>1.e-5))
        prev=actual
    assert count==int(d['clip_count'])
    assert not np.any(hist[0,:,:6])
    assert np.array_equal(d['state'].reshape(-1,2,7)[:,:,:6], d['qpos'][:-1:10,:,:6])


def verify_trace(directory, spec, stem):
    """Rebuild every action and verify the full sensor stream before scoring."""
    with np.load(directory / f"{stem}.npz") as f:
        trace = dict(f)
    integrity(trace, spec, stem)
    reconstruct(trace, spec, spec["upper"])
    image = directory / "sensors" / f"{stem}.rgb"
    with image.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == str(trace["sensor_sha256"])
    pixels = np.memmap(image, dtype="u1", mode="r").reshape(len(trace["queries"]), 3, 480, 640, 3)
    assert np.array_equal(pixels[:, :, ::3, ::3], trace["query_rgb"])
    row = dict(arm=spec["label"], training_seed=spec["training_seed"], step=spec["step"],
               split=spec["split"], **score(trace, stem))
    return trace, pixels[0], row
